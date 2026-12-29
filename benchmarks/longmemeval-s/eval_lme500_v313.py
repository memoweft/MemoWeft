"""Memoweft 3.1.3 — LongMemEval-S 500-Question Paired Benchmark (Standard vs Deep Recall).

Frozen specification:
  - Memory engine : Memoweft 3.1.3 (`memoweft-bench`, Rust + SQLite + optional local CPU ONNX)
  - Write LLM     : 0 calls (cognitive evolution OFF, pure raw evidence)
  - Reader model  : `gemini-helium` via native Gemini Interactions API (`/v1/interactions`, stateless)
  - Thinking      : explicit `thinking_level = "low"`, `temperature = 0.0`
  - Modes paired  :
      * Standard    : init_ct=1, active_ct=1, limit=16, char_budget=9500,  max_tool_rounds=3
      * Deep Recall : init_ct=2, active_ct=2, limit=24, char_budget=20000, max_tool_rounds=6
  - Isolation     : Each question ingests haystack ONCE with neutral IDs (`session_001`..),
                    then clones two independent SQLite copies (`std.db` and `deep.db`) so
                    read-time salience/access updates can NEVER leak across arms.
  - Calibration   : First 20 questions are deterministically stratified across all 7 categories
                    (included in the 500-Q dataset, fully resumable via JSONL).
  - Judging       : Saves full raw answers, retrieval traces, and exact token/cost breakdowns.
                    Supports provisional Gemini judging (`provisional_judge`) plus a separate
                    `--rejudge-openai` pass using official `gpt-4o-2024-08-06` without
                    regenerating any of the 1,000 answers.
  - Security      : Reads `GEMINI_API_KEY` from env or `.env.gemini.local`; NEVER logs secrets.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

from official_lme_judge import get_anscheck_prompt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SID_RE = re.compile(r"\bsession_\d{3}\b")

DS_PATH = os.path.join(SCRIPT_DIR, "datasets", "longmemeval_s_cleaned.json")
MODELS_ROOT = os.path.join(SCRIPT_DIR, "work", "models-root")
BIN_V313 = os.path.join(
    SCRIPT_DIR,
    "..",
    "..",
    "target",
    "release",
    "memoweft-bench.exe" if os.name == "nt" else "memoweft-bench",
)
ENV_GEMINI_PATH = os.path.join(SCRIPT_DIR, ".env.gemini.local")
RUN_TMP_DIR = os.path.join(SCRIPT_DIR, "work", "tmp_dbs")
OUT_JSONL = os.path.join(SCRIPT_DIR, "work", "predictions_paired.jsonl")
OUT_SUMMARY = os.path.join(SCRIPT_DIR, "work", "summary.json")
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1/interactions"


def safe_remove_db(db_path: str):
    for p in (db_path, db_path + "-wal", db_path + "-shm"):
        if os.path.exists(p):
            for _ in range(4):
                try:
                    os.remove(p)
                    break
                except Exception:
                    time.sleep(0.15)


def parse_lme_date(raw: str) -> str:
    m = re.match(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})", raw or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}T{m.group(4)}:{m.group(5)}:00Z"
    return "2023-01-01T12:00:00Z"


def strided_pick(items: list, k: int) -> list:
    if k <= 0 or not items:
        return []
    if len(items) <= k:
        return list(items)
    out = []
    used = set()
    for j in range(k):
        idx = int(round(j * (len(items) - 1) / max(1, k - 1)))
        while idx in used and idx + 1 < len(items):
            idx += 1
        used.add(idx)
        out.append(items[idx])
    return out

# Official Gemini Developer API standard pricing (Dec 2026, USD per 1M tokens)
# (uncached_input, cached_input, output_including_thoughts)
GEMINI_RATES = {
    "gemini-helium": (1.50, 0.075, 7.50),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-4-neon": (3.00, 0.15, 15.00),
    "gemini-4-carbon": (4.00, 0.20, 20.00),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
}

# Byte-identical across Standard and Deep Recall; zero benchmark-specific prompt rules.
NEUTRAL_SYS_PROMPT = (
    "You are M-Weft, a personal AI assistant with long-term memory.\n"
    "Rules:\n"
    "1. Answer accurately and concisely in the question's language based on the user's real memory history.\n"
    "2. If the initial recalled snapshot already clearly and completely answers the question, answer directly without calling tools.\n"
    "3. Proactively call `memory_search` (with `query` or `sessionId` from `matchedSessions`) for multi-session counts, surrounding turns, or newer updates.\n"
    "4. For personalized recommendations, apply recalled user preferences naturally.\n"
    "5. If the requested fact was never mentioned even after checking memory, explicitly state you do not have that information."
)

PRESETS = {
    "standard": {
        "init_ct": 1,
        "active_ct": 1,
        "limit": 16,
        "char_budget": 9500,
        "max_tool_rounds": 3,
        "tool_payload_chars": 12000,
        "sess_preview_cap": 10,
    },
    "deep": {
        "init_ct": 2,
        "active_ct": 2,
        "limit": 24,
        "char_budget": 20000,
        "max_tool_rounds": 6,
        "tool_payload_chars": 24000,
        "sess_preview_cap": 16,
    },
}

JSONL_LOCK = threading.Lock()
BUDGET_LOCK = threading.Lock()
PRINT_LOCK = threading.Lock()
RUNNING_NET_USD = 0.0
RUNNING_GROSS_USD = 0.0


def load_secret(env_keys: tuple, env_file: str) -> str:
    for k in env_keys:
        val = (os.environ.get(k) or "").strip()
        if val:
            return val
    if os.path.isfile(env_file):
        with open(env_file, encoding="utf-8-sig") as f:
            for ln in f:
                ln = ln.strip()
                if ln and not ln.startswith("#") and "=" in ln:
                    k, v = ln.split("=", 1)
                    if k.strip() in env_keys:
                        val = v.strip().strip('"').strip("'")
                        if val:
                            return val
    raise RuntimeError(f"Missing secret {env_keys} (not in env or {env_file})")


def build_opener() -> urllib.request.OpenerDirector:
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""
    if proxy_url:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
    return urllib.request.build_opener()


def compute_gemini_cost(model: str, input_tok: int, cached_tok: int, out_tok: int, thought_tok: int) -> tuple:
    pin, pcache, pout = GEMINI_RATES.get(model, (1.50, 0.075, 7.50))
    uncached = max(0, input_tok - cached_tok)
    bill_out = out_tok + thought_tok
    net_usd = (uncached * pin + cached_tok * pcache + bill_out * pout) / 1_000_000.0
    gross_usd = (input_tok * pin + bill_out * pout) / 1_000_000.0
    return net_usd, gross_usd


def interactions_tool_def() -> list:
    return [{
        "type": "function",
        "name": "memory_search",
        "description": (
            "Search long-term memory and return ranked recall lines plus `matchedSessions` IDs. "
            "Pass `sessionId` or `sessionIds` (up to 5 IDs from `matchedSessions`) to read surrounding turns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (optional when sessionId/sessionIds or after/before is provided)."},
                "sessionId": {"type": "string", "description": "Single sessionId from matchedSessions to inspect turns."},
                "sessionIds": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Batch of up to 5 sessionIds from matchedSessions to inspect multiple sessions in one call.",
                },
                "limit": {"type": "integer", "description": "Max items or turns to return (4..=32)."},
                "excludeSessionIds": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional sessionIds to exclude before top-K ranking so follow-up searches surface additional sessions.",
                },
                "after": {
                    "type": "string",
                    "description": "Optional inclusive lower bound on recorded conversation date (YYYY-MM-DD).",
                },
                "before": {
                    "type": "string",
                    "description": "Optional inclusive upper bound on recorded conversation date (YYYY-MM-DD).",
                },
                "contextTurns": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 2,
                    "description": "Adjacent chronological turns (±N, 0..=2) around each matched turn within its session.",
                },
            },
        },
    }]


def gemini_interact(
    opener: urllib.request.OpenerDirector,
    api_key: str,
    model: str,
    history: list,
    system_instruction: str,
    thinking_level: str = "low",
    tools: list = None,
    tool_choice: str = None,
    max_output_tokens: int = 1024,
    temperature: float = 0.0,
    max_usd: float = 22.0,
) -> tuple:
    global RUNNING_NET_USD, RUNNING_GROSS_USD
    with BUDGET_LOCK:
        if RUNNING_NET_USD >= max_usd:
            raise RuntimeError(f"Budget guard reached: net=${RUNNING_NET_USD:.4f} >= ${max_usd:.2f}")

    gc = {
        "thinking_level": thinking_level,
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
    }
    if tool_choice:
        gc["tool_choice"] = tool_choice

    body = {
        "model": model,
        "store": False,
        "system_instruction": system_instruction,
        "generation_config": gc,
        "input": history,
    }
    if tools:
        body["tools"] = tools

    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    for attempt in range(6):
        req = urllib.request.Request(
            INTERACTIONS_URL,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        try:
            with opener.open(req, timeout=180) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            u = obj.get("usage") or {}
            in_tok = int(u.get("total_input_tokens") or 0)
            cached_tok = int(u.get("total_cached_tokens") or 0)
            out_tok = int(u.get("total_output_tokens") or 0)
            thought_tok = int(u.get("total_thought_tokens") or 0)
            net_usd, gross_usd = compute_gemini_cost(model, in_tok, cached_tok, out_tok, thought_tok)
            with BUDGET_LOCK:
                RUNNING_NET_USD += net_usd
                RUNNING_GROSS_USD += gross_usd
            usage = {
                "input": in_tok,
                "cached": cached_tok,
                "output": out_tok,
                "thought": thought_tok,
                "calls": 1,
                "net_usd": net_usd,
                "gross_usd": gross_usd,
            }
            return obj, usage
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:400]
            except Exception:
                pass
            if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(30.0, 2.5 * (attempt + 1)))
                continue
            raise RuntimeError(f"Gemini Interactions HTTP {e.code}: {err_body}")
        except Exception as e:
            if attempt < 5:
                time.sleep(min(20.0, 2.5 * (attempt + 1)))
                continue
            raise RuntimeError(f"Gemini Interactions request failed: {e}")
    raise RuntimeError("unreachable")


def extract_output_text(steps: list) -> str:
    parts = []
    for st in steps or []:
        if st.get("type") == "model_output":
            for item in st.get("content") or []:
                if item.get("type") == "text" and item.get("text"):
                    parts.append(str(item["text"]))
    return "".join(parts).strip()


class BenchBridge:
    def __init__(self, bench_exe: str, db_path: str, wipe: bool = False):
        if wipe:
            safe_remove_db(db_path)
        self.proc = subprocess.Popen(
            [bench_exe, "--eval-stdio", "--data-dir", MODELS_ROOT, "--db", db_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        hello = self.proc.stdout.readline()
        self.meta = json.loads(hello) if hello else {}

    def call(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"eval-stdio closed: {err[:400]}")
        return json.loads(line)

    def close(self):
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def copy_sqlite_db(src_db: str, dst_db: str):
    safe_remove_db(dst_db)
    shutil.copy2(src_db, dst_db)
    for suf in ("-wal", "-shm"):
        if os.path.exists(src_db + suf):
            shutil.copy2(src_db + suf, dst_db + suf)


def ingest_haystack_v313(bridge: BenchBridge, owner: str, sessions: list, dates: list):
    """Exact official LongMemEval-S ingestion parity (neutral session_001.. IDs, 4000-char assistant replies, precedingAi)."""
    for si, sess in enumerate(sessions):
        nsid = f"session_{si + 1:03d}"
        iso_ts = parse_lme_date(dates[si] if si < len(dates) else "")
        prev_ai = None
        for mi, msg in enumerate(sess):
            role = msg.get("role")
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                next_ai = None
                if mi + 1 < len(sess) and sess[mi + 1].get("role") == "assistant":
                    next_ai = (sess[mi + 1].get("content") or "").strip()[:4000]
                bridge.call({
                    "cmd": "record_turn",
                    "owner": owner,
                    "sessionId": nsid,
                    "userText": content[:2000],
                    "assistantText": next_ai,
                    "precedingAi": prev_ai,
                    "occurredAt": iso_ts,
                    "allowCloudRead": True,
                    "recordEpisode": True,
                })
            elif role == "assistant":
                prev_ai = content[:500]
    bridge.call({"cmd": "index_and_associate", "owner": owner})


def build_stratified_order(dataset: list) -> tuple:
    """Return (ordered_indices, calibration_20_qids).

    First 20 questions are stratified across all 7 LongMemEval-S categories
    proportional to full 500-Q distribution (5 multi-session, 5 temporal-reasoning,
    3 knowledge-update, 2 single-session-user, 2 single-session-assistant,
    1 single-session-preference, 2 abstention). Remaining 480 follow in dataset order.
    """
    buckets = defaultdict(list)
    for idx, q in enumerate(dataset):
        qid = str(q["question_id"])
        qtype = str(q["question_type"])
        split = "abstention" if qid.endswith("_abs") else qtype
        buckets[split].append(idx)

    quotas = [
        ("multi-session", 5),
        ("temporal-reasoning", 5),
        ("knowledge-update", 3),
        ("single-session-user", 2),
        ("single-session-assistant", 2),
        ("single-session-preference", 1),
        ("abstention", 2),
    ]
    cal_indices = []
    for split, k in quotas:
        cal_indices.extend(strided_pick(buckets[split], k))
    cal_set = set(cal_indices)
    assert len(cal_indices) == 20 and len(cal_set) == 20, f"bad cal size {len(cal_indices)}"

    ordered = list(cal_indices) + [i for i in range(len(dataset)) if i not in cal_set]
    cal_qids = {str(dataset[i]["question_id"]) for i in cal_indices}
    return ordered, cal_qids


def run_mode_arm(
    opener: urllib.request.OpenerDirector,
    api_key: str,
    model: str,
    thinking_level: str,
    bridge: BenchBridge,
    owner: str,
    question: str,
    qdate: str,
    gold_set: set,
    neutral_to_db: dict,
    cfg: dict,
    max_usd: float,
) -> dict:
    t0 = time.time()
    ch_res = bridge.call({
        "cmd": "memory_search",
        "owner": owner,
        "query": question,
        "limit": cfg["limit"],
        "tier": "local",
        "contextTurns": cfg["init_ct"],
        "charBudget": cfg["char_budget"],
    })
    recall_ms = round(float(ch_res.get("elapsedMs", 0.0)), 2)
    ch = ch_res.get("channel") or {}
    init_lines = ch.get("recalledLines") or []
    init_sessions = ch.get("matchedSessions") or []

    ctx = "\n".join(f"- {ln}" for ln in init_lines) if init_lines else "(No relevant memories recalled)"
    sess_lines = []
    for s in init_sessions[:cfg["sess_preview_cap"]]:
        ht = f", hitTurns={s['hitTurns']}" if s.get("hitTurns") else ""
        sess_lines.append(f"- sessionId={s['sessionId']} ({s.get('date', '')}{ht}) preview: {s.get('preview', '')}")
    sess_txt = "\n".join(sess_lines) or "(none)"
    date_note = f"\nCurrent date: {qdate}" if qdate else ""
    usr_p = (
        f"Initial recalled memories:\n{ctx}\n\n"
        f"Matched past sessions:\n{sess_txt}"
        f"{date_note}\n\nQuestion: {question}\nAnswer concisely:"
    )

    history = [{"type": "user_input", "content": [{"type": "text", "text": usr_p}]}]
    tools = interactions_tool_def()
    allowed_keys = {"query", "sessionId", "sessionIds", "limit", "excludeSessionIds", "after", "before", "contextTurns"}

    tool_trace = []
    tool_arg_errors = []
    tool_budget_exhausted = False
    usage = {"input": 0, "cached": 0, "output": 0, "thought": 0, "calls": 0, "net_usd": 0.0, "gross_usd": 0.0}

    seen_search_sessions = {
        str(s.get("sessionId") or "")
        for s in init_sessions[:cfg["sess_preview_cap"]]
        if s.get("sessionId")
    }
    surfaced_sessions = set(seen_search_sessions)
    for ln in init_lines:
        surfaced_sessions.update(SID_RE.findall(str(ln)))
    init_gold_all = bool(gold_set) and gold_set.issubset(surfaced_sessions)

    prim_stats = {
        "exclude_calls": 0,
        "date_calls": 0,
        "context_turns_explicit_calls": 0,
        "search_calls": 0,
        "window_calls": 0,
        "repeat_search_returned": 0,
        "repeat_search_dups": 0,
    }

    def add_usage(u: dict):
        for k in ("input", "cached", "output", "thought", "calls"):
            usage[k] += int(u.get(k, 0))
        usage["net_usd"] = round(usage["net_usd"] + float(u.get("net_usd", 0.0)), 6)
        usage["gross_usd"] = round(usage["gross_usd"] + float(u.get("gross_usd", 0.0)), 6)

    def finalize(ans_text: str) -> dict:
        clean = (ans_text or "").strip()
        gold_cov = sorted(gold_set & surfaced_sessions)
        return {
            "answer": clean,
            "recall_ms": recall_ms,
            "init_chars": sum(len(str(x)) for x in init_lines),
            "init_lines_count": len(init_lines),
            "init_gold_all": init_gold_all,
            "total_sec": round(time.time() - t0, 2),
            "tool_calls_count": len(tool_trace),
            "tool_trace": tool_trace,
            "prim_stats": prim_stats,
            "usage": usage,
            "surfaced_sessions": sorted(surfaced_sessions),
            "gold_sessions_surfaced": gold_cov,
            "gold_cov_any": bool(gold_cov),
            "gold_cov_all": bool(gold_set) and gold_set.issubset(surfaced_sessions),
            "tool_arg_error_count": len(tool_arg_errors),
            "tool_arg_errors": tool_arg_errors,
            "tool_budget_exhausted": tool_budget_exhausted,
            "empty_final_answer": not bool(clean),
        }

    for r in range(cfg["max_tool_rounds"]):
        resp, u = gemini_interact(
            opener=opener,
            api_key=api_key,
            model=model,
            history=history,
            system_instruction=NEUTRAL_SYS_PROMPT,
            thinking_level=thinking_level,
            tools=tools,
            tool_choice="auto",
            max_output_tokens=2048,
            temperature=0.0,
            max_usd=max_usd,
        )
        add_usage(u)
        steps = resp.get("steps") or []
        fc_steps = [st for st in steps if st.get("type") == "function_call"]
        if not fc_steps:
            return finalize(extract_output_text(steps))

        history.extend(steps)
        for tc in fc_steps[:4]:
            args = tc.get("arguments")
            if not isinstance(args, dict):
                tool_arg_errors.append({"round": r + 1, "error": "args_not_dict"})
                args = {}
            unk = sorted(k for k in args if k not in allowed_keys)
            if unk:
                tool_arg_errors.append({"round": r + 1, "unknown_keys": unk})

            q_arg = str(args.get("query") or "").strip()
            sid = str(args.get("sessionId") or "").strip()
            raw_sids = args.get("sessionIds")
            sids = [str(x).strip() for x in raw_sids if str(x).strip()] if isinstance(raw_sids, list) else []
            try:
                lim = min(32, max(4, int(args.get("limit") or cfg["limit"])))
            except Exception:
                lim = cfg["limit"]
            raw_excl = args.get("excludeSessionIds")
            excl_neutral = [str(x).strip() for x in raw_excl if str(x).strip()] if isinstance(raw_excl, list) else []
            excl_db = [neutral_to_db.get(x, x) for x in excl_neutral]
            after_arg = str(args.get("after")).strip() or None if args.get("after") else None
            before_arg = str(args.get("before")).strip() or None if args.get("before") else None
            if "contextTurns" in args and args.get("contextTurns") is not None:
                prim_stats["context_turns_explicit_calls"] += 1
                try:
                    ctx_turns = max(0, min(2, int(args.get("contextTurns"))))
                except Exception:
                    ctx_turns = cfg["active_ct"]
            else:
                ctx_turns = cfg["active_ct"]

            if excl_neutral:
                prim_stats["exclude_calls"] += 1
            if after_arg or before_arg:
                prim_stats["date_calls"] += 1

            def run_search(q_str: str) -> dict:
                prim_stats["search_calls"] += 1
                req = {
                    "cmd": "memory_search",
                    "owner": owner,
                    "query": q_str,
                    "limit": lim,
                    "tier": "local",
                    "contextTurns": ctx_turns,
                    "charBudget": cfg["char_budget"],
                }
                if excl_db:
                    req["excludeSessionIds"] = excl_db
                if after_arg:
                    req["after"] = after_arg
                if before_arg:
                    req["before"] = before_arg
                ch2 = (bridge.call(req).get("channel") or {})
                ret_sids = []
                for s in (ch2.get("matchedSessions") or []):
                    if s.get("sessionId"):
                        sid_s = str(s["sessionId"])
                        ret_sids.append(sid_s)
                        surfaced_sessions.add(sid_s)
                for sid_s in ret_sids:
                    prim_stats["repeat_search_returned"] += 1
                    if sid_s in seen_search_sessions:
                        prim_stats["repeat_search_dups"] += 1
                    seen_search_sessions.add(sid_s)
                for ln in (ch2.get("recalledLines") or []):
                    surfaced_sessions.update(SID_RE.findall(str(ln)))
                return ch2

            if sids or sid:
                prim_stats["window_calls"] += 1
                req = {"cmd": "session_window", "owner": owner, "limit": lim, "tier": "local"}
                if q_arg:
                    req["query"] = q_arg
                if sids:
                    req["sessionIds"] = [neutral_to_db.get(x, x) for x in sids[:5]]
                    surfaced_sessions.update(sids[:5])
                else:
                    req["sessionId"] = neutral_to_db.get(sid, sid)
                    surfaced_sessions.add(sid)
                res = bridge.call(req)
                payload = {"sessions": res["sessions"]} if "sessions" in res else {"sessionId": sid, "turns": res.get("turns", [])}
                if q_arg or after_arg or before_arg:
                    ch2 = run_search(q_arg)
                    payload["recalledLines"] = ch2.get("recalledLines", [])
                    payload["matchedSessions"] = ch2.get("matchedSessions", [])
                tool_trace.append({"round": r + 1, "mode": "session_window", "args": args})
            else:
                q_eff = q_arg if (q_arg or after_arg or before_arg) else question
                payload = run_search(q_eff)
                tool_trace.append({"round": r + 1, "mode": "memory_search", "args": args})

            payload_text = json.dumps(payload, ensure_ascii=False)[:cfg["tool_payload_chars"]]
            history.append({
                "type": "function_result",
                "name": tc.get("name") or "memory_search",
                "call_id": tc.get("id") or f"call_{r}",
                "result": [{"type": "text", "text": payload_text}],
            })

    # Budget exhausted: clean final answer turn with tool_choice="none"
    tool_budget_exhausted = True
    history.append({
        "type": "user_input",
        "content": [{
            "type": "text",
            "text": "Tool call budget reached. No more tools are available; answer the question concisely based on the retrieved memory above.",
        }],
    })
    resp_f, u_f = gemini_interact(
        opener=opener,
        api_key=api_key,
        model=model,
        history=history,
        system_instruction=NEUTRAL_SYS_PROMPT,
        thinking_level=thinking_level,
        tools=tools,
        tool_choice="none",
        max_output_tokens=2048,
        temperature=0.0,
        max_usd=max_usd,
    )
    add_usage(u_f)
    return finalize(extract_output_text(resp_f.get("steps") or []))


def judge_gemini_provisional(
    opener: urllib.request.OpenerDirector,
    api_key: str,
    judge_model: str,
    task: str,
    question: str,
    gold_answer: str,
    response: str,
    abstention: bool,
    max_usd: float,
) -> tuple:
    prompt = get_anscheck_prompt(task, question, gold_answer, response, abstention=abstention)
    resp, u = gemini_interact(
        opener=opener,
        api_key=api_key,
        model=judge_model,
        history=[{"type": "user_input", "content": [{"type": "text", "text": prompt}]}],
        system_instruction="Respond with yes or no only.",
        thinking_level="low",
        tools=None,
        tool_choice=None,
        max_output_tokens=256,
        temperature=0.0,
        max_usd=max_usd,
    )
    raw = extract_output_text(resp.get("steps") or [])
    ok = "yes" in raw.lower()
    return ok, raw, u


def evaluate_one_question(
    opener: urllib.request.OpenerDirector,
    api_key: str,
    reader_model: str,
    judge_model: str,
    thinking_level: str,
    ds_idx: int,
    q: dict,
    is_cal20: bool,
    max_usd: float,
) -> dict:
    qid = str(q["question_id"])
    qtype = str(q["question_type"])
    abstention = "_abs" in qid
    split_type = "abstention" if abstention else qtype
    question = str(q["question"])
    gold_answer = str(q["answer"])
    qdate = str(q.get("question_date") or "")

    sessions = q["haystack_sessions"]
    dates = q.get("haystack_dates") or []
    raw_sids = q.get("haystack_session_ids") or []
    ans_sids = set(q.get("answer_session_ids") or [])

    gold_neutral = set()
    for si, raw_sid in enumerate(raw_sids):
        if raw_sid in ans_sids:
            gold_neutral.add(f"session_{si + 1:03d}")

    # Strictly neutral owner ID (zero question_id or _abs leakage anywhere)
    owner = f"eval-{ds_idx:03d}"
    os.makedirs(RUN_TMP_DIR, exist_ok=True)
    tid = threading.get_ident() % 100000
    temp_base = os.path.join(RUN_TMP_DIR, f"base_{ds_idx:03d}_{tid}.db")
    std_db = os.path.join(RUN_TMP_DIR, f"std_{ds_idx:03d}_{tid}.db")
    deep_db = os.path.join(RUN_TMP_DIR, f"deep_{ds_idx:03d}_{tid}.db")

    ingest_sec = 0.0
    try:
        t_ing = time.time()
        br_ing = BenchBridge(BIN_V313, temp_base, wipe=True)
        try:
            ingest_haystack_v313(br_ing, owner, sessions, dates)
        finally:
            br_ing.close()
        ingest_sec = round(time.time() - t_ing, 2)

        neutral_to_db = {f"session_{i + 1:03d}": f"session_{i + 1:03d}" for i in range(len(sessions))}

        # Arm 1: Standard (isolated DB clone)
        copy_sqlite_db(temp_base, std_db)
        br_std = BenchBridge(BIN_V313, std_db, wipe=False)
        try:
            res_std = run_mode_arm(
                opener, api_key, reader_model, thinking_level, br_std,
                owner, question, qdate, gold_neutral, neutral_to_db, PRESETS["standard"], max_usd,
            )
        finally:
            br_std.close()

        # Arm 2: Deep Recall (isolated DB clone)
        copy_sqlite_db(temp_base, deep_db)
        br_deep = BenchBridge(BIN_V313, deep_db, wipe=False)
        try:
            res_deep = run_mode_arm(
                opener, api_key, reader_model, thinking_level, br_deep,
                owner, question, qdate, gold_neutral, neutral_to_db, PRESETS["deep"], max_usd,
            )
        finally:
            br_deep.close()
    finally:
        safe_remove_db(temp_base)
        safe_remove_db(std_db)
        safe_remove_db(deep_db)

    j_std_ok, j_std_raw, j_std_u = judge_gemini_provisional(
        opener, api_key, judge_model, qtype, question, gold_answer, res_std["answer"], abstention, max_usd,
    )
    j_deep_ok, j_deep_raw, j_deep_u = judge_gemini_provisional(
        opener, api_key, judge_model, qtype, question, gold_answer, res_deep["answer"], abstention, max_usd,
    )

    row = {
        "index": ds_idx,
        "question_id": qid,
        "question_type": qtype,
        "split_type": split_type,
        "abstention": abstention,
        "calibration_20": is_cal20,
        "question_date": qdate,
        "question": question,
        "gold_answer": gold_answer,
        "gold_neutral_session_ids": sorted(gold_neutral),
        "gold_session_count": len(gold_neutral),
        "num_sessions": len(sessions),
        "ingest_sec": ingest_sec,
        "reader_model": reader_model,
        "thinking_level": thinking_level,
        "standard": res_std,
        "deep": res_deep,
        "provisional_judge": {
            "model": judge_model,
            "standard_ok": j_std_ok,
            "standard_raw": j_std_raw,
            "deep_ok": j_deep_ok,
            "deep_raw": j_deep_raw,
            "net_usd": round(j_std_u["net_usd"] + j_deep_u["net_usd"], 6),
            "gross_usd": round(j_std_u["gross_usd"] + j_deep_u["gross_usd"], 6),
        },
        "official_gpt4o_judge": None,
    }
    return row


def summarize_rows(rows: list, out_summary: str) -> dict:
    n = len(rows)
    if n == 0:
        return {}

    def arm_stats(arm: str) -> dict:
        ok = sum(1 for r in rows if r["provisional_judge"][f"{arm}_ok"])
        in_tok = sum(r[arm]["usage"]["input"] for r in rows)
        cached_tok = sum(r[arm]["usage"]["cached"] for r in rows)
        out_tok = sum(r[arm]["usage"]["output"] for r in rows)
        thought_tok = sum(r[arm]["usage"]["thought"] for r in rows)
        calls = sum(r[arm]["usage"]["calls"] for r in rows)
        tools = sum(r[arm]["tool_calls_count"] for r in rows)
        net_usd = sum(r[arm]["usage"]["net_usd"] for r in rows)
        gross_usd = sum(r[arm]["usage"]["gross_usd"] for r in rows)
        non_abs = [r for r in rows if not r["abstention"]]
        cov_all = sum(1 for r in non_abs if r[arm]["gold_cov_all"])
        cov_any = sum(1 for r in non_abs if r[arm]["gold_cov_any"])
        empty = sum(1 for r in rows if r[arm]["empty_final_answer"])
        exhaust = sum(1 for r in rows if r[arm]["tool_budget_exhausted"])
        by_cat = defaultdict(lambda: [0, 0])
        for r in rows:
            st = r["split_type"]
            by_cat[st][1] += 1
            if r["provisional_judge"][f"{arm}_ok"]:
                by_cat[st][0] += 1
        cat_dict = {k: {"ok": v[0], "n": v[1], "acc": round(100.0 * v[0] / v[1], 2)} for k, v in sorted(by_cat.items())}
        return {
            "ok": ok,
            "n": n,
            "acc_pct": round(100.0 * ok / n, 2),
            "non_abs_gold_cov_any_pct": round(100.0 * cov_any / max(1, len(non_abs)), 2),
            "non_abs_gold_cov_all_pct": round(100.0 * cov_all / max(1, len(non_abs)), 2),
            "avg_input_tokens": round(in_tok / n, 1),
            "avg_cached_tokens": round(cached_tok / n, 1),
            "cache_hit_pct": round(100.0 * cached_tok / max(1, in_tok), 2),
            "avg_output_tokens": round(out_tok / n, 1),
            "avg_thought_tokens": round(thought_tok / n, 1),
            "avg_api_calls": round(calls / n, 2),
            "avg_tool_calls": round(tools / n, 2),
            "empty_final_answers": empty,
            "tool_budget_exhausted": exhaust,
            "net_usd": round(net_usd, 4),
            "gross_usd": round(gross_usd, 4),
            "by_category": cat_dict,
        }

    std_s = arm_stats("standard")
    deep_s = arm_stats("deep")
    judge_net = round(sum(r["provisional_judge"]["net_usd"] for r in rows), 4)
    judge_gross = round(sum(r["provisional_judge"]["gross_usd"] for r in rows), 4)
    flips_gain = [r["question_id"] for r in rows if not r["provisional_judge"]["standard_ok"] and r["provisional_judge"]["deep_ok"]]
    flips_loss = [r["question_id"] for r in rows if r["provisional_judge"]["standard_ok"] and not r["provisional_judge"]["deep_ok"]]
    total_net = round(std_s["net_usd"] + deep_s["net_usd"] + judge_net, 4)
    total_gross = round(std_s["gross_usd"] + deep_s["gross_usd"] + judge_gross, 4)

    summary = {
        "n_completed": n,
        "reader_model": rows[0]["reader_model"],
        "thinking_level": rows[0]["thinking_level"],
        "provisional_judge_model": rows[0]["provisional_judge"]["model"],
        "standard": std_s,
        "deep": deep_s,
        "paired_delta": {
            "net_gain_questions": len(flips_gain) - len(flips_loss),
            "deep_fixed_count": len(flips_gain),
            "deep_regressed_count": len(flips_loss),
            "deep_fixed_qids": flips_gain,
            "deep_regressed_qids": flips_loss,
            "input_token_multiplier": round(deep_s["avg_input_tokens"] / max(1.0, std_s["avg_input_tokens"]), 3),
        },
        "cost_usd": {
            "standard_net": std_s["net_usd"],
            "deep_net": deep_s["net_usd"],
            "judge_net": judge_net,
            "total_net": total_net,
            "total_gross_no_cache": total_gross,
            "extrapolated_500_net": round(total_net * 500.0 / n, 2),
            "extrapolated_500_gross": round(total_gross * 500.0 / n, 2),
        },
    }
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main():
    global RUNNING_NET_USD, RUNNING_GROSS_USD
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-helium")
    ap.add_argument("--bin", default=BIN_V313, help="Path to compiled memoweft-bench binary")
    ap.add_argument("--dataset", default=DS_PATH, help="Path to longmemeval_s_cleaned.json")
    ap.add_argument("--models-dir", default=MODELS_ROOT, help="Data dir containing optional models/embeddinggemma-300m-q4/")
    ap.add_argument("--work-dir", default=RUN_TMP_DIR, help="Temp directory for per-question SQLite DB clones")
    ap.add_argument("--judge-model", default="gemini-helium")
    ap.add_argument("--thinking-level", default="low")
    ap.add_argument("--limit", type=int, default=20, help="Target total completed questions (20 for calibration, 500 for full)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-usd", type=float, default=22.0)
    ap.add_argument("--out-jsonl", default=OUT_JSONL)
    ap.add_argument("--out-summary", default=OUT_SUMMARY)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global BIN_V313, MODELS_ROOT, RUN_TMP_DIR
    BIN_V313 = os.path.abspath(args.bin)
    MODELS_ROOT = os.path.abspath(args.models_dir)
    RUN_TMP_DIR = os.path.abspath(args.work_dir)
    os.makedirs(MODELS_ROOT, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_jsonl)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_summary)), exist_ok=True)

    dataset = json.load(open(args.dataset, encoding="utf-8"))
    ordered, cal_qids = build_stratified_order(dataset)

    if args.dry_run:
        cal_cats = Counter(
            ("abstention" if str(dataset[i]["question_id"]).endswith("_abs") else dataset[i]["question_type"])
            for i in ordered[:20]
        )
        print("DRY RUN OK | total_ds=", len(dataset), "| cal20=", dict(sorted(cal_cats.items())))
        return

    api_key = load_secret(("GEMINI_API_KEY", "GOOGLE_API_KEY"), ENV_GEMINI_PATH)
    opener = build_opener()

    done_rows = {}
    if os.path.isfile(args.out_jsonl):
        with open(args.out_jsonl, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                done_rows[str(r["question_id"])] = r
                RUNNING_NET_USD += (
                    float(r["standard"]["usage"]["net_usd"])
                    + float(r["deep"]["usage"]["net_usd"])
                    + float(r["provisional_judge"]["net_usd"])
                )
                RUNNING_GROSS_USD += (
                    float(r["standard"]["usage"]["gross_usd"])
                    + float(r["deep"]["usage"]["gross_usd"])
                    + float(r["provisional_judge"]["gross_usd"])
                )

    target_indices = ordered[: args.limit]
    todo = [i for i in target_indices if str(dataset[i]["question_id"]) not in done_rows]
    print(
        f"START model={args.model} thinking={args.thinking_level} judge={args.judge_model} "
        f"target={args.limit} already_done={len(done_rows)} todo={len(todo)} "
        f"prior_net_usd=${RUNNING_NET_USD:.4f} max_usd=${args.max_usd:.2f}",
        flush=True,
    )

    t_start = time.time()
    completed_this_run = 0

    def worker(ds_idx: int):
        q = dataset[ds_idx]
        qid = str(q["question_id"])
        return evaluate_one_question(
            opener=opener,
            api_key=api_key,
            reader_model=args.model,
            judge_model=args.judge_model,
            thinking_level=args.thinking_level,
            ds_idx=ds_idx,
            q=q,
            is_cal20=(qid in cal_qids),
            max_usd=args.max_usd,
        )

    failed_indices = []
    budget_hit = False

    def run_pass(indices_to_run: list, pass_label: str):
        nonlocal completed_this_run, budget_hit
        if not indices_to_run or budget_hit:
            return []
        pass_failed = []
        pending_iter = iter(indices_to_run)
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=args.workers)
        in_flight = {}
        try:
            for _ in range(min(args.workers, len(indices_to_run))):
                nxt = next(pending_iter, None)
                if nxt is not None:
                    in_flight[ex.submit(worker, nxt)] = nxt

            while in_flight:
                done_set, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_set:
                    idx = in_flight.pop(fut)
                    qid_ref = str(dataset[idx]["question_id"])
                    try:
                        row = fut.result()
                    except Exception as exc:
                        msg = str(exc)
                        with PRINT_LOCK:
                            print(
                                f"[ERR/{pass_label}] idx={idx} qid={qid_ref}: {msg[:300]}",
                                flush=True,
                            )
                        if "Budget guard reached" in msg:
                            budget_hit = True
                            break
                        pass_failed.append(idx)
                    else:
                        qid = row["question_id"]
                        with JSONL_LOCK:
                            with open(args.out_jsonl, "a", encoding="utf-8") as f:
                                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            done_rows[qid] = row
                            completed_this_run += 1
                            total_done = len(done_rows)
                            if total_done % 5 == 0 or total_done == args.limit or completed_this_run == len(todo):
                                summarize_rows(list(done_rows.values()), args.out_summary)
                        s_ok = "Y" if row["provisional_judge"]["standard_ok"] else "N"
                        d_ok = "Y" if row["provisional_judge"]["deep_ok"] else "N"
                        q_net = (
                            row["standard"]["usage"]["net_usd"]
                            + row["deep"]["usage"]["net_usd"]
                            + row["provisional_judge"]["net_usd"]
                        )
                        with PRINT_LOCK:
                            print(
                                f"[{total_done:3d}/{args.limit}] {qid} ({row['split_type']}) "
                                f"std={s_ok}({row['standard']['usage']['input']}i/{row['standard']['usage']['cached']}c/{row['standard']['usage']['output']}+{row['standard']['usage']['thought']}o) "
                                f"deep={d_ok}({row['deep']['usage']['input']}i/{row['deep']['usage']['cached']}c/{row['deep']['usage']['output']}+{row['deep']['usage']['thought']}o) "
                                f"q=${q_net:.4f} cum=${RUNNING_NET_USD:.4f} elapsed={time.time()-t_start:.0f}s",
                                flush=True,
                            )
                    if not budget_hit:
                        nxt = next(pending_iter, None)
                        if nxt is not None:
                            in_flight[ex.submit(worker, nxt)] = nxt
                if budget_hit:
                    for pending_fut in list(in_flight.keys()):
                        pending_fut.cancel()
                    break
        finally:
            ex.shutdown(wait=not budget_hit, cancel_futures=True)
        return pass_failed

    failed_indices = run_pass(todo, "pass1")
    if failed_indices and not budget_hit:
        print(f"RETRY_PASS2 count={len(failed_indices)} indices={failed_indices}", flush=True)
        time.sleep(10)
        failed_indices = run_pass(failed_indices, "pass2")

    summary = summarize_rows(list(done_rows.values()), args.out_summary)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if failed_indices:
        print(f"INCOMPLETE_FAILED_INDICES={failed_indices}", flush=True)
        sys.exit(2)
    if budget_hit:
        print("STOPPED_BY_BUDGET_GUARD", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
