"""Official verbatim LongMemEval-S `gpt-4o-2024-08-06` auditor for the frozen
M-Weft 3.1.3 × gemini-helium (low) 500-Q paired run (Standard vs Deep Recall).

Strict upstream parity with xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py:
  - Model: gpt-4o-2024-08-06
  - Prompt: verbatim get_anscheck_prompt() from official_lme_judge.py
  - temperature = 0.0, max_tokens = 10 (exact upstream value)
  - Verdict: "yes" in content.lower()
  - Never modifies the frozen input JSONL; writes resumable audited JSONL + report JSON.
  - Reads `OPENAI_API_KEY` from environment (or optional `--env`); never prints secrets.
"""
import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import sys
import threading
import time

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from official_lme_judge import (  # noqa: E402
    BudgetExceededError,
    OFFICIAL_JUDGE_MODEL,
    ThreadSafeCloudClient,
    get_anscheck_prompt,
)

DEFAULT_IN = SCRIPT_DIR / "v3.1.3" / "predictions_paired.jsonl"
DEFAULT_OUT = SCRIPT_DIR / "work" / "judge_gpt4o_official.jsonl"
DEFAULT_REPORT = SCRIPT_DIR / "work" / "judge_gpt4o_report.json"
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

OFFICIAL_6_TASKS = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
]


def load_openai_key(env_path: pathlib.Path | None) -> str:
    direct = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if direct:
        return direct
    if env_path is not None and env_path.is_file():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "OPENAI_API_KEY" and v.strip():
                    return v.strip().strip('"').strip("'")
    raise RuntimeError("Missing OPENAI_API_KEY (set env var or pass --env <file>)")


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test with p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def judge_single_arm(client: ThreadSafeCloudClient, row: dict, arm_key: str) -> dict:
    task = row["question_type"]
    abstention = bool(row.get("abstention", False)) or str(row["question_id"]).endswith("_abs")
    prompt = get_anscheck_prompt(
        task=task,
        question=row["question"],
        answer=row["gold_answer"],
        response=row[arm_key]["answer"],
        abstention=abstention,
    )
    msg, usage = client.chat_with_usage(
        model=OFFICIAL_JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=10,
        temperature=0.0,
        use_legacy_max_tokens=True,
        timeout=60,
    )
    raw = (msg.get("content") or "").strip()
    ok = "yes" in raw.lower()
    return {
        "ok": ok,
        "raw": raw,
        "prompt_tokens": usage["prompt"],
        "cached_tokens": usage["cached"],
        "completion_tokens": usage["completion"],
    }


def judge_row(client: ThreadSafeCloudClient, row: dict) -> dict:
    std_j = judge_single_arm(client, row, "standard")
    deep_j = judge_single_arm(client, row, "deep")
    return {
        "index": row["index"],
        "question_id": row["question_id"],
        "question_type": row["question_type"],
        "split_type": row["split_type"],
        "abstention": bool(row.get("abstention", False)),
        "gold_session_count": row.get("gold_session_count"),
        "judge_model": OFFICIAL_JUDGE_MODEL,
        "judge_max_tokens": 10,
        "judge_temperature": 0.0,
        "standard": std_j,
        "deep": deep_j,
        "provisional_standard_ok": bool((row.get("provisional_judge") or {}).get("standard_ok")),
        "provisional_deep_ok": bool((row.get("provisional_judge") or {}).get("deep_ok")),
    }


def build_report(records: list, usage_snapshot: dict, est_gross_usd: float, est_net_usd: float) -> dict:
    n = len(records)
    std_ok = sum(1 for r in records if r["standard"]["ok"])
    deep_ok = sum(1 for r in records if r["deep"]["ok"])

    def by_split(arm: str) -> dict:
        out = {}
        for r in records:
            sp = r["split_type"]
            rec = out.setdefault(sp, {"ok": 0, "n": 0})
            rec["n"] += 1
            if r[arm]["ok"]:
                rec["ok"] += 1
        for sp, rec in out.items():
            rec["acc_pct"] = round(100.0 * rec["ok"] / rec["n"], 2) if rec["n"] else 0.0
        return dict(sorted(out.items()))

    def official_6_macro(arm: str) -> tuple:
        by_task = {}
        for r in records:
            t = r["question_type"]
            rec = by_task.setdefault(t, {"ok": 0, "n": 0})
            rec["n"] += 1
            if r[arm]["ok"]:
                rec["ok"] += 1
        task_accs = {}
        for t in OFFICIAL_6_TASKS:
            rec = by_task.get(t, {"ok": 0, "n": 0})
            acc = round(100.0 * rec["ok"] / rec["n"], 4) if rec["n"] else 0.0
            task_accs[t] = {"ok": rec["ok"], "n": rec["n"], "acc_pct": acc}
        macro = round(sum(task_accs[t]["acc_pct"] for t in OFFICIAL_6_TASKS) / len(OFFICIAL_6_TASKS), 4)
        return macro, task_accs

    def non_abs_acc(arm: str) -> dict:
        sub = [r for r in records if not r["abstention"]]
        ok = sum(1 for r in sub if r[arm]["ok"])
        return {"ok": ok, "n": len(sub), "acc_pct": round(100.0 * ok / len(sub), 2) if sub else 0.0}

    def multi_by_gold_sessions(arm: str) -> dict:
        buckets = {}
        for r in records:
            if r["split_type"] != "multi-session":
                continue
            g = str(r.get("gold_session_count", "?"))
            rec = buckets.setdefault(g, {"ok": 0, "n": 0})
            rec["n"] += 1
            if r[arm]["ok"]:
                rec["ok"] += 1
        for k, rec in buckets.items():
            rec["acc_pct"] = round(100.0 * rec["ok"] / rec["n"], 2) if rec["n"] else 0.0
        return dict(sorted(buckets.items()))

    std_macro, std_6 = official_6_macro("standard")
    deep_macro, deep_6 = official_6_macro("deep")

    deep_fixed = [r["question_id"] for r in records if (not r["standard"]["ok"]) and r["deep"]["ok"]]
    deep_regressed = [r["question_id"] for r in records if r["standard"]["ok"] and (not r["deep"]["ok"])]
    both_ok = sum(1 for r in records if r["standard"]["ok"] and r["deep"]["ok"])
    both_fail = sum(1 for r in records if (not r["standard"]["ok"]) and (not r["deep"]["ok"]))

    # Compare official GPT-4o judge vs provisional gemini-helium judge
    std_prov_agree = sum(1 for r in records if r["standard"]["ok"] == r["provisional_standard_ok"])
    deep_prov_agree = sum(1 for r in records if r["deep"]["ok"] == r["provisional_deep_ok"])
    std_prov_only_yes = [r["question_id"] for r in records if r["provisional_standard_ok"] and not r["standard"]["ok"]]
    std_gpt4o_only_yes = [r["question_id"] for r in records if r["standard"]["ok"] and not r["provisional_standard_ok"]]
    deep_prov_only_yes = [r["question_id"] for r in records if r["provisional_deep_ok"] and not r["deep"]["ok"]]
    deep_gpt4o_only_yes = [r["question_id"] for r in records if r["deep"]["ok"] and not r["provisional_deep_ok"]]

    max_comp_tok = max(
        max((r["standard"]["completion_tokens"] for r in records), default=0),
        max((r["deep"]["completion_tokens"] for r in records), default=0),
    )

    return {
        "n_audited": n,
        "dataset": "LongMemEval-S",
        "memory_engine": "M-Weft 3.1.3 (Rust, 0 write-time LLM calls)",
        "reader_model": "gemini-helium",
        "thinking_level": "low",
        "judge_model": OFFICIAL_JUDGE_MODEL,
        "judge_params": {"temperature": 0.0, "max_tokens": 10, "prompt": "verbatim_upstream_evaluate_qa_py"},
        "max_judge_completion_tokens_observed": max_comp_tok,
        "standard": {
            "ok": std_ok,
            "n": n,
            "acc_pct": round(100.0 * std_ok / n, 2) if n else 0.0,
            "official_6_task_macro_pct": std_macro,
            "non_abstention": non_abs_acc("standard"),
            "by_split_7": by_split("standard"),
            "by_official_6": std_6,
            "multi_session_by_gold_sessions": multi_by_gold_sessions("standard"),
        },
        "deep": {
            "ok": deep_ok,
            "n": n,
            "acc_pct": round(100.0 * deep_ok / n, 2) if n else 0.0,
            "official_6_task_macro_pct": deep_macro,
            "non_abstention": non_abs_acc("deep"),
            "by_split_7": by_split("deep"),
            "by_official_6": deep_6,
            "multi_session_by_gold_sessions": multi_by_gold_sessions("deep"),
        },
        "paired_delta": {
            "both_ok": both_ok,
            "both_fail": both_fail,
            "deep_fixed_count": len(deep_fixed),
            "deep_regressed_count": len(deep_regressed),
            "net_gain_questions": len(deep_fixed) - len(deep_regressed),
            "mcnemar_exact_two_sided_p": round(exact_mcnemar_two_sided(len(deep_fixed), len(deep_regressed)), 6),
            "deep_fixed_qids": deep_fixed,
            "deep_regressed_qids": deep_regressed,
        },
        "vs_provisional_gemini_helium_judge": {
            "standard_agreement_pct": round(100.0 * std_prov_agree / n, 2) if n else 0.0,
            "deep_agreement_pct": round(100.0 * deep_prov_agree / n, 2) if n else 0.0,
            "standard_provisional_yes_gpt4o_no": std_prov_only_yes,
            "standard_gpt4o_yes_provisional_no": std_gpt4o_only_yes,
            "deep_provisional_yes_gpt4o_no": deep_prov_only_yes,
            "deep_gpt4o_yes_provisional_no": deep_gpt4o_only_yes,
        },
        "judge_usage": usage_snapshot,
        "judge_cost_usd": {
            "gross_no_cache": round(est_gross_usd, 4),
            "net_with_cache": round(est_net_usd, 4),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(DEFAULT_IN))
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--env", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-usd", type=float, default=1.80)
    args = ap.parse_args()

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.output)
    rep_path = pathlib.Path(args.report)
    env_path = pathlib.Path(args.env) if args.env else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)

    api_key = load_openai_key(env_path)
    rows = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 500, f"Expected 500 input rows, got {len(rows)}"

    done_map = {}
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done_map[rec["question_id"]] = rec

    todo = [r for r in rows if r["question_id"] not in done_map]
    print(f"START official_judge={OFFICIAL_JUDGE_MODEL} total={len(rows)} already_done={len(done_map)} todo={len(todo)} workers={args.workers} max_usd=${args.max_usd:.2f}", flush=True)

    client = ThreadSafeCloudClient(OPENAI_BASE, api_key, max_usd=args.max_usd)
    write_lock = threading.Lock()
    t0 = time.time()
    failed = []
    budget_hit = False

    def save_rec(rec: dict):
        with write_lock:
            done_map[rec["question_id"]] = rec
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cnt = len(done_map)
            if cnt % 25 == 0 or cnt == len(rows):
                print(
                    f"[{cnt}/{len(rows)}] std_ok={sum(1 for x in done_map.values() if x['standard']['ok'])} "
                    f"deep_ok={sum(1 for x in done_map.values() if x['deep']['ok'])} "
                    f"judge_usd=${client.est_usd(True):.4f} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    def run_batch(batch_rows: list, max_workers: int):
        nonlocal budget_hit
        batch_failed = []
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
        try:
            it = iter(batch_rows)
            in_flight = {}
            for _ in range(min(max_workers, len(batch_rows))):
                r = next(it, None)
                if r is not None:
                    in_flight[ex.submit(judge_row, client, r)] = r
            while in_flight:
                done_set, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_set:
                    r = in_flight.pop(fut)
                    try:
                        rec = fut.result()
                        save_rec(rec)
                    except BudgetExceededError as be:
                        print(f"BUDGET_GUARD_HIT: {be}", flush=True)
                        budget_hit = True
                        batch_failed.append(r)
                    except Exception as e:
                        print(f"ROW_ERR qid={r['question_id']}: {type(e).__name__}: {str(e)[:180]}", flush=True)
                        batch_failed.append(r)
                    if not budget_hit:
                        nxt = next(it, None)
                        if nxt is not None:
                            in_flight[ex.submit(judge_row, client, nxt)] = nxt
                if budget_hit:
                    break
        finally:
            ex.shutdown(wait=not budget_hit, cancel_futures=budget_hit)
        return batch_failed

    if todo:
        failed = run_batch(todo, max_workers=args.workers)
        if failed and not budget_hit:
            print(f"RETRY_PASS2 count={len(failed)}", flush=True)
            time.sleep(2.0)
            failed = run_batch(failed, max_workers=2)

    ordered = [done_map[r["question_id"]] for r in rows if r["question_id"] in done_map]
    report = build_report(
        ordered,
        usage_snapshot=client.snapshot_usage(),
        est_gross_usd=client.est_usd(False),
        est_net_usd=client.est_usd(True),
    )
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("=== OFFICIAL GPT-4o REPORT ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

    if not (len(done_map) == len(rows) and not failed and not budget_hit):
        print(f"INCOMPLETE done={len(done_map)}/{len(rows)} failed={len(failed)} budget_hit={budget_hit}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
