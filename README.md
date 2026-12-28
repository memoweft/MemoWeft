<div align="center">

# Memoweft

**Persistent local memory for Claude Code, Cursor, Codex & local LLMs — in one 7 MB Rust binary, with zero write-time LLM calls.**

[![npm](https://img.shields.io/npm/v/memoweft-mcp?label=memoweft-mcp&color=cb3837&style=flat)](https://www.npmjs.com/package/memoweft-mcp)
[![LongMemEval-S Standard](https://img.shields.io/badge/LongMemEval--S-92.0%25%20Std%20%7C%2092.8%25%20Deep-1a7f37?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![Write-Time LLM](https://img.shields.io/badge/Write--Time%20LLM-0%20calls%20%28%240%29-24292f?style=flat)](#why-memoweft)
[![License: MIT](https://img.shields.io/badge/License-MIT-0969da?style=flat)](./LICENSE)

[Quickstart (30s)](#quickstart-30-seconds) · [Why Memoweft](#why-memoweft) · [Benchmarks](#benchmarks) · [M-Weft App](#meet-m-weft) · [Website](https://memoweft.com/memoweft.html) · [简体中文](./README.zh-CN.md)

</div>

<p align="center">
  <img src="./assets/arch-vs-traditional.jpg" alt="Traditional Memory Stack vs Memoweft 3.1.3" width="840">
</p>

Most AI coding agents reset like goldfish the moment you open a new session or switch tools. Most memory layers fix that by making you run Python, Docker, a vector DB, and an LLM extraction prompt on every turn — slow, expensive, and lossy when a summary drops the exact detail you need weeks later.

**Memoweft** takes the opposite path: keep verbatim turns in **one local SQLite file** (`FTS5` + local 300M CPU ONNX, `$0` write-time LLM calls), and give your agent fast, structured **read-time** search over MCP.

---

## Quickstart (30 Seconds)

No Python, no Docker, no cloud account, no compilation required.

### Claude Code

```bash
# --tier cloud keeps local-only memories and detected secrets hidden from cloud models
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud
```

### Cursor / Claude Desktop / Codex CLI

Add to `.cursor/mcp.json` or `claude_desktop_config.json` (use `--tier local` for Ollama / llama.cpp, or `--tier cloud` for cloud LLMs):

```json
{
  "mcpServers": {
    "memoweft": {
      "command": "npx",
      "args": [
        "-y",
        "memoweft-mcp",
        "--data-dir",
        "/path/to/.memoweft",
        "--owner",
        "you",
        "--tier",
        "cloud"
      ]
    }
  }
}
```

> **Windows standalone binary**: Grab the 6.96 MB native `.exe` directly from [GitHub Releases (`memoweft-mcp-v3.1.3`)](https://github.com/memoweft/MemoWeft/releases/tag/memoweft-mcp-v3.1.3), or build from Rust source in [`memoweft/M-Weft`](https://github.com/memoweft/M-Weft) (`cargo build --release -p memoweft-mcp`).  
> **Optional local embeddings**: Drop `embeddinggemma-300m-q4` into `<data-dir>/models/embeddinggemma-300m-q4/` for full hybrid search; without it, Memoweft runs out of the box on pure SQLite FTS5 + association graph.

---

## Why Memoweft

- **Zero write-time LLM tax (`$0` write API cost)**  
  Every conversation turn is stored verbatim in one SQLite WAL file. No background LLM burning tokens per message, and no lossy write-time summaries erasing dates, numbers, or changed decisions. _(Local CPU/disk compute still applies; answering uses your chosen model.)_
- **Built assuming Prompt Injection will happen**  
  Exposing `delete_all` to an MCP agent means one poisoned webpage or repo file can wipe years of context. `memoweft-mcp` intentionally locks down to a **9-tool whitelist** (6 read + 3 non-destructive write: append user turn, append tool output, reversible mute). Destructive `delete` / `forget` / `reset` / `export` actions are excluded from MCP.
- **Fail-closed privacy (`--tier local` vs `--tier cloud`)**  
  Every MCP write defaults to `allowCloudRead = false`, built-in secret detection blocks credentials from cloud reads, and a `--tier cloud` server can never be widened to `local` by tool arguments. Share one `.db` file across local and cloud tools without leaking private context.
- **Lean by default, deep on demand**  
  **Standard** (`contextTurns=1`, 9.5k chars) handles daily chats at minimal tokens; **Deep Recall** (`contextTurns=2`, 20k chars, pre-Top-K `excludeSessionIds`, `after`/`before` date bounds, 5-session batch windows) digs deeper when reconstructing complex timelines. Optional **Cognitive Evolution** stays cleanly decoupled as its own layer.

<details>
<summary><strong>See all 9 whitelisted MCP tools & three-layer architecture</strong></summary>

```text
Layer 1 · Evidence Layer (0 Write LLMs)     SQLite WAL + FTS5 + local 300M CPU ONNX + Association Graph
Layer 2 · Cognitive Layer (Optional)        Belief revision, preference evolution, temporary-exception guards
Layer 3 · Active Recall (Standard / Deep)   RecallPacket v3: excludeSessionIds, after/before, ±turns, batch windows
```

| Tool                           | Kind  | What it does                                                                                                    |
| :----------------------------- | :---: | :-------------------------------------------------------------------------------------------------------------- |
| `memoweft_recall`              | Read  | Hybrid recall returning `RecallPacket v3` (`contextTurns`, `charBudget`, `excludeSessionIds`, `after`/`before`) |
| `memoweft_session_window`      | Read  | Ordered turns from 1 session (`sessionId`) or up to 5 sessions in one batch (`sessionIds`)                      |
| `memoweft_list_cognitions`     | Read  | Visible derived cognitions with maturity, confidence, and evidence provenance                                   |
| `memoweft_list_evidence`       | Read  | Visible verbatim evidence turns respecting the active tier                                                      |
| `memoweft_list_events`         | Read  | Visible timeline events (occurred and planned)                                                                  |
| `memoweft_graph`               | Read  | Tier-isolated entities, relationships, and association edges                                                    |
| `memoweft_ingest_user_message` | Write | Append verbatim user evidence (`allowCloudRead` defaults to `false`, idempotent via `originId`)                 |
| `memoweft_ingest_tool_result`  | Write | Append verbatim tool output (`allowCloudRead` defaults to `false`, idempotent via `originId`)                   |
| `memoweft_mute_cognition`      | Write | Reversibly exclude or restore a single cognition from recall (non-destructive)                                  |

</details>

---

## Benchmarks

**Memoweft 3.1.3 achieves 92.0% on LongMemEval-S in Standard mode and 92.8% with Deep Recall, with zero write-time LLM calls.**  
Evaluated on all 500 questions (~48 sessions / ~115k tokens per question, neutral leak-free session IDs) using Gemini Helium (`low` thinking) as the reader and verbatim `gpt-4o-2024-08-06` as the judge, following the original [`LongMemEval`](https://github.com/xiaowu0162/LongMemEval) evaluation protocol. Background memory consolidation was disabled.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1.3-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1.3-longmemeval-light.svg" alt="Memoweft 3.1.3 LongMemEval-S 500/500 Benchmark Results" width="840">
  </picture>
</p>

| Suite & Mode                                    | Reader                |  Write LLM   |            Accuracy            | Highlight                                      |
| :---------------------------------------------- | :-------------------- | :----------: | :----------------------------: | :--------------------------------------------- |
| **LongMemEval-S · Deep Recall** _(On-Demand)_   | `Gemini Helium (low)` | **0 (`$0`)** |    **92.80%** (`464 / 500`)    | **99.6%** gold session hit · **100%** user QA  |
| **LongMemEval-S · Standard** _(Default)_        | `Gemini Helium (low)` | **0 (`$0`)** |    **92.00%** (`460 / 500`)    | **99.4%** gold session hit · lean daily tokens |
| **Chinese Daily (`zh-daily-v1`, 100% offline)** | Local `Qwen4-35B-A3B` | **0 (`$0`)** | **93.3%** Deep / **88.3%** Std | Zero network · `1.99 s / Q` on consumer CPU    |

<details>
<summary><strong>Full 500-question breakdown, paired McNemar audit, 3.1 baseline & 3.2 roadmap</strong></summary>

- **Official 6-Task Macro-Average** (`print_qa_metrics.py`): Standard **91.40%** · Deep Recall **92.47%**.
- **Gold Session Coverage (470 answerable Qs)**: Standard **99.36%** hit / **96.60%** all-gold · Deep Recall **99.57%** hit / **97.23%** all-gold.
- **Paired Standard vs. Deep Recall**: `451` both correct, `27` both failed, `13` Deep fixed, `9` Deep regressed (net `+4`, exact two-sided McNemar `p = 0.5235`). Because the overall delta is not statistically significant at `p < 0.05` while Deep uses `1.43×` input tokens, **Standard remains the default** and **Deep Recall is on-demand**.
- **Prior frozen 3.1 baseline (`gpt-5.5` reader)**: `86.20%` (`431/500`, Macro-6 `85.97%`). Reader models differ between 3.1 and 3.1.3, so we report them side-by-side rather than claiming a single-variable jump.

| Category                    | Count |  Standard (Non-`_abs`)   | Deep Recall (Non-`_abs`) |          Official 6-Task (Std / Deep)           |
| :-------------------------- | :---: | :----------------------: | :----------------------: | :---------------------------------------------: |
| `single-session-user`       |  64   |  **96.88%** (`62 / 64`)  | **100.00%** (`64 / 64`)  |  `97.14%` (`68/70`) / **`100.00%`** (`70/70`)   |
| `knowledge-update`          |  72   |  **98.61%** (`71 / 72`)  |  **97.22%** (`70 / 72`)  |     `98.72%` (`77/78`) / `97.44%` (`76/78`)     |
| `abstention` (`_abs`)       |  30   |  **93.33%** (`28 / 30`)  |  **90.00%** (`27 / 30`)  |        _(folded into the 6 tasks above)_        |
| `temporal-reasoning`        |  127  | **92.13%** (`117 / 127`) | **94.49%** (`120 / 127`) | `92.48%` (`123/133`) / **`93.98%`** (`125/133`) |
| `multi-session`             |  121  | **90.08%** (`109 / 121`) | **90.08%** (`109 / 121`) |   `89.47%` (`119/133`) / `89.47%` (`119/133`)   |
| `single-session-preference` |  30   |  **86.67%** (`26 / 30`)  |  **90.00%** (`27 / 30`)  |   `86.67%` (`26/30`) / **`90.00%`** (`27/30`)   |
| `single-session-assistant`  |  56   |  **83.93%** (`47 / 56`)  |  **83.93%** (`47 / 56`)  |     `83.93%` (`47/56`) / `83.93%` (`47/56`)     |

**What we are fixing next in 3.2**: Out of 25 answerable shared failures, `21` (`84%`) already surfaced every gold session — and our weakest split (`single-session-assistant`, `83.93%`) traced 3 of 8 shared misses to a 500-char opening-assistant truncation in the eval ingest path plus 2 downstream long-assistant truncations. Memoweft 3.2 focuses on lossless turn delivery (tracking turn-level `has_answer` visibility in the reader prompt) and hardening the optional Cognitive Evolution layer.

**Machine-readable artifacts**: [benchmarks/memoweft-3.1.3-longmemeval-s.json](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [benchmarks/memoweft-3.1-longmemeval-s.json](./benchmarks/memoweft-3.1-longmemeval-s.json)

</details>

---

## Meet M-Weft

If you'd rather not wire up MCP configs yourself, we build **[M-Weft（织忆）](https://memoweft.com/)** on top of Memoweft — a ~10 MB pure-Rust local-first personal AI workspace for **Windows** and **Android** with visual memory browsing, automatic secret masking, a 3D memory universe, local file/shell/browser execution, and phone approvals.

> **Clear boundary**: **Memoweft** and **`memoweft-mcp`** (this repo & npm package) are **MIT open-source** and work completely standalone with any MCP client. **M-Weft** is a separate proprietary product built on the same Rust core.

---

## Repositories & Legacy v2 SDK

- **Memoweft 3.x Engine & MCP Source (Rust)**: [`memoweft/M-Weft/crates/weft-memory`](https://github.com/memoweft/M-Weft/tree/main/crates/weft-memory) · [`crates/memoweft-mcp`](https://github.com/memoweft/M-Weft/tree/main/crates/memoweft-mcp)
- **Legacy MemoWeft 2.0 SDK (TypeScript `npm install memoweft` & Python `py/`)**: maintained on `main` & [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) · [v2 Contracts](./docs/V2-CONTRACTS.md)

Licensed under the [MIT License](./LICENSE).
