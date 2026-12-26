<div align="center">

# Memoweft

**Local-first long-term memory engine for AI agents — Rust, SQLite, and local CPU ONNX, with `$0` write-time LLM cost.**

[![CI](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml/badge.svg)](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml)
[![LongMemEval_S](https://img.shields.io/badge/LongMemEval__S-86.20%25%20%28431%2F500%29-1a7f37?style=flat)](./benchmarks/memoweft-3.1-longmemeval-s.json)
[![npm](https://img.shields.io/npm/v/memoweft?label=npm%20v2&color=0969da)](https://www.npmjs.com/package/memoweft)
[![License: MIT](https://img.shields.io/badge/License-MIT-6e7781.svg)](./LICENSE)

[Website](https://memoweft.com/) · [M-Weft App](https://github.com/memoweft/M-Weft) · [Full Benchmark Report](https://github.com/memoweft/M-Weft/blob/memoweft-3.1-baseline/docs/benchmarks/memoweft-3.1-longmemeval-s.md) · [Raw JSON](./benchmarks/memoweft-3.1-longmemeval-s.json) · [简体中文](./README.zh-CN.md)

</div>

Memoweft is the **Living Memory** engine behind [M-Weft（织忆）](https://github.com/memoweft/M-Weft). It stores raw conversation evidence, derived cognitions, revisions, and forget tombstones in a single local SQLite database — without sending user history to cloud vector databases or running write-time LLM summarization on every turn.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1-longmemeval-light.svg" alt="Memoweft 3.1 LongMemEval_S 500/500 Benchmark Results" width="840">
  </picture>
</p>

## Benchmarks — LongMemEval_S (500 / 500)

Frozen baseline for **Memoweft 3.1** (`Rust + SQLite WAL/FTS5 + local 300M CPU ONNX embeddinggemma-300m-q4`), evaluated on the full 500-question `LongMemEval_S Cleaned` dataset (~48 sessions / ~115k tokens per question, zero pre-filtering).

### Headline Metrics

| Metric                                         |       Memoweft 3.1        | Notes                                                     |
| :--------------------------------------------- | :-----------------------: | :-------------------------------------------------------- |
| **Overall Accuracy (Micro, 500/500)**          | **86.20%** (`431 / 500`)  | All 500 questions scored; 0 skipped, 0 overrides          |
| **Official 6-Task Macro-Average**              |        **85.97%**         | `print_qa_metrics.py` definition                          |
| **Abstention Accuracy (`_abs`)**               |  **80.00%** (`24 / 30`)   | Unanswerable questions                                    |
| **Gold Session Hit Rate (470 answerable)**     | **98.94%** (`465 / 470`)  | Initial Top-8: `97.23%` (`457 / 470`)                     |
| **All-Gold Session Coverage (470 answerable)** | **94.68%** (`445 / 470`)  | Initial Top-8: `89.15%` (`419 / 470`)                     |
| **Any Gold Evidence Surfaced**                 | **99.79%** (`469 / 470`)  | Only 1 total recall miss out of 500 (`1c0ddc50`)          |
| **Write-Time (Ingestion) LLM Cost**            |         **$0.00**         | Zero LLM calls during ingest; pure local Rust + CPU ONNX  |
| **Query + Judge API Cost (500 Qs total)**      | **$9.20** (`$0.0184` / Q) | `$8.59` with prompt-cache discount (`gpt-5.5` + `gpt-4o`) |

### Per-Category Breakdown

| Task Category                    | Official 6-Task (incl. `_abs`)  |     Non-`_abs` Split     |
| :------------------------------- | :-----------------------------: | :----------------------: |
| `single-session-user`            |     **98.57%** (`69 / 70`)      |  **98.44%** (`63 / 64`)  |
| `single-session-assistant`       |     **92.86%** (`52 / 56`)      |  **92.86%** (`52 / 56`)  |
| `knowledge-update`               |     **89.74%** (`70 / 78`)      |  **91.67%** (`66 / 72`)  |
| `temporal-reasoning`             |    **86.47%** (`115 / 133`)     | **87.40%** (`111 / 127`) |
| `multi-session`                  |    **78.20%** (`104 / 133`)     | **77.69%** (`94 / 121`)  |
| `single-session-preference`      |     **70.00%** (`21 / 30`)      |  **70.00%** (`21 / 30`)  |
| `abstention` (`_abs` standalone) | _(folded into raw tasks above)_ |  **80.00%** (`24 / 30`)  |

### Latency, Tooling & Protocol

- **Anti-leakage**: All haystack session IDs (`answer_*`, `ultrachat_*`, `sharegpt_*`) were stripped and renamed sequentially to `session_001..session_NNN` (`owner=eval-000..499`) before ingest. Verified 0 leaks across all 500 questions.
- **Judge**: Exact verbatim `get_anscheck_prompt` from `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py` on `gpt-4o-2024-08-06` (`temperature=0.0`, `max_tokens=16`).
- **Active recall channel**: Reader model (`gpt-5.5`) invoked `memory_search` / `session_window` on `25.80%` (`129 / 500`) of questions (avg `0.58` tool calls/Q; `tools=0` accuracy `90.84%`, `tools>0` accuracy `72.87%`).
- **Local CPU timing (4 concurrent workers)**: `ingest_sec` avg `0.96s` per ~48-session haystack; `recall_ms` isolated min `114.58ms` (avg `393.61ms` under 4x concurrent CPU ONNX indexing); total wall time `4h 24m` for 500/500.
- **Machine-readable artifacts**:
  - Summary JSON + 7-dimension taxonomy (in this repo): [benchmarks/memoweft-3.1-longmemeval-s.json](./benchmarks/memoweft-3.1-longmemeval-s.json)
  - Full 500-question audit log (`results.jsonl`): [memoweft/M-Weft (`memoweft-3.1-baseline`)](https://github.com/memoweft/M-Weft/tree/memoweft-3.1-baseline/eval/longmemeval-s)
  - Full error analysis report: [memoweft-3.1-longmemeval-s.md](https://github.com/memoweft/M-Weft/blob/memoweft-3.1-baseline/docs/benchmarks/memoweft-3.1-longmemeval-s.md)

## Architecture

```text
User turns ──► SQLite WAL (raw evidence + episodes + FTS5) ──► Local CPU ONNX (300M Q4) + Association Graph
                                                                        │
Answer ◄── LLM Reader ◄── memory_search / session_window ◄── Hybrid Ranker (BM25 + vector + graph + recency)
```

- **Zero write-time LLM tax**: Unlike cloud memory services that run multi-pass LLM graph extraction or summarization on every turn, Memoweft writes verbatim turns locally at `$0` LLM cost and indexes them with SQLite FTS5 + local 300M quantized CPU embeddings (`embeddinggemma-300m-q4`).
- **Two-stage active memory channel**: First-pass hybrid recall returns ranked excerpts and candidate session IDs. Only when a question spans multiple sessions or surrounding turns does the model open `session_window(sessionId)` to read ordered history.
- **Evidence-first Living Memory**: Raw evidence, derived cognitions, revisions, and forget tombstones remain distinct records, with local/cloud privacy tiers and atomic cascade forgetting.

## Reproducing the 500/500 Baseline

```bash
git clone --branch memoweft-3.1-baseline https://github.com/memoweft/M-Weft.git
cd M-Weft
cargo build --release -p weft-bench

# Offline verification of the frozen 500/500 results (0 API cost):
python eval/longmemeval-s/analyze_longmemeval_s_500.py \
  --jsonl eval/longmemeval-s/baselines/memoweft-3.1/results.jsonl \
  --out /tmp/memoweft_3.1_check.json

# Full end-to-end re-run (requires longmemeval_s_cleaned.json and OPENAI_API_KEY):
python eval/longmemeval-s/run_longmemeval_s_500.py \
  --dataset /path/to/longmemeval_s_cleaned.json \
  --data-dir /path/to/mweft-runtime-data \
  --model gpt-5.5 --judge-model gpt-4o-2024-08-06 --workers 4
```

## Repositories & Versions

| Component                             | Version                     | Stack                               | Location                                                                                                |
| :------------------------------------ | :-------------------------- | :---------------------------------- | :------------------------------------------------------------------------------------------------------ |
| **Memoweft** (Memory Engine)          | **3.1** _(frozen baseline)_ | Rust + SQLite + Local ONNX          | [`memoweft/M-Weft/crates/weft-memory`](https://github.com/memoweft/M-Weft/tree/main/crates/weft-memory) |
| **M-Weft（织忆）** (Desktop & Mobile) | Active                      | Rust + Tauri / Android Compose      | [`memoweft/M-Weft`](https://github.com/memoweft/M-Weft)                                                 |
| **MemoWeft 2.0** (Legacy SDK)         | `2.0.0` _(maintenance)_     | TypeScript (`npm`) + Python (`py/`) | This repository (`main` & [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) branch)                  |

## Next: Memoweft 3.2

Error analysis of all 69 failures in the 500-question run showed that **51 of 63 answerable failures already had every gold session surfaced**. Memoweft 3.2 keeps the same local 300M ONNX + SQLite footprint and focuses on four structural read-time upgrades:

1. **Chronological presentation after relevance ranking** to eliminate stale-fact primacy errors on `knowledge-update` and `temporal-reasoning`.
2. **Explicit source separation** between user-confirmed facts and prior assistant suggestions/estimates.
3. **Query-centered session previews and multi-session batch `session_window`** for `multi-session` counting and aggregation.
4. **Sentence-boundary excerpt snapping** within fixed token budgets, plus standalone pure-Rust crate & MCP Server packaging.

## Legacy MemoWeft 2.0 (TypeScript & Python)

All existing TypeScript (`npm install memoweft`), MCP server (`packages/mcp-server`), AI SDK / Claude Agent SDK / Mastra adapters, and Python Hermes provider (`py/`, exposing `memoweft` in `hermes_agent.memory_providers`) remain intact on `main` and archived on the [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) branch.

```bash
npm install memoweft
```

Node 24 uses the built-in SQLite driver; Node 20 and Node 22 use optional `better-sqlite3`. For the full MemoWeft 2.0 contract specification, restart recovery, and observed source lifecycle, see [docs/V2-CONTRACTS.md](./docs/V2-CONTRACTS.md).

## License

Licensed under the [MIT License](./LICENSE).
