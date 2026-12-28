<div align="center">

# Memoweft

**Local-first memory that remembers what was said and evolves with understanding.**  
Zero-LLM ingestion · Hybrid local retrieval · Optional background cognitive evolution

[![CI](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml/badge.svg)](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml)
[![LongMemEval-S Standard](https://img.shields.io/badge/LongMemEval--S%20Standard-92.0%25%20%28460%2F500%29-0969da?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![LongMemEval-S Deep Recall](https://img.shields.io/badge/Deep%20Recall-92.8%25%20%28464%2F500%29-1a7f37?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![Write-Time LLM](https://img.shields.io/badge/Write--Time%20LLM-0%20calls%20%28%240%29-24292f?style=flat)](#three-layer-architecture)
[![npm memoweft-mcp](https://img.shields.io/npm/v/memoweft-mcp?label=memoweft-mcp&color=cb3837)](https://www.npmjs.com/package/memoweft-mcp)
[![License: MIT](https://img.shields.io/badge/License-MIT-6e7781.svg)](./LICENSE)

[Website](https://memoweft.com/memoweft.html) · [M-Weft App](https://github.com/memoweft/M-Weft) · [3.1.3 Benchmark JSON](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [3.1 Baseline JSON](./benchmarks/memoweft-3.1-longmemeval-s.json) · [简体中文](./README.zh-CN.md)

</div>

**Memoweft 3.1.3 achieves 92.0% on LongMemEval-S in Standard mode and 92.8% with Deep Recall, with zero write-time LLM calls.**  
Evaluated on all 500 questions using Gemini Helium (`low` thinking) as the reader and `gpt-4o-2024-08-06` as the judge, following the original LongMemEval evaluation protocol. Background memory consolidation was disabled.

Memoweft is the local-first **Living Memory** engine powering [M-Weft（织忆）](https://github.com/memoweft/M-Weft) and the standalone pure-Rust MCP server **`memoweft-mcp`**. Every conversation turn is stored verbatim in a single local SQLite database with FTS5 + local 300M CPU ONNX embeddings — keeping raw evidence, derived cognitions, revisions, permissions, and forget tombstones strictly separated.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1.3-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1.3-longmemeval-light.svg" alt="Memoweft 3.1.3 LongMemEval-S 500/500 Benchmark Results" width="840">
  </picture>
</p>

## Three-Layer Architecture

Even with no generative LLM involved during memory formation, Memoweft provides complete local storage, hybrid indexing, and active recall. Optional background cognitive evolution builds on top of the same raw evidence without mutating or overwriting originals.

```text
Layer 1 · Evidence Layer (Zero-LLM Ingestion)
  User turns ──► SQLite WAL (verbatim turns + FTS5) ──► Local 300M CPU ONNX + Association Graph
                                                                 │
Layer 2 · Cognitive Evolution Layer (Optional Background)        ├──► World Compiler / Belief Revision /
  Temporary-exception protection · Permission intersection       │    Background Reflection (inspectable)
                                                                 ▼
Layer 3 · Active Recall Layer (Standard / Deep Recall)
  LLM Reader ◄── RecallPacket v3 (contextTurns, charBudget, excludeSessionIds, after/before, session_window)
```

| Layer                               | Responsibility                                                                       | Implementation                                                                   |    Generative LLM Required?    | LLM API Cost                                             |
| :---------------------------------- | :----------------------------------------------------------------------------------- | :------------------------------------------------------------------------------- | :----------------------------: | :------------------------------------------------------- |
| **1. Evidence Layer**               | Preserve verbatim turns, metadata, and provenance                                    | Rust + SQLite WAL + FTS5 + local CPU ONNX (`embeddinggemma-300m-q4`)             |             **No**             | **`$0`** _(local CPU/disk compute still applies)_        |
| **2. Cognitive Layer** _(optional)_ | Distill long-term beliefs, preference evolution, temporary exceptions, and revisions | World Compiler + Rust validator + background reflection                          |   Optional (local or cloud)    | Depends on configured model                              |
| **3. Active Recall Layer**          | Retrieve and present intact evidence to answer queries                               | Hybrid ranker + `RecallPacket v3` (`Standard` default / `Deep Recall` on-demand) | Retrieval: No · Answering: Yes | Depends on reader model (`~$0.0102/Q` in 3.1.3 Standard) |

## Benchmarks — LongMemEval-S (500 / 500)

Evaluated on the full 500-question `LongMemEval-S Cleaned` dataset (~48 sessions / ~115k tokens per question, zero pre-filtering, zero skipped items, zero manual verdict overrides), following [`xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py`](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py) and [`print_qa_metrics.py`](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/print_qa_metrics.py).

### Headline Comparison (Frozen Releases)

| Metric                                           | **Memoweft 3.1.3 Standard** _(Default)_ | **Memoweft 3.1.3 Deep Recall** _(On-Demand)_ | Memoweft 3.1 _(Frozen Legacy Baseline)_ |
| :----------------------------------------------- | :-------------------------------------: | :------------------------------------------: | :-------------------------------------: |
| **Overall Accuracy (500 / 500)**                 |        **92.00%** (`460 / 500`)         |           **92.80%** (`464 / 500`)           |          86.20% (`431 / 500`)           |
| **Official 6-Task Macro-Average**                |               **91.40%**                |                  **92.47%**                  |                 85.97%                  |
| **Non-Abstention Accuracy (470 Qs)**             |        **91.91%** (`432 / 470`)         |           **92.98%** (`437 / 470`)           |          86.60% (`407 / 470`)           |
| **Abstention Accuracy (`_abs`, 30 Qs)**          |         **93.33%** (`28 / 30`)          |            **90.00%** (`27 / 30`)            |           80.00% (`24 / 30`)            |
| **Gold Session Hit Rate (470 answerable)**       |        **99.36%** (`467 / 470`)         |           **99.57%** (`468 / 470`)           |          98.94% (`465 / 470`)           |
| **All-Gold Session Coverage (470 answerable)**   |        **96.60%** (`454 / 470`)         |           **97.23%** (`457 / 470`)           |          94.68% (`445 / 470`)           |
| **Write-Time LLM Calls / API Cost**              |          **0 calls (`$0.00`)**          |            **0 calls (`$0.00`)**             |            0 calls (`$0.00`)            |
| **Background Cognitive Evolution**               |                Disabled                 |                   Disabled                   |                Disabled                 |
| **Read Budget (`contextTurns` / chars / tools)** |      `ct=1` · `9,500` · `3` rounds      |        `ct=2` · `20,000` · `6` rounds        |      `ct=0` · `7,600` · `3` rounds      |
| **Avg Reader Input Tokens / Tool Calls**         |         `6,520` · `0.458` calls         |      `9,333` (`1.43×`) · `0.340` calls       |                    —                    |
| **Reader Model**                                 |    `gemini-helium` (`low` thinking)     |       `gemini-helium` (`low` thinking)       |                `gpt-5.5`                |
| **Reader Net Cost (500 Qs total / per Q)**       |      **`$5.08`** (`~$0.0102 / Q`)       |         **`$6.88`** (`~$0.0138 / Q`)         |          `$8.59` (incl. judge)          |
| **Judge Model & Params**                         |   `gpt-4o-2024-08-06` (`T=0, max=10`)   |     `gpt-4o-2024-08-06` (`T=0, max=10`)      |   `gpt-4o-2024-08-06` (`T=0, max=16`)   |

> **Comparison boundary**: Memoweft 3.1 and 3.1.3 used different reader models (`gpt-5.5` vs `gemini-helium`), so the `86.20% → 92.00%` delta reflects both reader and engine improvements rather than a single-variable memory delta. Within 3.1.3, Standard and Deep Recall are strictly paired on the exact same ingested databases, reader model, and judge (`451` both correct, `27` both failed, `13` Deep fixed, `9` Deep regressed, net `+4`, exact two-sided McNemar `p = 0.5235`).

### Per-Category Breakdown (Memoweft 3.1.3)

| Category                    | Count | Standard (Non-`_abs` Split) | Deep Recall (Non-`_abs` Split) |        Official 6-Task (Standard / Deep)        |
| :-------------------------- | :---: | :-------------------------: | :----------------------------: | :---------------------------------------------: |
| `single-session-user`       |  64   |   **96.88%** (`62 / 64`)    |    **100.00%** (`64 / 64`)     |  `97.14%` (`68/70`) / **`100.00%`** (`70/70`)   |
| `knowledge-update`          |  72   |   **98.61%** (`71 / 72`)    |     **97.22%** (`70 / 72`)     |     `98.72%` (`77/78`) / `97.44%` (`76/78`)     |
| `abstention` (`_abs`)       |  30   |   **93.33%** (`28 / 30`)    |     **90.00%** (`27 / 30`)     |        _(folded into the 6 tasks above)_        |
| `temporal-reasoning`        |  127  |  **92.13%** (`117 / 127`)   |    **94.49%** (`120 / 127`)    | `92.48%` (`123/133`) / **`93.98%`** (`125/133`) |
| `multi-session`             |  121  |  **90.08%** (`109 / 121`)   |    **90.08%** (`109 / 121`)    |   `89.47%` (`119/133`) / `89.47%` (`119/133`)   |
| `single-session-preference` |  30   |   **86.67%** (`26 / 30`)    |     **90.00%** (`27 / 30`)     |   `86.67%` (`26/30`) / **`90.00%`** (`27/30`)   |
| `single-session-assistant`  |  56   |   **83.93%** (`47 / 56`)    |     **83.93%** (`47 / 56`)     |     `83.93%` (`47/56`) / `83.93%` (`47/56`)     |

**Multi-session accuracy by required gold session count (`121` non-`_abs` questions):**

- **2 sessions (75 Qs)**: Standard **97.33%** (`73/75`) · Deep Recall **96.00%** (`72/75`)
- **3 sessions (24 Qs)**: Standard **79.17%** (`19/24`) · Deep Recall **87.50%** (`21/24`)
- **4 sessions (16 Qs)**: Standard **75.00%** (`12/16`) · Deep Recall **75.00%** (`12/16`)
- **5 sessions (6 Qs)**: Standard **83.33%** (`5/6`) · Deep Recall **66.67%** (`4/6`)

### Protocol, Audit & Offline Suite

- **Anti-leakage**: All session IDs are remapped to neutral `session_001..session_NNN` before ingest; no raw dataset prefixes were found in saved answers, previews, or tool logs.
- **Verbatim judge**: `gpt-4o-2024-08-06`, `temperature = 0.0`, `max_tokens = 10` (max observed completion length across all 1,000 verdicts: `2` tokens; total judge cost `$0.5203`).
- **Cost boundary**: Zero write-time LLM calls means `$0` write-time LLM API fees; local CPU/disk indexing and cloud reader/judge API costs still apply.
- **100% offline Chinese daily suite (`zh-daily-v1`, 60 Qs, local `Qwen4-35B-A3B`)**: Standard **88.3%** (`53/60`) · Deep Recall **93.3%** (`56/60`), zero network calls.
- **Machine-readable results**: [benchmarks/memoweft-3.1.3-longmemeval-s.json](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [benchmarks/memoweft-3.1-longmemeval-s.json](./benchmarks/memoweft-3.1-longmemeval-s.json)

## Quickstart — Pure-Rust MCP Server (`memoweft-mcp`)

`memoweft-mcp` is a single native Rust binary exposing a strict **9-tool stdio MCP whitelist** (6 read tools + 3 non-destructive write tools) compatible with Claude Code, Claude Desktop, Cursor, Codex CLI, and local LLM hosts.

- **Security by default**: Destructive operations (`delete`, `forget`, `reset`, `export`) are excluded from the MCP surface; all MCP writes default to `allowCloudRead = false`; `--tier cloud` enforces fail-closed privacy isolation; `stdout` carries 100% pure JSON-RPC 2.0 traffic.
- **3.1.3 read-time primitives**: `memoweft_recall` supports `contextTurns` (`0..=2`, default `1`), `charBudget` (`4000..=28000`, default `9500`, e.g. `20000` for Deep Recall), `excludeSessionIds`, and inclusive `after` / `before` recorded-date bounds; `memoweft_session_window` supports batch reading up to 5 sessions per call.

```bash
# Instant zero-compile setup via npm (downloads & SHA-256 verifies prebuilt binary; Windows x64 ready)
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud

# Or build from source on any OS (Windows / macOS / Linux, requires Rust toolchain)
git clone https://github.com/memoweft/M-Weft.git
cd M-Weft
cargo build --release -p memoweft-mcp
```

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
        "local"
      ]
    }
  }
}
```

| Tool                           | Kind  | Purpose                                                                                                         |
| :----------------------------- | :---: | :-------------------------------------------------------------------------------------------------------------- |
| `memoweft_recall`              | Read  | Hybrid recall returning `RecallPacket v3` (`contextTurns`, `charBudget`, `excludeSessionIds`, `after`/`before`) |
| `memoweft_session_window`      | Read  | Ordered turn window for 1 session (`sessionId`) or batch up to 5 (`sessionIds`)                                 |
| `memoweft_list_cognitions`     | Read  | Visible cognitions with maturity, confidence, and evidence provenance                                           |
| `memoweft_list_evidence`       | Read  | Visible verbatim evidence turns respecting the active tier                                                      |
| `memoweft_list_events`         | Read  | Visible timeline events (occurred and planned)                                                                  |
| `memoweft_graph`               | Read  | Tier-isolated entities, relationships, and association edges                                                    |
| `memoweft_ingest_user_message` | Write | Append verbatim user evidence (`allowCloudRead` defaults to `false`)                                            |
| `memoweft_ingest_tool_result`  | Write | Append verbatim tool output (`allowCloudRead` defaults to `false`)                                              |
| `memoweft_mute_cognition`      | Write | Reversible mute on a cognition (non-destructive)                                                                |

## Mode Guide & Next in 3.2

| Mode                                | Recommended Use                                                         | Policy                         |
| :---------------------------------- | :---------------------------------------------------------------------- | :----------------------------- |
| **Standard** (`ct=1`, 9.5k chars)   | Daily chat, coding memory, automatic recall                             | **Default**                    |
| **Deep Recall** (`ct=2`, 20k chars) | Long timelines, multi-session audits, explicit deep lookup              | **On-demand**                  |
| **Cognitive Evolution**             | Long-term persona, belief updates, temporary exceptions, plans vs facts | **Independent optional layer** |

**What we are tackling next in Memoweft 3.2** (keeping 3.1.3 frozen as our published baseline):

1. **Lossless evidence delivery (`single-session-assistant` & long turns)**: Post-audit inspection of the 27 shared failures showed that `21 / 25` answerable shared failures already surfaced all gold sessions, and 3 of the 8 shared `single-session-assistant` failures came from a 500-char `precedingAi` truncation boundary in the eval ingest adapter (with 2 more long assistant turns truncated downstream). 3.2 will audit every storage-to-reader truncation boundary and track turn-level `has_answer` visibility in the reader prompt.
2. **Independent Cognitive Evolution**: Harden background belief revision, temporary-exception protection, permission intersection inheritance, and inspectable/reversible revisions without crowding out raw evidence.

## Repositories & Legacy v2 SDK

| Component                             | Version                        | Stack                               | Location                                                                                                                                                                                            |
| :------------------------------------ | :----------------------------- | :---------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Memoweft** (Memory Engine + MCP)    | **3.1.3** _(frozen benchmark)_ | Rust + SQLite + Local ONNX          | [`memoweft/M-Weft/crates/weft-memory`](https://github.com/memoweft/M-Weft/tree/main/crates/weft-memory) · [`crates/memoweft-mcp`](https://github.com/memoweft/M-Weft/tree/main/crates/memoweft-mcp) |
| **M-Weft（织忆）** (Desktop & Mobile) | Active                         | Pure Rust + Tauri / Android Compose | [`memoweft/M-Weft`](https://github.com/memoweft/M-Weft)                                                                                                                                             |
| **MemoWeft 2.0** (Legacy SDK)         | `2.0.0` _(maintenance)_        | TypeScript (`npm`) + Python (`py/`) | This repository (`main` & [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) branch)                                                                                                              |

Legacy v2 TypeScript (`npm install memoweft`) and Python Hermes provider (`py/`) remain intact for existing integrations. See [docs/V2-CONTRACTS.md](./docs/V2-CONTRACTS.md) for v2 contracts.

## License

Licensed under the [MIT License](./LICENSE).
