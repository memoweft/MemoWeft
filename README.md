<div align="center">

# Memoweft

**Persistent local AI memory engine & MCP server — pure Rust, single SQLite file, zero write-time LLM calls on the default evidence layer, and reproducible 92.8% LongMemEval-S.**

[![CI](https://github.com/memoweft/MemoWeft/actions/workflows/ci.yml/badge.svg)](https://github.com/memoweft/MemoWeft/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/memoweft-mcp?label=memoweft-mcp&color=cb3837&style=flat)](https://www.npmjs.com/package/memoweft-mcp)
[![LongMemEval-S](https://img.shields.io/badge/LongMemEval--S-92.0%25%20Std%20%7C%2092.8%25%20Deep-1a7f37?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![Write-Time LLM](https://img.shields.io/badge/Evidence%20Write%20LLM-0%20calls%20%28%240%29-24292f?style=flat)](#why-memoweft)
[![License: MIT](https://img.shields.io/badge/License-MIT-0969da?style=flat)](./LICENSE)

[Quickstart (30s)](#quickstart-30-seconds) · [Build From Source](#build-from-source) · [Reproducible Benchmarks](#benchmarks) · [Architecture](#architecture) · [M-Weft App](https://github.com/memoweft/M-Weft) · [简体中文](./README.zh-CN.md)

</div>

<p align="center">
  <img src="./assets/arch-vs-traditional.jpg" alt="Traditional Memory Stack vs Memoweft 3.1.3" width="840">
</p>

Most AI coding agents forget everything when you start a new session or switch tools. Most memory layers require Python, Docker, a vector database, and an LLM extraction call on every turn — slow, costly, and lossy when write-time summaries drop exact dates, numbers, or changed decisions.

**Memoweft** is written in **pure Rust** (`crates/`): it stores verbatim turns in **one local SQLite WAL file** (`FTS5` + optional local 300M CPU ONNX embeddings + association graph) with **zero write-time LLM calls on the default evidence layer**, and exposes structured read-time retrieval over a security-hardened **MCP server (`memoweft-mcp`)**.

---

## Quickstart (30 Seconds)

No Python, no Docker, no cloud account required.

### Claude Code

```bash
# 1. Register the pure-Rust MCP server (--tier cloud hides local-only memories & detected secrets)
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud

# 2. (Optional) Auto-save every prompt past Claude Code's 30-day session limit + install recall Skill
node integrations/claude-code/install.mjs
```

> **Never lose conversations after 30 days**: [`integrations/claude-code/`](./integrations/claude-code/README.md) ships a zero-dependency `UserPromptSubmit` hook (non-blocking, empty stdout, idempotent `originId`, automatic secret downgrade to local-only) plus a `SKILL.md` for Standard / Deep Recall.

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

### Enable Full Hybrid Semantic Recall (Optional, 1 Command)

Out of the box (zero model downloads), `memoweft-mcp` runs in **Lexical Mode** (pure SQLite FTS5 + association graph): instant setup for keywords, project/branch names, ports, dates, and entities, but it will not match zero-lexical-overlap paraphrases (e.g. searching *"audit frequency"* against *"weekly health check"*).

To enable the full **Hybrid Mode** (SQLite FTS5 + local 300M CPU ONNX `embeddinggemma-300m-q4`, ~217 MB, SHA-256 verified, used in the 92.8% LongMemEval-S benchmark):

```bash
# Downloads embeddinggemma-300m-q4 (model_q4.onnx + model_q4.onnx_data + tokenizer.json)
# and ONNX Runtime v1.24.4 into <data-dir>/models/embeddinggemma-300m-q4/
npx -y memoweft-mcp setup-embeddings --data-dir "$HOME/.memoweft"

# Optional mirror (e.g. mainland China): pass --hf-endpoint https://hf-mirror.com
```

---

## Build From Source

Every crate in this repository is pure cross-platform Rust under the **MIT License**:

```bash
# Run the full test suite (weft-core, weft-storage, weft-memory, memoweft-mcp, memoweft-bench)
cargo test --workspace

# Build the standalone MCP server binary (~7 MB stripped)
cargo build --release -p memoweft-mcp

# Build the evaluation bridge for reproducing LongMemEval-S
cargo build --release -p memoweft-bench
```

Prebuilt release binaries are also published on [GitHub Releases](https://github.com/memoweft/MemoWeft/releases).

---

## Why Memoweft

- **Zero write-time LLM calls on Layer 1 (Evidence)**  
  Verbatim turns are stored and indexed locally in SQLite WAL with `$0` write-time LLM API cost (local CPU/disk compute applies). Optional **Layer 2 (Cognitive Evolution)** is decoupled and disabled by default — enabling Layer 2 cognitive distillation/revision invokes a configured LLM.
- **Prompt-injection resilient 9-tool MCP whitelist**  
  `memoweft-mcp` intentionally exposes **6 read tools + 3 non-destructive write tools** (`ingest_user_message`, `ingest_tool_result`, reversible `mute_cognition`). Destructive `delete` / `forget` / `reset` / `export` operations are excluded from MCP so a poisoned webpage or file cannot wipe your history.
- **Fail-closed privacy (`--tier local` vs `--tier cloud`)**  
  MCP writes default to `allowCloudRead = false`, built-in secret detection blocks credentials from cloud reads, and a `--tier cloud` server cannot be widened to `local` via tool arguments.
- **Lean by default, deep on demand**  
  **Standard** (`contextTurns=1`, 9.5k chars) keeps daily token budgets low; **Deep Recall** (`contextTurns=2`, 20k chars, pre-Top-K `excludeSessionIds`, `after`/`before` date filters, 5-session batch windows) expands recall when reconstructing multi-session timelines.

---

## Architecture

```text
crates/
├── weft-core        Memory domain types, quality gates, retention curves, secret detection & crypto
├── weft-storage     Unified SQLite WAL + FTS5 schema & durable persistence
├── weft-memory      Memoweft 3.1.3 engine: hybrid FTS5/ONNX recall, association graph, cognitive layer
├── memoweft-mcp     Standalone 9-tool whitelisted MCP stdio server (~7 MB binary)
└── memoweft-bench   Standalone JSONL stdio evaluation bridge for benchmark reproduction
packages/
└── memoweft-mcp     Zero-config `npx -y memoweft-mcp` launcher
integrations/
└── claude-code      Zero-dep `UserPromptSubmit` auto-save hook, `SKILL.md`, idempotent installer & tests
benchmarks/
├── memoweft-3.1.3-longmemeval-s.json      Frozen 500-Q aggregate scorecard & paired McNemar stats
└── longmemeval-s/
    ├── v3.1.3/predictions_paired.jsonl    All 500 paired predictions, tool traces & recall latency
    ├── v3.1.3/judge_gpt4o_official.jsonl  All 500 verbatim gpt-4o-2024-08-06 verdicts
    ├── eval_lme500_v313.py                End-to-end paired evaluation runner
    └── judge_lme500_official.py           Verbatim LongMemEval official judge script
```

<details>
<summary><strong>All 9 whitelisted MCP tools</strong></summary>

| Tool | Kind | Purpose |
| :--- | :---: | :--- |
| `memoweft_recall` | Read | Hybrid recall returning `RecallPacket v3` (`contextTurns`, `charBudget`, `excludeSessionIds`, `after`/`before`) |
| `memoweft_session_window` | Read | Ordered turns from 1 session (`sessionId`) or up to 5 sessions in one batch (`sessionIds`) |
| `memoweft_list_cognitions` | Read | Visible derived cognitions with maturity, confidence, and evidence provenance |
| `memoweft_list_evidence` | Read | Visible verbatim evidence turns respecting the active privacy tier |
| `memoweft_list_events` | Read | Visible timeline events (occurred and planned) |
| `memoweft_graph` | Read | Tier-isolated entities, relationships, and association edges |
| `memoweft_ingest_user_message` | Write | Append verbatim user evidence (`allowCloudRead` defaults to `false`, idempotent via `originId`) |
| `memoweft_ingest_tool_result` | Write | Append verbatim tool output (`allowCloudRead` defaults to `false`, idempotent via `originId`) |
| `memoweft_mute_cognition` | Write | Reversibly exclude or restore a single cognition from recall (non-destructive) |

</details>

---

## Benchmarks

Evaluated on all **500 questions** of `LongMemEval-S Cleaned` (~48 sessions / ~115k tokens per question, neutral `session_001..` IDs) with **0 write-time LLM calls** (`cognitiveEvolution: "disabled"`), **Hybrid Mode enabled** (SQLite FTS5 + optional local 300M CPU ONNX `embeddinggemma-300m-q4`), `gemini-helium` (`low` thinking) as reader, and verbatim **`gpt-4o-2024-08-06`** (`temperature=0, max_tokens=10`) following [`xiaowu0162/LongMemEval`](https://github.com/xiaowu0162/LongMemEval).

> **Retrieval mode boundary**: The `92.0%` / `92.8%` scores below run with the optional local ONNX embedding model enabled (`npx -y memoweft-mcp setup-embeddings`). Without ONNX, Memoweft runs out of the box on pure SQLite FTS5 + association graph — reliable for lexical/entity matches, but not intended for zero-lexical-overlap semantic paraphrases.

**Every single prediction, tool trace, official judge verdict, and evaluation script is published in [`benchmarks/longmemeval-s/`](./benchmarks/longmemeval-s/README.md) for independent auditing and reproduction.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1.3-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1.3-longmemeval-light.svg" alt="Memoweft 3.1.3 LongMemEval-S 500/500 Benchmark Results" width="840">
  </picture>
</p>

| Mode | Write LLM | Overall (500 Qs) | Official 6-Task Macro | Gold Session Hit (470) | All-Gold Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard** _(Default, `ct=1`, 9.5k)_ | **0 (`$0`)** | **92.00%** (`460/500`) | **91.40%** | **99.36%** (`467/470`) | **96.60%** (`454/470`) |
| **Deep Recall** _(On-Demand, `ct=2`, 20k)_ | **0 (`$0`)** | **92.80%** (`464/500`) | **92.47%** | **99.57%** (`468/470`) | **97.23%** (`457/470`) |

- **Paired Standard vs. Deep Recall**: `451` both correct, `27` both failed, `13` Deep fixed, `9` Deep regressed (net `+4`, exact two-sided McNemar `p = 0.5235`). Because the overall delta is not statistically significant at `p < 0.05` while Deep uses `1.43×` input tokens, **Standard stays default** and **Deep Recall is on-demand**.
- **Full data & reproduction guide**: [`benchmarks/memoweft-3.1.3-longmemeval-s.json`](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [`benchmarks/longmemeval-s/README.md`](./benchmarks/longmemeval-s/README.md).

---

## Powered Application

Memoweft is the open-source memory engine inside **[M-Weft](https://github.com/memoweft/M-Weft)** — a local-first pure-Rust personal AI workspace for Windows and Android ([memoweft.com](https://memoweft.com)).

## License

[MIT](./LICENSE)
