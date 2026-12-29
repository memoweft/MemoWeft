# Reproducing Memoweft 3.1.3 on LongMemEval-S (500 / 500)

This directory contains the complete per-question audit logs, official `gpt-4o-2024-08-06` verdicts, and standalone evaluation scripts for the **Memoweft 3.1.3** paired LongMemEval-S benchmark (**92.00% Standard / 92.80% Deep Recall**).

## Published Artifacts

| File | Description |
| --- | --- |
| [`../memoweft-3.1.3-longmemeval-s.json`](../memoweft-3.1.3-longmemeval-s.json) | Frozen aggregate scorecard, 6-task official macro average, 7-category breakdown, and paired McNemar audit (`p = 0.5235`) |
| [`v3.1.3/predictions_paired.jsonl`](v3.1.3/predictions_paired.jsonl) | All 500 paired predictions (Standard + Deep Recall), tool traces, recall latency, gold-session coverage, and token usage |
| [`v3.1.3/judge_gpt4o_official.jsonl`](v3.1.3/judge_gpt4o_official.jsonl) | All 500 verbatim `gpt-4o-2024-08-06` (`temperature=0, max_tokens=10`) judge verdicts for both arms |
| [`eval_lme500_v313.py`](eval_lme500_v313.py) | Standalone paired runner driving the unmodified Rust engine via `memoweft-bench --eval-stdio` |
| [`judge_lme500_official.py`](judge_lme500_official.py) | Standalone official `gpt-4o-2024-08-06` auditor matching `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py` verbatim |
| [`official_lme_judge.py`](official_lme_judge.py) | Verbatim `get_anscheck_prompt()` and budget-guarded OpenAI-compatible judge client |

## 1. Offline Verification (Zero API Cost)

You can independently verify the published accuracy, 6-task macro average, and paired McNemar stats directly from [`v3.1.3/judge_gpt4o_official.jsonl`](v3.1.3/judge_gpt4o_official.jsonl):

```bash
python3 -c '
import json
rows = [json.loads(l) for l in open("benchmarks/longmemeval-s/v3.1.3/judge_gpt4o_official.jsonl", encoding="utf-8") if l.strip()]
std = sum(1 for r in rows if r["standard"]["ok"])
deep = sum(1 for r in rows if r["deep"]["ok"])
fixed = sum(1 for r in rows if not r["standard"]["ok"] and r["deep"]["ok"])
regressed = sum(1 for r in rows if r["standard"]["ok"] and not r["deep"]["ok"])
print(f"Total={len(rows)}  Standard={std}/500 ({std/5:.2f}%)  Deep={deep}/500 ({deep/5:.2f}%)  fixed={fixed}  regressed={regressed}")
'
```

## 2. Full End-to-End Reproduction

### Step A — Build the Rust evaluation bridge

```bash
cargo build --release -p memoweft-bench
```

### Step B — Download `longmemeval_s_cleaned.json`

Download `longmemeval_s_cleaned.json` from the official [`xiaowu0162/LongMemEval`](https://github.com/xiaowu0162/LongMemEval) dataset release (e.g. to `benchmarks/longmemeval-s/datasets/longmemeval_s_cleaned.json`).

Optional local embeddings: place `embeddinggemma-300m-q4` (ONNX + tokenizer) and `onnxruntime` dynamic library under `<models-dir>/models/embeddinggemma-300m-q4/` for full hybrid search. Without it, Memoweft runs on pure SQLite FTS5 + association graph.

### Step C — Run the paired benchmark (Standard + Deep Recall)

```bash
export GEMINI_API_KEY="your-key"
python3 benchmarks/longmemeval-s/eval_lme500_v313.py \
  --bin ./target/release/memoweft-bench \
  --dataset benchmarks/longmemeval-s/datasets/longmemeval_s_cleaned.json \
  --models-dir ./path/to/models-root \
  --limit 500 \
  --workers 4 \
  --out-jsonl benchmarks/longmemeval-s/work/predictions_paired.jsonl \
  --out-summary benchmarks/longmemeval-s/work/summary.json
```

### Step D — Audit with the official verbatim `gpt-4o-2024-08-06` judge

```bash
export OPENAI_API_KEY="your-key"
python3 benchmarks/longmemeval-s/judge_lme500_official.py \
  --input benchmarks/longmemeval-s/work/predictions_paired.jsonl \
  --output benchmarks/longmemeval-s/work/judge_gpt4o_official.jsonl \
  --report benchmarks/longmemeval-s/work/report.json
```

## Protocol Notes

- **Write-time LLM calls**: `0` (`cognitiveEvolution: "disabled"`). Every conversation turn is ingested verbatim into SQLite WAL + FTS5 + optional local 300M CPU ONNX.
- **Anti-leakage**: Raw dataset session IDs are remapped to neutral `session_001..session_NNN` before ingest; owner IDs are strictly neutral (`eval-000..eval-499`).
- **Arm isolation**: Each question ingests its haystack once, then clones two independent SQLite DBs (`std.db` and `deep.db`) so access/salience updates never leak between Standard and Deep Recall.
- **Cost transparency**: Zero write-time LLM API calls; local CPU/storage compute applies during indexing/retrieval, and cloud API calls apply during reading and judging.
