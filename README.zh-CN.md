<div align="center">

# Memoweft

**面向 AI 智能体的本地优先长期记忆引擎 — Rust + SQLite + 本地 CPU ONNX，写入阶段 `$0` 大模型开销。**

[![CI](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml/badge.svg)](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml)
[![LongMemEval_S](https://img.shields.io/badge/LongMemEval__S-86.20%25%20%28431%2F500%29-1a7f37?style=flat)](./benchmarks/memoweft-3.1-longmemeval-s.json)
[![npm](https://img.shields.io/npm/v/memoweft?label=npm%20v2&color=0969da)](https://www.npmjs.com/package/memoweft)
[![License: MIT](https://img.shields.io/badge/License-MIT-6e7781.svg)](./LICENSE)

[官网](https://memoweft.com/) · [M-Weft 客户端](https://github.com/memoweft/M-Weft) · [完整评测报告](https://github.com/memoweft/M-Weft/blob/memoweft-3.1-baseline/docs/benchmarks/memoweft-3.1-longmemeval-s.md) · [原始 JSON](./benchmarks/memoweft-3.1-longmemeval-s.json) · [English](./README.md)

</div>

Memoweft 是个人 AI 工作空间 [M-Weft（织忆）](https://github.com/memoweft/M-Weft) 内置的 **Living Memory** 长期记忆引擎。它把对话原始证据、派生认知、修订链和遗忘墓碑统一保存在单文件本地 SQLite 中，不依赖云端向量库，写入阶段也无需逐轮烧大模型做摘要。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1-longmemeval-light.svg" alt="Memoweft 3.1 LongMemEval_S 500/500 评测结果" width="840">
  </picture>
</p>

## 评测基线 — LongMemEval_S（全量 500 / 500）

**Memoweft 3.1**（`Rust + SQLite WAL/FTS5 + 本地 300M CPU ONNX embeddinggemma-300m-q4`）在完整 500 题 `LongMemEval_S Cleaned`（每题约 48 场会话、约 115k tokens，零预过滤）上的冻结基线：

### 核心指标

| 指标                                       |        Memoweft 3.1         | 说明                                             |
| :----------------------------------------- | :-------------------------: | :----------------------------------------------- |
| **总准确率（Micro，500/500）**             |  **86.20%**（`431 / 500`）  | 500 题全量计分，0 跳题，0 人工改判               |
| **官方六类宏平均**                         |         **85.97%**          | `print_qa_metrics.py` 官方口径                   |
| **拒答题准确率（`_abs`）**                 |   **80.00%**（`24 / 30`）   | 历史中未提及的问题                               |
| **目标会话命中率（470 道可回答题）**       |  **98.94%**（`465 / 470`）  | 首轮 Top-8 即达 `97.23%`（`457 / 470`）          |
| **全目标会话覆盖率（470 道可回答题）**     |  **94.68%**（`445 / 470`）  | 首轮 Top-8：`89.15%`（`419 / 470`）              |
| **命中目标会话或关键原话**                 |  **99.79%**（`469 / 470`）  | 500 题中仅 1 题完全漏召（`1c0ddc50`）            |
| **写入阶段（Ingestion）LLM 费用**          |          **$0.00**          | 零写入大模型调用，纯本地 Rust + CPU ONNX         |
| **问答 + 裁判 API 估算费用（500 题合计）** | **$9.20**（`$0.0184` / 题） | 含提示词缓存折后 `$8.59`（`gpt-5.5` + `gpt-4o`） |

### 分题型成绩

| 题型                                       | 官方 6 大类口径（含 `_abs`） |    非 `_abs` 独立口径     |
| :----------------------------------------- | :--------------------------: | :-----------------------: |
| `single-session-user`（单次用户事实）      |   **98.57%**（`69 / 70`）    |  **98.44%**（`63 / 64`）  |
| `single-session-assistant`（单次助手信息） |   **92.86%**（`52 / 56`）    |  **92.86%**（`52 / 56`）  |
| `knowledge-update`（知识更新）             |   **89.74%**（`70 / 78`）    |  **91.67%**（`66 / 72`）  |
| `temporal-reasoning`（时间推理）           |  **86.47%**（`115 / 133`）   | **87.40%**（`111 / 127`） |
| `multi-session`（跨会话聚合）              |  **78.20%**（`104 / 133`）   | **77.69%**（`94 / 121`）  |
| `single-session-preference`（偏好推荐）    |   **70.00%**（`21 / 30`）    |  **70.00%**（`21 / 30`）  |
| `abstention`（30 道拒答题）                |  _(按官方口径计入上方任务)_  |  **80.00%**（`24 / 30`）  |

### 评测条件与运行数据

- **零泄漏中性 ID**：入库前将数据集全部 `answer_*` / `ultrachat_*` / `sharegpt_*` 前缀强制重映射为 `session_001..session_NNN`（所有者 `eval-000..499`），全量审计 0 泄漏。
- **官方原版裁判**：逐字采用 `xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py` 提示词与 `gpt-4o-2024-08-06`（`temperature=0.0`，`max_tokens=16`）。
- **主动记忆通道**：阅读模型（`gpt-5.5`）仅在 `25.80%`（`129 / 500`）的题目中调用了 `memory_search` / `session_window`（均值 `0.58` 次/题；`tools=0` 准确率 `90.84%`，`tools>0` 准确率 `72.87%`）。
- **本地 CPU 耗时（4 并发）**：每题约 48 场会话入库均值 `0.96s`；召回孤立最低 `114.58ms`（4 并发建索引争抢下均值 `393.61ms`）；500 题总墙钟 `4 小时 24 分钟`。
- **可审计原始数据**：
  - 本仓库结构化汇总 JSON（含 7 维归因）：[benchmarks/memoweft-3.1-longmemeval-s.json](./benchmarks/memoweft-3.1-longmemeval-s.json)
  - 500 题逐题判定日志（`results.jsonl`）与复现脚本：[memoweft/M-Weft (`memoweft-3.1-baseline`)](https://github.com/memoweft/M-Weft/tree/memoweft-3.1-baseline/eval/longmemeval-s)
  - 完整错题剖析报告：[memoweft-3.1-longmemeval-s.md](https://github.com/memoweft/M-Weft/blob/memoweft-3.1-baseline/docs/benchmarks/memoweft-3.1-longmemeval-s.md)

## 架构概览

```text
对话原文 ──► SQLite WAL（原话证据 + 会话片段 + FTS5）──► 本地 CPU ONNX（300M Q4）+ 关联图
                                                                │
最终回复 ◄── 阅读模型 ◄── memory_search / session_window ◄── 混合排序器（BM25 + 向量 + 图谱 + 时效）
```

- **零写入大模型税**：不在写入阶段逐轮调用 LLM 抽图谱或做压缩，原话无损落盘，依靠 SQLite FTS5 与本地 300M 量化 CPU 向量模型（`embeddinggemma-300m-q4`）建索引。
- **两段式主动记忆通道**：首轮混合召回直接给出高相关片段与候选会话 ID；仅当涉及跨会话计数、时间线排序或上下文查证时，模型按需通过 `session_window(sessionId)` 展开完整相邻轮次。
- **证据优先的 Living Memory**：原始证据、派生认知、修订链与遗忘墓碑严格分离，支持本地/云端权限分层与原子级联遗忘。

## 复现 500/500 基线

```bash
git clone --branch memoweft-3.1-baseline https://github.com/memoweft/M-Weft.git
cd M-Weft
cargo build --release -p weft-bench

# 离线复核已冻结的 500/500 原始日志（零 API 费用）：
python eval/longmemeval-s/analyze_longmemeval_s_500.py \
  --jsonl eval/longmemeval-s/baselines/memoweft-3.1/results.jsonl \
  --out /tmp/memoweft_3.1_check.json

# 端到端全量重跑（需准备 longmemeval_s_cleaned.json 与 OPENAI_API_KEY）：
python eval/longmemeval-s/run_longmemeval_s_500.py \
  --dataset /path/to/longmemeval_s_cleaned.json \
  --data-dir /path/to/mweft-runtime-data \
  --model gpt-5.5 --judge-model gpt-4o-2024-08-06 --workers 4
```

## 仓库与版本对应

| 组件                               | 版本                 | 技术栈                              | 位置                                                                                                    |
| :--------------------------------- | :------------------- | :---------------------------------- | :------------------------------------------------------------------------------------------------------ |
| **Memoweft**（记忆引擎）           | **3.1** _(冻结基线)_ | Rust + SQLite + Local ONNX          | [`memoweft/M-Weft/crates/weft-memory`](https://github.com/memoweft/M-Weft/tree/main/crates/weft-memory) |
| **M-Weft（织忆）**（桌面与移动端） | 活跃开发             | Rust + Tauri / Android Compose      | [`memoweft/M-Weft`](https://github.com/memoweft/M-Weft)                                                 |
| **MemoWeft 2.0**（旧版 SDK）       | `2.0.0` _(兼容维护)_ | TypeScript (`npm`) + Python (`py/`) | 本仓库（`main` 与 [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) 分支）                           |

## 下一代：Memoweft 3.2

对 500 题全部 69 道错题的归因表明，**63 道可回答错题中有 51 道已找齐全部目标会话**。Memoweft 3.2 将保持相同的本地 300M ONNX + SQLite 轻量底座，重点推进四项读时结构化升级：

1. **相关度筛选与时间轴呈现分离**，消除 `knowledge-update` 和 `temporal-reasoning` 中的旧事实首位干扰。
2. **显式区分用户事实与历史助手建议**，降低错误前提与参考估计引发的拒答误判。
3. **查询词居中预览与多会话批量 `session_window`**，补强 `multi-session` 盘点与聚合完整度。
4. **整句边界摘录对齐**，并在稳定后发布独立的纯 Rust Crate 与 MCP Server。

## 旧版 MemoWeft 2.0（TypeScript 与 Python）

原有的 TypeScript 库（`npm install memoweft`）、MCP Server（`packages/mcp-server`）、各主流框架适配器以及 Python Hermes Provider（`py/`，`hermes_agent.memory_providers`）继续完整保留在 `main` 与 [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) 分支，保持向后兼容。

```bash
npm install memoweft
```

Node 24 使用内置 SQLite 路径；Node 20 与 Node 22 使用可选的 `better-sqlite3` 驱动。完整的 2.0 记忆合同、重启恢复与观察源生命周期说明已归档至 [docs/V2-CONTRACTS.zh-CN.md](./docs/V2-CONTRACTS.zh-CN.md)。

## 许可证

遵循 [MIT License](./LICENSE)。
