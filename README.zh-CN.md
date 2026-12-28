<div align="center">

# Memoweft

**能够记住原话，也能够随着理解而演化的本地优先长期记忆引擎。**  
原话入库零大模型调用 · 本地混合检索 · 可选后台认知演化

[![CI](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml/badge.svg)](https://github.com/memoweft/M-Weft/actions/workflows/ci.yml)
[![LongMemEval-S Standard](https://img.shields.io/badge/LongMemEval--S%20Standard-92.0%25%20%28460%2F500%29-0969da?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![LongMemEval-S Deep Recall](https://img.shields.io/badge/Deep%20Recall-92.8%25%20%28464%2F500%29-1a7f37?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![Write-Time LLM](https://img.shields.io/badge/原话入库-0%20次大模型调用-24292f?style=flat)](#三层架构)
[![npm memoweft-mcp](https://img.shields.io/npm/v/memoweft-mcp?label=memoweft-mcp&color=cb3837)](https://www.npmjs.com/package/memoweft-mcp)
[![License: MIT](https://img.shields.io/badge/License-MIT-6e7781.svg)](./LICENSE)

[官网](https://memoweft.com/memoweft.html) · [M-Weft 客户端](https://github.com/memoweft/M-Weft) · [3.1.3 基准 JSON](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [3.1 历史基线 JSON](./benchmarks/memoweft-3.1-longmemeval-s.json) · [English](./README.md)

</div>

**Memoweft 3.1.3 在 LongMemEval-S 全量 500 题上，Standard 默认档达到 92.0%（460/500），Deep Recall 深度档达到 92.8%（464/500），写入阶段 0 次大模型调用。**  
评测采用 LongMemEval 官方评测协议及原版 `gpt-4o-2024-08-06` 裁判，由 Gemini Helium（`low` 思考）作答，后台认知演化全程关闭。

Memoweft 是个人 AI 工作空间 [M-Weft（织忆）](https://github.com/memoweft/M-Weft) 内置的 **Living Memory** 长期记忆引擎，同时提供纯 Rust 独立 MCP 服务端 **`memoweft-mcp`**。所有对话原话保存在单文件本地 SQLite 中，由 FTS5 全文检索与本地 300M CPU ONNX 向量共同索引，把原始证据、派生认知、修订历史、权限边界与遗忘墓碑严格分离。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1.3-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1.3-longmemeval-light.svg" alt="Memoweft 3.1.3 LongMemEval-S 500/500 评测结果" width="840">
  </picture>
</p>

## 三层架构

即使完全不启用生成式大模型参与记忆整理，Memoweft 依然具备完整的基础存储、本地混合索引与主动回忆能力；后台认知演化作为独立可选层叠加在原始证据之上，绝不篡改或覆盖原话。

```text
第一层 · 原始记忆层（Evidence Layer，原话入库零大模型调用）
  对话原话 ──► SQLite WAL（原话证据 + FTS5） ──► 本地 300M CPU ONNX + 关联图谱
                                                         │
第二层 · 认知演化层（Cognitive Layer，后台可选）           ├──► World Compiler / 认知修订 /
  临时例外防误覆盖 · 证据权限交集传播 · 可审查回退         │    后台反思归纳
                                                         ▼
第三层 · 主动回忆层（Recall Layer：Standard 默认 / Deep Recall 按需）
  阅读模型 ◄── RecallPacket v3（邻近轮次展开、弹性字符预算、排除已读会话、日期区间、批量会话窗）
```

| 层级                       | 核心职责                                   | 技术实现                                                             | 是否依赖生成式大模型  | 大模型 API 费用                               |
| :------------------------- | :----------------------------------------- | :------------------------------------------------------------------- | :-------------------: | :-------------------------------------------- |
| **1. 原始记忆层**          | 忠实保存发生过的原话、时间与来源           | Rust + SQLite WAL + FTS5 + 本地 CPU ONNX（`embeddinggemma-300m-q4`） |      **不依赖**       | **`$0`** _（仍含本地 CPU/存储开销）_          |
| **2. 认知演化层** _(可选)_ | 提炼长期偏好、事实修订、临时例外与个人画像 | World Compiler + Rust 校验器 + 后台空闲反思                          |  可选（本地或云端）   | 取决于所配模型                                |
| **3. 主动回忆层**          | 按预算组织完整证据并交给阅读模型作答       | 混合检索 + `RecallPacket v3`（`Standard` 默认 / `Deep Recall` 按需） | 检索不依赖 · 回答依赖 | 取决于阅读模型（3.1.3 默认档约 `$0.0102/题`） |

## 评测基准 — LongMemEval-S（全量 500 / 500）

在完整 500 题 `LongMemEval-S Cleaned`（每题约 48 场会话 / 约 115k tokens，零预过滤、零跳题、零人工改判）上实测，严格遵循上游 [`evaluate_qa.py`](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py) 与 [`print_qa_metrics.py`](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/print_qa_metrics.py) 协议与计分口径。

### 冻结版本核心对比

| 指标                                   | **Memoweft 3.1.3 Standard** _(默认档)_ | **Memoweft 3.1.3 Deep Recall** _(按需深查)_ |    Memoweft 3.1 _(历史冻结基线)_     |
| :------------------------------------- | :------------------------------------: | :-----------------------------------------: | :----------------------------------: |
| **总准确率（500 / 500）**              |       **92.00%**（`460 / 500`）        |          **92.80%**（`464 / 500`）          |        86.20%（`431 / 500`）         |
| **官方六类宏平均**                     |               **91.40%**               |                 **92.47%**                  |                85.97%                |
| **非拒答题准确率（470 题）**           |       **91.91%**（`432 / 470`）        |          **92.98%**（`437 / 470`）          |        86.60%（`407 / 470`）         |
| **拒答题准确率（`_abs`，30 题）**      |        **93.33%**（`28 / 30`）         |           **90.00%**（`27 / 30`）           |         80.00%（`24 / 30`）          |
| **目标会话命中率（470 可答）**         |       **99.36%**（`467 / 470`）        |          **99.57%**（`468 / 470`）          |        98.94%（`465 / 470`）         |
| **全目标会话覆盖率（470 可答）**       |       **96.60%**（`454 / 470`）        |          **97.23%**（`457 / 470`）          |        94.68%（`445 / 470`）         |
| **写入阶段 LLM 调用 / 费用**           |          **0 次（`$0.00`）**           |             **0 次（`$0.00`）**             |           0 次（`$0.00`）            |
| **后台认知演化**                       |                  关闭                  |                    关闭                     |                 关闭                 |
| **读时预算（邻近轮 / 字符 / 工具）**   |      `ct=1` · `9,500` 字 · `3` 轮      |        `ct=2` · `20,000` 字 · `6` 轮        |     `ct=0` · `7,600` 字 · `3` 轮     |
| **平均输入 Token / 主动工具调用**      |          `6,520` · `0.458` 次          |       `9,333`（`1.43×`）· `0.340` 次        |                  —                   |
| **阅读模型（Reader）**                 |     `gemini-helium`（`low` 思考）      |        `gemini-helium`（`low` 思考）        |              `gpt-5.5`               |
| **Reader 净费用（500 题合计 / 每题）** |    **`$5.08`**（约 `$0.0102 / 题`）    |      **`$6.88`**（约 `$0.0138 / 题`）       |          `$8.59`（含裁判）           |
| **裁判模型与参数**                     |  `gpt-4o-2024-08-06`（`T=0, max=10`）  |    `gpt-4o-2024-08-06`（`T=0, max=10`）     | `gpt-4o-2024-08-06`（`T=0, max=16`） |

> **口径边界说明**：3.1 与 3.1.3 更换了阅读模型（`gpt-5.5` → `gemini-helium`），因此 `86.20% → 92.00%` 同时包含记忆引擎升级与阅读模型变化，不作为纯单变量增益宣传。3.1.3 内部 Standard 与 Deep Recall 为严格同库同模型配对评测（两档均对 `451`、均错 `27`、Deep 修好 `13`、退化 `9`，净增 `+4` 题，双侧精确 McNemar 检验 `p = 0.5235`）。

### 分题型成绩（Memoweft 3.1.3）

| 题型                                       | 题数 |   Standard（独立口径）    |  Deep Recall（独立口径）  |        官方 6 大类口径（Standard / Deep）        |
| :----------------------------------------- | :--: | :-----------------------: | :-----------------------: | :----------------------------------------------: |
| `single-session-user`（单次用户事实）      |  64  |  **96.88%**（`62 / 64`）  | **100.00%**（`64 / 64`）  |  `97.14%`（`68/70`）/ **`100.00%`**（`70/70`）   |
| `knowledge-update`（知识更新）             |  72  |  **98.61%**（`71 / 72`）  |  **97.22%**（`70 / 72`）  |     `98.72%`（`77/78`）/ `97.44%`（`76/78`）     |
| `abstention`（拒答能力 `_abs`）            |  30  |  **93.33%**（`28 / 30`）  |  **90.00%**（`27 / 30`）  |           _(按官方口径计入上方 6 类)_            |
| `temporal-reasoning`（时间推理）           | 127  | **92.13%**（`117 / 127`） | **94.49%**（`120 / 127`） | `92.48%`（`123/133`）/ **`93.98%`**（`125/133`） |
| `multi-session`（跨会话聚合）              | 121  | **90.08%**（`109 / 121`） | **90.08%**（`109 / 121`） |   `89.47%`（`119/133`）/ `89.47%`（`119/133`）   |
| `single-session-preference`（偏好推荐）    |  30  |  **86.67%**（`26 / 30`）  |  **90.00%**（`27 / 30`）  |   `86.67%`（`26/30`）/ **`90.00%`**（`27/30`）   |
| `single-session-assistant`（回忆助手发言） |  56  |  **83.93%**（`47 / 56`）  |  **83.93%**（`47 / 56`）  |     `83.93%`（`47/56`）/ `83.93%`（`47/56`）     |

**跨会话聚合按所需证据会话数拆解（121 道非拒答题）：**

- **2 场（75 题）**：Standard **97.33%**（`73/75`）· Deep Recall **96.00%**（`72/75`）
- **3 场（24 题）**：Standard **79.17%**（`19/24`）· Deep Recall **87.50%**（`21/24`）
- **4 场（16 题）**：Standard **75.00%**（`12/16`）· Deep Recall **75.00%**（`12/16`）
- **5 场（6 题）**：Standard **83.33%**（`5/6`）· Deep Recall **66.67%**（`4/6`）

### 评测审计与纯离线中文套件

- **防泄漏与中性 ID**：入库前统一映射为 `session_001..session_NNN`，已保存回答、召回预览与工具记录中均未发现原始数据集前缀泄漏。
- **原版裁判参数**：`gpt-4o-2024-08-06`，`temperature = 0.0`，`max_tokens = 10`（1,000 次判决最大实际输出仅 `2` tokens，裁判总费 `$0.5203`）。
- **成本边界透明**：写入阶段零 LLM 调用指零写入大模型 API 费用，本地 CPU 索引与存储开销以及读取/裁判阶段云端模型费用仍然存在。
- **纯离线中文日常集（`zh-daily-v1`，60 题，本地 `Qwen4-35B-A3B`）**：Standard **88.3%**（`53/60`）· Deep Recall **93.3%**（`56/60`），全程 0 联网。
- **机读原始汇总**：[benchmarks/memoweft-3.1.3-longmemeval-s.json](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [benchmarks/memoweft-3.1-longmemeval-s.json](./benchmarks/memoweft-3.1-longmemeval-s.json)

## 快速上手 — 纯 Rust 独立 MCP 服务端（`memoweft-mcp`）

`memoweft-mcp` 是零 Python / 零 Node 依赖的单二进制 stdio MCP 服务端，严格开放 **9 工具安全白名单**（6 只读 + 3 非破坏性写入），支持 Claude Code、Claude Desktop、Cursor、Codex CLI 与本地模型宿主。

- **默认防注入与隐私隔离**：刻意剔除 `delete / forget / reset / export` 等破坏性工具；所有 MCP 写入默认 `allowCloudRead = false`；`--tier cloud` 硬锁云端可见层不可被工具参数提权；`stdout` 保持 100% 纯 JSON-RPC 2.0 协议流。
- **3.1.3 读时原语**：`memoweft_recall` 支持 `contextTurns`（`0..=2`，默认 `1`）、`charBudget`（`4000..=28000`，默认 `9500`，Deep Recall 可设 `20000`）、`excludeSessionIds` 与含端点日期区间 `after` / `before`；`memoweft_session_window` 支持单次最多 5 会话批量读取。

```bash
# 一行免编译接入 Claude Code（自动拉取并做 SHA-256 验签，现已提供 Windows x64 预编译包）
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud

# 或在 Windows / macOS / Linux 上从源码编译（需 Rust 工具链）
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

## 模式定位与 3.2 下一步

| 运行模式                             | 产品定位                                           | 默认策略       |
| :----------------------------------- | :------------------------------------------------- | :------------- |
| **Standard**（`ct=1`，9,500 字）     | 日常记忆、普通聊天、自动回忆                       | **默认开启**   |
| **Deep Recall**（`ct=2`，20,000 字） | 复杂时间线、长历史、用户明确要求仔细查找           | **按需使用**   |
| **认知演化**（Cognitive Evolution）  | 长期画像、事实更新、偏好演变、临时例外、计划与归属 | **独立可选层** |

**Memoweft 3.2 下一阶段重点（3.1.3 作为冻结基线保留不动）**：

1. **原文完整送达**：对 27 道两档共同错题的复盘显示，25 道可答共同错题里已有 **21 道（84%）** 找齐了全部目标会话，而 `single-session-assistant` 的 8 道共同错题中有 3 道源自评测入库适配器对 `precedingAi` 的 500 字符截断，另有 2 道长助手回复存在下游截断。3.2 将逐层审计写入到 Reader 可见上下文的全部截断边界，并引入轮次级 `has_answer` 可见率指标。
2. **后台认知演化独立打磨**：在可靠原始记忆底座之上，专注解决事实修订、临时例外保护、证据权限交集传播与可回退的个人画像演化。

## 仓库与旧版 v2 SDK

| 组件                                   | 版本                   | 技术栈                               | 仓库位置                                                                                                                                                                                            |
| :------------------------------------- | :--------------------- | :----------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Memoweft**（记忆引擎与 MCP）         | **3.1.3** _(冻结基线)_ | Rust + SQLite + 本地 ONNX            | [`memoweft/M-Weft/crates/weft-memory`](https://github.com/memoweft/M-Weft/tree/main/crates/weft-memory) · [`crates/memoweft-mcp`](https://github.com/memoweft/M-Weft/tree/main/crates/memoweft-mcp) |
| **M-Weft（织忆）**（桌面与移动客户端） | 活跃开发               | 纯 Rust + Tauri / Android Compose    | [`memoweft/M-Weft`](https://github.com/memoweft/M-Weft)                                                                                                                                             |
| **MemoWeft 2.0**（旧版 SDK）           | `2.0.0` _(维护期)_     | TypeScript（`npm`）+ Python（`py/`） | 本仓库 `main` 与 [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) 分支                                                                                                                          |

既有 TypeScript 包（`npm install memoweft`）与 Python Hermes Provider（`py/`）保持兼容维护，详见 [docs/V2-CONTRACTS.zh-CN.md](./docs/V2-CONTRACTS.zh-CN.md)。

## 许可协议

基于 [MIT License](./LICENSE) 开源。
