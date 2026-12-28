<div align="center">

# Memoweft

**用一个不到 7 MB 的纯 Rust 程序，给 Claude Code、Cursor、Codex 和本地大模型装上长期记忆——写入阶段 0 次大模型调用。**

[![npm](https://img.shields.io/npm/v/memoweft-mcp?label=memoweft-mcp&color=cb3837&style=flat)](https://www.npmjs.com/package/memoweft-mcp)
[![LongMemEval-S Standard](https://img.shields.io/badge/LongMemEval--S-92.0%25%20%E9%BB%98%E8%AE%A4%20%7C%2092.8%25%20%E6%B7%B1%E5%BA%A6-1a7f37?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![Write-Time LLM](https://img.shields.io/badge/%E5%86%99%E5%85%A5%E9%98%B6%E6%AE%B5%20LLM-0%20%E6%AC%A1%20%28%240%29-24292f?style=flat)](#为什么选-memoweft)
[![License: MIT](https://img.shields.io/badge/License-MIT-0969da?style=flat)](./LICENSE)

[30 秒快速接入](#30-秒快速接入) · [为什么选 Memoweft](#为什么选-memoweft) · [实测基准](#实测基准) · [桌面与手机端 M-Weft](#不想折腾命令行看看-m-weft织忆) · [官网](https://memoweft.com/memoweft.html) · [English](./README.md)

</div>

<p align="center">
  <img src="./assets/arch-vs-traditional.jpg" alt="传统记忆栈 vs Memoweft 3.1.3 架构对比" width="840">
</p>

大多数 AI 编程助手就像金鱼，新开一个窗口或者切个工具就彻底失忆。而市面上不少记忆方案，动辄让你装 Python、起 Docker、配向量库，还要在每轮对话写入时偷偷调大模型写摘要——又重又费钱，一旦摘要把日期、版本号或“后来改主意了”给吞掉，以后再也找不回原话。

**Memoweft** 反着来：把原话完整存进你硬盘里的**单个 SQLite 文件**（`FTS5` + 本地纯 CPU 300M 量化向量，写入阶段 0 次大模型调用），把智能留在**读时**——让 Claude / Cursor / 本地模型通过 MCP 按需翻原话。

---

## 30 秒快速接入

零 Python、零 Docker、无需注册账号、无需本地编译。

### Claude Code（一行命令）

```bash
# --tier cloud 锁定云端可见层，避免本地私密记忆与密钥发给云端模型
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud
```

### Cursor / Claude Desktop / Codex CLI

粘贴到 `.cursor/mcp.json` 或 `claude_desktop_config.json`（接 Ollama / llama.cpp 等本地模型可把 `--tier` 改为 `local`）：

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

> **Windows 独立可执行文件**：可直接去 [GitHub Releases (`memoweft-mcp-v3.1.3`)](https://github.com/memoweft/MemoWeft/releases/tag/memoweft-mcp-v3.1.3) 下载 6.96 MB 单文件 `.exe`，或在 [`memoweft/M-Weft`](https://github.com/memoweft/M-Weft) 源码编译（`cargo build --release -p memoweft-mcp`）。  
> **可选本地语义向量**：把 `embeddinggemma-300m-q4` 放进 `<data-dir>/models/embeddinggemma-300m-q4/` 即可开启混合语义检索；不放模型也能直接用纯 SQLite FTS5 + 关联图开箱运行。

---

## 为什么选 Memoweft

- **写入阶段 0 次大模型调用（`$0` 写入 API 费用）**  
  原话确定性落入单个本地 SQLite WAL 文件，不交“写入税”，不丢细节，也不需要 GPU。_（本地 CPU 与磁盘计算开销仍在，读取回答使用你自选的模型。）_
- **默认防 Prompt Injection，故意不给 MCP 删库权限**  
  Agent 在外面读网页、看仓库随时可能撞上提示词注入。`memoweft-mcp` 严格锁定 **9 工具白名单**（6 读 + 3 非破坏性写：追加用户原话、追加工具输出、可逆静音），刻意剔除 `delete / forget / reset / export`。
- **本地与云端双层隔离（`--tier local` / `--tier cloud`）**  
  经 MCP 写入的内容默认仅本地可读（`allowCloudRead = false`），内置密钥检测自动拦截密码与 Token 上云，`--tier cloud` 锁死后无法被工具参数提权回 `local`。本地和云端工具共享同一份 `.db` 文件，跨模型不断忆、隐私不串线。
- **默认省钱，复杂问题按需深挖**  
  日常走 **Standard**（`contextTurns=1`，9.5k 字）轻量省 Token；需要梳理长历史或复杂时间线时按需切 **Deep Recall**（`contextTurns=2`，20k 字，配合 Top-K 前会话排除、日期过滤与 5 会话批量读取）。可选的**认知演化层**独立解耦，不绑架基础回忆。

<details>
<summary><strong>展开查看全部 9 个 MCP 工具与三层架构</strong></summary>

```text
第 1 层 · 原始记忆层（0 写入 LLM）   SQLite WAL + FTS5 + 本地 300M CPU ONNX + 关联图
第 2 层 · 认知演化层（独立可选）     长期画像、信念修订、临时例外保护与权限交集继承
第 3 层 · 主动回忆层（标准 / 深度）  RecallPacket v3：excludeSessionIds、日期区间、±相邻轮次、5 会话批量窗
```

| 工具名                         | 类型 | 作用                                                                                                         |
| :----------------------------- | :--: | :----------------------------------------------------------------------------------------------------------- |
| `memoweft_recall`              | 只读 | 混合召回并返回 `RecallPacket v3`（支持 `contextTurns`、`charBudget`、`excludeSessionIds`、`after`/`before`） |
| `memoweft_session_window`      | 只读 | 读取单场（`sessionId`）或单次批量最多 5 场会话（`sessionIds`）有序上下文窗口                                 |
| `memoweft_list_cognitions`     | 只读 | 列出当前可见层下的派生认知、成熟度、置信度与原话出处                                                         |
| `memoweft_list_evidence`       | 只读 | 列出当前可见层下的原始对话/工具证据                                                                          |
| `memoweft_list_events`         | 只读 | 列出时间线事件（已发生 / 计划中）                                                                            |
| `memoweft_graph`               | 只读 | 读取受可见层隔离保护的实体、关系与关联边摘要                                                                 |
| `memoweft_ingest_user_message` | 写入 | 追加单条用户原话证据（`allowCloudRead` 默认 `false`，支持 `originId` 幂等）                                  |
| `memoweft_ingest_tool_result`  | 写入 | 追加单条工具返回结果（`allowCloudRead` 默认 `false`，支持 `originId` 幂等）                                  |
| `memoweft_mute_cognition`      | 写入 | 可逆静音/恢复单条认知，不删除数据、不改权限                                                                  |

</details>

---

## 实测基准

**Memoweft 3.1.3 在写入阶段 0 次大模型调用、关闭后台认知演化的前提下，在全量 500 题 LongMemEval-S 中达到 Standard 默认档 `92.0%` 与 Deep Recall 深度档 `92.8%`。**  
采用 [`LongMemEval`](https://github.com/xiaowu0162/LongMemEval) 官方评测协议（每题 ~48 场会话 / ~115k tokens，中性防泄漏会话 ID），以 Gemini Helium（`low` 思考）作答、原版 `gpt-4o-2024-08-06` 裁判，零跳题、零人工改判。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1.3-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1.3-longmemeval-light.svg" alt="Memoweft 3.1.3 LongMemEval-S 500 题评测柱状图" width="840">
  </picture>
</p>

| 评测套件与档位                               | 阅读模型              |   写入 LLM    |             准确率              | 核心亮点                                         |
| :------------------------------------------- | :-------------------- | :-----------: | :-----------------------------: | :----------------------------------------------- |
| **LongMemEval-S · Deep Recall** _（按需）_   | `Gemini Helium (low)` | **0（`$0`）** |    **92.80%**（`464 / 500`）    | **99.6%** 黄金会话命中 · 单会话用户信息 **100%** |
| **LongMemEval-S · Standard** _（默认主力）_  | `Gemini Helium (low)` | **0（`$0`）** |    **92.00%**（`460 / 500`）    | **99.4%** 黄金会话命中 · 日常轻量省 Token        |
| **中文日常（`zh-daily-v1`，100% 离线断网）** | 本地 `Qwen4-35B-A3B`  | **0（`$0`）** | **93.3%** 深度 / **88.3%** 默认 | 零联网 · 消费级本机均耗时 `1.99 秒 / 题`         |

<details>
<summary><strong>展开查看 500 题七分类明细、配对 McNemar 检验、3.1 基线与 3.2 短板规划</strong></summary>

- **官方六类宏平均**（`print_qa_metrics.py`）：Standard **91.40%** · Deep Recall **92.47%**。
- **目标会话覆盖（470 可答题）**：Standard **99.36%** 命中 / **96.60%** 全覆盖 · Deep Recall **99.57%** 命中 / **97.23%** 全覆盖。
- **Standard vs Deep Recall 逐题配对**：均对 `451`、均错 `27`、Deep 改善 `13`、退化 `9`（净胜 `+4`，双侧精确 McNemar `p = 0.5235`，整体未达 `0.05` 显著性）。因此将更省钱的 **Standard 留作默认档**，**Deep Recall 留给按需深挖**。
- **历史 3.1 冻结基线（`gpt-5.5` 作答）**：`86.20%`（`431/500`，六类宏平均 `85.97%`）；因阅读模型不同，如实并列呈现，不做单变量提升夸大。

| 题型                        | 题数 |   Standard（非 `_abs`）   | Deep Recall（非 `_abs`）  |         官方 6 类口径（Standard / Deep）         |
| :-------------------------- | :--: | :-----------------------: | :-----------------------: | :----------------------------------------------: |
| `single-session-user`       |  64  |  **96.88%**（`62 / 64`）  | **100.00%**（`64 / 64`）  |  `97.14%`（`68/70`）/ **`100.00%`**（`70/70`）   |
| `knowledge-update`          |  72  |  **98.61%**（`71 / 72`）  |  **97.22%**（`70 / 72`）  |     `98.72%`（`77/78`）/ `97.44%`（`76/78`）     |
| `abstention`（`_abs`）      |  30  |  **93.33%**（`28 / 30`）  |  **90.00%**（`27 / 30`）  |          _（按官方口径计入上方 6 类）_           |
| `temporal-reasoning`        | 127  | **92.13%**（`117 / 127`） | **94.49%**（`120 / 127`） | `92.48%`（`123/133`）/ **`93.98%`**（`125/133`） |
| `multi-session`             | 121  | **90.08%**（`109 / 121`） | **90.08%**（`109 / 121`） |   `89.47%`（`119/133`）/ `89.47%`（`119/133`）   |
| `single-session-preference` |  30  |  **86.67%**（`26 / 30`）  |  **90.00%**（`27 / 30`）  |   `86.67%`（`26/30`）/ **`90.00%`**（`27/30`）   |
| `single-session-assistant`  |  56  |  **83.93%**（`47 / 56`）  |  **83.93%**（`47 / 56`）  |     `83.93%`（`47/56`）/ `83.93%`（`47/56`）     |

**3.2 下一步重点修什么**：25 道可回答共同错题里已有 `21` 题（`84%`）找齐了全部目标会话，最弱项 `single-session-assistant`（`83.93%`）中有 3 道源于评测入库脚本 `precedingAi` 的 500 字符截断，另有 2 道长助手回复存在下游截断线索。3.2 将优先解决全链路原文无损送达（并统计轮次级 `has_answer` 在 Reader 上下文中的可见率），同时独立演进可选认知层。

**机读评测产物**：[benchmarks/memoweft-3.1.3-longmemeval-s.json](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [benchmarks/memoweft-3.1-longmemeval-s.json](./benchmarks/memoweft-3.1-longmemeval-s.json)

</details>

---

## 不想折腾命令行？看看 M-Weft（织忆）

如果你不想自己配终端和 MCP，我们在 Memoweft 之上做了开箱即用的个人 AI 工作空间 **[M-Weft（织忆）](https://memoweft.com/)**——约 10 MB 纯 Rust 安装包（Windows 桌面版 + 原生 Android 端），自带可视化记忆面板、密码自动遮罩、深空 3D 记忆星图、本机文件/终端/浏览器执行与手机远程审批。

> **许可边界清晰**：**Memoweft** 记忆引擎与 **`memoweft-mcp`**（本仓库与 npm 包）采用 **MIT 开源协议**，可完全独立接入任意 MCP 客户端；**M-Weft** 是基于同一 Rust 内核构建的独立专有产品。

---

## 仓库索引与旧版 v2 SDK

- **Memoweft 3.x 纯 Rust 内核与 MCP 源码**：[`memoweft/M-Weft/crates/weft-memory`](https://github.com/memoweft/M-Weft/tree/main/crates/weft-memory) · [`crates/memoweft-mcp`](https://github.com/memoweft/M-Weft/tree/main/crates/memoweft-mcp)
- **旧版 MemoWeft 2.0 SDK（TypeScript `npm install memoweft` 与 Python `py/`）**：保留维护于 `main` 与 [`v2`](https://github.com/memoweft/MemoWeft/tree/v2) · [v2 契约文档](./docs/V2-CONTRACTS.md)

本仓库采用 [MIT License](./LICENSE)。
