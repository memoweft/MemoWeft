<div align="center">

# Memoweft

**纯 Rust 本地优先 AI 长期记忆引擎与 MCP Server —— 单 SQLite 文件、证据层 0 次写入 LLM 调用、可复现 LongMemEval-S 92.8%。**

[![CI](https://github.com/memoweft/MemoWeft/actions/workflows/ci.yml/badge.svg)](https://github.com/memoweft/MemoWeft/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/memoweft-mcp?label=memoweft-mcp&color=cb3837&style=flat)](https://www.npmjs.com/package/memoweft-mcp)
[![LongMemEval-S](https://img.shields.io/badge/LongMemEval--S-92.0%25%20Std%20%7C%2092.8%25%20Deep-1a7f37?style=flat)](./benchmarks/memoweft-3.1.3-longmemeval-s.json)
[![Write-Time LLM](https://img.shields.io/badge/证据层写入%20LLM-0%20次%20%28%240%29-24292f?style=flat)](#核心设计)
[![License: MIT](https://img.shields.io/badge/License-MIT-0969da?style=flat)](./LICENSE)

[30 秒上手](#30-秒上手) · [源码构建](#源码构建) · [可复现基准](#可复现基准评测) · [仓库结构](#仓库结构) · [M-Weft 桌面应用](https://github.com/memoweft/M-Weft) · [English](./README.md)

</div>

<p align="center">
  <img src="./assets/arch-vs-traditional.jpg" alt="传统记忆栈 vs Memoweft 3.1.3" width="840">
</p>

大多数 AI 编程助手一开新会话就失忆；而传统的记忆外挂往往要求部署 Python、Docker、向量库，并在每一轮对话写入时额外调用大模型做摘要——既慢又烧钱，还容易在写入摘要时把日期、数字和已变更的决定静默丢掉。

**Memoweft** 采用 **纯 Rust 实现**（`crates/`）：将对话原话直接存入**单个本地 SQLite WAL 文件**（`FTS5` + 可选本地 300M CPU ONNX 向量检索 + 关联图），**默认证据写入层零 LLM API 调用**，并通过安全白名单加固的 **MCP Server（`memoweft-mcp`）** 为 Claude Code、Cursor、Codex 与本地大模型提供结构化读时检索。

---

## 30 秒上手

无需 Python、Docker 或云端账号。

### Claude Code

```bash
# 1. 注册纯 Rust MCP Server（--tier cloud 会阻止云端模型读取本地私有记忆与自动识别出的凭据/密钥）
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud

# 2. （可选）安装自动保存 Hook + 检索 Skill，突破 Claude Code 默认 30 天会话清理
node integrations/claude-code/install.mjs
```

> **告别 30 天会话过期**：[`integrations/claude-code/`](./integrations/claude-code/README.md) 提供零依赖 `UserPromptSubmit` 自动保存 Hook（非阻塞、stdout 严格为空、`originId` 幂等去重、自动将检测到的密码/密钥降级为仅本地可读）及配套 `SKILL.md`。

### Cursor / Claude Desktop / Codex CLI

加入 `.cursor/mcp.json` 或 `claude_desktop_config.json`（本地模型用 `--tier local`，云端模型用 `--tier cloud`）：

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

### 一键启用完整本地语义混合检索（可选）

不装模型时，`memoweft-mcp` 默认运行在**纯词法降级档**（SQLite FTS5 + 关联图）：零下载开箱即用，对分支名、端口号、项目名、实体与关键词命中极快；但遇到**零词面重叠的语义改写**（例如原文写“每周一跑巡检”，查询问“多久检查一次”）时，纯词法模式无法匹配。

运行下面一条命令，即可升级为 **完整混合检索档**（FTS5 + 本地 300M CPU ONNX `embeddinggemma-300m-q4`，约 217 MB，全程 SHA-256 校验，即 LongMemEval-S 92.8% 所用配置）：

```bash
# 自动下载 model_q4.onnx + model_q4.onnx_data + tokenizer.json 及对应平台 ONNX Runtime v1.24.4
npx -y memoweft-mcp setup-embeddings --data-dir "$HOME/.memoweft"

# 国内网络可加镜像参数：--hf-endpoint https://hf-mirror.com
```

---

## 源码构建

本仓库全部 Rust 代码遵循 **MIT 协议**，支持 Linux / macOS / Windows 原生编译：

```bash
# 运行全部 5 个 crate 的单元测试与集成测试
cargo test --workspace

# 编译独立 MCP Server 二进制（Release 约 7 MB）
cargo build --release -p memoweft-mcp

# 编译 LongMemEval-S 评测桥接程序
cargo build --release -p memoweft-bench
```

预编译二进制见 [GitHub Releases](https://github.com/memoweft/MemoWeft/releases)。

---

## 核心设计

- **证据写入层 0 次 LLM 调用（边界清晰）**  
  Layer 1（原话证据层）默认写入零大模型 API 开销（仍有本地 CPU/磁盘开销），不靠易丢细节的写时摘要。可选的 **Layer 2（认知演化层）** 独立解耦且默认关闭；只有主动启用 Layer 2 认知提炼/修订时才会调用所选 LLM。
- **按“必然遭遇提示词注入”设计的 9 工具 MCP 白名单**  
  `memoweft-mcp` 仅暴露 **6 个只读工具 + 3 个非破坏性写入工具**（写入用户原话、写入工具结果、可逆静音单条认知）；`delete` / `forget` / `reset` / `export` 全部排除在 MCP 之外，防止被污染的网页或代码库误删多年记忆。
- **默认闭口隐私分级（`--tier local` vs `--tier cloud`）**  
  MCP 写入默认 `allowCloudRead = false`，内置密钥识别拦截敏感凭据暴露给云端，`--tier cloud` 实例无法被工具参数提权到 `local`。
- **默认轻量、按需深挖**  
  **Standard**（`contextTurns=1`、9.5k 字符）兼顾日常低 Token 消耗；**Deep Recall**（`contextTurns=2`、20k 字符、前置 `excludeSessionIds`、`after`/`before` 时间窗与 5 会话批量拉取）按需深挖复杂跨会话时间线。

---

## 仓库结构

```text
crates/
├── weft-core        记忆领域类型、质量门禁、遗忘曲线、敏感凭据识别与基础加密
├── weft-storage     统一 SQLite WAL + FTS5 持久化层
├── weft-memory      Memoweft 3.1.3 核心引擎（FTS5/ONNX 混合检索、关联图与认知层）
├── memoweft-mcp     独立 9 工具白名单 MCP stdio 服务端（约 7 MB）
└── memoweft-bench   独立 JSONL stdio 评测桥接二进制（用于复现基准）
packages/
└── memoweft-mcp     零配置 `npx -y memoweft-mcp` 启动包
integrations/
└── claude-code      零依赖 Claude Code 自动保存 Hook、`SKILL.md`、幂等安装脚本与端到端测试
benchmarks/
├── memoweft-3.1.3-longmemeval-s.json      500 题汇总数据与配对 McNemar 检验
└── longmemeval-s/
    ├── v3.1.3/predictions_paired.jsonl    全部 500 题双档回答、工具轨迹与召回耗时
    ├── v3.1.3/judge_gpt4o_official.jsonl  全部 500 题原版 gpt-4o-2024-08-06 裁判判定
    ├── eval_lme500_v313.py                完整端到端双档评测脚本
    └── judge_lme500_official.py           严格对齐官方的 gpt-4o 裁判脚本
```

---

## 可复现基准评测

在 `LongMemEval-S Cleaned` **全量 500 题**（中性 `session_001..` 编号防泄漏）上，**关闭后台认知演化（写入 0 次 LLM）**、**启用本地 300M CPU ONNX 混合检索（`embeddinggemma-300m-q4` + SQLite FTS5）**，以 `gemini-helium`（`low` 思考）作答、原版 **`gpt-4o-2024-08-06`**（`temperature=0, max_tokens=10`）严格按 [`xiaowu0162/LongMemEval`](https://github.com/xiaowu0162/LongMemEval) 协议裁判：

> **模式边界说明**：下方 `92.0%` / `92.8%` 依赖可选的本地 ONNX 向量模型（可通过 `npx -y memoweft-mcp setup-embeddings` 一键安装）。未装 ONNX 的默认降级档仅走纯 SQLite FTS5 + 关联图，适合关键词与实体检索，不覆盖零词面重叠的语义改写。

**全部 500 题逐题回答、工具调用轨迹、官方裁判原始输出与完整复现脚本均已公开在 [`benchmarks/longmemeval-s/`](./benchmarks/longmemeval-s/README.md)，支持零成本离线核验或从头复跑。**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/memoweft-3.1.3-longmemeval-dark.svg">
    <img src="./assets/memoweft-3.1.3-longmemeval-light.svg" alt="Memoweft 3.1.3 LongMemEval-S 500/500 评测柱状图" width="840">
  </picture>
</p>

| 模式 | 写入 LLM | 全量 500 题准确率 | 官方六类宏平均 | 目标会话命中（470） | 全目标会话覆盖 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard**（默认档，`ct=1`、9.5k） | **0 次（`$0`）** | **92.00%**（`460/500`） | **91.40%** | **99.36%**（`467/470`） | **96.60%**（`454/470`） |
| **Deep Recall**（按需档，`ct=2`、20k） | **0 次（`$0`）** | **92.80%**（`464/500`） | **92.47%** | **99.57%**（`468/470`） | **97.23%**（`457/470`） |

- **配对统计诚实说明**：`451` 双对、`27` 双错、`13` Deep 改善、`9` Deep 退化（净 `+4`，精确双侧 McNemar `p = 0.5235`）。由于整体差值在 `p < 0.05` 下不显著且 Deep 消耗 `1.43×` 输入 Token，**默认保持 Standard、Deep Recall 仅按需启用**。
- **完整数据与复现步骤**：[`benchmarks/memoweft-3.1.3-longmemeval-s.json`](./benchmarks/memoweft-3.1.3-longmemeval-s.json) · [`benchmarks/longmemeval-s/README.md`](./benchmarks/longmemeval-s/README.md)。

---

## 驱动产品

Memoweft 是 **[M-Weft（织忆）](https://github.com/memoweft/M-Weft)**（纯 Rust 本地优先个人 AI 桌面工作空间，支持 Windows 与 Android，官网 [memoweft.com](https://memoweft.com)）内置的开源记忆内核。

## 许可证

[MIT](./LICENSE)
