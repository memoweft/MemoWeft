# memoweft-mcp

Standalone pure-Rust **Memoweft 3.1.3** stdio MCP server launcher.

- **Zero write-time LLM calls**: SQLite WAL + FTS5 + local 300M CPU ONNX (`embeddinggemma-300m-q4`).
- **Frozen LongMemEval-S (500/500) benchmark**: **92.0% Standard** (`460/500`) · **92.8% Deep Recall** (`464/500`), evaluated under the original LongMemEval protocol (`gemini-helium` low thinking reader, `gpt-4o-2024-08-06` judge, cognitive evolution disabled).
- **9-tool security whitelist**: 6 read tools + 3 non-destructive write tools (`allowCloudRead` defaults to `false`, fail-closed `--tier cloud` isolation).

## Quickstart

```bash
# 1. Claude Code (--tier cloud hides local-only memories & detected secrets from cloud models)
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud

# 2. Optional: enable full hybrid FTS5 + local 300M CPU ONNX embeddings (required for semantic paraphrase recall & 92.8% LongMemEval-S)
npx -y memoweft-mcp setup-embeddings --data-dir "$HOME/.memoweft"
```

> Without `setup-embeddings`, `memoweft-mcp` runs in zero-config **Lexical Mode** (SQLite FTS5 + association graph) — fast for exact keywords, branches, ports, and entities, but not intended for zero-lexical-overlap paraphrases.

```json
{
  "mcpServers": {
    "memoweft": {
      "command": "npx",
      "args": ["-y", "memoweft-mcp", "--data-dir", "/path/to/.memoweft", "--owner", "you", "--tier", "local"]
    }
  }
}
```

## Links

- Engine & Benchmarks: https://github.com/memoweft/MemoWeft
- M-Weft Desktop & Android: https://github.com/memoweft/M-Weft
- Website: https://memoweft.com/memoweft.html
