# Memoweft × Claude Code Integration

Claude Code clears local session transcripts after **30 days** by default, and starting a fresh session leaves your agent with no memory of past architectural decisions, conventions, or bug fixes.

This zero-dependency integration pairs **`memoweft-mcp`** (pure Rust, single SQLite WAL file, ~6–7 MB) with:

1. **`hooks/memoweft-autosave.mjs`** — a non-blocking Claude Code `UserPromptSubmit` hook that persists every meaningful prompt verbatim with **0 write-time LLM calls** and deterministic `originId` deduplication.
2. **`SKILL.md`** — teaches Claude Code when to use Standard vs. Deep Recall (`memoweft_recall` / `memoweft_session_window`) and how to handle conflicting updates.
3. **`install.mjs`** — safe, idempotent installer that backs up `~/.claude/settings.json` before merging the hook entry.

---

## 30-Second Setup

### 1. Register the MCP Server

```bash
claude mcp add memoweft -- npx -y memoweft-mcp \
  --data-dir "$HOME/.memoweft" --owner "$USER" --tier cloud
```

### 2. Install the Auto-Save Hook & Skill

From a clone of `memoweft/MemoWeft`:

```bash
# Preview changes first (optional)
node integrations/claude-code/install.mjs --dry-run

# Install hook to ~/.memoweft/hooks/, skill to ~/.claude/skills/memoweft/, and merge ~/.claude/settings.json
node integrations/claude-code/install.mjs
```

Pass the same `--data-dir` and `--owner` if you customized them in Step 1.

---

## Privacy & Secret Protection

- **Default installer mode (`--allow-cloud-read`)**: Marks routine coding prompts readable so your `--tier cloud` Claude Code MCP server can actually recall them in future sessions. **Built-in Rust secret detection (`weft-core`) still runs on every write** and automatically forces any prompt containing detected passwords, API keys, tokens, or credentials to `allowCloudRead = false` (local-only, invisible to cloud queries).
- **Strict archive mode (`--local-only`)**: Pass `--local-only` to `install.mjs` (or omit `--allow-cloud-read` in manual config) to keep every auto-saved prompt strictly local-only (readable only by `--tier local` models such as Ollama / llama.cpp or the local M-Weft app).
- **Never blocks Claude Code**: The hook writes nothing to `stdout`, enforces a 4-second timeout, and always exits `0` even if the database is temporarily locked or unavailable.
- **No noise pollution**: Automatically skips slash commands (`/clear`, `/compact`, etc.) and trivial acknowledgments (`ok`, `thanks`, `continue`, `好的`, `继续`). Tags prompts with `[project:<folder-name>]` (folder basename only — never the full local filesystem path).

---

## Manual `~/.claude/settings.json` Setup

If you prefer not to run `install.mjs`, copy `hooks/memoweft-autosave.mjs` to `~/.memoweft/hooks/memoweft-autosave.mjs` and add this block to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "node \"/path/to/.memoweft/hooks/memoweft-autosave.mjs\" --data-dir \"/path/to/.memoweft\" --owner \"you\" --allow-cloud-read"
          }
        ]
      }
    ]
  }
}
```

Optionally copy `integrations/claude-code/SKILL.md` to `~/.claude/skills/memoweft/SKILL.md`.

---

## Uninstall

```bash
node integrations/claude-code/install.mjs --uninstall
```

This removes only the Memoweft hook entry (leaving all other Claude Code hooks and settings intact) and leaves your SQLite database (`~/.memoweft/mweft.db`) untouched.
