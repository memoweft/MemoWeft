---
name: memoweft
description: Recall and maintain persistent cross-session memory via the local pure-Rust Memoweft MCP server (memoweft-mcp). Use at session start or whenever prior decisions, project conventions, past bug fixes, dates, preferences, or expired sessions may be relevant.
---

# Memoweft Persistent Memory

You have access to a local SQLite-backed Memoweft MCP server (`memoweft-mcp`) that stores verbatim turns across sessions with zero write-time LLM calls. Use it to keep continuity across new chats, tool switches, and sessions older than Claude Code's 30-day retention window.

## 1. When to Recall

Call `memoweft_recall` before guessing whenever the user:
- References past decisions, architecture choices, bug fixes, deadlines, or prior sessions ("what did we decide...", "last week...", "the port we picked...").
- Starts a new session on an ongoing project where conventions or preferences may already be stored.
- Asks for counts, timelines, or updated values that may span multiple sessions.

## 2. Two-Tier Recall Strategy

Keep daily token usage lean and expand only when needed:

1. **Standard Recall (Default)**
   Call `memoweft_recall` with only `query` (uses default `contextTurns: 1`, `charBudget: 9500`).
   - Use concise, concrete keywords (project name, entity, feature, or topic).
   - **Lexical fallback retry**: If the first call returns 0 hits (common when running in pure-FTS5 mode without the optional ONNX model on paraphrased queries), retry once with shorter core entity words or 1–2 common synonyms before concluding no memory exists.
2. **Deep Recall (On-Demand Escalation)**
   Escalate when Standard recall misses context, returns partial timelines, or the question asks to aggregate/compare across sessions:
   - Pass `contextTurns: 2` and `charBudget: 20000` to `memoweft_recall`.
   - Use `excludeSessionIds` with already-inspected session IDs to paginate deeper without repeating the same hits.
   - Use `after` / `before` (`YYYY-MM-DD`) when the user mentions a time range. If empty, widen or omit dates (an event may have been discussed later than it occurred).
   - Use `memoweft_session_window` with `sessionId` (or batch `sessionIds`, up to 5) to read exact ordered turns from promising sessions.

## 3. Epistemic Discipline

- **Verbatim beats assumptions**: Ground answers in the returned verbatim evidence turns and timestamps.
- **Updates override older facts**: If two sessions record conflicting decisions or numbers, prefer the newer timestamp and mention the change concisely.
- **Do not hallucinate missing memory**: If recall returns no relevant evidence, say so plainly and ask the user.

## 4. Writing & Privacy Discipline

- **Routine turns**: If the `memoweft-autosave` `UserPromptSubmit` hook is installed, user prompts are already persisted automatically. Do not duplicate every prompt manually.
- **Explicit remember requests**: When the user explicitly says "remember this" (or when no auto-save hook is installed), call `memoweft_ingest_user_message` with a deterministic `originId` and verbatim content.
- **Corrections**: If a derived cognition is outdated or noisy, call `memoweft_mute_cognition` (`muted: true`) to hide it reversibly. Destructive deletion is intentionally excluded from MCP.
- **Secrets**: Never intentionally store passwords, API keys, tokens, or private keys. `memoweft-mcp` enforces fail-closed privacy (`--tier cloud` hides `allowCloudRead=false` records and auto-downgrades detected secret text to local-only).
