#!/usr/bin/env node
/**
 * Claude Code `UserPromptSubmit` auto-save hook for Memoweft.
 *
 * Persists verbatim user prompts into the local Memoweft SQLite WAL store via
 * `memoweft-mcp` stdio JSON-RPC (0 write-time LLM calls, idempotent via originId).
 *
 * Safety invariants:
 * - NEVER writes to stdout (Claude Code treats stdout as injected prompt context).
 * - ALWAYS exits 0 so hook errors or timeouts never block Claude Code.
 * - Defaults to `allowCloudRead = false` unless `--allow-cloud-read` is passed;
 *   even with `--allow-cloud-read`, `memoweft-mcp` forces detected secrets/passwords
 *   to local-only (`allowCloudRead = false`).
 */
import { createHash } from 'node:crypto';
import { existsSync, readdirSync } from 'node:fs';
import { homedir, platform as osPlatform, arch as osArch, userInfo } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_MIN_CHARS = 10;
const DEFAULT_MAX_CHARS = 8000;
const DEFAULT_TIMEOUT_MS = 4000;

const TRIVIAL_PROMPTS = new Set([
  'ok',
  'okay',
  'k',
  'kk',
  'yes',
  'yep',
  'yeah',
  'yup',
  'no',
  'nope',
  'y',
  'n',
  'hi',
  'hello',
  'hey',
  'thanks',
  'thank you',
  'thx',
  'ty',
  'continue',
  'go',
  'go on',
  'go ahead',
  'proceed',
  'lgtm',
  'done',
  'sure',
  'great',
  'nice',
  'cool',
  '好',
  '好的',
  '好吧',
  '行',
  '可以',
  '继续',
  '嗯',
  '嗯嗯',
  '谢谢',
  '感谢',
  '收到',
  '明白',
  '没问题',
]);

const CJK_RE = /[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]/g;

function defaultOwner() {
  const fromEnv = (process.env.MEMOWEFT_OWNER_ID || process.env.USER || process.env.USERNAME || '').trim();
  if (fromEnv) return fromEnv;
  try {
    const u = userInfo().username?.trim();
    if (u) return u;
  } catch {
    // Ignore restricted environment userInfo errors.
  }
  return 'owner-local-default';
}

export function parseArgs(argv = process.argv.slice(2), env = process.env) {
  const cfg = {
    dataDir: (env.MEMOWEFT_DATA_DIR || '').trim() || join(homedir(), '.memoweft'),
    dbPath: (env.MEMOWEFT_DB_PATH || '').trim() || null,
    owner: defaultOwner(),
    allowCloudRead: env.MEMOWEFT_HOOK_ALLOW_CLOUD_READ === '1' || env.MEMOWEFT_HOOK_ALLOW_CLOUD_READ === 'true',
    minChars: Number.parseInt(env.MEMOWEFT_HOOK_MIN_CHARS || '', 10) || DEFAULT_MIN_CHARS,
    maxChars: Number.parseInt(env.MEMOWEFT_HOOK_MAX_CHARS || '', 10) || DEFAULT_MAX_CHARS,
    timeoutMs: Number.parseInt(env.MEMOWEFT_HOOK_TIMEOUT_MS || '', 10) || DEFAULT_TIMEOUT_MS,
    includeProjectTag: true,
    debug: env.MEMOWEFT_HOOK_DEBUG === '1' || env.MEMOWEFT_HOOK_DEBUG === 'true',
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      i += 1;
      return argv[i];
    };
    if (arg === '--data-dir') {
      const v = (next() || '').trim();
      if (v) cfg.dataDir = resolve(v);
    } else if (arg === '--db') {
      const v = (next() || '').trim();
      if (v) cfg.dbPath = v;
    } else if (arg === '--owner') {
      const v = (next() || '').trim();
      if (v) cfg.owner = v;
    } else if (arg === '--allow-cloud-read') {
      cfg.allowCloudRead = true;
    } else if (arg === '--local-only') {
      cfg.allowCloudRead = false;
    } else if (arg === '--min-chars') {
      const n = Number.parseInt(next() || '', 10);
      if (Number.isFinite(n) && n >= 1) cfg.minChars = n;
    } else if (arg === '--max-chars') {
      const n = Number.parseInt(next() || '', 10);
      if (Number.isFinite(n) && n >= 128) cfg.maxChars = n;
    } else if (arg === '--timeout-ms') {
      const n = Number.parseInt(next() || '', 10);
      if (Number.isFinite(n) && n >= 200) cfg.timeoutMs = n;
    } else if (arg === '--no-project-tag') {
      cfg.includeProjectTag = false;
    } else if (arg === '--debug') {
      cfg.debug = true;
    }
  }
  return cfg;
}

export function effectivePromptLength(text) {
  const cjkMatches = text.match(CJK_RE);
  const cjkCount = cjkMatches ? cjkMatches.length : 0;
  return text.length + cjkCount;
}

export function shouldSkipPrompt(rawPrompt, minChars = DEFAULT_MIN_CHARS) {
  if (typeof rawPrompt !== 'string') return { skip: true, reason: 'non_string' };
  const trimmed = rawPrompt.trim();
  if (!trimmed) return { skip: true, reason: 'empty' };
  if (trimmed.startsWith('/')) return { skip: true, reason: 'slash_command' };

  const normalized = trimmed.toLowerCase().replace(/[.!?。！？,，\s]+$/g, '');
  if (TRIVIAL_PROMPTS.has(normalized)) {
    return { skip: true, reason: 'trivial_ack' };
  }
  if (effectivePromptLength(trimmed) < minChars) {
    return { skip: true, reason: 'too_short' };
  }
  return { skip: false, reason: null };
}

export function sanitizeProjectTag(cwd) {
  if (typeof cwd !== 'string' || !cwd.trim()) return null;
  const cleaned = cwd.trim().replace(/[\\/]+$/, '');
  const base = basename(cleaned).replace(/[\r\n[\]]/g, '').trim();
  if (!base || base === '.' || base === '..') return null;
  return base.slice(0, 64);
}

export function formatPromptContent(rawPrompt, cwd, options = {}) {
  const { includeProjectTag = true, maxChars = DEFAULT_MAX_CHARS } = options;
  let body = rawPrompt.trim();
  if (body.length > maxChars) {
    body = `${body.slice(0, maxChars)}\n...[truncated]`;
  }
  if (includeProjectTag) {
    const tag = sanitizeProjectTag(cwd);
    if (tag) {
      return `[project:${tag}] ${body}`;
    }
  }
  return body;
}

export function buildOriginId(sessionId, promptText) {
  const sid = (typeof sessionId === 'string' && sessionId.trim() ? sessionId.trim() : 'default')
    .replace(/[^a-zA-Z0-9._:-]/g, '_')
    .slice(0, 64);
  const hash = createHash('sha256').update(promptText.trim(), 'utf8').digest('hex').slice(0, 16);
  return `cc:${sid}:${hash}`;
}

export function buildIngestRpcLines({ content, sessionId, originId, allowCloudRead, occurredAt }) {
  const args = {
    content,
    allowCloudRead: Boolean(allowCloudRead),
  };
  if (sessionId) args.sessionId = sessionId;
  if (originId) args.originId = originId;
  if (occurredAt) args.occurredAt = occurredAt;

  return [
    JSON.stringify({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: {
        protocolVersion: '2025-03-26',
        capabilities: {},
        clientInfo: { name: 'memoweft-claude-hook', version: '3.1.3' },
      },
    }),
    JSON.stringify({
      jsonrpc: '2.0',
      method: 'notifications/initialized',
    }),
    JSON.stringify({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: {
        name: 'memoweft_ingest_user_message',
        arguments: args,
      },
    }),
  ];
}

function platformAssetSuffix() {
  const key = `${osPlatform()}:${osArch()}`;
  const map = {
    'win32:x64': '-windows-x64.exe',
    'linux:x64': '-linux-x64',
    'darwin:arm64': '-darwin-arm64',
    'darwin:x64': '-darwin-x64',
  };
  return map[key] || null;
}

function findCachedBinary(env = process.env) {
  const suffix = platformAssetSuffix();
  if (!suffix) return null;

  const roots = [];
  if (env.MEMOWEFT_MCP_CACHE_DIR) {
    roots.push(resolve(env.MEMOWEFT_MCP_CACHE_DIR));
  }
  if (osPlatform() === 'win32' && env.LOCALAPPDATA) {
    roots.push(join(env.LOCALAPPDATA, 'memoweft-mcp', 'bin'));
  }
  roots.push(join(homedir(), '.cache', 'memoweft-mcp'));

  for (const root of roots) {
    if (!existsSync(root)) continue;
    try {
      const entries = readdirSync(root, { withFileTypes: true });
      // Direct asset in MEMOWEFT_MCP_CACHE_DIR
      const direct = entries.find((e) => e.isFile() && e.name.startsWith('memoweft-mcp-') && e.name.endsWith(suffix));
      if (direct) return join(root, direct.name);

      // Versioned subdirectories (e.g. v3.1.3), sorted descending so newest wins
      const versionDirs = entries
        .filter((e) => e.isDirectory() && /^v\d+/.test(e.name))
        .map((e) => e.name)
        .sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
      for (const dirName of versionDirs) {
        const sub = join(root, dirName);
        const match = readdirSync(sub).find((f) => f.startsWith('memoweft-mcp-') && f.endsWith(suffix));
        if (match) return join(sub, match);
      }
    } catch {
      // Ignore unreadable cache dirs and keep searching.
    }
  }
  return null;
}

export function resolveMcpCommand(cfg, env = process.env) {
  const mcpArgs = cfg.dbPath
    ? ['--db', cfg.dbPath, '--owner', cfg.owner]
    : ['--data-dir', cfg.dataDir, '--owner', cfg.owner];

  const override = (env.MEMOWEFT_MCP_BIN || '').trim();
  if (override && existsSync(override)) {
    return { command: override, args: mcpArgs, shell: false };
  }

  const cached = findCachedBinary(env);
  if (cached) {
    return { command: cached, args: mcpArgs, shell: false };
  }

  const repoLauncher = resolve(__dirname, '..', '..', '..', 'packages', 'memoweft-mcp', 'bin', 'memoweft-mcp.mjs');
  if (existsSync(repoLauncher)) {
    return { command: process.execPath, args: [repoLauncher, ...mcpArgs], shell: false };
  }

  if (osPlatform() === 'win32') {
    const npxCli = join(dirname(process.execPath), 'node_modules', 'npm', 'bin', 'npx-cli.js');
    if (existsSync(npxCli)) {
      return { command: process.execPath, args: [npxCli, '-y', 'memoweft-mcp', ...mcpArgs], shell: false };
    }
  }

  return {
    command: 'npx',
    args: ['-y', 'memoweft-mcp', ...mcpArgs],
    shell: false,
  };
}

function sendIngestRpc(cmdSpec, rpcLines, timeoutMs) {
  return new Promise((resolvePromise) => {
    let settled = false;
    const finish = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolvePromise(result);
    };

    let child;
    try {
      child = spawn(cmdSpec.command, cmdSpec.args, {
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
        shell: cmdSpec.shell,
      });
    } catch (err) {
      return finish({ ok: false, error: `spawn failed: ${err instanceof Error ? err.message : String(err)}` });
    }

    let outBuf = '';
    let errBuf = '';

    const timer = setTimeout(() => {
      try {
        child.kill();
      } catch {
        // Best-effort cleanup on timeout.
      }
      finish({ ok: false, error: `timed out after ${timeoutMs}ms` });
    }, timeoutMs);

    child.stdout.on('data', (chunk) => {
      outBuf += chunk.toString('utf8');
    });
    child.stderr.on('data', (chunk) => {
      errBuf += chunk.toString('utf8');
    });
    child.on('error', (err) => {
      finish({ ok: false, error: err.message });
    });
    child.on('close', (code) => {
      const responses = outBuf
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean)
        .map((l) => {
          try {
            return JSON.parse(l);
          } catch {
            return null;
          }
        })
        .filter(Boolean);
      const callResp = responses.find((r) => r.id === 2);
      const stored = Boolean(callResp?.result?.structuredContent?.result?.stored);
      finish({
        ok: code === 0 && stored,
        code,
        stored,
        result: callResp?.result?.structuredContent?.result || null,
        stderr: errBuf.trim(),
      });
    });

    try {
      child.stdin.end(`${rpcLines.join('\n')}\n`);
    } catch (err) {
      finish({ ok: false, error: `stdin write failed: ${err instanceof Error ? err.message : String(err)}` });
    }
  });
}

export async function handleHookPayload(payload, cfg, env = process.env) {
  if (!payload || typeof payload !== 'object') {
    return { action: 'skipped', reason: 'invalid_payload' };
  }
  const eventName = payload.hook_event_name;
  if (eventName && eventName !== 'UserPromptSubmit') {
    return { action: 'skipped', reason: 'unsupported_event' };
  }

  const prompt = typeof payload.prompt === 'string' ? payload.prompt : '';
  const skipCheck = shouldSkipPrompt(prompt, cfg.minChars);
  if (skipCheck.skip) {
    return { action: 'skipped', reason: skipCheck.reason };
  }

  const sessionId = typeof payload.session_id === 'string' && payload.session_id.trim()
    ? `claude-code:${payload.session_id.trim()}`
    : 'claude-code:default';
  const content = formatPromptContent(prompt, payload.cwd, {
    includeProjectTag: cfg.includeProjectTag,
    maxChars: cfg.maxChars,
  });
  const originId = buildOriginId(payload.session_id || 'default', prompt);
  const rpcLines = buildIngestRpcLines({
    content,
    sessionId,
    originId,
    allowCloudRead: cfg.allowCloudRead,
    occurredAt: new Date().toISOString(),
  });

  const cmdSpec = resolveMcpCommand(cfg, env);
  const res = await sendIngestRpc(cmdSpec, rpcLines, cfg.timeoutMs);
  return { action: res.ok ? 'stored' : 'failed', originId, sessionId, ...res };
}

async function readStdinText() {
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function main() {
  const cfg = parseArgs();
  const debugLog = (msg) => {
    if (cfg.debug) process.stderr.write(`[memoweft-autosave] ${msg}\n`);
  };

  try {
    const raw = (await readStdinText()).trim();
    if (!raw) {
      debugLog('empty stdin; skipping');
      return;
    }
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      debugLog('invalid JSON on stdin; skipping');
      return;
    }
    const outcome = await handleHookPayload(payload, cfg);
    debugLog(`${outcome.action}${outcome.reason ? ` (${outcome.reason})` : ''}${outcome.error ? `: ${outcome.error}` : ''}`);
  } catch (err) {
    debugLog(`unexpected error: ${err instanceof Error ? err.message : String(err)}`);
  }
}

const isDirectRun = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (isDirectRun) {
  main().finally(() => {
    process.exit(0);
  });
}
