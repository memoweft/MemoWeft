#!/usr/bin/env node
/**
 * Cross-platform CLI launcher for the pure-Rust `memoweft-mcp` stdio MCP server.
 *
 * Keeps stdout 100% pure JSON-RPC 2.0 traffic: all diagnostics and download messages
 * write strictly to stderr. Verifies SHA-256 against the release SHA256SUMS.txt
 * before caching and executing any downloaded binary.
 */
import { createHash } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { homedir, platform as osPlatform, arch as osArch } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(readFileSync(join(__dirname, '..', 'package.json'), 'utf8'));
const VERSION = pkg.version;
const RELEASE_TAG = `memoweft-mcp-v${VERSION}`;
const RELEASE_MIRRORS = [
  `https://github.com/memoweft/MemoWeft/releases/download/${RELEASE_TAG}`,
  `https://memoweft.com/downloads/memoweft-mcp/v${VERSION}`,
];

function logErr(msg) {
  process.stderr.write(`[memoweft-mcp] ${msg}\n`);
}

function resolvePlatformAsset() {
  const p = osPlatform();
  const a = osArch();
  const map = {
    'win32:x64': `memoweft-mcp-v${VERSION}-windows-x64.exe`,
    'linux:x64': `memoweft-mcp-v${VERSION}-linux-x64`,
    'darwin:arm64': `memoweft-mcp-v${VERSION}-darwin-arm64`,
    'darwin:x64': `memoweft-mcp-v${VERSION}-darwin-x64`,
  };
  const asset = map[`${p}:${a}`];
  if (!asset) {
    throw new Error(
      `Unsupported prebuilt target ${p}/${a}. Build from source with: cargo build --release -p memoweft-mcp`,
    );
  }
  return asset;
}

function cacheRoot() {
  if (process.env.MEMOWEFT_MCP_CACHE_DIR) return resolve(process.env.MEMOWEFT_MCP_CACHE_DIR);
  if (osPlatform() === 'win32' && process.env.LOCALAPPDATA) {
    return join(process.env.LOCALAPPDATA, 'memoweft-mcp', 'bin', `v${VERSION}`);
  }
  return join(homedir(), '.cache', 'memoweft-mcp', `v${VERSION}`);
}

async function fetchBuffer(url, timeoutMs = 30_000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { redirect: 'follow', signal: controller.signal });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching ${url}`);
    }
    return Buffer.from(await res.arrayBuffer());
  } finally {
    clearTimeout(timer);
  }
}

async function downloadVerifiedPair(assetName) {
  let lastErr = null;
  for (const base of RELEASE_MIRRORS) {
    try {
      const [sumsBuf, binBuf] = await Promise.all([
        fetchBuffer(`${base}/SHA256SUMS.txt`, 15_000),
        fetchBuffer(`${base}/${assetName}`, 45_000),
      ]);
      return { sumsBuf, binBuf };
    } catch (err) {
      lastErr = err;
      logErr(`mirror ${base} unavailable (${err instanceof Error ? err.message : String(err)}), trying fallback...`);
    }
  }
  throw lastErr || new Error(`Failed to download ${assetName} from all mirrors`);
}

async function ensureBinary() {
  const override = (process.env.MEMOWEFT_MCP_BIN || '').trim();
  if (override) {
    if (!existsSync(override)) {
      throw new Error(`MEMOWEFT_MCP_BIN points to missing file: ${override}`);
    }
    return override;
  }

  const assetName = resolvePlatformAsset();
  const dir = cacheRoot();
  const binPath = join(dir, assetName);
  if (existsSync(binPath)) return binPath;

  mkdirSync(dir, { recursive: true });
  logErr(`downloading ${assetName} (${RELEASE_TAG})...`);
  const { sumsBuf, binBuf } = await downloadVerifiedPair(assetName);

  const expectedLine = sumsBuf
    .toString('utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .find((l) => l.endsWith(`  ${assetName}`) || l.endsWith(` *${assetName}`));
  if (!expectedLine) {
    throw new Error(`SHA256SUMS.txt does not contain checksum for ${assetName}`);
  }
  const expectedHex = expectedLine.split(/\s+/)[0].toLowerCase();
  const actualHex = createHash('sha256').update(binBuf).digest('hex').toLowerCase();
  if (expectedHex !== actualHex) {
    throw new Error(`SHA-256 mismatch for ${assetName}: expected ${expectedHex}, got ${actualHex}`);
  }

  const tmpPath = `${binPath}.tmp-${process.pid}`;
  writeFileSync(tmpPath, binBuf);
  if (osPlatform() !== 'win32') chmodSync(tmpPath, 0o755);
  renameSync(tmpPath, binPath);
  logErr(`verified SHA-256 and cached at ${binPath}`);
  return binPath;
}

async function main() {
  const cliArgs = process.argv.slice(2);
  if (cliArgs[0] === 'setup-embeddings') {
    const { runSetupCli } = await import('./setup-embeddings.mjs');
    const code = await runSetupCli(cliArgs.slice(1));
    process.exit(code);
  }

  const binPath = await ensureBinary();
  const child = spawn(binPath, cliArgs, {
    stdio: 'inherit',
    windowsHide: true,
  });
  child.on('error', (err) => {
    logErr(`failed to start binary: ${err.message}`);
    process.exit(1);
  });
  child.on('exit', (code, signal) => {
    if (signal) {
      process.kill(process.pid, signal);
    } else {
      process.exit(code ?? 1);
    }
  });
}

main().catch((err) => {
  logErr(err instanceof Error ? err.message : String(err));
  logErr('Fallback: build from source via `cargo build --release -p memoweft-mcp` (https://github.com/memoweft/MemoWeft).');
  process.exit(1);
});
