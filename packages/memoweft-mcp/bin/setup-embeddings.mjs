#!/usr/bin/env node
/**
 * One-command downloader for Memoweft's optional local 300M CPU ONNX embedding model
 * (`embeddinggemma-300m-q4`) and matching ONNX Runtime v1.24.4 shared library.
 *
 * Streams downloads directly to disk with strict SHA-256 verification and manages the
 * `.downloading` sentinel recognized by `weft-memory` so live MCP servers never read
 * partially written weights.
 *
 * Usage:
 *   npx -y memoweft-mcp setup-embeddings [--data-dir ~/.memoweft]
 *                                        [--hf-endpoint https://huggingface.co]
 *                                        [--skip-runtime] [--force] [--dry-run]
 */
import { createHash } from 'node:crypto';
import {
  chmodSync,
  copyFileSync,
  createReadStream,
  createWriteStream,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  realpathSync,
  renameSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { homedir, platform as osPlatform, arch as osArch, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

export const MODEL_DIR_NAME = 'embeddinggemma-300m-q4';
export const DEFAULT_HF_ENDPOINT = 'https://huggingface.co';
export const HF_REPO = 'onnx-community/embeddinggemma-300m-ONNX';
export const ORT_VERSION = '1.24.4';

export const MODEL_FILES = [
  {
    name: 'tokenizer.json',
    remotePath: 'tokenizer.json',
    size: 20_323_312,
    sha256: '4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47',
  },
  {
    name: 'model_q4.onnx',
    remotePath: 'onnx/model_q4.onnx',
    size: 519_322,
    sha256: 'ad1dfee81a70f7944b9b9d1cc6e48075b832881cf33fab2f2b248be78f3f0043',
  },
  {
    name: 'model_q4.onnx_data',
    remotePath: 'onnx/model_q4.onnx_data',
    size: 196_725_760,
    sha256: '599962c3143b040de2dd05e5975be3e9091dd067cacc6a8f7186e3203bab9e02',
  },
];

export const ORT_ARCHIVES = {
  'win32:x64': {
    asset: `onnxruntime-win-x64-${ORT_VERSION}.zip`,
    url: `https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-win-x64-${ORT_VERSION}.zip`,
    sha256: 'd2319fddfb6ea4db99ccc4b60c85c517bcd855721f5daa6a06d40d7cb2ee2357',
    size: 74_442_783,
    targetLib: 'onnxruntime.dll',
    optionalLibs: ['onnxruntime_providers_shared.dll'],
    libPattern: /^onnxruntime\.dll$/i,
  },
  'linux:x64': {
    asset: `onnxruntime-linux-x64-${ORT_VERSION}.tgz`,
    url: `https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz`,
    sha256: '3a211fbea252c1e66290658f1b735b772056149f28321e71c308942cdb54b747',
    size: 8_155_822,
    targetLib: 'libonnxruntime.so',
    optionalLibs: [],
    libPattern: /^libonnxruntime\.so(\.\d+)*$/,
  },
  'darwin:arm64': {
    asset: `onnxruntime-osx-arm64-${ORT_VERSION}.tgz`,
    url: `https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-osx-arm64-${ORT_VERSION}.tgz`,
    sha256: '93787795f47e1eee369182e43ed51b9e5da0878ab0346aecf4258979b8bba989',
    size: 30_937_282,
    targetLib: 'libonnxruntime.dylib',
    optionalLibs: [],
    libPattern: /^libonnxruntime(\.\d+)*\.dylib$/,
  },
};

function stripTrailingSlashes(raw) {
  let end = raw.length;
  while (end > 0 && raw.charCodeAt(end - 1) === 47) end -= 1;
  return raw.slice(0, end);
}

export function parseSetupArgs(argv = process.argv.slice(2), env = process.env) {
  const opts = {
    dataDir: resolve((env.MEMOWEFT_DATA_DIR || '').trim() || join(homedir(), '.memoweft')),
    hfEndpoint: stripTrailingSlashes((env.HF_ENDPOINT || '').trim() || DEFAULT_HF_ENDPOINT),
    skipRuntime: false,
    force: false,
    dryRun: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      i += 1;
      return argv[i];
    };
    if (arg === '-h' || arg === '--help') {
      opts.help = true;
    } else if (arg === '--data-dir') {
      const v = (next() || '').trim();
      if (v) opts.dataDir = resolve(v);
    } else if (arg === '--hf-endpoint') {
      const v = (next() || '').trim();
      if (v) opts.hfEndpoint = stripTrailingSlashes(v);
    } else if (arg === '--skip-runtime') {
      opts.skipRuntime = true;
    } else if (arg === '--force') {
      opts.force = true;
    } else if (arg === '--dry-run') {
      opts.dryRun = true;
    } else {
      throw new Error(`Unknown argument for setup-embeddings: ${arg}`);
    }
  }
  return opts;
}

export function buildSetupPlan(opts, targetPlatform = osPlatform(), targetArch = osArch()) {
  const modelDir = join(opts.dataDir, 'models', MODEL_DIR_NAME);
  const files = MODEL_FILES.map((f) => ({
    ...f,
    url: `${opts.hfEndpoint}/${HF_REPO}/resolve/main/${f.remotePath}`,
    destPath: join(modelDir, f.name),
  }));
  const runtimeKey = `${targetPlatform}:${targetArch}`;
  const runtime = opts.skipRuntime ? null : ORT_ARCHIVES[runtimeKey] || null;
  const runtimeWarning = !opts.skipRuntime && !runtime
    ? `No prebuilt ONNX Runtime v${ORT_VERSION} archive for ${runtimeKey}. Install onnxruntime via your package manager (e.g. 'brew install onnxruntime') and set ORT_DYLIB_PATH.`
    : null;
  return { modelDir, files, runtime, runtimeKey, runtimeWarning };
}

export function sha256File(filePath) {
  return new Promise((resolvePromise, rejectPromise) => {
    const hash = createHash('sha256');
    const stream = createReadStream(filePath);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('error', rejectPromise);
    stream.on('end', () => resolvePromise(hash.digest('hex')));
  });
}

async function downloadVerifiedFile(url, destPath, expectedSha256, label, log) {
  const tmpPath = `${destPath}.tmp-${process.pid}`;
  try {
    log(`downloading ${label} from ${url} ...`);
    const res = await fetch(url, { redirect: 'follow' });
    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status} downloading ${url}`);
    }
    const hash = createHash('sha256');
    const out = createWriteStream(tmpPath);
    const reader = res.body.getReader();

    await new Promise((resolvePromise, rejectPromise) => {
      out.on('error', rejectPromise);
      out.on('finish', resolvePromise);
      (async () => {
        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            hash.update(value);
            if (!out.write(value)) {
              await new Promise((r) => out.once('drain', r));
            }
          }
          out.end();
        } catch (err) {
          out.destroy();
          rejectPromise(err);
        }
      })();
    });

    const actual = hash.digest('hex').toLowerCase();
    if (expectedSha256 && actual !== expectedSha256.toLowerCase()) {
      throw new Error(`SHA-256 mismatch for ${label}: expected ${expectedSha256}, got ${actual}`);
    }
    renameSync(tmpPath, destPath);
    log(`verified ${label} (sha256: ${actual.slice(0, 12)}...)`);
  } catch (err) {
    rmSync(tmpPath, { force: true });
    throw err;
  }
}

function findFilesRecursive(rootDir) {
  const out = [];
  for (const entry of readdirSync(rootDir, { withFileTypes: true })) {
    const full = join(rootDir, entry.name);
    if (entry.isDirectory()) {
      out.push(...findFilesRecursive(full));
    } else {
      out.push({ name: entry.name, path: full, isSymlink: entry.isSymbolicLink() });
    }
  }
  return out;
}

function extractArchive(archivePath, extractDir) {
  const isZip = archivePath.toLowerCase().endsWith('.zip');
  const tarArgs = isZip ? ['-xf', archivePath, '-C', extractDir] : ['-xzf', archivePath, '-C', extractDir];
  const res = spawnSync('tar', tarArgs, { encoding: 'utf8', windowsHide: true });
  if (res.status === 0) return;

  if (isZip && osPlatform() === 'win32') {
    const ps = spawnSync(
      'powershell.exe',
      [
        '-NoProfile',
        '-NonInteractive',
        '-Command',
        `Expand-Archive -LiteralPath '${archivePath.replace(/'/g, "''")}' -DestinationPath '${extractDir.replace(/'/g, "''")}' -Force`,
      ],
      { encoding: 'utf8', windowsHide: true },
    );
    if (ps.status === 0) return;
    throw new Error(`Failed to extract ${archivePath}: ${ps.stderr || res.stderr}`);
  }
  throw new Error(`Failed to extract ${archivePath} via tar: ${res.stderr || `exit ${res.status}`}`);
}

function installRuntimeFromArchive(archivePath, runtimeSpec, modelDir, log) {
  const extractDir = mkdtempSync(join(tmpdir(), 'memoweft-ort-extract-'));
  try {
    extractArchive(archivePath, extractDir);
    const allFiles = findFilesRecursive(extractDir);
    const libMatches = allFiles.filter((f) => runtimeSpec.libPattern.test(f.name));
    if (libMatches.length === 0) {
      throw new Error(`Could not locate ${runtimeSpec.targetLib} inside ${runtimeSpec.asset}`);
    }
    // Prefer real regular files over symlinks, and resolve symlinks so we copy actual bytes.
    const chosen = libMatches.find((f) => !f.isSymlink) || libMatches[0];
    const resolvedSrc = realpathSync(chosen.path);
    const destLib = join(modelDir, runtimeSpec.targetLib);
    copyFileSync(resolvedSrc, destLib);
    if (osPlatform() !== 'win32') chmodSync(destLib, 0o755);
    log(`installed runtime library -> ${destLib}`);

    for (const optName of runtimeSpec.optionalLibs) {
      const opt = allFiles.find((f) => f.name.toLowerCase() === optName.toLowerCase());
      if (opt) {
        const optDest = join(modelDir, optName);
        copyFileSync(realpathSync(opt.path), optDest);
      }
    }
  } finally {
    rmSync(extractDir, { recursive: true, force: true });
  }
}

export async function runSetupEmbeddings(opts, deps = {}) {
  const log = deps.log || ((msg) => process.stderr.write(`[memoweft-setup] ${msg}\n`));
  const plan = deps.plan || buildSetupPlan(opts);

  if (opts.dryRun) {
    const lines = [
      `Target directory: ${plan.modelDir}`,
      ...plan.files.map((f) => `  - ${f.name} (${(f.size / 1e6).toFixed(1)} MB) <- ${f.url}`),
    ];
    if (plan.runtime) {
      lines.push(
        `  - ${plan.runtime.targetLib} (from ${plan.runtime.asset}, ${(plan.runtime.size / 1e6).toFixed(1)} MB) <- ${plan.runtime.url}`,
      );
    } else if (plan.runtimeWarning) {
      lines.push(`  ! ${plan.runtimeWarning}`);
    }
    return { dryRun: true, plan, summary: lines.join('\n') };
  }

  mkdirSync(plan.modelDir, { recursive: true });
  const sentinel = join(plan.modelDir, '.downloading');
  writeFileSync(sentinel, `${new Date().toISOString()}\n`, 'utf8');

  let completed = false;
  try {
    for (const file of plan.files) {
      if (!opts.force && existsSync(file.destPath)) {
        const existingSha = await sha256File(file.destPath);
        if (existingSha.toLowerCase() === file.sha256.toLowerCase()) {
          log(`already verified ${file.name}; skipping`);
          continue;
        }
      }
      await downloadVerifiedFile(file.url, file.destPath, file.sha256, file.name, log);
    }

    if (plan.runtime) {
      const destLib = join(plan.modelDir, plan.runtime.targetLib);
      if (opts.force || !existsSync(destLib)) {
        const dlDir = mkdtempSync(join(tmpdir(), 'memoweft-ort-dl-'));
        try {
          const archivePath = join(dlDir, plan.runtime.asset);
          await downloadVerifiedFile(
            plan.runtime.url,
            archivePath,
            plan.runtime.sha256,
            plan.runtime.asset,
            log,
          );
          installRuntimeFromArchive(archivePath, plan.runtime, plan.modelDir, log);
        } finally {
          rmSync(dlDir, { recursive: true, force: true });
        }
      } else {
        log(`runtime library already present (${destLib}); skipping`);
      }
    } else if (plan.runtimeWarning) {
      log(plan.runtimeWarning);
    }

    rmSync(sentinel, { force: true });
    completed = true;
    log(`ready! Hybrid FTS5 + local 300M CPU ONNX search is now active in ${plan.modelDir}`);
    return { dryRun: false, completed, plan };
  } catch (err) {
    // Keep `.downloading` sentinel intact on failure so live servers never load half-written weights.
    throw err;
  }
}

function usage() {
  return [
    'Usage: npx -y memoweft-mcp setup-embeddings [options]',
    '',
    'Downloads the optional local 300M CPU ONNX embedding model (embeddinggemma-300m-q4)',
    `and ONNX Runtime v${ORT_VERSION} shared library into <data-dir>/models/${MODEL_DIR_NAME}/.`,
    '',
    'Options:',
    '  --data-dir <path>      Memoweft data directory (default: ~/.memoweft)',
    '  --hf-endpoint <url>    HuggingFace mirror base URL (default: https://huggingface.co; env: HF_ENDPOINT)',
    '  --skip-runtime         Download only the ONNX model + tokenizer (use existing onnxruntime)',
    '  --force                Re-download even if existing files pass SHA-256 verification',
    '  --dry-run              Show planned downloads and paths without writing files',
    '  -h, --help             Show this help message',
  ].join('\n');
}

export async function runSetupCli(argv = process.argv.slice(2)) {
  const opts = parseSetupArgs(argv);
  if (opts.help) {
    process.stdout.write(`${usage()}\n`);
    return 0;
  }
  const result = await runSetupEmbeddings(opts);
  if (result.dryRun) {
    process.stdout.write(`${result.summary}\n`);
  }
  return 0;
}

const isDirectRun = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (isDirectRun) {
  runSetupCli().then(
    (code) => process.exit(code),
    (err) => {
      process.stderr.write(`[memoweft-setup] ${err instanceof Error ? err.message : String(err)}\n`);
      process.exit(1);
    },
  );
}
