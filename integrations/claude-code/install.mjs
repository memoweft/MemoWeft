#!/usr/bin/env node
/**
 * Safe, idempotent installer for the Memoweft Claude Code integration:
 *   1. Copies `hooks/memoweft-autosave.mjs` to `<data-dir>/hooks/memoweft-autosave.mjs`.
 *   2. Copies `SKILL.md` to `<claude-dir>/skills/memoweft/SKILL.md` (unless `--no-skill`).
 *   3. Backs up `<claude-dir>/settings.json` and merges the `UserPromptSubmit` hook entry
 *      without touching existing settings or unrelated hooks.
 *
 * Usage:
 *   node integrations/claude-code/install.mjs [--data-dir ~/.memoweft] [--owner <user>]
 *                                            [--local-only] [--dry-run] [--uninstall]
 */
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, userInfo } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const HOOK_FILENAME = 'memoweft-autosave.mjs';

function defaultOwner() {
  const fromEnv = (process.env.MEMOWEFT_OWNER_ID || process.env.USER || process.env.USERNAME || '').trim();
  if (fromEnv) return fromEnv;
  try {
    const u = userInfo().username?.trim();
    if (u) return u;
  } catch {
    // Ignore restricted userInfo errors.
  }
  return 'owner-local-default';
}

function normalizePathForCommand(value) {
  const s = String(value);
  return process.platform === 'win32' ? s.replace(/\\/g, '/') : s;
}

function quoteArg(value) {
  return `"${String(value).replace(/(["\\])/g, '\\$1')}"`;
}

export function buildHookCommand({ hookPath, dataDir, owner, allowCloudRead }) {
  const parts = [
    'node',
    quoteArg(normalizePathForCommand(hookPath)),
    '--data-dir',
    quoteArg(normalizePathForCommand(dataDir)),
    '--owner',
    quoteArg(owner),
    allowCloudRead ? '--allow-cloud-read' : '--local-only',
  ];
  return parts.join(' ');
}

function isMemoweftHookAction(action) {
  return (
    action &&
    typeof action === 'object' &&
    action.type === 'command' &&
    typeof action.command === 'string' &&
    action.command.includes(HOOK_FILENAME)
  );
}

export function mergeClaudeSettings(existingSettings, hookCommand) {
  const settings = existingSettings && typeof existingSettings === 'object' && !Array.isArray(existingSettings)
    ? structuredClone(existingSettings)
    : {};

  if (!settings.hooks || typeof settings.hooks !== 'object' || Array.isArray(settings.hooks)) {
    settings.hooks = {};
  }
  const existingEntries = Array.isArray(settings.hooks.UserPromptSubmit)
    ? settings.hooks.UserPromptSubmit
    : [];

  let updatedInPlace = false;
  const nextEntries = existingEntries.map((entry) => {
    if (!entry || typeof entry !== 'object' || !Array.isArray(entry.hooks)) return entry;
    const hasMemoweft = entry.hooks.some(isMemoweftHookAction);
    if (!hasMemoweft) return entry;

    let replacedFirst = false;
    const dedupedHooks = [];
    for (const h of entry.hooks) {
      if (isMemoweftHookAction(h)) {
        if (!updatedInPlace && !replacedFirst) {
          dedupedHooks.push({ type: 'command', command: hookCommand });
          updatedInPlace = true;
          replacedFirst = true;
        }
      } else {
        dedupedHooks.push(h);
      }
    }
    return { ...entry, hooks: dedupedHooks };
  });

  if (!updatedInPlace) {
    nextEntries.push({
      hooks: [{ type: 'command', command: hookCommand }],
    });
  }

  settings.hooks.UserPromptSubmit = nextEntries;
  return settings;
}

export function removeClaudeSettings(existingSettings) {
  if (!existingSettings || typeof existingSettings !== 'object' || Array.isArray(existingSettings)) {
    return { settings: {}, removed: false };
  }
  const settings = structuredClone(existingSettings);
  if (!settings.hooks || typeof settings.hooks !== 'object' || !Array.isArray(settings.hooks.UserPromptSubmit)) {
    return { settings, removed: false };
  }

  let removed = false;
  const remaining = [];
  for (const entry of settings.hooks.UserPromptSubmit) {
    if (!entry || typeof entry !== 'object' || !Array.isArray(entry.hooks)) {
      remaining.push(entry);
      continue;
    }
    const keptHooks = entry.hooks.filter((h) => {
      if (isMemoweftHookAction(h)) {
        removed = true;
        return false;
      }
      return true;
    });
    if (keptHooks.length > 0) {
      remaining.push({ ...entry, hooks: keptHooks });
    }
  }

  if (remaining.length > 0) {
    settings.hooks.UserPromptSubmit = remaining;
  } else {
    delete settings.hooks.UserPromptSubmit;
    if (Object.keys(settings.hooks).length === 0) {
      delete settings.hooks;
    }
  }
  return { settings, removed };
}

export function parseInstallArgs(argv = process.argv.slice(2)) {
  const opts = {
    dataDir: resolve(process.env.MEMOWEFT_DATA_DIR || join(homedir(), '.memoweft')),
    claudeDir: resolve(join(homedir(), '.claude')),
    owner: defaultOwner(),
    allowCloudRead: true,
    installSkill: true,
    dryRun: false,
    uninstall: false,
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
    } else if (arg === '--claude-dir') {
      const v = (next() || '').trim();
      if (v) opts.claudeDir = resolve(v);
    } else if (arg === '--owner') {
      const v = (next() || '').trim();
      if (v) opts.owner = v;
    } else if (arg === '--local-only') {
      opts.allowCloudRead = false;
    } else if (arg === '--allow-cloud-read') {
      opts.allowCloudRead = true;
    } else if (arg === '--no-skill') {
      opts.installSkill = false;
    } else if (arg === '--dry-run') {
      opts.dryRun = true;
    } else if (arg === '--uninstall') {
      opts.uninstall = true;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return opts;
}

function readSettingsJson(settingsPath) {
  if (!existsSync(settingsPath)) return { exists: false, raw: '', parsed: {} };
  const raw = readFileSync(settingsPath, 'utf8');
  if (!raw.trim()) return { exists: true, raw, parsed: {} };
  try {
    return { exists: true, raw, parsed: JSON.parse(raw) };
  } catch (err) {
    throw new Error(`Refusing to modify invalid JSON at ${settingsPath}: ${err.message}`);
  }
}

export function runInstall(opts) {
  const srcHook = join(__dirname, 'hooks', HOOK_FILENAME);
  const srcSkill = join(__dirname, 'SKILL.md');
  const destHook = join(opts.dataDir, 'hooks', HOOK_FILENAME);
  const destSkill = join(opts.claudeDir, 'skills', 'memoweft', 'SKILL.md');
  const settingsPath = join(opts.claudeDir, 'settings.json');
  const actions = [];

  if (opts.uninstall) {
    const loaded = readSettingsJson(settingsPath);
    const { settings: nextSettings, removed } = removeClaudeSettings(loaded.parsed);
    const serialized = `${JSON.stringify(nextSettings, null, 2)}\n`;
    let backupPath = null;

    if (removed && loaded.exists) {
      backupPath = `${settingsPath}.bak.${Date.now()}`;
      actions.push(`update ${settingsPath} (remove Memoweft UserPromptSubmit hook; backup at ${backupPath})`);
      if (!opts.dryRun) {
        copyFileSync(settingsPath, backupPath);
        writeFileSync(settingsPath, serialized, 'utf8');
      }
    }
    if (existsSync(destHook)) {
      actions.push(`remove ${destHook}`);
      if (!opts.dryRun) rmSync(destHook, { force: true });
    }
    if (existsSync(destSkill)) {
      actions.push(`remove ${destSkill}`);
      if (!opts.dryRun) rmSync(destSkill, { force: true });
    }
    return { mode: 'uninstall', dryRun: opts.dryRun, removed, backupPath, settingsPath, destHook, destSkill, actions };
  }

  const hookCommand = buildHookCommand({
    hookPath: destHook,
    dataDir: opts.dataDir,
    owner: opts.owner,
    allowCloudRead: opts.allowCloudRead,
  });

  const loaded = readSettingsJson(settingsPath);
  const nextSettings = mergeClaudeSettings(loaded.parsed, hookCommand);
  const serialized = `${JSON.stringify(nextSettings, null, 2)}\n`;
  const settingsChanged = !loaded.exists || loaded.raw !== serialized;
  let backupPath = null;

  actions.push(`copy hook -> ${destHook}`);
  if (opts.installSkill) actions.push(`copy skill -> ${destSkill}`);
  if (settingsChanged) {
    if (loaded.exists) {
      backupPath = `${settingsPath}.bak.${Date.now()}`;
      actions.push(`backup ${settingsPath} -> ${backupPath}`);
    }
    actions.push(`merge UserPromptSubmit hook into ${settingsPath}`);
  } else {
    actions.push(`settings already up to date (${settingsPath})`);
  }

  if (!opts.dryRun) {
    mkdirSync(dirname(destHook), { recursive: true });
    copyFileSync(srcHook, destHook);

    if (opts.installSkill) {
      mkdirSync(dirname(destSkill), { recursive: true });
      copyFileSync(srcSkill, destSkill);
    }

    if (settingsChanged) {
      mkdirSync(dirname(settingsPath), { recursive: true });
      if (loaded.exists && backupPath) {
        copyFileSync(settingsPath, backupPath);
      }
      writeFileSync(settingsPath, serialized, 'utf8');
    }
  }

  return {
    mode: 'install',
    dryRun: opts.dryRun,
    hookCommand,
    backupPath,
    settingsPath,
    destHook,
    destSkill,
    settingsChanged,
    actions,
  };
}

function usage() {
  return [
    'Usage: node integrations/claude-code/install.mjs [options]',
    '',
    'Options:',
    '  --data-dir <path>    Memoweft data directory (default: ~/.memoweft)',
    '  --claude-dir <path>  Claude Code config directory (default: ~/.claude)',
    '  --owner <id>         Owner namespace (default: current OS username)',
    '  --allow-cloud-read   Allow --tier cloud recalls to read non-secret prompts (default)',
    '  --local-only         Keep all auto-saved prompts local-only (hidden from --tier cloud)',
    '  --no-skill           Install only the UserPromptSubmit hook (skip SKILL.md)',
    '  --dry-run            Preview planned changes without writing files',
    '  --uninstall          Remove the Memoweft hook and skill cleanly',
    '  -h, --help           Show this help message',
  ].join('\n');
}

const isDirectRun = process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
if (isDirectRun) {
  try {
    const opts = parseInstallArgs();
    if (opts.help) {
      process.stdout.write(`${usage()}\n`);
      process.exit(0);
    }
    const res = runInstall(opts);
    const prefix = res.dryRun ? '[dry-run] ' : '';
    for (const line of res.actions) {
      process.stdout.write(`${prefix}${line}\n`);
    }
    if (res.mode === 'install') {
      process.stdout.write('\nPrivacy mode:\n');
      if (opts.allowCloudRead) {
        process.stdout.write(
          '  - Non-secret prompts are readable by Claude Code (--tier cloud).\n' +
          '  - Built-in Rust secret detection still forces keys/passwords/tokens to local-only.\n' +
          '  - Re-run with --local-only if you only want local models (Ollama/llama.cpp) to read them.\n',
        );
      } else {
        process.stdout.write(
          '  - Strict --local-only mode: auto-saved prompts stay hidden from --tier cloud queries.\n',
        );
      }
      process.stdout.write('\nNext step (if you have not added the MCP server yet):\n');
      process.stdout.write(
        `  claude mcp add memoweft -- npx -y memoweft-mcp --data-dir ${quoteArg(normalizePathForCommand(opts.dataDir))} --owner ${quoteArg(opts.owner)} --tier ${opts.allowCloudRead ? 'cloud' : 'local'}\n`,
      );
    }
  } catch (err) {
    process.stderr.write(`[memoweft-install] ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  }
}
