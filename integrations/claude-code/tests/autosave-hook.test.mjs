import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  buildIngestRpcLines,
  buildOriginId,
  formatPromptContent,
  parseArgs,
  shouldSkipPrompt,
} from '../hooks/memoweft-autosave.mjs';
import {
  buildHookCommand,
  mergeClaudeSettings,
  removeClaudeSettings,
  runInstall,
} from '../install.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const HOOK_SCRIPT = resolve(__dirname, '..', 'hooks', 'memoweft-autosave.mjs');
const REPO_ROOT = resolve(__dirname, '..', '..', '..');

function resolveTestMcpBinary() {
  const fromEnv = (process.env.MEMOWEFT_MCP_BIN || '').trim();
  if (fromEnv && existsSync(fromEnv)) return fromEnv;
  const exe = process.platform === 'win32' ? 'memoweft-mcp.exe' : 'memoweft-mcp';
  const candidate = join(REPO_ROOT, 'target', 'release', exe);
  if (existsSync(candidate)) return candidate;
  return null;
}

function callMcpTool(binPath, args, toolName, toolArgs) {
  const lines = [
    JSON.stringify({
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: '2025-03-26', capabilities: {}, clientInfo: { name: 'test', version: '1.0' } },
    }),
    JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }),
    JSON.stringify({
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: toolName, arguments: toolArgs },
    }),
  ];
  const proc = spawnSync(binPath, args, {
    input: `${lines.join('\n')}\n`,
    encoding: 'utf8',
    windowsHide: true,
    timeout: 10_000,
  });
  assert.equal(proc.status, 0, `memoweft-mcp failed: ${proc.stderr}`);
  const parsed = proc.stdout
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l));
  const resp = parsed.find((m) => m.id === 2);
  assert.ok(resp, `missing id=2 response in ${proc.stdout}`);
  assert.equal(resp.error, undefined, `unexpected JSON-RPC error: ${JSON.stringify(resp.error)}`);
  return resp.result.structuredContent.result;
}

test('shouldSkipPrompt filters slash commands, trivial acks, and empty inputs while keeping real prompts', () => {
  assert.equal(shouldSkipPrompt('').skip, true);
  assert.equal(shouldSkipPrompt('   \n  ').skip, true);
  assert.equal(shouldSkipPrompt('/clear').reason, 'slash_command');
  assert.equal(shouldSkipPrompt('/compact keep summary').reason, 'slash_command');
  assert.equal(shouldSkipPrompt('ok!').reason, 'trivial_ack');
  assert.equal(shouldSkipPrompt('thanks.').reason, 'trivial_ack');
  assert.equal(shouldSkipPrompt('继续').reason, 'trivial_ack');
  assert.equal(shouldSkipPrompt('好的。').reason, 'trivial_ack');
  assert.equal(shouldSkipPrompt('hi').reason, 'trivial_ack');
  assert.equal(shouldSkipPrompt('fix it').reason, 'too_short');

  assert.equal(shouldSkipPrompt('Switch the Postgres port to 5433 in staging').skip, false);
  assert.equal(shouldSkipPrompt('记住本项目默认使用 pnpm').skip, false);
});

test('buildOriginId is deterministic per session and normalized prompt', () => {
  const a = buildOriginId('sess-01', 'Use port 8443 for local dev  ');
  const b = buildOriginId('sess-01', '  Use port 8443 for local dev');
  const c = buildOriginId('sess-02', 'Use port 8443 for local dev');
  assert.equal(a, b);
  assert.notEqual(a, c);
  assert.match(a, /^cc:sess-01:[0-9a-f]{16}$/);
});

test('formatPromptContent tags only cwd basename and truncates oversized text', () => {
  const tagged = formatPromptContent('Deploy to staging on Fridays', '/home/alice/work/my-service');
  assert.equal(tagged, '[project:my-service] Deploy to staging on Fridays');
  assert.equal(tagged.includes('/home/alice'), false);

  const untagged = formatPromptContent('Deploy to staging on Fridays', '/home/alice/work/my-service', {
    includeProjectTag: false,
  });
  assert.equal(untagged, 'Deploy to staging on Fridays');

  const truncated = formatPromptContent('x'.repeat(200), null, { maxChars: 128 });
  assert.equal(truncated.endsWith('\n...[truncated]'), true);
  assert.equal(truncated.length, 128 + '\n...[truncated]'.length);
});

test('parseArgs defaults to fail-closed local-only and respects flags', () => {
  const d = parseArgs([], {});
  assert.equal(d.allowCloudRead, false);

  const custom = parseArgs(
    ['--data-dir', '/tmp/mw', '--owner', 'alice', '--allow-cloud-read', '--min-chars', '16'],
    {},
  );
  assert.equal(custom.owner, 'alice');
  assert.equal(custom.allowCloudRead, true);
  assert.equal(custom.minChars, 16);

  const lines = buildIngestRpcLines({
    content: 'hello world test',
    sessionId: 'claude-code:s1',
    originId: 'cc:s1:0123456789abcdef',
    allowCloudRead: false,
  });
  assert.equal(lines.length, 3);
  const call = JSON.parse(lines[2]);
  assert.equal(call.params.name, 'memoweft_ingest_user_message');
  assert.equal(call.params.arguments.allowCloudRead, false);
});

test('mergeClaudeSettings and removeClaudeSettings are idempotent and preserve sibling hooks', () => {
  const initial = {
    theme: 'dark',
    hooks: {
      PreToolUse: [{ matcher: 'Bash', hooks: [{ type: 'command', command: 'echo guard' }] }],
      UserPromptSubmit: [{ hooks: [{ type: 'command', command: 'echo other-hook' }] }],
    },
  };
  const cmd1 = buildHookCommand({
    hookPath: '/tmp/memoweft/hooks/memoweft-autosave.mjs',
    dataDir: '/tmp/memoweft',
    owner: 'alice',
    allowCloudRead: true,
  });
  const merged1 = mergeClaudeSettings(initial, cmd1);
  assert.equal(merged1.theme, 'dark');
  assert.equal(merged1.hooks.PreToolUse.length, 1);
  assert.equal(merged1.hooks.UserPromptSubmit.length, 2);

  // Second merge updates in place without duplicating
  const cmd2 = buildHookCommand({
    hookPath: '/tmp/memoweft/hooks/memoweft-autosave.mjs',
    dataDir: '/tmp/memoweft',
    owner: 'alice',
    allowCloudRead: false,
  });
  const merged2 = mergeClaudeSettings(merged1, cmd2);
  assert.equal(merged2.hooks.UserPromptSubmit.length, 2);
  assert.equal(merged2.hooks.UserPromptSubmit[1].hooks[0].command, cmd2);

  // Uninstall removes only Memoweft while preserving other hooks
  const { settings: afterRemove, removed } = removeClaudeSettings(merged2);
  assert.equal(removed, true);
  assert.equal(afterRemove.hooks.UserPromptSubmit.length, 1);
  assert.equal(afterRemove.hooks.UserPromptSubmit[0].hooks[0].command, 'echo other-hook');
  assert.equal(afterRemove.hooks.PreToolUse.length, 1);
});

test('install.mjs supports dry-run, idempotent install with backup, and clean uninstall', () => {
  const sandbox = mkdtempSync(join(tmpdir(), 'memoweft-cc-install-'));
  try {
    const dataDir = join(sandbox, 'data');
    const claudeDir = join(sandbox, 'claude');
    const settingsPath = join(claudeDir, 'settings.json');

    // Dry-run does not create files
    const dry = runInstall({
      dataDir,
      claudeDir,
      owner: 'tester',
      allowCloudRead: true,
      installSkill: true,
      dryRun: true,
      uninstall: false,
    });
    assert.equal(dry.dryRun, true);
    assert.equal(existsSync(settingsPath), false);
    assert.equal(existsSync(dry.destHook), false);

    // Seed an existing settings.json to verify backup & non-destructive merge
    const first = runInstall({
      dataDir,
      claudeDir,
      owner: 'tester',
      allowCloudRead: true,
      installSkill: true,
      dryRun: false,
      uninstall: false,
    });
    assert.equal(existsSync(first.destHook), true);
    assert.equal(existsSync(first.destSkill), true);
    assert.equal(existsSync(settingsPath), true);

    // Idempotent second run changes nothing
    const second = runInstall({
      dataDir,
      claudeDir,
      owner: 'tester',
      allowCloudRead: true,
      installSkill: true,
      dryRun: false,
      uninstall: false,
    });
    assert.equal(second.settingsChanged, false);

    // Updating flag creates a backup and modifies in place
    const third = runInstall({
      dataDir,
      claudeDir,
      owner: 'tester',
      allowCloudRead: false,
      installSkill: true,
      dryRun: false,
      uninstall: false,
    });
    assert.equal(third.settingsChanged, true);
    assert.ok(third.backupPath && existsSync(third.backupPath));
    const parsed = JSON.parse(readFileSync(settingsPath, 'utf8'));
    assert.equal(parsed.hooks.UserPromptSubmit.length, 1);
    assert.match(parsed.hooks.UserPromptSubmit[0].hooks[0].command, /--local-only/);

    // Clean uninstall removes hook, skill, and UserPromptSubmit section
    const uninstalled = runInstall({
      dataDir,
      claudeDir,
      owner: 'tester',
      allowCloudRead: false,
      installSkill: true,
      dryRun: false,
      uninstall: true,
    });
    assert.equal(uninstalled.removed, true);
    assert.equal(existsSync(first.destHook), false);
    assert.equal(existsSync(first.destSkill), false);
    const cleaned = JSON.parse(readFileSync(settingsPath, 'utf8'));
    assert.equal(cleaned.hooks, undefined);
  } finally {
    rmSync(sandbox, { recursive: true, force: true });
  }
});

test('hook subprocess never writes to stdout and always exits 0 on invalid stdin', () => {
  const proc = spawnSync(process.execPath, [HOOK_SCRIPT], {
    input: '{not-valid-json',
    encoding: 'utf8',
    windowsHide: true,
    timeout: 5_000,
  });
  assert.equal(proc.status, 0);
  assert.equal(proc.stdout, '');
});

test('E2E: hook persists to real memoweft-mcp, deduplicates, and protects secrets from cloud tier', (t) => {
  const binPath = resolveTestMcpBinary();
  if (!binPath) {
    if (process.env.MEMOWEFT_REQUIRE_E2E === '1') {
      assert.fail('MEMOWEFT_REQUIRE_E2E=1 but no memoweft-mcp binary was found');
    }
    t.skip('Skipping real MCP E2E test (set MEMOWEFT_MCP_BIN or run cargo build --release -p memoweft-mcp)');
    return;
  }

  const sandbox = mkdtempSync(join(tmpdir(), 'memoweft-cc-e2e-'));
  try {
    const dataDir = join(sandbox, 'store');
    const owner = 'hook-e2e-user';
    const env = { ...process.env, MEMOWEFT_MCP_BIN: binPath };

    const runHook = (payload, extraFlags = []) => {
      const proc = spawnSync(
        process.execPath,
        [HOOK_SCRIPT, '--data-dir', dataDir, '--owner', owner, ...extraFlags],
        {
          input: JSON.stringify(payload),
          encoding: 'utf8',
          env,
          windowsHide: true,
          timeout: 10_000,
        },
      );
      assert.equal(proc.status, 0, `hook exited ${proc.status}: ${proc.stderr}`);
      assert.equal(proc.stdout, '', `hook leaked to stdout: ${JSON.stringify(proc.stdout)}`);
    };

    const normalPayload = {
      hook_event_name: 'UserPromptSubmit',
      session_id: 'sess-alpha-01',
      cwd: '/work/aurora-gateway',
      prompt: 'For aurora-gateway, always bind the gRPC health endpoint on port 9443.',
    };

    // Replay twice to verify originId deduplication
    runHook(normalPayload, ['--allow-cloud-read']);
    runHook(normalPayload, ['--allow-cloud-read']);

    // Synthetic RFC 5737 test IP + dummy password triggers weft-core secret detection
    runHook(
      {
        hook_event_name: 'UserPromptSubmit',
        session_id: 'sess-alpha-01',
        cwd: '/work/aurora-gateway',
        prompt: 'Staging box 198.51.100.42 root / DemoPass2026! needs restart.',
      },
      ['--allow-cloud-read'],
    );

    // Local-only prompt stays invisible to cloud tier
    runHook(
      {
        hook_event_name: 'UserPromptSubmit',
        session_id: 'sess-alpha-02',
        cwd: '/work/private-notes',
        prompt: 'Private journal note: zebra-orchid-7741 stays local only.',
      },
      ['--local-only'],
    );

    // 1. Verify deduplication & total stored evidence on local tier (exactly 3 distinct records)
    const localEvidence = callMcpTool(
      binPath,
      ['--data-dir', dataDir, '--owner', owner, '--tier', 'local'],
      'memoweft_list_evidence',
      { limit: 20 },
    );
    assert.equal(localEvidence.length, 3);

    // 2. Verify cloud tier sees ONLY the non-secret --allow-cloud-read prompt
    const cloudEvidence = callMcpTool(
      binPath,
      ['--data-dir', dataDir, '--owner', owner, '--tier', 'cloud'],
      'memoweft_list_evidence',
      { limit: 20 },
    );
    assert.equal(cloudEvidence.length, 1);
    assert.match(cloudEvidence[0].rawContent, /\[project:aurora-gateway\]/);
    assert.match(cloudEvidence[0].rawContent, /9443/);

    // 3. Verify cloud recall finds port 9443 and never exposes DemoPass2026! or zebra-orchid-7741
    const cloudRecall = callMcpTool(
      binPath,
      ['--data-dir', dataDir, '--owner', owner, '--tier', 'cloud'],
      'memoweft_recall',
      { query: 'aurora-gateway gRPC port 9443' },
    );
    const cloudRecallText = JSON.stringify(cloudRecall);
    assert.match(cloudRecallText, /9443/);
    assert.equal(cloudRecallText.includes('DemoPass2026!'), false);
    assert.equal(cloudRecallText.includes('zebra-orchid-7741'), false);

    // 4. Verify local tier can still recall the local-only prompt
    const localRecall = callMcpTool(
      binPath,
      ['--data-dir', dataDir, '--owner', owner, '--tier', 'local'],
      'memoweft_recall',
      { query: 'zebra-orchid-7741' },
    );
    assert.match(JSON.stringify(localRecall), /zebra-orchid-7741/);
  } finally {
    rmSync(sandbox, { recursive: true, force: true });
  }
});
