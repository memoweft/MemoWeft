import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  buildSetupPlan,
  MODEL_DIR_NAME,
  parseSetupArgs,
  runSetupEmbeddings,
} from '../bin/setup-embeddings.mjs';

test('buildSetupPlan builds mirror URLs and handles darwin:x64 runtime fallback cleanly', () => {
  const opts = parseSetupArgs(
    ['--data-dir', '/tmp/mw-test', '--hf-endpoint', 'https://hf-mirror.com/'],
    {},
  );
  const linuxPlan = buildSetupPlan(opts, 'linux', 'x64');
  assert.equal(linuxPlan.files.length, 3);
  assert.match(linuxPlan.files[0].url, /^https:\/\/hf-mirror\.com\/onnx-community\/embeddinggemma-300m-ONNX\/resolve\/main\//);
  assert.equal(linuxPlan.runtime?.targetLib, 'libonnxruntime.so');
  assert.equal(linuxPlan.runtimeWarning, null);

  const macArmPlan = buildSetupPlan(opts, 'darwin', 'arm64');
  assert.equal(macArmPlan.runtime?.targetLib, 'libonnxruntime.dylib');

  const winPlan = buildSetupPlan(opts, 'win32', 'x64');
  assert.equal(winPlan.runtime?.targetLib, 'onnxruntime.dll');

  const macX64Plan = buildSetupPlan(opts, 'darwin', 'x64');
  assert.equal(macX64Plan.runtime, null);
  assert.match(macX64Plan.runtimeWarning || '', /brew install onnxruntime/);
});

test('runSetupEmbeddings --dry-run produces plan summary without writing disk', async () => {
  const sandbox = mkdtempSync(join(tmpdir(), 'memoweft-setup-dry-'));
  try {
    const dataDir = join(sandbox, 'store');
    const res = await runSetupEmbeddings({
      dataDir,
      hfEndpoint: 'https://huggingface.co',
      skipRuntime: false,
      force: false,
      dryRun: true,
    });
    assert.equal(res.dryRun, true);
    assert.match(res.summary, /model_q4\.onnx_data/);
    assert.equal(existsSync(join(dataDir, 'models', MODEL_DIR_NAME)), false);
  } finally {
    rmSync(sandbox, { recursive: true, force: true });
  }
});

test('runSetupEmbeddings streams files, enforces SHA-256, cleans .downloading sentinel, and rejects tampering', async () => {
  const payloadA = Buffer.from('tokenizer-json-sample-payload');
  const payloadB = Buffer.from('onnx-graph-sample-payload');
  const shaA = createHash('sha256').update(payloadA).digest('hex');
  const shaB = createHash('sha256').update(payloadB).digest('hex');
  let requests = 0;

  const server = createServer((req, res) => {
    requests += 1;
    if (req.url === '/tokenizer.json') {
      res.writeHead(200);
      res.end(payloadA);
    } else if (req.url === '/model_q4.onnx') {
      res.writeHead(200);
      res.end(payloadB);
    } else if (req.url === '/tampered') {
      res.writeHead(200);
      res.end(Buffer.from('corrupted-bytes'));
    } else {
      res.writeHead(404);
      res.end('not found');
    }
  });

  await new Promise((resolvePromise) => server.listen(0, '127.0.0.1', resolvePromise));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;
  const sandbox = mkdtempSync(join(tmpdir(), 'memoweft-setup-http-'));

  try {
    const modelDir = join(sandbox, 'models', MODEL_DIR_NAME);
    const plan = {
      modelDir,
      files: [
        { name: 'tokenizer.json', url: `${baseUrl}/tokenizer.json`, size: payloadA.length, sha256: shaA, destPath: join(modelDir, 'tokenizer.json') },
        { name: 'model_q4.onnx', url: `${baseUrl}/model_q4.onnx`, size: payloadB.length, sha256: shaB, destPath: join(modelDir, 'model_q4.onnx') },
      ],
      runtime: null,
      runtimeWarning: null,
    };

    const logs = [];
    const first = await runSetupEmbeddings(
      { dataDir: sandbox, hfEndpoint: baseUrl, skipRuntime: true, force: false, dryRun: false },
      { plan, log: (m) => logs.push(m) },
    );
    assert.equal(first.completed, true);
    assert.equal(requests, 2);
    assert.equal(existsSync(join(modelDir, '.downloading')), false);
    assert.deepEqual(readFileSync(join(modelDir, 'tokenizer.json')), payloadA);

    // Second run skips verified files without hitting HTTP
    await runSetupEmbeddings(
      { dataDir: sandbox, hfEndpoint: baseUrl, skipRuntime: true, force: false, dryRun: false },
      { plan, log: (m) => logs.push(m) },
    );
    assert.equal(requests, 2);

    // Tampered file fails SHA-256 verification and keeps .downloading sentinel intact
    const badPlan = {
      modelDir: join(sandbox, 'models', 'bad'),
      files: [
        { name: 'tokenizer.json', url: `${baseUrl}/tampered`, size: 15, sha256: shaA, destPath: join(sandbox, 'models', 'bad', 'tokenizer.json') },
      ],
      runtime: null,
      runtimeWarning: null,
    };
    await assert.rejects(
      () =>
        runSetupEmbeddings(
          { dataDir: sandbox, hfEndpoint: baseUrl, skipRuntime: true, force: false, dryRun: false },
          { plan: badPlan, log: () => {} },
        ),
      /SHA-256 mismatch/,
    );
    assert.equal(existsSync(join(sandbox, 'models', 'bad', '.downloading')), true);
    assert.equal(existsSync(join(sandbox, 'models', 'bad', 'tokenizer.json')), false);
  } finally {
    server.close();
    rmSync(sandbox, { recursive: true, force: true });
  }
});
