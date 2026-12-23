'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const cp = require('node:child_process');
const tools = require('./patch-chat-id.cjs');
const patcher = require('./patch-model-selection-autoload.cjs');

const archivePath = process.argv[2];
const expectPatched = process.argv.includes('--expect-patched');
assert.ok(archivePath && fs.existsSync(archivePath), 'pass the installed Msty 3.0.1 app.asar');
const archive = tools.archive(archivePath);
const fd = fs.openSync(archivePath, 'r');
function readEntry(name) {
  const entry = tools.entries(archive.header).find(([entryName]) => entryName === name)?.[1];
  assert.ok(entry && !entry.unpacked && entry.offset !== undefined, `packed entry exists: ${name}`);
  const bytes = Buffer.alloc(entry.size);
  let offset = 0;
  while (offset < bytes.length) {
    const count = fs.readSync(fd, bytes, offset, bytes.length - offset, archive.base + Number(entry.offset) + offset);
    assert.ok(count > 0, `complete entry read: ${name}`);
    offset += count;
  }
  return bytes.toString('utf8');
}

try {
  const mainSource = readEntry('dist-electron/main/index.js');
  const rendererSource = readEntry('.output/public/_nuxt/CRwkvIPa.js');
  const main = patcher.patchSource(mainSource);
  const renderer = patcher.patchRendererSource(rendererSource);
  assert.equal(main.alreadyPatched, expectPatched, 'main entry patch state matches test mode');
  assert.equal(renderer.alreadyPatched, expectPatched, 'renderer entry patch state matches test mode');
  assert.match(main.source, new RegExp(patcher.MSTY_301_MAIN_MARKER));
  assert.match(main.source, new RegExp(patcher.MSTY_301_CHANNEL));
  assert.match(main.source, /\/rdna2\/status/);
  assert.match(main.source, /marker\.features\.includes\("model-selection"\)/);
  assert.match(main.source, /\/models\/load/);
  assert.match(main.source, /ipcMain\.removeHandler\("rdna2:msty:prepare-selected-model"\)/);
  assert.match(renderer.source, new RegExp(patcher.MSTY_301_RENDERER_MARKER));
  assert.match(renderer.source, /await _rdna2MstyAutoLoad\(v,g\)/);
  assert.match(renderer.source, /await _rdna2MstyAutoLoad\(w\?\?b,v\?\?g\)/);
  new vm.Script(main.source, { filename: 'dist-electron/main/index.js' });
  const moduleCheck = cp.spawnSync(process.execPath, ['--check', '--input-type=module'], { input: renderer.source, encoding: 'utf8' });
  assert.equal(moduleCheck.status, 0, moduleCheck.stderr || 'renderer module syntax passes');
  assert.equal(patcher.patchSource(main.source).alreadyPatched, true, 'main patch is idempotent');
  assert.equal(patcher.patchRendererSource(renderer.source).alreadyPatched, true, 'renderer patch is idempotent');

  const handlerStart = main.source.indexOf(`async (_event, args) => {`, main.source.indexOf(patcher.MSTY_301_CHANNEL));
  const handlerEnd = main.source.indexOf('\n  });', handlerStart);
  assert.ok(handlerStart >= 0 && handlerEnd > handlerStart, 'model preparation IPC handler boundaries exist');
  const handlerSource = main.source.slice(handlerStart, handlerEnd).trimEnd() + '}';
  const makeResponse = (status, data) => ({
    status,
    ok: status >= 200 && status < 300,
    json: async () => data,
    text: async () => typeof data === 'string' ? data : JSON.stringify(data),
  });

  async function exerciseManagedRouter() {
    let loaded = false;
    const requests = [];
    const fakeFetch = async (url, options = {}) => {
      const parsed = new URL(url);
      requests.push({ path: parsed.pathname, method: options.method ?? 'GET' });
      if (parsed.pathname === '/rdna2/status') return makeResponse(200, { implementation: 'rdna2-managed-runtime', schema: 1, features: ['model-selection', 'memory-archive', 'automatic-compaction'] });
      if (parsed.pathname === '/models') return makeResponse(200, { data: [
        { id: 'heretic/Q8_0.gguf', status: { value: loaded ? 'loaded' : 'unloaded' } },
      ] });
      if (parsed.pathname === '/models/load') { loaded = true; return makeResponse(200, { success: true }); }
      return makeResponse(404, { error: 'not found' });
    };
    const handler = vm.runInNewContext(`(${handlerSource})`, { URL, AbortController, fetch: fakeFetch, setTimeout, clearTimeout, Date, Promise, JSON, Error, _rdna2SelectionFlights: new Map() });
    const result = await handler({}, { endpoint: 'http://127.0.0.1:11454/v1', modelId: 'heretic/Q8_0.gguf' });
    assert.deepEqual(JSON.parse(JSON.stringify(result)), { managed: true, ready: true, modelId: 'heretic/Q8_0.gguf' }, JSON.stringify({ result, requests }));
    assert.ok(requests.some(request => request.path === '/models/load' && request.method === 'POST'));
  }

  async function exerciseUnmanagedProviderIsUntouched() {
    let calls = 0;
    const fakeFetch = async () => { calls++; return makeResponse(500, 'unexpected'); };
    const handler = vm.runInNewContext(`(${handlerSource})`, { URL, AbortController, fetch: fakeFetch, setTimeout, clearTimeout, Date, Promise, JSON, Error, _rdna2SelectionFlights: new Map() });
    const result = await handler({}, { endpoint: 'https://api.example.com/v1', modelId: 'model' });
    assert.deepEqual(JSON.parse(JSON.stringify(result)), { managed: false });
    assert.equal(calls, 0, 'hosted provider receives no model-management request');
  }

  async function exerciseUnrecognizedLoopbackIsUntouched() {
    const fakeFetch = async () => makeResponse(404, { error: 'not found' });
    const handler = vm.runInNewContext(`(${handlerSource})`, { URL, AbortController, fetch: fakeFetch, setTimeout, clearTimeout, Date, Promise, JSON, Error, _rdna2SelectionFlights: new Map() });
    const result = await handler({}, { endpoint: 'http://localhost:11434/v1', modelId: 'model' });
    assert.deepEqual(JSON.parse(JSON.stringify(result)), { managed: false });
  }

  async function exerciseSingleModelRuntimeDoesNotClaimSelection() {
    const requests = [];
    const fakeFetch = async (url) => {
      const parsed = new URL(url);
      requests.push(parsed.pathname);
      return makeResponse(200, { implementation: 'rdna2-managed-runtime', schema: 1, features: ['memory-archive', 'automatic-compaction'] });
    };
    const handler = vm.runInNewContext(`(${handlerSource})`, { URL, AbortController, fetch: fakeFetch, setTimeout, clearTimeout, Date, Promise, JSON, Error, _rdna2SelectionFlights: new Map() });
    const result = await handler({}, { endpoint: 'http://127.0.0.1:8080/v1', modelId: 'model' });
    assert.deepEqual(JSON.parse(JSON.stringify(result)), { managed: false });
    assert.deepEqual(requests, ['/rdna2/status'], 'non-router server never receives a model-management request');
  }

  (async () => {
    await exerciseManagedRouter();
    await exerciseUnmanagedProviderIsUntouched();
    await exerciseUnrecognizedLoopbackIsUntouched();
    await exerciseSingleModelRuntimeDoesNotClaimSelection();
    console.log(JSON.stringify({ passed: true, checks: 25, msty_build: '3.0.1 source', main_entry: true, renderer_entry: true, shared_runtime_model_load: true, unmanaged_provider_untouched: true, non_router_untouched: true, installed_app_modified: false }));
  })().catch(error => { console.error(error); process.exitCode = 1; });
} finally {
  fs.closeSync(fd);
}
