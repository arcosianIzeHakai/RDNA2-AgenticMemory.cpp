'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');
const patcher = require('./patch-tool-guard.cjs');
const asar = require('./patch-chat-id.cjs');
const { createBridge, decorateTools, POWERSHELL_CONTRACT, stableScope, stableTurnId } = require('./tool-guard-bridge.cjs');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'rdna2-msty-tool-guard-'));
const bridgePath = path.join(work, 'tool-guard-bridge.cjs');
let checks = 0;
function check(fn) { fn(); checks++; }
async function checkAsync(fn) { await fn(); checks++; }
const seam = 'async function syntheticCatalog(server){const { tools } = await server.client.listTools();return tools;}async function synthetic(args){const { toolId, functionName, sessionId, toolArgs } = args;const sessionData=args.sessionData,client=sessionData.client,queueKey="fixture",TOOL_USE_TIMEOUT_MS=1000;/* async useTool(args) */return this.runQueuedToolCall(queueKey, async () => {return await client.callTool({name: functionName,arguments: toolArgs}, void 0, {timeout: TOOL_USE_TIMEOUT_MS});});}function syntheticProjection(result){' + patcher.RESULT_PROJECTION + '}';
const rendererSeam = 'const Z5n=async e=>{const{extraContext:t}=e,n=QA(),r=t?.streamingNode?.id,foo;const b=await f.listMcpTools(g,t.toolsContext?.sessionId);const Tool={execute:async(D,{abortSignal:C})=>{const P=await f.useMcpTool({toolId:k.toolId,functionName:T.name,sessionId:w,args:U,toolConfig:O},C);return P}};async function P({toolId:W,functionName:V,sessionId:ee,args:re,toolConfig:oe},q){const N=Object.fromEntries(Object.entries(re).map(([ie,te])=>typeof te==="string"?[ie,o(te)]:[ie,te]));return Ut?ABe({commandPaths:E(d.value??[]),toolArgs:{toolId:o(W),functionName:o(V),sessionId:ee,args:N}}):null}async function ABe(e){const{toolId:t,functionName:n,sessionId:r,args:i}=e.toolArgs;const a=await window.desktopApi.sendAndReceive("tools:useTool",{toolId:t,functionName:n,sessionId:r,toolArgs:i});return a}};';
function fixture(file, source = seam, renderer = rendererSeam) {
  const body = Buffer.from(source), ui = Buffer.from(renderer), unrelated = Buffer.alloc(2 * 1024 * 1024 + 37, 0x63);
  const header = { files: {
    'dist-electron': { files: { main: { files: { 'index.js': { size: body.length, offset: '0' } } } } },
    '.output': { files: { public: { files: { '_nuxt': { files: { 'fixture.js': { size: ui.length, offset: String(body.length) } } } } } } },
    'unrelated.bin': { size: unrelated.length, offset: String(body.length + ui.length) }
  } };
  fs.writeFileSync(file, Buffer.concat([asar.encode(header), body, ui, unrelated]));
}
async function main() {
  const config = { python: process.env.PYTHON || 'C:\\Python315\\python.exe', guardScript: process.env.RDNA2_GUARD_SCRIPT || path.resolve(__dirname, '..', 'agent-tools', 'tool_guard.py'), stateDirectory: path.join(work, 'state'), requireConversationBranchTurnIdentity: true };
  if (!path.isAbsolute(config.python)) throw Error('Set PYTHON to an absolute Python 3.10+ path');
  check(() => {
    const first = stableScope(config, 'mcp-A', 'chat-A', 'branch-1');
    const same = stableScope(config, 'mcp-B', 'chat-A', 'branch-1');
    const otherBranch = stableScope(config, 'mcp-B', 'chat-A', 'branch-2');
    const fallbackA = stableScope(config, 'mcp-A', null, null);
    const fallbackB = stableScope(config, 'mcp-B', null, null);
    assert.equal(first.sessionId, same.sessionId);
    assert.notEqual(first.sessionId, otherBranch.sessionId);
    assert.notEqual(fallbackA.sessionId, fallbackB.sessionId);
    assert.doesNotMatch(first.sessionId, /chat-A|branch-1/);
    assert.equal(stableTurnId('turn-1'), stableTurnId('turn-1'));
    assert.notEqual(stableTurnId('turn-1'), stableTurnId('turn-2'));
  });
  fs.writeFileSync(bridgePath, '/* synthetic external bridge */');
  const original = path.join(work, 'original.asar'), candidate = path.join(work, 'candidate.asar');
  fixture(original); const originalHash = asar.sha(original);
  check(() => { const result = patcher.prepare(original, candidate, bridgePath); assert.equal(result.alreadyPatched, false); assert.deepEqual(result.entries, [patcher.ENTRY, '.output/public/_nuxt/fixture.js']); assert.equal(result.unchangedPackedFiles, 1); assert.equal(asar.sha(original), originalHash); });
  check(() => { const noOutput = path.join(work, 'not-created.asar'); assert.equal(patcher.prepare(candidate, noOutput, bridgePath).alreadyPatched, true); assert.equal(fs.existsSync(noOutput), false); });
  check(() => {
    const patched = patcher.patchSource(seam, bridgePath);
    assert.equal(patched.source.split(patcher.ERROR_PASSTHROUGH_MARKER).length - 1, 1);
    const project = vm.runInNewContext(patched.source + ';syntheticProjection');
    const success = { content: [{ type: 'text', text: 'unchanged success' }] };
    assert.deepEqual(JSON.parse(JSON.stringify(project(success))), { status: 200, body: success.content });
    const failure = { isError: true, content: [{ type: 'text', text: 'raw MCP error body' }], structuredContent: { detail: 'kept' }, _meta: { code: 'E_FIXTURE' } };
    assert.deepEqual(JSON.parse(JSON.stringify(project(failure))), { status: 200, body: failure.content, isError: true, structuredContent: failure.structuredContent, _meta: failure._meta });
  });
  check(() => { assert.throws(() => patcher.patchSource(seam + seam, bridgePath), /unique native MCP/); assert.throws(() => patcher.patchSource('unsupported', bridgePath), /Unsupported Msty/); });
  check(() => { const first = patcher.patchSource(seam, bridgePath); assert.throws(() => patcher.patchSource(first.source, path.join(work, 'other.cjs')), /different bridge/); });
  check(() => {
    const oldCall = 'return await client.callTool({name: functionName,arguments: toolArgs}, void 0, {timeout: TOOL_USE_TIMEOUT_MS});';
    const oldHook = patcher.MARKER + 'return await require(' + JSON.stringify(bridgePath) + ').invoke({sessionId,toolId,functionName,toolArgs,tool:sessionData.catalog?.tools?.find(tool=>tool.name===functionName),call:()=>client.callTool({name: functionName,arguments: toolArgs}, void 0, {timeout: TOOL_USE_TIMEOUT_MS})});';
    const oldSource = seam.replace(oldCall, oldHook);
    assert.notEqual(oldSource, seam);
    const upgraded = patcher.patchSource(oldSource, bridgePath);
    assert.equal(upgraded.alreadyPatched, false);
    assert.match(upgraded.source, /RDNA2_TOOL_CALL_IDENTITY_V1/);
    assert.match(upgraded.source, /conversationId:args\.conversationId,branchId:args\.branchId,turnId:args\.turnId,callId:args\.toolCallId/);
    assert.equal(patcher.patchSource(upgraded.source, bridgePath).alreadyPatched, true);
  });
  check(() => {
    const first = patcher.patchSource(seam, bridgePath), legacy = first.source.replace(patcher.errorProjection, patcher.RESULT_PROJECTION).replace(patcher.catalogHook(bridgePath), patcher.CATALOG_ANCHOR);
    const upgraded = patcher.patchSource(legacy, bridgePath);
    assert.equal(upgraded.alreadyPatched, false); assert.equal(upgraded.source, first.source);
    assert.equal(upgraded.source.split(patcher.MARKER).length - 1, 1); assert.equal(upgraded.source.split(patcher.CATALOG_MARKER).length - 1, 1);
    assert.equal(upgraded.source.split(patcher.ERROR_PASSTHROUGH_MARKER).length - 1, 1);
    assert.equal(patcher.patchSource(upgraded.source, bridgePath).alreadyPatched, true);
    const legacyAsar = path.join(work, 'legacy.asar'), upgradedAsar = path.join(work, 'upgraded.asar'); fixture(legacyAsar, legacy);
    const result = patcher.prepare(legacyAsar, upgradedAsar, bridgePath); assert.equal(result.alreadyPatched, false); assert.equal(result.unchangedPackedFiles, 1);
  });
  check(() => { assert.throws(() => patcher.patchSource(seam.replace(patcher.CATALOG_ANCHOR, '/* unsupported catalog */'), bridgePath), /catalogue seam/); });
  await checkAsync(async () => {
    const patched = patcher.patchRendererSource(rendererSeam);
    assert.equal(patched.alreadyPatched, false);
    assert.match(patched.source, /modelUsageSourceMetadata\?\.conversationId/);
    assert.match(patched.source, /modelUsageSourceMetadata\?\.chatSplitId/);
    assert.match(patched.source, /abortSignal:C,toolCallId:_rdna2ToolCallId/);
    assert.match(patched.source, /toolConfig:O,toolCallId:_rdna2ToolCallId,conversationId,branchId,turnId:r/);
    assert.match(patched.source, /toolConfig:oe,conversationId:_rdna2ConversationId,branchId:_rdna2BranchId,turnId:_rdna2TurnId,toolCallId:_rdna2ToolCallId/);
    assert.match(patched.source, /toolCallId:_rdna2ToolCallId,conversationId:_rdna2ConversationId,branchId:_rdna2BranchId,turnId:_rdna2TurnId,toolArgs:/);
    assert.match(patched.source, /toolArgs:i,toolCallId:e\.toolCallId,conversationId:e\.conversationId,branchId:e\.branchId,turnId:e\.turnId/);
    const pStart = patched.source.indexOf('async function P('), pEnd = patched.source.indexOf('async function ABe(e){', pStart);
    assert.ok(pStart >= 0 && pEnd > pStart);
    const invokeLocal = vm.runInNewContext(patched.source.slice(pStart, pEnd) + ';P', {
      Ut: true, E: x => x, d: { value: ['native-command-path'] }, o: x => x,
      ABe: async value => value
    });
    const forwarded = await invokeLocal({ toolId: 'server-A', functionName: 'execute_command', sessionId: 'mcp-A', args: { command: 'Get-Date' }, toolConfig: {}, conversationId: 'chat-A', branchId: 'split-A', turnId: 'turn-A', toolCallId: 'call-A' }, null);
    assert.deepEqual(JSON.parse(JSON.stringify(forwarded)), {
      commandPaths: ['native-command-path'], toolCallId: 'call-A', conversationId: 'chat-A', branchId: 'split-A', turnId: 'turn-A',
      toolArgs: { toolId: 'server-A', functionName: 'execute_command', sessionId: 'mcp-A', args: { command: 'Get-Date' } }
    });
    assert.equal(patcher.patchRendererSource(patched.source).alreadyPatched, true);
    assert.throws(() => patcher.patchRendererSource(rendererSeam + rendererSeam), /unique conversation\/branch\/turn/);
  });
  const catalog = Array.from({ length: 122 }, (_, i) => ({ name: 'fixture_' + i, description: 'Unchanged fixture tool', inputSchema: { type: 'object', properties: {} } }));
  catalog.push({ name: 'execute_command', description: 'Run one command using Windows PowerShell.', inputSchema: { type: 'object', properties: { command: { type: 'string' } }, required: ['command'] } });
  const beforeCatalog = JSON.stringify(catalog), decorated = decorateTools('powershell-mcp', catalog);
  check(() => { assert.equal(decorated.length, 123); assert.deepEqual(decorated.map(x => x.name), catalog.map(x => x.name)); assert.equal(JSON.stringify(catalog), beforeCatalog); });
  check(() => { for (let i = 0; i < catalog.length; i++) { assert.equal(decorated[i].inputSchema, catalog[i].inputSchema); if (i < 122) assert.equal(decorated[i], catalog[i]); } assert.equal(decorated[122].description, catalog[122].description + '\n\n' + POWERSHELL_CONTRACT); });
  check(() => { assert.deepEqual(decorateTools('powershell-mcp', decorated), decorated); assert.equal(decorateTools('powershell-mcp', decorated)[122], decorated[122]); assert.equal(decorateTools('other-server', [{ name: 'execute_command', description: 'Other shell tool' }])[0].description, 'Other shell tool'); });
  const catalogPatched = patcher.patchSource(seam, bridgePath);
  const catalogFn = vm.runInNewContext(catalogPatched.source + ';syntheticCatalog', { require: () => ({ decorateTools }) });
  const hookedCatalog = await catalogFn({ toolId: 'powershell-mcp', client: { listTools: async () => ({ tools: catalog }) } });
  check(() => assert.deepEqual(hookedCatalog, decorated));
  check(() => { assert.throws(() => patcher.install(path.join(work, 'MstyStudio.exe'), bridgePath, () => { throw Error('running app'); }), /running app/); });
  check(() => {
    const dir = path.join(work, 'fake-install'); fs.mkdirSync(path.join(dir, 'resources'), { recursive: true });
    const exe = path.join(dir, 'MstyStudio.exe'), archive = path.join(dir, 'resources', 'app.asar'); fixture(archive); const before = asar.sha(archive);
    let closedChecks = 0; const installed = patcher.install(exe, bridgePath, () => { closedChecks++; });
    assert.equal(closedChecks, 2); assert.equal(asar.sha(installed.backup), before); assert.equal(asar.sha(archive), installed.outputSha256);
  });
  const bridge = createBridge(config);
  const tool = { name: 'search_files', inputSchema: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'], additionalProperties: false } };
  const originalToolCallId = 'provider-tool-call-123';
  const callArguments = { sessionId: 'native-session-A', conversationId: 'chat-A', branchId: 'split-A', turnId: 'assistant-turn-A', toolCallId: originalToolCallId, toolId: 'server-fixture', functionName: tool.name, toolArgs: { path: '/fixture' }, tool };
  const raw = { isError: true, content: [{ type: 'text', text: '100000 entries limit reached' }], structuredContent: { limitReached: true } };
  let actualCalls = 0;
  try {
    const missingIdentity = await bridge.invoke({ ...callArguments, turnId: undefined, call: async () => { actualCalls++; return raw; } });
    assert.equal(missingIdentity.isError, true); assert.match(missingIdentity.content[0].text, /Stable conversation, branch, or current-turn identity is unavailable/);
    assert.equal(actualCalls, 0); checks++;
    const correlated = await bridge.invoke({ ...callArguments, callId: 'direct-tool-call-456', toolArgs: { path: '/call-id' }, call: async () => ({ content: [{ type: 'text', text: 'correlated' }] }) });
    assert.equal(correlated.content[0].text, 'correlated'); checks++;
    // Execute the injected wrapper in a simulated native queue, not a detached library-only test.
    const patched = patcher.patchSource(seam, bridgePath);
    assert.match(patched.source, /callId:args\.toolCallId/);
    const synthetic = vm.runInNewContext(patched.source + ';synthetic', { require: modulePath => { assert.equal(modulePath, bridgePath); return bridge; } });
    const syntheticProjection = vm.runInNewContext(patched.source + ';syntheticProjection');
    const host = { runQueuedToolCall: (_key, call) => call() };
    const sdk = { callTool: async (payload, _unused, options) => { assert.deepEqual(JSON.parse(JSON.stringify(payload)), { name: tool.name, arguments: callArguments.toolArgs }); assert.equal(options.timeout, 1000); actualCalls++; return raw; } };
    for (let attempt = 0; attempt < 3; attempt++) {
      const result = await synthetic.call(host, { ...callArguments, toolCallId: attempt === 0 ? originalToolCallId : originalToolCallId + '-' + attempt, sessionData: { client: sdk, catalog: { tools: [tool] } } });
      assert.equal(result.content.length, 2); assert.match(result.content[1].text, /^\[Tool Failed: search_files\] Error: .+\. Lesson: .+/); assert.equal(raw.content.length, 1); checks++;
    }
    const isolated = await bridge.invoke({ ...callArguments, sessionId: 'native-session-B', conversationId: 'chat-B', call: async () => { actualCalls++; return raw; } });
    assert.equal(isolated.isError, true); checks++;
    const blockedFailure = await bridge.invoke({ ...callArguments, call: async () => { actualCalls++; return raw; } });
    assert.equal(blockedFailure.isError, true); assert.equal(blockedFailure._meta.rdna2.blocked_before_execution, true);
    assert.match(blockedFailure.content[0].text, /^\[Tool Blocked: search_files\]/); checks++;
    assert.equal(actualCalls, 4); checks++;
    const successTool = { ...tool, name: 'read_one' }, success = { isError: false, content: [{ type: 'text', text: 'fixture' }] };
    assert.equal(await bridge.invoke({ ...callArguments, functionName: successTool.name, tool: successTool, call: async () => success }), success); checks++;
    const empty = { content: [{ type: 'text', text: '[]' }] };
    for (let repeat = 0; repeat < 4; repeat++) {
      const result = await bridge.invoke({ ...callArguments, toolArgs: { path: '/empty' }, call: async () => empty });
      assert.equal(result.content[0].text, '[]');
      if (repeat === 0) assert.equal(result.content.length, 1);
      else { assert.equal(result.content.length, 2); assert.match(result.content[1].text, /^\[Tool Notice: search_files\]/); }
      checks++;
    }
    const blockedSearch = await bridge.invoke({ ...callArguments, toolArgs: { path: '/empty' }, call: async () => { actualCalls++; return empty; } });
    assert.equal(blockedSearch.isError, true); assert.equal(blockedSearch._meta.rdna2.blocked_before_execution, true);
    assert.match(blockedSearch.content[0].text, /^\[Tool Blocked: search_files\]/);
    const projectedBlock = syntheticProjection(blockedSearch);
    assert.equal(projectedBlock.status, 200); assert.equal(projectedBlock.isError, true);
    assert.deepEqual(JSON.parse(JSON.stringify(projectedBlock.body)), blockedSearch.content); checks++;
    const invalid = await bridge.invoke({ ...callArguments, toolArgs: { path: 42 }, call: async () => { throw Error('must not execute'); } });
    assert.equal(invalid.isError, true); assert.match(invalid.content[0].text, /^\[Tool Rejected: search_files\]/); checks++;
    const missingSchema = await bridge.invoke({ ...callArguments, tool: undefined, call: async () => { throw Error('must not execute'); } });
    assert.equal(missingSchema.isError, true); assert.match(missingSchema.content[0].text, /exact advertised MCP schema is unavailable/); checks++;
    const thrown = Object.assign(Error('HTTP request rejected'), {
      status: 400, response: { status: 400, data: { error: 'limit must be an integer' } }
    });
    const nativeError = await bridge.invoke({ ...callArguments, toolArgs: { path: '/throws' }, call: async () => { throw thrown; } });
    assert.equal(nativeError.isError, true);
    assert.equal(nativeError._meta.rdna2.failure_kind, 'protocol_error');
    assert.equal(nativeError._meta.rdna2.http_status, 400);
    assert.equal(nativeError._meta.rdna2.body, '{"error":"limit must be an integer"}');
    assert.match(nativeError.content[0].text, /HTTP 400/);
    assert.match(nativeError.content[0].text, /limit must be an integer/);
    assert.match(nativeError.content[0].text, /Request detail: HTTP request rejected/);
    assert.doesNotMatch(nativeError.content[0].text, /Transport detail:/); checks++;
    const networkError = Object.assign(Error('connection reset'), { code: 'ECONNRESET' });
    const nativeTransport = await bridge.invoke({ ...callArguments, toolArgs: { path: '/offline' }, call: async () => { throw networkError; } });
    assert.equal(nativeTransport.isError, true);
    assert.equal(nativeTransport._meta.rdna2.failure_kind, 'transport_error');
    assert.match(nativeTransport.content[0].text, /connection reset/); checks++;
  } finally { bridge.close(); }
  const restarted = createBridge(config);
  try {
    const afterRestartBlocked = await restarted.invoke({ ...callArguments, call: async () => { throw Error('must not execute'); } });
    assert.equal(afterRestartBlocked.isError, true); assert.equal(afterRestartBlocked._meta.rdna2.blocked_before_execution, true); checks++;
    const otherSession = await restarted.invoke({ ...callArguments, sessionId: 'native-session-B', conversationId: 'chat-B', toolArgs: { path: '/after-restart' }, call: async () => ({ content: [{ type: 'text', text: 'ok' }] }) });
    assert.equal(otherSession.content[0].text, 'ok'); checks++;
  }
  finally { restarted.close(); }
  const traceFiles = fs.readdirSync(config.stateDirectory, { recursive: true }).filter(name => name.endsWith('.jsonl'));
  const traces = traceFiles.map(name => fs.readFileSync(path.join(config.stateDirectory, name), 'utf8')).join('\n');
  assert.match(traces, /100000 entries limit reached/); assert.doesNotMatch(traces, /\[Tool Failed:/);
  const events = traces.split(/\r?\n/).filter(Boolean).map(line => JSON.parse(line));
  const nativeFailure = events.find(event => event.event === 'tool_result' && event.result?._meta?.rdna2?.body === '{"error":"limit must be an integer"}');
  assert.ok(nativeFailure?.call_id);
  assert.ok(events.some(event => event.event === 'call_admitted' && event.call?.id === nativeFailure.call_id)); checks++;
  assert.ok(events.some(event => event.event === 'call_admitted' && event.call?.id === originalToolCallId));
  assert.ok(events.some(event => event.event === 'tool_result' && event.call_id === originalToolCallId)); checks++;
  console.log(JSON.stringify({ passed: true, checks, synthetic_native_invocation: true, actual_guard_process: true, renderer_chat_identity_patch: true, raw_result_preserved_in_trace: true, adapter_explicit_scope_isolation: true, repeated_search_guidance_and_block: true, same_scope_retry_block_survives_restart: true, live_msty_lifecycle_verified: false, real_app_not_touched: true, fixtureDirectory: work }));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
