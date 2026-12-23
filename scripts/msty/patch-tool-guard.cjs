/* Original integration code only. No Msty archive or app bundle is distributed. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const cp = require('node:child_process');
const asarTools = require('./patch-chat-id.cjs');
const CHUNK = 1024 * 1024, MAX_SCRIPT = 16 * CHUNK, MAX_HEADER = 64 * CHUNK;
const ENTRY = 'dist-electron/main/index.js';
const MARKER = '/* RDNA2_TOOL_GUARD_V1 */';
const CATALOG_MARKER = '/* RDNA2_TOOL_CATALOG_V1 */';
const ERROR_PASSTHROUGH_MARKER = '/* RDNA2_TOOL_ERROR_PASSTHROUGH_V1 */';
const IDENTITY_MARKER = '/* RDNA2_MSTY_IDENTITY_V1 */';
const TOOL_IDENTITY_MARKER = '/* RDNA2_TOOL_CALL_IDENTITY_V1 */';
const IDENTITY_BINDING = 'const Z5n=async e=>{const{extraContext:t}=e,n=QA(),r=t?.streamingNode?.id,';
const IDENTITY_CALL = 'f.useMcpTool({toolId:k.toolId,functionName:T.name,sessionId:w,args:U,toolConfig:O},C)';
const EXECUTION_CONTEXT = 'execute:async(D,{abortSignal:C})=>{';
const IDENTITY_EXECUTOR = 'window.desktopApi.sendAndReceive("tools:useTool",{toolId:t,functionName:n,sessionId:r,toolArgs:i})';
const MCP_WRAPPER = 'async function P({toolId:W,functionName:V,sessionId:ee,args:re,toolConfig:oe},q){';
const LOCAL_MCP_CALL = 'ABe({commandPaths:E(d.value??[]),toolArgs:{toolId:o(W),functionName:o(V),sessionId:ee,args:N}})';
const CATALOG_ANCHOR = 'const { tools } = await server.client.listTools();';
// Supported native useTool seam, deliberately exact in identifiers and call options.
const CALL_PATTERN = /return await (client\.callTool\(\{\s*name: functionName,\s*arguments: toolArgs\s*\}, void 0, \{\s*timeout: TOOL_USE_TIMEOUT_MS\s*\}\));/g;
// Msty currently projects an MCP result down to content, which discards isError
// and structured metadata. Keep successful responses byte-for-byte compatible.
const RESULT_PROJECTION = 'return { status: 200, body: result?.content };';
const errorProjection = '/* RDNA2_TOOL_ERROR_PASSTHROUGH_V1 */return result?.isError === true ? { status: 200, body: result.content, isError: true, structuredContent: result.structuredContent, _meta: result._meta } : { status: 200, body: result?.content };';
const RESULT_PATTERN = /return \{\s*status: 200,\s*body: result\?\.content\s*\};/g;

function read(fd, size, position) {
  const body = Buffer.alloc(size); let done = 0;
  while (done < size) { const n = fs.readSync(fd, body, done, size - done, position + done); if (!n) throw Error('Truncated ASAR'); done += n; }
  return body;
}
function copy(fd, out, position, remaining) {
  const buffer = Buffer.alloc(CHUNK);
  while (remaining) { const n = fs.readSync(fd, buffer, 0, Math.min(CHUNK, remaining), position); if (!n) throw Error('Truncated ASAR payload'); fs.writeSync(out, buffer, 0, n); position += n; remaining -= n; }
}
function digest(fd, position, remaining, blockSize = 0) {
  if (blockSize && (!Number.isSafeInteger(blockSize) || blockSize < 1 || blockSize > MAX_HEADER)) throw Error('Unsupported integrity block size');
  const whole = crypto.createHash('sha256'), blocks = [], buffer = Buffer.alloc(CHUNK);
  let block = crypto.createHash('sha256'), used = 0;
  while (remaining) {
    const take = Math.min(CHUNK, remaining, blockSize ? blockSize - used : remaining), n = fs.readSync(fd, buffer, 0, take, position);
    if (n !== take) throw Error('Truncated ASAR payload');
    const part = buffer.subarray(0, n); whole.update(part);
    if (blockSize) { block.update(part); used += n; }
    position += n; remaining -= n;
    if (blockSize && used === blockSize) { blocks.push(block.digest('hex')); block = crypto.createHash('sha256'); used = 0; }
  }
  if (blockSize && (used || !blocks.length)) blocks.push(block.digest('hex'));
  return { hash: whole.digest('hex'), blocks };
}
function catalogHook(bridgePath) {
  return CATALOG_MARKER + 'const { tools: _rdna2NativeTools } = await server.client.listTools();const tools = require(' + JSON.stringify(bridgePath) + ').decorateTools(server.toolId,_rdna2NativeTools);';
}
function patchSource(source, bridgePath) {
  if (!path.isAbsolute(bridgePath)) throw Error('Bridge path must be absolute');
  let changed = false;
  if (source.includes(MARKER)) {
    const expected = 'require(' + JSON.stringify(bridgePath) + ').invoke(';
    if (source.split(MARKER).length !== 2 || !source.includes(expected)) throw Error('Existing tool guard uses a different bridge; restore its backup before changing the data directory');
    if (source.includes(TOOL_IDENTITY_MARKER)) {
      if (source.split(TOOL_IDENTITY_MARKER).length !== 2 || !source.includes('conversationId:args.conversationId') || !source.includes('branchId:args.branchId') || !source.includes('turnId:args.turnId') || !source.includes('callId:args.toolCallId')) throw Error('Existing Msty tool identity hook is incomplete or ambiguous');
    } else {
      const legacy = 'invoke({sessionId,toolId,functionName,toolArgs,tool:sessionData.catalog?.tools?.find(tool=>tool.name===functionName),call:()=>client.callTool(';
      const current = 'invoke({sessionId,' + TOOL_IDENTITY_MARKER + 'conversationId:args.conversationId,branchId:args.branchId,turnId:args.turnId,callId:args.toolCallId,toolId,functionName,toolArgs,tool:sessionData.catalog?.tools?.find(tool=>tool.name===functionName),call:()=>client.callTool(';
      if (source.split(legacy).length !== 2) throw Error('Unsupported existing Msty guard: exact legacy invocation seam not found; app unchanged');
      source = source.replace(legacy, current);
      changed = true;
    }
  } else {
    const matches = [...source.matchAll(CALL_PATTERN)];
    if (matches.length !== 1 || !source.includes('async useTool(args)') || !source.includes('const { toolId, functionName, sessionId, toolArgs } = args;') || !source.includes('this.runQueuedToolCall(queueKey, async () => {')) throw Error('Unsupported Msty build: unique native MCP invocation seam not found; app unchanged');
    const original = matches[0][1];
    const replacement = MARKER + 'return await require(' + JSON.stringify(bridgePath) + ').invoke({sessionId,' + TOOL_IDENTITY_MARKER + 'conversationId:args.conversationId,branchId:args.branchId,turnId:args.turnId,callId:args.toolCallId,toolId,functionName,toolArgs,tool:sessionData.catalog?.tools?.find(tool=>tool.name===functionName),call:()=>'+original+'});';
    source = source.replace(matches[0][0], replacement);
    changed = true;
  }
  if (source.includes(ERROR_PASSTHROUGH_MARKER)) {
    if (source.split(ERROR_PASSTHROUGH_MARKER).length !== 2 || !source.includes(errorProjection)) throw Error('Existing MCP error projection is ambiguous or unsupported; app unchanged');
  } else {
    const matches = [...source.matchAll(RESULT_PATTERN)];
    if (matches.length !== 1 || matches[0][0] !== RESULT_PROJECTION) throw Error('Unsupported Msty build: unique native MCP result projection not found; app unchanged');
    source = source.replace(matches[0][0], errorProjection);
    changed = true;
  }
  if (source.includes(CATALOG_MARKER)) {
    if (source.split(CATALOG_MARKER).length !== 2 || !source.includes(catalogHook(bridgePath))) throw Error('Existing catalogue hook is ambiguous or uses a different bridge; app unchanged');
  } else {
    if (source.split(CATALOG_ANCHOR).length !== 2 || source.includes('_rdna2NativeTools')) throw Error('Unsupported Msty build: unique native MCP catalogue seam not found; app unchanged');
    source = source.replace(CATALOG_ANCHOR, catalogHook(bridgePath));
    changed = true;
  }
  return { alreadyPatched: !changed, source };
}
function patchRendererSource(source) {
  let changed = false;
  const binding = 'const Z5n=async e=>{const{extraContext:t}=e,conversationId=e.modelUsageSourceMetadata?.conversationId,branchId=e.modelUsageSourceMetadata?.chatSplitId,n=QA(),r=t?.streamingNode?.id,';
  const execute = 'execute:async(D,{abortSignal:C,toolCallId:_rdna2ToolCallId})=>{';
  const call = 'f.useMcpTool({toolId:k.toolId,functionName:T.name,sessionId:w,args:U,toolConfig:O,toolCallId:_rdna2ToolCallId,conversationId,branchId,turnId:r},C)';
  const executor = 'window.desktopApi.sendAndReceive("tools:useTool",{toolId:t,functionName:n,sessionId:r,toolArgs:i,toolCallId:e.toolCallId,conversationId:e.conversationId,branchId:e.branchId,turnId:e.turnId})';
  const wrapper = 'async function P({toolId:W,functionName:V,sessionId:ee,args:re,toolConfig:oe,conversationId:_rdna2ConversationId,branchId:_rdna2BranchId,turnId:_rdna2TurnId,toolCallId:_rdna2ToolCallId},q){';
  const localCall = 'ABe({commandPaths:E(d.value??[]),toolCallId:_rdna2ToolCallId,conversationId:_rdna2ConversationId,branchId:_rdna2BranchId,turnId:_rdna2TurnId,toolArgs:{toolId:o(W),functionName:o(V),sessionId:ee,args:N}})';
  if (source.includes(IDENTITY_MARKER)) {
    if (source.split(IDENTITY_MARKER).length !== 2 || !source.includes(binding) || !source.includes(execute) || !source.includes(call) || !source.includes(executor) || !source.includes(wrapper) || !source.includes(localCall)) {
      throw Error('Existing Msty chat-identity hook is ambiguous or incomplete');
    }
    return { alreadyPatched: true, source };
  }
  if (source.split(IDENTITY_BINDING).length !== 2 || source.split(EXECUTION_CONTEXT).length !== 2 ||
      source.split(IDENTITY_CALL).length !== 2 || source.split(IDENTITY_EXECUTOR).length !== 2 ||
      source.split(MCP_WRAPPER).length !== 2 || source.split(LOCAL_MCP_CALL).length !== 2) {
    throw Error('Unsupported Msty build: unique conversation/branch/turn-to-tool seam not found; app unchanged');
  }
  source = source.replace(IDENTITY_BINDING, IDENTITY_MARKER + binding);
  source = source.replace(EXECUTION_CONTEXT, execute);
  source = source.replace(IDENTITY_CALL, call);
  source = source.replace(IDENTITY_EXECUTOR, executor);
  source = source.replace(MCP_WRAPPER, wrapper);
  source = source.replace(LOCAL_MCP_CALL, localCall);
  changed = true;
  return { alreadyPatched: !changed, source };
}
function prepare(source, output, bridgePath) {
  if (path.resolve(source) === path.resolve(output)) throw Error('Candidate must differ from the installed archive');
  const old = asarTools.archive(source), fd = fs.openSync(source, 'r');
  try {
    const list = asarTools.entries(old.header), byName = new Map(list), item = byName.get(ENTRY);
    if (!item || item.unpacked || item.offset === undefined || item.size > MAX_SCRIPT) throw Error('Unsupported Msty main entry; app unchanged');
    const main = patchSource(read(fd, item.size, old.base + Number(item.offset)).toString('utf8'), bridgePath);
    const candidates = [];
    for (const [name, entry] of list) {
      if (!name.startsWith('.output/public/_nuxt/') || !name.endsWith('.js') || entry.unpacked || entry.offset === undefined || entry.size > MAX_SCRIPT) continue;
      const text = read(fd, entry.size, old.base + Number(entry.offset)).toString('utf8');
      if (text.includes(IDENTITY_BINDING) || text.includes(IDENTITY_MARKER)) candidates.push({ name, entry, text });
    }
    if (candidates.length !== 1) throw Error('Unsupported Msty build: expected one renderer tool-execution bundle for chat identity; app unchanged');
    const renderer = candidates[0], rendererPatch = patchRendererSource(renderer.text), sourceSha256 = asarTools.sha(source);
    if (main.alreadyPatched && rendererPatch.alreadyPatched) return { alreadyPatched: true, entries: [ENTRY, renderer.name], sourceSha256 };

    const patches = new Map();
    if (!main.alreadyPatched) patches.set(ENTRY, Buffer.from(main.source));
    if (!rendererPatch.alreadyPatched) patches.set(renderer.name, Buffer.from(rendererPatch.source));
    const header = structuredClone(old.header), newEntries = new Map(asarTools.entries(header));
    const sorted = list.filter(([, entry]) => !entry.unpacked && entry.offset !== undefined)
      .sort((a, b) => Number(a[1].offset) - Number(b[1].offset));
    let delta = 0;
    for (const [name, entry] of sorted) {
      const changed = newEntries.get(name);
      changed.offset = String(Number(entry.offset) + delta);
      const body = patches.get(name);
      if (body) {
        const blockSize = entry.integrity?.blockSize || 4 * CHUNK;
        if (!Number.isSafeInteger(blockSize) || blockSize < 1 || blockSize > MAX_HEADER) throw Error('Unsupported integrity block size');
        const blocks = [];
        for (let i = 0; i < body.length; i += blockSize) blocks.push(crypto.createHash('sha256').update(body.subarray(i, i + blockSize)).digest('hex'));
        changed.size = body.length;
        changed.integrity = { algorithm: 'SHA256', hash: crypto.createHash('sha256').update(body).digest('hex'), blockSize, blocks };
        delta += body.length - entry.size;
      }
    }
    const out = fs.openSync(output, 'wx');
    try {
      fs.writeSync(out, asarTools.encode(header));
      let cursor = 0;
      for (const [name, entry] of sorted) {
        const at = Number(entry.offset);
        if (at < cursor) throw Error('Overlapping packed ASAR entries');
        copy(fd, out, old.base + cursor, at - cursor);
        const body = patches.get(name);
        if (body) fs.writeSync(out, body);
        else copy(fd, out, old.base + at, entry.size);
        cursor = at + entry.size;
      }
      copy(fd, out, old.base + cursor, old.size - old.base - cursor);
      fs.fsyncSync(out);
    } finally { fs.closeSync(out); }

    const newer = asarTools.archive(output), inventory = new Map(asarTools.entries(newer.header)), check = fs.openSync(output, 'r');
    let unchangedPackedFiles = 0;
    try {
      if (inventory.size !== list.length) throw Error('Archive inventory changed');
      for (const [name, entry] of list) {
        const other = inventory.get(name); if (!other) throw Error('Archive inventory changed');
        if (entry.unpacked || entry.offset === undefined) { if (JSON.stringify(entry) !== JSON.stringify(other)) throw Error('Unpacked metadata changed'); continue; }
        const got = digest(check, newer.base + Number(other.offset), other.size, other.integrity?.blockSize || 0);
        const body = patches.get(name);
        if (body) {
          const blockSize = entry.integrity?.blockSize || 4 * CHUNK;
          const blocks = [];
          for (let i = 0; i < body.length; i += blockSize) blocks.push(crypto.createHash('sha256').update(body.subarray(i, i + blockSize)).digest('hex'));
          if (got.hash !== other.integrity.hash || JSON.stringify(got.blocks) !== JSON.stringify(blocks)) throw Error('Patched integrity mismatch');
        } else {
          const original = digest(fd, old.base + Number(entry.offset), entry.size, entry.integrity?.blockSize || 0);
          const beforeMetadata = { ...entry }, afterMetadata = { ...other }; delete beforeMetadata.offset; delete afterMetadata.offset;
          if (JSON.stringify(beforeMetadata) !== JSON.stringify(afterMetadata) || got.hash !== original.hash) throw Error('Unrelated app file changed');
          if (entry.integrity && (entry.integrity.algorithm !== 'SHA256' || entry.integrity.hash !== original.hash || JSON.stringify(entry.integrity.blocks) !== JSON.stringify(original.blocks))) throw Error('Unrelated integrity mismatch');
          unchangedPackedFiles++;
        }
      }
    } finally { fs.closeSync(check); }
    return { alreadyPatched: false, entries: [ENTRY, renderer.name], sourceSha256, outputSha256: asarTools.sha(output), unchangedPackedFiles };
  } finally { fs.closeSync(fd); }
}
function assertClosed(appExe) {
  if (process.platform !== 'win32') throw Error('This installer supports Windows only');
  const script = "$ErrorActionPreference='Stop';$x=@(Get-CimInstance Win32_Process|Where-Object{$_.ExecutablePath -eq '" + appExe.replace(/'/g, "''") + "' -and $_.ProcessId -ne " + process.pid + "});if($x.Count){exit 9}";
  try { cp.execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script], { windowsHide: true, stdio: 'pipe' }); }
  catch (e) { throw Error(e.status === 9 ? 'Close Msty Studio completely and rerun. No process was stopped.' : 'Could not verify that Msty is closed; app unchanged'); }
}
function install(appExe, bridgePath, verifyClosed = assertClosed) {
  if (!fs.existsSync(bridgePath)) throw Error('Configured tool guard bridge is missing');
  const asar = path.join(path.dirname(appExe), 'resources', 'app.asar'), stamp = new Date().toISOString().replace(/[^0-9]/g, '');
  const candidate = asar + '.rdna2-tool-guard-' + stamp + '.tmp';
  verifyClosed(appExe);
  try {
    const result = prepare(asar, candidate, bridgePath); if (result.alreadyPatched) return result;
    verifyClosed(appExe);
    if (asarTools.sha(asar) !== result.sourceSha256) throw Error('App changed during preparation; cancelled');
    const backup = asar + '.before-rdna2-tool-guard-' + stamp;
    fs.copyFileSync(asar, backup, fs.constants.COPYFILE_EXCL);
    if (asarTools.sha(backup) !== result.sourceSha256 || asarTools.sha(asar) !== result.sourceSha256) throw Error('Backup/source verification failed; app unchanged');
    fs.renameSync(candidate, asar);
    if (asarTools.sha(asar) !== result.outputSha256) throw Error('Installed archive hash mismatch; restore verified backup');
    return { ...result, installed: true, backup, scope: 'native MCP tool guard with saved conversation, split and assistant-turn identity; tool trace only' };
  } finally { if (fs.existsSync(candidate)) fs.unlinkSync(candidate); }
}
if (require.main === module) {
  try {
    const arg = name => process.argv[process.argv.indexOf(name) + 1];
    if (!process.argv.includes('--app-exe') || !process.argv.includes('--bridge')) throw Error('Supply --app-exe and --bridge absolute paths');
    console.log(JSON.stringify(install(path.resolve(arg('--app-exe')), path.resolve(arg('--bridge'))), null, 2));
  } catch (error) { console.error(error.message); process.exitCode = 1; }
}
module.exports = { patchSource, patchRendererSource, prepare, install, ENTRY, MARKER, CATALOG_MARKER, ERROR_PASSTHROUGH_MARKER, IDENTITY_MARKER, TOOL_IDENTITY_MARKER, IDENTITY_BINDING, IDENTITY_CALL, EXECUTION_CONTEXT, IDENTITY_EXECUTOR, MCP_WRAPPER, LOCAL_MCP_CALL, CATALOG_ANCHOR, RESULT_PROJECTION, errorProjection, catalogHook };
