/* Original integration code. Runs in Msty's Node main process, outside app.asar. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const cp = require('node:child_process');
const crypto = require('node:crypto');
const POWERSHELL_CONTRACT = 'PowerShell invocation contract: Every invocation runs in a fresh, stateless process. Include all required file loads and variable definitions in each command; variables and functions from earlier calls do not persist. Treat error output as a failed computation, never as data. Inspect and correct an error before retrying; do not repeat an unchanged failed command. The native execute_command timeout is 24 seconds; commands must finish within that bound. Avoid interactive commands and background child processes that keep inherited standard output or error open. Do not wrap PowerShell in another shell unless necessary. If a child process is needed, redirect its output and wait within the bound.';

function decorateTools(serverId, tools) {
  if (!Array.isArray(tools)) return tools;
  return tools.map(tool => {
    if (!tool || tool.name !== 'execute_command') return tool;
    if (String(serverId).toLowerCase() !== 'powershell-mcp' && !/\bWindows PowerShell\b/i.test(tool.description || '')) return tool;
    const description = typeof tool.description === 'string' ? tool.description : '';
    if (description.includes(POWERSHELL_CONTRACT)) return tool;
    // Only this description changes; retain names, schemas and all other metadata.
    return { ...tool, description: description.trimEnd() + '\n\n' + POWERSHELL_CONTRACT };
  });
}

function shortText(value, limit = 500) {
  return String(value || '').replace(/\s+/g, ' ').trim().slice(0, limit);
}
function stableScope(config, nativeSessionId, conversationId, branchId) {
  const profile = typeof config.namespace === 'string' && config.namespace
    ? config.namespace : 'msty-native-tools-v2';
  const conversation = typeof conversationId === 'string' && conversationId
    ? conversationId : nativeSessionId;
  const branch = typeof branchId === 'string' && branchId ? branchId : '';
  const key = crypto.createHash('sha256')
    .update(JSON.stringify([profile, conversation, branch]))
    .digest('hex');
  return { sessionId: profile + ':' + key, key };
}
function stableTurnId(turnId) {
  if (typeof turnId !== 'string' || !turnId) return null;
  return crypto.createHash('sha256').update(turnId).digest('hex');
}
function toolNotice(label, functionName, reason, guidance) {
  const error = shortText(reason || 'The tool call could not be verified', 300).replace(/[.\s]+$/, '');
  let lesson = shortText(guidance)
    .replace(/^Host verification:\s*FAILURE\s*\([^)]*\)\.\s*/i, '')
    .replace(/^Host guard:\s*(?:INVALID tool call\.|BLOCKED[^.]*\.)\s*/i, '');
  if (lesson.startsWith(error)) lesson = lesson.slice(error.length).replace(/^[.\s]+/, '');
  lesson = lesson.replace(/\s*No (?:new )?tool execution occurred\.?\s*$/i, '').trim();
  if (!lesson) lesson = 'Check the actual error and change the arguments, scope, or tool before retrying.';
  return '[Tool ' + label + ': ' + shortText(functionName || 'unknown', 120) + '] Error: ' + error + '. Lesson: ' + lesson;
}

function rejectedToolResult(label, functionName, reason, guidance) {
  const text = toolNotice(label, functionName, reason, guidance);
  return {
    isError: true,
    content: [{ type: 'text', text }],
    _meta: { rdna2: { failure_kind: 'protocol_error', message: text, blocked_before_execution: true } }
  };
}

function nativeExceptionResult(error) {
  const value = error && typeof error === 'object' ? error : { message: String(error) };
  const response = value.response && typeof value.response === 'object' ? value.response : {};
  const status = value.status ?? value.statusCode ?? value.httpStatus ?? response.status ?? response.statusCode;
  const code = value.code ?? response.code;
  const body = value.body ?? value.responseBody ?? response.body ?? response.data ?? value.data;
  const message = String(value.message || error || 'Native MCP tool call failed');
  const bodyText = body === undefined || body === null
    ? ''
    : (typeof body === 'string' ? body : Buffer.isBuffer(body) ? body.toString('utf8') : JSON.stringify(body));
  const numericStatus = Number(status);
  const codeText = String(code || value.type || value.name || '');
  const isTransport = /^(?:ECONN|ETIMEDOUT|ENOTFOUND|EPIPE)/i.test(codeText) ||
    (Number.isFinite(numericStatus) && numericStatus >= 500);
  const isProtocol = /(?:ProtocolError|InvalidRequest|INVALID_PARAMS|INVALID_REQUEST|-32600|-32602)/i.test(codeText) ||
    (Number.isFinite(numericStatus) && numericStatus >= 400 && numericStatus < 500);
  const failureKind = isTransport ? 'transport_error' : isProtocol ? 'protocol_error' : 'execution_error';
  let text = status !== undefined ? 'HTTP ' + String(status) + ' tool response' : 'MCP tool ' + failureKind;
  if (code !== undefined) text += ' (' + String(code) + ')';
  text += '\n' + (bodyText || message);
  if (bodyText && message && !bodyText.includes(message)) {
    const detailLabel = failureKind === 'transport_error' ? 'Transport detail'
      : failureKind === 'protocol_error' ? 'Request detail' : 'Execution detail';
    text += '\n' + detailLabel + ': ' + message;
  }
  const metadata = { failure_kind: failureKind, message };
  if (status !== undefined) metadata.http_status = status;
  if (code !== undefined) metadata.error_code = String(code);
  if (body !== undefined && body !== null) metadata.body = bodyText;
  return {
    isError: true,
    content: [{ type: 'text', text }],
    _meta: { rdna2: metadata }
  };
}

class GuardSession {
  constructor(config, sessionId) {
    const tmp = path.join(config.stateDirectory, 'tmp');
    fs.mkdirSync(tmp, { recursive: true });
    this.pending = null;
    this.buffer = '';
    this.failure = null;
    this.tail = Promise.resolve();
    this.child = cp.spawn(config.python, [
      '-B', '-u', config.guardScript, '--state-dir', config.stateDirectory,
      '--session-id', sessionId,
      '--stall-lesson-repeats', String(config.stallLessonRepeats || 2),
      '--max-stalled-repeats', String(config.maxStalledRepeats || 4)
    ], {
      windowsHide: true,
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, TEMP: tmp, TMP: tmp, PYTHONDONTWRITEBYTECODE: '1' }
    });
    this.stderr = '';
    this.child.stderr.on('data', part => { this.stderr = (this.stderr + part).slice(-4096); });
    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', part => {
      this.buffer += part;
      if (Buffer.byteLength(this.buffer) > 4 * 1024 * 1024) return this.fail(Error('Guard response exceeded 4 MiB'));
      let newline;
      while ((newline = this.buffer.indexOf('\n')) >= 0) {
        const line = this.buffer.slice(0, newline).trim();
        this.buffer = this.buffer.slice(newline + 1);
        if (!line) continue;
        if (!this.pending) return this.fail(Error('Unexpected guard response'));
        const pending = this.pending;
        this.pending = null;
        clearTimeout(pending.timer);
        try { pending.resolve(JSON.parse(line)); }
        catch { this.fail(Error('Guard returned invalid JSON')); pending.reject(this.failure); }
      }
    });
    this.child.on('error', err => this.fail(err));
    this.child.on('exit', (code, signal) => this.fail(Error('Guard stopped (' + (signal || code) + '). ' + this.stderr)));
  }
  fail(error) {
    if (!this.failure) this.failure = error;
    if (this.pending) {
      clearTimeout(this.pending.timer);
      this.pending.reject(this.failure);
      this.pending = null;
    }
    this.child.kill();
  }
  event(event) {
    const run = this.tail.then(() => {
      if (this.failure) throw this.failure;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => this.fail(Error('Guard response timed out')), 30000);
        this.pending = { resolve, reject, timer };
        this.child.stdin.write(JSON.stringify(event) + '\n', err => { if (err) this.fail(err); });
      });
    });
    this.tail = run.catch(() => {});
    return run;
  }
  close() { this.child.stdin.end(); this.child.kill(); }
}

function createBridge(config) {
  for (const field of ['python', 'guardScript', 'stateDirectory']) {
    if (!config || typeof config[field] !== 'string' || !path.isAbsolute(config[field])) throw Error('Invalid tool guard configuration: ' + field);
  }
  const sessions = new Map();
  function getSession(nativeId, conversationId, branchId) {
    if (typeof nativeId !== 'string' || !nativeId) throw Error('Tool guard requires the native tool session ID');
    // Prefer explicit app conversation/branch identity. The Msty installer can
    // require those IDs and reject their absence; this isolated session fallback
    // remains for adapters that deliberately allow identity-less operation.
    const { sessionId } = stableScope(config, nativeId, conversationId, branchId);
    if (!sessions.has(sessionId)) sessions.set(sessionId, new GuardSession(config, sessionId));
    return sessions.get(sessionId);
  }
  return {
    async invoke({ sessionId, conversationId, branchId, turnId, callId, toolId, functionName, toolArgs, tool, call }) {
      if (typeof call !== 'function') return rejectedToolResult('Rejected', functionName, 'Missing native tool invocation', 'Prepare the native tool connection again.');
      if (!tool || tool.name !== functionName || !tool.inputSchema) return rejectedToolResult('Rejected', functionName, 'The exact advertised MCP schema is unavailable', 'Prepare the tools again before invoking this function.');
      if (config.requireConversationBranchTurnIdentity === true &&
          (typeof conversationId !== 'string' || !conversationId.trim() || typeof branchId !== 'string' ||
           typeof turnId !== 'string' || !turnId.trim())) {
        return rejectedToolResult('Rejected', functionName,
          'Stable conversation, branch, or current-turn identity is unavailable',
          'The tool was not executed. Update the Msty adapter and prepare tools again so it supplies the saved chat, split, and active assistant-turn IDs.');
      }
      const scoped = stableScope(config, sessionId, conversationId, branchId);
      const name = JSON.stringify([toolId, functionName]);
      let session, id, prepared;
      try {
        session = getSession(sessionId, conversationId, branchId);
        const registration = await session.event({ event: 'register', tools: [{ ...tool, name }] });
        if (registration.ok !== true) return rejectedToolResult('Rejected', functionName,
          registration.error || 'The advertised schema could not be registered', 'Correct the advertised tool schema before retrying.');
        // Prefer the original model/tool-call ID. Use a host UUID only for adapters that do not expose one.
        id = typeof callId === 'string' && callId ? callId : crypto.randomUUID();
        prepared = await session.event({ event: 'prepare', call: {
          id, type: 'function', function: { name, arguments: JSON.stringify(toolArgs) }
        }, context: {
          app_profile: config.namespace || 'msty-native-tools-v2',
          conversation_scope: scoped.key,
          branch_scope: branchId ? crypto.createHash('sha256').update(branchId).digest('hex') : null,
          user_turn_scope: stableTurnId(turnId)
        } });
      } catch (error) {
        return rejectedToolResult('Rejected', functionName, 'Host guard could not validate the call: ' + (error.message || error),
          'The tool was not executed. Restore the guard process or correct its state, then retry.');
      }
      if (prepared.allowed !== true) {
        const blocked = prepared.reason === 'identical_failed_call' || prepared.reason === 'stalled_no_match';
        let reason = prepared.error || prepared.reason || 'Schema or call identity validation failed';
        if (blocked) reason = 'The identical call already failed ' + (prepared.failed_attempts || 3) + ' times';
        if (prepared.reason === 'stalled_no_match') reason = 'The identical search returned no matches ' + prepared.stalled_repeats + ' times';
        else if (prepared.reason === 'invalid_call' && prepared.guidance) reason = shortText(prepared.guidance).replace(/^Host guard:\s*INVALID tool call\.\s*/i, '').replace(/\.\s*No tool execution occurred\.?$/i, '');
        return rejectedToolResult(blocked ? 'Blocked' : 'Rejected', functionName, reason,
          prepared.guidance || 'The tool was not executed. Correct the call before retrying.');
      }
      let result;
      try { result = await call(); }
      catch (error) {
        // Return a standard MCP execution-error result to the app so the model
        // can see the real status/body and recover. Keep the original details
        // in the durable guard trace before returning it.
        result = nativeExceptionResult(error);
        try {
          const verdict = await session.event({ event: 'result', call_id: id, result });
          if (verdict.ok === true && verdict.status === 'failure') {
            return { ...result, content: [...result.content, {
              type: 'text', text: toolNotice('Failed', functionName, verdict.reason || verdict.kind, verdict.guidance)
            }] };
          }
        } catch (guardError) {
          console.warn('[RDNA2 tool guard] Failed to record native exception; raw error result preserved:', guardError.message);
        }
        return result;
      }
      try {
        const verdict = await session.event({ event: 'result', call_id: id, result });
        if (verdict.ok !== true) throw Error(verdict.error || 'Guard rejected result record');
        if (verdict.status === 'failure') {
          // The trace above has the unmodified response. Only an error receives an extra host lesson.
          if (result && typeof result === 'object' && Array.isArray(result.content)) {
            return { ...result, content: [...result.content, { type: 'text', text: toolNotice('Failed', functionName, verdict.reason || verdict.kind, verdict.guidance) }] };
          }
        }
        if (verdict.status === 'no_match' && verdict.guidance && result && typeof result === 'object' && Array.isArray(result.content)) {
          return { ...result, content: [...result.content, {
            type: 'text', text: '[Tool Notice: ' + shortText(functionName, 120) + '] ' + verdict.guidance
          }] };
        }
      } catch (error) {
        // Execution has already happened. Preserve the raw MCP result; do not turn a completed action into a retry.
        console.warn('[RDNA2 tool guard] Result recording failed; original MCP result preserved:', error.message);
      }
      return result;
    },
    close() { for (const session of sessions.values()) session.close(); sessions.clear(); }
  };
}

let defaultBridge;
function invoke(args) {
  if (!defaultBridge) {
    const config = JSON.parse(fs.readFileSync(path.join(__dirname, 'tool-guard-config.json'), 'utf8').replace(/^\uFEFF/, ''));
    defaultBridge = createBridge(config);
    process.once('exit', () => defaultBridge.close());
  }
  return defaultBridge.invoke(args);
}
module.exports = { invoke, createBridge, decorateTools, POWERSHELL_CONTRACT, stableScope, stableTurnId, rejectedToolResult };
