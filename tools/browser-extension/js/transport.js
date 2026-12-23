// Shared transport for the BeeLlama browser extension.
//
// Talks to the local llama-server over its OpenAI-compatible HTTP API.
// Everything here runs inside the extension: the API token never leaves
// chrome.storage.local and the configured local server.

export const DEFAULT_BASE_URL = 'http://127.0.0.1:8080';

export class ApiError extends Error {
  constructor(message, { kind = 'http', status = 0, detail = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.kind = kind; // 'offline' | 'auth' | 'http' | 'bad-response' | 'config'
    this.status = status;
    this.detail = detail;
  }
}

function truncate(text, max) {
  const value = String(text ?? '');
  return value.length > max ? `${value.slice(0, max)}...` : value;
}

// Accepts "127.0.0.1:8080", "http://127.0.0.1:8080/", "http://127.0.0.1:8080/v1".
export function normalizeBaseUrl(value) {
  let url = String(value ?? '').trim();
  if (!url) return DEFAULT_BASE_URL;
  if (!/^https?:\/\//i.test(url)) url = `http://${url}`;
  let parsed;
  try { parsed = new URL(url); } catch { throw new ApiError('Enter a valid local server URL.', { kind: 'config' }); }
  if (parsed.protocol !== 'http:' || parsed.hostname !== '127.0.0.1' || parsed.username || parsed.password ||
      parsed.search || parsed.hash || !['', '/', '/v1', '/v1/'].includes(parsed.pathname)) {
    throw new ApiError('Use an http://127.0.0.1 URL and port.', { kind: 'config' });
  }
  return parsed.origin;
}

export async function getSettings() {
  const stored = await chrome.storage.local.get({ serverUrl: DEFAULT_BASE_URL, apiToken: '', modelId: '' });
  return {
    serverUrl: normalizeBaseUrl(stored.serverUrl),
    apiToken: String(stored.apiToken ?? ''),
    modelId: String(stored.modelId ?? ''),
  };
}

export async function saveSettings({ serverUrl, apiToken }) {
  const previous = await getSettings();
  const normalized = normalizeBaseUrl(serverUrl);
  await chrome.storage.local.set({
    serverUrl: normalized,
    apiToken: String(apiToken ?? ''),
    modelId: normalized === previous.serverUrl ? previous.modelId : '',
  });
}

async function request(path, { method = 'GET', body } = {}) {
  const { serverUrl, apiToken } = await getSettings();
  const headers = { 'Content-Type': 'application/json' };
  if (apiToken) headers.Authorization = `Bearer ${apiToken}`;

  let response;
  try {
    response = await fetch(`${serverUrl}${path}`, {
      method,
      redirect: 'error',
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    // Connection refused, DNS failure, or the browser blocking the origin
    // (the manifest only grants http://127.0.0.1/*).
    throw new ApiError(
      `Cannot reach the server at ${serverUrl}. Is llama-server running? (${error.message})`,
      { kind: 'offline' },
    );
  }

  if (response.status === 401) {
    throw new ApiError('The server rejected the API token (401). Fix the token in Options.', {
      kind: 'auth',
      status: 401,
    });
  }
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    const suffix = text ? `: ${truncate(text, 300)}` : '';
    throw new ApiError(
      `Server error ${response.status}${response.statusText ? ` ${response.statusText}` : ''}${suffix}`,
      { kind: 'http', status: response.status, detail: text },
    );
  }

  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    throw new ApiError('The server returned a non-JSON response.', {
      kind: 'bad-response',
      detail: truncate(text, 300),
    });
  }
}

// Read-only discovery never starts a model.
export async function modelCatalog() {
  const response = await request('/v1/models');
  const models = Array.isArray(response?.data) ? response.data.filter(m => typeof m?.id === 'string' && m.id) : [];
  let directSingle = false;
  try {
    const status = await request('/rdna2/status');
    directSingle = status?.implementation === 'rdna2-managed-runtime' && status?.schema === 1 &&
      Array.isArray(status.features) && !status.features.includes('model-selection') &&
      models.length === 1 && !['unloaded', 'loading', 'failed', 'error'].includes(String(models[0].status?.value ?? models[0].status ?? '').toLowerCase());
  } catch { /* Unknown servers require explicit selection. */ }
  return { models, directSingle };
}

export async function saveModelId(modelId) {
  await chrome.storage.local.set({ modelId: String(modelId ?? '') });
}

// POST /v1/chat/completions - one non-streaming completion.
export async function chat(messages, { maxTokens, temperature } = {}) {
  const { modelId } = await getSettings();
  if (!modelId) {
    const catalog = await modelCatalog();
    if (!catalog.directSingle) throw new ApiError('Select a model in the side panel before sending.', { kind: 'config' });
  }
  const payload = { messages, stream: false };
  if (modelId) payload.model = modelId;
  if (maxTokens != null) payload.max_tokens = maxTokens;
  if (temperature != null) payload.temperature = temperature;
  // The shared router disables implicit loading. This opt-in is sent only
  // with an explicitly selected model and an actual completion request.
  const route = modelId ? '/v1/chat/completions?autoload=true' : '/v1/chat/completions';
  return request(route, { method: 'POST', body: payload });
}

// GET /v1/runtime - the op index ({path, ops:[{op, methods, args, summary}], ...}).
export async function runtimeIndex() {
  return request('/v1/runtime');
}

// Dispatcher form: GET /v1/runtime?op=<name>&<args>, or POST /v1/runtime
// {"op":"<name>", ...params}. Op names may be bare or "runtime."-prefixed.
export async function runtimeOp(op, params = {}, { method = 'GET' } = {}) {
  const name = String(op ?? '').trim();
  if (!name) throw new ApiError('runtimeOp needs an op name.', { kind: 'config' });
  if (method === 'GET') {
    const query = new URLSearchParams({ op: name });
    for (const [key, value] of Object.entries(params)) {
      if (value == null) continue;
      query.set(key, typeof value === 'object' ? JSON.stringify(value) : String(value));
    }
    return request(`/v1/runtime?${query.toString()}`);
  }
  return request('/v1/runtime', { method, body: { op: name, ...params } });
}
