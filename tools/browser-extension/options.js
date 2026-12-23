// Options page: server URL + API token (chrome.storage.local).

import { ApiError, getSettings, runtimeIndex, saveSettings } from './js/transport.js';

const $ = (id) => document.getElementById(id);

const els = {
  form: $('settings-form'),
  serverUrl: $('server-url'),
  apiToken: $('api-token'),
  toggleToken: $('toggle-token'),
  testBtn: $('test-btn'),
  clearBtn: $('clear-btn'),
  status: $('status'),
  indexDetails: $('index-details'),
  indexSummary: $('index-summary'),
  runtimeOps: $('runtime-ops'),
};

function setStatus(text, kind = '') {
  els.status.textContent = text;
  els.status.className = `status ${kind}`.trim();
  els.status.hidden = !text;
}

function describeError(error) {
  if (error instanceof ApiError) return error.message;
  return String(error?.message ?? error);
}

async function load() {
  const { serverUrl, apiToken } = await getSettings();
  els.serverUrl.value = serverUrl;
  els.apiToken.value = apiToken;
}

async function save() {
  await saveSettings({ serverUrl: els.serverUrl.value, apiToken: els.apiToken.value });
  setStatus('Saved.', 'ok');
}

async function testConnection() {
  setStatus('Contacting server...');
  els.testBtn.disabled = true;
  els.indexDetails.hidden = true;
  try {
    // Persist the fields first so the test uses exactly what is on screen.
    await saveSettings({ serverUrl: els.serverUrl.value, apiToken: els.apiToken.value });
    const index = await runtimeIndex();
    const ops = Array.isArray(index?.ops) ? index.ops : [];
    els.indexSummary.textContent = `Runtime op index (${ops.length} ops)`;
    els.runtimeOps.textContent = JSON.stringify(index, null, 2).slice(0, 6000);
    els.indexDetails.hidden = false;
    setStatus(`Connected - ${ops.length} runtime ops.`, 'ok');
  } catch (error) {
    setStatus(describeError(error), 'error');
  } finally {
    els.testBtn.disabled = false;
  }
}

async function clear() {
  await saveSettings({ serverUrl: '', apiToken: '' });
  els.apiToken.value = '';
  await load();
  setStatus('Cleared. Using the default URL and no token.', 'ok');
}

els.form.addEventListener('submit', (event) => {
  event.preventDefault();
  save().catch((error) => setStatus(describeError(error), 'error'));
});
els.toggleToken.addEventListener('click', () => {
  const showing = els.apiToken.type === 'text';
  els.apiToken.type = showing ? 'password' : 'text';
  els.toggleToken.textContent = showing ? 'Show' : 'Hide';
});
els.testBtn.addEventListener('click', testConnection);
els.clearBtn.addEventListener('click', () => {
  clear().catch((error) => setStatus(describeError(error), 'error'));
});

load().catch((error) => setStatus(describeError(error), 'error'));
