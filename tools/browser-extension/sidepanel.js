// Side panel: Translate selection, Describe screenshot, Chat, Runtime index.

import { ApiError, chat, getSettings, modelCatalog, saveModelId, runtimeIndex, runtimeOp } from './js/transport.js';

const $ = (id) => document.getElementById(id);

const els = {
  modelSelect: $('model-select'),
  modelsRefresh: $('models-refresh'),
  modelsStatus: $('models-status'),
  connection: $('connection'),
  serverLabel: $('server-label'),
  optionsLink: $('options-link'),

  targetLang: $('target-lang'),
  translateBtn: $('translate-btn'),
  translateStatus: $('translate-status'),
  translateResult: $('translate-result'),

  screenshotBtn: $('screenshot-btn'),
  screenshotStatus: $('screenshot-status'),
  screenshotPreview: $('screenshot-preview'),
  screenshotImg: $('screenshot-img'),
  screenshotResult: $('screenshot-result'),

  chatLog: $('chat-log'),
  chatForm: $('chat-form'),
  chatInput: $('chat-input'),
  chatSend: $('chat-send'),
  chatStatus: $('chat-status'),
  chatClear: $('chat-clear'),

  runtimeRefresh: $('runtime-refresh'),
  runtimeStatus: $('runtime-status'),
  runtimeIndexDetails: $('runtime-index-details'),
  runtimeIndexSummary: $('runtime-index-summary'),
  runtimeOps: $('runtime-ops'),
  runtimeStatusDetails: $('runtime-status-details'),
  runtimeStatusJson: $('runtime-status-json'),
};

// ---------------------------------------------------------------------------
// Small helpers

function setStatus(el, text, kind = '') {
  el.textContent = text;
  el.className = `status ${kind}`.trim();
  el.hidden = !text;
}

function setConnection(state, label) {
  els.connection.textContent = label;
  els.connection.className = `chip chip-${state}`;
}

function describeError(error) {
  if (error instanceof ApiError) return error.message;
  return String(error?.message ?? error);
}

function setBusy(button, busy, busyLabel = 'Working...') {
  if (busy) {
    button.dataset.label = button.textContent;
    button.textContent = busyLabel;
  } else if (button.dataset.label) {
    button.textContent = button.dataset.label;
    delete button.dataset.label;
  }
  button.disabled = busy;
}

// Pull the assistant text out of an OpenAI-shaped completion, rendering tool
// calls as plain text.
function completionText(completion) {
  const message = completion?.choices?.[0]?.message;
  if (!message) return JSON.stringify(completion, null, 2);
  const parts = [];
  if (message.reasoning_content) parts.push(`[reasoning]\n${message.reasoning_content}`);
  if (typeof message.content === 'string' && message.content) {
    parts.push(message.content);
  } else if (Array.isArray(message.content)) {
    const text = message.content.map((part) => part?.text ?? '').join('');
    if (text) parts.push(text);
  }
  if (Array.isArray(message.tool_calls)) {
    for (const call of message.tool_calls) {
      const name = call?.function?.name ?? 'tool';
      const args = call?.function?.arguments ?? '';
      parts.push(`[tool call] ${name}(${args})`);
    }
  }
  return parts.join('\n\n') || JSON.stringify(message, null, 2);
}

async function activeTab() {
  const [tab] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (!tab?.id) throw new Error('No active tab found.');
  return tab;
}

function accessHint(error) {
  const message = String(error?.message ?? error);
  if (/Cannot access|permission|chrome:\/\/|extensions gallery/i.test(message)) {
    return 'The browser blocks this page. Click the extension icon on a normal http(s) page first, then retry.';
  }
  return message;
}

// ---------------------------------------------------------------------------
// Actions

async function readSelection() {
  const tab = await activeTab();
  const [injection] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: () => {
      const el = document.activeElement;
      if (el && (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')) {
        const value = String(el.value ?? '');
        return value.substring(el.selectionStart ?? 0, el.selectionEnd ?? 0);
      }
      return String(window.getSelection() ?? '');
    },
  });
  return String(injection?.result ?? '').trim();
}

async function translateSelection() {
  setBusy(els.translateBtn, true, 'Translating...');
  setStatus(els.translateStatus, '');
  els.translateResult.hidden = true;
  try {
    const selection = await readSelection();
    if (!selection) throw new Error('Nothing is selected on the page.');
    const language = els.targetLang.value.trim() || 'English';
    const completion = await chat(
      [
        { role: 'system', content: 'You are a translation engine. Return only the translation, no commentary.' },
        { role: 'user', content: `Translate the following text to ${language}:\n\n${selection}` },
      ],
      { temperature: 0, maxTokens: 1024 },
    );
    els.translateResult.textContent = completionText(completion);
    els.translateResult.hidden = false;
    setConnection('ok', 'connected');
  } catch (error) {
    const message = error instanceof ApiError ? error.message : accessHint(error);
    setStatus(els.translateStatus, message, 'error');
    if (error?.kind === 'offline') setConnection('error', 'offline');
    if (error?.kind === 'auth') setConnection('error', 'bad token');
  } finally {
    setBusy(els.translateBtn, false);
  }
}

function downscale(dataUrl, maxDim, quality) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(img.width * scale));
      canvas.height = Math.max(1, Math.round(img.height * scale));
      canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL('image/jpeg', quality));
    };
    img.onerror = () => resolve(dataUrl);
    img.src = dataUrl;
  });
}

async function describeScreenshot() {
  setBusy(els.screenshotBtn, true, 'Capturing...');
  setStatus(els.screenshotStatus, '');
  els.screenshotPreview.hidden = true;
  try {
    const tab = await activeTab();
    const raw = await chrome.tabs.captureVisibleTab(tab.windowId, { format: 'png' });
    const imageUrl = await downscale(raw, 1400, 0.85);
    els.screenshotImg.src = imageUrl;
    els.screenshotPreview.hidden = false;
    setStatus(els.screenshotStatus, 'Asking the vision model...');
    const completion = await chat(
      [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Describe what is visible in this screenshot. Mention important text or errors, then stop.' },
            { type: 'image_url', image_url: { url: imageUrl } },
          ],
        },
      ],
      { maxTokens: 1024 },
    );
    els.screenshotResult.textContent = completionText(completion);
    setStatus(els.screenshotStatus, '');
    setConnection('ok', 'connected');
  } catch (error) {
    const message = error instanceof ApiError ? error.message : accessHint(error);
    setStatus(els.screenshotStatus, message, 'error');
    if (error?.kind === 'offline') setConnection('error', 'offline');
    if (error?.kind === 'auth') setConnection('error', 'bad token');
  } finally {
    setBusy(els.screenshotBtn, false);
  }
}

// ---------------------------------------------------------------------------
// Chat

const history = [];
const HISTORY_LIMIT = 20;

function appendChat(role, text) {
  const entry = document.createElement('div');
  entry.className = `msg msg-${role}`;
  const who = document.createElement('div');
  who.className = 'msg-who';
  who.textContent = role;
  const body = document.createElement('div');
  body.className = 'msg-body';
  body.textContent = text;
  entry.append(who, body);
  els.chatLog.append(entry);
  els.chatLog.scrollTop = els.chatLog.scrollHeight;
}

async function sendChat(text) {
  appendChat('user', text);
  history.push({ role: 'user', content: text });
  while (history.length > HISTORY_LIMIT) history.shift();

  setBusy(els.chatSend, true, '...');
  setStatus(els.chatStatus, '');
  try {
    const completion = await chat(history, {});
    const reply = completionText(completion);
    history.push({ role: 'assistant', content: reply });
    appendChat('assistant', reply);
    setConnection('ok', 'connected');
  } catch (error) {
    // The user turn was never answered: drop it so the next send does not
    // produce two consecutive user messages.
    if (history.at(-1)?.role === 'user') history.pop();
    appendChat('error', describeError(error));
    if (error?.kind === 'offline') setConnection('error', 'offline');
    if (error?.kind === 'auth') setConnection('error', 'bad token');
  } finally {
    setBusy(els.chatSend, false);
    els.chatInput.focus();
  }
}

// ---------------------------------------------------------------------------
// Runtime

async function refreshRuntime() {
  setStatus(els.runtimeStatus, 'Contacting server...');
  try {
    const index = await runtimeIndex();
    const ops = Array.isArray(index?.ops) ? index.ops : [];
    els.runtimeIndexSummary.textContent = `Op index (${ops.length} ops)`;
    els.runtimeOps.textContent = ops
      .map((entry) => {
        const name = entry?.op ?? entry?.name ?? String(entry);
        const methods = Array.isArray(entry?.methods) ? entry.methods.join('/') : '';
        const args = Array.isArray(entry?.args) && entry.args.length ? ` args: ${entry.args.join(', ')}` : '';
        return `${name}${methods ? ` [${methods}]` : ''}${args}`;
      })
      .join('\n');
    els.runtimeIndexDetails.hidden = false;
    setStatus(els.runtimeStatus, `Connected - ${ops.length} runtime ops.`);
    setConnection('ok', 'connected');

    try {
      const status = await runtimeOp('status');
      els.runtimeStatusJson.textContent = JSON.stringify(status, null, 2).slice(0, 6000);
      els.runtimeStatusDetails.hidden = false;
    } catch (error) {
      els.runtimeStatusDetails.hidden = true;
      setStatus(els.runtimeStatus, `Index OK, but op "status" failed: ${describeError(error)}`, 'error');
    }
  } catch (error) {
    els.runtimeIndexDetails.hidden = true;
    els.runtimeStatusDetails.hidden = true;
    setStatus(els.runtimeStatus, describeError(error), 'error');
    setConnection('error', error?.kind === 'auth' ? 'bad token' : 'offline');
  }
}

async function refreshModels() {
  setStatus(els.modelsStatus, 'Reading model catalog...');
  els.modelSelect.disabled = true;
  try {
    const [{ modelId }, { models, directSingle }] = await Promise.all([getSettings(), modelCatalog()]);
    els.modelSelect.replaceChildren();
    const placeholder = document.createElement('option');
    placeholder.value = '';
    placeholder.textContent = directSingle ? 'Direct server default' : 'Select a model';
    els.modelSelect.append(placeholder);
    for (const model of models) {
      const option = document.createElement('option');
      option.value = model.id;
      option.textContent = model.id;
      els.modelSelect.append(option);
    }
    const exists = models.some(model => model.id === modelId);
    els.modelSelect.value = exists ? modelId : '';
    if (modelId && !exists) await saveModelId('');
    setStatus(els.modelsStatus, models.length ? (directSingle ? 'One direct-server model is ready.' : 'Choose a model to use it.') : 'No models available.', models.length ? '' : 'error');
  } catch (error) {
    els.modelSelect.replaceChildren();
    setStatus(els.modelsStatus, describeError(error), 'error');
  } finally {
    els.modelSelect.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Wiring

async function init() {
  const { serverUrl } = await getSettings();
  els.serverLabel.textContent = serverUrl;
  els.serverLabel.title = serverUrl;

  els.optionsLink.addEventListener('click', (event) => {
    event.preventDefault();
    chrome.runtime.openOptionsPage();
  });
  els.modelsRefresh.addEventListener('click', refreshModels);
  els.modelSelect.addEventListener('change', () => {
    saveModelId(els.modelSelect.value).then(() => {
      history.length = 0;
      els.chatLog.textContent = '';
      setStatus(els.modelsStatus, 'Model selection saved.');
    }).catch(error => setStatus(els.modelsStatus, describeError(error), 'error'));
  });
  refreshModels();
  els.translateBtn.addEventListener('click', translateSelection);
  els.screenshotBtn.addEventListener('click', describeScreenshot);
  els.runtimeRefresh.addEventListener('click', refreshRuntime);
  els.chatClear.addEventListener('click', () => {
    history.length = 0;
    els.chatLog.textContent = '';
  });
  els.chatForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const text = els.chatInput.value.trim();
    if (!text) return;
    els.chatInput.value = '';
    sendChat(text);
  });
  els.chatInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  refreshRuntime();
}

init();
