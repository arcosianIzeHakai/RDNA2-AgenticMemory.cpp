# RDNA2 Runtime Connector (browser extension)

A Manifest V3 side-panel extension for Chrome / Chromium / Brave that connects
to a local RDNA2 runtime (`llama-server`, a llama.cpp fork) over its
OpenAI-compatible HTTP API.

The extension has no build step: it is plain HTML, CSS and JavaScript (ES
modules) loaded straight from this directory.

## Features

- **Translate selection** - reads the selected text (or the selection inside a
  focused input/textarea) from the active tab and asks the model to translate
  it, with an editable target language (default English).
- **Describe screenshot** - captures the visible part of the active tab
  (`captureVisibleTab`), downscales it locally, and sends it to the vision
  model as an OpenAI `image_url` content part.
- **Chat** - a minimal chat pane in the side panel with in-memory history.
  Tool calls and reasoning text are rendered as plain text.
- **Runtime card** - reads the op index (`GET /v1/runtime`) and runs
  `GET /v1/runtime?op=status`, proving the dispatcher form.

## Requirements

- Chrome, Chromium or Brave 116+ (side panel API).
- A running local server, e.g.
  `llama-server -m model.gguf --port 8080` (optionally `--api-key <token>`).
  Vision actions need a multimodal model + `mmproj`.

## Install (load unpacked)

1. Open `chrome://extensions` (or `brave://extensions` / `edge://extensions`).
2. Enable **Developer mode**.
3. Click **Load unpacked**. In the extracted package select the `browser-extension` directory
   beside `README-FIRST.txt`. In a source checkout select `tools/browser-extension`.
4. Pin the extension and click its icon - the side panel opens. (A click also
   grants `activeTab` for the current tab, which Translate / Screenshot need.)

## Configure

Open the options page (right-click the icon -> **Options**, or the *Options*
link at the bottom of the side panel):

- **Server URL** - base URL of the local server, default
  `http://127.0.0.1:8080`. `/v1` suffixes and trailing slashes are normalized.
- **API token** - the value of the server's `--api-key` (leave empty when the
  server has no key). Sent as `Authorization: Bearer <token>`.

Both values are kept in `chrome.storage.local` for this browser profile.

Open the side panel and choose a model from the Model list. Refresh the list
after changing the server or its available models. The selected model is saved
locally and used for chat, translation and screenshots. A shared router loads
the selected model on the first chat request. Discovery only reads the catalog.
A managed direct server with one ready model can also use its default.
Only HTTP URLs on 127.0.0.1 are accepted.

## Transport

`js/transport.js` is the single transport module:

- `POST /v1/chat/completions` - non-streaming completion; standard OpenAI
  message array (text, and `image_url` parts for screenshots).
- `GET /v1/runtime` - the runtime op index (`{path, ops:[{op, methods, args,
  summary}], ...}`).
- Dispatcher form - `GET /v1/runtime?op=<name>&<args>` and
  `POST /v1/runtime {"op":"<name>", ...params}` via `runtimeOp()`.
- Errors are mapped for the UI: connection refused / unreachable host,
  `401` bad token, other HTTP errors (with the server's message), and
  non-JSON responses.

## CORS

The extension sends `Origin: chrome-extension://<extension-id>` (or
`moz-extension://<uuid>`). The server allows those two extension schemes
always - an extension is an installed local app, not a web page - and echoes
the origin back with `Vary: Origin`, also in the strict
`--cors-origins localhost` mode (which the server switches to automatically
when server tools / MCP / the MCP proxy are enabled). No configuration is
needed:

- Default `*`: `Access-Control-Allow-Origin: *` (or the echoed origin when
  `--cors-credentials` is on).
- `--cors-origins localhost` or an explicit origin list: extension origins are
  allowed and echoed; ordinary web origins must still be same-origin or listed.
- OPTIONS preflight is answered with `GET, POST, DELETE, OPTIONS` and the
  configured headers (default `*`).

Other cross-origin web requests are still refused with
`403 Cross-origin request not allowed`.

## Security notes

- The API token stays local: it is stored in `chrome.storage.local` and sent
  only to the configured server.
- `host_permissions` is limited to `http://127.0.0.1/*` - the extension can
  talk to no remote origin. All code is local files (no remote scripts, no
  `eval`; MV3 CSP).
- Selected text and screenshots are sent to your local model, nowhere else.
- Keep the server bound to `127.0.0.1` (the default); do not expose it on the
  LAN without an API key.

## Layout

```
browser-extension/
  manifest.json        MV3 manifest
  background.js        service worker (opens the side panel on icon click)
  sidepanel.html/.css/.js   translate, screenshot, chat, runtime index
  options.html/.css/.js     server URL + API token
  js/transport.js      fetch helpers for /v1/chat/completions and /v1/runtime
  icons/               16/32/48/128 px PNG icons
  README.md
```

## Limitations

- Chrome-family browsers only (the manifest uses `side_panel` /
  `chrome.sidePanel`; Firefox would need `sidebar_action` changes).
- Page actions need `activeTab`: click the extension icon on the target tab
  first. `chrome://` pages and the extension gallery cannot be scripted.
- The chat history is in memory only and is trimmed to the last 20 messages.
- No streaming yet - replies arrive in one piece.
