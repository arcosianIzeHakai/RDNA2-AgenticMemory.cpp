# Runtime logs (`/v1/runtime?op=logs`)

The server keeps a bounded in-process copy of its own log stream so an in-app
client can read it per feature and per level without a log file.

## Endpoint

Every runtime feature is an op on the one runtime path; logs are no exception:

```
GET /v1/runtime?op=logs&feature=ssd,kv&level=debug&after=<seq>&limit=<1..2000>
DELETE /v1/runtime?op=logs
```

`GET` returns:

```json
{"entries":[{"seq":N,"ts_ms":epoch,"level":"trace|debug|info|warn|error",
             "feature":"ssd|kv|kvarn|spec|moe|computer-use|storage|server|hip|model",
             "text":"..."}],
 "next_seq":N,"dropped":N}
```

- `feature` - comma separated, optional (default: every feature). An unknown
  name is `400` with the allowed list.
- `level` - minimum severity, optional (default `debug`). An unknown level is
  `400` with the allowed list.
- `after` - return only entries with `seq` greater than this, for polling.
- `limit` - clamped to `1..2000`.

`DELETE` clears the buffer and returns `204`.

## Buffer

A bounded thread-safe ring keeps the newest entries, capped on **entries**
(20,000) and **bytes** (8 MiB); the oldest entries are dropped and counted
(`dropped`). Each entry keeps at most 8,192 text characters.

## Feature tagging

Entries are tagged explicitly by a scope tag at subsystem entry points
(auto-SSD/storage work is `ssd`, slot-bound KV control is `kv`, computer-use
input is `computer-use`), or inferred for the existing macro families: the
server macros (`srv`, `slot`) map to `server`, the model library
(`llama_*`, `llm_*`, `common_*`) to `model`, and the HIP/ggml backend
(`ggml_cuda`, `rocblas`, `hip`) to `hip`.

`moe`, `spec`, `kvarn` and `storage` are accepted but **reserved**: no call site
tags them yet, so filtering on them returns nothing.

## Levels

`ggml_log_level` has no TRACE value: `ggml.h` defines only `GGML_LOG_LEVEL_NONE`,
`DEBUG`, `INFO`, `WARN`, `ERROR` and `CONT` (continuation). The ring maps them to
`debug`, `info`, `warn` and `error`; continuation lines are `debug`. `trace` is
accepted by the filter for forward compatibility but currently selects the same
entries as `debug` (the finest level), and no call site can emit a distinct trace
level.
