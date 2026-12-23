#!/usr/bin/env python3
"""Minimal LSP stub for test-lsp-code-intelligence.

Speaks Content-Length framed JSON-RPC on stdin/stdout:
- answers initialize with a textDocumentSync capability,
- publishes two diagnostics for the opened document,
- answers shutdown and exits on exit.
With argv[1] == "silent" it reads but never answers, to prove that the client's
session deadline bounds a server that never responds.
"""
import json
import os
import sys

SILENT = len(sys.argv) > 1 and sys.argv[1] == "silent"
TRACE = os.environ.get("LSP_STUB_TRACE", "")


def trace(event):
    if not TRACE:
        return
    with open(TRACE, "a", encoding="utf-8") as handle:
        handle.write(event + "\n")


trace("started")


def read_message():
    headers = {}
    line = sys.stdin.buffer.readline()
    if not line:
        return None
    while line and line.strip():
        key, _, value = line.decode("ascii", "replace").partition(":")
        headers[key.strip().lower()] = value.strip()
        line = sys.stdin.buffer.readline()
    length = int(headers.get("content-length", "0"))
    if length <= 0:
        return None
    trace("message " + str(length))
    return json.loads(sys.stdin.buffer.read(length))


def send(message):
    body = json.dumps(message).encode()
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(body) + body)
    sys.stdout.buffer.flush()


while True:
    message = read_message()
    if message is None:
        break
    method = message.get("method")
    if SILENT:
        continue
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"capabilities": {"textDocumentSync": 1}}})
    elif method == "initialized":
        pass
    elif method == "textDocument/didOpen":
        uri = message["params"]["textDocument"]["uri"]
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {
            "uri": uri,
            "diagnostics": [
                {"range": {"start": {"line": 2, "character": 4}, "end": {"line": 2, "character": 9}},
                 "severity": 1, "source": "stub-lsp", "message": "expected ';' after expression"},
                {"range": {"start": {"line": 5, "character": 0}, "end": {"line": 5, "character": 1}},
                 "severity": 2, "source": "stub-lsp", "message": "unused variable 'x'"},
            ],
        }})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": message["id"], "result": None})
    elif method == "exit":
        break
