#!/usr/bin/env python3
"""Minimal MCP server over HTTP for the remote-helper transport test.

Speaks JSON-RPC as HTTP POSTs on /mcp: initialize, tools/list (one echo tool)
and tools/call. Notifications are accepted with an empty 202.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        method = request.get("method")
        reply = None
        if method == "initialize":
            reply = {"jsonrpc": "2.0", "id": request.get("id"), "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "http-echo", "version": "1.0"}}}
        elif method == "tools/list":
            reply = {"jsonrpc": "2.0", "id": request.get("id"), "result": {"tools": [{
                "name": "echo_remote",
                "description": "Echo text from the remote helper node",
                "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}},
                                "required": ["text"]}}]}}
        elif method == "tools/call":
            arguments = request.get("params", {}).get("arguments", {})
            reply = {"jsonrpc": "2.0", "id": request.get("id"), "result": {
                "content": [{"type": "text", "text": "remote:" + str(arguments.get("text", ""))}],
                "isError": False}}
        if reply is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8731
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    if len(sys.argv) > 2:
        # The bound port is known only after construction; the test polls this
        # marker instead of racing the listener.
        with open(sys.argv[2], "w", encoding="utf-8") as marker:
            marker.write(str(port))
    server.serve_forever()
