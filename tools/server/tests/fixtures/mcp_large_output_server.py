#!/usr/bin/env python3
"""MCP fixture that returns oversized UTF-8 content for output shaping tests."""
import json
import sys

TOOL = {
    "name": "large_output",
    "description": "Return a response larger than the host output limit",
    "inputSchema": {"type": "object", "properties": {}},
}

for line in sys.stdin:
    try:
        request = json.loads(line)
    except json.JSONDecodeError:
        continue
    method = request.get("method")
    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "large-output-test", "version": "1.0"},
        }
    elif method == "tools/list":
        result = {"tools": [TOOL]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "界" * 400000}]}
    else:
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}) + "\n")
    sys.stdout.flush()
