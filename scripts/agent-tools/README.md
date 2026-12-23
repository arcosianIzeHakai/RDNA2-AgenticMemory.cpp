# Optional host tool-call guard

This module checks tool calls where the **application executes them**. It does not
change inference, model presets, prompt templates, or KV/SSD snapshots. It is
opt-in. The optional Msty integration adds a PowerShell usage hint to that tool's
description; it adds no tools or argument fields. The native model server does not automatically install
this module into third-party applications.

For the optional one-click Msty integration, use
[Enable-Msty-Tool-Guard.cmd](../msty/Enable-Msty-Tool-Guard.cmd). Its
[integration guide](../msty/TOOL-GUARD.md) describes the exact execution seam and
installation prerequisites. That integration observes native MCP calls and
results; it does not claim to capture every user/assistant UI message.

## Checks and recovery

- Validates arguments against the exact host-provided JSON Schema, including
  local references and declared formats. External schema downloads are disabled.
- Rejects unknown tools, duplicate call IDs, invalid JSON arguments and results
  that do not correspond to an admitted call. Server-qualified tool names keep
  identically named tools on different MCP servers separate.
- Reads actual `isError`, process exit codes, transport/error metadata and
  declared JSON output schemas. A model's statement that it succeeded is not
  execution evidence. A successful tool execution is not proof that its answer
  or the model's reasoning is correct.
- Passes failed results through with their original call identity, HTTP status,
  MCP error flag and complete body retained in the journal. It distinguishes
  execution, protocol and transport failures, then adds a short error-specific
  recovery lesson to failures only. Successful result payloads remain unchanged.
- Recognizes plain PowerShell diagnostic prefixes and the native server's
  `CRITICAL LOOP DETECTION` response even when that server incorrectly returns
  `isError: false`. This check is limited to the qualified PowerShell execution
  tool. Valid JSON/quoted diagnostic examples remain data. PowerShell failure
  lessons explain that each call starts fresh and must load all its own inputs
  and define all required variables.
- Allows up to **three observed failures** of the same normalized tool, schema,
  arguments and host context. It blocks the fourth unchanged execution and
  returns a concise recovery message. The temporary block expires **300 seconds
  after the last actual failure**, so a newly created file or recovered service
  can be tried again. Restarting within that window keeps the block active;
  the durable trace and lessons remain after expiry. Changing JSON key order or whitespace
  does not bypass the blocker. Changing command text, scope or arguments is a
  different call; command strings are never automatically rewritten.
- Treats an empty search as **no match**, not a failed execution. Repeated
  identical no-match search/result pairs are tracked separately from errors.
  The second unchanged result adds a recovery lesson; after four identical
  results, the next unchanged call is blocked. A different result resets the
  count for that scoped call; a different context gets an independent budget.
  These are not marked as execution failures. Search-limit and timeout lessons
  recommend narrowing directories, excluding irrelevant
  large subtrees and choosing a content-search tool for contents.
  `search_files` searches filenames.

The guard catches repeated tool failures and a bounded class of repeated
no-progress searches. It does not guarantee that a model will plan correctly,
prevent every reasoning loop or discover the right files.
Unstructured results without a status signal are recorded as
`completed_unverified`, not added to the verified-execution playbook.

## Durable history and compact playbook

Each stable host session gets a lossless JSONL trace of registered schemas,
admitted/rejected calls, original results and verification outcomes. Every event
is flushed and synced before the host continues. Sessions have a single-writer
lock. An incomplete final journal line is preserved separately on recovery;
complete prior observations are retained.

The companion `*.playbook.json` contains the latest 64 verified execution
examples and 64 concise failure lessons. The complete raw trace remains the
source of truth. Examples retain their original arguments and are never rerun
automatically. These local files contain actual user/tool data and must stay out
of releases and Git commits.

The `message` and `request` events additionally persist full messages, reasoning
fields and request payloads **when the embedding host supplies them**. Logging
MCP calls alone is a tool trace, not a full chat transcript. The trace and
playbook are separate from the 80 GB per-file/per-model KV snapshot allowance and do not compact,
rewrite or inject conversation history. They have no automatic disk-size cap.

## Use in another Python host

Requires Python 3.10+ and the dependencies in `requirements.txt`:

```console
python -m pip install -r scripts/agent-tools/requirements.txt
```

Import `tool_guard.py` from your host's module path, then wrap its actual tool
execution callback:

```python
from tool_guard import ToolGuard

guard = ToolGuard(chosen_state_directory, stable_conversation_id)
guard.register(exact_host_tool_definitions)  # OpenAI functions or MCP tools
guard.message(actual_user_message)           # optional full transcript logging

admission = guard.prepare(actual_tool_call, context={
    "app_profile": stable_profile_id,
    "conversation_id": stable_conversation_id,
    "branch_id": stable_branch_id,
    "turn_id": current_user_turn_id,
    "cwd": actual_working_dir,
})
if not admission["allowed"]:
    return_tool_error_to_model(admission["guidance"])
else:
    raw_result = execute_original_tool(admission["arguments"])
    outcome = guard.result(actual_tool_call["id"], raw_result)
    if outcome["status"] == "failure":
        # Preserve the original status/body and pair the result with the exact
        # call ID. The error-only lesson is appended after the raw diagnostic.
        return_tool_message_to_model(outcome["tool_message"])
    elif outcome["status"] == "no_match" and outcome.get("guidance"):
        # Keep the original no-match result and add only the repeat lesson.
        return_tool_advisory_to_model(raw_result, outcome["guidance"])
    else:
        # Successful results retain the host's existing wire representation.
        return_original_tool_result_to_model(raw_result)

guard.close()
```

Catch executor exceptions in the host and submit a truthful result that retains
the actual status and body, for example
`{"isError": true, "status": 400, "body": "the complete response body"}`.
`ToolGuard.result()` journals that object losslessly and returns a
call-ID-paired `tool_message` for failures; successful output remains on the
original pass-through path. The middleware does not execute commands itself.
Use actual stable application/profile, conversation, branch and current-turn
identities in `context`; do not substitute process IDs, transient tool-session
IDs or per-call IDs. This scopes loop detection correctly across turns and lets
the journal survive host restarts. Use separate identities when applications
need isolated histories. If an adapter cannot supply a required identity, its
cross-chat and restart behavior is unqualified until the adapter adds and tests
that mapping.

## JSONL bridge for other languages

Start **one persistent process** per host session, not one process per call:

```console
python -B -u scripts/agent-tools/tool_guard.py --state-dir CHOSEN_DIRECTORY --session-id STABLE_ID
```

Send one JSON object per stdin line and read one JSON response from stdout:

```json
{"event":"register","tools":[{"name":"filesystem:read_text_file","inputSchema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}]}
{"event":"prepare","call":{"id":"call-1","type":"function","function":{"name":"filesystem:read_text_file","arguments":"{\"path\":\"project/README.md\"}"}}}
{"event":"result","call_id":"call-1","result":{"isError":false,"content":[{"type":"text","text":"actual file contents"}]}}
```

Additional events are `message` with a `message` object, `request` with the
original `payload`, and an explicit host-controlled `reset_failure` with a
signature and nonempty reason. A reset is appropriate after the host changes
external conditions; it is logged and persists through restart. Do not allow
model-generated events to issue host resets.

Responses include `ok`; admissions also include `allowed`. A result returns
`status`, `reason`, `evidence` and `guidance`. Hosts must fail closed on bridge
errors and must not mistake `ok: true` for `allowed: true` or a tool success.
The original tool response stays unchanged unless the integrating host
explicitly appends a failure lesson. Logging and verification add no advertised
model tools. The optional Msty PowerShell description hint adds setup tokens;
matching earlier prefixes remain reusable and the changed suffix is evaluated
normally. No manual cache deletion is required.

## CPU-only verification

```console
cd scripts/agent-tools
python -B -m unittest -v test_tool_guard
```

These tests use synthetic tool results and the real JSONL subprocess protocol.
They do not start a model, execute the submitted tool commands or change an app.

## Optional owned PowerShell MCP bridge

`powershell_mcp_bridge.py` is the independently authored bridge used by the local integration, not Msty application code. It requires a compatible Python MCP SDK (`mcp`) in the environment that runs that MCP server. The guard-only requirements file is separate. Register this script through your client’s normal MCP settings only when selecting it as your PowerShell tool; combined Msty setup does not silently replace an unrelated shared MCP server. No fixed script or drive path is required.

The bridge starts a fresh noninteractive PowerShell process for each call. Variables/functions do not persist between calls. Standard input is closed; execution times out at 24 seconds, with private owned-job termination and a bounded two-second output drain. The process starts suspended and joins its private kill-on-close job before it can run, closing the startup race that could leave foreground descendants alive. Detached/background creation through `Start-Process`, `Start-Job`, `Start-ThreadJob`, and common aliases is rejected with guidance to run the command in the foreground. Do not use this tool for interactive prompts or long-lived child services. A child-process hang was not established as the cause of the diagnosed model failure.

The bridge counts actual failures: repeated successful calls remain valid, success clears a failure streak, and the fourth unchanged failure is blocked. A second breaker blocks a fourth failed calculation against the same literal CSV input, even when the command text changes, while allowing read-only header inspection. CSV calls and scripts enable strict property checks. The tool description includes decimal aggregation and grouped JSON examples. Known uncast multiplication, collection casts, `Measure-Object -Property Sum`, single-quoted variable interpolation, malformed JSON-object pipelines, and full-width punctuation are rejected before PowerShell starts. `powershell -Command`, `pwsh -Command`, and `cmd` wrappers are rejected with a raw-PowerShell correction; no nested shell is spawned. The temporary failure block expires after 300 seconds. Nonzero exits and PowerShell's normally non-terminating errors raise the installed SDK's `ToolError`, preserving diagnostics and an actionable lesson in the MCP error result. Twenty mocked regression checks passed. On Windows, `python -B scripts/agent-tools/test_powershell_mcp_protocol.py -v` runs isolated stdio-protocol checks for repeated successes, visible errors, wrapper rejection, fourth-failure blocking, and timeout cleanup of an owned child process; these checks launch a candidate server only and do not restart the configured shared service. The three protocol checks and live CSV guard smoke tests passed. Both test files run when the MCP SDK is installed. Existing caller CPU/RAM supervision remains necessary.
