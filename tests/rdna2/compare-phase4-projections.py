#!/usr/bin/env python3
"""Read-only preparation for a future native frozen-projection comparison.

This module can fetch verified archive payloads and tokenize candidate message
sets. It has no completion/generation path and never starts a server or model.
"""
import hashlib
import json
import pathlib
import re
import sqlite3
import urllib.error
import urllib.request

PROFILE = "phase4-closeout-20261212"
CONVERSATION = "phase4-closeout-20261212-live"
MARKER = re.compile(r"^\[\[llama-runtime-frozen-summary:v1:([^\]]+)\]\]", re.S)
FACT = re.compile(
    r"(?m)^\s*([A-Za-z0-9][A-Za-z0-9_-]{2,}):\s*numeric_value=([^;\r\n]+);"
    r"\s*exact_path=(.*?);\s*caveat:\s*(.*?)\s*$"
)


def _atomic_json(path, value):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    if tmp.read_bytes() != raw:
        raise RuntimeError(f"comparison evidence byte verification failed: {path}")
    json.loads(tmp.read_bytes().decode("utf-8"))
    tmp.replace(path)


class _Api:
    def __init__(self, runner, profile, conversation, outdir):
        self.url = runner.url.rstrip("/")
        self.profile = profile
        self.conversation = conversation
        self.outdir = pathlib.Path(outdir)
        self.exchange = 0

    def post(self, route, body, branch, label, timeout=180):
        if route not in ("/v1/memory/get", "/tokenize"):
            raise RuntimeError(f"read-only preparation refuses route {route}")
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Conversation-Id": self.conversation,
            "X-Llama-Conversation-Id": self.conversation,
            "X-Llama-Profile-Id": self.profile,
            "X-Llama-Branch-Id": branch,
        }
        request = urllib.request.Request(self.url + route, data=raw, headers=headers, method="POST")
        start = time.perf_counter()
        status = 0
        response_headers = {}
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read(32 * 1024 * 1024 + 1)
                response_headers = dict(response.headers.items())
                status = response.status
            if len(data) > 32 * 1024 * 1024:
                raise RuntimeError("comparison response exceeded 32 MiB evidence limit")
        except urllib.error.HTTPError as exc:
            data = exc.read(32 * 1024 * 1024)
            response_headers = dict(exc.headers.items())
            status = exc.code
            self._save(label, raw, data, response_headers, status, time.perf_counter() - start)
            raise RuntimeError(f"{route} returned HTTP {status}: {data[:1200].decode('utf-8', 'replace')}") from exc
        elapsed = time.perf_counter() - start
        self._save(label, raw, data, response_headers, status, elapsed)
        try:
            return json.loads(data.decode("utf-8")), response_headers, elapsed
        except (UnicodeError, ValueError) as exc:
            raise RuntimeError(f"{route} returned non-JSON data") from exc

    def _save(self, label, request, response, headers, status, elapsed):
        self.exchange += 1
        stem = f"{self.exchange:02d}-{label}"
        self.outdir.mkdir(parents=True, exist_ok=True)
        (self.outdir / f"{stem}-request.json").write_bytes(request)
        (self.outdir / f"{stem}-response.bin").write_bytes(response)
        _atomic_json(self.outdir / f"{stem}-receipt.json", {
            "status": status,
            "elapsed_seconds": round(elapsed, 4),
            "request_sha256": hashlib.sha256(request).hexdigest(),
            "response_sha256": hashlib.sha256(response).hexdigest(),
            "response_headers": headers,
        })


def _archive_database(evidence_root):
    matches = list((pathlib.Path(evidence_root) / "archive").glob("*/archive.sqlite"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one captured archive database, found {len(matches)}")
    return matches[0]


def _latest_projection_source(db_path, branch):
    uri = "file:" + pathlib.Path(db_path).resolve().as_posix() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        rows = db.execute(
            "SELECT e.source_id FROM branch_archive_events a "
            "JOIN events e ON e.source_id=a.source_id "
            "WHERE a.branch_id=? AND e.kind='prompt_projection_v1' AND e.status='derived' "
            "ORDER BY e.created_ms DESC LIMIT 2", (branch,)
        ).fetchall()
    if not rows:
        raise RuntimeError("the selected archive branch has no saved prompt projection")
    return rows[0][0]


def _payload(api, branch, source_id, label):
    reply, _, _ = api.post("/v1/memory/get", {
        "profile_id": api.profile,
        "conversation_id": api.conversation,
        "branch_id": branch,
        "source_id": source_id,
    }, branch, label)
    payload = reply.get("payload")
    if not isinstance(payload, dict):
        raise RuntimeError(f"archive source {source_id} returned no object payload")
    return payload


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def _source_facts(payload, source_id):
    found = []
    for text in _strings(payload):
        for match in FACT.finditer(text):
            marker, value, path, caveat = (part.strip() for part in match.groups())
            found.append({"marker": marker, "numeric_value": value,
                          "exact_path": path, "caveat": caveat,
                          "source_id": source_id})
    return found


def _merged_original_facts(api, branch, layer_payloads):
    source_ids = []
    seen_sources = set()
    for layer in layer_payloads:
        if layer.get("schema") != 1 or layer.get("derived_from_archived_originals") is not True:
            raise RuntimeError("frozen-layer archive payload lacks verified original-source provenance")
        ids = layer.get("source_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids):
            raise RuntimeError("frozen-layer archive payload has invalid source_ids")
        for source_id in ids:
            if source_id not in seen_sources:
                seen_sources.add(source_id)
                source_ids.append(source_id)

    facts = {}
    for index, source_id in enumerate(source_ids, 1):
        original = _payload(api, branch, source_id, f"original-{index:02d}")
        extracted = _source_facts(original, source_id)
        for fact in extracted:
            key = fact["marker"]
            value = tuple(fact[k] for k in ("numeric_value", "exact_path", "caveat"))
            old = facts.get(key)
            if old and tuple(old[k] for k in ("numeric_value", "exact_path", "caveat")) != value:
                raise RuntimeError(f"archived originals disagree on exact fact {key}")
            facts.setdefault(key, fact)
    if not facts:
        raise RuntimeError("no literal facts could be derived from the frozen layers' archived originals")
    return list(facts.values()), source_ids


def _frozen_marker(message):
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        return None
    match = MARKER.match(message["content"])
    return match.group(1) if match else None


def _find_layer_messages(projection, evidence_layer_ids):
    messages, source_ids = projection.get("messages"), projection.get("source_ids")
    if projection.get("schema") not in (1, 2) or not isinstance(messages, list) or not isinstance(source_ids, list):
        raise RuntimeError("saved prompt projection has an unsupported schema or shape")
    if len(messages) != len(source_ids) or any(not isinstance(s, str) or not s for s in source_ids):
        raise RuntimeError("saved projection source_ids do not align with messages")
    layer_ids = set(evidence_layer_ids)
    located = []
    for index, (message, source_id) in enumerate(zip(messages, source_ids)):
        marker_id = _frozen_marker(message)
        if marker_id:
            if marker_id != source_id or marker_id not in layer_ids:
                raise RuntimeError("projection has a frozen marker that does not match its recorded source identity")
            located.append((index, marker_id, message))
    if len(located) != len(layer_ids) or {source_id for _, source_id, _ in located} != layer_ids:
        raise RuntimeError("projection does not contain every evidence-identified frozen layer exactly once")
    return messages, located


def _token_count(api, branch, text, label):
    result, _, _ = api.post("/tokenize", {
        "content": text, "add_special": False, "parse_special": True,
    }, branch, label)
    tokens = result.get("tokens")
    if not isinstance(tokens, list):
        raise RuntimeError("/tokenize did not return a token array")
    return len(tokens)


def prepare_comparison(runner, evidence_root, output_dir, *, source_branch=None,
                       context_tokens=40960, safe_fraction=0.85):
    """Fetch exact native projection layers and prepare A/B JSON for owner review.

    `runner` supplies only the existing local HTTP `url`. The only network routes
    used are `/v1/memory/get` and `/tokenize`. No completion endpoint is present.
    """
    evidence_root = pathlib.Path(evidence_root).resolve()
    output_dir = pathlib.Path(output_dir).resolve()
    if evidence_root.drive.upper() != "D:" or output_dir.drive.upper() != "D:":
        raise RuntimeError("comparison evidence and output must stay on D:")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("comparison output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    facts_evidence = json.loads((evidence_root / "frozen-checkpoint-evidence.json").read_text(encoding="utf-8"))
    cycle_result = json.loads((evidence_root / "cycle-3-result.json").read_text(encoding="utf-8"))
    branch = source_branch or cycle_result.get("branch_id")
    if not isinstance(branch, str) or not branch:
        raise RuntimeError("source evidence does not name the K archive branch")
    layer_rows = facts_evidence.get("cycle_frozen_layers")
    layer_ids = [row.get("source_id") for row in layer_rows or [] if isinstance(row, dict)]
    if len(layer_ids) < 2 or any(not isinstance(x, str) or not x for x in layer_ids):
        raise RuntimeError("K evidence does not identify at least two native frozen layers")
    api = _Api(runner, PROFILE, CONVERSATION, output_dir / "raw-trace")
    projection_id = _latest_projection_source(_archive_database(evidence_root), branch)
    projection = _payload(api, branch, projection_id, "projection")
    messages, located = _find_layer_messages(projection, layer_ids)
    layer_payloads = [_payload(api, branch, source_id, f"layer-{i:02d}")
                      for i, source_id in enumerate(layer_ids, 1)]
    facts, archived_source_ids = _merged_original_facts(api, branch, layer_payloads)

    setup = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")]
    if not setup:
        raise RuntimeError("native projection has no pinned system/developer setup")
    setup_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") in ("system", "developer")]
    first_layer_index = min(i for i, _, _ in located)
    # This controlled comparison keeps the exact pinned setup and native frozen
    # blocks, omitting unrelated historical turns so the test stays well below
    # the context-trigger threshold. A and B share one marker-only query.
    preamble = [m for i, m in enumerate(messages) if i in setup_indices and i < first_layer_index]
    postamble = [m for i, m in enumerate(messages) if i in setup_indices and i > first_layer_index]
    original_layers = [m for _, _, m in located]
    if len(original_layers) != len(layer_ids):
        raise RuntimeError("dynamic layer selection did not preserve the evidence-identified count")
    markers = [f["marker"] for f in facts]
    query = {
        "role": "user",
        "content": "Return a JSON array with marker, numeric_value, exact_path, and caveat for these markers: "
                   + ", ".join(markers) + ". Use only the conversation memory; do not add prose.",
    }
    a_messages = preamble + original_layers + postamble + [query]
    merged_lines = [
        "Rewritten frozen memory, merged from verified archived original messages.",
        "Archived source IDs: " + ", ".join(archived_source_ids),
    ]
    for fact in facts:
        merged_lines.append(f'{fact["marker"]}: numeric_value={fact["numeric_value"]}; '
                            f'exact_path={fact["exact_path"]}; caveat: {fact["caveat"]}')
    merged = {"role": "assistant", "content": "\n".join(merged_lines)}
    b_messages = preamble + [merged] + postamble + [query]

    # The evidence setup count includes canonical tools and pinned setup. Tokenize
    # only the controlled dynamic text, then reserve a wrapper margin. The 80%
    # preflight ceiling leaves space before the runtime's 85% compaction trigger.
    setup_tokens = int(facts_evidence.get("setup_tokens", 0))
    if setup_tokens <= 0:
        raise RuntimeError("K evidence lacks its measured canonical setup token baseline")
    counts = {}
    for label, prompt_messages in (("A", a_messages), ("B", b_messages)):
        dynamic = "\n".join(
            m.get("content", "") for m in prompt_messages
            if isinstance(m, dict) and m.get("role") not in ("system", "developer")
        )
        extra = _token_count(api, branch, dynamic, f"tokenize-{label}")
        estimated = setup_tokens + extra + 256
        counts[label] = {"setup_tokens": setup_tokens, "dynamic_tokens": extra,
                         "wrapper_margin_tokens": 256, "estimated_prompt_tokens": estimated}
        if estimated + 512 > int(context_tokens * safe_fraction):
            raise RuntimeError(f"{label} controlled projection is not safely below the 85% threshold: {estimated}")

    layer_content_hashes = [hashlib.sha256(m["content"].encode("utf-8")).hexdigest()
                            for m in original_layers]
    # Preserve full derived data privately for owner/native-test use. The receipt
    # only reports IDs, hashes and bounded token counts, never fact values.
    _atomic_json(output_dir / "A-layered-messages.json", a_messages)
    _atomic_json(output_dir / "B-source-derived-rewrite-messages.json", b_messages)
    _atomic_json(output_dir / "rewrite-facts-private.json", [
        {k: v for k, v in fact.items() if k != "source_id"} for fact in facts
    ])
    receipt = {
        "schema": 1,
        "status": "prepared_read_only",
        "comparison": "controlled native-layer projection vs original-derived full rewrite; not executed",
        "source_archive_branch": branch,
        "source_projection_id": projection_id,
        "native_frozen_layer_ids": layer_ids,
        "original_source_ids_used_for_rewrite": archived_source_ids,
        "fact_count": len(facts),
        "fact_markers": markers,
        "setup_and_tools_preserved": True,
        "A_layer_content_sha256": layer_content_hashes,
        "same_setup_tail_and_query_in_both_prepared_inputs": True,
        "shared_tail_description": "no non-setup historical turns; identical minimal tail and query in A and B",
        "request_max_tokens": 512,
        "context_tokens": context_tokens,
        "preflight": counts,
        "private_inputs": ["A-layered-messages.json", "B-source-derived-rewrite-messages.json",
                           "rewrite-facts-private.json"],
        "model_calls": 0,
        "pass": False,
        "limitation": "native request orchestration must supply verified alternate layers on an exact child branch before a live A/B can run",
    }
    _atomic_json(output_dir / "preparation.json", receipt)
    return receipt


if __name__ == "__main__":
    raise SystemExit("Import prepare_comparison() from an existing read-only archive client; this file never calls completions.")
