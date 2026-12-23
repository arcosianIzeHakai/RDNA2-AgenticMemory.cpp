"""Strict, model-free validators for Phase 4 closeout receipts."""
import hashlib
import json


REQUIRED_GATE_NAMES = frozenset({
    "branch_edit_isolation", "layered_vs_rewrite", "two_text_parts_overflow",
    "archive_owned_search_get", "stopped_partial", "post_restart_recall",
    "post_restart_model_recall", "frozen_layer_checkpoint_wiring",
})

STRICT_RECALL_MARKERS = frozenset({
    "PHASE4_CLOSEOUT_FACT_1", "PHASE4_CLOSEOUT_FACT_2", "PHASE4_CLOSEOUT_FACT_3",
    "PHASE4_EXTRA_PART_A_20261212", "PHASE4_EXTRA_PART_B_20261212",
})


def _api_rows(value):
    rows = value.get("results", []) if isinstance(value, dict) else []
    if not isinstance(rows, list):
        return None
    normalized = []
    for row in rows:
        if (not isinstance(row, dict) or row.get("pass") is not True or
                not isinstance(row.get("source_id"), str) or not row["source_id"]):
            return None
        normalized.append(row["source_id"])
    return normalized


def _valid_fixture_receipt_names(receipts):
    """Match the immutable three-file plus two-text-parts test fixture shape."""
    if not isinstance(receipts, list) or len(receipts) != 4:
        return False
    names = []
    for row in receipts:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            return False
        path = row["path"].replace("\\", "/")
        names.append(path.rsplit("/", 1)[-1])
        if not isinstance(row.get("sha256"), str) or len(row["sha256"]) != 64:
            return False
    expected = {
        "cycle-1.txt", "cycle-2.txt", "cycle-3.txt",
        "032-extra-two-text-parts-overflow-request.json",
    }
    if set(names) != expected or len(set(names)) != len(expected):
        return False
    for row in receipts:
        path = row["path"].replace("\\", "/")
        if path.endswith(".txt"):
            manifest = row.get("manifest_path", "").replace("\\", "/")
            if not manifest.endswith(path.rsplit("/", 1)[-1].replace(".txt", "-manifest.json")):
                return False
            if not isinstance(row.get("manifest_sha256"), str) or len(row["manifest_sha256"]) != 64:
                return False
    return True


def score_exact_recall(answer, facts):
    """Score raw JSON syntax, exact array shape, and exact string values separately."""
    try:
        parsed = json.loads(answer)
        format_valid = isinstance(parsed, list) and all(isinstance(row, dict) for row in parsed)
    except (TypeError, ValueError):
        parsed = None
        format_valid = False
    expected = {marker: (value, caveat) for marker, value, caveat in facts}
    rows = parsed if isinstance(parsed, list) else []
    exact_shape = (format_valid and len(rows) == len(expected) and
                   all(set(row) == {"marker", "numeric_value", "caveat"} and
                       all(type(row.get(key)) is str for key in ("marker", "numeric_value", "caveat"))
                       for row in rows))
    counts = {}
    for row in rows:
        if isinstance(row, dict) and type(row.get("marker")) is str:
            counts[row["marker"]] = counts.get(row["marker"], 0) + 1
    unique_markers = len(rows) == len(expected) and set(counts) == set(expected) and all(n == 1 for n in counts.values())
    checks = []
    for marker, (value, caveat) in expected.items():
        matches = [row for row in rows if isinstance(row, dict) and row.get("marker") == marker]
        row = matches[0] if len(matches) == 1 else None
        checks.append({"marker": marker, "pass": bool(row) and
                       type(row.get("numeric_value")) is str and row.get("numeric_value") == value and
                       type(row.get("caveat")) is str and row.get("caveat") == caveat,
                       "unique": len(matches) == 1})
    passed = format_valid and exact_shape and unique_markers and all(row["pass"] for row in checks)
    return {"pass": passed, "format_valid_json_array": format_valid,
            "exact_shape": exact_shape, "unique_markers": unique_markers, "exact_checks": checks}


def validate_gate_names(gates):
    if not isinstance(gates, dict):
        return False, sorted(REQUIRED_GATE_NAMES), []
    actual = set(gates)
    return actual == REQUIRED_GATE_NAMES, sorted(REQUIRED_GATE_NAMES - actual), sorted(actual - REQUIRED_GATE_NAMES)


def pin_bytes(path, raw):
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def verify_pinned_bytes(raw, pin):
    return (isinstance(pin, dict) and isinstance(raw, bytes) and
            pin.get("bytes") == len(raw) and pin.get("sha256") == hashlib.sha256(raw).hexdigest())


def verify_source_hashes(repo, source_hashes):
    """Verify every declared source hash against a safe path inside repo."""
    import pathlib
    base = pathlib.Path(repo).resolve()
    if not isinstance(source_hashes, dict) or not source_hashes:
        return False, "source_sha256 map is missing"
    for name, expected in source_hashes.items():
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file():
            return False, f"unsafe or missing source path: {name}"
        raw = path.read_bytes()
        if not isinstance(expected, str) or hashlib.sha256(raw).hexdigest() != expected:
            return False, f"source hash mismatch: {name}"
    return True, ""


def verify_receipt_bindings(gates, native_receipt, model_receipt):
    """Require public gate claims to be backed by corresponding native receipts."""
    if not isinstance(native_receipt, dict) or not isinstance(model_receipt, dict):
        return False, "receipt is not a JSON object"
    ng = native_receipt.get("gates", {})
    mg = model_receipt.get("gates", {})
    if not isinstance(ng, dict) or not isinstance(mg, dict):
        return False, "receipt gates are malformed"
    partial = ng.get("stopped_partial", {})
    if gates.get("stopped_partial", {}).get("pass") is not True or partial.get("pass") is not True or not partial.get("source_id"):
        return False, "stopped partial lacks matching archived assistant receipt"
    for key, tool in (("model_owned_archive_search", "archive_search"), ("model_owned_archive_get", "archive_get")):
        gate = mg.get(key, {})
        receipts = gate.get("new_receipts", [])
        if gate.get("pass") is not True or len(receipts) != 1 or receipts[0].get("pass") is not True or receipts[0].get("tool_name") != tool or not receipts[0].get("source_id"):
            return False, f"{tool} is not backed by exactly one verified native call receipt"
    archive_tools = gates.get("archive_owned_search_get", {})
    if archive_tools.get("pass") is not True:
        return False, "archive-owned gate did not pass"
    if not all(mg[key].get("pass") is True for key in ("model_owned_archive_search", "model_owned_archive_get")):
        return False, "archive-owned gate disagrees with native tool receipts"
    api = mg.get("api_retrieval_after_restart", {})
    api_gate = gates.get("post_restart_recall", {})
    results = _api_rows(api)
    native_api = ng.get("api_retrieval_after_restart", {})
    native_results = _api_rows(native_api)
    if (api.get("reused_prior_evidence") is True and
            (native_api.get("pass") is not True or results is None or native_results is None or
             results != native_results or api.get("stop_source_id") != native_api.get("stop_source_id"))):
        return False, "reused post-restart API rows differ from the original Stop fixture receipt"
    if (api.get("pass") is not True or api.get("stop_source_id") != partial.get("source_id") or
            api_gate.get("pass") is not True or results is None or len(results) != 5 or
            len(set(results[:3])) != 3 or results[3] != results[4] or results[3] in set(results[:3]) or
            api.get("stop_source_id") in set(results)):
        return False, "post-restart API gate lacks five exact source receipts"
    recall = mg.get("model_recall_after_restart", {})
    recall_gate = gates.get("post_restart_model_recall", {})
    checks = recall.get("exact_checks", [])
    if (recall.get("pass") is not True or recall_gate.get("pass") is not True or
            recall.get("format_valid_json_array") is not True or len(checks) != 5 or
            not all(x.get("pass") is True and x.get("unique") is True for x in checks) or
            type(recall.get("cached_tokens")) is not int or recall.get("cached_tokens", 0) <= 0 or
            {x.get("marker") for x in checks} != STRICT_RECALL_MARKERS or
            len({x.get("marker") for x in checks}) != 5 or
            not _valid_fixture_receipt_names(recall.get("source_receipts"))):
        return False, "post-restart model gate lacks strict exact-recall receipt"
    return True, ""
