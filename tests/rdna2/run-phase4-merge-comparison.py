#!/usr/bin/env python3
"""Single-sample, same-input Phase 4 frozen-layer merge comparison."""
import argparse, copy, hashlib, importlib.util, json, os, pathlib, shutil, sqlite3, stat, sys, time, urllib.request
from datetime import datetime, timezone

RUNTIME = pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime")
EVIDENCE = RUNTIME / "evidence"
SOURCE = EVIDENCE / "phase4-closeout-functional-20261212K"
RUNNER_PATH = pathlib.Path(__file__).with_name("run-phase4-closeout.py")
PORT_A = 11624
WORKSPACE_LIMIT_BYTES = 100_000_000_000
# The preceding cold test grew the workspace by 4.64 GB. Reserve room for
# one comparable request, a rolling save, and archive/trace metadata.
REQUEST_HEADROOM_BYTES = 6_500_000_000


def admit_workspace_request(gate, stage):
    pending = [RUNTIME]
    used = 0
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.append(entry.path)
                elif stat.S_ISREG(info.st_mode):
                    used += info.st_size
    available = WORKSPACE_LIMIT_BYTES - used
    gate.setdefault("workspace_admission", []).append({"stage": stage,
        "used_bytes": used, "remaining_bytes": available, "minimum_bytes": REQUEST_HEADROOM_BYTES})
    if available < REQUEST_HEADROOM_BYTES:
        raise RuntimeError(f"workspace limit: {available} bytes remain before {stage}; "
                           f"{REQUEST_HEADROOM_BYTES} bytes required for the isolated request")


def load_runner_module():
    spec = importlib.util.spec_from_file_location("phase4_closeout_runner", RUNNER_PATH)
    if not spec or not spec.loader: raise RuntimeError("closeout runner module is unavailable")
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module


def sha(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = pathlib.Path(path); raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_bytes(raw)
    if tmp.read_bytes() != raw: raise RuntimeError(f"JSON bytes did not verify: {path}")
    json.loads(raw.decode("utf-8")); os.replace(tmp, path)


def read_json(path): return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def tree_manifest(path, content_hashes=True):
    path = pathlib.Path(path); files = []
    if not path.exists(): return {"bytes": 0, "file_count": 0, "files": []}
    all_items = sorted(path.rglob("*"))
    for item in all_items:
        attrs = getattr(item.lstat(), "st_file_attributes", 0)
        if attrs & getattr(__import__("stat"), "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            raise RuntimeError(f"cache manifest rejects reparse-point entries: {item}")
    for item in (x for x in all_items if x.is_file()):
        stat = item.stat()
        record = {"relative_path": item.relative_to(path).as_posix(), "bytes": stat.st_size,
                  "last_write_ns": stat.st_mtime_ns}
        if content_hashes: record["sha256"] = file_sha256(item)
        files.append(record)
    return {"bytes": sum(x["bytes"] for x in files), "file_count": len(files),
            "manifest_kind": "file_metadata_and_sha256" if content_hashes else "file_metadata_only",
            "files": files}


def copy_archive_snapshot(source, target):
    source = pathlib.Path(source); target = pathlib.Path(target)
    target.mkdir(parents=True)
    dbs = list(source.rglob("archive.sqlite"))
    if not dbs: raise RuntimeError("source archive has no archive.sqlite database")
    for db in dbs:
        rel = db.relative_to(source); dest = target / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        uri = db.resolve().as_uri() + "?mode=ro"
        src = sqlite3.connect(uri, uri=True, timeout=15); dst = sqlite3.connect(dest, timeout=15)
        try:
            src.backup(dst, pages=256, sleep=0.01)
            check = dst.execute("PRAGMA quick_check").fetchone()
            if not check or check[0] != "ok": raise RuntimeError(f"archive SQLite backup failed integrity check: {db}")
        finally:
            dst.close(); src.close()
    for item in source.rglob("*"):
        if not item.is_file() or item.name == "archive.sqlite" or item.name.endswith(("-wal", "-shm", "-journal")):
            continue
        dest = target / item.relative_to(source); dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dest)
    return {"database_count": len(dbs), "source_archive_bytes": sum(x.stat().st_size for x in source.rglob("*") if x.is_file()),
            "snapshot_archive_bytes": sum(x.stat().st_size for x in target.rglob("*") if x.is_file()),
            "database_sha256": [file_sha256(target / x.relative_to(source)) for x in dbs],
            "consistent_sqlite_backup": True}


def clone_arm(source, root, cache_source=None, max_cache_seed_bytes=32 * 1024**3,
              shared_candidate_cache=False):
    root = pathlib.Path(root)
    if root.exists(): raise RuntimeError(f"refusing to overwrite arm evidence: {root}")
    root.mkdir(parents=True)
    archive_manifest = copy_archive_snapshot(pathlib.Path(source) / "archive", root / "archive")
    cache_target = root / "ssd-cache"
    effective_cache_dir = cache_target
    if cache_source is None:
        cache_target.mkdir()
        cache_manifest = {"bytes": 0, "file_count": 0, "files": [], "seeded_from": None}
    elif shared_candidate_cache:
        cache_source = pathlib.Path(cache_source).resolve()
        source_root = pathlib.Path(source).resolve()
        preserved_k_cache = source_root == SOURCE.resolve() and cache_source == (source_root / "ssd-cache").resolve()
        if not preserved_k_cache:
            try: cache_source.relative_to(root.parent.resolve())
            except ValueError: raise RuntimeError("shared cache must be inside this comparison root or the exact K evidence cache")
        if cache_source.name.lower() != "ssd-cache" or not cache_source.is_dir():
            raise RuntimeError("shared candidate cache must be the existing isolated A ssd-cache directory")
        if preserved_k_cache:
            for component in (source_root, cache_source):
                st = component.lstat()
                attrs = getattr(st, "st_file_attributes", 0)
                if attrs & getattr(__import__("stat"), "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
                    raise RuntimeError("K candidate cache allowlist rejects reparse-point paths")
        before = tree_manifest(cache_source, content_hashes=not preserved_k_cache)
        effective_cache_dir = cache_source
        cache_manifest = {**before, "seeded_from": str(cache_source), "shared_candidate_cache": True,
                          "cache_role": "preserved_K_candidate_cache" if preserved_k_cache else "A_candidate_cache",
                          "copy_bytes": 0, "hardlinks_used": False}
        if preserved_k_cache:
            cohort_file = source_root / "frozen-checkpoint-evidence.json"
            cohort = read_json(cohort_file)
            if cohort.get("run") != "K": raise RuntimeError("shared K cache lacks its expected cohort evidence")
            cache_manifest["cohort_evidence_sha256"] = hashlib.sha256(cohort_file.read_bytes()).hexdigest()
    else:
        cache_target.mkdir()
        before = tree_manifest(cache_source)
        if before["bytes"] > max_cache_seed_bytes:
            raise RuntimeError(f"A candidate cache exceeds the {max_cache_seed_bytes}-byte B-seed cap")
        shutil.copytree(cache_source, cache_target, dirs_exist_ok=True, copy_function=shutil.copy2)
        after = tree_manifest(cache_target)
        if before != after:
            raise RuntimeError("B cache seed differs from the measured A candidate cache")
        cache_manifest = {**after, "seeded_from": str(cache_source), "copy_bytes": after["bytes"],
                          "shared_candidate_cache": False, "logical_hardlinks_used": False}
    for name in ("localappdata",):
        src = pathlib.Path(source) / name
        if src.is_dir(): shutil.copytree(src, root / name, copy_function=shutil.copy2)
        else: (root / name).mkdir()
    for name in ("documents", "tmp", "slots", "prompt-logs", "raw-trace"): (root / name).mkdir()
    policy = read_json(pathlib.Path(source) / "auto-ssd-policy.json")
    policy["cache_dir"] = str(effective_cache_dir)
    atomic_json(root / "auto-ssd-policy.json", policy)
    atomic_json(root / "archive-snapshot.json", archive_manifest)
    atomic_json(root / "cache-seed.json", cache_manifest)
    return root


def source_payload(runner, branch, source_id, label):
    response, _, _ = runner.post("/v1/memory/get", {"profile_id": runner_module.PROFILE,
        "conversation_id": runner_module.CONV, "branch_id": branch, "source_id": source_id}, branch, label, 90)
    payload = response.get("payload")
    if not isinstance(payload, dict): raise RuntimeError(f"archive get returned no exact JSON payload for {source_id}")
    return payload


def authenticated_branch_transcript(runner, archive_root, branch, expected_count):
    databases = list(pathlib.Path(archive_root).rglob("archive.sqlite"))
    if len(databases) != 1: raise RuntimeError("arm snapshot must contain exactly one archive database")
    uri = databases[0].resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True, timeout=15)
    try:
        rows = db.execute("SELECT e.source_id,e.role FROM branch_events b JOIN events e USING(source_id) "
            "WHERE b.conversation_id=?1 AND b.branch_id=?2 ORDER BY b.seq",
            (runner_module.CONV, branch)).fetchall()
    finally:
        db.close()
    if len(rows) != expected_count or not rows or len(rows) > 128:
        raise RuntimeError("captured branch transcript length differs from the preserved fixture")
    messages = []; receipts = []; total_bytes = 0
    role_map = {"assistant_output": "assistant"}
    for index, (source_id, archived_role) in enumerate(rows):
        payload = source_payload(runner, branch, source_id, f"authenticated-transcript-{index:03d}")
        if payload.get("role") != role_map.get(archived_role, archived_role):
            raise RuntimeError(f"branch transcript payload role mismatch at source {source_id}")
        total_bytes += len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if total_bytes > 16 * 1024 * 1024: raise RuntimeError("authenticated branch transcript exceeds 16 MiB")
        messages.append(payload)
        receipts.append({"source_id": source_id, "role": archived_role, "payload_sha256": sha(payload)})
    return messages, receipts


def frozen_layer(runner, branch, source_id, label):
    value = source_payload(runner, branch, source_id, label); ids = value.get("source_ids")
    if value.get("schema") != 1 or value.get("derived_from_archived_originals") is not True or not isinstance(ids, list):
        raise RuntimeError(f"{label} is not a source-derived frozen layer")
    if any(not isinstance(x, str) or not x for x in ids) or len(ids) != len(set(ids)):
        raise RuntimeError(f"{label} has malformed or duplicate source IDs")
    if value.get("source_ids_sha256") != sha(ids): raise RuntimeError(f"{label} source-ID digest mismatch")
    return {"source_id": source_id, "source_ids": ids, "source_count": len(ids),
            "source_ids_sha256": value["source_ids_sha256"], "payload_sha256": sha(value)}


def load_fixture(source, module):
    source = pathlib.Path(source); setup = read_json(source / "setup.json")
    if (setup.get("context"), setup.get("test_max_output_tokens"), setup.get("server_max_output_tokens"), setup.get("tool_count")) != (40960, 512, 32768, 134):
        raise RuntimeError("source evidence does not match authorized 40960/512/134 setup")
    history = read_json(source / "cycles-transcript.json")
    if not isinstance(history, list) or not history or history[-1].get("role") != "assistant":
        raise RuntimeError("source transcript is not completed cycle-only history")
    result = read_json(source / "cycle-3-result.json"); branch = result.get("branch_id")
    if not isinstance(branch, str) or not branch.startswith("choice-"): raise RuntimeError("cycle 3 lacks an authentic branch")
    paths = list((source / "raw-trace").glob("*-cycle-3-answer-request.json"))
    if len(paths) != 1: raise RuntimeError("expected exactly one captured cycle-3 request")
    original = read_json(paths[0]); users = [m for m in original.get("messages", []) if m.get("role") == "user"]
    if len(original.get("tools", [])) != 134 or original.get("max_tokens") != 512 or not users:
        raise RuntimeError("cycle-3 request is missing the original tool/query contract")
    query = copy.deepcopy(users[-1])
    if not all(marker in query.get("content", "") for marker, _, _ in module.FACTS[:3]):
        raise RuntimeError("original cycle-3 query does not match the selected facts")
    body = copy.deepcopy(original); body["messages"] = copy.deepcopy(history) + [query]
    body["max_tokens"] = 512; body["stream"] = False
    # Constrain the final syntax for both arms. Leave the reasoning options
    # pinned by the source branch and keep the full tools array unchanged.
    body["tool_choice"] = "none"
    body["response_format"] = {"type": "json_schema", "json_schema": {
        "name": "layered_compaction_comparison", "strict": True, "schema": {
            "type": "array", "minItems": 3, "maxItems": 3, "items": {
                "type": "object", "additionalProperties": False,
                "required": ["marker", "numeric_value", "exact_path", "caveat"],
                "properties": {"marker": {"type": "string"},
                    "numeric_value": {"type": "string", "pattern": "^[0-9]+$"},
                    "exact_path": {"type": "string"}, "caveat": {"type": "string"}},
            },
        },
    }}
    layer_ids = []
    for i in range(1, 4):
        r = read_json(source / f"cycle-{i}-result.json")
        receipt = (r.get("compaction_status") or {}).get("receipt") or {}
        sid = receipt.get("frozen_layer_source_id")
        if sid and sid not in layer_ids: layer_ids.append(sid)
    if not layer_ids: raise RuntimeError("source evidence has no frozen-layer records")
    return setup, branch, history, query, body, layer_ids


def preserved_k_cache_cohort(source):
    evidence = pathlib.Path(source) / "frozen-checkpoint-evidence.json"
    data = read_json(evidence)
    if data.get("run") != "K":
        raise RuntimeError("candidate cache root is allowed only for the recorded K evidence cohort")
    return {"evidence_path": str(evidence), "evidence_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest(),
        "run": data.get("run"), "rolling_snapshots":[{"kind":item.get("kind"),"tokens":item.get("tokens"),
            "appendix_valid":item.get("appendix_valid")} for item in data.get("rolling_snapshots",[])],
        "cycle_frozen_layers":data.get("cycle_frozen_layers",[]),
        "tokenized_boundary_mapping":data.get("tokenized_boundary_mapping",{})}


def new_runner(module, root, port, setup, body, source, cache_dir=None):
    module.PORT = port
    args = argparse.Namespace(root=root, ctx=setup["context"], health_timeout=240, host_tool_fixture=True)
    runner = module.Closeout(args); runner.root = pathlib.Path(root); runner.tools = copy.deepcopy(body["tools"])
    runner.template = {k: copy.deepcopy(body[k]) for k in ("top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed") if k in body}
    runner.facts = module.FACTS[:3]; runner.set_frozen_merge_diagnostic(False); runner.source_root = pathlib.Path(source)
    runner.ssd_cache_dir = pathlib.Path(cache_dir) if cache_dir is not None else pathlib.Path(root) / "ssd-cache"
    return runner


def storage_status(runner):
    with urllib.request.urlopen(runner.url + "/props", timeout=15) as response:
        return json.loads(response.read(1024 * 1024).decode("utf-8")).get("native_storage", {})


def wait_rolling_save(runner, seen, timeout=90):
    deadline = time.monotonic() + timeout; latest = {}
    while time.monotonic() < deadline:
        latest = storage_status(runner)
        for item in reversed(latest.get("recent_transfers", [])):
            if item.get("direction") == "save" and item.get("succeeded") is True and str(item.get("kind", "")).startswith("rolling_") and sha(item) not in seen:
                return {"pass": True, "transfer": item, "storage": latest}
        if runner.proc and runner.proc.poll() is not None: break
        time.sleep(0.5)
    return {"pass": False, "timeout_seconds": timeout, "storage": latest}


def run_arm(module, source, out_root, name, forced, port, setup, branch, history, query, body, old_layer_ids,
             cache_source=None, max_cache_seed_bytes=32 * 1024**3, shared_candidate_cache=False):
    arm_root = clone_arm(source, pathlib.Path(out_root) / name, cache_source, max_cache_seed_bytes,
                         shared_candidate_cache)
    cache_dir = cache_source if shared_candidate_cache else arm_root / "ssd-cache"
    runner = new_runner(module, arm_root, port, setup, body, source, cache_dir)
    runner.set_frozen_merge_diagnostic(forced); runner.history = copy.deepcopy(history); runner.branch = branch
    gate = {"arm": name, "mode": "forced_full_merge" if forced else "default",
        "source_branch": branch, "query_sha256": hashlib.sha256(query["content"].encode()).hexdigest(),
        "body_sha256": sha(body), "pass": False}
    gate["archive_snapshot"] = read_json(arm_root / "archive-snapshot.json")
    gate["cache_seed"] = read_json(arm_root / "cache-seed.json")
    try:
        launch = runner.launch()
        gate["launch"] = {"pid": launch["pid"], "argv": launch["argv"], "argv_sha256": sha(launch["argv"]),
            "diagnostic_mode": launch["frozen_layer_merge_diagnostic"]}
        branch_messages, transcript_receipts = authenticated_branch_transcript(
            runner, arm_root / "archive", branch, len(body["messages"]))
        if branch_messages[-1].get("role") != "user":
            raise RuntimeError("authenticated source branch does not end at a user turn")
        request_body = copy.deepcopy(body)
        request_body["messages"] = branch_messages + [copy.deepcopy(query)]
        if request_body["messages"][-2] == request_body["messages"][-1]:
            raise RuntimeError("comparison query would duplicate the authenticated source-branch tail")
        gate["authenticated_source_transcript"] = transcript_receipts
        gate["request_transcript_sha256"] = sha(request_body["messages"])
        gate["body_sha256"] = sha(request_body)
        prior_layers = [frozen_layer(runner, branch, sid, f"prior-layer-{i:02d}") for i, sid in enumerate(old_layer_ids)]
        prior_ids = list(dict.fromkeys(sid for layer in prior_layers for sid in layer["source_ids"]))
        gate["prior_layers"] = prior_layers
        prior_originals = []
        for i, source_id in enumerate(prior_ids):
            original = source_payload(runner, branch, source_id, f"{name}-prior-original-{i:03d}")
            prior_originals.append({"source_id": source_id, "role": original.get("role"), "payload_sha256": sha(original)})
        gate["verified_prior_originals"] = prior_originals

        # Identical warm and measured bodies/seeds in both arms. Each request
        # is kept as its own trace; only the second response is scored.
        admit_workspace_request(gate, f"{name}-warm")
        warm, warm_headers, warm_elapsed = runner.post("/v1/chat/completions", copy.deepcopy(request_body), branch, f"{name}-warm", 900)
        warm_branch, _ = runner.branch_from(warm_headers, branch)
        gate["warmup"] = {"seconds": warm_elapsed, "branch": warm_branch, "usage": warm.get("usage", {})}
        warm_storage = storage_status(runner)
        warm_transfer_fingerprints = {sha(item) for item in warm_storage.get("recent_transfers", [])}
        admit_workspace_request(gate, f"{name}-measure")
        response, headers, elapsed = runner.post("/v1/chat/completions", copy.deepcopy(request_body), branch, f"{name}-measure", 900)
        output_branch, choices = runner.branch_from(headers, branch)
        message = (response.get("choices") or [{}])[0].get("message") or {}
        answer = message.get("content") or ""
        format_ok, fact_checks = module.score_fact_json(answer, module.FACTS[:3], pathlib.Path(source))
        response_headers = {str(k).lower(): v for k, v in headers.items()}
        compaction_id = response_headers.get("x-llama-compaction-id")
        compaction = runner.compaction(compaction_id, output_branch) if compaction_id else None
        receipt = (compaction or {}).get("receipt") or {}
        merged = receipt.get("frozen_layers_merged") is True
        layer_id = receipt.get("frozen_layer_source_id")
        new_layer = frozen_layer(runner, output_branch, layer_id, "measured-layer") if layer_id else None
        source_count_match = bool(new_layer and receipt.get("frozen_layer_source_count") == new_layer["source_count"])
        if new_layer:
            required_sources = set(prior_ids) | set(receipt.get("removed_source_ids", []))
            if forced and not required_sources.issubset(set(new_layer["source_ids"])):
                raise RuntimeError("forced layer omitted a prior or newly compacted original source")
            verified_originals = []
            for i, source_id in enumerate(new_layer["source_ids"]):
                original = source_payload(runner, output_branch, source_id, f"{name}-original-{i:03d}")
                verified_originals.append({"source_id": source_id, "role": original.get("role"), "payload_sha256": sha(original)})
            gate["verified_originals"] = verified_originals
            gate["measured_layer"] = new_layer
            full_source_set = list(dict.fromkeys(prior_ids + new_layer["source_ids"]))
            gate["effective_original_source_ids"] = full_source_set
            gate["effective_original_source_ids_sha256"] = sha(full_source_set)
            original_texts = []
            for i, source_id in enumerate(full_source_set):
                original = source_payload(runner, output_branch, source_id, f"{name}-full-source-{i:03d}")
                original_texts.append(module.flatten(original))
            joined_originals = "\n".join(original_texts)
            fact_sources_ok = True
            for i, (marker, value, caveat) in enumerate(module.FACTS[:3], 1):
                exact_path = str((pathlib.Path(source) / "documents" / f"cycle-{i}.txt").resolve())
                fact_sources_ok = fact_sources_ok and all(x in joined_originals for x in (marker, value, exact_path, caveat))
            gate["archived_original_facts_verified"] = fact_sources_ok
        usage = response.get("usage") or {}; prompt_n = int(usage.get("prompt_tokens", 0))
        cached_n = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        strategy = receipt.get("merge_strategy")
        forced_ok = not forced or (merged and strategy == "forced_full_merge")
        semantic_ok = bool(format_ok and fact_checks and all(x.get("pass") for x in fact_checks))
        default_ok = forced or not merged
        gate.update({"branch": output_branch, "branch_choices": choices,
            "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
            "answer_format_valid": format_ok, "exact_checks": fact_checks, "answer_semantic_pass": semantic_ok,
            "wall_seconds": elapsed, "usage": usage, "prompt_tokens": prompt_n, "cached_tokens": cached_n,
            "new_prompt_tokens": max(0, prompt_n-cached_n), "timings": response.get("timings"),
            "compaction_id": compaction_id, "compaction_status": compaction,
            "frozen_layers_merged": merged, "merge_strategy": strategy,
            "source_count": receipt.get("frozen_layer_source_count"),
            "source_count_matches_layer_payload": source_count_match,
            "removed_source_count": len(receipt.get("removed_source_ids", [])),
            "pass": bool(semantic_ok and source_count_match and gate.get("archived_original_facts_verified") and compaction_id and compaction and compaction.get("found") and
                receipt.get("status") == "completed" and forced_ok and default_ok and new_layer)})
        if not gate["pass"]:
            gate["gate_failure"] = "exact answer, native completed compaction, or requested strategy was not proven"

        pre_stop_save = wait_rolling_save(runner, warm_transfer_fingerprints, 120)
        gate["rolling_save_after_measurement"] = pre_stop_save
        if not pre_stop_save.get("pass"):
            gate["pass"] = False
            gate["gate_failure"] = "no new durable rolling save was observed after the measured request"

        if forced and gate["pass"]:
            pre_restart_save = pre_stop_save
            gate["rolling_save_before_restart"] = pre_restart_save
            if not pre_restart_save.get("pass"):
                raise RuntimeError("forced merge arm did not observe a durable rolling save before restart")
            runner.stop(); runner.set_frozen_merge_diagnostic(False)
            admit_workspace_request(gate, "forced-normal-default-followup")
            restart = runner.launch()
            gate["normal_restart"] = {"diagnostic_mode": restart["frozen_layer_merge_diagnostic"], "argv_sha256": sha(restart["argv"])}
            follow_history = copy.deepcopy(request_body["messages"]) + [copy.deepcopy(message), copy.deepcopy(query)]
            follow_body = copy.deepcopy(request_body); follow_body["messages"] = follow_history
            follow, follow_headers, follow_elapsed = runner.post("/v1/chat/completions", follow_body,
                output_branch, "forced-normal-default-followup", 900)
            follow_branch, _ = runner.branch_from(follow_headers, output_branch)
            follow_message = (follow.get("choices") or [{}])[0].get("message") or {}
            fvalid, fchecks = module.score_fact_json(follow_message.get("content") or "", module.FACTS[:3], pathlib.Path(source))
            fu = follow.get("usage") or {}; fc = int((fu.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            save = wait_rolling_save(runner, set(), 120)
            gate["normal_restart_followup"] = {"branch": follow_branch, "wall_seconds": follow_elapsed,
                "usage": fu, "cached_tokens": fc, "new_prompt_tokens": max(0, int(fu.get("prompt_tokens", 0))-fc),
                "answer_sha256": hashlib.sha256((follow_message.get("content") or "").encode()).hexdigest(),
                "answer_semantic_pass": bool(fvalid and fchecks and all(x.get("pass") for x in fchecks))}
            gate["rolling_save_before_stop"] = save
            gate["normal_restart_reuse_pass"] = bool(fc > 0 and gate["normal_restart_followup"]["answer_semantic_pass"] and save.get("pass"))
            gate["pass"] = gate["pass"] and gate["normal_restart_reuse_pass"]
    except Exception as exc:
        gate["pass"] = False
        gate["error"] = str(exc)
    finally:
        runner.stop(); atomic_json(arm_root / "arm-result.json", gate)
    return gate


def main():
    global runner_module
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=pathlib.Path, default=SOURCE)
    parser.add_argument("--output-root", type=pathlib.Path, default=None)
    parser.add_argument("--port-a", type=int, default=PORT_A)
    parser.add_argument("--port-b", type=int, default=PORT_A+1)
    parser.add_argument("--max-cache-seed-gib", type=int, default=32,
                         help="maximum fresh A candidate-cache bytes copied into B (default 32 GiB; no inherited K cache copy)")
    parser.add_argument("--shared-candidate-cache", action="store_true",
                         help="use one shared candidate cache; default B points at A's cache, or both arms use the allowlisted candidate root")
    parser.add_argument("--candidate-cache-root", type=pathlib.Path, default=None,
                         help="shared mode only: exact D: K evidence root/ssd-cache path; no other cache roots are allowed")
    args = parser.parse_args()
    source = args.source_root.resolve(); output = (args.output_root or EVIDENCE / ("phase4-merge-ab-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))).resolve()
    if source.drive.upper() != "D:" or not source.is_dir(): raise RuntimeError("source evidence must be an existing D: directory")
    if output.drive.upper() != "D:" or output.exists(): raise RuntimeError("choose a new D: output path; preserved evidence is never overwritten")
    candidate_cache = None; candidate_cohort = None
    if args.candidate_cache_root is not None:
        if not args.shared_candidate_cache:
            raise RuntimeError("--candidate-cache-root requires --shared-candidate-cache")
        if source != SOURCE.resolve():
            raise RuntimeError("candidate cache option is allowlisted only for the exact K evidence source root")
        try: output.relative_to(EVIDENCE.resolve())
        except ValueError: raise RuntimeError("candidate-cache comparison output must stay within the D: project evidence root")
        try: output.relative_to(source)
        except ValueError: pass
        else: raise RuntimeError("candidate-cache output cannot be created inside the protected K evidence root")
        expected_cache = source / "ssd-cache"
        requested_cache = pathlib.Path(os.path.abspath(os.fspath(args.candidate_cache_root)))
        if os.path.normcase(str(requested_cache)) != os.path.normcase(str(expected_cache)):
            raise RuntimeError("candidate cache path must be exactly the selected K source root's ssd-cache")
        if not expected_cache.is_dir(): raise RuntimeError("allowlisted K candidate cache directory is missing")
        cache_attrs = getattr(expected_cache.lstat(), "st_file_attributes", 0)
        if cache_attrs & getattr(__import__("stat"), "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            raise RuntimeError("candidate cache allowlist rejects reparse-point paths")
        candidate_cache = expected_cache
        candidate_cohort = preserved_k_cache_cohort(source)
    output.mkdir(parents=True); runner_module = load_runner_module()
    if args.max_cache_seed_gib < 1 or args.max_cache_seed_gib > 32:
        raise RuntimeError("cache-seed cap must be between 1 and 32 GiB so two candidate trees stay below the workspace budget")
    max_cache_seed_bytes = args.max_cache_seed_gib * 1024**3
    setup, branch, history, query, body, old_layer_ids = load_fixture(source, runner_module)
    config = {"source_root": str(source), "source_setup_sha256": hashlib.sha256((source/"setup.json").read_bytes()).hexdigest(),
        "history_sha256": hashlib.sha256((source/"cycles-transcript.json").read_bytes()).hexdigest(),
        "profile_id": runner_module.PROFILE, "conversation_id": runner_module.CONV,
        "branch": branch, "query_sha256": hashlib.sha256(query["content"].encode()).hexdigest(),
        "body_sha256": sha(body), "seed": body.get("seed"), "context": setup["context"],
        "test_max_tokens": 512, "server_max_tokens": 32768, "tool_count": len(body["tools"]),
        "prior_layer_ids": old_layer_ids, "sample_count": 1, "performance_claim": False,
        "archive_snapshot_method": "SQLite online backup plus immutable blob/profile copy",
        "K_ssd_cache_copied": False,
        "A_to_B_cache_seed_cap_bytes": None if args.shared_candidate_cache else max_cache_seed_bytes,
        "cache_copy_cap_not_applied_in_shared_mode": args.shared_candidate_cache,
        "shared_candidate_cache": args.shared_candidate_cache,
        "independent_cache_arms": not args.shared_candidate_cache,
        "candidate_cache_root": str(candidate_cache) if candidate_cache is not None else None,
        "candidate_cache_cohort": candidate_cohort}
    atomic_json(output / "comparison-setup.json", config)
    result = {"setup": config, "arms": {}, "pass": False,
        "interpretation": "One matched A/B sample; report actual timing/cache counts without a universal speed claim.",
        "cache_arm_independence": "shared candidate cache" if args.shared_candidate_cache else "separate copied candidate caches"}
    try:
        result["arms"]["default"] = run_arm(runner_module, source, output, "A-default", False,
            args.port_a, setup, branch, history, query, body, old_layer_ids,
            cache_source=candidate_cache, max_cache_seed_bytes=max_cache_seed_bytes,
            shared_candidate_cache=candidate_cache is not None)
        atomic_json(output / "comparison-progress.json", result)
        a_result = result["arms"]["default"]
        a_cache_source = candidate_cache or (output / "A-default" / "ssd-cache")
        if not (a_result.get("rolling_save_after_measurement") or {}).get("pass"):
            result["arms"]["forced"] = {"pass": False, "skipped": True,
                "reason": "A had no verified rolling save; refusing to seed B from an uncommitted cache"}
        else:
            result["arms"]["forced"] = run_arm(runner_module, source, output, "B-forced", True,
                args.port_b, setup, branch, history, query, body, old_layer_ids,
                cache_source=a_cache_source, max_cache_seed_bytes=max_cache_seed_bytes,
                shared_candidate_cache=args.shared_candidate_cache)
        a_archive = result["arms"]["default"].get("archive_snapshot") or {}
        b_archive = result["arms"]["forced"].get("archive_snapshot") or {}
        result["same_archive_snapshot"] = bool(a_archive and b_archive and
            a_archive.get("database_sha256") == b_archive.get("database_sha256") and
            a_archive.get("snapshot_archive_bytes") == b_archive.get("snapshot_archive_bytes") and
            a_archive.get("database_count") == b_archive.get("database_count"))
        a = result["arms"]["default"].get("effective_original_source_ids", [])
        b = result["arms"]["forced"].get("effective_original_source_ids", [])
        result["same_original_source_set"] = bool(a and b and set(a) == set(b))
        result["pass"] = bool(result["arms"]["default"].get("pass") and result["arms"]["forced"].get("pass") and
            result["arms"]["forced"].get("merge_strategy") == "forced_full_merge" and
            result["arms"]["forced"].get("normal_restart_reuse_pass") and result["same_original_source_set"] and
            result["same_archive_snapshot"])
    except Exception as exc:
        result["error"] = str(exc)
    atomic_json(output / "comparison-result.json", result)
    print(json.dumps({"pass": result["pass"], "evidence": str(output),
        "default_strategy": result.get("arms", {}).get("default", {}).get("merge_strategy"),
        "forced_strategy": result.get("arms", {}).get("forced", {}).get("merge_strategy"),
        "same_original_source_set": result.get("same_original_source_set")}, ensure_ascii=False), flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__": sys.exit(main())
