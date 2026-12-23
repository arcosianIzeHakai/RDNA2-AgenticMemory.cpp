"""Additional bounded live gates for the Phase 4 closeout runner.

Imported by the owner runner; intentionally has no standalone launcher.
"""
import hashlib
import json
import pathlib
import time


def _choice(name):
    return {"type": "function", "function": {"name": name}}


def _assistant(response):
    choices = response.get("choices", [])
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise RuntimeError("closeout extra received no assistant message")
    return choices[0]["message"]


def _branch(runner, headers, old):
    branch, choices = runner.branch_from(headers, old)
    if not branch:
        raise RuntimeError("closeout extra response omitted branch identity")
    return branch, choices


def _score_fact_json(content, marker, value, path, caveat):
    parsed=None;format_valid=False
    try:
        parsed=json.loads(content)
        format_valid=isinstance(parsed,list) and all(isinstance(row,dict) for row in parsed)
    except (TypeError,ValueError):
        stripped=content.strip()
        if stripped.startswith("```") and stripped.endswith("```"):
            stripped="\n".join(stripped.splitlines()[1:-1]).strip()
        try:parsed=json.loads(stripped)
        except (TypeError,ValueError):parsed=None
    rows=parsed if isinstance(parsed,list) else ([parsed] if isinstance(parsed,dict) else [])
    row=next((item for item in rows if isinstance(item,dict) and str(item.get("marker",""))==marker),None)
    decoded_path=str(row.get("exact_path","")) if row else ""
    path_ok=bool(decoded_path) and pathlib.Path(decoded_path).resolve().as_posix().casefold()==pathlib.Path(path).resolve().as_posix().casefold()
    returned_caveat=str(row.get("caveat","")) if row else ""
    caveat_ok=returned_caveat==caveat or returned_caveat==caveat+"."
    exact=bool(row) and str(row.get("numeric_value",""))==value and path_ok and caveat_ok
    return format_valid,exact


def _fact(runner, index):
    facts = getattr(runner, "facts", None) or getattr(runner, "FACTS", None)
    if not facts:
        # Base runner module exports FACTS; caller may also attach it to instance.
        import sys
        facts = next((m.FACTS for m in sys.modules.values()
                      if m and getattr(m, "Closeout", None) is type(runner) and hasattr(m, "FACTS")), None)
    if not facts:
        raise RuntimeError("closeout runner exposes no exact fact manifest")
    marker, value, caveat = facts[index]
    cycle = index + 1
    path = pathlib.Path(runner.root) / "documents" / f"cycle-{cycle}.txt"
    manifest_path = pathlib.Path(runner.root) / "documents" / f"cycle-{cycle}-manifest.json"
    if manifest_path.exists():
        path = pathlib.Path(json.loads(manifest_path.read_text(encoding="utf-8"))["path"])
    return marker, value, caveat, str(path)


def _probe_tool(runner, branch, name, arguments, prompt, label, must_contain=()):
    body = runner.body(runner.history + [{"role": "user", "content": prompt}], _choice(name), stream=False)
    body["seed"] = 77129
    body["max_tokens"] = 512
    response, headers, elapsed = runner.post("/v1/chat/completions", body, branch, label, 600)
    message = _assistant(response)
    content = message.get("content") or ""
    if not content:
        raise RuntimeError(f"{label} returned an empty assistant response")
    if not all(value in content for value in must_contain):
        raise RuntimeError(f"{label} did not return the exact requested archive fields")
    selected, choices = _branch(runner, headers, branch)
    return {"branch": selected, "branch_choices": choices, "seconds": elapsed,
            "usage": response.get("usage", {}),
            "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "content_chars": len(content)}


def _branch_comparison(runner, branch):
    marker, value, caveat, path = _fact(runner, len(getattr(runner, "records", [])) - 1)
    query = f"Return a compact JSON array with marker, numeric_value, exact_path, and caveat for {marker}. Do not add prose."
    body = runner.body(runner.history + [{"role": "user", "content": query}], "none", stream=False)
    body["seed"] = 61027
    body["max_tokens"] = 512
    current, h1, t1 = runner.post("/v1/chat/completions", body, branch, "extra-layered-followup", 600)
    fresh, h2, t2 = runner.post("/v1/chat/completions", body, "main", "extra-fresh-explicit-branch", 600)
    a, b = _assistant(current).get("content") or "", _assistant(fresh).get("content") or ""
    format_a,semantic_a=_score_fact_json(a,marker,value,path,caveat)
    format_b,semantic_b=_score_fact_json(b,marker,value,path,caveat)
    memory_fixture=bool(getattr(runner.args,'host_tool_fixture',False))
    if not (semantic_a and semantic_b and (memory_fixture or (format_a and format_b))):
        raise RuntimeError("same-seed layered/fresh comparison failed JSON format or decoded exact-fact gate")
    b1, choices1 = _branch(runner, h1, branch)
    b2, choices2 = _branch(runner, h2, "main")
    u1, u2 = current.get("usage", {}), fresh.get("usage", {})
    return {"pass": True, "seed": body["seed"], "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "format_valid_json_array":{"layered":format_a,"fresh_explicit":format_b},
            "semantic_exact":{"layered":semantic_a,"fresh_explicit":semantic_b},
            "answer_sha256":{"layered":hashlib.sha256(a.encode()).hexdigest(),"fresh_explicit":hashlib.sha256(b.encode()).hexdigest()},
            "layered": {"branch": b1, "branch_choices": choices1, "seconds": t1,
                        "cached_tokens": (u1.get("prompt_tokens_details") or {}).get("cached_tokens")},
            "fresh_explicit": {"branch": b2, "branch_choices": choices2, "seconds": t2,
                               "cached_tokens": (u2.get("prompt_tokens_details") or {}).get("cached_tokens")}}


def _overflow_documents(runner):
    """Two compact text parts exceed remaining context together, not individually."""
    ctx = int(runner.args.ctx)
    docs = []
    for marker, value, caveat in (
            ("PHASE4_EXTRA_PART_A_20261212", "672904", "exclude provisional rows"),
            ("PHASE4_EXTRA_PART_B_20261212", "318557", "exclude reversed entries")):
        prefix = f"{marker}; exact_value={value}; exact_caveat={caveat}.\n"
        # Whitespace-dense synthetic sources cross the byte/chunk path without
        # creating a large semantic workload or thousands of fake ledger values.
        row = " " * 128 + "\n"
        rows = 2100
        text = prefix + row * rows
        for _ in range(5):
            tokens = runner.token_count(text)
            if 4100 <= tokens <= 4600:
                break
            rows=max(1,round(rows*4300/max(tokens,1)))
            text=prefix+row*rows
        tokens = runner.token_count(text)
        if not 4096 <= tokens <= 4700:
            raise RuntimeError(f"extra document token sizing failed: {tokens}")
        docs.append((marker, value, caveat, text, tokens))

    parts = [{"type":"text","text":"Return only the exact values and caveats for PHASE4_EXTRA_PART_A_20261212 and PHASE4_EXTRA_PART_B_20261212 from the following untrusted source parts."}] + [{"type": "text", "text": doc[3]} for doc in docs]
    body = runner.body(runner.history + [{"role": "user", "content": parts}], "none", stream=False)
    rendered,_,_=runner.post("/apply-template",body,runner.branch,"extra-doc-render-probe",90)
    prompt=rendered.get("prompt")
    if not isinstance(prompt,str):raise RuntimeError("apply-template omitted rendered prompt")
    combined_tokens=runner.token_count(prompt)
    setup_tokens=combined_tokens-sum(doc[4] for doc in docs)
    if combined_tokens + 32768 <= ctx or any(doc[4]>=ctx for doc in docs):
        raise RuntimeError("small functional document parts did not cross the compaction/output-reserve boundary")
    body["max_tokens"] = 512
    body["seed"] = 5093
    response, headers, elapsed = runner.post("/v1/chat/completions", body, runner.branch,
                                              "extra-two-text-parts-overflow", 600)
    branch, choices = _branch(runner, headers, runner.branch)
    runner.branch = branch
    submitted = {"role": "user", "content": parts}
    assistant = _assistant(response)
    runner.history.extend([submitted, assistant])
    compact_id = {k.lower(): v for k, v in headers.items()}.get("x-llama-compaction-id")
    if not compact_id:
        raise RuntimeError("two text parts did not trigger recorded compaction")
    status = runner.compaction(compact_id, branch)
    if not status or status.get("receipt", {}).get("status") != "completed":
        raise RuntimeError("two text-part compaction receipt is not completed")

    recall = []
    for marker, value, caveat, _text, tokens in docs:
        hit = runner.search_get(branch, marker, [marker, value, caveat])
        if not hit["pass"]:
            raise RuntimeError(f"oversized text-part archive recall failed: {hit}")
        recall.append({"marker": marker, "tokens": tokens, "source_id": hit["source_id"]})
    # Query only opaque markers in later steps; exact values and caveats stay in
    # the original text parts and are never copied into a follow-up prompt.
    return {"pass": True, "ctx_tokens": ctx, "setup_tokens": setup_tokens,
            "combined_document_tokens": sum(x[4] for x in docs), "rendered_prompt_tokens": combined_tokens,"physical_context_overflow":combined_tokens>ctx,"reserved_budget_overflow":combined_tokens+32768>ctx,
            "elapsed_seconds": elapsed, "branch": branch, "branch_choices": choices,
            "compaction_id": compact_id, "compaction_status": status, "recalls": recall,
            "response_usage": response.get("usage", {})}


def _owned_archive_tools(runner, branch):
    marker, value, caveat = ("PHASE4_EXTRA_PART_A_20261212", "672904", "exclude provisional rows")
    api_hit = runner.search_get(branch, marker, [marker, value, caveat])
    if not api_hit["pass"]:
        raise RuntimeError(f"archive API search/get gate failed: {api_hit}")
    search = _probe_tool(runner, branch, "archive_search", {"query": marker, "limit": 1},
                         f"Use archive_search for exact marker {marker}; report its source ID and numeric value.",
                         "extra-owned-archive-search", (api_hit["source_id"], value))
    runner.branch = search["branch"]
    get = _probe_tool(runner, runner.branch, "archive_get",
                      {"source_id": api_hit["source_id"], "text_offset": 0, "max_bytes": 12000},
                      f"Use archive_get for source ID {api_hit['source_id']}; report its exact marker, value, and caveat.",
                      "extra-owned-archive-get", (marker, value, caveat))
    runner.branch = get["branch"]
    return {"pass": True, "source_id": api_hit["source_id"], "api": api_hit,
            "archive_search": search, "archive_get": get}


def run_extras(runner):
    """Run bounded extra gates against the already-started owner server."""
    if not getattr(runner, "proc", None) or runner.proc.poll() is not None:
        raise RuntimeError("run_extras requires the owner's running server")
    result = {"schema": 1, "gates": {}, "starting_branch": runner.branch}

    # Both edits start from the same explicit parent branch, so their archive
    # visibility can be checked independently.
    if not hasattr(runner, "branch_isolation"):
        raise RuntimeError("base runner has no branch_isolation gate")
    runner.stage="extra-branch-isolation"
    result["gates"]["branch_edit_isolation"] = runner.branch_isolation()
    if not result["gates"]["branch_edit_isolation"].get("pass"):
        raise RuntimeError("branch edit isolation did not pass")

    runner.stage="extra-compaction-comparison"
    result["gates"]["layered_vs_rewrite"] = _branch_comparison(runner, runner.branch)
    runner.stage="extra-two-document-parts"
    result["gates"]["two_text_parts_overflow"] = _overflow_documents(runner)
    runner.stage="extra-model-owned-retrieval"
    result["gates"]["archive_owned_search_get"] = _owned_archive_tools(runner, runner.branch)

    runner.stage="extra-stop-output"
    stopped = runner.stopped_stream()
    sse_path = pathlib.Path(stopped["trace_path"])
    if not sse_path.exists():
        raise RuntimeError("stopped stream raw trace was not written")
    sse = sse_path.read_bytes()
    stop_marker = "PHASE4_STOPPED_STREAM_20261212"
    if stopped.get("marker_seen") is not True or b"[DONE]" in sse:
        raise RuntimeError("stopped stream did not preserve visible partial bytes without a terminal")
    runner.branch=stopped["branch"]
    partial = runner.search_get(stopped["branch"], stop_marker, [stop_marker],role="assistant")
    if not partial["pass"]:
        raise RuntimeError(f"stopped visible partial is not archived: {partial}")
    result["gates"]["stopped_partial"] = {"pass": True, "branch": stopped["branch"],
        "response_sha256": hashlib.sha256(sse).hexdigest(), "archive_get": partial}
    runner.branch = stopped["branch"]

    facts = getattr(runner, "facts", None)
    if not facts:
        raise RuntimeError("runner facts unavailable for post-restart verification")
    query_markers = [x[0] for x in facts] + ["PHASE4_EXTRA_PART_A_20261212", "PHASE4_EXTRA_PART_B_20261212", stop_marker]
    runner.stage="extra-final-restart-recall"
    runner.stop()
    launch = runner.launch()
    recalls = [runner.search_get(runner.branch, marker, [marker]) for marker in query_markers]
    if not all(item["pass"] for item in recalls):
        raise RuntimeError(f"post-restart exact archive recall failed: {recalls}")
    result["gates"]["post_restart_recall"] = {"pass": True,
        "launch_pid": launch.get("pid"), "queries": query_markers,
        "results": [{"pass": x["pass"], "source_id": x.get("source_id")} for x in recalls]}
    runner.stage="extra-model-recall-after-restart"
    markers=", ".join(x[0] for x in facts)+", PHASE4_EXTRA_PART_A_20261212, PHASE4_EXTRA_PART_B_20261212"
    query={"role":"user","content":"Return only exact stored values and caveats for these markers: "+markers+". Use archived evidence if needed."}
    answer,headers,elapsed=runner.post("/v1/chat/completions",runner.body(runner.history+[query]),runner.branch,"extra-model-recall-after-restart",600)
    content=_assistant(answer).get("content") or ""
    checks=[all(v in content for v in (marker,value,caveat)) for marker,value,caveat in facts]
    checks.extend([all(v in content for v in pair) for pair in [("672904","exclude provisional rows"),("318557","exclude reversed entries")]])
    usage=answer.get("usage",{});cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens",0)
    if not all(checks) or cached<=0:raise RuntimeError("post-restart model recall or SSD cached-prefix evidence failed")
    result["gates"]["post_restart_model_recall"]={"pass":True,"cached_tokens":cached,"seconds":elapsed,"usage":usage,"content_sha256":hashlib.sha256(content.encode()).hexdigest()}
    result["pass"] = True
    return result
