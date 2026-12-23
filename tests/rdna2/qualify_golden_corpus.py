#!/usr/bin/env python3
"""Create and replay an isolated synthetic 24-case corpus. Never a release approval."""
import argparse
import difflib
import json
from pathlib import Path
import sys

from capture_golden_trace import capture
from golden_trace_gate import compare, digest, input_digest, require
from golden_source_identity import compare_identity, snapshot
from qualify_golden_recorder import file_hash, tokenizer_hash, write
from qualify_golden_tool_recorder import MODEL_SHA256
from qualify_setting_experiment import archive_seed_hash, worker

TEXT_TASKS = (
    "Add 8 and 7.", "Subtract 9 from 21.", "Name the next number after 13.",
    "Sort these colors alphabetically: red, blue, green.",
    "Reverse the word planet.", "Give the plural of lantern.",
    "Name the opposite of narrow.", "Convert 3 hours to minutes.",
    "How many sides does a hexagon have?", "Name the capital of France.",
    "Translate hello into Spanish.", "Spell the number 12 in English.",
    "Identify the noun in: birds sing.", "Which is larger, 4 or 11?",
    "List the first three weekdays starting Monday.",
    "Summarize in two words: rain fell.", "Give the antonym of calm.",
    "Count the letters in maple.", "Name a primary color.",
    "Complete the sequence: 2, 4, 6.",
)


def prompt_difference(a, b, left_sources=None, right_sources=None):
    # Keep prompt contents in memory. Report only structural diagnostics.
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    changes = [(i, j, k, l) for tag, i, j, k, l in
               difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal"]
    return {"equal": a == b, "lengths": [len(a), len(b)], "common_prefix": first,
            "changed_spans": [[j-i, l-k] for i, j, k, l in changes[:12]],
            "source_identity_diagnostic": compare_identity(a, b, left_sources, right_sources)}


def receipt_comparison(left, right, expected):
    """Require complete ordered raw receipts; zip alone hides missing turns."""
    keys = ("case_id", "turn_index", "request_sha256", "rendered_prompt_sha256",
            "generated_tokens_sha256", "generated_token_count", "prompt_token_count",
            "cached_token_count")
    complete = all(all(key in receipt for key in keys) for receipts in (left, right) for receipt in receipts)
    identities = [[(r["case_id"], r["turn_index"]) for r in receipts] for receipts in (left, right)]
    coverage = (bool(expected) and identities[0] == identities[1] == expected
                and len(set(identities[0])) == len(left))
    mismatches = {key: sum(a.get(key) != b.get(key) for a, b in zip(left, right)) for key in keys[2:]}
    return {"complete": complete, "coverage": coverage, "mismatches": mismatches,
            "passed": complete and coverage and not any(mismatches.values())}
TOOL_CONTEXTS = ("", " This is a color exercise.", " Keep the answer brief.",
                 " Use the recorded value only.")
# The runtime reserves at least 32768 output tokens before history compaction.
# A tiny fixture context forces even short histories through archive summaries,
# whose source identifiers are deliberately unique to each independent worker.
CORPUS_CONTEXT = 65536


def make_fixture(model_hash, build, tokenizer, template):
    settings = {
        "tokenizer_sha256": tokenizer, "template_sha256": template,
        "context": CORPUS_CONTEXT, "fixture_context_metadata_override": CORPUS_CONTEXT,
        "kv_k": "q8_0", "kv_v": "q8_0", "flash_attention": True,
        "n_gpu_layers": 0, "n_batch": 128, "n_ubatch": 64, "n_parallel": 1, "n_threads": 2,
        "allowed_finish_reasons": ["stop", "tool_calls", "length"],
        "request": {"model": "fixture", "temperature": 0, "max_tokens": 32, "seed": 42,
                    "tools": [{"type": "function", "function": {
                        "name": "fixture_lookup", "description": "Look up a synthetic color.",
                        "parameters": {"type": "object", "properties": {
                            "key": {"type": "string", "enum": ["alpha"]}},
                            "required": ["key"], "additionalProperties": False}}}]},
    }
    placeholder = {"role": "assistant", "text": "Placeholder", "tool_calls": [], "token_ids": [1]}
    cases = []
    for i, context in enumerate(TOOL_CONTEXTS):
        cases.append({"id": f"tool-{i:02}", "turns": [
            {"role": "user", "text": "Call fixture_lookup with key alpha once. Report the result." + context},
            {"role": "assistant", "text": "", "tool_calls": [
                {"name": "fixture_lookup", "arguments": {"key": "alpha"}}], "token_ids": [1]},
            {"role": "tool", "text": "alpha is blue.", "call_index": 0}, placeholder,
            {"role": "user", "text": "Reply OK."}, placeholder]})
    for i, task in enumerate(TEXT_TASKS):
        cases.append({"id": f"text-{i:02}", "turns": [
            {"role": "user", "text": task + " Answer directly without tools."}, placeholder,
            {"role": "user", "text": "Reply OK."}, placeholder]})
    return {"schema": 1, "settings": settings, "provenance": {
        "build_sha256": build, "model_sha256": model_hash, "preset": "isolated-synthetic-q8"},
        "cases": cases}


def run(server, model, out, smoke, immutable_preturn=False):
    server, model, out = server.resolve(), model.resolve(), out.resolve()
    require(server.is_file() and model.is_file() and not out.exists())
    require(file_hash(model) == MODEL_SHA256)
    out.mkdir(parents=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
    from gguf import GGUFReader
    reader = GGUFReader(model)
    template = out / "native-template.jinja"
    template.write_bytes(reader.fields["tokenizer.chat_template"].contents().encode("utf-8"))
    build = file_hash(server)
    fixture = make_fixture(MODEL_SHA256, build, tokenizer_hash(model), file_hash(template))
    require(len(fixture["cases"]) == 24)
    if smoke:
        fixture["cases"] = [fixture["cases"][0], fixture["cases"][len(TOOL_CONTEXTS)]]
    namespace = digest({"fixture": "native-synthetic-v1", "model": MODEL_SHA256})
    results, receipt_sets, prompts, seeds, seed_hashes = {}, {}, {}, {}, {}
    source_snapshots = {}
    def attest(client):
        actual = client.worker_settings
        expected = {"n_ctx": CORPUS_CONTEXT, "n_ctx_slot": actual["n_ctx_slot"], "n_batch": 128,
                    "n_ubatch": 64, "n_seq_max": 1, "n_threads": 2, "flash_attention": True,
                    "kv_k": "q8_0", "kv_v": "q8_0", "kv_device": "CPU"}
        require(digest(actual) == digest(expected))
        require(fixture["settings"].get("slot_context", actual["n_ctx_slot"]) == actual["n_ctx_slot"])
        fixture["settings"]["slot_context"] = actual["n_ctx_slot"]
    for arm in ("reference", "replay"):
        captured_cases, receipts = [], []
        prompts[arm] = []
        source_snapshots[arm] = {}
        (out / arm).mkdir()
        for case in fixture["cases"]:
            if immutable_preturn:
                # Each arm receives the same closed reference archive before
                # this exact turn. Current outputs retain separate branches.
                # No source IDs or prompt contents are rewritten.
                case_dir = out / arm / case["id"]
                case_dir.mkdir()
                if arm == "reference":
                    seeds[case["id"]] = []
                turn_number = 0
                def seeded(body, session):
                    nonlocal turn_number
                    directory = case_dir / str(turn_number)
                    if arm == "reference":
                        seed = None if turn_number == 0 else case_dir / str(turn_number - 1) / "archive"
                        seeds[case["id"]].append(seed)
                    else:
                        seed = seeds[case["id"]][turn_number]
                    if seed is not None:
                        current_hash = archive_seed_hash(seed)
                        require(seed_hashes.get(str(seed), current_hash) == current_hash)
                        seed_hashes[str(seed)] = current_hash
                    with worker(server, model, template, directory, 64,
                                context=CORPUS_CONTEXT, archive_seed=seed, record_settings=True) as client:
                        attest(client)
                        response = client(body, session)
                    prompts[arm].append(response["__verbose"]["prompt"])
                    turn_number += 1
                    return response
                captured = capture({**fixture, "cases": [case]}, build, seeded, receipts,
                                   session_namespace=namespace)
                captured_cases.extend(captured["cases"])
                continue
            # Each case gets a fresh private archive and cache root. Prior
            # cases must not become retrieval evidence in a later case.
            with worker(server, model, template, out / arm / case["id"], 64,
                        context=CORPUS_CONTEXT, record_settings=True) as client:
                attest(client)
                def observed(body, session):
                    response = client(body, session)
                    prompts[arm].append(response["__verbose"]["prompt"])
                    return response
                try:
                    captured = capture({**fixture, "cases": [case]}, build, observed, receipts,
                                       session_namespace=namespace)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    write(out / "failure.json", {"arm": arm, "case_id": case["id"],
                                                  "error_type": type(exc).__name__})
                    raise
                captured_cases.extend(captured["cases"])
            source_snapshots[arm][case["id"]] = snapshot(
                out / arm / case["id"] / "archive", out / "source-provenance" / arm / case["id"])
        results[arm] = {**fixture, "cases": captured_cases}
        receipt_sets[arm] = receipts
        write(out / (arm + "-capture.json"), results[arm])
        write(out / (arm + "-receipts.json"), receipts)
    require(all(archive_seed_hash(Path(path)) == expected for path, expected in seed_hashes.items()))
    write(out / "fixture.json", fixture)
    manifest = {"schema": 1, "model_sha256": MODEL_SHA256,
                "settings_sha256": digest(fixture["settings"]), "cases": [
                    {"id": c["id"], "inputs_sha256": input_digest(c["turns"])}
                    for c in fixture["cases"]]}
    write(out / "synthetic-manifest.json", manifest)
    report = compare(results["reference"], results["replay"], manifest,
                     minimum=len(fixture["cases"]))
    pairs = list(zip(receipt_sets["reference"], receipt_sets["replay"]))
    prompt_mismatches = sum(a["rendered_prompt_sha256"] != b["rendered_prompt_sha256"]
                            for a, b in pairs)
    token_mismatches = sum(a["generated_tokens_sha256"] != b["generated_tokens_sha256"]
                           for a, b in pairs)
    request_mismatches = sum(a["request_sha256"] != b["request_sha256"] for a, b in pairs)
    expected = [(case["id"], i) for case in results["reference"]["cases"]
                for i, turn in enumerate(case["turns"]) if turn["role"] == "assistant"]
    raw_receipts = receipt_comparison(receipt_sets["reference"], receipt_sets["replay"], expected)
    write(out / "prompt-diagnostics.json", [
        {"case_id": receipt["case_id"], "turn_index": receipt["turn_index"],
         **prompt_difference(a, b, source_snapshots["reference"].get(receipt["case_id"]),
                             source_snapshots["replay"].get(receipt["case_id"]))} for receipt, a, b in
        zip(receipt_sets["reference"], prompts["reference"], prompts["replay"])])
    summary = {"scope": "synthetic isolated CPU Q8 fixture only",
               "cases": len(fixture["cases"]), "receipt_pairs": len(pairs),
               "rendered_prompt_mismatches": prompt_mismatches,
               "token_receipt_mismatches": token_mismatches,
               "request_mismatches": request_mismatches,
               "immutable_preturn": immutable_preturn,
               "session_namespace": namespace,
               "immutable_seed_hashes": seed_hashes,
               "exact_trace_pass": report["passed"],
               "raw_receipt_comparison": raw_receipts,
               "passed": report["passed"] and raw_receipts["passed"],
               "build_sha256": build, "model_sha256": MODEL_SHA256}
    write(out / "comparison.json", report)
    write(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Run one tool and one text case")
    parser.add_argument("--immutable-preturn", action="store_true",
                        help="Cold per-turn workers seeded from identical closed reference archives")
    args = parser.parse_args()
    try:
        result = run(args.server, args.model, args.output, args.smoke, args.immutable_preturn)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        print(json.dumps({"passed": False, "error_type": type(exc).__name__}))
        raise SystemExit(1)
    print(json.dumps(result))
    raise SystemExit(0 if result["passed"] else 1)
