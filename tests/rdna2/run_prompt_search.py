#!/usr/bin/env python3
"""Select a reviewed prompt on development traces, then qualify one holdout.

Runs against an isolated, operator-verified loopback worker. The pinned
manifest lists the candidate prompt hashes and the exact expected outcomes.
The original prompt and installed configuration are never overwritten.
"""
import argparse
import json
from pathlib import Path
import sys

from capture_golden_trace import capture, loopback_client
from generate_prompt_candidate import pinned, prepare, replace_prompt
from golden_trace_gate import digest, fields, is_sha256, read, require, validate
from select_prompt_revision import compare


def subset(document, case_ids):
    return {**document, "cases": [case for case in document["cases"] if case["id"] in case_ids]}


def search(baseline, manifest, prompts, invoke):
    fields(manifest, ("schema", "model_sha256", "build_sha256", "settings_sha256",
                      "baseline_prompt_sha256", "candidate_prompt_sha256s", "cases"))
    require(type(manifest["schema"]) is int and manifest["schema"] == 1)
    approved = manifest["candidate_prompt_sha256s"]
    require(isinstance(approved, list) and bool(approved))
    require(all(is_sha256(value) for value in approved) and len(set(approved)) == len(approved))
    require(isinstance(prompts, list) and len(prompts) == len(approved))
    require(all(isinstance(prompt, str) and bool(prompt.strip()) for prompt in prompts))
    by_hash = {digest(prompt): prompt for prompt in prompts}
    require(set(approved) == set(by_hash))
    validate(baseline)

    # Validate the full split, fixture identities and prompt set before any
    # sampling. The search loop uses only the development cases.
    plans = {}
    common_manifest = {key: value for key, value in manifest.items()
                       if key != "candidate_prompt_sha256s"}
    for key in approved:
        item = {**common_manifest, "candidate_prompt_sha256": key}
        prepare(baseline, item, by_hash[key])
        plans[key] = item

    dev_ids = {case["id"] for case in manifest["cases"] if case["split"] == "development"}
    holdout_ids = {case["id"] for case in manifest["cases"] if case["split"] == "holdout"}
    base_dev = subset(baseline, dev_ids)
    candidates = []
    winner = None
    winner_capture = None
    allowed_missing = {"holdout_insufficient_cases", "holdout_no_improvement"}
    for key in sorted(plans):
        item = plans[key]
        try:
            generated = capture(replace_prompt(base_dev, by_hash[key]), item["build_sha256"], invoke)
            checked = compare(base_dev, generated, subset(item, dev_ids))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
            candidates.append({"prompt_sha256": key, "eligible": False, "error": "capture_or_fixture_invalid"})
            continue
        stats = checked["splits"]["development"]
        eligible = not (set(checked["errors"]) - allowed_missing) and all(
            not row["errors"] for row in checked["cases"]
        )
        candidates.append({"prompt_sha256": key, "eligible": eligible,
                           "development": stats, "errors": sorted(set(checked["errors"]) - allowed_missing)})
        if eligible:
            rank = (-stats["improved"], key)
            if winner is None or rank < winner:
                winner = rank
                winner_capture = generated

    report = {"schema": 1, "development": candidates, "selected_prompt_sha256": None,
              "qualification_scope": "development selection and one holdout; capture/runtime/cache provenance unqualified",
              "promotion_qualified": False,
              "promotion_blockers": ["runtime_and_cache_qualification_missing"],
              "holdout_evaluations": 0, "qualification": None, "passed": False}
    if winner is None:
        return report
    key = winner[1]
    report["selected_prompt_sha256"] = key
    report["holdout_evaluations"] = 1
    item = plans[key]
    try:
        holdout = capture(replace_prompt(subset(baseline, holdout_ids), by_hash[key]),
                          item["build_sha256"], invoke)
        combined = {**winner_capture, "cases": winner_capture["cases"] + holdout["cases"]}
        report["qualification"] = compare(baseline, combined, item)
        report["passed"] = report["qualification"]["passed"]
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
        report["qualification"] = {"passed": False, "errors": ["holdout_capture_or_fixture_invalid"]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--prompt", type=Path, required=True, action="append")
    parser.add_argument("--url", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        baseline = read(pinned(args.baseline, args.baseline_sha256))
        manifest = read(pinned(args.manifest, args.manifest_sha256))
        prompts = [path.read_bytes().decode("utf-8") for path in args.prompt]
        require(not args.report.exists())
        report = search(baseline, manifest, prompts, loopback_client(args.url))
        report["manifest_sha256"] = args.manifest_sha256
        report["baseline_sha256"] = args.baseline_sha256
        with args.report.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError):
        print("prompt_search_failed", file=sys.stderr)
        return 2
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
