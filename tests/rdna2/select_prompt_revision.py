#!/usr/bin/env python3
"""Qualify one reviewed system-prompt revision on a pinned golden corpus.

Use golden_trace_gate capture format. Both arms must use the same build, model,
preset, settings, and non-system inputs. Each case begins with one system turn.
The manifest pins the two system texts separately, prescribes explicit exact
outcomes, and reserves independent development and holdout cases. A pass
qualifies the candidate for review. This command never applies it.
"""
import sys

from golden_trace_gate import (
    MINIMUM_RELEASE_CASES, digest, fields, is_case_id, is_sha256, require,
    run_comparison_cli, validate,
)

MINIMUM_SPLIT_CASES = MINIMUM_RELEASE_CASES // 2
SPLITS = ("development", "holdout")


def fixture_inputs(turns):
    return [turn for turn in turns if turn["role"] in ("user", "tool")]


def outcomes(turns):
    return {
        "answer_sha256": digest(turns[-1]["text"]),
        "tool_calls_sha256": digest([
            turn["tool_calls"] for turn in turns if turn["role"] == "assistant"
        ]),
    }


def compare(base, candidate, manifest):
    fields(manifest, ("schema", "model_sha256", "build_sha256", "settings_sha256",
                      "baseline_prompt_sha256", "candidate_prompt_sha256", "cases"))
    require(type(manifest["schema"]) is int and manifest["schema"] == 1)
    for key in ("model_sha256", "build_sha256", "settings_sha256",
                "baseline_prompt_sha256", "candidate_prompt_sha256"):
        require(is_sha256(manifest[key]))
    require(manifest["baseline_prompt_sha256"] != manifest["candidate_prompt_sha256"])
    require(isinstance(manifest["cases"], list))
    expected = {}
    for entry in manifest["cases"]:
        fields(entry, ("id", "split", "inputs_sha256", "answer_sha256", "tool_calls_sha256"))
        require(is_case_id(entry["id"]) and entry["id"] not in expected and entry["split"] in SPLITS)
        for key in ("inputs_sha256", "answer_sha256", "tool_calls_sha256"):
            require(is_sha256(entry[key]))
        expected[entry["id"]] = entry

    a, b = validate(base), validate(candidate)
    errors = []
    if set(a) != set(expected) or set(b) != set(expected):
        errors.append("case_coverage")
    if any(digest(arm["settings"]) != manifest["settings_sha256"] for arm in (base, candidate)):
        errors.append("settings")
    if base["provenance"] != candidate["provenance"] or any(
        arm["provenance"][key] != manifest[key]
        for arm in (base, candidate) for key in ("model_sha256", "build_sha256")
    ):
        errors.append("provenance")

    splits = {split: {"cases": 0, "baseline_pass": 0, "candidate_pass": 0,
                      "improved": 0, "regressed": 0} for split in SPLITS}
    results = []
    task_digests = set()
    for ident in sorted(expected.keys() & a.keys() & b.keys()):
        entry = expected[ident]
        xt, yt = a[ident]["turns"], b[ident]["turns"]
        inputs = fixture_inputs(xt)
        task = digest([turn for turn in inputs if turn["role"] == "user"])
        failures = []
        if task in task_digests:
            failures.append("duplicate_user_inputs")
        task_digests.add(task)
        if inputs != fixture_inputs(yt) or digest(inputs) != entry["inputs_sha256"]:
            failures.append("unapproved_inputs")
        for label, turns in (("baseline", xt), ("candidate", yt)):
            if (turns[0]["role"] != "system"
                    or any(t["role"] == "system" for t in turns[1:])
                    or digest(turns[0]["text"]) != manifest[f"{label}_prompt_sha256"]):
                failures.append(f"{label}_prompt")

        before = {key for key, value in outcomes(xt).items() if value != entry[key]}
        after = {key for key, value in outcomes(yt).items() if value != entry[key]}
        stats = splits[entry["split"]]
        stats["cases"] += 1
        stats["baseline_pass"] += not before
        stats["candidate_pass"] += not after
        stats["improved"] += bool(before) and not after
        stats["regressed"] += bool(after - before)
        if after - before:
            failures.append("new_outcome_failure")
        results.append({"id": ident, "split": entry["split"], "errors": failures,
                        "baseline_failed_checks": sorted(before),
                        "candidate_failed_checks": sorted(after)})

    for split, stats in splits.items():
        if stats["cases"] < MINIMUM_SPLIT_CASES:
            errors.append(f"{split}_insufficient_cases")
        if stats["improved"] == 0:
            errors.append(f"{split}_no_improvement")
    return {"passed": not errors and not any(result["errors"] for result in results),
            "qualification_scope": "pinned exact outcomes on development and holdout; capture/runtime/cache provenance unqualified",
            "promotion_qualified": False,
            "promotion_blockers": ["runtime_and_cache_qualification_missing"],
            "errors": errors, "splits": splits, "cases": results,
            "build_sha256": manifest["build_sha256"],
            "candidate_prompt_sha256": manifest["candidate_prompt_sha256"]}


if __name__ == "__main__":
    sys.exit(run_comparison_cli(compare, __doc__))
