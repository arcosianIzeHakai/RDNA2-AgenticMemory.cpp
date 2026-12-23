#!/usr/bin/env python3
"""Run an approved two-arm experiment on dedicated loopback workers.

The operator configures the two workers and pins their exact effective
settings in the plan. Test only one allowed knob at a time. No setting is
applied by this program, and it never updates a preset. Recordings require
the golden trace capture contract, including actual emitted token IDs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

from capture_golden_trace import capture, loopback_client
from golden_trace_gate import (
    MINIMUM_RELEASE_CASES, compare, digest, fields, input_digest, is_sha256, read, require, validate,
)

KNOBS = {"draft_n_max", "n_ubatch", "retrieval_depth"}


def validate_experiment(reference, plan):
    cases = validate(reference)
    fields(plan, ("schema", "reference_sha256", "knob", "allowed", "baseline_settings",
                  "candidate_settings", "seed", "minimum_gain_percent"))
    require(type(plan["schema"]) is int and plan["schema"] == 1)
    require(is_sha256(plan["reference_sha256"]))
    knob, allowed = plan["knob"], plan["allowed"]
    baseline, candidate = plan["baseline_settings"], plan["candidate_settings"]
    gain = plan["minimum_gain_percent"]
    require(knob in KNOBS and isinstance(allowed, list))
    require(all(type(value) is int and value > 0 for value in allowed))
    require(isinstance(baseline, dict) and isinstance(candidate, dict))
    require(baseline.keys() == candidate.keys() and knob in baseline)
    require(digest(reference["settings"]) == digest(baseline))
    require({key for key in baseline if digest(baseline[key]) != digest(candidate[key])} == {knob})
    require(all(type(settings[knob]) is int and settings[knob] in allowed for settings in (baseline, candidate)))
    require(type(plan["seed"]) is int and type(gain) in (int, float) and 0 < gain < 100)
    require(len(cases) >= MINIMUM_RELEASE_CASES)
    verified_inputs = [{"id": ident, "inputs_sha256": input_digest(case["turns"])}
                       for ident, case in cases.items()]
    require(len({item["inputs_sha256"] for item in verified_inputs}) == len(cases))
    return cases


def run_experiment(reference, plan, clients, clock=time.perf_counter, turn_clients=None,
                   session_namespace=None):
    # Factories yield (invoke, verified_seed_sha256) from private cold workers.
    if turn_clients is not None:
        require(set(turn_clients) == {"baseline", "candidate"})
    if session_namespace is not None:
        require(turn_clients is not None and is_sha256(session_namespace))
    cases = validate_experiment(reference, plan)
    knob, baseline, candidate = plan["knob"], plan["baseline_settings"], plan["candidate_settings"]
    gain = plan["minimum_gain_percent"]
    reports = []

    # Each session pair uses a fresh conversation per arm. Balance which arm
    # runs first to reduce bias from startup, temperature, and shared prefixes.
    schedule = sorted(cases)
    random.Random(plan["seed"]).shuffle(schedule)
    build = reference["provenance"]["build_sha256"]
    for index, ident in enumerate(schedule):
        first, second = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        single = {**reference, "cases": [cases[ident]]}
        durations = {}
        quality = {}
        receipt = {}
        for name in (first, second):
            settings = plan[f"{name}_settings"]
            wall = 0.0
            rendered = []
            cache_counts = []
            seed_hashes = []
            receipt[name] = {"rendered_turns": rendered, "cached_tokens": cache_counts,
                             "preturn_seed_sha256": seed_hashes}

            def measured(body, session):
                nonlocal wall
                if turn_clients is None:
                    started = clock()
                    response = clients[name](body, session)
                    elapsed = clock() - started
                else:
                    with turn_clients[name](ident, len(cache_counts)) as (invoke, seed_hash):
                        require(is_sha256(seed_hash))
                        seed_hashes.append(seed_hash)
                        # Startup and immutable archive copying are excluded
                        # from model request timing in both arms.
                        started = clock()
                        response = invoke(body, session)
                        elapsed = clock() - started
                require(elapsed > 0)
                wall += elapsed
                usage = response["usage"]
                cached = usage["prompt_tokens_details"]["cached_tokens"]
                total = usage["prompt_tokens"]
                require(type(cached) is int and type(total) is int and 0 <= cached <= total)
                cache_counts.append(cached)
                return response

            try:
                namespace = (session_namespace or digest(["immutable-preturn-v1", plan["reference_sha256"]])
                             if turn_clients is not None else None)
                captured = capture({**single, "settings": settings}, build, measured, rendered,
                                   session_namespace=namespace)
            except (ValueError, TypeError, IndexError, KeyError, AttributeError, OSError):
                quality[name] = False
                receipt[name]["capture_failed"] = True
                continue
            durations[name] = wall
            # Compare generated behavior against the same gold outcome in each
            # arm. Only the approved performance setting is allowed to differ.
            arm_reference = {**single, "settings": settings}
            approval = {"schema": 1, "model_sha256": reference["provenance"]["model_sha256"],
                        "settings_sha256": digest(settings), "cases": [
                            {"id": ident, "inputs_sha256": input_digest(cases[ident]["turns"])}]}
            quality[name] = compare(arm_reference, captured, approval, minimum=1)["passed"]

        baseline_receipt, candidate_receipt = receipt["baseline"], receipt["candidate"]
        capture_complete = all(not entry.get("capture_failed") for entry in receipt.values())
        same_render = (capture_complete and
                       [turn["rendered_prompt_sha256"] for turn in baseline_receipt["rendered_turns"]] ==
                       [turn["rendered_prompt_sha256"] for turn in candidate_receipt["rendered_turns"]])
        same_cache_work = same_render and baseline_receipt["cached_tokens"] == candidate_receipt["cached_tokens"]
        same_seed = (capture_complete and
                     baseline_receipt["preturn_seed_sha256"] == candidate_receipt["preturn_seed_sha256"])
        same_requests = (capture_complete and
                         [turn["request_sha256"] for turn in baseline_receipt["rendered_turns"]] ==
                         [turn["request_sha256"] for turn in candidate_receipt["rendered_turns"]])
        cold_work = same_cache_work and all(count == 0 for count in baseline_receipt["cached_tokens"])
        # Retrieval can intentionally change the prompt. Compute-only tuning
        # must not earn a win from a different prompt or amount of cache reuse.
        eligible = all(quality.values()) and (knob == "retrieval_depth" or same_cache_work)
        if turn_clients is not None:
            eligible = eligible and same_seed and same_requests and cold_work
        reduction = (1.0 - durations["candidate"] / durations["baseline"]) * 100.0 if eligible else None
        reports.append({"id": ident, "first_arm": first, "exact_trace": quality,
                        "same_rendered_prompts": same_render, "same_cache_work": same_cache_work,
                        "same_preturn_seed": same_seed, "same_requests": same_requests,
                        "equal_cold_work": cold_work,
                        "receipts": receipt,
                        "wall_ms": {key: value * 1000 for key, value in durations.items()},
                        "latency_reduction_percent": reduction})

    reductions = [row["latency_reduction_percent"] for row in reports
                  if row["latency_reduction_percent"] is not None]
    complete = len(reductions) == len(cases)
    median = statistics.median(reductions) if complete else None
    order_medians = {
        arm: statistics.median(row["latency_reduction_percent"] for row in reports if row["first_arm"] == arm)
        for arm in ("baseline", "candidate")
    } if complete else {}
    passed = complete and all(value >= gain for value in order_medians.values())
    return {"passed": passed, "selected": "candidate" if passed else None,
            "immutable_preturn": turn_clients is not None,
            "build_sha256": build, "knob": knob, "baseline": baseline[knob], "candidate": candidate[knob],
            "quality_pairs": sum(all(row["exact_trace"].values()) for row in reports),
            "eligible_pairs": len(reductions), "median_latency_reduction_percent": median,
            "order_medians": order_medians, "cases": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--baseline-url", required=True)
    parser.add_argument("--candidate-url", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(args.baseline_url != args.candidate_url and not args.report.exists())
        plan_bytes = args.plan.read_bytes()
        require(hashlib.sha256(plan_bytes).hexdigest() == args.plan_sha256.lower())
        plan = read(plan_bytes)
        reference_bytes = args.reference.read_bytes()
        require(hashlib.sha256(reference_bytes).hexdigest() == plan["reference_sha256"])
        report = run_experiment(read(reference_bytes), plan, {
            "baseline": loopback_client(args.baseline_url), "candidate": loopback_client(args.candidate_url),
        })
        report["plan_sha256"] = args.plan_sha256.lower()
        with args.report.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, allow_nan=False, sort_keys=True, indent=2)
            out.write("\n")
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        print("experiment_failed: invalid plan, fixture, endpoints, or report path", file=sys.stderr)
        return 2
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
