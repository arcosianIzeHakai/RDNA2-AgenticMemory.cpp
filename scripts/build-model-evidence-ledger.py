#!/usr/bin/env python3
"""Build the versioned model evidence ledger from preserved source records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "benchmarks" / "model-inventory"
SOURCE_CSV = INVENTORY / "sources" / "local-model-explorer-candidates-2026-12-05.csv"
ARTIFACTS = INVENTORY / "local-model-artifacts-v1.json"
Q8_SUMMARY = INVENTORY / "q8-sweep-session-summary-v1.json"
RUNTIME_SNAPSHOT = INVENTORY / "live-runtime-snapshot-v1.json"
MOE_RESEARCH = INVENTORY / "moe-candidate-qualification-v1.json"
Q8_PROBES = INVENTORY / "q8-kv-load-probes-v1.json"
SAMPLING_GUIDANCE = INVENTORY / "sampling-guidance-candidates-v1.json"
OUTPUT = INVENTORY / "evidence-ledger-v1.json"
BENCH = ROOT / "benchmarks" / "rx6800xt"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def to_number(value: str | None) -> int | float | None:
    if value is None or not value.strip():
        return None
    number = float(value)
    return int(number) if number.is_integer() else number


def file_record(relative: str, purpose: str) -> dict[str, Any]:
    path = ROOT / relative
    return {
        "path": relative.replace("\\", "/"),
        "purpose": purpose,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def response_record(response: dict[str, Any]) -> dict[str, Any]:
    return {
        "ordinal": response.get("ordinal"),
        "label": response.get("label"),
        "category": response.get("category"),
        "cache_source": response.get("cache_source"),
        "prompt_tokens": response.get("prompt_tokens"),
        "cached_tokens": response.get("cached_tokens"),
        "new_tokens": response.get("new_tokens"),
        "generated_tokens": response.get("generated_tokens"),
        "prefill_tokens_per_second": response.get("prefill_t_s"),
        "decode_tokens_per_second": response.get("decode_t_s"),
        "request_wall_seconds": response.get("wall_seconds"),
        "time_to_first": response.get("client_latency"),
        "resources": response.get("resources"),
    }


def build() -> dict[str, Any]:
    candidate_columns = [
        "Model", "Params", "Tags", "Family", "GGUF Repos", "Downloads", "Score",
        "Quant", "Quant Source", "File Size (GB)", "GPU (GB)", "RAM (GB)", "Fit",
    ]
    with SOURCE_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    if not source_rows or list(source_rows[0]) != candidate_columns:
        raise ValueError("Explorer candidate CSV header is missing or changed")

    candidates = []
    for index, row in enumerate(source_rows, start=1):
        candidates.append({
            "candidate_id": f"explorer-{index:04d}",
            "source_row": index + 1,
            "evidence_class": "explorer_estimate",
            "measured_on_reference_machine": False,
            "values": {key: row.get(key, "") for key in candidate_columns},
        })

    observations = read_json(BENCH / "observations.json")
    achieved = read_json(BENCH / "achieved-results.json")
    rolling_cache = read_json(BENCH / "rolling-cache.json")
    rolling_responses = read_json(BENCH / "rolling-response-ttft.json")
    complex_workload = read_json(BENCH / "complex-workload.json")
    artifacts = read_json(ARTIFACTS)
    q8_summary = read_json(Q8_SUMMARY)
    q8_probes = read_json(Q8_PROBES)
    sampling_guidance = read_json(SAMPLING_GUIDANCE)
    runtime_snapshot = read_json(RUNTIME_SNAPSHOT)
    moe_candidate = read_json(MOE_RESEARCH)

    artifact_by_file = {item["file"]: item for item in artifacts["artifacts"]}
    baseline_by_file = {item["GGUF_filename"]: item for item in observations["models"]}
    achieved_by_label = {item["model"]: item for item in achieved["results"]}
    rolling_cache_by_file = {item["model_id"]: item for item in rolling_cache["rows"]}
    response_by_file = {item["model_id"]: item for item in rolling_responses["cases"]}
    complex_by_file = {item["model_id"]: item for item in complex_workload["cases"]}

    model_evidence = []
    for filename, baseline in baseline_by_file.items():
        artifact = artifact_by_file.get(filename)
        if artifact is None:
            raise ValueError(f"Measured model has no exact local artifact identity: {filename}")
        rolling = rolling_cache_by_file.get(filename)
        responses = response_by_file.get(filename)
        complex_case = complex_by_file.get(filename)
        original = achieved_by_label.get(baseline["label"])
        complex_prompt = (complex_case or {}).get("prompts", [{}])[0]

        model_evidence.append({
            "model_id": baseline["id"],
            "label": baseline["label"],
            "artifact_id": artifact["artifact_id"],
            "local_identity": {
                "file": artifact["file"],
                "bytes": artifact["bytes"],
                "sha256": artifact["sha256"],
                "gguf": artifact["gguf"],
            },
            "historical_baseline_preset": {
                "weight_quant": baseline["original_weight_quantization"],
                "K": baseline["K_cache"],
                "V": baseline["V_cache"],
                "fp16_recent_tail_tokens": baseline["FP16_recent_tail_tokens"],
                "micro_batch": baseline["micro_batch"],
                "temperature": baseline["temperature"],
                "simple_text_and_tools_baseline_passed": baseline["text_and_tools_baseline_passed"],
                "vision_tested_and_passed": baseline["vision_tested_and_passed"],
            },
            "first_cache_creation_probe": original,
            "later_q4_q4_rolling_probe": rolling,
            "rolling_response_sequence": {
                "sequence_passed": (responses or {}).get("passed"),
                "requested_context": (responses or {}).get("context"),
                "response_count": len((responses or {}).get("responses", [])),
                "responses": [response_record(x) for x in (responses or {}).get("responses", [])],
            },
            "complex_workload": {
                "passed": (complex_case or {}).get("passed"),
                "prompt_count_recorded": len((complex_case or {}).get("prompts", [])),
                "requests_in_first_prompt": (complex_prompt.get("metrics") or {}).get("requests"),
                "cached_tokens_sum": (complex_prompt.get("metrics") or {}).get("cached_tokens_sum_across_requests"),
                "new_tokens_sum": (complex_prompt.get("metrics") or {}).get("new_tokens_sum"),
                "generated_tokens_sum": (complex_prompt.get("metrics") or {}).get("generated_tokens_sum"),
                "tool_call_attempts": complex_prompt.get("tool_call_attempts"),
                "distinct_mcp_services": complex_prompt.get("distinct_MCP_services"),
                "accuracy": complex_prompt.get("accuracy"),
                "failure_category": complex_prompt.get("failure_category"),
                "final_answer_available": complex_prompt.get("final_answer_available"),
                "peak_owned_system_ram_gb": (complex_case.get("case_resources") or {}).get("peak_owned_system_RAM_GB") if complex_case else None,
                "observed_peak_dedicated_vram_gb": (complex_prompt.get("resources") or {}).get("observed_peak_dedicated_VRAM_GB"),
            },
            "evidence_class": "historical_local_measurement",
            "evidence_refs": [
                "benchmarks/rx6800xt/observations.json",
                "benchmarks/rx6800xt/achieved-results.json",
                "benchmarks/rx6800xt/rolling-cache.json",
                "benchmarks/rx6800xt/rolling-response-ttft.json",
                "benchmarks/rx6800xt/complex-workload.json",
            ],
        })

    source_csv_record = file_record(
        "benchmarks/model-inventory/sources/local-model-explorer-candidates-2026-12-05.csv",
        "User-provided Local Model Explorer candidate snapshot",
    )
    q8_probe_files = [
        file_record("benchmarks/model-inventory/q8-kv-load-probes-v1.json", "Controlled exploratory Q8 KV-format probes, exact limits, outcomes, and limitations"),
        file_record("benchmarks/model-inventory/raw/q8-kv-loads-2026-12-05/kvarn8-load-sweep.csv", "Per-model KVarN8 short-load probe results"),
        file_record("benchmarks/model-inventory/raw/q8-kv-loads-2026-12-05/q8_0-load-sweep.csv", "Per-model q8_0 short-load probe results"),
    ]
    for run in q8_probes["runs"]:
        log_record = file_record(run["raw_log"], "Raw server stderr for exploratory Q8 KV probe: " + run["model"])
        if log_record["sha256"] != run["raw_log_sha256"]:
            raise ValueError("Q8 probe log hash changed: " + run["raw_log"])
        q8_probe_files.append(log_record)
    q8_probe_evidence = {
        **q8_probes,
        "evidence_files": q8_probe_files,
    }
    raw_measurements = [
        file_record("benchmarks/model-inventory/local-model-artifacts-v1.json", "Local GGUF and projector hashes with parsed GGUF header metadata"),
        file_record("benchmarks/model-inventory/q8-sweep-session-summary-v1.json", "Reported exploratory q8 load failures; session-summary evidence only"),
        *q8_probe_files,
        file_record("benchmarks/model-inventory/live-runtime-snapshot-v1.json", "Read-only live router catalog, advertised model presets, and runtime process identity"),
        file_record("benchmarks/model-inventory/moe-candidate-qualification-v1.json", "Mellum non-six MoE selection and public/source compatibility evidence; not a local load result"),
        file_record("benchmarks/model-inventory/sampling-guidance-candidates-v1.json", "Primary-source sampler guidance and unqualified per-model coherence candidates"),
        source_csv_record,
        file_record("benchmarks/rx6800xt/observations.json", "Historical environment, original presets, and baseline qualification"),
        file_record("benchmarks/rx6800xt/achieved-results.json", "Accepted cache-phase measurements"),
        file_record("benchmarks/rx6800xt/rolling-cache.json", "Rolling snapshot measurements and resource observations"),
        file_record("benchmarks/rx6800xt/rolling-response-ttft.json", "Five-response TTFT and cache-source records for each of six models"),
        file_record("benchmarks/rx6800xt/complex-workload.json", "Complex workload, recovery attempts, failures, and scoring"),
        file_record("benchmarks/rx6800xt/task-accuracy.json", "Preserved task scoring records"),
        file_record("benchmarks/rx6800xt/cache-phases.csv", "Per-phase cache measurements"),
    ]

    return {
        "schema": "rdna2-model-evidence-ledger/v1",
        "ledger_version": 1,
        "generated_on": "2026-12-05",
        "baseline_repository_revision": "205a6243c",
        "scope": "Phase A inventory for RDNA2-Integration-Plan.md. Candidate estimates, local file identity, historic measurements, session-reported exploratory failures, and live-app status are separate evidence classes.",
        "hardware": observations["hardware"],
        "software": observations["software"],
        "setup": observations["setup"],
        "settings_status": {
            "baseline_requested_context": rolling_cache["context_requested"],
            "baseline_allocated_context": rolling_cache["context_allocated"],
            "cpu_threads": rolling_cache["CPU_threads"],
            "maximum_output_tokens": rolling_cache["maximum_output_tokens"],
            "target_runtime_owned_ram_allowance_decimal_gb": 10,
            "effective_live_ram_allowance_verified": runtime_snapshot["qualification"].get("effective_ram_allowance_decimal_gb") == 10.0,
            "effective_live_ram_allowance_decimal_gb": runtime_snapshot["qualification"].get("effective_ram_allowance_decimal_gb"),
            "note": "The launcher protection state confirms a 10,000,000,000-byte runtime-owned RAM limit. The router advertises model-specific launch profiles, but all model workers were unloaded, so their applied settings and load behavior remain unverified.",
        },
        "source_reconciliation": {
            "explorer_page": "https://huggingface.co/spaces/LocalLLaMA/local-model-explorer",
            "capture_date": "2026-12-05",
            "source_capture_conditions": "The supplied workbook/CSV does not embed the Explorer filter state or hardware/context assumptions. Do not interpret its fit labels as local verification.",
            "csv_file": source_csv_record,
            "xlsx_user_source": {
                "filename": "models.xlsx",
                "bytes": 23847,
                "sha256": "ac4eb8de3f83a5bdb7644c44da23e3b73264050594a69b0f32b733cdaa99383a",
            },
            "canonical_comparison": {
                "workbook_rows_including_header": 265,
                "csv_rows_including_header": 265,
                "columns": 13,
                "data_rows": 264,
                "distinct_model_names": 236,
                "canonical_rows_match": True,
                "normalization": "numeric cells were normalized to numeric values; differences were only XLSX float display/serialization (e.g. 9.800000000000001 versus 9.8).",
            },
            "counts": {
                "explorer_rows": len(candidates),
                "explorer_fit_labels": sum(row["values"]["Fit"] == "Fits on GPU" for row in candidates),
                "explorer_estimated_fit_labels": sum("est." in row["values"]["Fit"].lower() for row in candidates),
            },
            "evidence_class": "external_estimate_snapshot",
            "limitation": "Explorer values are estimates and ranking metadata, not downloaded-file identities, local model loads, or quality measurements.",
        },
        "local_artifacts": artifacts["artifacts"],
        "candidate_inventory": candidates,
        "priority_candidate_for_next_qualification": {
            "candidate_id": "explorer-0001",
            "model": candidates[0]["values"]["Model"],
            "quant": candidates[0]["values"]["Quant"],
            "quant_source": candidates[0]["values"]["Quant Source"],
            "explorer_file_size_gb": candidates[0]["values"]["File Size (GB)"],
            "explorer_gpu_gb": candidates[0]["values"]["GPU (GB)"],
            "explorer_ram_gb": candidates[0]["values"]["RAM (GB)"],
            "status": "uninstalled and untested in the captured local inventory",
            "reason": "It is the top listed Q8_0 candidate in the supplied table and is also named in the user’s requested candidate set.",
            "qualification_caveat": "The Explorer estimate reports 15.6 GB GPU use on a 16 GB card and is not a successful local load. The 256K estimate basis and the exact Explorer filters are not preserved in the supplied files; it does not prove fit at 750K or the model-native maximum.",
            "model_card_research": {
                "url": "https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-GGUF",
                "retrieved_on": "2026-12-05",
                "reported_license": "apache-2.0",
                "reported_architecture": "qwen35",
                "reported_parameter_count": "9B",
                "q8_0_file_size_gb": 9.79,
                "q8_0_quality_description": "The quant maintainer labels Q8_0 as fast and best quality; this is a source claim, not a local quality measurement.",
                "vision_projectors_listed": ["mmproj-Q8_0", "mmproj-f16"],
                "context_length": None,
                "limitation": "The card does not state a context length in the captured page; the supplied Explorer table does not preserve its estimate filters."
            },
        },
        "selected_moe_qualification_candidate": moe_candidate,
        "sampling_guidance_candidates": sampling_guidance,
        "measured_models": model_evidence,
        "reported_q8_load_sweep": q8_summary,
        "controlled_q8_kv_exploratory_probes": q8_probe_evidence,
        "live_runtime_snapshot": runtime_snapshot,
        "live_app_status": {
            "application": observations["software"]["client_product"],
            "version": observations["software"]["client_version"],
            "qualification_status": "blocked_unverified",
            "running_processes": runtime_snapshot["msty"]["running_processes"],
            "router_models_api_status": runtime_snapshot["router"].get("models_api_status"),
            "available_models": runtime_snapshot["router"].get("model_count"),
            "loaded_workers": runtime_snapshot["router"].get("loaded_workers"),
            "detail": "Msty and its local router were running and the read-only catalog endpoints responded. All workers were unloaded; no live model request was sent and model generation remains unverified.",
        },
        "summary": {
            "local_model_weights": sum(x["role"] == "model" for x in artifacts["artifacts"]),
            "local_projectors": sum(x["role"] == "projector" for x in artifacts["artifacts"]),
            "historically_measured_models": len(model_evidence),
            "simple_text_and_tools_baseline_passes": sum(bool(x["historical_baseline_preset"]["simple_text_and_tools_baseline_passed"]) for x in model_evidence),
            "prior_vision_passes": sum(bool(x["historical_baseline_preset"]["vision_tested_and_passed"]) for x in model_evidence),
            "rolling_cache_sequences_passed": sum(bool((x["rolling_response_sequence"] or {}).get("sequence_passed")) for x in model_evidence),
            "complex_workload_qualified_models": complex_workload["qualified_models"],
            "complex_workload_all_six_passed": complex_workload["all_six_passed"],
            "response_records_with_client_time_to_first_fields": sum(len(x["rolling_response_sequence"]["responses"]) for x in model_evidence),
        },
        "source_artifacts": raw_measurements,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="check that the committed ledger matches its sources")
    args = parser.parse_args()
    result = build()
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != rendered:
            raise SystemExit("evidence-ledger-v1.json is stale; run this script to regenerate it")
        print("ledger sources and generated JSON are consistent")
    else:
        OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
        print(f"wrote {OUTPUT.relative_to(ROOT)} ({len(result['candidate_inventory'])} Explorer rows, {len(result['measured_models'])} measured models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
