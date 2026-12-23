"""Model-free negative checks for the Phase 4 closeout receipt validator."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "rdna2"))
from phase4_closeout_integrity import REQUIRED_GATE_NAMES, score_exact_recall, validate_gate_names, pin_bytes, verify_pinned_bytes, verify_receipt_bindings


def check(value, message):
    if not value:
        raise AssertionError(message)


def binding_fixtures():
    markers = ["PHASE4_CLOSEOUT_FACT_1", "PHASE4_CLOSEOUT_FACT_2", "PHASE4_CLOSEOUT_FACT_3",
               "PHASE4_EXTRA_PART_A_20261212", "PHASE4_EXTRA_PART_B_20261212"]
    source_ids = ["evt-doc-1", "evt-doc-2", "evt-doc-3", "evt-two-parts", "evt-two-parts"]
    results = [{"pass": True, "source_id": sid} for sid in source_ids]
    source_receipts = []
    for i in range(1, 4):
        doc = f"D:/run/documents/cycle-{i}.txt"
        source_receipts.append({"path": doc, "sha256": f"{i:064x}",
                                "manifest_path": f"D:/run/documents/cycle-{i}-manifest.json",
                                "manifest_sha256": f"{i+10:064x}"})
    source_receipts.append({"path": "D:/run/raw-trace/032-extra-two-text-parts-overflow-request.json",
                            "sha256": f"{99:064x}"})
    api = {"pass": True, "results": results, "stop_source_id": "aux-stopped", "reused_prior_evidence": True}
    recall = {"pass": True, "format_valid_json_array": True, "cached_tokens": 32497,
              "exact_checks": [{"marker": m, "pass": True, "unique": True} for m in markers],
              "source_receipts": source_receipts}
    model = {"gates": {
        "model_owned_archive_search": {"pass": True, "new_receipts": [{"pass": True, "tool_name": "archive_search", "source_id": "aux-search"}]},
        "model_owned_archive_get": {"pass": True, "new_receipts": [{"pass": True, "tool_name": "archive_get", "source_id": "aux-get"}]},
        "api_retrieval_after_restart": api,
        "model_recall_after_restart": recall,
    }}
    native = {"gates": {
        "stopped_partial": {"pass": True, "source_id": "aux-stopped"},
        "api_retrieval_after_restart": {"pass": True, "results": results, "stop_source_id": "aux-stopped"},
    }}
    gates = {name: {"pass": True} for name in REQUIRED_GATE_NAMES}
    return gates, native, model


def main():
    facts = [(f"MARKER_{i}", str(100+i), f"exact caveat {i}.") for i in range(5)]
    rows = [{"marker": m, "numeric_value": v, "caveat": c} for m, v, c in facts]
    check(score_exact_recall(json.dumps(rows), facts)["pass"], "valid exact JSON rejected")
    check(not score_exact_recall(json.dumps(rows + [{"marker":"EXTRA","numeric_value":"0","caveat":"x"}]), facts)["pass"], "extra row passed")
    duplicate = rows.copy(); duplicate[-1] = dict(rows[0])
    check(not score_exact_recall(json.dumps(duplicate), facts)["pass"], "duplicate marker passed")
    wrong_type = [dict(row) for row in rows]; wrong_type[0]["numeric_value"] = 100
    check(not score_exact_recall(json.dumps(wrong_type), facts)["pass"], "wrong value type passed")
    wrong_caveat = [dict(row) for row in rows]; wrong_caveat[0]["caveat"] = "exact caveat 0"
    check(not score_exact_recall(json.dumps(wrong_caveat), facts)["pass"], "caveat punctuation mutation passed")
    check(not score_exact_recall("```json\n" + json.dumps(rows) + "\n```", facts)["pass"], "fenced JSON passed strict format")
    gates = {name: {"pass": True} for name in REQUIRED_GATE_NAMES}
    check(validate_gate_names(gates)[0], "complete gate set rejected")
    del gates["frozen_layer_checkpoint_wiring"]
    check(not validate_gate_names(gates)[0], "missing gate passed")
    gates["unknown_gate"] = {"pass": True}
    check(not validate_gate_names(gates)[0], "unexpected gate passed")
    raw = b'{"pass":true,"id":"receipt"}\n'; pin = pin_bytes("receipt.json", raw)
    check(verify_pinned_bytes(raw, pin), "matching receipt pin rejected")
    check(not verify_pinned_bytes(raw+b" ", pin), "tampered receipt passed stale pin")
    gates, native, model = binding_fixtures()
    check(verify_receipt_bindings(gates, native, model)[0], "three-source/five-marker fixture receipt rejected")
    bad = json.loads(json.dumps(model)); bad["gates"]["api_retrieval_after_restart"]["results"][0]["source_id"] = "evt-two-parts"
    check(not verify_receipt_bindings(gates, native, bad)[0], "reused API rows mismatching original Stop receipt passed")
    bad = json.loads(json.dumps(native)); bad["gates"]["api_retrieval_after_restart"]["results"][1]["source_id"] = "evt-doc-1"
    bad_model = json.loads(json.dumps(model)); bad_model["gates"]["api_retrieval_after_restart"]["results"] = bad["gates"]["api_retrieval_after_restart"]["results"]
    check(not verify_receipt_bindings(gates, bad, bad_model)[0], "arbitrary duplicate physical source IDs passed")
    bad = json.loads(json.dumps(model)); bad["gates"]["model_recall_after_restart"]["exact_checks"][3]["marker"] = "PHASE4_CLOSEOUT_FACT_4"
    check(not verify_receipt_bindings(gates, native, bad)[0], "substituted marker fixture passed")
    bad = json.loads(json.dumps(model)); bad["gates"]["model_recall_after_restart"]["source_receipts"].pop()
    check(not verify_receipt_bindings(gates, native, bad)[0], "missing text-parts fixture receipt passed")
    bad = json.loads(json.dumps(model)); bad["gates"]["model_recall_after_restart"]["cached_tokens"] = 0
    check(not verify_receipt_bindings(gates, native, bad)[0], "uncached recall receipt passed")
    print("phase4 closeout integrity: 17 checks passed")


if __name__ == "__main__":
    main()
