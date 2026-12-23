"""Combine preserved Phase 4 receipts without rewriting the original runner result."""
import argparse
import copy
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-closeout-functional-20261212K")
REPO = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_bytes().decode("utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, value):
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    if json.loads(tmp.read_bytes().decode("utf-8")) != value:
        raise RuntimeError("JSON byte verification failed")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", default="remaining-lifecycle-final.json",
                        help="Name of the lifecycle receipt in the preserved K evidence directory")
    receipt_name = parser.parse_args().receipt
    if not re.fullmatch(r"remaining-lifecycle-(?:final|recall-attempt-\d+)\.json", receipt_name):
        parser.error("expected a final or numbered recall-attempt receipt name")
    if not ROOT.is_relative_to(REPO.parents[1] / "evidence"):
        raise RuntimeError("evidence root escaped the consolidated project")
    original = read(ROOT / "summary.json")
    final = read(ROOT / receipt_name)
    gates = copy.deepcopy(read(ROOT / "sanitized-gates.json"))
    fg = final.get("gates", {})
    required = {"api_retrieval_before_restart", "model_owned_archive_search", "model_owned_archive_get",
                "stopped_partial", "api_retrieval_after_restart", "model_recall_after_restart"}
    if set(final.get("required_gates", [])) != required or not required.issubset(fg):
        raise RuntimeError("final lifecycle receipt is incomplete")
    actual_overall = all(fg[key].get("pass") is True for key in required)
    if final.get("overall_pass") is not actual_overall or final.get("server_stopped") is not True:
        raise RuntimeError("final lifecycle status disagrees with its gates or process cleanup")
    eg = gates["extras"]["gates"]
    tools = [fg["model_owned_archive_search"], fg["model_owned_archive_get"]]
    eg["archive_owned_search_get"] = {
        "pass": all(x.get("pass") is True for x in tools), "checks": sum(x.get("pass") is True for x in tools),
        "total": 2, "status": "actual model-generated native dispatch; arguments and durable results verified"}
    eg["stopped_partial"] = {"pass": fg["stopped_partial"].get("pass") is True,
                             "status": "explicit native Stop; partial assistant source retrieved after restart"}
    api = fg["api_retrieval_after_restart"]
    eg["post_restart_recall"] = {"pass": api.get("pass") is True,
        "checks": sum(x.get("pass") is True for x in api.get("results", [])), "total": 5,
        "status": "exact archive API retrieval plus stopped assistant source"}
    recall = fg["model_recall_after_restart"]
    eg["post_restart_model_recall"] = {"pass": recall.get("pass") is True,
        "checks": sum(x.get("pass") is True for x in recall.get("exact_checks", [])), "total": 5,
        "status": "strict raw JSON, unique markers, string types and original-source literal caveats"}
    gates["extras"]["pass"] = all(x.get("pass") is True for x in eg.values())
    gates["native_stop_receipt"] = "remaining-lifecycle-stop.json"
    gates["model_qualification_receipt"] = receipt_name
    gates["receipt_sha256"] = {name: sha(ROOT / name) for name in
        (gates["native_stop_receipt"], gates["model_qualification_receipt"])}
    gates["source_sha256"] = {name: sha(REPO / name) for name in gates.get("source_sha256", {})}
    for name in ("common/chat-auto-parser-generator.cpp", "common/parsers/qwen3-coder.cpp", "tests/test-chat.cpp",
                 "tests/rdna2/finish-phase4-closeout.py", "scripts/rdna2/phase4_closeout_integrity.py",
                 "scripts/rdna2/assemble-phase4-closeout.py", "scripts/rdna2/report-phase4-closeout.py"):
        gates["source_sha256"][name] = sha(REPO / name)
    launch_index = final["continuation_launch"]["launch_index"]
    launch_path = ROOT / f"server-{launch_index}-launch.json"
    launch = read(launch_path)
    gates.setdefault("measurement_cohorts", {})["final_strict_recall"] = launch["sha256"]
    gates["final_lifecycle_receipt_sha256"] = gates["receipt_sha256"][receipt_name]
    summary = copy.deepcopy(original)
    summary["original_run_status"] = {"pass": original.get("pass"), "stage": original.get("stage"),
                                      "error": original.get("error"), "sha256": sha(ROOT / "summary.json")}
    summary["stage"] = "targeted-functional-followup"
    summary.pop("error", None)
    summary["pass"] = gates["extras"]["pass"] and actual_overall
    summary["full_phase4_closure_claimed"] = False
    summary["followup_receipt"] = {"path": receipt_name,
                                   "sha256": gates["final_lifecycle_receipt_sha256"]}
    atomic(ROOT / "sanitized-gates-final.json", gates)
    atomic(ROOT / "summary-final-targeted.json", summary)
    print(json.dumps({"targeted_gates_passed": summary["pass"], "phase4_closed": False,
                      "strict_recall_checks": eg["post_restart_model_recall"]["checks"]}))


if __name__ == "__main__":
    main()
