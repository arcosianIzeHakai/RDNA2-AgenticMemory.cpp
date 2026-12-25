#!/usr/bin/env python3
"""Synthetic verification for the golden trace comparator and Phase 9 scoring."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import golden_trace_gate as gate


def fixture():
    settings = {"tokenizer_sha256": "c" * 64, "template_sha256": "d" * 64, "temperature": 0}
    base = {
        "schema": 1, "settings": settings,
        "provenance": {"build_sha256": "a" * 64, "model_sha256": "b" * 64, "preset": "fixture"},
        "cases": [
            {"id": f"fixture-{i}", "turns": [
                {"role": "user", "text": f"Read fixture {i}."},
                {"role": "assistant", "text": "", "token_ids": [1, 2],
                 "tool_calls": [{"name": "read_fixture", "arguments": {"id": i, "part": 0}}]},
                {"role": "tool", "text": "synthetic tool output", "call_index": 0},
                {"role": "assistant", "text": "Read.", "token_ids": [3], "tool_calls": []},
                {"role": "user", "text": "State the result."},
                {"role": "assistant", "text": "synthetic private answer", "token_ids": [4, 5],
                 "tool_calls": []},
            ]} for i in range(gate.MINIMUM_RELEASE_CASES)
        ],
    }
    manifest = {
        "schema": 1, "model_sha256": base["provenance"]["model_sha256"],
        "settings_sha256": gate.digest(settings),
        "cases": [{"id": case["id"], "inputs_sha256": gate.input_digest(case["turns"])}
                  for case in base["cases"]],
    }
    return base, copy.deepcopy(base), manifest


class GoldenTraceTest(unittest.TestCase):
    def test_identical_with_different_build_and_argument_key_order(self):
        baseline, candidate, manifest = fixture()
        candidate["provenance"]["build_sha256"] = "e" * 64
        candidate["cases"][0]["turns"][1]["tool_calls"][0]["arguments"] = {"part": 0, "id": 0}
        self.assertTrue(gate.compare(baseline, candidate, manifest)["passed"])

    def test_visible_answer_tool_arguments_and_tokens_are_separate(self):
        baseline, candidate, manifest = fixture()
        turns = candidate["cases"][0]["turns"]
        turns[1]["tool_calls"][0]["arguments"]["part"] = 1
        turns[-1]["text"] = "different"
        turns[-1]["token_ids"] = [4, 6, 7]
        report = gate.compare(baseline, candidate, manifest)
        self.assertFalse(report["passed"])
        self.assertEqual(report["cases"][0]["failures"], ["token_divergence", "tool_calls", "visible_answer"])
        self.assertEqual(report["cases"][0]["divergent_token_positions"], 2)
        self.assertNotIn("synthetic private answer", json.dumps(report))

    def test_matching_substitution_still_rejected(self):
        baseline, candidate, manifest = fixture()
        baseline["cases"][0]["turns"][0]["text"] = "different input for both arms"
        candidate = copy.deepcopy(baseline)
        report = gate.compare(baseline, candidate, manifest)
        self.assertFalse(report["passed"])
        self.assertIn("unapproved_inputs", report["cases"][0]["failures"])
        candidate["cases"].pop()
        self.assertIn("case_coverage", gate.compare(baseline, candidate, manifest)["errors"])

    def test_missing_coverage_and_changed_settings(self):
        baseline, candidate, manifest = fixture()
        candidate["settings"]["temperature"] = 0.1
        manifest["cases"].pop()
        self.assertEqual(gate.compare(baseline, candidate, manifest)["errors"],
                         ["insufficient_cases", "case_coverage", "settings"])

    def test_invalid_tool_result_and_duplicate_manifest_inputs(self):
        baseline, candidate, manifest = fixture()
        candidate["cases"][0]["turns"][2]["call_index"] = 1
        with self.assertRaises(ValueError):
            gate.compare(baseline, candidate, manifest)
        manifest["cases"][1]["inputs_sha256"] = manifest["cases"][0]["inputs_sha256"]
        with self.assertRaises(ValueError):
            gate.validate_manifest(manifest)
        with self.assertRaises(ValueError):
            gate.read(b'{"schema":1,"schema":2}')

    def test_cli_pins_manifest_and_does_not_overwrite_existing_report(self):
        baseline, candidate, manifest = fixture()
        with tempfile.TemporaryDirectory(prefix="golden-trace-test-") as temp:
            base_path = Path(temp) / "baseline.json"
            candidate_path = Path(temp) / "candidate.json"
            manifest_path = Path(temp) / "manifest.json"
            report = Path(temp) / "report.json"
            for path, value in ((base_path, baseline), (candidate_path, candidate), (manifest_path, manifest)):
                path.write_text(json.dumps(value), encoding="utf-8")
            manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            cli = [sys.executable, "-B", gate.__file__, str(base_path), str(candidate_path),
                   "--manifest", str(manifest_path), "--report", str(report)]
            self.assertEqual(subprocess.run(cli + ["--manifest-sha256", manifest_hash],
                                            capture_output=True).returncode, 0)
            original = report.read_bytes()
            self.assertEqual(subprocess.run(cli + ["--manifest-sha256", manifest_hash],
                                            capture_output=True).returncode, 2)
            self.assertEqual(report.read_bytes(), original)
            other_report = Path(temp) / "other-report.json"
            cli[-1] = str(other_report)
            self.assertEqual(subprocess.run(cli + ["--manifest-sha256", "0" * 64],
                                            capture_output=True).returncode, 1)

    def test_phase9_scores_visible_text_and_exact_source_on_requested_branch(self):
        project = Path(__file__).resolve().parents[2]
        harness = project / "evidence" / "rdna2-phase9-final-2026-12-16" / "phase9_critical.py"
        if not harness.is_file():
            self.skipTest(
                "missing historical harness evidence/rdna2-phase9-final-2026-12-16/phase9_critical.py "
                "(absent from repo and git history; not fabricated)"
            )
        spec = importlib.util.spec_from_file_location("phase9_critical", harness)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.answer_text({
            "choices": [{"message": {"content": None, "reasoning_content": "MATCH"}}],
        }), "")
        self.assertEqual(module.response_header({"x-llama-branch-id": "fork"}, "X-Llama-Branch-Id"), "fork")
        archive = {"branch_id": "fork", "results": [
            {"source_id": "s", "role": "user", "text": "Exact fixture."},
        ]}
        self.assertTrue(module.archive_contains(archive, "fork", "Exact fixture."))
        self.assertFalse(module.archive_contains(archive, "main", "Exact fixture."))
        self.assertFalse(module.archive_contains(archive, "fork", "Unrelated fixture."))


if __name__ == "__main__":
    program = unittest.main(exit=False)
    res = program.result
    if not res.wasSuccessful():
        raise SystemExit(1)
    if res.skipped:
        # Return CTest SKIP_RETURN_CODE (77) so missing historical evidence
        # surfaces explicitly as Skipped rather than a silent Pass.
        raise SystemExit(77)
