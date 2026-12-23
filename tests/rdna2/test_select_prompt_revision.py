"""Qualification rejects input drift, holdout overfit, and new failures."""
import copy
import json
import unittest

from golden_trace_gate import digest
from select_prompt_revision import MINIMUM_SPLIT_CASES, compare, fixture_inputs, outcomes
from test_golden_trace_gate import fixture


def dataset():
    base, candidate, _ = fixture()
    old_prompt, new_prompt = "Old private prompt", "New private prompt"
    manifest = {
        "schema": 1, "model_sha256": base["provenance"]["model_sha256"],
        "build_sha256": base["provenance"]["build_sha256"],
        "settings_sha256": digest(base["settings"]), "baseline_prompt_sha256": digest(old_prompt),
        "candidate_prompt_sha256": digest(new_prompt), "cases": [],
    }
    for i, (x, y) in enumerate(zip(base["cases"], candidate["cases"])):
        x["turns"].insert(0, {"role": "system", "text": old_prompt})
        y["turns"].insert(0, {"role": "system", "text": new_prompt})
        manifest["cases"].append({
            "id": x["id"], "split": "development" if i < MINIMUM_SPLIT_CASES else "holdout",
            "inputs_sha256": digest(fixture_inputs(y["turns"])), **outcomes(y["turns"]),
        })
        if i in (0, MINIMUM_SPLIT_CASES):
            x["turns"][-1]["text"] = "wrong"
    return base, candidate, manifest


class PromptRevisionTest(unittest.TestCase):
    def test_qualifies_when_both_splits_improve_and_no_cases_regress(self):
        report = compare(*dataset())
        self.assertTrue(report["passed"])
        self.assertFalse(report["promotion_qualified"])
        self.assertEqual(report["promotion_blockers"], ["runtime_and_cache_qualification_missing"])
        self.assertEqual(report["splits"]["holdout"]["improved"], 1)
        self.assertNotIn("New private prompt", json.dumps(report))
        self.assertNotIn("synthetic private answer", json.dumps(report))

    def test_development_gain_without_holdout_gain_is_rejected(self):
        baseline, candidate, manifest = dataset()
        candidate["cases"][MINIMUM_SPLIT_CASES]["turns"][-1]["text"] = "still wrong"
        self.assertIn("holdout_no_improvement", compare(baseline, candidate, manifest)["errors"])

    def test_improving_answer_cannot_trade_away_correct_tool_call(self):
        baseline, candidate, manifest = dataset()
        candidate["cases"][0]["turns"][2]["tool_calls"][0]["arguments"]["part"] = 22
        report = compare(baseline, candidate, manifest)
        self.assertFalse(report["passed"])
        self.assertEqual(report["cases"][0]["errors"], ["new_outcome_failure"])

    def test_user_inputs_cannot_be_substituted_for_both_arms(self):
        baseline, candidate, manifest = dataset()
        for arm in (baseline, candidate):
            arm["cases"][0]["turns"][1]["text"] = "substituted"
        report = compare(baseline, candidate, manifest)
        self.assertIn("unapproved_inputs", report["cases"][0]["errors"])

    def test_holdout_rejects_duplicate_user_input_even_with_different_tool_result(self):
        baseline, candidate, manifest = dataset()
        for arm in (baseline, candidate):
            arm["cases"][MINIMUM_SPLIT_CASES]["turns"][1] = copy.deepcopy(arm["cases"][0]["turns"][1])
            arm["cases"][MINIMUM_SPLIT_CASES]["turns"][3]["text"] += " another result"
        manifest["cases"][MINIMUM_SPLIT_CASES]["inputs_sha256"] = digest(
            fixture_inputs(candidate["cases"][MINIMUM_SPLIT_CASES]["turns"]))
        report = compare(baseline, candidate, manifest)
        self.assertFalse(report["passed"])
        self.assertTrue(any("duplicate_user_inputs" in case["errors"] for case in report["cases"]))

    def test_nonapproved_prompt_and_changed_build_are_rejected(self):
        baseline, candidate, manifest = dataset()
        candidate["provenance"]["build_sha256"] = "e" * 64
        candidate["cases"][0]["turns"][0]["text"] = "unapproved"
        report = compare(baseline, candidate, manifest)
        self.assertEqual(report["errors"], ["provenance"])
        self.assertIn("candidate_prompt", report["cases"][0]["errors"])


if __name__ == "__main__":
    unittest.main()
