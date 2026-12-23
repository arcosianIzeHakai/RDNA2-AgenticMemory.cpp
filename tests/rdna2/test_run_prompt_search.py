"""Development selection may consume the independent holdout only once."""
import copy
import json
import unittest
from unittest.mock import patch

from golden_trace_gate import digest
from run_prompt_search import search
from test_select_prompt_revision import dataset, MINIMUM_SPLIT_CASES
from select_prompt_revision import outcomes


class PromptSearchTest(unittest.TestCase):
    def setUp(self):
        self.baseline, self.reference, self.manifest = dataset()
        self.baseline["settings"]["request"] = {"max_tokens": 32}
        self.manifest["settings_sha256"] = digest(self.baseline["settings"])
        del self.manifest["candidate_prompt_sha256"]
        self.prompts = ["candidate one", "candidate two"]
        self.manifest["candidate_prompt_sha256s"] = [digest(prompt) for prompt in self.prompts]
        self.calls = []

    def capture(self, plan, build, invoke, miss_holdout=False):
        result = copy.deepcopy(plan)
        cases = result["cases"]
        prompt = cases[0]["turns"][0]["text"]
        indices = [int(case["id"].split("-")[-1]) for case in cases]
        self.calls.append((prompt, indices))
        if prompt == self.prompts[0]:
            for case, index in zip(cases, indices):
                if not (miss_holdout and index >= MINIMUM_SPLIT_CASES):
                    case["turns"][-1]["text"] = self.reference["cases"][index]["turns"][-1]["text"]
        return result

    def test_selects_on_development_and_evaluates_selected_holdout_once(self):
        with patch("run_prompt_search.capture", side_effect=self.capture):
            receipt = search(self.baseline, self.manifest, self.prompts, None)
        self.assertTrue(receipt["passed"])
        self.assertFalse(receipt["promotion_qualified"])
        self.assertEqual(receipt["selected_prompt_sha256"], digest(self.prompts[0]))
        self.assertEqual(receipt["holdout_evaluations"], 1)
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(all(all(i < MINIMUM_SPLIT_CASES for i in ids)
                            for _, ids in self.calls[:2]))
        self.assertEqual(self.calls[2][0], self.prompts[0])
        self.assertTrue(all(i >= MINIMUM_SPLIT_CASES for i in self.calls[2][1]))

    def test_holdout_failure_never_tries_another_candidate(self):
        with patch("run_prompt_search.capture", side_effect=lambda *args: self.capture(*args, miss_holdout=True)):
            receipt = search(self.baseline, self.manifest, self.prompts, None)
        self.assertFalse(receipt["passed"])
        self.assertEqual(len(self.calls), 3)
        self.assertIn("holdout_no_improvement", receipt["qualification"]["errors"])

    def test_unapproved_candidate_refused_before_requests(self):
        with patch("run_prompt_search.capture", side_effect=self.capture):
            with self.assertRaises(ValueError):
                search(self.baseline, self.manifest, ["unapproved", self.prompts[1]], None)
        self.assertEqual(self.calls, [])

    def test_transport_failure_does_not_become_quality_evidence(self):
        with patch("run_prompt_search.capture", side_effect=OSError("offline")):
            with self.assertRaises(OSError):
                search(self.baseline, self.manifest, self.prompts, None)

    def test_real_recorder_rejects_changed_tool_call_and_qualifies_winner(self):
        # Exercise all three assistant turns through the actual recorder.
        for doc in (self.baseline, self.reference):
            for case in doc["cases"]:
                case["turns"][2]["tool_calls"][0]["name"] = "fixture_read"
        for entry, case in zip(self.manifest["cases"], self.reference["cases"]):
            entry.update(outcomes(case["turns"]))
        self.baseline["settings"]["request"] = {
            "model": "fixture", "max_tokens": 32,
            "tools": [{"type": "function", "function": {"name": "fixture_read",
                        "parameters": {"type": "object"}}}],
        }
        self.manifest["settings_sha256"] = digest(self.baseline["settings"])
        malformed_trajectory = []

        def invoke(body, session):
            messages = body["messages"]
            prompt = messages[0]["content"]
            index = int(messages[1]["content"].split()[-1].rstrip("."))
            last = messages[-1]
            message = {"role": "assistant", "content": "", "tool_calls": []}
            reason = "stop"
            if last["content"].startswith("Read fixture"):
                part = 1 if prompt == self.prompts[1] else 0
                if part:
                    malformed_trajectory.append(index)
                message["tool_calls"] = [{"id": "fixture-call", "type": "function",
                    "function": {"name": "fixture_read", "arguments": json.dumps({"id": index, "part": part})}}]
                reason = "tool_calls"
            elif last["role"] == "tool":
                self.assertEqual(last["tool_call_id"], "fixture-call")
                message["content"] = "Read."
            else:
                message["content"] = self.reference["cases"][index]["turns"][-1]["text"]
            return {"choices": [{"message": message, "finish_reason": reason}],
                    "__verbose": {"tokens": [1]}, "usage": {"completion_tokens": 1}}

        receipt = search(self.baseline, self.manifest, self.prompts, invoke)
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["selected_prompt_sha256"], digest(self.prompts[0]))
        self.assertEqual(malformed_trajectory, [0])


if __name__ == "__main__":
    unittest.main()
