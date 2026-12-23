"""Matched experimental arms qualify only when quality and timing both pass."""
import copy
from contextlib import contextmanager
import json
import unittest

from run_setting_experiment import run_experiment
from test_capture_golden_trace import reply
from test_golden_trace_gate import fixture


def trial():
    baseline, _, _ = fixture()
    settings = baseline["settings"]
    settings.update(n_ubatch=64, context=262144, kv_k="q8_0", kv_v="q8_0")
    settings["request"] = {"model": "fixture", "max_tokens": 32, "seed": 1,
                           "tools": [{"type": "function", "function": {"name": "fixture_read"}}]}
    for case in baseline["cases"]:
        case["turns"][1]["tool_calls"][0]["name"] = "fixture_read"
    return baseline, {"schema": 1, "reference_sha256": "a" * 64, "knob": "n_ubatch",
                      "allowed": [64, 128], "baseline_settings": copy.deepcopy(settings),
                      "candidate_settings": {**copy.deepcopy(settings), "n_ubatch": 128},
                      "minimum_gain_percent": 5, "seed": 1}


class FixtureClients:
    def __init__(self):
        self.elapsed = 0.0
        self.candidate_latency = 4.0
        self.changed_candidate = False
        self.changed_render = False
        self.changed_cache = False

    def clock(self):
        return self.elapsed

    def clients(self):
        def invoke(body, latency, candidate=False):
            self.elapsed += latency
            if len(body["messages"]) == 1:
                case = int(body["messages"][0]["content"].split()[2][:-1])
                result = reply(None, [1, 2], [{"id": "call-id", "type": "function", "function": {
                    "name": "fixture_read", "arguments": f'{{"id":{case},"part":0}}'}}])
            elif body["messages"][-1]["role"] == "tool":
                result = reply("Read.", [3])
            else:
                result = reply("different" if candidate and self.changed_candidate else "synthetic private answer", [4, 5])
            result["__verbose"]["prompt"] = json.dumps(body["messages"])
            if candidate and self.changed_render:
                result["__verbose"]["prompt"] += " altered native prompt"
            cache = 0 if len(body["messages"]) == 1 or candidate and self.changed_cache else 10
            result["usage"].update(prompt_tokens=20, prompt_tokens_details={"cached_tokens": cache})
            return result
        return {"baseline": lambda body, _: invoke(body, 5.0),
                "candidate": lambda body, _: invoke(body, self.candidate_latency, candidate=True)}


class ExperimentTest(unittest.TestCase):
    def test_immutable_turn_clients_require_same_seed_and_zero_cold_cache_work(self):
        for mode in ("valid", "changed_seed", "warm_cache"):
            with self.subTest(mode=mode):
                fixture_clients = FixtureClients()
                clients = fixture_clients.clients()
                entered, exited, sessions = [], [], {}
                factories = {}
                for arm in ("baseline", "candidate"):
                    @contextmanager
                    def factory(ident, turn, arm=arm):
                        key = (arm, ident, turn)
                        entered.append(key)
                        def invoke(body, session):
                            sessions[key] = session
                            response = clients[arm](body, session)
                            response["usage"]["prompt_tokens_details"]["cached_tokens"] = (
                                1 if mode == "warm_cache" else 0)
                            return response
                        try:
                            yield invoke, ("b" if mode == "changed_seed" and arm == "candidate" else "a") * 64
                        finally:
                            exited.append(key)
                    factories[arm] = factory
                result = run_experiment(*trial(), {}, fixture_clients.clock, turn_clients=factories)
                self.assertEqual(result["passed"], mode == "valid")
                self.assertEqual(result["eligible_pairs"], 24 if mode == "valid" else 0)
                self.assertEqual(entered, exited)
                self.assertEqual(len(entered), 24 * 3 * 2)
                for arm, ident, turn in sessions:
                    self.assertEqual(sessions[("baseline", ident, turn)], sessions[("candidate", ident, turn)])

    def test_balanced_random_order_and_qualified_improvement(self):
        fixture_clients = FixtureClients()
        result = run_experiment(*trial(), fixture_clients.clients(), fixture_clients.clock)
        self.assertTrue(result["passed"])
        self.assertEqual(result["selected"], "candidate")
        self.assertEqual(result["quality_pairs"], 24)
        self.assertAlmostEqual(result["median_latency_reduction_percent"], 20)
        self.assertEqual(sum(row["first_arm"] == "candidate" for row in result["cases"]), 12)
        self.assertNotEqual(result["cases"][0]["id"], "fixture-0")

    def test_speed_cannot_win_when_exact_output_changes(self):
        fixture_clients = FixtureClients()
        fixture_clients.changed_candidate = True
        result = run_experiment(*trial(), fixture_clients.clients(), fixture_clients.clock)
        self.assertFalse(result["passed"])
        self.assertEqual(result["quality_pairs"], 0)
        self.assertIsNone(result["selected"])

    def test_exact_but_slower_arm_is_not_selected(self):
        fixture_clients = FixtureClients()
        fixture_clients.candidate_latency = 6
        result = run_experiment(*trial(), fixture_clients.clients(), fixture_clients.clock)
        self.assertFalse(result["passed"])
        self.assertEqual(result["quality_pairs"], 24)

    def test_compute_knob_cannot_win_with_altered_rendered_prompt(self):
        fixture_clients = FixtureClients()
        fixture_clients.changed_render = True
        result = run_experiment(*trial(), fixture_clients.clients(), fixture_clients.clock)
        self.assertEqual(result["quality_pairs"], 24)
        self.assertEqual(result["eligible_pairs"], 0)
        self.assertFalse(result["passed"])
        self.assertFalse(result["cases"][0]["same_rendered_prompts"])

    def test_compute_knob_cannot_win_with_different_cache_work(self):
        fixture_clients = FixtureClients()
        fixture_clients.changed_cache = True
        result = run_experiment(*trial(), fixture_clients.clients(), fixture_clients.clock)
        self.assertEqual(result["quality_pairs"], 24)
        self.assertEqual(result["eligible_pairs"], 0)
        self.assertFalse(result["passed"])
        self.assertTrue(result["cases"][0]["same_rendered_prompts"])

    def test_context_or_output_change_rejected_before_sending(self):
        for change in ({"context": 8192}, {"request": {"max_tokens": 10}}):
            reference, plan = trial()
            plan["candidate_settings"].update(change)
            with self.assertRaises(ValueError):
                run_experiment(reference, plan, {})


if __name__ == "__main__":
    unittest.main()
