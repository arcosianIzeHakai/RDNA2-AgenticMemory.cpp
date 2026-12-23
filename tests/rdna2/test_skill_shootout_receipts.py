"""Deterministic receipt adapter fixtures; no model, server or network."""
import copy
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from capture_golden_trace import capture
from golden_trace_gate import digest, input_digest, read
from skill_shootout_receipts import OwnerStore, encode, raw_hash, skill_revision
from qualified_skill_worker import from_qualification_worker
from test_capture_golden_trace import reference, reply

BASE = Path(os.environ.get("SKILL_SHOOTOUT_TEST_ROOT",
            "D:/Codex/work/RDNA2-16GB-Runtime/tmp/1259-shootout-adapter")) / ("run-" + str(time.monotonic_ns()))


def fixture(directory):
    store = directory / "skill-ratings" / "evidence" / "trial"
    store.mkdir(parents=True)
    skill = directory / "installed-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_bytes(b"---\r\nname: fixture-skill\r\n---\r\nFixture only.\r\n")
    (skill / "manifest.json").write_bytes(b'{"required_tools":["fixture_read"]}\n')
    (skill / "macros.json").write_bytes(b'{"macros":{}}\n')
    def save(name, raw):
        path = directory / name
        path.write_bytes(raw)
        return {"path": str(path), "sha256": raw_hash(raw)}
    base = reference()
    case = base["cases"][0]
    case["turns"].insert(0,{"role":"system","text":(skill / "SKILL.md").read_bytes().decode("utf-8")})
    task = "deterministic receipt adapter fixture"
    task_reference = {"schema": "skill_shootout_task_v1", "task": task, "case_id": case["id"],
                      "inputs": [t for t in case["turns"] if t["role"] != "assistant"]}
    plan = {"schema": "skill_shootout_plan_v1", "trial_id": "fixture-trial", "skill": "fixture-skill",
            "skill_root": str(skill.resolve()), "skill_revision_sha256": skill_revision(skill), "task": task,
            "task_sha256": input_digest(case["turns"]), "task_reference": save("task.json", encode(task_reference)),
            "session_namespace": raw_hash(b"fixture namespace"), "arms": {}}
    for arm in ("a", "b"):
        runtime = {key: save(arm + "-" + key + {"server":".exe","model":".gguf","template":".jinja"}[key],
                             ("fixture-only-" + arm + "-" + key).encode())
                   for key in ("server", "model", "template")}
        golden = copy.deepcopy(base)
        golden["settings"]["request"]["model"] = "fixture-" + arm
        golden["settings"].update(context=512, slot_context=512, n_batch=128, n_ubatch=64,
                                  n_parallel=1, n_threads=2, flash_attention=True, kv_k="q8_0", kv_v="q8_0", n_gpu_layers=0)
        golden["settings"]["template_sha256"] = runtime["template"]["sha256"]
        golden["provenance"].update(model_sha256=runtime["model"]["sha256"], build_sha256=runtime["server"]["sha256"])
        manifest = {"schema": 1, "model_sha256": runtime["model"]["sha256"],
                    "settings_sha256": digest(golden["settings"]), "cases": [{"id": case["id"],
                        "inputs_sha256": input_digest(case["turns"])}]}
        plan["arms"][arm] = {**runtime, "model_id": "fixture-" + arm,
                              "worker_kind":"cpu_mmap",
                              "runtime_files": [runtime["server"]],
                              "worker_settings": {"n_ctx":512,"n_ctx_slot":512,"n_batch":128,"n_ubatch":64,
                                  "n_seq_max":1,"n_threads":2,"flash_attention":True,"kv_k":"q8_0","kv_v":"q8_0","kv_device":"CPU"},
                              "reference": save(arm + "-reference.json", encode(golden)),
                              "golden_manifest": save(arm + "-manifest.json", encode(manifest))}
    raw = encode(plan)
    (store / "plan.json").write_bytes(raw)
    return OwnerStore(store, raw_hash(raw))


def invocation(final_text="synthetic private answer"):
    calls = [{"id": "actual-fixture-wire-id", "type": "function", "function": {
        "name": "fixture_read", "arguments": '{"id":0,"part":0}'}}]
    responses = [reply(None, [1, 2], calls), reply("Read.", [3]), reply(final_text, [4, 5])]
    for i, response in enumerate(responses):
        response["__verbose"]["prompt"] = "private fixture prompt " + str(i)
        response["usage"].update(prompt_tokens=32+i, prompt_tokens_details={"cached_tokens": 0})
    items = iter(responses)
    def invoke(body, _session):
        response=copy.deepcopy(next(items))
        response["__verbose"]["prompt"] = body["messages"][0]["content"] + response["__verbose"]["prompt"]
        return response
    return invoke


def clock(duration_ns):
    times = iter(v for i in range(3) for v in (i * 10_000_000, i * 10_000_000 + duration_ns))
    return lambda: next(times)


class SkillShootoutReceiptsTest(unittest.TestCase):
    def setUp(self):
        self.directory = BASE / self._testMethodName
        self.store = fixture(self.directory)

    def issue(self, arm, *, final_text="synthetic private answer", duration_ns=1_000_000):
        return self.store.issue_arm(arm, invocation(final_text), clock(duration_ns), component_fixture=True)

    def test_reconstructs_exact_measured_inputs_and_publishes_identical_bytes(self):
        a, b = self.issue("a"), self.issue("b", duration_ns=500_000)
        row = self.store.derive_shootout(a, b, allow_component_fixture=True)
        self.assertEqual((row["a"]["latency_ms"], row["b"]["latency_ms"]), (3.0, 1.5))
        self.assertEqual((row["a"]["tokens"], row["b"]["tokens"]), (5, 5))
        self.assertTrue(row["a"]["success"] and row["b"]["success"])
        self.assertNotIn("winner", row)
        self.assertEqual(row["task_sha256"], self.store.plan["task_sha256"])
        directory = self.directory / "skill-ratings" / "receipts"
        for arm, ident in (("a", a), ("b", b)):
            path = self.store.publish_issued(arm, ident, directory, allow_component_fixture=True)
            self.assertEqual(path.name, ident + ".json")
            self.assertEqual(raw_hash(path.read_bytes()), ident)
            receipt = read(path.read_bytes())
            self.assertEqual(receipt["arm"], receipt["label"])
            self.assertTrue(Path(receipt["captured"]["path"]).is_absolute())
            self.assertTrue(Path(receipt["captured"]["path"]).is_relative_to(directory.parent))
        (self.directory / "fixture-shootout.json").write_bytes(encode(row))

    def test_outcome_is_recomputed_from_golden_not_latency(self):
        a = self.issue("a")
        b = self.issue("b", final_text="different actual fixture answer", duration_ns=1)
        row = self.store.derive_shootout(a, b, allow_component_fixture=True)
        self.assertTrue(row["a"]["success"])
        self.assertFalse(row["b"]["success"])
        self.assertEqual(row["b"]["latency_ms"], 0.000003)

    def test_fixture_measurements_never_pass_default_runtime_import(self):
        ident = self.issue("a")
        with self.assertRaises(ValueError):
            self.store.validate_arm("a", ident)
        with self.assertRaises(ValueError):
            self.store.publish_issued("a", ident, self.directory / "skill-ratings" / "receipts")

    def test_url_or_caller_asserted_worker_cannot_issue_real_measurement(self):
        for worker in (None, {"pid":123,"verified":True}, SimpleNamespace(invoke=invocation())):
            with self.assertRaises(ValueError):
                self.store.issue_arm("a", invocation(), worker=worker)
        self.assertFalse((self.store.root / "a.receipt.json").exists())

    def test_skill_label_without_actual_rendered_instruction_exposure_is_refused(self):
        underlying=invocation()
        def hidden(body, session):
            response=underlying(body,session)
            response["__verbose"]["prompt"]="skill was not loaded"
            return response
        with self.assertRaises(ValueError):
            self.store.issue_arm("a",hidden,clock(1000),component_fixture=True)
        self.assertFalse((self.store.root / "a.receipt.json").exists())

    def test_owned_worker_probe_rejects_process_listener_model_runtime_and_settings_mismatches(self):
        expected = self.store._worker_expected("a")
        command = [expected["server"],"-m",expected["model"],"--chat-template-file",expected["template"],
                   "--host","127.0.0.1","--port","54321","--alias",expected["model_id"],"--device","none","-ngl","0"]
        proc = SimpleNamespace(pid=123,args=command,poll=lambda:None)
        settings_path = self.directory / "worker.settings.json"
        settings_path.write_bytes(encode(expected["worker_settings"]))
        log_path = self.directory / "worker.log"
        log_path.write_bytes(b"component-only mocked OS probe; no worker started\n")
        state = {"exe":expected["server"],"listener":123,"mapped":[expected["server"],expected["model"]],
                 "settings":expected["worker_settings"]}
        process = SimpleNamespace(pid=123,is_running=lambda:True,create_time=lambda:1.25,
                                  exe=lambda:state["exe"],cmdline=lambda:command,
                                  memory_maps=lambda **_: [SimpleNamespace(path=p) for p in state["mapped"]])
        fake = SimpleNamespace(Process=lambda _:process,CONN_LISTEN="LISTEN",
            net_connections=lambda **_:[SimpleNamespace(status="LISTEN",pid=state["listener"],
                laddr=SimpleNamespace(ip="127.0.0.1",port=54321))])
        worker = from_qualification_worker(proc,command,expected["server"],expected["model"],expected["template"],
            "http://127.0.0.1:54321/v1/chat/completions",invocation(),log_path,settings_path,lambda _:state["settings"])
        with patch.dict("sys.modules",{"psutil":fake}):
            if os.name=="nt":
                self.assertEqual(worker.snapshot(expected)["listener_pid"],123)
            for key, invalid in (("exe",expected["model"]),("listener",999),("mapped",[expected["server"]]),
                                 ("settings",{**expected["worker_settings"],"n_ctx":256})):
                original=state[key]
                state[key]=invalid
                with self.assertRaises(ValueError):
                    worker.snapshot(expected)
                state[key]=original
            altered=copy.deepcopy(expected)
            altered["runtime_files"][expected["model"]]=expected["model_sha256"]
            with self.assertRaises(ValueError):
                worker.snapshot(altered)

    def test_arbitrary_or_cross_arm_receipt_identity_is_not_evidence(self):
        a = self.issue("a")
        with self.assertRaises(ValueError):
            self.store.validate_arm("a", "f" * 64, allow_component_fixture=True)
        with self.assertRaises((ValueError, OSError)):
            self.store.validate_arm("b", a, allow_component_fixture=True)

    def test_false_success_field_refused_even_if_commit_is_rehashed(self):
        self.issue("a", final_text="different actual fixture answer")
        path = self.store.root / "a.receipt.json"
        receipt = read(path.read_bytes())
        receipt["success"] = True
        raw = encode(receipt)
        path.write_bytes(raw)
        commit = {"schema": "skill_golden_commit_v1", "receipt": {"path": path.name, "sha256": raw_hash(raw)}}
        (self.store.root / "a.commit.json").write_bytes(encode(commit))
        with self.assertRaises(ValueError):
            self.store.validate_arm("a", raw_hash(raw), allow_component_fixture=True)

    def test_actual_response_and_duration_tampering_refused(self):
        ident = self.issue("a")
        path = self.store.root / "a.observations.json"
        observations = read(path.read_bytes())
        observations[0]["end_ns"] = observations[0]["start_ns"]
        path.write_bytes(encode(observations))
        with self.assertRaises(ValueError):
            self.store.validate_arm("a", ident, allow_component_fixture=True)

    def test_raw_skill_revision_catches_line_endings_and_optional_macros(self):
        ident = self.issue("a")
        skill = Path(self.store.plan["skill_root"])
        original = (skill / "SKILL.md").read_bytes()
        (skill / "SKILL.md").write_bytes(original.replace(b"\r\n", b"\n"))
        with self.assertRaises(ValueError):
            self.store.validate_arm("a", ident, allow_component_fixture=True)
        (skill / "SKILL.md").write_bytes(original)
        self.assertEqual(skill_revision(skill), self.store.plan["skill_revision_sha256"])
        (skill / "macros.json").write_bytes(b'{"macros":{"new":{}}}\n')
        self.assertNotEqual(skill_revision(skill), self.store.plan["skill_revision_sha256"])

    def test_legacy_golden_turn_receipts_cannot_be_upgraded(self):
        (self.store.root / "a.commit.json").write_bytes(encode([{"generated_token_count": 5}]))
        with self.assertRaises(ValueError):
            self.store.validate_arm("a", "f"*64, allow_component_fixture=True)

    def test_bad_owner_pin_and_double_issuance_fail(self):
        with self.assertRaises(ValueError):
            OwnerStore(self.store.root, "f"*64)
        self.issue("a")
        with self.assertRaises(ValueError):
            self.issue("a")


if __name__ == "__main__":
    print("retained_component_fixture_root=" + str(BASE))
    unittest.main()
