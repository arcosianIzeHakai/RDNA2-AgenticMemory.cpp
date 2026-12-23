"""Pinned qualification preflight and receipt enforcement; no inference."""
import copy
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import runpy
import unittest
from unittest.mock import patch

from golden_trace_gate import digest, input_digest
from qualify_setting_experiment import archive_seed_hash, file_hash, load_qualification, qualify_manifest, worker_log_settings
from test_run_setting_experiment import trial


def bundle_fixture(root):
    runtime = root / "runtime"
    runtime.mkdir()
    (runtime / "server.exe").write_bytes(b"fixture executable")
    (runtime / "backend.dll").write_bytes(b"fixture dependency")
    (root / "model.gguf").write_bytes(b"fixture model bytes; never loaded")
    (root / "template.jinja").write_bytes(b"fixture template")
    seed = root / "seed"
    seed.mkdir()
    (seed / "archive.sqlite").write_bytes(b"fixture seed bytes")
    reference, plan = trial()
    reference["settings"].pop("temperature")
    reference["settings"]["allowed_finish_reasons"] = ["stop", "tool_calls"]
    reference["settings"].update(n_threads=2, slot_context=32768, flash_attention=True,
                                 n_gpu_layers=0, n_batch=128, n_parallel=1,
                                 fixture_context_metadata_override=262144)
    reference["settings"]["template_sha256"] = file_hash(root / "template.jinja")
    reference["provenance"].update(build_sha256=file_hash(runtime / "server.exe"),
                                    model_sha256=file_hash(root / "model.gguf"))
    plan.update(baseline_settings=copy.deepcopy(reference["settings"]),
                candidate_settings={**copy.deepcopy(reference["settings"]), "n_ubatch": 128})
    def save(name, value):
        path = root / name
        path.write_bytes((json.dumps(value, indent=2) + "\n").encode())
        return {"path": name, "sha256": file_hash(path)}
    ref_pin = save("reference.json", reference)
    plan["reference_sha256"] = ref_pin["sha256"]
    approval = {"schema": 1, "model_sha256": reference["provenance"]["model_sha256"],
                "settings_sha256": digest(reference["settings"]), "cases": [
                    {"id": case["id"], "inputs_sha256": input_digest(case["turns"])} for case in reference["cases"]]}
    receipts, seeds = [], {}
    for case in reference["cases"]:
        turns = [(i, turn) for i, turn in enumerate(case["turns"]) if turn["role"] == "assistant"]
        seeds[case["id"]] = [None] + [{"path": "seed", "sha256": archive_seed_hash(seed)} for _ in turns[1:]]
        for index, turn in turns:
            receipts.append({"case_id": case["id"], "turn_index": index, "request_sha256": "a" * 64,
                             "rendered_prompt_sha256": "b" * 64, "generated_tokens_sha256": digest(turn["token_ids"]),
                             "generated_token_count": len(turn["token_ids"]), "prompt_token_count": 20,
                             "cached_token_count": 0})
    worker = {"n_ctx": 262144, "n_ctx_slot": 32768, "n_batch": 128, "n_ubatch": 64,
              "n_seq_max": 1, "n_threads": 2, "flash_attention": True,
              "kv_k": "q8_0", "kv_v": "q8_0", "kv_device": "CPU"}
    bundle = {"schema": 1, "reference": ref_pin, "golden_manifest": save("golden.json", approval),
              "reference_receipts": save("receipts.json", receipts), "plan": save("plan.json", plan),
              "server": {"path": "runtime/server.exe", "files": {
                  path.name: file_hash(path) for path in runtime.iterdir()}},
              "model": {"path": "model.gguf", "sha256": file_hash(root / "model.gguf")},
              "template": {"path": "template.jinja", "sha256": file_hash(root / "template.jinja")},
              "session_namespace": "c" * 64, "seeds": seeds,
              "worker_settings": {"baseline": worker, "candidate": {**worker, "n_ubatch": 128}}}
    save("qualification.json", bundle)
    return bundle, reference["settings"]["tokenizer_sha256"]


class QualificationManifestTest(unittest.TestCase):
    def test_pinned_reference_wrapper_rejects_render_token_cache_and_wire_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, tokenizer = bundle_fixture(root)
            path = root / "receipts.json"
            receipts = json.loads(path.read_bytes())
            body, session = {"messages": []}, "original-session"
            receipts[0].update(request_sha256=digest({"body": body, "conversation_id": session}),
                               rendered_prompt_sha256=digest("exact rendered prompt"))
            path.write_bytes(json.dumps(receipts).encode())
            bundle["reference_receipts"]["sha256"] = file_hash(path)
            manifest = root / "qualification.json"
            manifest.write_bytes(json.dumps(bundle).encode())
            response = {"__verbose": {"prompt": "exact rendered prompt", "tokens": [1, 2]},
                        "usage": {"prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 0}}}
            @contextmanager
            def factory(*_):
                yield lambda *_: copy.deepcopy(response), "a" * 64
            def simulated_runner(*args, turn_clients, session_namespace):
                self.assertEqual(session_namespace, bundle["session_namespace"])
                with turn_clients["baseline"]("fixture-0", 0) as (invoke, _):
                    self.assertEqual(invoke(body, session), response)
                    for field in ("prompt", "tokens", "cache", "wire"):
                        original = copy.deepcopy(response)
                        if field == "prompt": response["__verbose"]["prompt"] += " changed"
                        if field == "tokens": response["__verbose"]["tokens"] = [2, 1]
                        if field == "cache": response["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
                        with self.assertRaises(ValueError):
                            invoke({"messages": ["changed"]} if field == "wire" else body, session)
                        response.clear()
                        response.update(original)
                return {"passed": False, "selected": None, "quality_pairs": 0, "eligible_pairs": 0}
            with patch("qualify_setting_experiment.tokenizer_hash", return_value=tokenizer), \
                    patch("qualify_setting_experiment.seeded_turn_clients", return_value={"baseline": factory, "candidate": factory}), \
                    patch("qualify_setting_experiment.run_experiment", side_effect=simulated_runner), \
                    patch("qualify_setting_experiment.subprocess.Popen", side_effect=AssertionError("no inference")):
                result = qualify_manifest(manifest, file_hash(manifest), root / "output")
            self.assertFalse(result["passed"])
            self.assertIsNone(result["selected"])
            self.assertFalse(result["deployment_performed"])

    def test_read_only_preflight_then_dependency_and_approval_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, tokenizer = bundle_fixture(root)
            manifest = root / "qualification.json"
            approved = file_hash(manifest)
            with patch("qualify_setting_experiment.tokenizer_hash", return_value=tokenizer), \
                    patch("qualify_setting_experiment.subprocess.Popen", side_effect=AssertionError("no inference")):
                result = qualify_manifest(manifest, approved, check_only=True)
                self.assertTrue(result["passed"])
                self.assertFalse(result["inference_executed"])
                self.assertEqual(result["cases"], 24)
                output = io.StringIO()
                with patch("qualify_golden_recorder.tokenizer_hash", return_value=tokenizer), \
                        patch("sys.argv", ["qualify_setting_experiment.py", "--qualification-manifest",
                                           str(manifest), "--qualification-manifest-sha256", approved,
                                           "--check-only"]), redirect_stdout(output):
                    with self.assertRaises(SystemExit) as stopped:
                        runpy.run_path(str(Path(__file__).with_name("qualify_setting_experiment.py")), run_name="__main__")
                    self.assertEqual(stopped.exception.code, 0)
                self.assertFalse(json.loads(output.getvalue())["inference_executed"])
                with self.assertRaises(ValueError):
                    load_qualification(manifest, "0" * 64)
                (root / "runtime" / "backend.dll").write_bytes(b"changed dependency")
                with self.assertRaises(ValueError):
                    load_qualification(manifest, approved)

    def test_receipt_cache_and_source_changes_cannot_qualify(self):
        for change in ("missing_cache", "warm_cache", "token_hash", "seed"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                bundle, tokenizer = bundle_fixture(root)
                if change == "seed":
                    (root / "seed" / "archive.sqlite").write_bytes(b"changed source")
                else:
                    path = root / "receipts.json"
                    receipts = json.loads(path.read_bytes())
                    if change == "missing_cache":
                        del receipts[0]["cached_token_count"]
                    elif change == "warm_cache":
                        receipts[0]["cached_token_count"] = 1
                    else:
                        receipts[0]["generated_tokens_sha256"] = "0" * 64
                    path.write_bytes(json.dumps(receipts).encode())
                    bundle["reference_receipts"]["sha256"] = file_hash(path)
                    (root / "qualification.json").write_bytes(json.dumps(bundle).encode())
                with patch("qualify_setting_experiment.tokenizer_hash", return_value=tokenizer):
                    with self.assertRaises(ValueError):
                        load_qualification(root / "qualification.json", file_hash(root / "qualification.json"))

    def test_runtime_slot_context_is_not_requested_context(self):
        log = """llama_context: n_ctx = 65536
n_ctx_slot = 32768
n_batch = 128
n_ubatch = 64
n_seq_max = 1
n_threads = 2
flash_attn = enabled
CPU KV buffer size = 408 MiB
K (q8_0): 204 MiB, V (q8_0): 204 MiB
"""
        actual = worker_log_settings(log)
        self.assertEqual(actual["n_ctx"], 65536)
        self.assertEqual(actual["n_ctx_slot"], 32768)
        with self.assertRaises(ValueError):
            worker_log_settings(log.replace("n_ctx_slot = 32768\n", ""))


if __name__ == "__main__":
    unittest.main()
