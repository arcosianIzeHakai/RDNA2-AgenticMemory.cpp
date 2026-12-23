import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from generate_prompt_candidate import prepare
from test_select_prompt_revision import dataset


class CandidatePlanTest(unittest.TestCase):
    def test_cli_records_actual_cache_receipts_and_refuses_existing_receipt_output(self):
        import generate_prompt_candidate as generator
        from test_capture_golden_trace import reference, reply
        plan = reference()
        calls = [{"id": "actual-call", "type": "function", "function": {
            "name": "fixture_read", "arguments": '{"id":0,"part":0}'}}]
        responses = iter([reply(None, [1, 2], calls), reply("Read.", [3]), reply("Answer.", [4])])
        def invoke(*_):
            response = next(responses)
            response["__verbose"]["prompt"] = "actual private rendered prompt"
            response["usage"].update(prompt_tokens=20, prompt_tokens_details={"cached_tokens": 7})
            return response
        with tempfile.TemporaryDirectory(dir="D:/Codex/work") as temp:
            root = Path(temp)
            paths = {name: root / (name + ".json") for name in ("baseline", "manifest", "prompt", "output", "receipts")}
            paths["baseline"].write_text(json.dumps(plan), encoding="utf-8")
            paths["manifest"].write_text("{}", encoding="utf-8")
            paths["prompt"].write_text("reviewed", encoding="utf-8")
            argv = ["generator", "--url", "http://127.0.0.1:8080/v1/chat/completions"]
            for name, path in paths.items():
                argv += ["--" + name, str(path)]
            for name in ("baseline", "manifest"):
                argv += ["--" + name + "-sha256", hashlib.sha256(paths[name].read_bytes()).hexdigest()]
            with patch("sys.argv", argv), patch.object(generator, "prepare", return_value=plan), patch.object(generator, "loopback_client", return_value=invoke) as client:
                self.assertEqual(generator.main(), 0)
                receipts = json.loads(paths["receipts"].read_bytes())
                self.assertEqual([r["cached_token_count"] for r in receipts], [7, 7, 7])
                self.assertNotIn("actual private rendered prompt", paths["receipts"].read_text())
                original = paths["receipts"].read_bytes()
                argv[argv.index(str(paths["output"]))] = str(root / "other.json")
                self.assertEqual(generator.main(), 1)
                self.assertEqual(client.call_count, 1)
                self.assertEqual(paths["receipts"].read_bytes(), original)

    def test_exact_pinned_prompt_and_inputs(self):
        base, _, manifest = dataset()
        base["settings"]["request"] = {"max_tokens": 32}
        from golden_trace_gate import digest
        manifest["settings_sha256"] = digest(base["settings"])
        plan = prepare(base, manifest, "New private prompt")
        self.assertEqual(plan["cases"][0]["turns"][0]["text"], "New private prompt")
        self.assertEqual(base["cases"][0]["turns"][0]["text"], "Old private prompt")
        self.assertEqual(plan["cases"][0]["turns"][1:], base["cases"][0]["turns"][1:])
        with self.assertRaises(ValueError):
            prepare(base, manifest, "Unreviewed prompt")

    def test_rejects_changed_input_and_unbounded_request(self):
        base, _, manifest = dataset()
        base["settings"]["request"] = {"max_tokens": 32}
        from golden_trace_gate import digest
        manifest["settings_sha256"] = digest(base["settings"])
        changed = copy.deepcopy(base)
        changed["cases"][0]["turns"][1]["text"] = "changed"
        with self.assertRaises(ValueError):
            prepare(changed, manifest, "New private prompt")
        base["settings"]["request"]["max_tokens"] = 100000
        manifest["settings_sha256"] = digest(base["settings"])
        with self.assertRaises(ValueError):
            prepare(base, manifest, "New private prompt")


if __name__ == "__main__":
    unittest.main()
