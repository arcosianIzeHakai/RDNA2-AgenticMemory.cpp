import importlib.util
from argparse import Namespace
import json
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest


MODULE_PATH = Path(__file__).resolve().parents[2] / "packaging" / "windows" / "refresh-policy.py"
SPEC = importlib.util.spec_from_file_location("rdna2_refresh_policy", MODULE_PATH)
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


class PolicyRefreshTests(unittest.TestCase):
    @staticmethod
    def _write_gguf(path, architecture, context=0, general_type=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [("general.architecture", 8, architecture)]
        if context:
            fields.append((f"{architecture}.context_length", 4, context))
        if general_type:
            fields.append(("general.type", 8, general_type))
        with path.open("wb") as stream:
            stream.write(b"GGUF")
            stream.write(struct.pack("<IQQ", 3, 0, len(fields)))
            for key, kind, value in fields:
                encoded = key.encode("utf-8")
                stream.write(struct.pack("<Q", len(encoded)))
                stream.write(encoded)
                stream.write(struct.pack("<I", kind))
                if kind == 8:
                    encoded = value.encode("utf-8")
                    stream.write(struct.pack("<Q", len(encoded)))
                    stream.write(encoded)
                else:
                    stream.write(struct.pack("<I", value))
            padding = (-stream.tell()) % 32
            if padding:
                stream.write(b"\0" * padding)

    def test_local_catalog_scans_metadata_and_skips_auxiliary_or_incomplete_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            model = root / "Nested" / "Test-Model-Q8_0.gguf"
            projector = root / "Nested" / "Test-Model.mmproj-Q8_0.gguf"
            bf16_model = root / "Qwen3.5-9B.Q8_0.gguf"
            bf16_projector = root / "Qwen3.5-9B.BF16-mmproj.gguf"
            orphan_projector = root / "mmproj-BF16.gguf"
            split_first = root / "Split" / "split-00001-of-00002.gguf"
            split_second = root / "Split" / "split-00002-of-00002.gguf"
            incomplete = root / "Split" / "incomplete-00001-of-00002.gguf"
            draft = root / "draft-model.gguf"
            self._write_gguf(model, "qwen35", 262144)
            self._write_gguf(projector, "clip")
            self._write_gguf(bf16_model, "qwen35", 262144)
            self._write_gguf(bf16_projector, "clip")
            self._write_gguf(orphan_projector, "clip")
            self._write_gguf(split_first, "llama", 32768)
            self._write_gguf(split_second, "llama", 32768)
            self._write_gguf(incomplete, "llama", 32768)
            self._write_gguf(draft, "llama", 32768, "draft")
            (root / "unfinished.gguf.part").write_bytes(b"partial")

            models, report = POLICY.discover_local_models(root, POLICY.Facts(Path(temporary) / "facts.json"))

            self.assertEqual({item["model_id"] for item in models}, {
                "Nested/Test-Model-Q8_0.gguf", "Qwen3.5-9B.Q8_0.gguf",
                "Split/split-00001-of-00002.gguf",
            })
            vision_model = next(item for item in models if item["model_id"].startswith("Nested/"))
            self.assertEqual(vision_model["projector_path"], str(projector.resolve()))
            self.assertTrue(vision_model["registry"]["purpose"]["vision"])
            bf16_vision = next(item for item in models if item["model_id"] == "Qwen3.5-9B.Q8_0.gguf")
            self.assertEqual(bf16_vision["projector_path"], str(bf16_projector.resolve()))
            self.assertTrue(bf16_vision["registry"]["purpose"]["vision"])
            split_model = next(item for item in models if item["model_id"].startswith("Split/"))
            self.assertIsNone(split_model["projector_path"])
            self.assertTrue(any(row["reason"] == "incomplete_split_set" for row in report["skipped"]))

    def test_empty_msty_registry_is_populated_additively_from_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "msty.db"
            db = sqlite3.connect(database)
            try:
                db.execute("CREATE TABLE languageModelsProviders(id TEXT, providerId TEXT, models TEXT)")
                db.execute("INSERT INTO languageModelsProviders VALUES(?,?,?)",
                           ("provider-id", "llamacpp", "[]"))
                db.commit()
            finally:
                db.close()
            model = {"registry": {"id": "new-model.gguf", "maxContextSize": 32768,
                                   "purpose": {"text": True}}}

            merged = POLICY.merge_discovered_models(Namespace(database=database), [model])

            self.assertEqual(set(merged), {"new-model.gguf"})
            db = sqlite3.connect(database)
            try:
                stored = json.loads(db.execute(
                    "SELECT models FROM languageModelsProviders WHERE providerId='llamacpp'").fetchone()[0])
            finally:
                db.close()
            self.assertEqual(stored[0]["id"], "new-model.gguf")
            self.assertEqual(stored[0]["maxContextSize"], 32768)

    def test_namespaced_ids_are_safe(self):
        self.assertTrue(POLICY.valid_model_id(
            "LocalModelExplorer-2026-12-05/01-Mellum-Q6_K/model-Q6_K.gguf"))
        self.assertTrue(POLICY.valid_model_id("plain-model.gguf"))
        for model_id in ("", "/model.gguf", "../model.gguf", "a//model.gguf",
                         "a/../model.gguf", "a/./model.gguf", "a/model.gguf/",
                         "C:model.gguf", "a\\model.gguf", "bad\nname"):
            with self.subTest(model_id=model_id):
                self.assertFalse(POLICY.valid_model_id(model_id))

    def test_schema_and_model_local_quota(self):
        policy = POLICY.policy_base(Path("D:/Codex/rdna2-policy-test"))
        self.assertEqual(policy["schema"], 4)
        self.assertEqual(policy["max_file_bytes"], 0)
        self.assertEqual(policy["max_model_bytes"], 0)
        self.assertEqual(policy["reserve_disk_bytes"], 0)

    def test_policy_refresh_preserves_explicit_caps_and_legacy_reserve(self):
        policy = POLICY.policy_base(Path("D:/Codex/rdna2-policy-test"))
        policy["entries"] = [{"model_id": "model-a", "max_model_bytes": 0}]
        args = Namespace(max_file_bytes=None, max_model_bytes=None, reserve_disk_bytes=None)
        old = {"schema": 4, "entries": [{"model_id": "model-a", "max_model_bytes": 1234}],
               "max_file_bytes": 2345, "max_model_bytes": 3456}
        POLICY.apply_policy_limits(policy, args, old)
        self.assertEqual(policy["max_file_bytes"], 2345)
        self.assertEqual(policy["max_model_bytes"], 3456)
        self.assertEqual(policy["entries"][0]["max_model_bytes"], 1234)
        self.assertEqual(policy["reserve_disk_bytes"], POLICY.LEGACY_DISK_RESERVE_BYTES)

    def test_policy_refresh_explicit_override_including_zero(self):
        policy = POLICY.policy_base(Path("D:/Codex/rdna2-policy-test"))
        policy["entries"] = [{"model_id": "model-a", "max_model_bytes": 55}]
        args = Namespace(max_file_bytes=0, max_model_bytes=0, reserve_disk_bytes=0)
        POLICY.apply_policy_limits(policy, args, {"schema": 4, "entries": [], "max_file_bytes": 100,
                                                   "max_model_bytes": 200, "reserve_disk_bytes": 300})
        self.assertEqual(policy["max_file_bytes"], 0)
        self.assertEqual(policy["max_model_bytes"], 0)
        self.assertEqual(policy["entries"][0]["max_model_bytes"], 0)
        self.assertEqual(policy["reserve_disk_bytes"], 0)

    def test_launcher_path_defaults(self):
        args = POLICY.apply_path_defaults(
            Namespace(runtime_dir=Path("D:/Msty/runtimes/test"), profiles=None,
                      database=None, preset_file=None, native_config=None,
                      output=None, facts_cache=None, cache_dir=None),
            {"APPDATA": "C:/Users/test/AppData/Roaming"},
        )
        self.assertEqual(args.profiles, Path("D:/Msty/profiles.json"))
        self.assertEqual(args.database, Path("C:/Users/test/AppData/Roaming/MstyStudio/data/workspaces/default/msty.cloud.db"))
        self.assertEqual(args.output, Path("D:/Msty/auto-ssd-cache/policy.json"))

    def test_native_context_envelope(self):
        values = {"c": "2350000", "np": "1", "cache-type-k": "q8_0",
                  "cache-type-v": "q8_0", "threads": "8", "threads-batch": "8",
                  "image-max-tokens": "512", "n-gpu-layers": "99",
                  "load-mode": "dio", "flash-attn": "on"}
        config = POLICY.config_for(values, {})
        self.assertEqual(config["n_ctx"], 2_350_000)
        self.assertEqual(config["n_ctx_allocated"], 2_350_080)
        self.assertEqual(config["n_ctx_checkpoints"], 32)
        self.assertEqual(config["checkpoint_min_step"], 8192)
        values["ctx-checkpoints"] = "0"
        self.assertEqual(POLICY.config_for(values, {})["n_ctx_checkpoints"], 32)
        values["c"] = str(POLICY.MAX_CONTEXT_TOKENS + 1)
        with self.assertRaises(ValueError):
            POLICY.config_for(values, {})


if __name__ == "__main__":
    unittest.main()
