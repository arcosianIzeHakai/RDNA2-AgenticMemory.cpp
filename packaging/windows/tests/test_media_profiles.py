import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("media_validator", ROOT / "packaging/windows/validate_media_profiles.py")
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)


class MediaProfileTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "packaging/windows/examples/media-profiles.example.json").read_bytes())

    def test_example_and_zero_disabled(self):
        self.assertEqual(validator.validate(self.config), [])
        self.config["profiles"][0]["cache"]["mode"] = "memory"
        self.assertTrue(validator.validate(self.config))
        self.config["profiles"][0]["cache"]["conditioning_cache_size"] = 2
        self.assertEqual(validator.validate(self.config), [])

    def test_reject_wrong_backend_and_duplicate_ids(self):
        self.config["profiles"][1]["id"] = self.config["profiles"][0]["id"]
        self.config["profiles"][0]["backend"] = "vulkan"
        errors = validator.validate(self.config)
        self.assertTrue(any("unique" in e for e in errors))
        self.assertTrue(any("hip" in e for e in errors))

    def test_persistent_requires_absolute_directory_and_allows_zero_ram(self):
        cache = self.config["profiles"][0]["cache"]
        cache.update(mode="persistent", conditioning_cache_size=0)
        self.assertTrue(validator.validate(self.config))
        cache["cache_dir"] = "relative-cache"
        self.assertTrue(validator.validate(self.config))
        cache["cache_dir"] = r"D:\\Codex\\work\\conditioning-cache"
        self.assertEqual(validator.validate(self.config), [])
        cache["conditioning_cache_size"] = 4
        self.assertEqual(validator.validate(self.config), [])

    def test_optional_defaults(self):
        self.config["profiles"][0]["defaults"] = {}
        self.assertEqual(validator.validate(self.config), [])
        self.config["profiles"][0]["defaults"] = {
            "cache": {"mode": "easycache", "reuse_threshold": 1.0, "start_percent": 0.0, "end_percent": 1.0},
            "checkpoint": False, "resume": False,
        }
        self.assertEqual(validator.validate(self.config), [])
        self.config["profiles"][0]["defaults"] = {
            "cache": {"mode": "disabled"}, "checkpoint": True, "resume": False,
        }
        self.assertEqual(validator.validate(self.config), [])
        self.config["profiles"][0]["defaults"]["cache"] = {"mode": "bogus"}
        self.assertTrue(any("cache.mode" in e for e in validator.validate(self.config)))
        self.config["profiles"][0]["defaults"]["cache"] = {"mode": "easycache", "unknown": 1}
        self.assertTrue(any("unsupported" in e for e in validator.validate(self.config)))
        self.config["profiles"][0]["defaults"]["cache"] = {"mode": "easycache"}
        self.config["profiles"][0]["defaults"]["checkpoint"] = 1
        self.assertTrue(any("checkpoint" in e for e in validator.validate(self.config)))
        self.config["profiles"][0]["defaults"]["checkpoint"] = True
        self.assertTrue(any("cannot be combined" in e for e in validator.validate(self.config)))
        self.config["profiles"][0]["defaults"]["cache"] = {"mode": "disabled"}
        self.assertEqual(validator.validate(self.config), [])

    def test_model_catalog_covers_all_families(self):
        catalog = json.loads((ROOT / "packaging/windows/config/media-model-catalog.json").read_bytes())
        self.assertEqual(validator.validate_model_catalog(catalog), [])
        self.assertEqual({b["family"] for b in catalog["bundles"]}, set(validator.FAMILY_SCHEMAS))
        bad = json.loads(json.dumps(catalog))
        bad["bundles"][0]["components"] = []
        self.assertTrue(validator.validate_model_catalog(bad))
        bad = json.loads(json.dumps(catalog))
        bad["bundles"][0]["family"] = "bogus"
        self.assertTrue(validator.validate_model_catalog(bad))

    def test_queue_retention_limits_and_placement_validation(self):
        self.config["queue"] = {"max_jobs": 16}
        self.config["retention"] = {"max_jobs": 200, "max_age_hours": 72, "max_total_bytes": 1 << 30}
        self.config["limits"] = {"max_output_bytes_per_job": 1 << 30, "min_free_disk_bytes": 1 << 20}
        self.config["profiles"][0]["placement"] = {
            "params_backend": "diffusion=disk,te=disk", "max_vram_bytes": 16106127360,
            "max_ram_bytes": 6442450944, "segmented_compute": "on",
            "disable_prefetch": False, "enable_mmap": False, "auto_fit": False,
        }
        self.assertEqual(validator.validate(self.config), [])
        self.config["queue"]["max_jobs"] = 999
        self.config["limits"]["max_reference_upload_bytes"] = 0
        self.assertEqual(validator.validate(self.config), [])
        self.config["queue"]["max_jobs"] = -1
        self.config["retention"]["max_age_hours"] = -1
        self.config["limits"]["max_reference_upload_bytes"] = -1
        self.config["limits"]["bogus"] = 1
        self.config["profiles"][0]["placement"]["segmented_compute"] = "sometimes"
        errors = validator.validate(self.config)
        self.assertTrue(any("queue.max_jobs" in e for e in errors))
        self.assertTrue(any("max_reference_upload_bytes" in e for e in errors))
        self.assertTrue(any("max_age_hours" in e for e in errors))
        self.assertTrue(any("limits.bogus" in e for e in errors))
        self.assertTrue(any("segmented_compute" in e for e in errors))

    def test_all_six_capabilities_and_audio_example(self):
        audio_example = ROOT / "packaging/windows/config/audio-profiles.example.json"
        if audio_example.is_file():
            audio_cfg = json.loads(audio_example.read_bytes())
            self.assertEqual(validator.validate(audio_cfg), [])
        full = {
            "version": 1,
            "worker_path": "bin/rdna2-media-worker.exe",
            "audio_worker_path": "bin/rdna2-audio-worker.exe",
            "output_root": "user-data/media-output",
            "profiles": [
                {"id": "img", "kind": "image", "family": "flux2", "capabilities": ["image"],
                 "backend": "hip", "architecture": "gfx1030", "device": 0, "weight_format": "q8",
                 "diffusion_path": "D:/m/f.gguf", "encoder_path": "D:/m/q.gguf", "vae_path": "D:/m/v.safetensors"},
                {"id": "vid", "kind": "video", "family": "wan_ti2v", "capabilities": ["video"],
                 "backend": "hip", "architecture": "gfx1030", "device": 0, "weight_format": "q8",
                 "diffusion_path": "D:/m/w.gguf", "encoder_path": "D:/m/u.gguf", "vae_path": "D:/m/wv.safetensors"},
                {"id": "s2v", "kind": "video", "family": "wan_s2v", "capabilities": ["video_audio_conditioned"],
                 "backend": "hip", "architecture": "gfx1030", "device": 0, "weight_format": "q8",
                 "diffusion_path": "D:/m/s.gguf", "encoder_path": "D:/m/u.gguf", "vae_path": "D:/m/wv21.safetensors",
                 "audio_encoder_path": "D:/m/w2v.safetensors"},
                {"id": "ltx", "kind": "video", "family": "ltx2", "capabilities": ["video_audio_joint"],
                 "backend": "hip", "architecture": "gfx1030", "device": 0, "weight_format": "q8",
                 "diffusion_path": "D:/m/l.gguf", "encoder_path": "D:/m/g.gguf", "vae_path": "D:/m/lv.safetensors",
                 "audio_vae_path": "D:/m/la.safetensors", "embeddings_connectors_path": "D:/m/lc.safetensors"},
                {"id": "aud", "kind": "audio", "family": "stable_audio", "task": "gen", "capabilities": ["audio"],
                 "backend": "hip", "architecture": "gfx1030", "device": 0, "weight_format": "q8",
                 "model_path": "D:/m/sa3.gguf"},
                {"id": "tts", "kind": "speech", "family": "qwen3_tts", "task": "tts", "capabilities": ["speech"],
                 "backend": "hip", "architecture": "gfx1030", "device": 0, "weight_format": "q8",
                 "model_path": "D:/m/tts.gguf"},
            ],
        }
        self.assertEqual(validator.validate(full), [])
        # Empty seeded config is valid.
        self.assertEqual(validator.validate({
            "version": 1, "worker_path": "bin/rdna2-media-worker.exe",
            "audio_worker_path": "bin/rdna2-audio-worker.exe",
            "output_root": "user-data/media-output", "profiles": [],
        }), [])
        # Missing required S2V audio_encoder_path must fail.
        bad_s2v = json.loads(json.dumps(full))
        del bad_s2v["profiles"][2]["audio_encoder_path"]
        self.assertTrue(any("audio_encoder_path" in e for e in validator.validate(bad_s2v)))
        # Missing required LTX embeddings_connectors_path must fail.
        bad_ltx = json.loads(json.dumps(full))
        del bad_ltx["profiles"][3]["embeddings_connectors_path"]
        self.assertTrue(any("embeddings_connectors_path" in e for e in validator.validate(bad_ltx)))
        # Wrong task for speech must fail.
        bad_tts = json.loads(json.dumps(full))
        bad_tts["profiles"][5]["task"] = "gen"
        self.assertTrue(any("task" in e for e in validator.validate(bad_tts)))
        # Wrong family for kind must fail.
        bad_fam = json.loads(json.dumps(full))
        bad_fam["profiles"][0]["family"] = "stable_audio"
        self.assertTrue(any("family" in e for e in validator.validate(bad_fam)))
        # Kokoro must use the registered C API family name "kokoro_tts", not "kokoro".
        good_kokoro = json.loads(json.dumps(full))
        good_kokoro["profiles"][5]["family"] = "kokoro_tts"
        self.assertEqual(validator.validate(good_kokoro), [])
        bad_kokoro = json.loads(json.dumps(full))
        bad_kokoro["profiles"][5]["family"] = "kokoro"
        self.assertTrue(any("family" in e for e in validator.validate(bad_kokoro)))


if __name__ == "__main__":
    unittest.main()
