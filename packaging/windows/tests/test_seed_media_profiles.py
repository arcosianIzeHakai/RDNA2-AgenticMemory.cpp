# SPDX-License-Identifier: MIT
"""Lane H2 - local media-profile seeding in create_portable_release.py.

seed_local_media_profiles scans the device roots (LLAMA_RUNTIME_MODELS_DIR
else D:\\models, plus the package models/ dir) and seeds only complete
catalog bundles into the staged user-data/workspace/media-profiles.json;
incomplete bundles are counted, never seeded.
"""
import importlib.util
import json
import os
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
spec = importlib.util.spec_from_file_location(
    "create_portable_release", HERE.parent / "create_portable_release.py")
creator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(creator)

vspec = importlib.util.spec_from_file_location(
    "validate_media_profiles", HERE.parent / "validate_media_profiles.py")
validator = importlib.util.module_from_spec(vspec)
vspec.loader.exec_module(validator)


def touch(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"x" * 16)
    return path


def main():
    catalog = json.loads((HERE.parent / "config" / "media-model-catalog.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        device = root / "device-models"
        dest = root / "pkg"
        (dest / "models").mkdir(parents=True)
        # Complete flux2 bundle in the env device root.
        touch(device, "flux2-klein-9b-q8_0.gguf")
        touch(device, "qwen3-encoder-q8_0.gguf")
        touch(device, "flux-vae.safetensors")
        # Qwen-Image primary present but no qwen VAE: incomplete, not seeded.
        touch(device, "qwen-image-diffusion-q8_0.gguf")
        # Single-file audio/speech bundles.
        touch(device, "stable-audio-3-q8_0.gguf")
        touch(device, "kokoro-tts-q8_0.gguf")
        # Excluded-token trap: contains 'vae', must not seed as a diffusion bundle.
        touch(device, "flux-diffusion-vae-trap.gguf")

        previous = os.environ.get("LLAMA_RUNTIME_MODELS_DIR")
        os.environ["LLAMA_RUNTIME_MODELS_DIR"] = str(device)
        try:
            report = creator.seed_local_media_profiles(dest, catalog)
        finally:
            if previous is None:
                os.environ.pop("LLAMA_RUNTIME_MODELS_DIR", None)
            else:
                os.environ["LLAMA_RUNTIME_MODELS_DIR"] = previous

        seeded_path = dest / "user-data" / "workspace" / "media-profiles.json"
        assert seeded_path.is_file(), "seeded media-profiles.json written into staged user-data"
        config = json.loads(seeded_path.read_text(encoding="utf-8"))
        ids = [p["id"] for p in config["profiles"]]

        assert report["seeded"] == ids, report
        assert "flux2-klein-9b-q8_0" in ids, ids
        assert "stable-audio-3-q8_0" in ids, ids
        assert "kokoro-tts-q8_0" in ids, ids
        assert not any("qwen-image" in i or "trap" in i for i in ids), ids
        assert report["incomplete"] >= 1, report

        assert validator.validate(config) == [], validator.validate(config)
        for profile in config["profiles"]:
            assert "label" not in profile and "already_configured" not in profile, profile
            for key, value in profile.items():
                if key.endswith("_path"):
                    assert pathlib.Path(value).is_absolute() and pathlib.Path(value).is_file(), (key, value)

        flux = next(p for p in config["profiles"] if p["family"] == "flux2")
        assert flux["defaults"]["steps"] == 4 and flux["defaults"]["scheduler"] == "flux2", flux
        assert flux["encoder_path"].endswith("qwen3-encoder-q8_0.gguf"), flux

        # Negative: a tampered seeded profile still rejects under the validator.
        tampered = json.loads(json.dumps(config))
        tampered["profiles"][0]["backend"] = "vulkan"
        assert validator.validate(tampered), "tampered backend must reject"

        # Deterministic device-root choice: env root scanned, pkg models present.
        assert str(device.resolve()) in report["roots"], report
        assert str((dest / "models").resolve()) in report["roots"], report

    print("PASS seed_media_profiles")


if __name__ == "__main__":
    main()
