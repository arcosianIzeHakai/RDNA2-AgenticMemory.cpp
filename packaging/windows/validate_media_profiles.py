"""Validate a media profile configuration across all 6 capabilities without loading weights."""
import argparse
import json
import ntpath
from pathlib import Path


STEP_CACHE_MODES = {"disabled", "easycache", "ucache", "dbcache", "taylorseer", "cache_dit", "spectrum"}
STEP_CACHE_KEYS = {
    "mode", "reuse_threshold", "start_percent", "end_percent", "error_decay_rate",
    "use_relative_threshold", "reset_error_on_compute", "fn_compute_blocks", "bn_compute_blocks",
    "residual_diff_threshold", "max_warmup_steps", "max_cached_steps", "max_continuous_cached_steps",
    "taylorseer_n_derivatives", "taylorseer_skip_interval", "scm_mask", "scm_policy_dynamic",
    "spectrum_w", "spectrum_m", "spectrum_lam", "spectrum_window_size", "spectrum_flex_window",
    "spectrum_warmup_steps", "spectrum_stop_percent",
}
ALLOWED_WEIGHT_FORMATS = {"q8", "auto", "safetensors", "mixed"}
FAMILY_SCHEMAS = {
    "flux2": {"kind": "image", "capabilities": ("image",), "required": ("diffusion_path", "encoder_path", "vae_path")},
    "qwen_image": {"kind": "image", "capabilities": ("image",), "required": ("diffusion_path", "encoder_path", "vae_path")},
    "wan_ti2v": {"kind": "video", "capabilities": ("video",), "required": ("diffusion_path", "encoder_path", "vae_path")},
    "wan_s2v": {"kind": "video", "capabilities": ("video_audio_conditioned",), "required": ("diffusion_path", "encoder_path", "vae_path", "audio_encoder_path")},
    "ltx2": {"kind": "video", "capabilities": ("video_audio_joint",), "required": ("diffusion_path", "encoder_path", "vae_path", "audio_vae_path", "embeddings_connectors_path")},
    "stable_audio": {"kind": "audio", "task": "gen", "capabilities": ("audio",), "required": ("model_path",)},
    "qwen3_tts": {"kind": "speech", "task": "tts", "capabilities": ("speech",), "required": ("model_path",)},
    "kokoro_tts": {"kind": "speech", "task": "tts", "capabilities": ("speech",), "required": ("model_path",)},
    "crisperwhisper": {"kind": "stt", "task": "asr", "capabilities": ("stt",), "required": ("model_path",)},
    "canary_asr": {"kind": "stt", "task": "asr", "capabilities": ("stt",), "required": ("model_path",)},
    "kroko_asr": {"kind": "stt", "task": "asr", "capabilities": ("stt",), "required": ("model_path",)},
}
CAPABILITY_KIND = {
    "image": "image",
    "video": "video",
    "video_audio_conditioned": "video",
    "video_audio_joint": "video",
    "audio": "audio",
    "speech": "speech",
    "stt": "stt",
}


def absolute_path(value):
    return isinstance(value, str) and bool(value) and (ntpath.isabs(value) or Path(value).is_absolute())


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def validate(config):
    errors = []
    if not isinstance(config, dict):
        return ["configuration must be an object"]
    if config.get("version") != 1:
        errors.append("version must be 1")
    for key in ("worker_path", "output_root"):
        if not nonempty_string(config.get(key)):
            errors.append(f"{key} must be a non-empty path")
    if "audio_worker_path" in config and not nonempty_string(config.get("audio_worker_path")):
        errors.append("audio_worker_path must be a non-empty path when present")
    if "model_roots" in config:
        mr = config.get("model_roots")
        if not isinstance(mr, list) or not all(absolute_path(x) for x in mr):
            errors.append("model_roots must be an array of absolute paths")
    profiles = config.get("profiles")
    if not isinstance(profiles, list):
        return errors + ["profiles must be an array"]
    ids = set()
    for i, p in enumerate(profiles):
        label = f"profiles[{i}]"
        if not isinstance(p, dict):
            errors.append(f"{label} must be an object")
            continue
        ident = p.get("id")
        if not isinstance(ident, str) or not ident or ident in ids:
            errors.append(f"{label}.id must be nonempty and unique")
        else:
            ids.add(ident)
        kind = p.get("kind")
        if kind not in ("image", "video", "audio", "speech", "stt"):
            errors.append(f"{label}.kind must be image, video, audio, speech, or stt")
            continue
        backend = p.get("backend")
        if backend == "cpu":
            if kind not in ("audio", "speech", "stt"):
                errors.append(f"{label} CPU backend is only supported for audio, speech, and stt")
            if p.get("architecture") not in ("cpu", "gfx1030", None):
                errors.append(f"{label}.architecture must be cpu for CPU backend")
        elif backend != "hip" or p.get("architecture") != "gfx1030":
            errors.append(f"{label} requires hip and gfx1030 (or cpu for audio/speech/stt)")
        if type(p.get("device")) is not int or p["device"] != 0:
            errors.append(f"{label}.device must be 0")
        wfmt = p.get("weight_format", "q8")
        if wfmt not in ALLOWED_WEIGHT_FORMATS:
            errors.append(f"{label}.weight_format must be one of {', '.join(sorted(ALLOWED_WEIGHT_FORMATS))}")

        family = p.get("family")
        if family is not None:
            if not isinstance(family, str) or family.lower() not in FAMILY_SCHEMAS:
                errors.append(f"{label}.family must be one of {', '.join(sorted(FAMILY_SCHEMAS))}")
            else:
                schema = FAMILY_SCHEMAS[family.lower()]
                if schema["kind"] != kind:
                    errors.append(f"{label}.family '{family}' does not match kind '{kind}'")
                if "task" in schema and "task" in p and p["task"] != schema["task"]:
                    errors.append(f"{label}.task must be '{schema['task']}' for family '{family}'")
                for req in schema["required"]:
                    if not absolute_path(p.get(req)):
                        errors.append(f"{label}.{req} must be an explicit absolute path for family '{family}'")

        caps = p.get("capabilities")
        if caps is not None:
            if not isinstance(caps, list) or not caps:
                errors.append(f"{label}.capabilities must be a non-empty array")
            else:
                for c in caps:
                    if not isinstance(c, str) or c not in CAPABILITY_KIND:
                        errors.append(f"{label}.capabilities contains unknown capability: {c}")
                    elif CAPABILITY_KIND[c] != kind:
                        errors.append(f"{label}.capabilities entry '{c}' does not match kind '{kind}'")
                    elif c == "video_audio_conditioned" and not absolute_path(p.get("audio_encoder_path")):
                        errors.append(f"{label}: video_audio_conditioned requires audio_encoder_path")
                    elif c == "video_audio_joint" and (
                        not absolute_path(p.get("audio_vae_path")) or not absolute_path(p.get("embeddings_connectors_path"))
                    ):
                        errors.append(f"{label}: video_audio_joint requires audio_vae_path and embeddings_connectors_path")

        if kind in ("audio", "speech", "stt"):
            expected_task = "gen" if kind == "audio" else ("tts" if kind == "speech" else "asr")
            if "task" in p and p.get("task") != expected_task:
                errors.append(f"{label}.task must be '{expected_task}' for kind '{kind}'")
            if not absolute_path(p.get("model_path")):
                errors.append(f"{label}.model_path must be an explicit absolute path")
        else:
            for key in ("diffusion_path", "encoder_path", "vae_path"):
                if not absolute_path(p.get(key)):
                    errors.append(f"{label}.{key} must be an explicit absolute path")
            for key in ("audio_encoder_path", "audio_vae_path", "embeddings_connectors_path"):
                if key in p and p[key] not in (None, "") and not absolute_path(p[key]):
                    errors.append(f"{label}.{key} must be an explicit absolute path when set")
            if "cache" in p:
                cache = p.get("cache")
                if not isinstance(cache, dict) or cache.get("mode") not in ("disabled", "memory", "persistent"):
                    errors.append(f"{label}.cache.mode must be disabled, memory or persistent")
                else:
                    size = cache.get("conditioning_cache_size", 0)
                    if type(size) is not int or size < 0:
                        errors.append(f"{label}.cache.conditioning_cache_size must be a nonnegative integer")
                    elif cache["mode"] == "disabled" and size != 0:
                        errors.append(f"{label}: disabled cache requires conditioning_cache_size 0")
                    elif cache["mode"] == "memory" and size == 0:
                        errors.append(f"{label}: memory cache requires positive conditioning_cache_size")
                    if cache["mode"] == "persistent" and not absolute_path(cache.get("cache_dir")):
                        errors.append(f"{label}.cache.cache_dir must be an explicit absolute path")

        defaults = p.get("defaults", {})
        if not isinstance(defaults, dict):
            errors.append(f"{label}.defaults must be an object")
        else:
            for key in ("width", "height", "steps", "video_frames"):
                if key in defaults and (type(defaults[key]) is not int or defaults[key] <= 0):
                    errors.append(f"{label}.defaults.{key} must be a positive integer")
            for key in ("fps", "guidance", "duration_seconds"):
                if key in defaults and (type(defaults[key]) not in (int, float) or defaults[key] <= 0):
                    errors.append(f"{label}.defaults.{key} must be positive")
            step_cache = defaults.get("cache")
            if step_cache is not None:
                if not isinstance(step_cache, dict):
                    errors.append(f"{label}.defaults.cache must be an object")
                else:
                    if step_cache.get("mode") not in STEP_CACHE_MODES:
                        errors.append(f"{label}.defaults.cache.mode must be one of {', '.join(sorted(STEP_CACHE_MODES))}")
                    for key in step_cache:
                        if key not in STEP_CACHE_KEYS:
                            errors.append(f"{label}.defaults.cache.{key} is unsupported")
            for key in ("checkpoint", "resume"):
                if key in defaults and not isinstance(defaults[key], bool):
                    errors.append(f"{label}.defaults.{key} must be a boolean")
            if isinstance(step_cache, dict) and step_cache.get("mode", "disabled") != "disabled" and (
                    defaults.get("checkpoint") is True or defaults.get("resume") is True):
                errors.append(f"{label}.defaults: checkpoint/resume cannot be combined with a diffusion-step cache")
        if "placement" in p:
            placement = p.get("placement")
            if not isinstance(placement, dict):
                errors.append(f"{label}.placement must be an object")
            else:
                allowed = {"params_backend", "max_vram_bytes", "max_ram_bytes", "segmented_compute",
                           "disable_prefetch", "enable_mmap", "auto_fit"}
                for key in placement:
                    if key not in allowed:
                        errors.append(f"{label}.placement.{key} is unsupported")
                if "params_backend" in placement and not isinstance(placement["params_backend"], str):
                    errors.append(f"{label}.placement.params_backend must be a string")
                if "segmented_compute" in placement and placement["segmented_compute"] not in ("auto", "on", "off"):
                    errors.append(f"{label}.placement.segmented_compute must be auto, on, or off")
                for key in ("disable_prefetch", "enable_mmap", "auto_fit"):
                    if key in placement and not isinstance(placement[key], bool):
                        errors.append(f"{label}.placement.{key} must be a boolean")
                for key in ("max_vram_bytes", "max_ram_bytes"):
                    if key in placement and (type(placement[key]) is not int or placement[key] < 0):
                        errors.append(f"{label}.placement.{key} must be a nonnegative integer")
    if "model_catalog" in config and not nonempty_string(config.get("model_catalog")):
        errors.append("model_catalog must be a non-empty string when present")
    queue = config.get("queue")
    if queue is not None:
        if not isinstance(queue, dict):
            errors.append("queue must be an object")
        else:
            for key in queue:
                if key != "max_jobs":
                    errors.append(f"queue.{key} is unsupported")
            if "max_jobs" in queue and (type(queue["max_jobs"]) is not int or queue["max_jobs"] < 0):
                errors.append("queue.max_jobs must be a nonnegative integer")
    retention = config.get("retention")
    if retention is not None:
        if not isinstance(retention, dict):
            errors.append("retention must be an object")
        else:
            for key in retention:
                if key not in ("max_jobs", "max_age_hours", "max_total_bytes"):
                    errors.append(f"retention.{key} is unsupported")
            if "max_jobs" in retention and (type(retention["max_jobs"]) is not int or retention["max_jobs"] < 0):
                errors.append("retention.max_jobs must be a nonnegative integer")
            if "max_age_hours" in retention and (type(retention["max_age_hours"]) not in (int, float) or retention["max_age_hours"] < 0):
                errors.append("retention.max_age_hours must be a nonnegative number")
            if "max_total_bytes" in retention and (type(retention["max_total_bytes"]) is not int or retention["max_total_bytes"] < 0):
                errors.append("retention.max_total_bytes must be a nonnegative integer")
    limits = config.get("limits")
    if limits is not None:
        if not isinstance(limits, dict):
            errors.append("limits must be an object")
        else:
            for key in limits:
                if key not in ("max_output_bytes_per_job", "min_free_disk_bytes", "max_reference_upload_bytes"):
                    errors.append(f"limits.{key} is unsupported")
                elif type(limits[key]) is not int or limits[key] < 0:
                    errors.append(f"limits.{key} must be a nonnegative integer")
    return errors


def validate_model_catalog(catalog):
    """Validate the server-owned model bundle catalog without touching model files."""
    errors = []
    if not isinstance(catalog, dict) or catalog.get("schema") != 1:
        return ["catalog schema must be 1"]
    if not nonempty_string(catalog.get("catalog_version")):
        errors.append("catalog_version must be a non-empty string")
    bundles = catalog.get("bundles")
    if not isinstance(bundles, list) or not bundles:
        return errors + ["bundles must be a non-empty array"]
    seen = set()
    for i, bundle in enumerate(bundles):
        label = f"bundles[{i}]"
        if not isinstance(bundle, dict):
            errors.append(f"{label} must be an object")
            continue
        family = bundle.get("family")
        if not isinstance(family, str) or family not in FAMILY_SCHEMAS:
            errors.append(f"{label}.family must be one of {', '.join(sorted(FAMILY_SCHEMAS))}")
            continue
        if family in seen:
            errors.append(f"{label}.family duplicates {family}")
        seen.add(family)
        schema = FAMILY_SCHEMAS[family]
        if bundle.get("kind") != schema["kind"]:
            errors.append(f"{label}.kind must match family {family}")
        components = bundle.get("components")
        if not isinstance(components, list) or not components:
            errors.append(f"{label}.components must be a non-empty array")
            continue
        fields = set()
        for j, component in enumerate(components):
            clabel = f"{label}.components[{j}]"
            if not isinstance(component, dict) or not nonempty_string(component.get("field")):
                errors.append(f"{clabel}.field must be a non-empty string")
                continue
            fields.add(component["field"])
            ext = component.get("extensions")
            if not isinstance(ext, list) or not ext or not all(isinstance(x, str) and x.startswith(".") for x in ext):
                errors.append(f"{clabel}.extensions must be a non-empty array of dot extensions")
            for key in ("all_tokens", "any_tokens", "exclude_tokens", "prefer_tokens"):
                if key in component and (not isinstance(component[key], list) or not all(isinstance(x, str) for x in component[key])):
                    errors.append(f"{clabel}.{key} must be an array of strings")
        if "primary" in bundle and bundle["primary"] not in fields:
            errors.append(f"{label}.primary must name a component field")
        for required in schema["required"]:
            if required not in fields:
                errors.append(f"{label} is missing required component {required}")
        if "placement" in bundle:
            placement = bundle["placement"]
            allowed_placement = {"params_backend", "max_vram_bytes", "max_ram_bytes", "segmented_compute",
                                 "disable_prefetch", "enable_mmap", "auto_fit"}
            if not isinstance(placement, dict):
                errors.append(f"{label}.placement must be an object")
            else:
                for key in placement:
                    if key not in allowed_placement:
                        errors.append(f"{label}.placement.{key} is unsupported")
                if "segmented_compute" in placement and placement["segmented_compute"] not in ("auto", "on", "off"):
                    errors.append(f"{label}.placement.segmented_compute must be auto, on, or off")
                for key in ("disable_prefetch", "enable_mmap", "auto_fit"):
                    if key in placement and not isinstance(placement[key], bool):
                        errors.append(f"{label}.placement.{key} must be a boolean")
                for key in ("max_vram_bytes", "max_ram_bytes"):
                    if key in placement and (type(placement[key]) is not int or placement[key] < 0):
                        errors.append(f"{label}.placement.{key} must be a nonnegative integer")
        if "defaults" in bundle and not isinstance(bundle["defaults"], dict):
            errors.append(f"{label}.defaults must be an object")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--check-files", action="store_true", help="check worker and component files exist")
    args = parser.parse_args()
    try:
        raw = args.config.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raise ValueError("UTF-8 BOM is not supported")
        config = json.loads(raw.decode("utf-8"))
        errors = validate(config)
        if not errors and args.check_files:
            base = args.config.resolve().parent
            paths = []
            for k in ("worker_path", "audio_worker_path"):
                if k in config and config[k]:
                    wp = Path(config[k])
                    paths.append(wp if wp.is_absolute() else base / wp)
            for p in config["profiles"]:
                if p.get("kind") in ("audio", "speech"):
                    paths.append(Path(p["model_path"]))
                else:
                    for k in ("diffusion_path", "encoder_path", "vae_path", "audio_encoder_path", "audio_vae_path", "embeddings_connectors_path"):
                        if p.get(k):
                            paths.append(Path(p[k]))
            errors.extend(f"file not found: {p}" for p in paths if not Path(p).is_file())
    except (OSError, UnicodeError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(error)
        return 1
    print("Configuration valid; no weights loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
