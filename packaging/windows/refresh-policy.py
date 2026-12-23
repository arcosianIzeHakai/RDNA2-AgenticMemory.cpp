"""Synchronize registered local-model defaults and refresh the automatic-SSD policy."""
from __future__ import annotations

import argparse
import configparser
import contextlib
import ctypes
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import struct
import sys
import tempfile

MIB = 1024 * 1024
PREFIX_MODE = "incremental_pre_prompt_v1"
MAX_HEADER_BYTES = 64 * MIB
LEGACY_DISK_RESERVE_BYTES = 20_000_000_000
MAX_POLICY_BYTES = (1 << 63) - 1
MAX_CONTEXT_TOKENS = 4_000_000
RESERVE_RAM_BYTES = 512 * MIB
FILETIME_EPOCH = 116444736000000000
RUNTIME_REQUIRED = (
    "llama-server.exe", "llama-server-impl.dll", "llama-common.dll",
    "llama.dll", "ggml-hip.dll",
)
RUNTIME_OPTIONAL = ("ggml-base.dll", "ggml.dll", "ggml-cpu-zen4.dll", "mtmd.dll")
ENV_KEYS = (
    "GGML_KVARN_RDNA2_WINDOW", "GGML_KVARN_RDNA2_WINDOW_DECODE",
    "LLAMA_QWEN2_K_CENTER_PREFIX", "LLAMA_ARG_CONTEXT_SHIFT",
    "ROCBLAS_USE_HIPBLASLT", "GGML_CUDA_ENABLE_UNIFIED_MEMORY",
    "GGML_CUDA_NO_PINNED", "HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
)
MODEL_FLAG_KEYS = (
    "c", "np", "threads", "threads-batch", "n-gpu-layers", "b", "ub",
    "flash-attn", "load-mode", "image-max-tokens", "cache-type-k",
    "cache-type-v", "ctx-checkpoints", "checkpoint-min-step", "jinja",
    "kv-unified", "kv-tail-tokens", "kv-tail-type", "kvarn-window-chunk",
    "rope-freq-base", "rope-freq-scale", "override-kv", "temp",
    "top-p", "top-k", "min-p", "repeat-penalty", "presence-penalty",
    "frequency-penalty", "n-predict", "ple", "lazy-mode",
)


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def canonical_path(path):
    return str(Path(path).resolve(strict=True)).replace("\\", "/").lower()


def own_d_path(path):
    path = Path(path).resolve()
    if path.drive.lower() != "d:":
        raise ValueError("Task output/cache must remain on D:")
    return path


def stat_facts(path):
    path = Path(path)
    st = path.stat()
    if not path.is_file():
        raise ValueError(f"Not a regular file: {path.name}")
    return {"path": canonical_path(path), "size": st.st_size,
            "mtime": str(st.st_mtime_ns // 100 + FILETIME_EPOCH)}


def stream_sha(path, limit=None):
    h = hashlib.sha256()
    remaining = limit
    with Path(path).open("rb") as f:
        while remaining is None or remaining:
            chunk = f.read(MIB if remaining is None else min(MIB, remaining))
            if not chunk:
                if remaining:
                    raise ValueError("File was truncated during fingerprinting")
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return h.hexdigest()


def read_gguf_header(path):
    """Bounded metadata scan; never maps/reads a model's tensor payload."""
    keep = {}
    scalar = {0: (1, "B"), 1: (1, "b"), 2: (2, "H"), 3: (2, "h"),
              4: (4, "I"), 5: (4, "i"), 6: (4, "f"), 7: (1, "?"),
              10: (8, "Q"), 11: (8, "q"), 12: (8, "d")}
    with Path(path).open("rb") as f:
        def take(n):
            if n < 0 or f.tell() + n > MAX_HEADER_BYTES:
                raise ValueError("GGUF metadata exceeds the 64MiB policy limit")
            data = f.read(n)
            if len(data) != n:
                raise ValueError("Truncated GGUF metadata")
            return data

        def number(fmt):
            return struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0]

        def string(want=True):
            n = number("Q")
            if want:
                return take(n).decode("utf-8")
            if f.tell() + n > MAX_HEADER_BYTES:
                raise ValueError("GGUF string exceeds header limit")
            f.seek(n, 1)
            return None

        def value(kind, want):
            if kind in scalar:
                width, fmt = scalar[kind]
                return number(fmt) if want else take(width) and None
            if kind == 8:
                return string(want)
            if kind == 9:
                item, count = number("I"), number("Q")
                if count > MAX_HEADER_BYTES:
                    raise ValueError("Unreasonable GGUF array count")
                if item in scalar and not want:
                    n = scalar[item][0] * count
                    if f.tell() + n > MAX_HEADER_BYTES:
                        raise ValueError("GGUF array exceeds header limit")
                    f.seek(n, 1)
                    return None
                values = [] if want else None
                for _ in range(count):
                    v = value(item, want)
                    if want:
                        values.append(v)
                return values
            raise ValueError("Unsupported GGUF metadata value type")

        if take(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("Not a supported GGUF")
        tensors, fields = number("Q"), number("Q")
        if tensors > 1000000 or fields > 100000:
            raise ValueError("Unreasonable GGUF header counts")
        for _ in range(fields):
            key, kind = string(), number("I")
            wanted = key in ("general.alignment", "general.architecture", "general.name",
                             "general.type", "general.basename", "general.parameter_count",
                             "tokenizer.chat_template", "tokenizer.chat_template.tool_use") or \
                     key.endswith(".context_length") or "vision" in key.lower()
            v = value(kind, wanted)
            if wanted:
                keep[key] = v
        for _ in range(tensors):
            string(False)
            dimensions = number("I")
            if dimensions > 8:
                raise ValueError("Invalid GGUF tensor dimension count")
            take(dimensions * 8 + 4 + 8)
        alignment = int(keep.get("general.alignment", 32))
        if alignment < 1 or alignment > MIB:
            raise ValueError("Invalid GGUF alignment")
        size = (f.tell() + alignment - 1) // alignment * alignment
        if size > MAX_HEADER_BYTES:
            raise ValueError("GGUF header exceeds the policy limit")
    return size, keep


class Facts:
    def __init__(self, path):
        self.path = path
        try:
            self.values = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            self.values = {}

    def get(self, path, gguf=False):
        before = stat_facts(path)
        key = before["path"]
        old = self.values.get(key, {})
        if all(old.get(k) == v for k, v in before.items()) and \
                ((gguf and "header_sha256" in old) or (not gguf and "sha256" in old)):
            return dict(old)
        result = dict(before)
        if gguf:
            size, metadata = read_gguf_header(path)
            result.update(header_bytes=size, header_sha256=stream_sha(path, size),
                          _metadata=metadata)
        else:
            result["sha256"] = stream_sha(path)
        if stat_facts(path) != before:
            raise ValueError("Input changed during fingerprinting")
        self.values[key] = result
        return dict(result)


def public_model_facts(facts):
    return {k: v for k, v in facts.items() if not k.startswith("_")}


def parse_ini(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    start = text.find("[")
    if start < 0:
        raise ValueError("Native model preset has no sections")
    ini = configparser.RawConfigParser(interpolation=None, strict=True)
    ini.read_file(io.StringIO(text[start:]))
    return ini


def atomic_json(path, value):
    path = own_d_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)  # Only this call's newly created D: temporary file.


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def new_ulid():
    alphabet = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    value = (int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000) << 80) | secrets.randbits(80)
    chars = []
    for _ in range(26):
        chars.append(alphabet[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def override_values(text):
    if not text:
        return []
    expected = "tokenizer.ggml.eom_token_id=int:151338"
    if text != expected:
        raise ValueError("Only the reviewed GLM EOM override is cache eligible")
    return [{"key": "tokenizer.ggml.eom_token_id", "type": "int", "value": 151338}]


def config_for(values, env):
    def integer(key, default):
        return int(values.get(key, default))
    def boolean(key, default):
        s = str(values.get(key, str(default))).lower()
        if s not in ("true", "false", "1", "0"):
            raise ValueError(f"Invalid boolean cache flag: {key}")
        return s in ("true", "1")
    ctx = integer("c", 0)
    # SSD snapshot restore for recurrent/hybrid models needs rollback anchors.
    # Treat zero as an omitted preference, not as permission to disable the
    # cache path. The server applies the same effective default at load time.
    ctx_checkpoints = integer("ctx-checkpoints", 32)
    if ctx_checkpoints <= 0:
        ctx_checkpoints = 32
    checkpoint_min_step = integer("checkpoint-min-step", 8192)
    if checkpoint_min_step < 0:
        raise ValueError("Checkpoint minimum spacing must be non-negative")
    config = {
        "n_ctx": ctx, "n_ctx_allocated": (ctx + 255) // 256 * 256,
        "n_parallel": integer("np", 1),
        "cache_type_k": values["cache-type-k"], "cache_type_v": values["cache-type-v"],
        "kv_tail_tokens": integer("kv-tail-tokens", 0),
        "kv_tail_type": values.get("kv-tail-type", "auto"),
        "kvarn_window_chunk": integer("kvarn-window-chunk", 0),
        "n_batch": integer("b", 0), "n_ubatch": integer("ub", 0),
        "n_ctx_checkpoints": ctx_checkpoints,
        "checkpoint_min_step": checkpoint_min_step,
        "n_threads": integer("threads", 0), "n_threads_batch": integer("threads-batch", 0),
        "n_gpu_layers": integer("n-gpu-layers", 0),
        "flash_attn": values.get("flash-attn", "auto"),
        "load_mode": values.get("load-mode", "auto"),
        "use_jinja": boolean("jinja", True), "kv_unified": boolean("kv-unified", False),
        "image_max_tokens": integer("image-max-tokens", env.get("LLAMA_ARG_IMAGE_MAX_TOKENS", -1)),
        "rope_freq_base": float(values.get("rope-freq-base", 0.0)),
        "rope_freq_scale": float(values.get("rope-freq-scale", 0.0)),
        "kv_overrides": override_values(values.get("override-kv", "")),
    }
    if config["n_parallel"] != 1 or config["n_threads"] < 1 or \
            config["n_threads_batch"] < 1 or config["image_max_tokens"] < 1:
        raise ValueError("Invalid effective native model settings")
    if not 0 < ctx <= MAX_CONTEXT_TOKENS:
        raise ValueError("Configured context exceeds the supported 4,000,000-token policy envelope")
    if not 0 <= config["n_gpu_layers"] <= 99:
        raise ValueError("GPU layer placement outside the configured safe range")
    if config["load_mode"] not in ("auto", "dio"):
        raise ValueError("Unsupported native model load mode")
    return config


def valid_model_id(model_id):
    """Accept stable namespaced IDs without allowing unsafe path segments."""
    if not isinstance(model_id, str) or not model_id or len(model_id) > 1024:
        return False
    parts = model_id.split("/")
    if any(not part or part in (".", "..") for part in parts):
        return False
    forbidden = set('\\:<>' + '"|?*')
    return all(not any(ord(ch) < 32 or ord(ch) == 127 or ch in forbidden for ch in part)
               for part in parts)


def _complete_split_model(path):
    """Only advertise the first shard of a complete GGUF split set."""
    match = re.search(r"-(\d{5})-of-(\d{5})$", path.stem, re.IGNORECASE)
    if not match:
        return True, True
    part, total = int(match.group(1)), int(match.group(2))
    if total < 2 or part < 1 or part > total:
        return False, False
    if part != 1:
        return True, False
    prefix = path.stem[:match.start()]
    for index in range(1, total + 1):
        shard = path.with_name(f"{prefix}-{index:05d}-of-{total:05d}{path.suffix}")
        if not shard.is_file():
            return False, True
    return True, True


_QUANT_TOKEN_RE = re.compile(r"(?i)(?:^|[-_.])(?:[iq]*\d+(?:_[a-z0-9]+)+|q\d+|bf16|f16|f32)(?=$|[-_.])")


def _normalized_projector_key(path, strip_quant=False):
    stem = path.stem.casefold().replace("mmproj", "").replace("projector", "")
    if strip_quant:
        stem = _QUANT_TOKEN_RE.sub("", stem)
    return "".join(char for char in stem if char.isalnum())


def discover_local_models(root, facts):
    """Read GGUF headers in the configured model root and build stable catalog entries.

    Only complete GGUF files are considered. In-progress ``.part`` files are
    naturally excluded, split sets must be complete, and projector/draft-only
    artifacts are never advertised as primary chat models.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        return [], {"root": str(root), "scanned": 0, "registered": 0,
                    "skipped": [{"reason": "models_root_missing"}]}

    paths = sorted((path for path in root.rglob("*")
                    if path.is_file() and path.suffix.lower() == ".gguf"),
                   key=lambda path: str(path).casefold())
    records = []
    skipped = []
    for path in paths:
        try:
            resolved = path.resolve(strict=True)
            relative = resolved.relative_to(root).as_posix()
            complete, primary_shard = _complete_split_model(resolved)
            if not primary_shard:
                continue
            if not complete:
                skipped.append({"file": relative, "reason": "incomplete_split_set"})
                continue
            model_facts = facts.get(resolved, gguf=True)
            metadata = model_facts["_metadata"]
            architecture = str(metadata.get("general.architecture", "")).strip()
            context = int(metadata.get(f"{architecture}.context_length", 0) or 0)
            file_name = resolved.name.casefold()
            general_type = str(metadata.get("general.type", "")).casefold()
            is_projector = ("mmproj" in file_name or "projector" in file_name or
                            architecture.casefold() in {"clip", "projector", "vision"} or
                            "projector" in general_type)
            is_draft_only = ("draft-only" in file_name or "draft_model" in file_name or
                             "draft-model" in file_name or "draft" in general_type)
            record = {"path": resolved, "id": relative, "facts": model_facts,
                      "metadata": metadata, "architecture": architecture,
                      "context": context, "projector": is_projector,
                      "draft_only": is_draft_only}
            records.append(record)
        except (OSError, ValueError, KeyError, TypeError) as error:
            skipped.append({"file": str(path.relative_to(root)),
                            "reason": f"invalid_gguf_header: {error}"})

    projectors = [record for record in records if record["projector"]]
    models = []
    for record in records:
        if record["projector"] or record["draft_only"]:
            continue
        if not record["architecture"] or record["context"] <= 0 or \
                record["context"] > MAX_CONTEXT_TOKENS:
            skipped.append({"file": record["id"], "reason": "missing_or_unsupported_native_context"})
            continue
        if not valid_model_id(record["id"]):
            skipped.append({"file": record["id"], "reason": "invalid_model_id"})
            continue

        key = _normalized_projector_key(record["path"])
        matches = [projector for projector in projectors
                   if _normalized_projector_key(projector["path"]) == key] if key else []
        if not matches:
            base_key = _normalized_projector_key(record["path"], strip_quant=True)
            if base_key:
                matches = [projector for projector in projectors
                           if _normalized_projector_key(projector["path"], strip_quant=True) == base_key]
        projector = matches[0] if len(matches) == 1 else None
        if len(matches) > 1:
            model_quant = re.search(r"(?i)(?:q\d+_[a-z0-9]+|iq\d+_[a-z0-9]+|bf16|f16)",
                                    record["path"].name)
            same_quant = [item for item in matches if model_quant and
                          model_quant.group(0).casefold() in item["path"].name.casefold()]
            if len(same_quant) == 1:
                projector = same_quant[0]
            else:
                skipped.append({"file": record["id"], "reason": "ambiguous_projector_association"})

        vision = projector is not None
        for key_name, value in record["metadata"].items():
            if "vision" not in key_name.casefold():
                continue
            if value is True or (isinstance(value, (int, float)) and value > 0) or \
                    (isinstance(value, str) and value.casefold() not in {"", "0", "false", "none"}):
                vision = True
                break
        models.append({
            "model_id": record["id"], "model_path": str(record["path"]),
            "context": record["context"],
            "projector_path": str(projector["path"]) if projector else None,
            "registry": {
                "id": record["id"], "isCustom": False,
                "label": record["path"].name,
                "purpose": {"text": True, "vision": vision, "coding": True,
                            "embedding": False, "tools": True, "streaming": True,
                            "image": vision, "video": False, "thinking": True},
                "useResponsesApi": False, "maxContextSize": record["context"],
                "chatTemplate": None,
            },
        })
    return models, {"root": str(root), "scanned": len(paths), "registered": len(models),
                    "skipped": skipped[:64]}


def merge_discovered_models(args, discovered):
    """Add local GGUFs to Msty's picker without removing existing registrations."""
    with contextlib.closing(sqlite3.connect(args.database, timeout=10)) as db:
        db.execute("BEGIN IMMEDIATE")
        providers = db.execute(
            "SELECT id,models FROM languageModelsProviders WHERE providerId='llamacpp'").fetchall()
        if len(providers) != 1:
            raise ValueError("Native LLaMA.cpp provider is missing or ambiguous")
        provider_id, raw_models = providers[0]
        current = json.loads(raw_models or "[]")
        if not isinstance(current, list):
            raise ValueError("Native local model catalog is malformed")
        merged = []
        by_id = {}
        for item in current:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            if item["id"] in by_id:
                raise ValueError("Duplicate local model ID in the native provider registry")
            copied = dict(item)
            by_id[item["id"]] = copied
            merged.append(copied)
        for discovered_model in discovered:
            registration = discovered_model["registry"]
            mid = registration["id"]
            existing = by_id.get(mid)
            if existing is None:
                by_id[mid] = registration
                merged.append(registration)
                continue
            existing["maxContextSize"] = registration["maxContextSize"]
            existing["label"] = existing.get("label") or registration["label"]
            purpose = dict(existing.get("purpose") or {})
            purpose.update(registration["purpose"])
            existing["purpose"] = purpose
            existing.setdefault("isCustom", registration["isCustom"])
            existing.setdefault("useResponsesApi", registration["useResponsesApi"])
            existing.setdefault("chatTemplate", registration["chatTemplate"])
        if len(merged) > 256:
            raise ValueError("Local GGUF catalog exceeds the runtime's 256-model policy limit")
        encoded = json.dumps(merged, ensure_ascii=False, separators=(",", ":"))
        if encoded != (raw_models or "[]"):
            db.execute("UPDATE languageModelsProviders SET models=? WHERE id=?",
                       (encoded, provider_id))
        db.commit()
    return by_id


def _expected_context(model_limit, profile=None):
    if model_limit < 1000000:
        return model_limit
    if profile and "c" in profile:
        try:
            candidate = int(profile["c"])
        except ValueError:
            candidate = 0
        if 500000 <= candidate <= min(model_limit, 750000):
            return candidate
    return 750000


def _local_model_context(mid, registered, values, app_models_root, facts, profile=None):
    model_path = Path(values.get("model", "")) if values.get("model") else app_models_root / Path(mid)
    metadata = facts.get(model_path, gguf=True)["_metadata"]
    architecture = metadata.get("general.architecture", "")
    gguf_context = int(metadata.get(f"{architecture}.context_length", 0) or 0)
    model_limit = int(registered.get("maxContextSize") or gguf_context or 0)
    if model_limit <= 0 or (gguf_context and model_limit > gguf_context):
        raise ValueError(f"Registered/GGUF context limit is invalid for {mid}")
    return model_path, model_limit, _expected_context(model_limit, profile)


def _profile_flags(path):
    if not Path(path).is_file():
        return {}
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    result = {}
    for item in document.get("profiles", []):
        mid = item.get("model_id")
        if not isinstance(mid, str) or mid in result:
            if isinstance(mid, str):
                raise ValueError("Duplicate model ID in settings profiles")
            continue
        flags = item.get("flags", {})
        result[mid] = {str(k): str(v) for k, v in flags.items()
                       if k in MODEL_FLAG_KEYS and v is not None}
    return result


def _synchronize_model_database(args, provider_models, ini, app_models_root, facts, profile_flags=None):
    """Keep Msty's selectable model settings aligned with context and temperature policy."""
    changed = 0
    profile_flags = profile_flags or {}
    with sqlite3.connect(args.database, timeout=10) as db:
        db.execute("BEGIN IMMEDIATE")
        providers = db.execute(
            "SELECT id FROM languageModelsProviders WHERE providerId='llamacpp'").fetchall()
        if len(providers) != 1:
            raise ValueError("Native LLaMA.cpp provider is missing or ambiguous")
        provider_id = providers[0][0]
        for mid, registered in provider_models.items():
            values = dict(ini["*"]) if "*" in ini else {}
            if mid in ini:
                values.update(dict(ini[mid]))
            _, _, expected_context = _local_model_context(
                mid, registered, values, app_models_root, facts, profile_flags.get(mid))
            rows = db.execute(
                "SELECT id,value FROM languageModelConfigs WHERE modelId=?", (mid,)).fetchall()
            if len(rows) > 1:
                raise ValueError("Native model default is ambiguous")
            value = json.loads(rows[0][1] or "{}") if rows else {}
            params = value.setdefault("modelParams", {})
            advanced = value.setdefault("advancedModelParams", {})
            params["numCtx"] = expected_context
            params["maxOutputTokens"] = 32768
            advanced["temperature"] = 0.4
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if rows:
                if encoded != rows[0][1]:
                    db.execute("UPDATE languageModelConfigs SET value=? WHERE id=?",
                               (encoded, rows[0][0]))
                    changed += 1
            else:
                db.execute(
                    "INSERT INTO languageModelConfigs(id,providerId,modelId,value,extras,logo) "
                    "VALUES(?,?,?,?,NULL,NULL)",
                    (new_ulid(), provider_id, mid, encoded))
                changed += 1
        db.commit()
    return changed


def _write_model_presets(path, policy):
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig") if path.exists() else "version = 1\n\n"
    start = text.find("[")
    prefix = text[:start] if start >= 0 else "version = 1\n\n"
    parser = configparser.RawConfigParser(interpolation=None, strict=True)
    if start >= 0:
        parser.read_file(io.StringIO(text[start:]))
    if not parser.has_section("*"):
        parser.add_section("*")
    for key, val in (
        ("temp", "0.4"),
        ("cache-type-k", "q8_0"),
        ("cache-type-v", "q8_0"),
        ("n-predict", "32768"),
        ("b", "512"),
        ("ub", "64"),
        ("flash-attn", "on"),
        ("load-mode", "dio"),
        ("threads", "8"),
        ("threads-batch", "8"),
        ("n-gpu-layers", "99"),
        ("np", "1"),
        ("ctx-checkpoints", "32"),
        ("checkpoint-min-step", "8192"),
        ("image-max-tokens", "512"),
        ("jinja", "true"),
    ):
        parser.set("*", key, val)
    key_map = {
        "n_ctx": "c", "n_parallel": "np", "n_threads": "threads",
        "n_threads_batch": "threads-batch", "n_gpu_layers": "n-gpu-layers",
        "n_batch": "b", "n_ubatch": "ub", "flash_attn": "flash-attn",
        "load_mode": "load-mode", "image_max_tokens": "image-max-tokens",
        "cache_type_k": "cache-type-k", "cache_type_v": "cache-type-v",
        "n_ctx_checkpoints": "ctx-checkpoints",
        "checkpoint_min_step": "checkpoint-min-step",
        "use_jinja": "jinja", "kv_unified": "kv-unified",
        "kv_tail_tokens": "kv-tail-tokens", "kv_tail_type": "kv-tail-type",
        "kvarn_window_chunk": "kvarn-window-chunk",
        "rope_freq_base": "rope-freq-base", "rope_freq_scale": "rope-freq-scale",
    }
    for entry in policy["entries"]:
        mid = entry["model_id"]
        if not parser.has_section(mid):
            parser.add_section(mid)
        section = mid
        model_facts = entry["identity"]["model"]
        parser.set(section, "model", parser.get(section, "model", fallback=model_facts["path"]))
        projector = entry["identity"].get("mmproj")
        if projector is not None:
            parser.set(section, "mmproj", projector["path"])
        else:
            parser.remove_option(section, "mmproj")
        config = entry["identity"]["config"]
        for source, target in key_map.items():
            value = config.get(source)
            if target == "kv-tail-type" and value not in ("f16", "bf16"):
                parser.remove_option(section, target)
                continue
            if target == "kvarn-window-chunk" and int(value or 0) <= 0:
                parser.remove_option(section, target)
                continue
            if value is not None:
                if isinstance(value, bool):
                    value = "true" if value else "false"
                parser.set(section, target, str(value))
        parser.set(section, "temp", "0.4")
        parser.set(section, "n-predict", "32768")
    output = io.StringIO()
    parser.write(output, space_around_delimiters=True)
    atomic_text(path, prefix + output.getvalue())
    runtime_flags = {
        "n_ctx": "c", "n_parallel": "np", "n_threads": "threads",
        "n_threads_batch": "threads-batch", "n_gpu_layers": "n-gpu-layers",
        "n_batch": "b", "n_ubatch": "ub", "flash_attn": "flash-attn",
        "load_mode": "load-mode", "cache_type_k": "cache-type-k",
        "cache_type_v": "cache-type-v", "n_ctx_checkpoints": "ctx-checkpoints",
    }
    profiles = []
    for entry in policy["entries"]:
        config = entry["identity"]["config"]
        projector = entry["identity"].get("mmproj")
        flags = {target: str(config[source]) for source, target in runtime_flags.items()
                 if source in config}
        # Preserve model-specific lazy PLE arguments across Msty INI regeneration.
        # These are launch arguments, not additions to the native cache schema.
        lazy_mode = parser.get(entry["model_id"], "lazy-mode", fallback=None)
        if lazy_mode is not None:
            if lazy_mode not in ("on", "auto", "off"):
                raise ValueError("Invalid model lazy-mode")
            flags["lazy-mode"] = lazy_mode
        ple = parser.get(entry["model_id"], "ple", fallback=None)
        if ple is not None:
            if any(ord(c) < 32 or c == "," for c in ple) or not Path(ple).is_absolute() or lazy_mode != "on":
                raise ValueError("Invalid model PLE companion")
            with Path(ple).open("rb") as companion:
                if companion.read(4) != b"GGUF":
                    raise ValueError("PLE companion is not a GGUF tensor file")
            flags["ple"] = ple
        flags["temp"] = "0.4"
        profiles.append({
            "model_id": entry["model_id"],
            "projector_path": projector["path"] if projector is not None else None,
            "flags": flags,
        })
    sidecar = Path(policy["cache_dir"]).parent / "model-presets.json"
    atomic_json(sidecar, {"schema": 1, "profiles": profiles})


def native_policy_projection(policy, preset_file):
    """Let native code bind verified external inputs within the chosen cache root.

    Profiles and INI still cover every model. Only external-shard models omit a
    static host identity: schema4 native admission derives its complete pinned
    identity, preventing stale-policy fallback to another cache location.
    """
    ini = parse_ini(preset_file)
    derived = [entry["model_id"] for entry in policy["entries"]
               if ini.has_option(entry["model_id"], "ple") or ini.has_option(entry["model_id"], "shard")]
    result = dict(policy)
    result["entries"] = [entry for entry in policy["entries"] if entry["model_id"] not in derived]
    if derived:
        result["native_derived_models"] = derived
    return result


def policy_base(cache_dir, max_file_bytes=0, max_model_bytes=0, reserve_disk_bytes=0):
    return {"schema": 4, "cache_dir": str(own_d_path(cache_dir)).replace("\\", "/").lower(),
            "max_file_bytes": max_file_bytes, "max_model_bytes": max_model_bytes,
            "reserve_disk_bytes": reserve_disk_bytes,
            "reserve_ram_bytes": RESERVE_RAM_BYTES, "prefix_mode": PREFIX_MODE,
            "entries": []}


def build_policy(args, facts):
    # Catalog the configured local root before building cache identities. A
    # first-run/empty Msty registry must not prevent ordinary model selection.
    ini = parse_ini(args.preset_file)
    native = json.loads(args.native_config.read_text(encoding="utf-8-sig"))
    service = native["llamacppService"]
    advanced = service.get("advancedServiceConfigs", {})
    env = {key: str(advanced.get(key, "")) for key in ENV_KEYS}
    app_models_root = Path(service.get("modelsPath", "D:/models"))
    provider_models = {}
    with sqlite3.connect("file:" + str(args.database) + "?mode=ro", uri=True) as db:
        for raw_models, in db.execute(
                "SELECT models FROM languageModelsProviders WHERE providerId='llamacpp'"):
            for item in json.loads(raw_models or "[]"):
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    mid = item["id"]
                    if mid in provider_models:
                        raise ValueError("Duplicate local model ID in the native provider registry")
                    provider_models[mid] = item
    discovered, catalog_report = discover_local_models(app_models_root, facts)
    provider_models = merge_discovered_models(args, discovered)
    for model in discovered:
        mid = model["model_id"]
        if not ini.has_section(mid):
            ini.add_section(mid)
        if not ini.has_option(mid, "model"):
            ini.set(mid, "model", model["model_path"])
        if model["projector_path"]:
            ini.set(mid, "mmproj", model["projector_path"])
        elif ini.has_option(mid, "mmproj"):
            ini.remove_option(mid, "mmproj")
    # A bad/missing file excludes only that model's policy entry. It cannot
    # suppress SSD caching for other valid local models.
    profile_flags = _profile_flags(args.profiles)
    usable_models = {}
    for mid, registered in provider_models.items():
        try:
            values = dict(ini["*"]) if "*" in ini else {}
            if mid in ini:
                values.update(dict(ini[mid]))
            _local_model_context(
                mid, registered, values, app_models_root, facts, profile_flags.get(mid))
            usable_models[mid] = registered
        except Exception as error:
            catalog_report["skipped"].append({"model_id": mid,
                                              "reason": f"model_not_cache_eligible: {error}"})
    provider_models = usable_models
    selected = sorted(provider_models)
    if not selected or len(selected) > 256:
        raise ValueError("Invalid registered local model count")
    if any(not valid_model_id(mid) for mid in selected):
        raise ValueError("Invalid stable or namespaced model ID")
    runtime = []
    for name in sorted(RUNTIME_REQUIRED + RUNTIME_OPTIONAL):
        p = args.runtime_dir / name
        if name in RUNTIME_REQUIRED or p.exists():
            item = facts.get(p)
            runtime.append({"name": name, **item})
    service_defaults = {
        "np": str(service.get("parallelSequences", 1)),
        "threads": str(service.get("threads", 8)),
        "threads-batch": str(advanced.get("LLAMA_ARG_THREADS_BATCH", service.get("threads", 8))),
        "n-gpu-layers": str(advanced.get("LLAMA_ARG_N_GPU_LAYERS", 99)),
        "b": str(advanced.get("LLAMA_ARG_BATCH", 512)),
        "ub": str(advanced.get("LLAMA_ARG_UBATCH", 64)),
        "flash-attn": str(advanced.get("LLAMA_ARG_FLASH_ATTN", "on")),
        "load-mode": str(advanced.get("LLAMA_ARG_LOAD_MODE", "dio")),
        "image-max-tokens": str(advanced.get("LLAMA_ARG_IMAGE_MAX_TOKENS", 512)),
        "cache-type-k": "q8_0",
        "cache-type-v": "q8_0",
        "ctx-checkpoints": "32",
        "checkpoint-min-step": "8192",
        "jinja": "true",
    }
    _synchronize_model_database(
        args, provider_models, ini, app_models_root, facts, profile_flags=profile_flags)
    with sqlite3.connect("file:" + str(args.database) + "?mode=ro", uri=True) as db:
        defaults = {}
        for mid in selected:
            rows = db.execute("SELECT value FROM languageModelConfigs WHERE modelId=?", (mid,)).fetchall()
            if len(rows) > 1:
                raise ValueError("Native model default is ambiguous")
            defaults[mid] = json.loads(rows[0][0] or "{}") if rows else {}
    policy = policy_base(args.cache_dir,
                         getattr(args, "max_file_bytes", None) or 0,
                         getattr(args, "max_model_bytes", None) or 0,
                         getattr(args, "reserve_disk_bytes", None) or 0)
    policy["catalog"] = {**catalog_report,
                          "eligible_models": len(selected)}
    for mid in selected:
        registered = provider_models[mid]
        values = dict(ini["*"]) if "*" in ini else {}
        if mid in ini:
            values.update(dict(ini[mid]))
        for key, value in profile_flags.get(mid, {}).items():
            if key in ("cache-type-k", "cache-type-v") and value not in ("q8_0", "kvarn8"):
                continue
            if key == "n-gpu-layers":
                try:
                    if not 0 <= int(value) <= 99:
                        continue
                except ValueError:
                    continue
            values[key] = value
        for key, value in service_defaults.items():
            values.setdefault(key, value)
        model_path = Path(values.get("model", "")) if values.get("model") else app_models_root / Path(mid)
        model_facts = facts.get(model_path, gguf=True)
        embedded = model_facts.pop("_metadata")
        architecture = embedded.get("general.architecture", "")
        gguf_context = int(embedded.get(f"{architecture}.context_length", 0) or 0)
        model_limit = int(registered.get("maxContextSize") or gguf_context or 0)
        if model_limit <= 0 or (gguf_context and model_limit > gguf_context):
            raise ValueError(f"Registered/GGUF context limit is invalid for {mid}")
        expected_context = _expected_context(model_limit, profile_flags.get(mid))
        params = defaults[mid].get("modelParams", {})
        saved_context = params.get("numCtx")
        # A newly registered model may not have a saved Msty configuration yet.
        # Derive the requested context from the registry and enforce the same
        # 750k-or-maximum rule before building its policy identity.
        if saved_context is not None and int(saved_context) != expected_context:
            raise ValueError(f"Saved context violates the configured context rule for {mid}")
        values["c"] = str(expected_context)
        values["model"] = str(model_path)
        values["temp"] = "0.4"
        values["n-predict"] = "32768"
        values.setdefault("cache-type-k", "q8_0")
        values.setdefault("cache-type-v", "q8_0")
        if values["cache-type-k"] not in ("q8_0", "kvarn8") or \
                values["cache-type-v"] not in ("q8_0", "kvarn8") or \
                values["cache-type-k"] != values["cache-type-v"]:
            values["cache-type-k"] = values["cache-type-v"] = "q8_0"
        template_path = values.get("chat-template-file")
        if template_path:
            with Path(template_path).open("r", encoding="utf-8", newline=None) as f:
                default_template = f.read()
            tool_template = ""
        else:
            default_template = embedded.get("tokenizer.chat_template", "")
            tool_template = embedded.get("tokenizer.chat_template.tool_use", "")
        if not isinstance(default_template, str):
            raise ValueError("Unsupported model template metadata")
        if not isinstance(tool_template, str):
            raise ValueError("Unsupported named tool-use template")
        projector = public_model_facts(facts.get(Path(values["mmproj"]), gguf=True)) if values.get("mmproj") else None
        identity = {
            "model_id": mid, "model": public_model_facts(model_facts), "mmproj": projector,
            "runtime_files": runtime,
            "config": config_for(values, advanced), "env": env, "prefix_mode": PREFIX_MODE,
        }
        model_cache = Path(policy["cache_dir"]) / "models" / hashlib.sha256(mid.encode("utf-8")).hexdigest()
        model_cache.mkdir(parents=True, exist_ok=True)
        policy["entries"].append({"model_id": mid, "identity": identity, "fingerprint": digest(identity),
            "max_model_bytes": policy["max_model_bytes"], "cache_dir": str(model_cache).replace("\\", "/").lower(),
            "soft": {"templates": {"default_sha256": hashlib.sha256(default_template.encode("utf-8")).hexdigest(),
                                    "tool_use_sha256": hashlib.sha256(tool_template.encode("utf-8")).hexdigest()}}})
    return policy


def _policy_limit(value, name):
    if type(value) is not int or value < 0 or value > MAX_POLICY_BYTES:
        raise ValueError(f"{name} must be an integer from zero through {MAX_POLICY_BYTES}")
    return value


def apply_policy_limits(policy, args, existing=None):
    """Apply explicit CLI overrides; otherwise retain saved caps on refresh.

    A zero value means that this policy adds no byte cap. The runtime still
    applies disk-space, RAM, and storage-format admission.
    """
    old = existing if isinstance(existing, dict) else {}
    old_entries = {entry.get("model_id"): entry for entry in old.get("entries", [])
                   if isinstance(entry, dict) and isinstance(entry.get("model_id"), str)}
    legacy_cap = any(_policy_limit(old.get(key, 0), key) > 0 for key in ("max_file_bytes", "max_model_bytes"))
    legacy_cap = legacy_cap or any(_policy_limit(entry.get("max_model_bytes", 0), "entry.max_model_bytes") > 0
                                   for entry in old_entries.values())
    for key in ("max_file_bytes", "max_model_bytes", "reserve_disk_bytes"):
        override = getattr(args, key, None)
        if override is not None:
            value = _policy_limit(override, key)
        elif key in old:
            value = _policy_limit(old[key], key)
        elif key == "reserve_disk_bytes" and legacy_cap:
            # Older policies relied on the native 20 GB free-disk reserve.
            value = LEGACY_DISK_RESERVE_BYTES
        else:
            value = 0
        policy[key] = value

    old_ram = old.get("reserve_ram_bytes")
    if old_ram is not None:
        policy["reserve_ram_bytes"] = _policy_limit(old_ram, "reserve_ram_bytes")

    for entry in policy["entries"]:
        override = getattr(args, "max_model_bytes", None)
        old_entry = old_entries.get(entry["model_id"], {})
        if override is None and "max_model_bytes" in old_entry:
            entry["max_model_bytes"] = _policy_limit(old_entry["max_model_bytes"], "entry.max_model_bytes")
        else:
            entry["max_model_bytes"] = policy["max_model_bytes"]
    return policy


def read_previous_policy(path):
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") not in (3, 4) or not isinstance(value.get("entries"), list):
        raise ValueError("Existing SSD policy is malformed; preserving it instead of replacing it")
    return value


def restrict_process():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
        process = kernel.GetCurrentProcess()
        if not kernel.SetProcessAffinityMask(process, ctypes.c_size_t(255)):
            raise OSError(ctypes.get_last_error(), "Cannot apply the eight-logical-CPU bound")
        kernel.SetPriorityClass(process, 0x4000)  # BelowNormal, this helper only.


def available_ram_bytes():
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                   [(name, ctypes.c_ulonglong) for name in
                    ("total", "available", "page_total", "page_available", "virtual_total", "virtual_available", "extended")]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot read available RAM")
    return status.available


def apply_path_defaults(args, env=None):
    """Resolve the reviewable launcher defaults from the selected install."""
    env = os.environ if env is None else env
    install_root = args.runtime_dir.resolve().parent.parent
    appdata = Path(env.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
    cache_root = install_root / "auto-ssd-cache"
    defaults = {
        "profiles": install_root / "profiles.json",
        "database": appdata / "MstyStudio" / "data" / "workspaces" / "default" / "msty.cloud.db",
        "preset_file": appdata / "MstyStudio" / "llama-cpp" / "models-preset.ini",
        "native_config": appdata / "MstyStudio" / "Gifnoc.nosj",
        "output": cache_root / "policy.json",
        "facts_cache": cache_root / "facts-cache.json",
        "cache_dir": cache_root / "data",
    }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--preset-file", type=Path)
    parser.add_argument("--native-config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--facts-cache", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-file-bytes", type=int, default=None,
                        help="per-snapshot byte cap; zero means no policy cap (default: preserve saved value or zero)")
    parser.add_argument("--max-model-bytes", type=int, default=None,
                        help="per-model byte cap; zero means no policy cap (default: preserve saved value or zero)")
    parser.add_argument("--reserve-disk-bytes", type=int, default=None,
                        help="minimum free-disk reserve; zero means no policy reserve (default: preserve saved value or zero)")
    args = apply_path_defaults(parser.parse_args(argv))
    for name in ("max_file_bytes", "max_model_bytes", "reserve_disk_bytes"):
        value = getattr(args, name)
        if value is not None:
            _policy_limit(value, name)
    lock = None
    try:
        restrict_process()
        own_d_path(args.output); own_d_path(args.facts_cache); own_d_path(args.cache_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        lock = (args.output.parent / (args.output.name + ".refresh.lock")).open("a+b")
        # Reading a byte locked by another Windows process raises before locking;
        # use fstat so contention cannot fall through to the disabled-policy writer.
        if os.fstat(lock.fileno()).st_size == 0:
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        import msvcrt
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print(json.dumps({"cache_enabled": False, "error": "Another policy refresh is running"}))
            return 3  # Do not overwrite the other writer; launcher disables cache on this exit.
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        facts = Facts(args.facts_cache)
        previous_policy = read_previous_policy(args.output)
        policy = apply_policy_limits(build_policy(args, facts), args, previous_policy)
        _write_model_presets(args.preset_file, policy)
        atomic_json(args.facts_cache, facts.values)
        atomic_json(args.output, native_policy_projection(policy, args.preset_file))
        print(json.dumps({"policy": str(args.output), "eligible_models": len(policy["entries"]),
                          "prefix_mode": PREFIX_MODE, "cache_enabled": True}))
        return 0
    except Exception as error:
        # A failed refresh must never replace the last known policy with an
        # empty/disabled document. The protected launcher still stops on this
        # nonzero status, preserving fail-closed behavior without disabling
        # the user's existing SSD cache or destroying its admission policy.
        print(json.dumps({"cache_enabled": False, "error": str(error),
                          "last_known_policy_preserved": True}))
        return 2
    finally:
        if lock is not None:
            lock.close()  # Kernel lock also releases after a crash; no persistent ownership state.


if __name__ == "__main__":
    raise SystemExit(main())
