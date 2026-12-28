#!/usr/bin/env python3
"""Release-gate runner for the RDNA2 runtime media-generation candidate.

Quick mode runs the deterministic, machine-checkable gates that do not require
loading model weights: media profile/catalog validator, staging package
validation, the media handoff/queue contract test, offline UI unit assertions,
and the air-gapped Playwright smoke (which blocks every non-loopback request).

--full additionally runs the workstation GPU acceptance scripts from this
directory (all-six browser flow, HEIC offline decode, clean clean-package E2E,
draft migration, and full browser setup). Those require local model files and
are intentionally separate from quick mode.

Every step runs without modifying installed runtime files or caches. A JSON
receipt is written with command lines, exit codes, durations, log paths and
the SHA-256 of the validated package when available.
"""
import argparse
import ctypes
import datetime
import hashlib
import json
import os
import random
from pathlib import Path
import shutil
import subprocess
import sys
import time


def find_ctest():
    candidates = [
        shutil.which("ctest"),
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\ctest.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return ""


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_step(root, name, command, log_dir, timeout=900, cwd=None, extra_env=None):
    log_path = log_dir / (name + ".log")
    env = os.environ.copy()
    env.setdefault("TEMP", str(root / "tmp"))
    env.setdefault("TMP", str(root / "tmp"))
    if extra_env:
        env.update(extra_env)
    started = time.monotonic()
    with log_path.open("wb") as log:
        try:
            proc = subprocess.run(command, cwd=str(cwd or root), env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            log.write(b"\n[release gate] step timed out\n")
            code = 124
        except OSError as exc:
            log.write(("\n[release gate] failed to launch: %s\n" % exc).encode("utf-8", "replace"))
            code = 127
    return {
        "name": name,
        "command": [str(part) for part in command],
        "returncode": code,
        "passed": code == 0,
        "duration_seconds": round(time.monotonic() - started, 3),
        "log": str(log_path),
    }


STRICT_STORAGE_THRESHOLD = 0.90


def git_value(source, *args):
    try:
        return subprocess.run(["git", "-C", str(source), *args], capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def volume_identity_sha256():
    """Match bench-storage-raw-matched's volume_facts id hash on D:."""
    kernel32 = ctypes.windll.kernel32
    serial = ctypes.c_ulong(0)
    root = ctypes.create_unicode_buffer(r"D:\\")
    volume = ctypes.create_unicode_buffer(256)
    if not kernel32.GetVolumeNameForVolumeMountPointW(root, volume, 256):
        raise RuntimeError("GetVolumeNameForVolumeMountPointW failed")
    if not kernel32.GetVolumeInformationW(root, None, 0, ctypes.byref(serial), None, None, None, 0):
        raise RuntimeError("GetVolumeInformationW failed")
    identity = volume.value + ":" + str(serial.value)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest(), identity


def strict_storage_measurement(root, source, log_dir, python, steps):
    """Real strict-storage measurement (owner-accepted 90% criterion).

    Runs the phase2 storage-acceptance policy suite (validator threshold
    0.90), a three-size storage-engine bootstrap run (establishes the
    cached volume profile + 16MiB seed; bootstrap samples are geometry/
    establishment ONLY and never enter a ratio), then the measured
    sequence: for each size (small, medium, large) and each repeat 1..3,
    a FRESH native trace-pair invocation (its own save; the warm second
    restore of that same invocation is that repeat's restore sample and
    the cold first restore is recorded alongside -- production servers
    are long-lived with the profile already cached) immediately followed
    by a FRESH raw-matched invocation for that one size/repeat (N-R
    interleaved, native first; sizes outer, repeats inner). ratio_i =
    native_i / raw_i for the same repeat i only; one native sample is
    never paired against multiple raw repeats. ALL native costs
    (create/profile/hash/flush/publish) remain inside the native tool's
    save timer. Fixture payloads are retained during the measured
    sequence (no deletes between timed repeats).
    strict_storage_gate_passed is true only when every per-repeat ratio
    is >=0.90 and all integrity/fault checks pass; there is no median
    criterion and no waiver.
    Scope is the CPU/native-state storage-engine fixture; it is NOT an
    integrated GPU snapshot restore measurement.
    """
    build_bin = root / "build/runtime-prod-hip/bin"
    block = {
        "threshold": STRICT_STORAGE_THRESHOLD,
        "criterion": "owner_accepted_90pct_of_matched_independent_raw_2026-12-28",
        "validator": "tests/rdna2/validate-phase2-storage-acceptance.py (THRESHOLD=0.90)",
        "scope": "cpu_native_state_fixture (storage engine component); "
                 "integrated_gpu_restore: not_measured_by_this_step",
        "measured": False,
        "native_cases": [],
        "ratios": [],
        "min_ratio": None,
        "pairing": None,
    }
    env = {"LLAMA_RAM_CEILING_BYTES": "14000000000",
           "LLAMA_RAM_FLOOR_BYTES": "2147483648",
           "PYTHONDONTWRITEBYTECODE": "1"}
    stamp = str(int(time.time()))
    work = log_dir / ("strict-storage-" + stamp)
    work.mkdir(parents=True, exist_ok=True)
    rdna2 = source / "tests/rdna2"
    policy_step = run_step(root, "storage-acceptance-policy", [
        python, "-B", str(rdna2 / "test-phase2-storage-acceptance.py"),
    ], log_dir, timeout=300, cwd=rdna2, extra_env=env)
    steps.append(policy_step)
    native_exe = build_bin / "storage-throughput.exe"
    raw_exe = build_bin / "bench-storage-raw-matched.exe"
    if not native_exe.is_file() or not raw_exe.is_file():
        block["error"] = "storage measurement binaries missing: %s / %s" % (native_exe, raw_exe)
        return block, False
    # Bootstrap: three-size run establishing the cached volume profile and
    # the 16MiB producer seed that the trace-pair measurements reuse.
    native_out = work / "native"
    steps.append(run_step(root, "storage-native-throughput", [
        python, "-B", str(rdna2 / "run-storage-throughput.py"),
        "--binary", str(native_exe), "--output", str(native_out),
    ], log_dir, timeout=300, cwd=rdna2, extra_env=env))
    bootstrap_fixture = native_out / "fixture"
    seed16 = bootstrap_fixture / "producer-seed.bin"
    if not seed16.is_file() or not list(bootstrap_fixture.glob("*.profile")):
        block["error"] = "bootstrap profile/seed missing"
        return block, False
    size_ids = {100 * 1024 * 1024: "small", 1024 ** 3: "medium", 3 * 1024 ** 3: "large"}
    bootstrap_cases = {}
    bootstrap_results = bootstrap_fixture / "results.json"
    if bootstrap_results.is_file():
        for c in (json.loads(bootstrap_results.read_text(encoding="utf-8-sig")).get("cases") or []):
            bootstrap_cases[c.get("logical_bytes")] = c
    # Bootstrap cases define geometry/physical sizes for the raw config
    # only. They are establishment samples, NOT measured ratios: every
    # measured ratio below uses a fresh per-repeat invocation.
    geo_cases = []
    for logical, size_id in sorted(size_ids.items()):
        boot = bootstrap_cases.get(logical)
        if not boot or boot.get("logical_bytes") != logical:
            block["error"] = "bootstrap case missing for " + size_id
            return block, False
        geo_cases.append(boot)
    if len(geo_cases) != 3:
        block["error"] = "bootstrap cases incomplete"
        return block, False
    # Author the reviewed raw config from the bootstrap native geometry.
    first = geo_cases[0]
    alignment = int(first["alignment_bytes"])

    def geometry(metrics, durability):
        # llama_storage_mode: 0=BUFFERED, 1=UNBUFFERED (include/llama-storage.h).
        # The raw arm MUST use the same mode as the native arm it is matched
        # against; mapping int 1 to "buffered" would mismatch the arms.
        raw_mode = metrics.get("io_mode", "")
        if isinstance(raw_mode, int):
            mode = "unbuffered" if raw_mode == 1 else "buffered"
        else:
            mode = "unbuffered" if "unbuffer" in str(raw_mode).lower() else "buffered"
        return {"block_bytes": int(metrics["io_block_bytes"]),
                "queue_depth": int(metrics["io_queue_depth"]),
                "threads": 1, "mode": mode, "io_priority": "normal",
                "durability": durability}

    directions = {"save": geometry(first["save"], "final_flush"),
                  "restore": geometry(first["restore"], "read_only")}
    vol_sha, vol_identity = volume_identity_sha256()
    profile = {"volume_identity_sha256": vol_sha, "revision": 1,
               "alignment_bytes": alignment, "logical_sector_bytes": 512,
               "physical_sector_bytes": alignment,
               "directions": directions}
    profile["profile_sha256"] = hashlib.sha256(json.dumps(
        {k: profile[k] for k in ("volume_identity_sha256", "revision", "alignment_bytes",
                                  "logical_sector_bytes", "physical_sector_bytes", "directions")},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    rng = random.Random(73194)
    tile = bytearray()
    for _ in range(1024):
        tile += b"\x00\x38" + rng.randbytes(32)  # finite Q8 scale half + payload
    from collections import Counter
    import math as _math
    entropy = -sum((c / len(tile)) * _math.log2(c / len(tile)) for c in Counter(tile).values())
    if entropy < 7.0:
        block["error"] = "seed tile entropy %.3f below floor" % entropy
        return block, False
    tile_path = work / "seed-tile.q8"
    tile_path.write_bytes(bytes(tile))
    raw_cases = []
    for case in geo_cases:
        raw_cases.append({
            "size_id": size_ids[case["logical_bytes"]],
            "physical_bytes": int(case["actual_framed_bytes"]),
            "frame": {"logical_bytes": int(case["logical_bytes"]),
                      "integrity_chunk_bytes": int(case["chunk_bytes"]),
                      "leaf_count": int(case["leaf_count"]),
                      "alignment_bytes": alignment},
        })
    config = {"schema": 1, "profile": profile,
              "seed_tile": {"path": str(tile_path),
                            "sha256": hashlib.sha256(bytes(tile)).hexdigest()},
              "cases": raw_cases}
    config_path = work / "raw-reviewed-config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    block["volume_identity"] = vol_identity
    block["seed_tile_sha256"] = config["seed_tile"]["sha256"]
    block["seed_tile_entropy_bits_per_byte"] = round(entropy, 4)
    # Measured sequence: per-repeat FRESH native + FRESH raw, interleaved
    # N-R (native first in every pair), sizes outer, repeats 1..3 inner.
    # No fixture payload is deleted during the sequence (retained in work
    # dirs), so no deferred-delete/cleanup effect can land inside a timed
    # sample. All native costs stay inside the native tool timer.
    pairing_order = []
    native_repeats = {size_ids[logical]: [] for logical in sorted(size_ids)}
    raw_by_repeat = {}
    raw_all_completed = True
    integrity_ok = True
    workspace_peak = 0
    for logical, size_id in sorted(size_ids.items()):
        for repeat in (1, 2, 3):
            native_sample_id = "%s-r%d-native" % (size_id, repeat)
            raw_sample_id = "%s-r%d-raw" % (size_id, repeat)
            tp_out = work / ("tracepair-%s-r%d" % (size_id, repeat))
            steps.append(run_step(root, "storage-tracepair-%s-r%d" % (size_id, repeat), [
                python, "-B", str(rdna2 / "run-storage-throughput.py"),
                "--binary", str(native_exe), "--output", str(tp_out),
                "--trace-profile-root", str(bootstrap_fixture),
                "--native-sample-id", native_sample_id,
                "--worker-arg", "8388608", "--worker-arg", str(seed16),
                "--worker-arg", str(logical),
            ], log_dir, timeout=300, cwd=rdna2, extra_env=env))
            pairing_order.append({
                "seq": len(pairing_order) + 1, "size_id": size_id, "repeat": repeat,
                "arm": "native", "native_sample_id": native_sample_id,
                "step": "storage-tracepair-%s-r%d" % (size_id, repeat)})
            tp_results = tp_out / "fixture" / "results.json"
            if not tp_results.is_file():
                block["error"] = "tracepair receipt missing for %s r%d" % (size_id, repeat)
                block["pairing"] = {"mode": "per_repeat_fresh_interleaved_native_first",
                                     "order": pairing_order}
                return block, False
            tp = json.loads(tp_results.read_text(encoding="utf-8-sig"))
            workspace_peak = max(workspace_peak, int(tp.get("workspace_peak_bytes") or 0))
            by_index = {c.get("restore_index"): c for c in (tp.get("cases") or [])}
            cold_case, warm_case = by_index.get(0), by_index.get(1)
            if not warm_case or not cold_case or tp.get("completed") is not True:
                block["error"] = "tracepair incomplete for %s r%d" % (size_id, repeat)
                block["pairing"] = {"mode": "per_repeat_fresh_interleaved_native_first",
                                     "order": pairing_order}
                return block, False
            for c in (cold_case, warm_case):
                integrity_ok = integrity_ok and c.get("passed_integrity") is True \
                    and c.get("compared_bytes") == c.get("logical_bytes") \
                    and c.get("single_payload_read") is True
            native_repeats[size_id].append({
                "repeat": repeat,
                "native_sample_id": native_sample_id,
                "raw_sample_id": raw_sample_id,
                "save_reused_across_repeats": False,
                "logical_bytes": warm_case.get("logical_bytes"),
                "actual_framed_bytes": warm_case.get("actual_framed_bytes"),
                "save_MBps": cold_case.get("save_MBps"),
                "restore_MBps": warm_case.get("restore_MBps"),
                "cold_restore_MBps": cold_case.get("restore_MBps"),
                "save_sample": "fresh_tracepair_invocation_save_index0",
                "restore_sample": "warm_index1_tracepair_cached_profile_fresh_invocation_per_repeat",
                "passed_integrity": bool(cold_case.get("passed_integrity")
                                           and warm_case.get("passed_integrity")),
                "fixture_file": cold_case.get("file"),
                "save_total_ms": cold_case.get("save_total_ms"),
                "create_ms": cold_case.get("create_ms"),
                "producer_ms": cold_case.get("producer_ms"),
                "finish_ms": cold_case.get("finish_ms"),
                "publish_ms": cold_case.get("publish_ms"),
                "save_metrics_setup_ms": (cold_case.get("save") or {}).get("setup_ms"),
                "save_metrics_write_io_ms": (cold_case.get("save") or {}).get("write_io_ms"),
                "save_metrics_hash_wait_ms": (cold_case.get("save") or {}).get("hash_wait_ms"),
                "save_metrics_flush_ms": (cold_case.get("save") or {}).get("flush_ms"),
            })
            raw_out = work / ("raw-matched-%s-r%d" % (size_id, repeat))
            steps.append(run_step(root, "storage-raw-%s-r%d" % (size_id, repeat), [
                str(raw_exe), "--config", str(config_path), "--output", str(raw_out),
                "--case", size_id, "--direction", "both", "--repeats", "1",
                "--access-pattern", "framed_metadata_first_v1", "--execute",
            ], log_dir, timeout=600, cwd=build_bin, extra_env=env))
            pairing_order.append({
                "seq": len(pairing_order) + 1, "size_id": size_id, "repeat": repeat,
                "arm": "raw", "raw_sample_id": raw_sample_id,
                "step": "storage-raw-%s-r%d" % (size_id, repeat)})
            raw_results_path = raw_out / "results.json"
            if not raw_results_path.is_file():
                block["error"] = "raw matched receipt missing for %s r%d" % (size_id, repeat)
                block["pairing"] = {"mode": "per_repeat_fresh_interleaved_native_first",
                                     "order": pairing_order}
                return block, False
            raw = json.loads(raw_results_path.read_text(encoding="utf-8-sig"))
            if raw.get("completed") is not True:
                raw_all_completed = False
            found = 0
            for sample in raw.get("samples") or []:
                entry = sample.get("raw") or {}
                raw_by_repeat[(size_id, sample.get("direction"), repeat)] = {
                    "raw_MBps": float(entry.get("decimal_MBps", 0) or 0),
                    "raw_sample_id": raw_sample_id,
                    "raw_internal_repeat": sample.get("repeat"),
                    "raw_receipt": sample.get("raw_receipt"),
                    "details_receipt": sample.get("details_receipt"),
                    "wall_seconds": entry.get("wall_seconds"),
                }
                found += 1
            if found != 2:
                block["error"] = "raw samples incomplete for %s r%d (found %d, want 2)" % (
                    size_id, repeat, found)
                block["pairing"] = {"mode": "per_repeat_fresh_interleaved_native_first",
                                     "order": pairing_order}
                return block, False
    block["workspace_peak_bytes"] = workspace_peak
    if workspace_peak > 192 * 1024 * 1024:
        integrity_ok = False
    block["pairing"] = {
        "mode": "per_repeat_fresh_interleaved_native_first",
        "sizes_outer_repeats_inner": True,
        "native_first_each_pair": True,
        "ratio_definition": "native_i/raw_i for the same repeat i (fresh native invocation and fresh raw invocation per repeat)",
        "all_native_costs_inside_native_timer": True,
        "cleanup_during_measured_sequence": "none_payloads_retained",
        "bootstrap_samples_used_for_ratios": False,
        "order": pairing_order,
    }
    for logical, size_id in sorted(size_ids.items()):
        reps = native_repeats[size_id]
        block["native_cases"].append({
            "size_id": size_id,
            "logical_bytes": logical,
            "actual_framed_bytes": reps[0]["actual_framed_bytes"] if reps else None,
            "repeats": reps,
            "native_sample_ids": [r["native_sample_id"] for r in reps],
            "sample_shape": "per_repeat_fresh_interleaved",
        })
    if not integrity_ok or any(len(v) != 3 for v in native_repeats.values()):
        block["error"] = "native throughput integrity/guard failure"
        return block, False
    block["raw_sample_count"] = len(raw_by_repeat)
    ratios_ok = bool(raw_by_repeat)
    # Strict distinctness: a duplicated native id within any size/direction
    # group means a reused sample sneaked in -- fail closed, never relabel.
    for size_id, reps in native_repeats.items():
        ids = [r["native_sample_id"] for r in reps]
        if len(set(ids)) != len(ids) or any(r.get("save_reused_across_repeats") for r in reps):
            ratios_ok = False
    for (size_id, direction, repeat), raw_entry in sorted(raw_by_repeat.items()):
        nrep = native_repeats[size_id][repeat - 1]
        native_rate = float(nrep["save_MBps"] if direction == "save" else nrep["restore_MBps"])
        raw_rate = float(raw_entry["raw_MBps"])
        if not raw_rate:
            ratios_ok = False
            continue
        ratio = native_rate / raw_rate
        block["ratios"].append({
            "size_id": size_id, "direction": direction, "repeat": repeat,
            "native_MBps": native_rate, "raw_MBps": raw_rate,
            "native_sample_id": nrep["native_sample_id"],
            "raw_sample_id": raw_entry["raw_sample_id"],
            "raw_internal_repeat": raw_entry["raw_internal_repeat"],
            "save_reused_across_repeats": False,
            "ratio": round(ratio, 6)})
        if ratio < STRICT_STORAGE_THRESHOLD:
            ratios_ok = False
    if block["ratios"]:
        block["min_ratio"] = min(r["ratio"] for r in block["ratios"])
    block["measured"] = True
    policy_ok = policy_step["passed"]
    passed = bool(policy_ok and integrity_ok and ratios_ok and raw_all_completed
                  and len(block["ratios"]) == 18)
    block["passed"] = passed
    return block, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[4]))
    parser.add_argument("--package", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--strict-storage", action="store_true",
                        help="run the real strict storage measurement; receipt "
                             "status=passed only if it measures >=90%% of matched raw")
    parser.add_argument("--skip-ui", action="store_true", help="skip Node/Playwright steps")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    source = root / "source"
    version = json.loads((source / "packaging/windows/version.json").read_text(encoding="utf-8-sig"))
    package = Path(args.package).resolve() if args.package else root / "staging" / version["package"]
    output = Path(args.output).resolve() if args.output else root / "evidence" / (version["release"].split("-")[0].replace(".", "") + "-acceptance-gate.json")
    log_dir = output.parent / (output.stem + "-logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    steps = []
    steps.append(run_step(root, "media-profile-validator", [
        python, "-B", str(source / "packaging/windows/tests/test_media_profiles.py"),
    ], log_dir))
    steps.append(run_step(root, "package-validate", [
        python, "-B", str(source / "packaging/windows/validate_portable_release.py"),
        "--allow-pending", str(package),
    ], log_dir))
    ctest = find_ctest()
    build_dir = root / "build/runtime-prod-hip"
    if ctest and build_dir.is_dir():
        env = {"PATH": os.pathsep.join([
            str(build_dir / "bin"),
            str(root / "deps/rocm-10.2/bin"),
            str(root / "deps/rocm-10.2/lib/llvm/bin"),
            os.environ.get("PATH", ""),
        ])}
        steps.append(run_step(root, "media-handoff-ctest", [
            ctest, "--test-dir", str(build_dir), "-R", "^test-media-gen-handoff$", "--output-on-failure",
        ], log_dir, extra_env=env))
    if not args.skip_ui:
        steps.append(run_step(root, "offline-ui-vitest", [
            "cmd.exe", "/c",
            f"cd /d {source / 'ui/apps/chat'} && npx vitest --project=unit --run tests/unit/offline-defaults.spec.ts",
        ], log_dir, timeout=300))
        steps.append(run_step(root, "airgap-ui-smoke", [
            python, "-B", str(source / "tests/rdna2/acceptance/airgap_ui_smoke.py"),
        ], log_dir, extra_env={"RDNA2_ACCEPTANCE_ROOT": str(root)}, timeout=240))
        steps.append(run_step(root, "placement-ui-smoke", [
            python, "-B", str(source / "tests/rdna2/acceptance/placement_ui_smoke.py"),
        ], log_dir, extra_env={"RDNA2_ACCEPTANCE_ROOT": str(root)}, timeout=240))
    if args.full:
        full_scripts = [
            "qualify_v026_all6_ui.py",
            "qualify_v026_heic_ui.py",
            "qualify_v026_clean_e2e.py",
            "qualify_v026_llm_draft_migration_ui.py",
            "qualify_v026_browser_ui_full.py",
        ]
        for script in full_scripts:
            steps.append(run_step(root, script.removesuffix(".py"), [
                python, "-B", str(source / "tests/rdna2/acceptance" / script),
            ], log_dir, timeout=3600, extra_env={"RDNA2_ACCEPTANCE_ROOT": str(root)}))

    strict_storage = None
    strict_storage_passed = False
    if args.strict_storage:
        strict_storage, strict_storage_passed = strict_storage_measurement(
            root, source, log_dir, python, steps)

    zip_path = package.with_suffix(".zip")
    package_manifest = package / "package-manifest.json"
    build_binaries = {}
    for binary in ("llama-server.exe", "llama-server-impl.dll"):
        path = root / "build/runtime-prod-hip/bin" / binary
        if path.is_file():
            build_binaries[binary] = sha256(path)
    receipt = {
        "schema": 1,
        "kind": "rdna2_media_acceptance_gate",
        "release": version["release"],
        "package": str(package),
        "package_sha256": sha256(zip_path) if zip_path.is_file() else None,
        "package_manifest_sha256": sha256(package_manifest) if package_manifest.is_file() else None,
        "build_binaries_sha256": build_binaries,
        "full": bool(args.full),
        "skip_ui": bool(args.skip_ui),
        "strict_storage": strict_storage,
        "strict_storage_gate_passed": bool(strict_storage_passed),
        "build_source_commit": git_value(source, "rev-parse", "HEAD"),
        "packaging_source_dirty": bool(git_value(source, "status", "--porcelain")),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "passed" if steps and all(s["passed"] for s in steps)
                  and (not args.strict_storage or strict_storage_passed) else "failed",
        "steps": steps,
    }
    output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "receipt": str(output),
                      "steps": [{"name": s["name"], "passed": s["passed"], "returncode": s["returncode"]}
                                for s in steps]}, indent=2))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
