#!/usr/bin/env python3
"""Owner-controlled golden capture receipts for measured skill shootouts.

Does not launch a model, change settings, select a winner or update ratings.
CLI validates retained receipts only. Real issuance requires the existing
owned qualification-worker capability; a bare URL is never an attestation.
OwnerStore and its approved plan pin belong to trusted host code, not public JSON.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from capture_golden_trace import capture
from golden_trace_gate import compare, digest, fields, input_digest, is_case_id, is_sha256, read, require, validate
from qualified_skill_worker import QualifiedWorker

MAX_BYTES = 64 * 1024 * 1024


def raw_hash(raw):
    return hashlib.sha256(raw).hexdigest()


def skill_revision(skill_root):
    root = Path(skill_root).resolve(strict=True)
    require(root.is_dir())
    hasher = hashlib.sha256(b"skill_revision_v1")
    def framed(raw):
        hasher.update(str(len(raw)).encode("ascii") + b":" + raw)
    for name in ("SKILL.md", "manifest.json", "macros.json"):
        path = root / name
        framed(name.encode("utf-8"))
        present = path.exists()
        require(present or name != "SKILL.md")
        framed(b"present" if present else b"absent")
        if present:
            require(path.is_file() and path.resolve().is_relative_to(root) and path.stat().st_size <= 4 * 1024 * 1024)
            framed(path.read_bytes())
    return hasher.hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def write_new(path, value):
    raw = encode(value)
    require(len(raw) <= MAX_BYTES)
    with path.open("xb") as stream:
        stream.write(raw)
    require(path.read_bytes() == raw)
    return {"path": path.name, "sha256": raw_hash(raw)}


class OwnerStore:
    """Read/write access is a host capability. A receipt hash is only a lookup.

    Existing owner-controlled plans and evidence cannot be replaced. Validation
    reopens the fixed arm commit and recomputes from pinned captures/observations;
    it never trusts a caller's success, elapsed time, token count or winner.
    """
    def __init__(self, root, approved_plan_sha256):
        self.root = Path(root).resolve(strict=True)
        require(self.root.is_dir() and is_sha256(approved_plan_sha256))
        self.plan_hash = approved_plan_sha256
        plan_raw = self._bytes(self.root / "plan.json")
        require(raw_hash(plan_raw) == approved_plan_sha256)
        self.plan = read(plan_raw)
        fields(self.plan, ("schema", "trial_id", "skill", "skill_root", "skill_revision_sha256", "task",
                           "task_sha256", "task_reference", "session_namespace", "arms"))
        require(self.plan["schema"] == "skill_shootout_plan_v1")
        require(all(isinstance(self.plan[k], str) and 0 < len(self.plan[k]) <= 256
                    for k in ("trial_id", "skill", "task")))
        require(all(is_sha256(self.plan[k]) for k in
                    ("skill_revision_sha256", "task_sha256", "session_namespace")))
        require(set(self.plan["arms"]) == {"a", "b"})
        require(Path(self.plan["skill_root"]).is_absolute()
                and skill_revision(self.plan["skill_root"]) == self.plan["skill_revision_sha256"])
        self.skill_text = (Path(self.plan["skill_root"]) / "SKILL.md").read_bytes().decode("utf-8")
        require(bool(self.skill_text.strip()))
        task_reference = read(self._pinned(self.plan["task_reference"], external_input=True))
        fields(task_reference, ("schema", "task", "case_id", "inputs"))
        require(task_reference["schema"] == "skill_shootout_task_v1" and task_reference["task"] == self.plan["task"]
                and is_case_id(task_reference["case_id"]) and digest(task_reference["inputs"]) == self.plan["task_sha256"])
        self.arms = {}
        for name, arm in self.plan["arms"].items():
            fields(arm, ("model_id", "reference", "golden_manifest", "server", "model", "template", "runtime_files", "worker_settings", "worker_kind"))
            require(arm["worker_kind"] in ("cpu_mmap","rocm_dio"))
            require(isinstance(arm["model_id"], str) and 0 < len(arm["model_id"]) <= 256)
            pinned = {k: self._pinned(arm[k], contents=k not in ("server", "model"), external_input=True) for k in
                      ("reference", "golden_manifest", "server", "model", "template")}
            reference, manifest = read(pinned["reference"]), read(pinned["golden_manifest"])
            cases = validate(reference)
            require(len(cases) == 1 and compare(reference, reference, manifest, minimum=1)["passed"])
            case = next(iter(cases.values()))
            require(input_digest(case["turns"]) == self.plan["task_sha256"] and len(case["turns"]) <= 64)
            require(case["id"] == task_reference["case_id"])
            require(any(turn["role"] == "system" and self.skill_text in turn["text"] for turn in case["turns"]))
            require(reference["provenance"]["model_sha256"] == arm["model"]["sha256"])
            require(reference["provenance"]["build_sha256"] == arm["server"]["sha256"])
            require(reference["settings"]["template_sha256"] == arm["template"]["sha256"])
            require(reference["settings"]["request"]["model"] == arm["model_id"])
            require(isinstance(arm["runtime_files"], list) and 0 < len(arm["runtime_files"]) <= 128)
            paths = []
            for entry in arm["runtime_files"]:
                self._pinned(entry, contents=False, external_input=True)
                paths.append(str((self.root / entry["path"]).resolve(strict=True)))
            require(len(set(paths)) == len(paths) and str((self.root / arm["server"]["path"]).resolve()) in paths)
            settings = reference["settings"]
            expected = {"n_ctx": settings["context"], "n_ctx_slot": settings["slot_context"],
                        "n_batch": settings["n_batch"], "n_ubatch": settings["n_ubatch"],
                        "n_seq_max": settings.get("n_seq_max",settings["n_parallel"]), "n_threads": settings["n_threads"],
                        "flash_attention": settings["flash_attention"], "kv_k": settings["kv_k"],
                        "kv_v": settings["kv_v"], "kv_device": "CPU" if arm["worker_kind"]=="cpu_mmap" else settings["kv_device"]}
            if arm["worker_kind"]=="cpu_mmap":require(settings["n_gpu_layers"]==0)
            else:
                require(settings["load_mode"]=="dio" and settings["gfx_arch"]=="gfx1030"
                        and type(settings["n_gpu_layers"]) is int and settings["n_gpu_layers"]!=0)
                for key in ("kv_devices","device","gfx_arch","load_mode","offloaded_layers","model_layers"):expected[key]=settings[key]
            require(digest(expected)==digest(arm["worker_settings"]))
            self.arms[name] = (reference, manifest)

    def _bytes(self, path):
        path = path.resolve(strict=True)
        require(path.is_relative_to(self.root) and path.is_file() and path.stat().st_size <= MAX_BYTES)
        raw = path.read_bytes()
        require(len(raw) <= MAX_BYTES)
        return raw

    def _pinned(self, entry, *, contents=True, external_input=False, absolute_owned=False):
        fields(entry, ("path", "sha256"))
        require(isinstance(entry["path"], str) and is_sha256(entry["sha256"]))
        require(external_input or absolute_owned or not Path(entry["path"]).is_absolute())
        path = (self.root / entry["path"]).resolve(strict=True)
        require((external_input or path.is_relative_to(self.root)) and path.is_file())
        if contents:
            require(path.stat().st_size <= MAX_BYTES)
            raw = path.read_bytes()
            require(len(raw) <= MAX_BYTES)
            require(raw_hash(raw) == entry["sha256"])
            return raw
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for part in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(part)
        require(hasher.hexdigest() == entry["sha256"])
        return None

    def _recheck(self):
        # Detect source changes even when a long capture spans multiple turns.
        require(raw_hash(self._bytes(self.root / "plan.json")) == self.plan_hash)
        require(skill_revision(self.plan["skill_root"]) == self.plan["skill_revision_sha256"])
        self._pinned(self.plan["task_reference"], external_input=True)
        for arm in self.plan["arms"].values():
            for key in ("reference", "golden_manifest", "server", "model", "template"):
                self._pinned(arm[key], contents=key not in ("server", "model"), external_input=True)
            for entry in arm["runtime_files"]:
                self._pinned(entry, contents=False, external_input=True)

    def _worker_expected(self, name):
        arm = self.plan["arms"][name]
        return {**{key: str((self.root / arm[key]["path"]).resolve(strict=True)) for key in ("server", "model", "template")},
                "runtime_files": {str((self.root / entry["path"]).resolve(strict=True)): entry["sha256"]
                                  for entry in arm["runtime_files"]}, "worker_settings": arm["worker_settings"],
                "model_id": arm["model_id"], "model_sha256": arm["model"]["sha256"],
                "template_sha256": arm["template"]["sha256"],"worker_kind":arm["worker_kind"],
                "requested_gpu_layers":self.arms[name][0]["settings"]["n_gpu_layers"]}

    def _identity(self, name):
        reference, _ = self.arms[name]
        arm = self.plan["arms"][name]
        return {"model_id": arm["model_id"], "model_sha256": arm["model"]["sha256"],
                "build_sha256": arm["server"]["sha256"], "settings_sha256": digest(self._settings_identity(name))}

    def _check_skill_exposure(self, body, response):
        require(any(message.get("role") == "system" and self.skill_text in message.get("content", "")
                    for message in body["messages"]))
        prompt = response["__verbose"]["prompt"]
        require(isinstance(prompt, str) and self.skill_text.strip() in prompt)

    def _settings_identity(self, name):
        return {"request_settings": self.arms[name][0]["settings"],
                "effective_worker_settings": self.plan["arms"][name]["worker_settings"]}

    def _check_actual_tokenizer(self, name):
        from qualify_golden_recorder import tokenizer_hash
        model_path = self.root / self.plan["arms"][name]["model"]["path"]
        require(tokenizer_hash(model_path.resolve(strict=True)) == self.arms[name][0]["settings"]["tokenizer_sha256"])

    def issue_arm(self, name, invoke, clock=time.perf_counter_ns, *, component_fixture=False, worker=None):
        """Trusted capture path. Tests must explicitly mark injected fixtures.

        Normal callers supply loopback_client, not a JSON response supplied by
        a public tool. Model/runtime ownership and effective worker settings
        remain the dedicated worker owner's responsibility, as in golden capture.
        """
        require(name in self.arms and callable(invoke) and callable(clock))
        require(component_fixture or (isinstance(worker, QualifiedWorker) and worker.invoke is invoke
                                       and worker.kind==self.plan["arms"][name]["worker_kind"]))
        require(component_fixture or clock is time.perf_counter_ns)
        require(not any((self.root / (name + suffix)).exists() for suffix in
                        (".capture.json", ".observations.json", ".receipt.json", ".commit.json", ".worker.json")))
        self._recheck()
        if not component_fixture:
            self._check_actual_tokenizer(name)
        reference, _ = self.arms[name]
        observations, rendered = [], []
        snapshots = []
        expected_worker = self._worker_expected(name)
        def attest(phase):
            if not component_fixture:
                require(isinstance(worker, QualifiedWorker) and worker.invoke is invoke)
                snapshots.append({"phase": phase, **worker.snapshot(expected_worker)})
        attest("before_capture")
        total_bytes = 0

        def measured(body, session):
            nonlocal total_bytes
            attest("before_request")
            started = clock()
            response = invoke(body, session)
            stopped = clock()
            attest("after_request")
            self._check_skill_exposure(body, response)
            require(type(started) is int and type(stopped) is int and 0 <= started < stopped)
            observation = {"request": {"body": copy.deepcopy(body), "conversation_id": session},
                           "response": copy.deepcopy(response), "start_ns": started, "end_ns": stopped}
            total_bytes += len(encode(observation))
            require(total_bytes <= MAX_BYTES // 2)
            observations.append(observation)
            return response

        captured = capture(reference, reference["provenance"]["build_sha256"], measured,
                           rendered, session_namespace=self.plan["session_namespace"])
        self._recheck()
        attest("after_capture")
        if component_fixture:
            worker_evidence = {"schema": "skill_qualified_worker_v1", "plan_sha256": self.plan_hash,
                               "arm": name,"worker_kind":self.plan["arms"][name]["worker_kind"], "association": "component_fixture", "snapshots": []}
        else:
            # Retain the actual worker's startup settings proof, not only a caller hash.
            startup_path = self.root / (name + ".worker.startup.log")
            settings_path = self.root / (name + ".worker.settings.json")
            startup_raw = worker.log_path.read_bytes()
            require(len(startup_raw) <= MAX_BYTES)
            with startup_path.open("xb") as stream:
                stream.write(startup_raw)
            settings_ref = write_new(settings_path, read(worker.settings_path.read_bytes()))
            settings_ref["path"] = str(settings_path)
            worker_evidence = {"schema": "skill_qualified_worker_v1", "plan_sha256": self.plan_hash,
                               "arm": name, "association": "owned_qualification_worker", "endpoint": worker.endpoint,
                               "worker_kind":worker.kind,
                               "startup_log": {"path": str(startup_path), "sha256": raw_hash(startup_raw)},
                               "worker_settings_receipt": settings_ref, "effective_settings": expected_worker["worker_settings"],
                               "effective_settings_sha256": digest(expected_worker["worker_settings"]), "snapshots": snapshots}
        worker_ref = write_new(self.root / (name + ".worker.json"), worker_evidence)
        worker_ref["path"] = str(self.root / worker_ref["path"])
        captured_ref = write_new(self.root / (name + ".capture.json"), captured)
        observations_ref = write_new(self.root / (name + ".observations.json"), observations)
        captured_ref["path"] = str(self.root / captured_ref["path"])
        observations_ref["path"] = str(self.root / observations_ref["path"])
        outcome = compare(reference, captured, self.arms[name][1], minimum=1)["passed"]
        latency_ms = sum(item["end_ns"] - item["start_ns"] for item in observations) / 1_000_000
        require(math.isfinite(latency_ms) and latency_ms > 0)
        tokens = sum(len(turn["token_ids"]) for case in captured["cases"]
                     for turn in case["turns"] if turn["role"] == "assistant")
        receipt = {"schema": "skill_golden_measurement_v1", "plan_sha256": self.plan_hash, "arm": name,
                   "label": name, "trial_id": self.plan["trial_id"], "task": self.plan["task"],
                   "task_sha256": self.plan["task_sha256"], "skill": self.plan["skill"],
                   "skill_revision_sha256": self.plan["skill_revision_sha256"], "model": self._identity(name),
                   "settings_identity": self._settings_identity(name),
                   "request_settings_sha256": digest(reference["settings"]),
                   "effective_settings_sha256": digest(expected_worker["worker_settings"]),
                   "success": outcome, "latency_ms": latency_ms, "tokens": tokens,
                   "reference_sha256": self.plan["task_reference"]["sha256"],
                   "golden_reference_sha256": self.plan["arms"][name]["reference"]["sha256"],
                   "golden_manifest_sha256": self.plan["arms"][name]["golden_manifest"]["sha256"],
                   "capture_sha256": captured_ref["sha256"], "observations_sha256": observations_ref["sha256"],
                   "worker": worker_ref,
                   "measurement_scope": "component_fixture" if component_fixture else "dedicated_loopback_capture",
                   "clock": "host_perf_counter_ns", "captured": captured_ref, "observations": observations_ref,
                   "capture_receipts": rendered, "issued_at_ms": time.time_ns() // 1_000_000}
        ref = write_new(self.root / (name + ".receipt.json"), receipt)
        write_new(self.root / (name + ".commit.json"), {"schema": "skill_golden_commit_v1", "receipt": ref})
        return ref["sha256"]

    def validate_arm(self, name, receipt_id, *, allow_component_fixture=False):
        require(name in self.arms and is_sha256(receipt_id))
        self._recheck()
        commit = read(self._bytes(self.root / (name + ".commit.json")))
        fields(commit, ("schema", "receipt"))
        require(commit["schema"] == "skill_golden_commit_v1")
        require(commit["receipt"]["path"] == name + ".receipt.json" and commit["receipt"]["sha256"] == receipt_id)
        receipt = read(self._pinned(commit["receipt"]))
        fields(receipt, ("schema", "plan_sha256", "arm", "measurement_scope", "clock", "captured",
                         "observations", "capture_receipts", "issued_at_ms", "label", "trial_id", "task",
                         "task_sha256", "skill", "skill_revision_sha256", "model", "success", "latency_ms", "tokens",
                         "reference_sha256", "golden_reference_sha256", "golden_manifest_sha256", "capture_sha256", "observations_sha256", "worker",
                         "settings_identity", "request_settings_sha256", "effective_settings_sha256"))
        require(receipt["schema"] == "skill_golden_measurement_v1" and receipt["arm"] == name
                and receipt["plan_sha256"] == self.plan_hash and receipt["clock"] == "host_perf_counter_ns")
        require(receipt["measurement_scope"] == "dedicated_loopback_capture" or
                (allow_component_fixture and receipt["measurement_scope"] == "component_fixture"))
        if receipt["measurement_scope"] == "dedicated_loopback_capture":
            self._check_actual_tokenizer(name)
        require(type(receipt["issued_at_ms"]) is int and receipt["issued_at_ms"] > 0)
        require(receipt["label"] == name and receipt["model"] == self._identity(name))
        require(receipt["settings_identity"] == self._settings_identity(name)
                and receipt["request_settings_sha256"] == digest(self.arms[name][0]["settings"])
                and receipt["effective_settings_sha256"] == digest(self.plan["arms"][name]["worker_settings"]))
        require(all(receipt[key] == self.plan[key] for key in
                    ("trial_id", "task", "task_sha256", "skill", "skill_revision_sha256")))
        require(receipt["reference_sha256"] == self.plan["task_reference"]["sha256"]
                and receipt["golden_reference_sha256"] == self.plan["arms"][name]["reference"]["sha256"]
                and receipt["golden_manifest_sha256"] == self.plan["arms"][name]["golden_manifest"]["sha256"])
        require(receipt["capture_sha256"] == receipt["captured"]["sha256"]
                and receipt["observations_sha256"] == receipt["observations"]["sha256"])
        require(receipt["captured"]["path"] == str(self.root / (name + ".capture.json"))
                and receipt["observations"]["path"] == str(self.root / (name + ".observations.json")))
        captured = read(self._pinned(receipt["captured"], absolute_owned=True))
        observations = read(self._pinned(receipt["observations"], absolute_owned=True))
        require(isinstance(observations, list) and 0 < len(observations) <= 32)
        self._validate_worker(name, receipt, len(observations))
        cursor, elapsed_ns, previous_end = 0, 0, -1

        def replay(body, session):
            nonlocal cursor, elapsed_ns, previous_end
            require(cursor < len(observations))
            item = observations[cursor]
            fields(item, ("request", "response", "start_ns", "end_ns"))
            require(digest(item["request"]) == digest({"body": body, "conversation_id": session}))
            start, end = item["start_ns"], item["end_ns"]
            require(type(start) is int and type(end) is int and 0 <= start < end and start >= previous_end)
            elapsed_ns += end - start
            previous_end = end
            cursor += 1
            self._check_skill_exposure(body, item["response"])
            return copy.deepcopy(item["response"])

        reference, manifest = self.arms[name]
        rendered = []
        reconstructed = capture(reference, reference["provenance"]["build_sha256"], replay,
                                rendered, session_namespace=self.plan["session_namespace"])
        require(cursor == len(observations) and digest(reconstructed) == digest(captured))
        require(digest(rendered) == digest(receipt["capture_receipts"]))
        outcome = compare(reference, reconstructed, manifest, minimum=1)["passed"]
        latency_ms = elapsed_ns / 1_000_000
        require(math.isfinite(latency_ms) and latency_ms > 0)
        tokens = sum(len(turn["token_ids"]) for case in captured["cases"]
                     for turn in case["turns"] if turn["role"] == "assistant")
        require(type(receipt["success"]) is bool and receipt["success"] == outcome)
        require(type(receipt["tokens"]) is int and receipt["tokens"] == tokens)
        require(type(receipt["latency_ms"]) in (int, float) and receipt["latency_ms"] == latency_ms)
        return {"label": name, "success": outcome, "latency_ms": latency_ms, "tokens": tokens,
                "model": self._identity(name),
                "receipt_sha256": receipt_id}, receipt

    def _validate_worker(self, name, receipt, request_count):
        require(receipt["worker"]["path"] == str(self.root / (name + ".worker.json")))
        worker = read(self._pinned(receipt["worker"], absolute_owned=True))
        require(worker["schema"] == "skill_qualified_worker_v1" and worker["plan_sha256"] == self.plan_hash
                and worker["arm"] == name and worker["worker_kind"]==self.plan["arms"][name]["worker_kind"])
        if receipt["measurement_scope"] == "component_fixture":
            require(worker["association"] == "component_fixture" and worker["snapshots"] == [])
            return
        require(worker["association"] == "owned_qualification_worker")
        expected = self._worker_expected(name)
        require(worker["worker_kind"]==expected["worker_kind"])
        require(worker["effective_settings"] == expected["worker_settings"]
                and worker["effective_settings_sha256"] == digest(worker["effective_settings"])
                and worker["effective_settings_sha256"] == receipt["effective_settings_sha256"])
        require(worker["startup_log"]["path"] == str(self.root / (name + ".worker.startup.log"))
                and worker["worker_settings_receipt"]["path"] == str(self.root / (name + ".worker.settings.json")))
        startup = self._pinned(worker["startup_log"], absolute_owned=True)
        if expected["worker_kind"]=="cpu_mmap":
            from qualify_setting_experiment import worker_log_settings
            actual_settings=worker_log_settings(startup.decode("utf-8"))
        else:
            from skill_rocm_worker_log import parse_rocm_dio_log
            facts=parse_rocm_dio_log(startup.decode("utf-8"),expected["model"])
            require(facts["listener_port"]==worker["endpoint"]["port"])
            actual_settings=facts["effective_settings"]
        require(actual_settings==expected["worker_settings"])
        require(read(self._pinned(worker["worker_settings_receipt"], absolute_owned=True)) == expected["worker_settings"])
        endpoint = worker["endpoint"]
        require(endpoint["host"] == "127.0.0.1" and type(endpoint["port"]) is int and 0 < endpoint["port"] < 65536)
        snapshots = worker["snapshots"]
        phases = ["before_capture"] + [phase for _ in range(request_count) for phase in ("before_request", "after_request")] + ["after_capture"]
        require(isinstance(snapshots, list) and [item["phase"] for item in snapshots] == phases)
        first = snapshots[0]
        for item in snapshots:
            require(type(item["pid"]) is int and item["pid"] > 0 and item["pid"] == first["pid"] == item["listener_pid"])
            require(type(item["process_start_time_us"]) is int and item["process_start_time_us"] > 0
                    and item["process_start_time_us"] == first["process_start_time_us"])
            require(item["effective_settings"] == expected["worker_settings"])
            require(item["executable"] == {"path": expected["server"], "sha256": self.plan["arms"][name]["server"]["sha256"]})
            require(item["loaded_model"] == {"path": expected["model"], "sha256": expected["model_sha256"]})
            require(item["template"] == {"path": expected["template"], "sha256": expected["template_sha256"]})
            actual_files = {os.path.normcase(str(Path(entry["path"]).resolve())): entry["sha256"] for entry in item["runtime_files"]}
            approved_files = {os.path.normcase(str(Path(path).resolve())): sha for path, sha in expected["runtime_files"].items()}
            require(len(actual_files) == len(item["runtime_files"]) and actual_files == approved_files)
            command = item["command"]
            require(isinstance(command, list) and command == first["command"]
                    and os.path.normcase(str(Path(command[0]).resolve())) == os.path.normcase(expected["server"]))
            def flag(*keys):
                positions=[i for i,value in enumerate(command) if value in keys]
                require(len(positions)==1)
                return command[positions[0]+1]
            require(str(Path(flag("-m","--model")).resolve()) == expected["model"]
                    and str(Path(flag("--chat-template-file")).resolve()) == expected["template"])
            require(flag("--host")==endpoint["host"] and int(flag("--port"))==endpoint["port"]
                    and flag("--alias","-a")==expected["model_id"])
            if expected["worker_kind"]=="cpu_mmap":
                require(flag("--device","-dev")=="none" and flag("-ngl","--gpu-layers","--n-gpu-layers")=="0")
            else:
                require(flag("--device","-dev")==expected["worker_settings"]["device"]
                        and flag("-ngl","--gpu-layers","--n-gpu-layers")==str(expected["requested_gpu_layers"])
                        and flag("--load-mode","-lm")=="dio")
                pin=item["model_file_pin"]
                require(pin==first["model_file_pin"] and pin["share_mode"]=="read_only_no_write_no_delete"
                        and pin["sha256"]==expected["model_sha256"] and pin["path"]==expected["model"]
                        and type(pin["ready_at_us"]) is int and 0<pin["ready_at_us"]<=item["process_start_time_us"]
                        and type(pin["size_bytes"]) is int and pin["size_bytes"]>0
                        and type(pin["owner_pid"]) is int and pin["owner_pid"]>0
                        and len(pin["file_id"])==32 and len(pin["volume_serial"])==16
                        and all(c in "0123456789abcdef" for c in pin["file_id"]+pin["volume_serial"]))

    def publish_issued(self, name, receipt_id, receipt_directory, *, allow_component_fixture=False):
        """Host-only installation of validated exact bytes, named by file SHA.

        The runtime must own/protect receipt_directory; no public route writes
        here. A user-supplied hash or arbitrary JSON is not publication input.
        """
        self.validate_arm(name, receipt_id, allow_component_fixture=allow_component_fixture)
        raw = self._bytes(self.root / (name + ".receipt.json"))
        require(raw_hash(raw) == receipt_id)
        directory = Path(receipt_directory).resolve()
        require(directory.name == "receipts" and self.root.is_relative_to(directory.parent))
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (receipt_id + ".json")
        if target.exists():
            require(target.is_file() and target.read_bytes() == raw)
        else:
            with target.open("xb") as stream:
                stream.write(raw)
        require(target.read_bytes() == raw)
        return target

    def derive_shootout(self, a_receipt, b_receipt, *, allow_component_fixture=False):
        a, ra = self.validate_arm("a", a_receipt, allow_component_fixture=allow_component_fixture)
        b, rb = self.validate_arm("b", b_receipt, allow_component_fixture=allow_component_fixture)
        require(ra["measurement_scope"] == rb["measurement_scope"])
        return {"skill": self.plan["skill"], "task": self.plan["task"], "trial_id": self.plan["trial_id"],
                "task_sha256": self.plan["task_sha256"], "a": a, "b": b,
                "at_ms": max(ra["issued_at_ms"], rb["issued_at_ms"]),
                "evidence": {"plan_sha256": self.plan_hash, "skill_revision_sha256": self.plan["skill_revision_sha256"],
                             "measurement_scope": ra["measurement_scope"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--plan-sha256", required=True, help="Approval from trusted owner configuration")
    sub = parser.add_subparsers(dest="action", required=True)
    derive = sub.add_parser("derive")
    derive.add_argument("--a-receipt", required=True)
    derive.add_argument("--b-receipt", required=True)
    args = parser.parse_args()
    try:
        store = OwnerStore(args.store, args.plan_sha256)
        result = store.derive_shootout(args.a_receipt, args.b_receipt)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError, OverflowError, ImportError):
        print("skill_shootout_receipt_rejected", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
