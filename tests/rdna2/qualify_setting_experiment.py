#!/usr/bin/env python3
"""Exercise the paired settings trial on two isolated synthetic CPU workers."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
import urllib.request

from capture_golden_trace import REQUEST_FIELDS, capture, loopback_client
from golden_trace_gate import MINIMUM_RELEASE_CASES, compare, digest, fields, is_sha256, read, require
from qualify_golden_recorder import file_hash, tokenizer_hash, write
from run_setting_experiment import run_experiment, validate_experiment

FIXTURE_CONTEXT = 2048


def worker_log_settings(log):
    def number(key, prefix=""):
        values = re.findall(prefix + rf"\b{key}\s*=\s*(\d+)\b", log)
        require(bool(values) and len(set(values)) == 1)
        return int(values[0])
    kv = re.findall(r"K \(([^)]+)\):.*?V \(([^)]+)\):", log)
    require(bool(kv) and len(set(kv)) == 1 and "CPU KV buffer size" in log)
    require(re.search(r"flash_attn\s*=\s*enabled\b", log) is not None)
    return {"n_ctx": number("n_ctx", r"llama_context:[^\n]*?"),
            "n_ctx_slot": number("n_ctx_slot"), "n_batch": number("n_batch"),
            "n_ubatch": number("n_ubatch"), "n_seq_max": number("n_seq_max"),
            "n_threads": number("n_threads"), "flash_attention": True,
            "kv_k": kv[0][0], "kv_v": kv[0][1], "kv_device": "CPU"}


def load_qualification(manifest_path, approved_hash):
    """Read-only, no-inference preflight for an externally pinned trial bundle."""
    require(is_sha256(approved_hash) and file_hash(manifest_path) == approved_hash)
    bundle = read(manifest_path.read_bytes())
    fields(bundle, ("schema", "reference", "golden_manifest", "reference_receipts", "plan",
                    "server", "model", "template", "session_namespace", "seeds", "worker_settings"))
    require(type(bundle["schema"]) is int and bundle["schema"] == 1)
    require(is_sha256(bundle["session_namespace"]))
    base = manifest_path.resolve().parent
    def pinned(entry):
        fields(entry, ("path", "sha256"))
        require(isinstance(entry["path"], str) and is_sha256(entry["sha256"]))
        path = (base / entry["path"]).resolve()
        require(path.is_file() and file_hash(path) == entry["sha256"])
        return path
    paths = {name: pinned(bundle[name]) for name in
             ("reference", "golden_manifest", "reference_receipts", "plan", "model", "template")}
    reference, approval, plan = [read(paths[name].read_bytes()) for name in
                                  ("reference", "golden_manifest", "plan")]
    cases = validate_experiment(reference, plan)
    require(compare(reference, reference, approval)["passed"])
    require(plan["reference_sha256"] == file_hash(paths["reference"]))
    require(plan["knob"] == "n_ubatch" and plan["baseline_settings"]["n_ubatch"] == 64
            and plan["candidate_settings"]["n_ubatch"] == 128)
    settings = reference["settings"]
    fields(settings, ("tokenizer_sha256", "template_sha256", "allowed_finish_reasons", "context",
                      "slot_context", "fixture_context_metadata_override", "kv_k", "kv_v",
                      "flash_attention", "n_gpu_layers", "n_batch", "n_ubatch", "n_parallel",
                      "n_threads", "request"))
    for key, value in {"kv_k": "q8_0", "kv_v": "q8_0", "flash_attention": True,
                       "n_gpu_layers": 0, "n_batch": 128, "n_parallel": 1,
                       "n_threads": 2}.items():
        require(type(settings[key]) is type(value) and settings[key] == value)
    context, slot_context = settings["context"], settings["slot_context"]
    require(type(context) is int and type(slot_context) is int and 0 < slot_context <= context)
    require(settings["fixture_context_metadata_override"] == context)
    require(settings["request"]["model"] == "fixture")
    request = settings["request"]
    require(request.keys() <= REQUEST_FIELDS and type(request["max_tokens"]) is int and request["max_tokens"] > 0)
    require(isinstance(request.get("tools", []), list))
    for tool in request.get("tools", []):
        require(tool["type"] == "function" and tool["function"]["name"].startswith("fixture_"))
    finish = settings["allowed_finish_reasons"]
    require(isinstance(finish, list) and bool(finish) and set(finish) <= {"stop", "tool_calls", "length"})
    require(settings["tokenizer_sha256"] == tokenizer_hash(paths["model"]))
    require(settings["template_sha256"] == file_hash(paths["template"]))
    require(reference["provenance"]["model_sha256"] == file_hash(paths["model"]))
    fields(bundle["server"], ("path", "files"))
    server = (base / bundle["server"]["path"]).resolve()
    require(server.is_file())
    runtime_files = bundle["server"]["files"]
    require(isinstance(runtime_files, dict) and server.name in runtime_files)
    actual_files = {server.name} | {p.name for p in server.parent.iterdir()
                                   if p.is_file() and p.suffix.lower() in (".dll", ".so", ".dylib")}
    require(set(runtime_files) == actual_files)
    runtime = {}
    for name, expected in runtime_files.items():
        require(Path(name).name == name and is_sha256(expected))
        path = server.parent / name
        require(file_hash(path) == expected)
        runtime[path] = expected
    require(reference["provenance"]["build_sha256"] == runtime[server])
    require(set(bundle["worker_settings"]) == {"baseline", "candidate"})
    for arm, ubatch in (("baseline", 64), ("candidate", 128)):
        require(digest(bundle["worker_settings"][arm]) == digest({
            "n_ctx": context, "n_ctx_slot": slot_context, "n_batch": 128, "n_ubatch": ubatch,
            "n_seq_max": 1, "n_threads": 2, "flash_attention": True,
            "kv_k": "q8_0", "kv_v": "q8_0", "kv_device": "CPU"}))
    seeds, seed_approvals = {}, {}
    require(set(bundle["seeds"]) == set(cases))
    expected_receipts = {}
    for ident, case in cases.items():
        assistant_turns = [(i, turn) for i, turn in enumerate(case["turns"]) if turn["role"] == "assistant"]
        entries = bundle["seeds"][ident]
        require(isinstance(entries, list) and len(entries) == len(assistant_turns) and entries[0] is None)
        seeds[ident] = [None]
        for entry in entries[1:]:
            fields(entry, ("path", "sha256"))
            require(is_sha256(entry["sha256"]))
            path = (base / entry["path"]).resolve()
            verify_archive_seed(path, entry["sha256"])
            require(str(path) not in seed_approvals or seed_approvals[str(path)] == entry["sha256"])
            seed_approvals[str(path)] = entry["sha256"]
            seeds[ident].append(path)
        for i, turn in assistant_turns:
            expected_receipts[(ident, i)] = digest(turn["token_ids"])
    receipts = read(paths["reference_receipts"].read_bytes())
    require(isinstance(receipts, list))
    by_case = {ident: [] for ident in cases}
    seen = set()
    for receipt in receipts:
        fields(receipt, ("case_id", "turn_index", "request_sha256", "rendered_prompt_sha256",
                         "generated_tokens_sha256", "generated_token_count", "prompt_token_count", "cached_token_count"))
        key = (receipt["case_id"], receipt["turn_index"])
        require(type(receipt["turn_index"]) is int and isinstance(receipt["case_id"], str))
        require(key in expected_receipts and key not in seen)
        seen.add(key)
        require(all(is_sha256(receipt[name]) for name in
                    ("request_sha256", "rendered_prompt_sha256", "generated_tokens_sha256")))
        require(receipt["generated_tokens_sha256"] == expected_receipts[key])
        turn = cases[key[0]]["turns"][key[1]]
        require(type(receipt["generated_token_count"]) is int and receipt["generated_token_count"] == len(turn["token_ids"]))
        require(type(receipt["prompt_token_count"]) is int and receipt["prompt_token_count"] > 0)
        require(type(receipt["cached_token_count"]) is int and receipt["cached_token_count"] == 0)
        by_case[key[0]].append(receipt)
    require(seen == set(expected_receipts))
    for entries in by_case.values():
        entries.sort(key=lambda entry: entry["turn_index"])
    return {"bundle": bundle, "paths": paths, "server": server, "runtime": runtime,
            "reference": reference, "plan": plan, "seeds": seeds, "seed_approvals": seed_approvals,
            "receipts": by_case}


def qualify_manifest(manifest_path, approved_hash, root=None, check_only=False):
    loaded = load_qualification(manifest_path, approved_hash)
    bundle, paths = loaded["bundle"], loaded["paths"]
    summary = {"schema": 1, "passed": True, "preflight_passed": True,
               "inference_executed": False, "manifest_sha256": approved_hash,
               "build_sha256": loaded["reference"]["provenance"]["build_sha256"],
               "runtime_files_sha256": digest(bundle["server"]["files"]),
               "settings_sha256": {arm: digest(loaded["plan"][arm + "_settings"])
                                   for arm in ("baseline", "candidate")},
               "expected_worker_settings": bundle["worker_settings"],
               "model_sha256": bundle["model"]["sha256"], "cases": len(loaded["seeds"]),
               "selected": None, "deployment_performed": False,
               "scope": "isolated CPU Q8 immutable pre-turn qualification; saved GPU preset performance unqualified"}
    summary["preflight_scope"] = "pinned files, settings and receipt coverage; runtime/archive validation occurs in workers"
    if check_only:
        return summary
    require(root is not None and root.resolve().drive.upper() == "D:" and not root.exists())
    root.mkdir(parents=True)
    factories = seeded_turn_clients(loaded["server"], paths["model"], paths["template"], root / "workers",
                                   loaded["seeds"], loaded["seed_approvals"], loaded["reference"]["settings"]["context"],
                                   worker_settings=bundle["worker_settings"])
    checked = {}
    requests_attempted = 0
    for arm, factory in factories.items():
        @contextmanager
        def checked_factory(ident, index, factory=factory):
            # Recheck code/data before launch and after exit, including DLLs.
            pinned = {**loaded["runtime"], paths["model"]: bundle["model"]["sha256"],
                      paths["template"]: bundle["template"]["sha256"]}
            require(all(file_hash(path) == expected for path, expected in pinned.items()))
            with factory(ident, index) as (client, seed_hash):
                expected = loaded["receipts"][ident][index]
                def invoke(body, session):
                    nonlocal requests_attempted
                    require(digest({"body": body, "conversation_id": session}) == expected["request_sha256"])
                    requests_attempted += 1
                    response = client(body, session)
                    require(digest(response["__verbose"]["prompt"]) == expected["rendered_prompt_sha256"])
                    require(digest(response["__verbose"]["tokens"]) == expected["generated_tokens_sha256"])
                    require(response["usage"]["prompt_tokens"] == expected["prompt_token_count"])
                    require(response["usage"]["prompt_tokens_details"]["cached_tokens"] == expected["cached_token_count"])
                    return response
                yield invoke, seed_hash
            require(all(file_hash(path) == expected for path, expected in pinned.items()))
        checked[arm] = checked_factory
    report = run_experiment(loaded["reference"], loaded["plan"], {}, turn_clients=checked,
                            session_namespace=bundle["session_namespace"])
    write(root / "report.json", report)
    summary.update(passed=report["passed"], inference_executed=requests_attempted > 0,
                   worker_requests_attempted=requests_attempted,
                   quality_pairs=report["quality_pairs"], eligible_pairs=report["eligible_pairs"],
                   selected=report["selected"], report_sha256=file_hash(root / "report.json"))
    summary["worker_receipts_sha256"] = {str(path.relative_to(root)): file_hash(path)
                                         for path in sorted(root.rglob("worker-settings.json"))}
    write(root / "summary.json", summary)
    return summary


def archive_seed_hash(directory):
    require(directory.is_dir())
    return digest({str(path.relative_to(directory)): file_hash(path)
                   for path in sorted(directory.rglob("*")) if path.is_file()})


def verify_archive_seed(directory, expected):
    require(archive_seed_hash(directory) == expected)


def seeded_turn_clients(server, model, template, root, seeds, seed_approvals, context,
                        worker_settings=None):
    """Build opt-in runner factories from closed, approved reference archives.

    seeds maps case IDs to pre-turn paths (None for the empty first turn).
    seed_approvals pins path strings to exact archive_seed_hash values. Both
    arms use the same map and fresh private SSD roots. No state is aliased.
    """
    root.mkdir()
    factories = {}
    for arm, ubatch in (("baseline", 64), ("candidate", 128)):
        @contextmanager
        def factory(case_id, turn_index, arm=arm, ubatch=ubatch):
            seed = seeds[case_id][turn_index]
            seed_hash = digest({})
            if seed is not None:
                seed_hash = seed_approvals[str(seed)]
                verify_archive_seed(seed, seed_hash)
            case_root = root / arm / case_id
            case_root.mkdir(parents=True, exist_ok=True)
            with worker(server, model, template, case_root / str(turn_index), ubatch,
                        context=context, archive_seed=seed,
                        expected_settings=None if worker_settings is None else worker_settings[arm]) as client:
                yield client, seed_hash
            if seed is not None:
                verify_archive_seed(seed, seed_hash)
        factories[arm] = factory
    return factories


@contextmanager
def worker(server, model, template, directory, ubatch, context=FIXTURE_CONTEXT, archive_seed=None,
           expected_settings=None, record_settings=False):
    directory.mkdir()
    seed_hash = None
    if archive_seed is not None:
        # Qualification supplies an immutable snapshot from an exited worker.
        # Copy the whole archive so all source/branch validity is retained.
        seed_hash = archive_seed_hash(archive_seed)
        shutil.copytree(archive_seed, directory / "archive")
        verify_archive_seed(archive_seed, seed_hash)
        require(archive_seed_hash(directory / "archive") == seed_hash)
    appdata = directory / "appdata"
    appdata.mkdir()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("LLAMA_", "GGML_", "MSTY_", "HIP_", "HSA_"))}
    env.update(TEMP=str(directory), TMP=str(directory), XDG_CACHE_HOME=str(directory / "cache"),
               LOCALAPPDATA=str(appdata), APPDATA=str(appdata),
               LLAMA_MEMORY_ARCHIVE_DIR=str(directory / "archive"))
    command = [str(server), "-m", str(model), "--alias", "fixture", "--offline",
               "--host", "127.0.0.1", "--port", str(port), "--device", "none", "-ngl", "0",
               "--no-kv-offload", "--no-op-offload", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
               "-c", str(context), "--override-kv", f"llama.context_length=int:{context}",
               "-np", "1", "-t", "2", "-b", "128", "-ub", str(ubatch), "-lv", "4",
               "--no-webui", "--chat-template-file", str(template)]
    (directory / "args.json").write_text(json.dumps(command) + "\n", encoding="utf-8")
    base = f"http://127.0.0.1:{port}"
    log_path = directory / "server.log"
    with log_path.open("xb") as log:
        proc = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline:
                require(proc.poll() is None)
                try:
                    with opener.open(base + "/health", timeout=1) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise RuntimeError("fixture startup timed out")
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            require(re.search(rf"n_ubatch\s*=\s*{ubatch}\b", log_text) is not None)
            actual = None
            if expected_settings is not None or record_settings:
                actual = worker_log_settings(log_text)
                if expected_settings is not None:
                    require(digest(actual) == digest(expected_settings))
                write(directory / "worker-settings.json", actual)
            client = loopback_client(base + "/v1/chat/completions")
            client.worker_settings = actual
            if actual is not None:
                # A capability for receipt issuers, not a JSON claim. It owns
                # no process; its checks inspect this exact live Popen/client.
                from qualified_skill_worker import from_qualification_worker
                client.qualified_worker = from_qualification_worker(
                    proc, command, server, model, template, base + "/v1/chat/completions", client,
                    log_path, directory / "worker-settings.json", worker_log_settings)
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if archive_seed is not None:
                verify_archive_seed(archive_seed, seed_hash)


def qualify(server, model, root):
    root.mkdir()
    template = root / "chat-template.jinja"
    template.write_bytes(("{% for message in messages %}<|im_start|>{{ message.role }}\n"
        "{{ message.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}").encode("utf-8"))
    build = file_hash(server)
    settings = {
        "tokenizer_sha256": tokenizer_hash(model), "template_sha256": file_hash(template),
        "allowed_finish_reasons": ["stop", "length"], "context": FIXTURE_CONTEXT,
        "fixture_context_metadata_override": FIXTURE_CONTEXT, "kv_k": "q8_0", "kv_v": "q8_0",
        "flash_attention": True, "n_gpu_layers": 0, "n_batch": 128, "n_ubatch": 64,
        "n_parallel": 1, "request": {"model": "fixture", "temperature": 0, "max_tokens": 16, "seed": 42},
    }
    placeholder = {"role": "assistant", "text": "Placeholder", "tool_calls": [], "token_ids": [1]}
    fixture = {"schema": 1, "settings": settings, "provenance": {"build_sha256": build,
                "model_sha256": file_hash(model), "preset": "synthetic-cpu-q8"}, "cases": [
        {"id": f"fixture-{i}", "turns": [{"role": "user", "text": f"Synthetic fixture question {i}."},
            placeholder, {"role": "user", "text": "Continue the synthetic fixture."}, placeholder]}
        for i in range(MINIMUM_RELEASE_CASES)
    ]}
    # Seed references separately so neither timed arm inherits their caches.
    with worker(server, model, template, root / "reference-worker", 64) as reference_client:
        reference = capture(fixture, build, reference_client)
    write(root / "reference.json", reference)
    plan = {"schema": 1, "reference_sha256": file_hash(root / "reference.json"), "knob": "n_ubatch",
            "allowed": [64, 128], "baseline_settings": settings,
            "candidate_settings": {**settings, "n_ubatch": 128}, "seed": 42, "minimum_gain_percent": 5}
    write(root / "plan.json", plan)
    with ExitStack() as active:
        baseline = active.enter_context(worker(server, model, template, root / "baseline", 64))
        candidate = active.enter_context(worker(server, model, template, root / "candidate", 128))
        report = run_experiment(reference, plan, {"baseline": baseline, "candidate": candidate})
        write(root / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("server", "model", "output"):
        parser.add_argument("--" + argument, type=Path)
    parser.add_argument("--qualification-manifest", type=Path)
    parser.add_argument("--qualification-manifest-sha256")
    parser.add_argument("--check-only", action="store_true", help="Verify pinned inputs; never start workers")
    args = parser.parse_args()
    try:
        if args.qualification_manifest:
            require(args.server is None and args.model is None)
            result = qualify_manifest(args.qualification_manifest.resolve(), args.qualification_manifest_sha256,
                                      None if args.output is None else args.output.resolve(), args.check_only)
            print(json.dumps(result, sort_keys=True))
            raise SystemExit(not result["passed"])
        require(not args.check_only and args.qualification_manifest_sha256 is None)
        require(all(value is not None for value in (args.server, args.model, args.output)))
        result = qualify(args.server.resolve(), args.model.resolve(), args.output.resolve())
        print(json.dumps({key: value for key, value in result.items() if key != "cases"}, sort_keys=True))
        # Ordinary synthetic runner smoke preserves its existing exit contract.
        raise SystemExit(result["quality_pairs"] != MINIMUM_RELEASE_CASES)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, RecursionError) as exc:
        print(json.dumps({"passed": False, "error_type": type(exc).__name__,
                          "inference_executed": False if args.check_only else None}))
        raise SystemExit(2)
