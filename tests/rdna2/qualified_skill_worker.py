"""Host capability minted only by the owned qualification-worker lifecycle.

No process is launched here. Real probes require psutil process, socket and
mapped-file access. Missing evidence fails closed. No JSON attestation input.
"""
import hashlib
import os
from pathlib import Path
from urllib.parse import urlsplit

from golden_trace_gate import digest, require
from skill_worker_file_pin import PrelaunchGGUFFilePin
from skill_rocm_worker_log import parse_rocm_dio_log

_HOST_TOKEN = object()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(part)
    return hasher.hexdigest()


def canonical(path):
    return os.path.normcase(str(Path(path).resolve(strict=True)))


class QualifiedWorker:
    def __init__(self, token, proc, argv, server, model, template, url, invoke,
                 log_path, settings_path, parse_settings):
        require(token is _HOST_TOKEN)
        self.proc, self.argv, self.invoke = proc, list(argv), invoke
        self.server, self.model, self.template = map(Path, (server, model, template))
        self.log_path, self.settings_path = Path(log_path), Path(settings_path)
        self.parse_settings = parse_settings
        endpoint = urlsplit(url)
        require(endpoint.scheme == "http" and endpoint.hostname == "127.0.0.1" and endpoint.port is not None)
        self.endpoint = {"host": endpoint.hostname, "port": endpoint.port}
        self.start_time_us = None
        self.kind = "cpu_mmap"
        self.model_pin = None

    def snapshot(self, expected):
        try:
            return self._snapshot(expected)
        except Exception as exc:
            raise ValueError("worker association cannot be verified") from exc

    def _snapshot(self, expected):
        import psutil
        require(os.name == "nt")
        require(self.proc.poll() is None and list(self.proc.args) == self.argv)
        process = psutil.Process(self.proc.pid)
        require(process.is_running() and process.pid == self.proc.pid)
        start_time_us = round(process.create_time() * 1_000_000)
        if self.start_time_us is None:
            self.start_time_us = start_time_us
        require(start_time_us == self.start_time_us)
        require(canonical(process.exe()) == canonical(self.server) == canonical(expected["server"]))
        actual_command = process.cmdline()
        require(len(actual_command) == len(self.argv)
                and canonical(actual_command[0]) == canonical(self.argv[0]) and actual_command[1:] == self.argv[1:])
        def flag(*names):
            positions=[i for i,value in enumerate(self.argv) if value in names]
            require(len(positions)==1)
            return self.argv[positions[0]+1]
        model_argument=flag("-m","--model")
        require(canonical(model_argument) == canonical(self.model) == canonical(expected["model"]))
        require(canonical(flag("--chat-template-file")) == canonical(self.template) == canonical(expected["template"]))
        require(flag("--host") == "127.0.0.1" and int(flag("--port")) == self.endpoint["port"])
        require(flag("--alias","-a") == expected["model_id"])
        pin=None
        if self.kind=="cpu_mmap":
            require(expected["worker_kind"]=="cpu_mmap" and flag("--device","-dev")=="none"
                    and flag("-ngl","--gpu-layers","--n-gpu-layers")=="0")
        else:
            require(self.kind==expected["worker_kind"]=="rocm_dio" and isinstance(self.model_pin,PrelaunchGGUFFilePin))
            pin=self.model_pin.snapshot()
            require(pin["ready_at_us"]<=start_time_us and pin["sha256"]==expected["model_sha256"])
            require(os.path.normcase(str(Path(model_argument).absolute()))==canonical(self.model_pin.path)==canonical(self.model))
            require(flag("--device","-dev")==expected["worker_settings"]["device"]
                    and flag("-ngl","--gpu-layers","--n-gpu-layers")==str(expected["requested_gpu_layers"])
                    and flag("--load-mode","-lm")=="dio")
            require(not any(value in self.argv for value in ("--log-disable","--log-file")))
        listeners = [connection for connection in psutil.net_connections(kind="tcp")
                     if connection.status == psutil.CONN_LISTEN and connection.laddr
                     and connection.laddr.ip == self.endpoint["host"] and connection.laddr.port == self.endpoint["port"]]
        require(len(listeners) == 1 and listeners[0].pid == self.proc.pid)
        maps = {canonical(item.path) for item in process.memory_maps(grouped=True)
                if item.path and Path(item.path).is_absolute() and Path(item.path).exists()}
        model_maps={path for path in maps if Path(path).suffix.lower()==".gguf"}
        if self.kind=="cpu_mmap":require(model_maps=={canonical(self.model)})
        else:require(model_maps<={canonical(self.model)})
        system = Path(os.environ.get("WINDIR", "C:/Windows")).resolve()
        def gpu_module(path):return Path(path).name.lower().startswith(("amd","hip","roc","hsa","ggml-hip"))
        runtime = {path for path in maps if Path(path).suffix.lower() in (".dll", ".exe")
                   and (not Path(path).is_relative_to(system) or gpu_module(path))}
        runtime.add(canonical(self.server))
        approved = {canonical(path): expected_hash for path, expected_hash in expected["runtime_files"].items()}
        require(runtime == set(approved))
        require(all(file_hash(path) == approved[path] for path in runtime))
        text=self.log_path.read_text(encoding="utf-8", errors="strict")
        if self.kind=="rocm_dio":
            facts=parse_rocm_dio_log(text,self.model)
            require(facts["listener_port"]==self.endpoint["port"])
            names={Path(path).name.lower() for path in runtime}
            require("ggml-hip.dll" in names and any(name.startswith("amdhip64") and name.endswith(".dll") for name in names))
            actual_settings=facts["effective_settings"]
        else:actual_settings=self.parse_settings(text)
        require(digest(actual_settings) == digest(expected["worker_settings"]))
        from golden_trace_gate import read
        require(digest(read(self.settings_path.read_bytes())) == digest(actual_settings))
        require(file_hash(self.model) == expected["model_sha256"]
                and file_hash(self.template) == expected["template_sha256"])
        result={"pid": process.pid, "process_start_time_us": start_time_us, "listener_pid": listeners[0].pid,
                "executable": {"path": str(self.server.resolve()), "sha256": file_hash(self.server)},
                "runtime_files": [{"path": path, "sha256": approved[path]} for path in sorted(runtime)],
                "loaded_model": {"path": str(self.model.resolve()), "sha256": expected["model_sha256"]},
                "template": {"path": str(self.template.resolve()), "sha256": expected["template_sha256"]},
                "command": actual_command, "effective_settings": actual_settings}
        if pin is not None:result["model_file_pin"]=pin
        return result


def from_qualification_worker(proc, argv, server, model, template, url, invoke,
                              log_path, settings_path, parse_settings):
    """Called with the actual Popen/client by qualify_setting_experiment.worker.

    Public inputs cannot manufacture this Python object. All OS/file/settings
    checks still run at every use; an old object is not continuing authority.
    """
    return QualifiedWorker(_HOST_TOKEN, proc, argv, server, model, template, url, invoke,
                           log_path, settings_path, parse_settings)


def from_owned_rocm_dio_worker(proc, argv, server, model, template, url, invoke,
                               log_path, settings_path, model_pin):
    """Owner launcher must create/hash model_pin before Popen and keep it held.

    This factory neither launches anything nor changes any saved arguments.
    Its startup log must be the complete stdout/stderr sink of that Popen.
    A snapshot proves actual process/listener/HIP modules and DIO startup facts.
    """
    require(isinstance(model_pin,PrelaunchGGUFFilePin))
    model_pin.snapshot()
    worker=QualifiedWorker(_HOST_TOKEN,proc,argv,server,model,template,url,invoke,
                           log_path,settings_path,None)
    worker.kind="rocm_dio";worker.model_pin=model_pin
    return worker
