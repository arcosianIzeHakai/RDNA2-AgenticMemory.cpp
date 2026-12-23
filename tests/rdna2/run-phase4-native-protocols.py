"""Own one isolated test server while running the bounded native protocol probes."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-closeout-functional-20261212K")


def main():
    spec = importlib.util.spec_from_file_location("phase4_protocol_owner", Path(__file__).with_name("run-phase4-closeout.py"))
    run = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = run
    spec.loader.exec_module(run)
    r = run.Closeout(SimpleNamespace(root=ROOT, ctx=40960, health_timeout=180, host_tool_fixture=True))
    for path in ROOT.glob("server-*-launch.json"):
        match = re.fullmatch(r"server-(\d+)-launch\.json", path.name)
        if match:
            r.launch_i = max(r.launch_i, int(match.group(1)))
    result = {"schema": 1, "scope": "isolated protocol functional checks", "server_stopped": False}
    out = ROOT / "native-protocol-owner.json"
    code = 1
    try:
        launch = r.launch()
        result["launch"] = {"pid": launch["pid"], "index": r.launch_i, "sha256": launch["sha256"]}
        run.atomic_json(out, result)
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("probe-phase4-native-protocols.py")),
                "--root", str(ROOT), "--port", str(run.PORT), "--protocol", "both", "--run-live"],
                cwd=Path(__file__).resolve().parents[2], env=os.environ.copy(),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
        code = child.returncode
        result["probe_exit_code"] = code
    except Exception as exc:
        result["error"] = str(exc)[:1000]
    finally:
        r.stop()
        result["server_stopped"] = True
        result["probe_process_passed"] = code == 0
        run.atomic_json(out, result)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
