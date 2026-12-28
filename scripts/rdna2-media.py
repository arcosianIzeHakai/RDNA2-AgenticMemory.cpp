#!/usr/bin/env python3
"""Client-agnostic local media CLI over the single /v1/runtime endpoint.

No dependencies beyond the Python standard library. Every operation is sent to
`/v1/runtime`; this wrapper never opens a second HTTP surface and reads the
server-owned media catalog/actions dynamically.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_BASE = "http://127.0.0.1:8080"


class RuntimeClient:
    def __init__(self, base, api_key=None):
        self.base = base.rstrip("/")
        self.api_key = api_key or os.environ.get("LLAMA_API_KEY", "")
        self._index = None

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def index(self):
        if self._index is None:
            status, data = self._request("GET", "/v1/runtime")
            if status != 200 or not isinstance(data, dict):
                raise RuntimeError("cannot read /v1/runtime index: " + str(data))
            self._index = {op["op"]: op for op in data.get("ops", []) if "op" in op}
        return self._index

    def _request(self, method, path, payload=None):
        url = self.base + path
        data = None
        if method == "POST":
            data = json.dumps(payload or {}).encode("utf-8")
        elif payload:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(
                {k: str(v) for k, v in payload.items()}
            )
        req = urllib.request.Request(url, data=data, method=method, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read().decode("utf-8", "replace")
                try:
                    return resp.status, json.loads(raw)
                except Exception:
                    return resp.status, raw
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                return exc.code, json.loads(raw)
            except Exception:
                return exc.code, raw

    def call(self, name, params=None):
        params = dict(params or {})
        methods = self.index().get(name, {}).get("methods", [])
        if "POST" in methods:
            body = {"op": name}
            body.update(params)
            status, data = self._request("POST", "/v1/runtime", body)
        else:
            status, data = self._request("GET", "/v1/runtime?op=" + urllib.parse.quote(name), params)
        if status != 200 or not isinstance(data, dict) or data.get("ok") is False:
            raise RuntimeError(f"{name} failed ({status}): {json.dumps(data, ensure_ascii=False)}")
        return data


def dump(value):
    print(json.dumps(value, indent=2, ensure_ascii=False))


def cmd_models(client, args):
    data = client.call("media.models")
    dump(data if args.json else {
        "defaults": data.get("defaults", {}),
        "actions": [
            {k: a.get(k) for k in ("id", "label", "capability", "op", "default_profile", "available", "required_fields", "optional_fields")}
            for a in data.get("actions", [])
        ],
        "profiles": [
            {k: p.get(k) for k in ("id", "kind", "family", "capabilities", "valid", "error") if k in p}
            for p in data.get("profiles", [])
        ],
        "schemas": data.get("schemas", []),
        "model_catalog": data.get("model_catalog", {}),
        "policy": data.get("policy", {}),
        "queue": data.get("queue", {}),
        "worker_info": data.get("worker_info", {}),
    })


def cmd_scan(client, args):
    data = client.call("media.scan_models", {"directory": str(Path(args.directory).resolve())})
    if args.json:
        dump(data)
    else:
        for item in data.get("discovered", []):
            print(f"{item.get('id')}  {item.get('kind')}/{item.get('family')}  {item.get('label', '')}")


def cmd_add_profile(client, args):
    raw = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    profile = json.loads(raw)
    dump(client.call("media.add_profile", {"profile": profile}))


def cmd_upload(client, args):
    path = Path(args.file)
    payload = {
        "kind": args.kind,
        "filename": path.name,
        "data_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
    }
    dump(client.call("media.upload_reference", payload))


def cmd_generate(client, args):
    catalog = client.call("media.models")
    actions = {a["id"]: a for a in catalog.get("actions", []) if "id" in a}
    action = args.action
    if action not in actions:
        raise RuntimeError("unknown media action; choose one of: " + ", ".join(sorted(actions)))
    definition = actions[action]
    op = definition.get("op")
    if not op:
        raise RuntimeError("server action has no runtime op")
    params = {"action": action, "capability": definition.get("capability"), "prompt": args.prompt}
    if args.profile:
        params["profile_id"] = args.profile
    for key, value in (args.param or []):
        params[key] = value
    if args.params_json:
        params.update(json.loads(args.params_json))
    if args.seed is not None:
        params["seed"] = args.seed
    if getattr(args, "latent_interp_2x", None) is not None:
        params["latent_interp_2x"] = args.latent_interp_2x
    if getattr(args, "latent_interp_alpha", None) is not None:
        params["latent_interp_alpha"] = args.latent_interp_alpha
    if getattr(args, "latent_interp_mode", None) is not None:
        params["latent_interp_mode"] = args.latent_interp_mode
    if getattr(args, "interp_flow_scale", None) is not None:
        params["interp_flow_scale"] = args.interp_flow_scale
    if getattr(args, "interp_rife_weights", None) is not None:
        params["interp_rife_weights"] = args.interp_rife_weights
    if args.conversation:
        params["conversation_id"] = args.conversation
    if args.branch:
        params["branch_id"] = args.branch
    submitted = client.call(op, params)
    job_id = submitted.get("job_id")
    if not job_id:
        raise RuntimeError("server did not return job_id")
    print(f"job_id: {job_id}")
    if args.no_wait:
        dump(submitted)
        return
    job = wait_job(client, job_id, args.timeout)
    dump(job)
    if job.get("state") != "completed":
        raise SystemExit(1)
    if args.out:
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        for index, artifact in enumerate(job.get("artifacts", [])):
            result = client.call("media.artifact", {"job_id": job_id, "index": index, "offset": 0, "length": 8 << 20})
            raw = base64.b64decode(result.get("data_base64", ""))
            suffix = {"image/png": ".png", "audio/wav": ".wav", "video/x-msvideo": ".avi"}.get(artifact.get("mime"), "")
            total = int(result.get("total_bytes", len(raw)))
            offset = int(result.get("next_offset", len(raw)))
            output = outdir / f"{job_id}-{index}{suffix}"
            # Stream chunks to disk instead of accumulating the whole artifact
            # in memory; publish via a partial file so a failed fetch leaves
            # no truncated output at the final path.
            partial = output.with_name(output.name + ".partial")
            with partial.open("wb") as fh:
                fh.write(raw)
                while offset < total:
                    part = client.call("media.artifact", {"job_id": job_id, "index": index, "offset": offset, "length": 8 << 20})
                    chunk = base64.b64decode(part.get("data_base64", ""))
                    fh.write(chunk)
                    offset = int(part.get("next_offset", offset + len(chunk)))
            partial.replace(output)
            print("saved:", output)


def wait_job(client, job_id, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.call("media.status", {"job_id": job_id})
        job = data.get("job") or {}
        if job.get("state") in ("completed", "failed", "cancelled", "interrupted"):
            return job
        time.sleep(0.5)
    raise RuntimeError("timed out waiting for media job " + job_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=os.environ.get("LLAMA_SERVER_URL", DEFAULT_BASE),
                        help="server base URL (default %(default)s; only /v1/runtime is called)")
    parser.add_argument("--api-key", default=None, help="bearer token (default: LLAMA_API_KEY)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("models", help="show actions, profiles, defaults and schemas")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("scan", help="scan a local model folder")
    p.add_argument("directory")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("add-profile", help="add a profile from JSON file (- for stdin)")
    p.add_argument("file")
    p.set_defaults(func=cmd_add_profile)

    p = sub.add_parser("set-default", help="set a server-owned default profile")
    p.add_argument("capability")
    p.add_argument("profile_id")
    p.set_defaults(func=lambda c, a: dump(c.call("media.set_default", {"capability": a.capability, "profile_id": a.profile_id})))

    p = sub.add_parser("defaults", help="show server-owned defaults")
    p.set_defaults(func=lambda c, a: dump(c.call("media.defaults")))

    p = sub.add_parser("generate", help="generate via an action advertised by media.models")
    p.add_argument("action", help="e.g. create_image, create_video, create_video_from_audio, create_video_with_audio, create_audio, generate_speech")
    p.add_argument("prompt")
    p.add_argument("--profile", default=None, help="profile override; omitted uses the server default")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--latent-interp-2x", dest="latent_interp_2x", action="store_true", default=None,
                   help="LTX latent 2x interpolation on (default: off unless set)")
    p.add_argument("--no-latent-interp-2x", dest="latent_interp_2x", action="store_false",
                   help="LTX latent 2x interpolation off")
    p.add_argument("--latent-interp-alpha", dest="latent_interp_alpha", type=float, default=None,
                   help="LTX latent interpolation alpha in [0,1] (default 0.70 when enabled)")
    p.add_argument("--latent-interp-mode", dest="latent_interp_mode", default=None,
                   choices=("slerp", "lerp", "cog", "block_flow", "dis_flow", "fsr3_of", "rife_hip"),
                   help="LTX latent interpolation mode (default slerp when enabled)")
    p.add_argument("--interp-flow-scale", dest="interp_flow_scale", type=float, default=None,
                   choices=(0.25, 0.5, 1.0), help="motion pyramid scale for block_flow/dis_flow/fsr3_of (default 0.5)")
    p.add_argument("--interp-rife-weights", dest="interp_rife_weights", default=None,
                   help="packed flat-binary RIFE weights (tools/pack_rife_weights.py) (required for rife_hip; omit to use the packaged licenses/rife/rife-4.25.packed on the server)")
    p.add_argument("--conversation", default=None)
    p.add_argument("--branch", default=None)
    p.add_argument("--param", action="append", metavar="KEY=VALUE", help="generation field (repeatable)")
    p.add_argument("--params-json", default=None, help="merged generation fields JSON object")
    p.add_argument("--timeout", type=float, default=900.0)
    p.add_argument("--no-wait", action="store_true")
    p.add_argument("--out", default=None, help="directory to save verified artifacts")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("status", help="show job status")
    p.add_argument("job_id")
    p.add_argument("--wait", action="store_true")
    p.add_argument("--timeout", type=float, default=900.0)
    p.set_defaults(func=lambda c, a: dump(wait_job(c, a.job_id, a.timeout) if a.wait else c.call("media.status", {"job_id": a.job_id})))

    p = sub.add_parser("cancel", help="cancel the active media job")
    p.add_argument("job_id")
    p.set_defaults(func=lambda c, a: dump(c.call("media.cancel", {"job_id": a.job_id})))

    p = sub.add_parser("artifact", help="fetch an artifact chunk or save it")
    p.add_argument("job_id")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=lambda c, a: dump(c.call("media.artifact", {"job_id": a.job_id, "index": a.index})) if not a.out else Path(a.out).write_bytes(base64.b64decode(c.call("media.artifact", {"job_id": a.job_id, "index": a.index}).get("data_base64", ""))))

    p = sub.add_parser("upload", help="upload a local reference image or WAV")
    p.add_argument("kind", choices=("image", "audio"))
    p.add_argument("file")
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("list-references", help="list uploaded references")
    p.set_defaults(func=lambda c, a: dump(c.call("media.list_references")))

    args = parser.parse_args()
    client = RuntimeClient(args.base, args.api_key)
    # Convert repeatable KEY=VALUE pairs for generate.
    if getattr(args, "param", None):
        parsed = []
        for item in args.param:
            if "=" not in item:
                raise SystemExit("--param must be KEY=VALUE: " + item)
            key, value = item.split("=", 1)
            try:
                value = json.loads(value)
            except Exception:
                pass
            parsed.append((key, value))
        args.param = parsed
    try:
        args.func(client, args)
    except Exception as exc:
        print("error:", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
