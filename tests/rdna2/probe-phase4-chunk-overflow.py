#!/usr/bin/env python3
"""One-turn two-chunk overflow probe; inference requires explicit --run-live."""
import argparse, hashlib, importlib.util, json, os, re, sqlite3, sys
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import urllib.request

ROOT = Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-closeout-functional-20261212K")
BASE = Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-current-20261211-141513\live-final-current\threshold85-request.json")
CONV = "phase4-chunk-overflow-20261212-v3"
CTX, OUT, SERVER_OUTPUT_CAP, THRESHOLD = 40960, 512, 32768, 34816
FAILURE_CONTEXT = {}

def load_runner():
    path = Path(__file__).with_name("run-phase4-closeout.py")
    spec = importlib.util.spec_from_file_location("phase4_chunk_probe_runner", path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    return module

def safe_root(path):
    root = Path(path).resolve(strict=True)
    if root.drive.upper() != "D:" or root.name != ROOT.name or not (root / "documents").is_dir():
        raise RuntimeError("probe requires the existing K evidence root on D:")
    return root

def norm(path): return os.path.normcase(str(Path(path).resolve()))

def checked_branch(runner, headers, previous):
    branch, choices = runner.branch_from(headers, previous)
    if not branch or not any(isinstance(choice, dict) and choice.get("branch_id") == branch for choice in choices):
        raise RuntimeError("response omitted the selected archive branch receipt")
    return branch, choices

def trace_pin(root, sequence, label):
    path=root/"raw-trace"/f"{sequence:03d}-{label}-metadata.json"
    if not path.is_file(): raise RuntimeError(f"raw request trace metadata missing: {path.name}")
    value=json.loads(path.read_bytes().decode("utf-8"))
    return {"metadata_file":path.name,"request_sha256":value.get("request_sha256"),
            "response_sha256":value.get("response_sha256"),"http_status":value.get("status")}

def load_exchange(root, sequence, label, expected_request):
    stem=root/"raw-trace"/f"{sequence:03d}-{label}"
    metadata=json.loads(Path(str(stem)+"-metadata.json").read_bytes())
    request=Path(str(stem)+"-request.json").read_bytes()
    response=Path(str(stem)+"-response.bin").read_bytes()
    if metadata.get("status")!=200 or metadata.get("request_sha256")!=hashlib.sha256(request).hexdigest() or \
            metadata.get("response_sha256")!=hashlib.sha256(response).hexdigest() or json.loads(request)!=expected_request:
        raise RuntimeError("saved chunk exchange does not match the exact probe request")
    return json.loads(response),metadata["response_headers"],metadata["elapsed_seconds"]

def call_record(response, wanted):
    message = (response.get("choices") or [{}])[0].get("message", {})
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "read_text_file":
        raise RuntimeError("expected one read_text_file call")
    call = calls[0]
    try: args = json.loads(call["function"]["arguments"])
    except Exception as exc: raise RuntimeError("malformed read_text_file arguments") from exc
    if not isinstance(args, dict) or norm(args.get("path", "")) != norm(wanted):
        raise RuntimeError("model did not select the expected chunk in order")
    return message, call

def exact_recall(text, facts, paths):
    try: rows = json.loads(text)
    except Exception: return False, {"format_valid_json_array": False, "checks": []}
    if not isinstance(rows, list) or len(rows) != 2 or any(not isinstance(x, dict) for x in rows):
        return False, {"format_valid_json_array": False, "checks": []}
    checks=[]
    for marker,value,caveat,path in zip((x[0] for x in facts),(x[1] for x in facts),(x[2] for x in facts),paths):
        row=next((x for x in rows if x.get("marker")==marker),None)
        p=bool(row and norm(row.get("exact_path",""))==norm(path))
        c=bool(row and row.get("caveat") in (caveat,caveat+"."))
        ok=bool(row and row.get("numeric_value")==value and p and c)
        checks.append({"marker":marker,"pass":ok,"path_pass":p,"caveat_pass":c})
    return all(x["pass"] for x in checks), {"format_valid_json_array":True,"checks":checks}

def fresh_conversation(dbpath):
    if not dbpath.is_file(): return
    uri=dbpath.resolve().as_uri()+"?mode=ro"
    with sqlite3.connect(uri,uri=True,timeout=10) as db:
        if db.execute("SELECT 1 FROM branches WHERE conversation_id=? LIMIT 1",(CONV,)).fetchone():
            raise RuntimeError("probe conversation already exists; refusing to overwrite prior evidence")

def exact_source(runner, branch, result, fixture, profile_id, conversation_id):
    if not result.get("pass") or not result.get("source_id"):
        raise RuntimeError("archive search/get did not return a source identity")
    got, _, _ = runner.post("/v1/memory/get", {"profile_id":profile_id,
        "conversation_id":conversation_id,"branch_id":branch,"source_id":result["source_id"]},
        branch,"memory-get-exact",90)
    payload=got.get("payload")
    expected=Path(fixture["path"]).read_bytes().decode("utf-8")
    if not isinstance(payload,dict) or payload.get("content") != expected:
        raise RuntimeError("archive source bytes differ from the complete original chunk")
    return {**result,"exact_payload_bytes":len(payload["content"].encode("utf-8")),
            "exact_payload_sha256":hashlib.sha256(payload["content"].encode("utf-8")).hexdigest(),
            "matches_complete_chunk_bytes":True}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT); ap.add_argument("--port",type=int,default=11565)
    ap.add_argument("--run-live",action="store_true",help="launch an isolated bounded server, run probe, and stop only its owned PID")
    ap.add_argument("--resume-second-sequence",type=int,help="reuse two consecutive hash-verified tool exchanges")
    args=ap.parse_args(); root=safe_root(args.root)
    os.environ["PYTHONPYCACHEPREFIX"]=str(root/"tmp"/"pycache-chunk-overflow")
    run=load_runner(); run.PORT=args.port; run.CONV=CONV
    facts=[run.FACTS[0],run.FACTS[1]]
    paths=[root/"documents"/"overflow-sequential-chunk-a.txt",root/"documents"/"overflow-sequential-chunk-b.txt"]
    for p in paths:
        if p.exists() and (p.is_symlink() or not p.is_file() or p.resolve().parent!=(root/"documents").resolve()):
            raise RuntimeError("chunk fixture path is not a safe regular file under documents")
    if not args.run_live:
        print(json.dumps({"status":"preflight_only","model_calls":0,"root":str(root),"paths":[str(p) for p in paths]})); return 0
    out=root/"chunk-overflow-result.json"
    if out.exists(): raise RuntimeError("one-shot receipt already exists; refusing to overwrite")
    profile_hash=hashlib.sha256(run.PROFILE.encode()).hexdigest()
    if args.resume_second_sequence is None:
        fresh_conversation(root/"archive"/profile_hash/"archive.sqlite")
    r=run.Closeout(SimpleNamespace(root=root,ctx=CTX,health_timeout=180,host_tool_fixture=False))
    base=json.loads(BASE.read_text(encoding="utf-8")); r.tools=base.get("tools")
    if not isinstance(r.tools,list) or len(r.tools)!=134: raise RuntimeError("expected the full 134-tool manifest")
    r.template={k:base[k] for k in ("top_p","top_k","min_p","repeat_penalty","presence_penalty","frequency_penalty") if k in base}
    r.template["seed"]=20261212
    r.template["parallel_tool_calls"]=False
    policy=root/"auto-ssd-policy.json"
    if not policy.is_file(): raise RuntimeError("preserved K runtime policy is missing; refusing to create or replace it")
    policy_data=json.loads(policy.read_bytes().decode("utf-8"))
    if not isinstance(policy_data,dict) or policy_data.get("cache_dir")!=str(root/"ssd-cache"):
        raise RuntimeError("preserved K runtime policy does not point to its existing cache")
    # Keep old launch evidence; the owned child uses the next monotonically
    # increasing launch index and a separate port.
    old_launches=[int(m.group(1)) for p in root.glob("server-*") if (m:=re.match(r"server-(\d+)(?:-launch\.json|\.log)$",p.name))]
    r.launch_i=max(old_launches,default=0)
    launch_record=r.launch()
    FAILURE_CONTEXT.update({"launch":launch_record,"stage":"launched","runner":r,"root":str(root),"port":args.port})
    with urllib.request.urlopen(r.url+"/health",timeout=10) as health:
        if health.status!=200: raise RuntimeError("owned isolated B1 server is not healthy")
    transcript=json.loads((root/"cycles-transcript.json").read_text(encoding="utf-8"))
    systems=[m for m in transcript if m.get("role")=="system"]
    if len(systems)!=1 or not isinstance(systems[0].get("content"),str): raise RuntimeError("K transcript lacks one pinned system message")
    r.history=[systems[0]]; r.branch="main"
    existing=[int(m.group(1)) for p in (root/"raw-trace").glob("*-request.json") if (m:=re.match(r"(\d+)-",p.name))]
    r.exchange=max(existing,default=0)
    for p in (root/"documents",root/"tmp"): p.mkdir(parents=True,exist_ok=True)
    # A crosses 85% after the full setup and leaves room before the physical
    # context limit. B stays small. Never overwrite differing fixture bytes.
    fixture=[]
    for index,(path,fact,lines) in enumerate(zip(paths,facts,(520,8))):
        marker,value,caveat=fact
        next_path=f"NEXT_CHUNK_PATH={paths[1].resolve()}\n" if index==0 else "END_OF_DOCUMENT\n"
        raw=(f"{marker}: numeric_value={value}; exact_path={path.resolve()}; caveat: {caveat}.\n"+
             next_path+
             "".join(f"segment{i:04d} alpha beta gamma delta epsilon\n" for i in range(lines))).encode("utf-8")
        if path.exists() and path.read_bytes()!=raw: raise RuntimeError("preserved chunk bytes differ; refusing overwrite")
        if not path.exists(): path.write_bytes(raw)
        toks=r.token_count(raw.decode("utf-8"))
        if index==0 and not 3000<=toks<=6200: raise RuntimeError(f"chunk A token count unsuitable: {toks}")
        if index==1 and not 40<=toks<=800: raise RuntimeError(f"chunk B token count unsuitable: {toks}")
        fixture.append({"path":str(path.resolve()),"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"token_count":toks,"marker":marker})
    prompt={"role":"user","content":("Read two parts of one document using read_text_file, one call at a time. The first part is "+
        str(paths[0])+". Read just that part now. Its tool result contains NEXT_CHUNK_PATH. Read only that path next. "+
        "After both results, return exactly a JSON array with one object per part and keys marker, numeric_value, exact_path, caveat. "+
        "Copy exact values and caveats from the files. No prose or other tools.")}
    r.history.append(prompt)
    if sum(m.get("role")=="user" for m in r.history)!=1: raise RuntimeError("expected one user turn")
    forced={"type":"function","function":{"name":"read_text_file"}}
    pins=launch_record["sha256"]
    manifest_hash=hashlib.sha256(json.dumps(r.tools,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

    first_body=r.body(r.history,forced)
    if args.resume_second_sequence is None:
        first_seq=r.exchange+1
        first,h1,t1=r.post("/v1/chat/completions",first_body,r.branch,"chunk-overflow-first-tool",900)
    else:
        first_seq=args.resume_second_sequence-1
        first,h1,t1=load_exchange(root,first_seq,"chunk-overflow-first-tool",first_body)
    b1,choices1=checked_branch(r,h1,r.branch); m1,c1=call_record(first,paths[0])
    if {k.lower():v for k,v in h1.items()}.get("x-llama-compaction-id"):
        raise RuntimeError("first-chunk request compacted; boundary is not isolated")
    a=paths[0].read_bytes().decode("utf-8"); r.branch=b1
    r.history.extend([m1,{"role":"tool","name":"read_text_file","tool_call_id":c1["id"],"content":a}])
    if sum(m.get("role")=="user" for m in r.history)!=1: raise RuntimeError("first result added a user message")
    second_body=r.body(r.history,forced)
    if args.resume_second_sequence is None:
        second_seq=r.exchange+1
        second,h2,t2=r.post("/v1/chat/completions",second_body,b1,"chunk-overflow-second-continuation",900)
    else:
        second_seq=args.resume_second_sequence
        second,h2,t2=load_exchange(root,second_seq,"chunk-overflow-second-continuation",second_body)
    b2,choices2=checked_branch(r,h2,b1); m2,c2=call_record(second,paths[1]); headers2={k.lower():v for k,v in h2.items()}
    cid=headers2.get("x-llama-compaction-id")
    if not cid: raise RuntimeError("second-chunk continuation has no between-chunk compaction receipt")
    status=r.compaction(cid,b2); receipt=status.get("receipt",{}) if isinstance(status,dict) else {}
    if receipt.get("status")!="completed" or receipt.get("trigger") not in ("context_overflow","output_reserve") or type(receipt.get("tokens_before")) is not int or receipt["tokens_before"]<=THRESHOLD:
        raise RuntimeError("continuation compaction was not completed above the 85% threshold")
    saved1=r.search_get(b2,facts[0][0],[facts[0][0],facts[0][1],str(paths[0].resolve()),facts[0][2]],role="tool")
    if not saved1.get("pass"): raise RuntimeError("first chunk did not become an exact durable tool source")
    saved1=exact_source(r,b2,saved1,fixture[0],run.PROFILE,CONV)
    if saved1["source_id"] not in receipt.get("raw_source_ids",[]): raise RuntimeError("receipt omitted first chunk raw source")
    r.branch=b2; b=paths[1].read_bytes().decode("utf-8")
    r.history.extend([m2,{"role":"tool","name":"read_text_file","tool_call_id":c2["id"],"content":b}])
    if sum(m.get("role")=="user" for m in r.history)!=1: raise RuntimeError("second result added a user message")
    final_seq=r.exchange+1
    final_body=r.body(r.history,"none")
    final_body["response_format"]={"type":"json_schema","json_schema":{"name":"two_chunk_exact_recall","strict":True,
        "schema":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"object","additionalProperties":False,
        "required":["marker","numeric_value","exact_path","caveat"],"properties":{"marker":{"type":"string"},
        "numeric_value":{"type":"string","pattern":"^[0-9]+$"},"exact_path":{"type":"string"},"caveat":{"type":"string"}}}}}}
    final,h3,t3=r.post("/v1/chat/completions",final_body,b2,"chunk-overflow-final-answer",900)
    b3,choices3=checked_branch(r,h3,b2); answer=(final.get("choices") or [{}])[0].get("message",{}).get("content") or ""
    exact_ok,exact=exact_recall(answer,facts,paths)
    if not exact_ok: raise RuntimeError("final exact two-chunk value/path/caveat check failed")
    after1=exact_source(r,b3,r.search_get(b3,facts[0][0],[facts[0][0],facts[0][1],str(paths[0].resolve()),facts[0][2]],role="tool"),fixture[0],run.PROFILE,CONV)
    saved2=exact_source(r,b3,r.search_get(b3,facts[1][0],[facts[1][0],facts[1][1],str(paths[1].resolve()),facts[1][2]],role="tool"),fixture[1],run.PROFILE,CONV)
    receipt_out={"schema":1,"status":"pass","conversation_id":CONV,"profile_id":run.PROFILE,"branch_ids":[b1,b2,b3],
        "settings":{"context":CTX,"request_output_cap":OUT,"server_output_cap":SERVER_OUTPUT_CAP,"tool_count":len(r.tools),
            "runtime_argv":launch_record.get("argv"),"port":args.port,"owned_pid":launch_record.get("pid")},
        "pins":{"binary_model_projector_sha256":pins,"tool_manifest_sha256":manifest_hash,
            "system_sha256":hashlib.sha256(systems[0]["content"].encode()).hexdigest(),
            "script_sha256":run.sha256_file(Path(__file__))},"chunks":fixture,
        "request_traces":{"first":trace_pin(root,first_seq,"chunk-overflow-first-tool"),
            "between_chunks":trace_pin(root,second_seq,"chunk-overflow-second-continuation"),
            "final":trace_pin(root,final_seq,"chunk-overflow-final-answer")},
        "first_request":{"elapsed_seconds":round(t1,4),"compaction_id":None},
        "between_chunks":{"elapsed_seconds":round(t2,4),"compaction_id":cid,"compaction_receipt":receipt,
            "first_source_in_raw_frontier":True,"first_chunk_after_compaction":saved1,"second_source_id":None},
        "after_final_archive_get":{"first_chunk":after1,"second_chunk":saved2},
        "final":{"elapsed_seconds":round(t3,4),"usage":final.get("usage"),"exact_recall":exact,"answer_sha256":hashlib.sha256(answer.encode()).hexdigest()},
        "user_message_count":1,"resumed_after_tool_exchanges":args.resume_second_sequence is not None,
        "updated_utc":datetime.now(timezone.utc).isoformat(timespec="seconds")}
    receipt_out["shutdown"]={"owned_pid_stopped":True,"launch_index":r.launch_i}
    r.stop()
    FAILURE_CONTEXT.pop("runner",None)
    run.atomic_json(out,receipt_out)
    print(json.dumps({"status":"pass","receipt":str(out),"compaction_id":cid,"branch_id":b3},separators=(",",":")))
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as e:
        # Never replace an existing receipt. The failure record is intentionally
        # metadata-only; raw payloads remain only in the request traces.
        try:
            runner=FAILURE_CONTEXT.pop("runner",None)
            if runner is not None:
                runner.stop()
                FAILURE_CONTEXT["owned_pid_stopped_on_failure"]=True
            failure_root=Path(FAILURE_CONTEXT.get("root",str(ROOT)))
            if failure_root.exists() and not (failure_root/"chunk-overflow-result.json").exists():
                launch=FAILURE_CONTEXT.get("launch",{})
                record={"schema":1,"status":"failed","reason":str(e)[:1000],
                    "settings":{"context":CTX,"request_output_cap":OUT,"server_output_cap":SERVER_OUTPUT_CAP},
                    "pins":launch.get("sha256",{}),
                    "runtime":{k:v for k,v in FAILURE_CONTEXT.items() if k!="runner"},
                    "updated_utc":datetime.now(timezone.utc).isoformat(timespec="seconds")}
                suffix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                destination=failure_root/f"chunk-overflow-result-{suffix}.failed.json"
                tmp=destination.with_suffix(".json.tmp")
                tmp.write_bytes((json.dumps(record,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
                os.replace(tmp,destination)
        except Exception:
            pass
        print(json.dumps({"status":"failed","reason":str(e)[:1000]},separators=(",",":")))
        raise SystemExit(1)
