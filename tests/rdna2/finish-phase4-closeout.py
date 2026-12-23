"""Finish remaining independent gates from preserved Phase 4 K evidence."""
import hashlib, importlib.util, json, pathlib, re, sqlite3, sys, time
from types import SimpleNamespace
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts" / "rdna2"))
from phase4_closeout_integrity import score_exact_recall

ROOT=pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase4-closeout-functional-20261212K")

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod; spec.loader.exec_module(mod); return mod

def receipt_ids(root,profile,conversation,branch):
    sub=hashlib.sha256(profile.encode()).hexdigest()
    db=(root/"archive"/sub/"archive.sqlite").resolve().as_uri()+"?mode=ro"
    with sqlite3.connect(db,uri=True,timeout=10) as conn:
        rows=conn.execute("SELECT DISTINCT e.source_id FROM events e JOIN branch_archive_events b ON b.source_id=e.source_id WHERE b.conversation_id=? AND b.branch_id=? AND e.kind='runtime_archive_call_v1'",(conversation,branch)).fetchall()
    return {str(r[0]) for r in rows}

def main():
    if ROOT.drive.upper()!="D:" or not ROOT.is_dir(): raise RuntimeError("preserved K root missing/outside D:")
    runfile=pathlib.Path(__file__).with_name("run-phase4-closeout.py")
    run=load("phase4_closeout_runner",runfile)
    args=SimpleNamespace(root=ROOT.resolve(),ctx=40960,health_timeout=180,host_tool_fixture=True)
    r=run.Closeout(args); r.facts=run.FACTS[:3]
    template=json.loads(run.BASE.read_text(encoding="utf-8")); r.tools=template["tools"]
    r.template={k:template[k] for k in ("top_p","top_k","min_p","repeat_penalty","presence_penalty","frequency_penalty","seed") if k in template}; r.template["seed"]=20261212
    trace=ROOT/"raw-trace"; stem="032-extra-two-text-parts-overflow"
    req=json.loads((trace/f"{stem}-request.json").read_text(encoding="utf-8"))
    resp=json.loads((trace/f"{stem}-response.bin").read_text(encoding="utf-8"))
    meta=json.loads((trace/f"{stem}-metadata.json").read_text(encoding="utf-8"))
    if not resp.get("choices") or not isinstance(req.get("messages"),list): raise RuntimeError("cannot rehydrate saved exchange 032")
    r.history=list(req["messages"])+[resp["choices"][0]["message"]]
    hh={k.lower():v for k,v in meta.get("response_headers",{}).items()}; r.branch=hh.get("x-llama-branch-id","")
    if not r.branch: raise RuntimeError("exchange 032 has no branch ID")
    r.records=[json.loads((ROOT/f"cycle-{i}-result.json").read_text(encoding="utf-8")) for i in range(1,4)]
    for p in trace.glob("*-request.json"):
        try:r.exchange=max(r.exchange,int(p.name.split("-",1)[0]))
        except Exception:pass
    for p in ROOT.glob("server-*-launch.json"):
        m=re.fullmatch(r"server-(\d+)-launch\.json",p.name)
        if m:r.launch_i=max(r.launch_i,int(m.group(1)))
    only_stop="--only-stop" in sys.argv
    only_owned="--only-owned" in sys.argv
    only_recall="--only-recall" in sys.argv
    if sum((only_stop,only_owned,only_recall))>1: raise RuntimeError("choose only one focused mode")
    out=ROOT/("remaining-lifecycle-final.json" if (only_owned or only_recall) else ("remaining-lifecycle-stop.json" if only_stop else "remaining-lifecycle-owned-note.json"))
    if only_recall and out.exists():
        prior_attempts=[]
        for candidate in ROOT.glob("remaining-lifecycle-recall-attempt-*.json"):
            match=re.fullmatch(r"remaining-lifecycle-recall-attempt-(\d+)\.json",candidate.name)
            if match: prior_attempts.append(int(match.group(1)))
        out=ROOT/f"remaining-lifecycle-recall-attempt-{max(prior_attempts,default=0)+1:02d}.json"
    required=("api_retrieval_before_restart","model_owned_archive_search","model_owned_archive_get","stopped_partial","api_retrieval_after_restart","model_recall_after_restart")
    state={"schema":1,"root":str(ROOT),"passed_cycles_reused":[1,2,3],"original_summary_untouched":True,"required_gates":list(required),"gates":{}}
    def save(key,val):
        state["gates"][key]=val; state["overall_pass"]=all(state["gates"].get(k,{}).get("pass") is True for k in required)
        state["updated_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()); run.atomic_json(out,state)
    try:
        stop_receipt=json.loads((ROOT/"remaining-lifecycle-stop.json").read_text(encoding="utf-8"))
        owned_pass_path=ROOT/"remaining-lifecycle-native-tools-pass.json"
        prior_path=owned_pass_path if only_recall and owned_pass_path.is_file() else ROOT/"remaining-lifecycle-final.json" if (ROOT/"remaining-lifecycle-final.json").is_file() else ROOT/"remaining-lifecycle-owned-note.json"
        prior_receipt=json.loads(prior_path.read_text(encoding="utf-8"))
        if only_owned or only_recall:
            # These gates were already exercised and archived in preserved K runs. Reuse their receipts;
            # the focused retry must not re-run the Stop lifecycle or duplicate prior probes.
            for key in ("api_retrieval_before_restart","stopped_partial","api_retrieval_after_restart"):
                val=stop_receipt.get("gates",{}).get(key)
                if not isinstance(val,dict): raise RuntimeError(f"prior Stop receipt lacks {key}")
                copied=dict(val);copied["reused_prior_evidence"]=True;save(key,copied)
            for key in ("model_owned_archive_search","model_owned_archive_get"):
                val=prior_receipt.get("gates",{}).get(key)
                if not isinstance(val,dict): raise RuntimeError(f"prior owned-tool receipt lacks {key}")
                copied=dict(val);copied["reused_prior_probe"]=True;save(key,copied)
        if only_recall:
            stop_gate=stop_receipt.get("gates",{}).get("stopped_partial",{})
            trace_path=pathlib.Path(stop_gate.get("trace_path",""))
            if not trace_path.is_absolute(): trace_path=(ROOT/trace_path).resolve()
            if not trace_path.resolve().is_relative_to(ROOT.resolve()): raise RuntimeError("passing Stop trace escaped K evidence root")
            trace_meta=json.loads(trace_path.with_suffix(".json").read_text(encoding="utf-8"))
            raw_sse=trace_path.read_bytes(); trace_hash=hashlib.sha256(raw_sse).hexdigest()
            api_gate=stop_receipt.get("gates",{}).get("api_retrieval_after_restart",{})
            branch=trace_meta.get("branch",""); choices=trace_meta.get("branch_choices",[])
            if (trace_meta.get("pass") is not True or trace_meta.get("native_stop_status")!=204 or
                    trace_meta.get("marker_seen") is not True or not branch or
                    not any(isinstance(choice,dict) and choice.get("branch_id")==branch for choice in choices) or
                    trace_meta.get("response_sha256")!=trace_hash or stop_gate.get("response_sha256")!=trace_hash or
                    trace_meta.get("archive_get",{}).get("source_id")!=stop_gate.get("source_id") or
                    api_gate.get("stop_source_id")!=stop_gate.get("source_id")):
                raise RuntimeError("passing Stop trace, archived assistant receipt, and post-restart API acknowledgement do not match")
            r.branch=branch
        launch=r.launch(); state["continuation_launch"]={"pid":launch.get("pid"),"launch_index":r.launch_i}; run.atomic_json(out,state)
        facts=[]; source_receipts=[]
        for i,(m,v,c) in enumerate(r.facts,1):
            manifest_path=ROOT/"documents"/f"cycle-{i}-manifest.json"
            manifest=json.loads(manifest_path.read_text(encoding="utf-8")); source_path=pathlib.Path(manifest["path"]).resolve()
            if source_path.parent != (ROOT/"documents").resolve(): raise RuntimeError("cycle source escaped the immutable documents directory")
            source_bytes=source_path.read_bytes(); line=next((x for x in source_bytes.decode("utf-8").splitlines() if x.startswith(m+":")),"")
            match=re.fullmatch(re.escape(m)+r": numeric_value="+re.escape(v)+r"; exact_path=(.*); caveat: (.*)",line)
            if not match or pathlib.Path(match.group(1)).resolve()!=source_path or not match.group(2).endswith("."):
                raise RuntimeError(f"cycle {i} immutable source line does not match manifest/expected fact")
            facts.append((m,v,manifest["path"],match.group(2)))
            source_receipts.append({"path":str(source_path),"sha256":hashlib.sha256(source_bytes).hexdigest(),"manifest_path":str(manifest_path),"manifest_sha256":hashlib.sha256(manifest_path.read_bytes()).hexdigest()})
        original_request=trace/"032-extra-two-text-parts-overflow-request.json"
        original=json.loads(original_request.read_text(encoding="utf-8")); extra_expected=[("PHASE4_EXTRA_PART_A_20261212","672904"),("PHASE4_EXTRA_PART_B_20261212","318557")]
        extra_texts={}
        for message in original.get("messages",[]):
            content=message.get("content")
            if message.get("role")=="user" and isinstance(content,list):
                for part in content:
                    text=part.get("text","") if isinstance(part,dict) else ""
                    for marker,_ in extra_expected:
                        if marker+"; exact_value=" in text: extra_texts[marker]=text
        for marker,value in extra_expected:
            text=extra_texts.get(marker,"")
            line=next((x.strip() for x in text.splitlines() if x.strip().startswith(marker+";")),"")
            match=re.fullmatch(re.escape(marker)+r"; exact_value="+re.escape(value)+r"; exact_caveat=(.*)",line)
            if not match or not match.group(1).endswith("."): raise RuntimeError(f"original text-part source missing exact caveat for {marker}")
            facts.append((marker,value,"",match.group(1)))
        request_bytes=original_request.read_bytes()
        source_receipts.append({"path":str(original_request),"sha256":hashlib.sha256(request_bytes).hexdigest()})
        def api_all():
            rows=[]
            for m,v,p,c in facts: rows.append(r.search_get(r.branch,m,[m,v,c]+([p] if p else [])))
            return {"pass":all(x.get("pass") for x in rows),"results":[{"pass":x.get("pass"),"source_id":x.get("source_id")} for x in rows]}
        if not (only_owned or only_recall): save("api_retrieval_before_restart",api_all())

        def owned(name,mark,args,prompt,label):
            before_branch=r.branch; before=receipt_ids(ROOT,run.PROFILE,run.CONV,before_branch)
            body=r.body(r.history+[{"role":"user","content":prompt}],{"type":"function","function":{"name":name}},stream=False);body["seed"]=49817;body["max_tokens"]=512
            try:
                response,hs,elapsed=r.post("/v1/chat/completions",body,before_branch,label,600)
                branch,_=r.branch_from(hs,before_branch);r.branch=branch; after=receipt_ids(ROOT,run.PROFILE,run.CONV,branch);new=sorted(after-before);verified=[]
                for sid in new:
                    got,_,_=r.post("/v1/memory/get",{"profile_id":run.PROFILE,"conversation_id":run.CONV,"branch_id":branch,"source_id":sid},branch,label+"-receipt",90)
                    payload=got.get("payload",{});call=payload.get("call",{});fn=call.get("function",{});raw=fn.get("arguments","")
                    try: parsed=json.loads(raw)
                    except Exception: parsed=None
                    res=payload.get("result",{});ok=fn.get("name")==name and parsed==args and isinstance(res,dict) and res.get("isError") is not True
                    verified.append({"source_id":sid,"pass":ok,"tool_name":fn.get("name"),"arguments_sha256":hashlib.sha256(raw.encode()).hexdigest()})
                return {"pass":bool(verified) and all(x["pass"] for x in verified),"branch_before":before_branch,"branch_after":branch,"receipt_ids_before":sorted(before),"receipt_ids_after":sorted(after),"new_receipts":verified,"seconds":elapsed}
            except Exception as e:
                after=receipt_ids(ROOT,run.PROFILE,run.CONV,r.branch)
                return {"pass":False,"branch_before":before_branch,"branch_after":r.branch,"receipt_ids_before":sorted(before),"receipt_ids_after":sorted(after),"new_receipt_ids":sorted(after-before),"failure":str(e)[:700]}
        if only_recall:
            # Native owned-tool receipts are intentionally reused here; this pass is only the
            # post-restart cached model recall over the already-verified branch.
            pass
        elif only_owned:
            marker,value,_,_=facts[0]
            search_args={"query":marker,"limit":1}
            search_wire='<tool_call>\n'+json.dumps({'name':'archive_search','arguments':search_args})+'\n</tool_call>'
            save("model_owned_archive_search",owned("archive_search",marker,search_args,f"Wire-protocol test. Carry out exactly this one tool invocation, even if you already know the information:\n{search_wire}\nAfter receiving its tool result, stop calling tools and reply DISPATCH_OK. This tests execution, not factual answering.","remaining-owned-search"))
            api_hit=r.search_get(r.branch,marker,[marker,value,facts[0][2],facts[0][3]])
            source=api_hit.get("source_id","")
            get_args={"source_id":source,"text_offset":0,"max_bytes":12000}
            get_wire='<tool_call>\n'+json.dumps({'name':'archive_get','arguments':get_args})+'\n</tool_call>'
            save("model_owned_archive_get",owned("archive_get",marker,get_args,f"Wire-protocol test. Carry out exactly this one tool invocation, even if you already know the information:\n{get_wire}\nAfter receiving its tool result, stop calling tools and reply DISPATCH_OK. This tests execution, not factual answering.","remaining-owned-get"))
        elif only_stop:
            previous=json.loads((ROOT/"remaining-lifecycle-owned-note.json").read_bytes())
            for key in ("model_owned_archive_search","model_owned_archive_get"):
                retained=dict(previous["gates"][key]);retained["reused_previous_probe"]=True;save(key,retained)
        else:
            marker,value,_,_=facts[0]
            search_args={"query":marker,"limit":1}
            search_wire='<tool_call>\n'+json.dumps({'name':'archive_search','arguments':search_args})+'\n</tool_call>'
            save("model_owned_archive_search",owned("archive_search",marker,search_args,f"Wire-protocol test. Carry out exactly this one tool invocation, even if you already know the information:\n{search_wire}\nAfter receiving its tool result, stop calling tools and reply DISPATCH_OK. This tests execution, not factual answering.","remaining-owned-search"))
            api_hit=r.search_get(r.branch,marker,[marker,value,facts[0][2],facts[0][3]])
            source=api_hit.get("source_id","")
            get_args={"source_id":source,"text_offset":0,"max_bytes":12000}
            get_wire='<tool_call>\n'+json.dumps({'name':'archive_get','arguments':get_args})+'\n</tool_call>'
            save("model_owned_archive_get",owned("archive_get",marker,get_args,f"Wire-protocol test. Carry out exactly this one tool invocation, even if you already know the information:\n{get_wire}\nAfter receiving its tool result, stop calling tools and reply DISPATCH_OK. This tests execution, not factual answering.","remaining-owned-get"))

        stopmarker="PHASE4_STOPPED_STREAM_20261212"
        if not (only_owned or only_recall):
          try:
            stopped=r.stopped_stream(); p=pathlib.Path(stopped["trace_path"]); raw=p.read_bytes(); hit=r.search_get(stopped["branch"],stopmarker,[stopmarker],role="assistant")
            ok=stopped.get("pass") is True and stopped.get("marker_seen") is True and b"[DONE]" not in raw and hit.get("pass") is True
            r.branch=stopped["branch"]; save("stopped_partial",{"pass":ok,"trace_path":str(p),"response_sha256":hashlib.sha256(raw).hexdigest(),"source_id":hit.get("source_id")})
          except Exception as e: save("stopped_partial",{"pass":False,"failure":str(e)[:700]})

        if not (only_owned or only_recall):
            r.stop(); launch=r.launch(); post=api_all(); stop_hit=r.search_get(r.branch,stopmarker,[stopmarker],role="assistant")
            post["pass"]=post["pass"] and stop_hit.get("pass") is True; post["stop_source_id"]=stop_hit.get("source_id");post["launch_pid"]=launch.get("pid")
            save("api_retrieval_after_restart",post)

        markers=", ".join(x[0] for x in facts)
        prompt={"role":"user","content":"Use the archived evidence to return exactly one JSON array item per requested marker: "+markers+". Each item must contain marker, numeric_value, and caveat. Copy each caveat verbatim from its source, with no paraphrase, substitutions, or added wording. Preserve the source value exactly. Do not include any other keys or prose."}
        body=r.body(r.history+[prompt],"none",stream=False);body["seed"]=83117;body["max_tokens"]=512
        body["response_format"]={"type":"json_schema","json_schema":{"name":"phase4_exact_archive_recall","strict":True,"schema":{"type":"array","minItems":5,"maxItems":5,"items":{"type":"object","additionalProperties":False,"required":["marker","numeric_value","caveat"],"properties":{"marker":{"type":"string"},"numeric_value":{"type":"string","pattern":"^[0-9]+$"},"caveat":{"type":"string","description":"Copy the original source caveat verbatim, without any wording or character changes."}}}}}}
        if only_owned:
            save("model_recall_after_restart",{"pass":False,"skipped":True,"reason":"--only-owned focused retry"})
        else:
          response,hs,elapsed=r.post("/v1/chat/completions",body,r.branch,"remaining-final-model-recall",600);answer=(response.get("choices") or [{}])[0].get("message",{}).get("content") or ""
          scored=score_exact_recall(answer,[(m,v,c) for m,v,_,c in facts])
          usage=response.get("usage",{});cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens",0)
          branch,_=r.branch_from(hs,r.branch);r.branch=branch
          scored["pass"]=scored["pass"] and type(cached) is int and cached>0
          save("model_recall_after_restart",{**scored,"fields":["marker","numeric_value","caveat"],"numeric_value_format_pattern":"^[0-9]+$","paths_verified_by_api":True,"source_receipts":source_receipts,"cached_tokens":cached,"usage":usage,"seconds":elapsed,"answer_sha256":hashlib.sha256(answer.encode()).hexdigest()})
    except Exception as e:
        state["fatal_error"]=str(e)[:1000];run.atomic_json(out,state)
    finally:
        try:r.stop()
        finally:
            state["server_stopped"]=True;state["overall_pass"]=all(state["gates"].get(k,{}).get("pass") is True for k in required)
            state["updated_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime());run.atomic_json(out,state)
    print(json.dumps({"event":"remaining-lifecycle-finished","pass":state["overall_pass"],"evidence":str(out)}),flush=True)
    return 0 if state["overall_pass"] else 1

if __name__=="__main__": raise SystemExit(main())
