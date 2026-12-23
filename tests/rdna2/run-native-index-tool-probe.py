"""Guarded full-setup Qwen4 tool-path A/B probe. No generated call is executed."""
import argparse, copy, importlib.util, json, re, shutil, sys, time, urllib.request
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EV=ROOT.parents[1]/'evidence/phase6-speculative-20261213'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); result=importlib.util.module_from_spec(spec); spec.loader.exec_module(result); return result
pilot=module('native_tool_pilot_helpers',HERE/'run-archive-suffix-check.py')
grammar=pilot.grammar
trusted=pilot.trusted
from qwen4_spec_support import dump, stream_request

def load(path): return json.loads(Path(path).read_bytes())
def argv(args,plan,mode,arm):
    value=trusted.argv_for(args,plan,'off',arm)
    value[value.index('--spec-type')+1]='none' if mode=='control' else 'archive-suffix'
    if mode=='candidate': value+=['--spec-archive-suffix-n-max','8','--spec-archive-suffix-min-match','3','--spec-archive-suffix-resident-mib','16']
    return value

def prepare(args):
    canonical=load(args.canonical_request)
    preset=next(x for x in load(args.preset_catalog)['models'] if x['model_id']==pilot.MODEL)
    flags=trusted.preset_for_context(preset['ini'],args.context_size)
    if flags.get('mmproj') not in (None,'','none'): raise ValueError('Review required: existing text helper skips a configured projector')
    required={'temperature':.4,'max_tokens':32768,'top_k':20,'min_p':0,'reasoning_effort':'xhigh'}
    if any(preset['request'].get(k)!=v for k,v in required.items()): raise ValueError('Saved profile differs')
    messages,source,data,tool=pilot.source_exchange(canonical,ROOT/'common/suffix-automaton.h',EV/'actual-source-tool-record.private.json')
    messages[-1]={'role':'user','content':'Read that same project source file again using read_text_file. Reuse the identical absolute path argument from the previous successful call. Return exactly one tool call, then stop without prose or other calls.'}
    payload=copy.deepcopy(canonical); payload.update(preset['request'])
    payload.update(model=pilot.MODEL,messages=messages,tools=canonical['tools'],tool_choice='required',parallel_tool_calls=False,stream=True,stream_options={'include_usage':True},cache_prompt=True)
    if len(payload['tools'])!=134: raise ValueError('Full tool setup missing')
    model=(args.model_root/pilot.MODEL).resolve(strict=True)
    expected=load(EV/'actual-source-tool-record.private.json')['arguments']
    return dict(preset=flags,context_size=args.context_size,model=pilot.MODEL,
        model_state=dict(path=str(model),bytes=model.stat().st_size,mtime_ns=model.stat().st_mtime_ns),
        request_sha256=pilot.compact_sha(payload),full_tool_count=134,seed_exchange='verified prior real MCP read; assistant seed is fixture data',
        expected_tool='read_text_file',expected_arguments=expected,
        canonical_sha256=trusted.digest(args.canonical_request),preset_sha256=trusted.digest(args.preset_catalog),
        runtime_env_sha256=trusted.digest(args.runtime_env),artifacts=trusted.artifact_manifest(args),
        native_report_sha256=trusted.digest(ROOT/'benchmarks/rx6800xt/phase6-native-index-integration-2026-12-13.json'),
        output_allowance=32768,generated_tool_calls_executed=False,scope='Native provider/tool-path probe; not full SPEED-Bench or Phase6 completion'),payload

def valid_tool(stats,plan):
    calls=grammar.normalized_tool_calls(stats)
    if len(calls)!=1 or not calls[0]['id_present'] or calls[0]['name']!=plan['expected_tool']:
        return False
    try:
        arguments=json.loads(calls[0]['arguments'])
        expected=plan['expected_arguments']
        # Windows accepts redundant separators. Compare filesystem identity
        # rather than rejecting a valid path's JSON spelling.
        return (isinstance(arguments,dict) and set(arguments)==set(expected)
            and all(Path(arguments[k]).resolve(strict=True)==Path(v).resolve(strict=True)
                    if k=='path' else arguments[k]==v for k,v in expected.items())
            and stats.get('done') is True and not stats.get('stream_error')
            and stats.get('finish_reasons')==['tool_calls']
            and not (stats.get('assistant') or {}).get('content'))
    except (ValueError,TypeError,OSError):
        return False

def metrics(url):
    names=('spec_decode_num_draft_tokens_total','spec_decode_num_accepted_tokens_total')
    with urllib.request.urlopen(url+'/metrics',timeout=10) as response:
        raw=response.read().decode('utf8')
    found={}
    for name in names:
        match=re.search(r'^llamacpp:'+name+r'\s+([0-9.eE+\-]+)\s*$',raw,re.M)
        if not match:raise RuntimeError('REQUIRED_METRIC_MISSING: '+name)
        value=float(match.group(1))
        if value<0 or not value.is_integer():raise RuntimeError('INVALID_COUNTER: '+name)
        found[name]=int(value)
    return found

def capture(url,payload,arm,ordinal,cid,child,monitor=None):
    detector=grammar.RepetitionDetector()
    if monitor:monitor.begin_request()
    def callback(event):
        try:detector.observe(event.get('delta') or {})
        except grammar.RepetitiveOutputStop:
            if child.poll() is None:child.terminate()
            raise
        if monitor:
            failure=monitor.inspect()
            if failure:raise RuntimeError(failure)
            if not monitor.restored:raise RuntimeError('MODEL_DELTA_BEFORE_RESTART_RESTORE')
    result=stream_request(url+'/v1/chat/completions',
        {'Content-Type':'application/json','X-Llama-Conversation-Id':cid,'X-Llama-Branch-Id':'main'},
        payload,arm,ordinal,model_delta_callback=callback)
    if monitor and (monitor.inspect() or not monitor.restored):
        exc=RuntimeError(monitor.failure or 'RESTART_CACHE_RESTORE_NOT_OBSERVED')
        exc.partial_stats=result
        raise exc
    result['repetition_stop']=detector.repeat
    return result

def run_arm(args,plan,payload,run,mode,resume=False):
    arm=run/mode
    if not resume:grammar.make_dirs(arm)
    result=dict(mode=mode,requests=[],completed=False,request_sha256=plan['request_sha256'])
    child=guard=monitor=None
    process_arm=arm
    if resume:
        recovered=load(arm/'request-001-result.json')
        if recovered['request_sha256']!=plan['request_sha256'] or not valid_tool(recovered,plan):
            raise RuntimeError('RECOVERY_REQUIRES_VALID_IDENTICAL_REQUEST')
        backup=arm/'arm-result.first-attempt.private.json'
        if not backup.exists():shutil.copy2(arm/'arm-result.private.json',backup)
        result['requests'].append(dict(ordinal=1,result=recovered,valid_tool_call=True,
            draft_counters=None,recovered=True,provenance='Original cold response; prior helper rejected a different expected tool; metrics not captured'))
        process_arm=arm/('resume-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()))
        grammar.make_dirs(process_arm)
    try:
        child,guard,slots,modules,roots=grammar.start_server(args,plan,mode,process_arm,
            storage_arm=arm,argv_builder=argv)
        result.update(actual_context=slots[0]['n_ctx'],modules=modules,storage_roots=roots)
        print(json.dumps(dict(event='loaded',mode=mode,pid=child.pid,context=slots[0]['n_ctx'])),flush=True)
        if resume:
            monitor=grammar.RestartRestoreMonitor(child,process_arm/'server.stderr.log');monitor.start()
        url=f'http://127.0.0.1:{args.port}'
        for ordinal in ((2,) if resume else (1,2)):
            before=metrics(url)
            # Separate storage roots isolate arms. A shared logical chat ID
            # keeps runtime-generated archive reference IDs comparable too.
            cid=run.name+('-control' if args.resume_run else '')
            stats=capture(url,payload,arm,ordinal,cid,child,monitor)
            after=metrics(url)
            delta={key:after[key]-before[key] for key in before}
            if any(v<0 for v in delta.values()):raise RuntimeError('COUNTER_RESET_DURING_REQUEST')
            valid=valid_tool(stats,plan)
            cached=stats.get('cached_prompt_tokens')
            entry=dict(ordinal=ordinal,result=stats,valid_tool_call=valid,
                draft_counters=delta,metrics_before=before,metrics_after=after)
            result['requests'].append(entry)
            print(json.dumps(dict(event='response',mode=mode,ordinal=ordinal,valid=valid,cached=cached,
                prefill=stats.get('prefill_tokens_per_second'),decode=stats.get('decode_tokens_per_second'),draft=entry['draft_counters'])),flush=True)
            if not valid: raise RuntimeError('MODEL_TOOL_NAME_OR_ARGUMENT_MISMATCH')
            if ordinal==2 and (not isinstance(cached,int) or cached<=0): raise RuntimeError('RUNTIME_PREFIX_REUSE_NOT_OBSERVED')
            if guard.violation: raise RuntimeError('OWNED_MEMORY_GUARD')
        logs=(process_arm/'server.stderr.log').read_text(encoding='utf8',errors='replace')
        result['provider_installed']='archive suffix provider: installed=true' in logs
        result['provider_generations']=sorted(set(re.findall(r'archive suffix provider: installed=true[^\n]*generation=([0-9a-f]{64})',logs)))
        result['accepted_drafts']=any((x.get('draft_counters') or {}).get('spec_decode_num_accepted_tokens_total',0)>0 for x in result['requests'])
        if mode=='control' and any(any((x.get('draft_counters') or {}).values()) for x in result['requests']):
            raise RuntimeError('CONTROL_SPECULATION_NOT_OFF')
        if mode=='candidate' and not result['provider_generations']:
            raise RuntimeError('CANDIDATE_PROVIDER_NOT_INSTALLED')
        result['restart_ssd_restore_observed']=monitor.restored if monitor else None
        result['completed']=True
    except Exception as exc:
        result.update(error_type=type(exc).__name__,error=str(exc),partial=getattr(exc,'partial_stats',None))
    finally:
        if monitor:monitor.close()
        grammar.stop_owned(child,guard)
        result['memory_guard_violation']=guard.violation if guard else None
        result['server_exit_code']=child.returncode if child else None
        dump(arm/'arm-result.private.json',result)
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--context-size',type=int,choices=(262144,500000),default=500000)
    parser.add_argument('--port',type=int,default=11569)
    parser.add_argument('--ready-timeout',type=int,default=600)
    parser.add_argument('--resume-run',type=Path)
    args=parser.parse_args()
    args.server=EV/'runtime-index-provider/llama-server.exe'
    args.runtime_bin=ROOT.parents[1]/'toolchain/rocm-10.2.0-gfx103x/bin'
    args.canonical_request=EV/'inputs/canonical-request.private.json'
    args.preset_catalog=ROOT/'packaging/windows/presets/models.json'
    args.runtime_env=ROOT/'packaging/windows/config/runtime-env.json'
    args.model_root=Path(r'D:\models')
    plan,payload=prepare(args)
    run=args.resume_run.resolve(strict=True) if args.resume_run else EV/'native-tool-probe'/('run-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()))
    if args.resume_run:
        if run.parent.resolve()!=(EV/'native-tool-probe').resolve():raise ValueError('Resume must be a native probe run')
        if load(run/'plan.private.json')!=plan or load(run/'request.private.json')!=payload:
            raise ValueError('Saved plan or request differs; cannot resume')
    else:
        run.mkdir(parents=True,exist_ok=False)
        dump(run/'plan.private.json',plan); dump(run/'request.private.json',payload)
    print(json.dumps(dict(event='prepared',run=str(run),execute=args.execute,request_sha256=plan['request_sha256'])),flush=True)
    if not args.execute:return
    results=[]
    for mode in ('control','candidate'):
        result=run_arm(args,plan,payload,run,mode,resume=bool(args.resume_run and mode=='control')); results.append(result)
        dump(run/'results.private.json',dict(context=args.context_size,arms=results,phase6_complete=False))
        if not result['completed']:break
    print(json.dumps(dict(event='finished',run=str(run),completed=[x['completed'] for x in results],
        provider_installed=results[-1].get('provider_installed'),accepted_drafts=results[-1].get('accepted_drafts'))),flush=True)
    if len(results)!=2 or not all(x['completed'] for x in results):sys.exit(1)
    rendered={}
    for mode in ('control','candidate'):
        prompts=sorted((run/mode/'prompt-logs').glob('*.txt'))
        if not prompts:raise RuntimeError('RENDERED_PROMPT_MISSING')
        rendered[mode]={'sha256':trusted.digest(prompts[0]),'bytes':prompts[0].stat().st_size}
    matched=rendered['control']==rendered['candidate']
    dump(run/'rendered-prompt-comparison.json',dict(arms=rendered,byte_identical=matched,
        shared_logical_chat=True,phase6_complete=False))
    if not matched:raise RuntimeError('RENDERED_PROMPTS_DIFFER; no matched performance claim')
if __name__=='__main__':main()
