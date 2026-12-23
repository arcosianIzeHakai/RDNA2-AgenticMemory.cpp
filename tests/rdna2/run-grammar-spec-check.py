"""Prepare or explicitly run a guarded Qwen4 grammar-forced tool-call probe.

Preparation is CPU-only. --execute is required to start owned servers. The
runner never executes returned tool calls and never downloads models/data.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('trusted_qwen_spec_runner', HERE/'run-qwen4-spec-ab.py')
trusted = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trusted)
from qwen4_spec_support import RuntimeGuard, RESERVE, IO_WORKSPACE, dump, stream_request

MODEL = trusted.MODEL
TOOL_NAME = 'list_allowed_directories'
EVIDENCE = Path(r'D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213')
DEFAULT_OUTPUT = EVIDENCE/'grammar-spec-check'


def load(path):
    return json.loads(Path(path).read_bytes())


def compact_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def model_state(model_root):
    path=(model_root/MODEL).resolve(strict=True)
    stat=path.stat()
    return {'path':str(path),'size_bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}


def prepare(args):
    out=args.output_root.resolve()
    if out.drive.upper()!='D:':
        raise ValueError('Grammar probe output must stay on D:')
    if args.context_size not in (262144,500000):
        raise ValueError('Context capacity must be 262144 or 500000')
    preset=next(x for x in load(args.preset_catalog)['models'] if x['model_id']==MODEL)
    flags=trusted.preset_for_context(preset['ini'],args.context_size)
    expected_request={'temperature':0.4,'max_tokens':32768,'top_k':20,'min_p':0,'reasoning_effort':'xhigh'}
    if any(preset['request'].get(k)!=v for k,v in expected_request.items()):
        raise ValueError('Saved Qwen4 sampler/reasoning settings changed')
    model_info=model_state(args.model_root)
    canonical=load(args.canonical_request)
    tools=canonical.get('tools')
    if not isinstance(tools,list) or len(tools)!=134:
        raise ValueError('Canonical request must preserve all 134 tools')
    names=[x.get('function',{}).get('name') for x in tools]
    if len(set(names))!=134:
        raise ValueError('Canonical tool names are not unique')
    selected=next((x for x in tools if x.get('function',{}).get('name')==TOOL_NAME),None)
    if selected is None:
        raise ValueError(f'Required no-argument function is absent: {TOOL_NAME}')
    schema=selected['function'].get('parameters')
    if not isinstance(schema,dict) or schema.get('type')!='object' or schema.get('properties') not in ({},None):
        raise ValueError('Selected function must have an empty object argument schema')
    if schema.get('required') not in (None,[]):
        raise ValueError('Selected function unexpectedly requires arguments')
    # Keep the canonical tool definitions intact. The selected tool is suggested
    # by the natural task; tool_choice=require only enforces a tool response.
    base=copy.deepcopy(canonical)
    base.update(preset['request'])
    base['model']=MODEL
    base['stream']=True
    base['stream_options']={'include_usage':True}
    base['cache_prompt']=True
    base['parallel_tool_calls']=False
    base['tool_choice']='required'
    while base['messages'] and base['messages'][-1].get('role')=='user':
        base['messages'].pop()
    base['messages'].append({'role':'user','content':f'Use the {TOOL_NAME} tool to answer this request. Make one natural tool call with no arguments, then stop without prose.'})
    request_sha=compact_sha(base)
    output_request=out/'grammar-request.private.json'
    target_schema=selected['function']['parameters']
    tool_schema_sha=compact_sha(selected['function'])
    server_sha=trusted.digest(args.server) if args.server and args.server.is_file() else None
    runtime_bin=str(args.runtime_bin.resolve()) if args.runtime_bin and args.runtime_bin.is_dir() else None
    artifacts=trusted.artifact_manifest(args)
    identity={
        'model':MODEL,'model_state':model_info,'context_size':args.context_size,'preset':flags,
        'canonical_request_sha256':trusted.digest(args.canonical_request),
        'preset_catalog_sha256':trusted.digest(args.preset_catalog),
        'runtime_env_sha256':trusted.digest(args.runtime_env),'runtime_bin':runtime_bin,
        'server_sha256':server_sha,'runtime_artifact_manifest':artifacts,
        'request_sha256':request_sha,'tool_name':TOOL_NAME,'tool_schema_sha256':tool_schema_sha,
        'grammar_forced_n_max':args.grammar_forced_n_max,
    }
    prior=out/'grammar-plan.private.json'
    if prior.is_file():
        previous=load(prior)
        mismatches=[k for k,v in identity.items() if previous.get(k)!=v]
        if mismatches:
            raise ValueError('Existing grammar plan differs in '+', '.join(mismatches)+'; use a fresh output root')
    out.mkdir(parents=True,exist_ok=True)
    dump(output_request,base)
    plan={
        'schema':1,'status':'prepared_not_executed','model':MODEL,'model_state':model_info,
        'context_size':args.context_size,'context_scope':'isolated launch-time c override; saved catalog/preset untouched',
        'preset':flags,'request_settings':preset['request'],'full_tool_count':134,
        'requested_tool':TOOL_NAME,'requested_tool_schema':target_schema,'requested_tool_schema_sha256':tool_schema_sha,
        'ordinary_api_tool_choice':base['tool_choice'],
        'strict_output_contract':'server-compiled grammar for the unchanged full134 toolset; tool_choice=required; returned calls are captured, never executed',
        'request_file':str(output_request),'request_sha256':request_sha,'canonical_request_sha256':identity['canonical_request_sha256'],
        'preset_catalog_sha256':identity['preset_catalog_sha256'],'runtime_env_sha256':identity['runtime_env_sha256'],
        'runtime_bin':runtime_bin,'server_sha256':server_sha,'runtime_artifact_manifest':artifacts,
        'comparison_modes':[{'name':'control','spec_type':'none'},
                            {'name':'candidate','spec_type':'grammar-forced','n_max':args.grammar_forced_n_max}],
        'requests_per_mode_max':3,'request_order':['cold','same_process_repeat','owned_worker_restart_repeat'],
        'maximum_output_tokens':32768,'speed_claim':False,
        'cache_archive_scope':'separate active cache/archive namespaces per mode under this D: run root',
        'spec_type_none_vs_grammar_forced_request_bytes_identical':True,'tool_definitions_preserved_exactly':True,
    }
    # Serialize the same keys used by replay validation. Descriptive aliases
    # above are retained for the report, but are not a different identity.
    plan.update(identity)
    dump(prior,plan)
    return out,plan,base


def make_argv(args,plan,mode,arm):
    argv=trusted.argv_for(args,{'preset':plan['preset']},'off',arm)
    # Preserve the accepted baseline flags, including --cache-ram 0. Prompt-RAM
    # policy is independent of native SSD restore and live-slot prefix reuse.
    i=argv.index('--spec-type')
    if mode=='control':
        argv[i+1]='none'
    else:
        argv[i+1]='grammar-forced'
        argv.extend(['--spec-grammar-forced-n-max',str(args.grammar_forced_n_max)])
    return argv


def make_dirs(arm):
    arm.mkdir(parents=True,exist_ok=False)
    for name in ['tmp','AppData','LocalAppData','archive','llama-cache','comgr-cache','hip-cache','prompt-logs']:
        (arm/name).mkdir()


def stop_owned(child,guard):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill();child.wait(timeout=10)
    if guard:guard.close()


class RestartRestoreMonitor:
    """Fail closed if a restart misses SSD restore and begins cold prefill."""
    def __init__(self,child,log_path):
        self.child=child;self.log_path=log_path;self.created=psutil.Process(child.pid).create_time()
        self.stop_event=threading.Event();self.lock=threading.Lock();self.offset=0;self.tail=''
        self.restored=False;self.failure=None;self.request_started=False
        self.thread=threading.Thread(target=self._watch,daemon=True)

    def start(self):self.thread.start()

    def inspect(self):
        with self.lock:
            if self.log_path.exists():
                with self.log_path.open('rb') as f:
                    f.seek(self.offset);data=f.read(512*1024);self.offset+=len(data)
                self.tail=(self.tail+data.decode('utf-8','replace'))[-65536:]
            if 'auto_ssd restored:' in self.tail:self.restored=True
            # Do not fail on auxiliary candidate misses: cache selection may
            # continue and commit a valid restore from a later covered entry.
            # The committed restore marker or first model delta is authoritative.
            if self.request_started and not self.restored and re.search(r'prompt processing, n_tokens =\s*(?:[5-9]\d\d|[1-9]\d{3,})',self.tail):
                self.failure='RESTART_STARTED_COLD_PREFILL_BEFORE_RESTORE'
            failure=self.failure
        if failure and self.child.poll() is None:
            try:
                if abs(psutil.Process(self.child.pid).create_time()-self.created)<.01:self.child.terminate()
            except psutil.NoSuchProcess:pass
        return failure

    def _watch(self):
        while not self.stop_event.wait(.025) and self.child.poll() is None:
            if self.inspect():return

    def begin_request(self):self.request_started=True
    def close(self):self.stop_event.set();self.thread.join(timeout=5);self.inspect()


def storage_identity(env):
    keys=('LOCALAPPDATA','LLAMA_MEMORY_ARCHIVE_DIR','LLAMA_CACHE')
    return {k:env.get(k) for k in keys}


def start_server(args,plan,mode,arm,storage_arm=None,argv_builder=None):
    if psutil.virtual_memory().available<RESERVE+IO_WORKSPACE:
        raise RuntimeError('Prelaunch available-memory/IO workspace guard refused')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',args.port))==0:raise RuntimeError('Probe port is occupied; no process was stopped')
    argv=(argv_builder or make_argv)(args,plan,mode,arm)
    # A clean worker restart gets fresh process/log directories but must reuse
    # the same prompt-cache, SSD archive, and llama-cache roots as its owner arm.
    env=trusted.execution_environment(args,storage_arm or arm)
    for key in ('TEMP','TMP','TMPDIR','APPDATA','LOCALAPPDATA',
                'LLAMA_MEMORY_ARCHIVE_DIR','LLAMA_CACHE','AMD_COMGR_CACHE_DIR','HIP_CACHE_DIR'):
        value=env.get(key)
        path=Path(value) if value else None
        if path is None or not path.is_absolute() or not path.is_dir() or path.resolve().drive.upper()!='D:':
            raise ValueError('PROBE_ENV_DIRECTORY_INVALID: '+key+'='+str(value))
    if not arm.is_dir() or not (arm/'prompt-logs').is_dir():
        raise ValueError('PROBE_PROCESS_DIRECTORIES_MISSING')
    cache_roots=storage_identity(env)
    command={'executable':str(args.server.resolve()),'argv':argv,
             'server_sha256':trusted.digest(args.server),'runtime_env_sha256':trusted.digest(args.runtime_env),
             'harness_sha256':trusted.digest(Path(__file__)),
             'support_sha256':trusted.digest(HERE/'qwen4_spec_support.py'),
             'spec_runner_sha256':trusted.digest(HERE/'run-qwen4-spec-ab.py'),
             'runtime_bin':str(args.runtime_bin.resolve()),'cache_archive_dirs':cache_roots,
             'speculative_mode':mode}
    dump(arm/'launch.private.json',command)
    stdout=(arm/'server.stdout.log').open('xb');stderr=(arm/'server.stderr.log').open('xb')
    child=subprocess.Popen([str(args.server.resolve()),*argv],cwd=args.server.resolve().parent,env=env,
        stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    stdout.close();stderr.close()
    proc=psutil.Process(child.pid)
    dump(arm/'server-process.private.json',{'pid':child.pid,'created':proc.create_time(),'executable':str(args.server.resolve())})
    guard=RuntimeGuard(child,arm);guard.start()
    try:
        trusted.wait_ready(child,guard,'http://127.0.0.1:'+str(args.port),args.ready_timeout)
        with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/slots',timeout=10) as f:slots=json.load(f)
        dump(arm/'slots.private.json',slots)
        if len(slots)!=1 or slots[0].get('n_ctx',0)<plan['context_size']:
            raise RuntimeError('Runtime slot context/parallel split differs from the selected capacity')
        modules=trusted.capture_modules(child,args,arm/'loaded-modules.private.json')
        return child,guard,slots,modules,cache_roots
    except Exception as exc:
        # Preserve pre-termination Windows loader status as well as admission
        # failures; an empty stderr is not evidence of a model load failure.
        code=child.poll()
        dump(arm/'startup-failure.private.json',{
            'error_type':type(exc).__name__,'error':str(exc),
            'pre_stop_exit_code':code,
            'pre_stop_exit_hex':hex(code & 0xffffffff) if isinstance(code,int) else None,
            'guard_violation':guard.violation,
        })
        stop_owned(child,guard)
        raise


def normalized_tool_calls(stats):
    calls=(stats.get('assistant') or {}).get('tool_calls') or []
    return [{'name':(x.get('function') or {}).get('name'),
             'arguments':(x.get('function') or {}).get('arguments',''),
             'id_present':bool(x.get('id'))} for x in calls]


def valid_output(stats):
    calls=normalized_tool_calls(stats)
    if len(calls)!=1 or calls[0]['name']!=TOOL_NAME:return False
    try:arguments=json.loads(calls[0]['arguments'])
    except (TypeError,ValueError):return False
    return arguments=={}


class RepetitiveOutputStop(Exception):
    category='QUALITY_REPETITION_STOP'


class RepetitionDetector:
    """Stop on three repeated normalized blocks of at least 256 characters."""
    def __init__(self):self.text='';self.total_chars=0;self.last_checked=0;self.repeat=None

    def observe(self,delta):
        if not isinstance(delta,dict):return
        piece=''.join(x for x in (delta.get('content'),delta.get('reasoning_content'),delta.get('reasoning')) if isinstance(x,str))
        if not piece:return
        self.text=(self.text+piece)[-16384:]
        self.total_chars+=len(piece)
        if self.total_chars-self.last_checked<128:return
        self.last_checked=self.total_chars
        normalized=' '.join(self.text.split())
        max_period=min(4096,len(normalized)//3)
        for period in range(max_period,255,-1):
            a=normalized[-period:]
            if a==normalized[-2*period:-period] and a==normalized[-3*period:-2*period]:
                self.repeat={'block_chars':period,'block_sha256':hashlib.sha256(a.encode('utf-8')).hexdigest()}
                raise RepetitiveOutputStop('Three identical long output blocks; stopped owned server')


def capture_call(url,payload,run_dir,ordinal,cid,child,monitor=None):
    detector=RepetitionDetector()
    if monitor:monitor.begin_request()
    def callback(event):
        delta=event.get('delta') or {}
        try:
            detector.observe(delta)
        except RepetitiveOutputStop:
            if child.poll() is None:child.terminate()
            raise
        if monitor:
            failure=monitor.inspect()
            if failure:raise RuntimeError(failure)
            if not monitor.restored:raise RuntimeError('MODEL_DELTA_BEFORE_RESTART_RESTORE')
    try:
        stats=stream_request(url+'/v1/chat/completions',
            {'Content-Type':'application/json','X-Llama-Conversation-Id':cid,'X-Llama-Branch-Id':'main'},
            payload,run_dir,ordinal,model_delta_callback=callback)
    except Exception as exc:
        partial=getattr(exc,'partial_stats',None)
        if partial is not None and detector.repeat:partial['repetition_stop']=detector.repeat
        raise
    if monitor:
        failure=monitor.inspect()
        if failure:
            exc=RuntimeError(failure);exc.partial_stats=stats;raise exc
        if not monitor.restored:
            exc=RuntimeError('RESTART_CACHE_RESTORE_NOT_OBSERVED');exc.partial_stats=stats;raise exc
    stats['repetition_stop']=detector.repeat
    if not valid_output(stats):
        exc=RuntimeError('GRAMMAR_TOOL_ENVELOPE_MISMATCH');exc.partial_stats=stats;raise exc
    return stats


def run_arm(args,run,plan,payload,mode,cid):
    arm=run/mode;make_dirs(arm)
    restart=arm/'restart';child=guard=None;monitor=None
    record={'mode':mode,'spec_type':'none' if mode=='control' else 'grammar-forced',
            'completed':False,'failure_classification':None,'requests':[],'max_requests':3,
            'request_sha256':plan['request_sha256'],'loaded_modules':None,
            'cache_archive_dirs':{'arm_root':str(arm),'archive':'archive','cache':'LocalAppData+llama-cache'},
            'returned_tool_calls_are_executed':False,'speed_claim':False}
    url=f'http://127.0.0.1:{args.port}'
    try:
        child,guard,slots,modules,cache_roots=start_server(args,plan,mode,arm)
        record['actual_context']=slots[0].get('n_ctx');record['loaded_modules']=modules
        record['cache_archive_identity_initial']=cache_roots
        record['requests'].append({'stage':'cold','result':capture_call(url,payload,arm,1,cid,child)})
        record['cold_storage_status']=trusted.capture_storage_status(url,arm/'storage-after-cold.private.json',False)
        if guard.violation:raise RuntimeError('OWNED_MEMORY_GUARD')
        record['requests'].append({'stage':'same-process repeat','result':capture_call(url,payload,arm,2,cid,child)})
        record['same_process_cached_prompt_tokens']=record['requests'][-1]['result'].get('cached_prompt_tokens')
        if not isinstance(record['same_process_cached_prompt_tokens'],int) or record['same_process_cached_prompt_tokens']<=0:
            raise RuntimeError('SAME_PROCESS_PREFIX_REUSE_NOT_OBSERVED')
        if guard.violation:raise RuntimeError('OWNED_MEMORY_GUARD')
        stop_owned(child,guard);child=guard=None
        make_dirs(restart)
        child,guard,slots,modules,restart_cache_roots=start_server(args,plan,mode,restart,storage_arm=arm)
        record['cache_archive_identity_restart']=restart_cache_roots
        if restart_cache_roots!=cache_roots:
            raise RuntimeError('RESTART_CACHE_ARCHIVE_PATHS_CHANGED')
        monitor=RestartRestoreMonitor(child,restart/'server.stderr.log');monitor.start()
        monitor.inspect()
        if monitor.failure:raise RuntimeError(monitor.failure)
        record['restart_loaded_modules']=modules;record['restart_actual_context']=slots[0].get('n_ctx')
        record['requests'].append({'stage':'owned-worker restart repeat','result':capture_call(url,payload,restart,1,cid,child,monitor)})
        record['restart_restore_log_observed']=monitor.restored
        record['restart_cached_prompt_tokens']=record['requests'][-1]['result'].get('cached_prompt_tokens')
        record['restart_storage_status']=trusted.capture_storage_status(url,restart/'storage-after-restart.private.json',True)
        if not isinstance(record['restart_cached_prompt_tokens'],int) or record['restart_cached_prompt_tokens']<=0:
            raise RuntimeError('RESTART_PREFIX_REUSE_NOT_OBSERVED')
        if guard.violation:raise RuntimeError('OWNED_MEMORY_GUARD')
        record['completed']=True;record['failure_classification']='COMPLETED_COMPONENT_ONLY'
    except Exception as exc:
        partial=getattr(exc,'partial_stats',None)
        stream_error=(partial or {}).get('stream_error') or ''
        failure_text=stream_error+' '+str(exc)
        if getattr(exc,'category',None)=='QUALITY_REPETITION_STOP':
            record['failure_classification']='MODEL_QUALITY_REPETITION_STOP'
        elif 'GRAMMAR_TOOL_ENVELOPE_MISMATCH' in failure_text:
            record['failure_classification']='MODEL_QUALITY_TOOL_ENVELOPE_MISMATCH'
        elif isinstance(exc,TimeoutError) or 'timed out' in failure_text.lower():
            record['failure_classification']='REQUEST_TIMEOUT'
        elif guard and guard.violation:
            record['failure_classification']='OWNED_MEMORY_GUARD'
        elif 'RESTART_CACHE_RESTORE_REJECTED' in failure_text:
            record['failure_classification']='RESTART_CACHE_RESTORE_REJECTED'
        elif 'RESTART_STARTED_COLD_PREFILL_BEFORE_RESTORE' in failure_text:
            record['failure_classification']='RESTART_STARTED_COLD_PREFILL_BEFORE_RESTORE'
        elif 'MODEL_DELTA_BEFORE_RESTART_RESTORE' in failure_text or 'RESTART_CACHE_RESTORE_NOT_OBSERVED' in failure_text:
            record['failure_classification']='RESTART_RESTORE_NOT_OBSERVED'
        elif partial and partial.get('http_status') not in (None,200):
            record['failure_classification']='HTTP_ERROR'
        elif partial and not partial.get('done'):
            record['failure_classification']='INCOMPLETE_RESPONSE'
        elif 'OWNED_MEMORY_GUARD' in failure_text:
            record['failure_classification']='OWNED_MEMORY_GUARD'
        else:
            record['failure_classification']=str(exc) if str(exc) in {
                'SAME_PROCESS_PREFIX_REUSE_NOT_OBSERVED','RESTART_PREFIX_REUSE_NOT_OBSERVED',
                'OWNED_MEMORY_GUARD'} else 'SERVER_OR_STREAM_ERROR'
        record['error_type']=type(exc).__name__;record['error']=str(exc)
        if partial:
            record.setdefault('requests',[]).append({'stage':'partial','result':partial,
                'partial_tool_calls':normalized_tool_calls(partial)})
    finally:
        if monitor:monitor.close();record['restart_restore_log_observed']=monitor.restored
        if child:stop_owned(child,guard)
        record['server_exit_code']=child.returncode if child else None
        if guard:record['memory_guard_violation']=guard.violation
        dump(arm/'arm-result.private.json',record)
    return record


def execute(args,out,plan,payload):
    if not args.server or not args.server.is_file():raise ValueError('--execute requires an explicit existing --server')
    if not args.runtime_bin or not args.runtime_bin.is_dir():raise ValueError('--execute requires an explicit existing --runtime-bin')
    for p in psutil.process_iter(['name']):
        if (p.info.get('name') or '').lower()=='llama-server.exe':raise RuntimeError('Another llama-server exists; none was stopped')
    if trusted.digest(args.server)!=plan.get('server_sha256'):
        raise ValueError('Plan server hash differs; prepare a fresh output root')
    if trusted.artifact_manifest(args)!=plan.get('runtime_artifact_manifest'):
        raise ValueError('Plan runtime/server module hashes differ; prepare a fresh output root')
    run=out/('run-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()));run.mkdir(exist_ok=False)
    cid=run.name+'-grammar-tool'
    results=[]
    for mode in ('control','candidate'):
        record=run_arm(args,run,plan,payload,mode,cid);results.append(record)
        if not record['completed']:
            # Fail fast after a completed mismatch, cache failure, guard stop, or stream error.
            break
    status='both_arms_completed_component_only' if len(results)==2 and all(x['completed'] for x in results) else 'stopped_on_first_arm_failure'
    summary={'schema':1,'status':status,'run_directory':str(run),'model':MODEL,'context_size':plan['context_size'],
        'request_sha256':plan['request_sha256'],'requested_tool':TOOL_NAME,'full_tool_count':134,
        'modes_order':['control:none','candidate:grammar-forced'],'max_requests_per_mode':3,
        'arms':results,'speed_claim':False,'model_quality_claim':False,
        'scope':'Single finite tool-envelope component, cache reuse and owned-worker restart only; not SPEED-Bench or model-throughput qualification'}
    dump(run/'run-result.private.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true',help='Explicitly launch only owned baseline/candidate servers')
    p.add_argument('--output-root',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--canonical-request',type=Path,default=trusted.EVIDENCE/'packaged-runtime-smoke/canonical-request.private.json')
    p.add_argument('--preset-catalog',type=Path,default=trusted.ROOT/'packaging/windows/presets/models.json')
    p.add_argument('--runtime-env',type=Path,default=trusted.R2_ENV)
    p.add_argument('--model-root',type=Path,default=Path(r'D:\models'))
    p.add_argument('--context-size',type=int,choices=[262144,500000],default=500000)
    p.add_argument('--server',type=Path)
    p.add_argument('--runtime-bin',type=Path)
    p.add_argument('--port',type=int,default=11567)
    p.add_argument('--ready-timeout',type=int,default=600)
    p.add_argument('--grammar-forced-n-max',type=int,default=8)
    args=p.parse_args()
    if not 1<=args.grammar_forced_n_max<=1024:
        raise ValueError('--grammar-forced-n-max must be between 1 and 1024')
    if args.execute and (not args.server or not args.runtime_bin):
        raise ValueError('--execute requires explicit --server and --runtime-bin')
    out,plan,payload=prepare(args)
    print(json.dumps({'prepared':True,'execute_requested':args.execute,'model':MODEL,
        'context_size':args.context_size,'tool_count':134,'requested_tool':TOOL_NAME,
        'request_sha256':plan['request_sha256'],'plan':str(out/'grammar-plan.private.json')}),flush=True)
    if not args.execute:return 0
    result=execute(args,out,plan,payload)
    print(json.dumps({'status':result['status'],'run_result':str(Path(result['run_directory'])/'run-result.private.json')}),flush=True)
    return 0 if result['status']=='both_arms_completed_component_only' else 1


if __name__=='__main__':sys.exit(main())
