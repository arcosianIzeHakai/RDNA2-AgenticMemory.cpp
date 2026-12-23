"""Controlled restore-only Qwen4 replay. Default prepares; only --execute launches.

Commands come exclusively from the checked-in catalog/argv_for implementation,
never a saved receipt. Reuses existing compatible SSD/archive namespaces and CID.
Does not seed/change profiles, snapshot files, model presets or runtime source.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.request
import psutil
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('trusted_qwen_runner', HERE/'run-qwen4-spec-ab.py')
trusted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trusted)
from qwen4_spec_support import RuntimeGuard, RESERVE, IO_WORKSPACE, dump, stream_request, compact

ACCEPTED_RUN = 'run-20261211T005110Z'
CID = ACCEPTED_RUN+'-off-0'
ACCEPTED_SHA = '6d05cd00bea54100d6572dbdd6ff987a47bb91e3f5eecdb2ef6f97410362c6b4'
REQUEST_SHA = '392544b504823f70c780e1d038a5b520737e09774a388e1b23df7ac697e121ef'
RUNTIME_ENV_SHA = 'a9ec33acb7e31afa20044697499fcc776a9becb7ae706fe5cfc7993a68624582'


def regular(path, directory=False):
    path=Path(path).absolute()
    # Reject existing reparse components rather than following a moved namespace.
    for entry in [*reversed(path.parents), path]:
        info=entry.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&0x400:
            raise ValueError('Path has a reparse/link component')
    if directory and not path.is_dir():raise ValueError('Required directory missing')
    if not directory and not path.is_file():raise ValueError('Required regular file missing')
    return path.resolve()


def prepare(args):
    run=regular(args.existing_run,True)
    if run.drive.upper()!='D:' or run.name!='off' or run.parent.name!=ACCEPTED_RUN:
        raise ValueError('Only the reviewed current D: cache run is accepted')
    args.server=regular(args.server);args.runtime_bin=regular(args.runtime_bin,True)
    args.runtime_env=regular(args.runtime_env)
    if trusted.digest(args.server)!=ACCEPTED_SHA:raise ValueError('Accepted server SHA256 changed')
    if trusted.digest(args.runtime_env)!=RUNTIME_ENV_SHA:raise ValueError('Frozen runtime environment changed')
    catalog=regular(args.preset_catalog)
    model=next(x for x in trusted.load(catalog)['models'] if x['model_id']==trusted.MODEL)
    expected={'c':'500000','n-gpu-layers':'99','np':'1','b':'512','ub':'64','threads':'8',
        'threads-batch':'8','cache-type-k':'q8_0','cache-type-v':'q8_0','lazy-mode':'on','load-mode':'dio','n-predict':'32768'}
    if any(model['ini'].get(k)!=v for k,v in expected.items()):raise ValueError('Saved Qwen4 preset changed')
    ready=regular(run.parent.parent/'ready.request.private.json')
    payload=trusted.load(ready)
    if hashlib.sha256(compact(payload).encode()).hexdigest()!=REQUEST_SHA:raise ValueError('Exact READY request SHA differs')
    if len(payload.get('tools',[]))!=134 or len({t['function']['name'] for t in payload['tools']})!=134:raise ValueError('Full134 unique tools required')
    if not payload.get('messages') or payload['messages'][0]['role']!='system' or payload['messages'][-1]!={'role':'user','content':'Reply with READY only.'}:
        raise ValueError('Canonical private setup/READY turn differs')
    for key,value in model['request'].items():
        if payload.get(key)!=value:raise ValueError('Saved request sampler differs: '+key)
    plan={'preset':model['ini']}
    output=Path(args.output_dir).absolute()
    if output.drive.upper()!='D:' or output.exists():raise ValueError('Use a new fresh D: output directory')
    regular(output.parent,True);output.mkdir(exist_ok=False);args.output_dir=output
    (output/'prompt-logs').mkdir()
    argv=trusted.argv_for(args,plan,'off',output)
    env=trusted.execution_environment(args,run)
    for name in ['tmp','AppData','LocalAppData','archive','llama-cache','comgr-cache','hip-cache']:
        regular(run/name,True)
    # Saved module data is used as identity evidence only; never for commands.
    pins=trusted.load(regular(run/'loaded-modules-after.private.json'))['native_and_runtime_modules']
    expected_modules={m['name'].lower():m['sha256'] for m in pins}
    for name in ['llama-server.exe','llama-server-impl.dll','llama.dll','ggml-hip.dll']:
        path=regular(args.server.parent/name)
        if trusted.digest(path)!=expected_modules.get(name):raise ValueError('Accepted native module changed: '+name)
    profiles=[]
    for file in sorted((run/'archive').glob('.llama-storage-v2-*.profile')):
        file=regular(file)
        if file.stat().st_size>4096:raise ValueError('Profile record exceeds native bound')
        profiles.append({'name':file.name,'bytes':file.stat().st_size,'sha256':trusted.digest(file)})
    if not profiles:raise ValueError('Persisted volume profile absent; do not silently calibrate')
    prepared={'schema':1,'scope':'Restore-only existing compatible cache; no cold prefill or profile modification',
        'existing_run':str(run),'CID':CID,'branch':'main','request_sha256':REQUEST_SHA,
        'server_sha256':ACCEPTED_SHA,'runtime_env_sha256':RUNTIME_ENV_SHA,
        'reconstructed_argv':argv,'runtime_bin':str(args.runtime_bin),'ready_request':str(ready),
        'preset_catalog_sha256':trusted.digest(catalog),'full_tool_count':134,
        'preset':model['ini'],'request_settings':model['request'],'profile_generations_before':profiles,
        'expected_module_sha256':expected_modules,'helper_sha256':trusted.digest(Path(__file__)),
        'trusted_runner_sha256':trusted.digest(HERE/'run-qwen4-spec-ab.py'),
        'support_sha256':trusted.digest(HERE/'qwen4_spec_support.py'),
        'execute_requested':args.execute,'profile_seed_performed':False}
    dump(output/'replay-plan.private.json',prepared)
    return run,payload,argv,env,expected_modules


def stop_tree(child,created):
    if child is None:return
    try:
        parent=psutil.Process(child.pid)
        if abs(parent.create_time()-created)>.01:return
        descendants=[(p,p.create_time()) for p in parent.children(recursive=True)]
        for process,born in reversed(descendants):
            try:
                if abs(process.create_time()-born)<.01:process.terminate()
            except psutil.NoSuchProcess:pass
        if child.poll() is None:child.terminate()
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            if abs(parent.create_time()-created)<.01:child.kill();child.wait(timeout=10)
        for process,born in descendants:
            try:
                process.wait(timeout=2)
            except psutil.TimeoutExpired:
                if abs(process.create_time()-born)<.01:process.kill()
            except psutil.NoSuchProcess:pass
    except psutil.NoSuchProcess:pass


class RestoreMonitor:
    def __init__(self,child,created,log,out,args):
        self.child,self.created,self.log,self.out,self.args=child,created,log,out,args
        self.stop=threading.Event();self.restored=False;self.failure=None;self.started=None;self.offset=0;self.tail='';self.lock=threading.Lock()
        self.thread=threading.Thread(target=self.watch,daemon=True)
    def inspect(self):
        with self.lock:
            if self.log.exists():
                with self.log.open('rb') as f:
                    f.seek(self.offset);data=f.read(512*1024);self.offset+=len(data)
                self.tail=(self.tail+data.decode('utf8','replace'))[-65536:]
            if 'llama_storage_candidate:' in self.tail or 'llama_storage_finalist:' in self.tail:
                self.failure='PROFILE_RECALIBRATION_NOT_COMPARABLE'
            if self.started is not None:
                if 'auto_ssd restored:' in self.tail:self.restored=True
                if any(t in self.tail for t in ['auto_ssd miss:','auto_ssd restore skipped:','authenticated checkpoint component failed validation']):
                    self.failure='CACHE_MISS_OR_RESTORE_REJECTED_STOP_BEFORE_FULL_PREFILL'
                if not self.restored and re.search(r'prompt processing, n_tokens =\s*(?:[5-9]\d\d|[1-9]\d{3,})',self.tail):
                    self.failure='FULL_PREFILL_PROGRESS_REFUSED'
                elapsed=time.monotonic()-self.started
                if not self.restored and elapsed>self.args.restore_deadline:self.failure='NO_SSD_RESTORE_WITHIN_BOUNDED_DEADLINE'
                if elapsed>self.args.request_deadline:self.failure='READY_REQUEST_DEADLINE'
            return self.failure
    def watch(self):
        while not self.stop.wait(.025) and self.child.poll() is None:
            if self.inspect():
                dump(self.out/'restore-only-stop.private.json',{'reason':self.failure,'restored_log_observed':self.restored})
                stop_tree(self.child,self.created);return
    def close(self):self.stop.set();self.thread.join(timeout=20)


def get_json(url):
    with urllib.request.urlopen(url,timeout=10) as response:raw=response.read(2*1024*1024+1)
    if len(raw)>2*1024*1024:raise ValueError('Endpoint response exceeds bound')
    return json.loads(raw)


def execute(args,run,payload,argv,env,pins):
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower()=='llama-server.exe':raise RuntimeError('Another server exists; nothing was stopped')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',args.port))==0:raise RuntimeError('Replay port occupied')
    if psutil.virtual_memory().available<RESERVE+IO_WORKSPACE:raise RuntimeError('Prelaunch memory reserve refused')
    out=args.output_dir;child=None;guard=None;monitor=None;created=None
    record={'schema':1,'passed':False,'scope':'One exact existing-SSD restart replay; not workload/95acceptance','CID':CID,'cache_miss_stop_required':True}
    try:
        # Recheck accepted module identities immediately before spawn.
        for name in ['llama-server.exe','llama-server-impl.dll','llama.dll','ggml-hip.dll']:
            if trusted.digest(args.server.parent/name)!=pins[name]:raise RuntimeError('Accepted module changed after prepare')
        with (out/'server.stdout.log').open('xb') as stdout,(out/'server.stderr.log').open('xb') as stderr:
            child=subprocess.Popen([str(args.server),*argv],cwd=args.server.parent,env=env,stdout=stdout,stderr=stderr,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            created=psutil.Process(child.pid).create_time()
            dump(out/'server-process.private.json',{'pid':child.pid,'created':created,'executable':str(args.server)})
            guard=RuntimeGuard(child,out);guard.start()
            monitor=RestoreMonitor(child,created,out/'server.stderr.log',out,args);monitor.thread.start()
            url='http://127.0.0.1:'+str(args.port)
            trusted.wait_ready(child,guard,url,args.ready_timeout)
            if monitor.inspect():raise RuntimeError(monitor.failure)
            slots=get_json(url+'/slots');dump(out/'slots-before.private.json',slots)
            if len(slots)!=1 or slots[0].get('n_ctx')!=500224:raise RuntimeError('Saved context/one-slot admission differs')
            props=get_json(url+'/props');dump(out/'props-before.private.json',props)
            modules=trusted.capture_modules(child,args,out/'loaded-modules-before.private.json')
            for module in modules:
                if pins.get(module['name'].lower())!=module['sha256']:raise RuntimeError('Loaded module differs from accepted run')
            monitor.started=time.monotonic()
            def on_delta(_):
                if monitor.inspect() or not monitor.restored:raise RuntimeError(monitor.failure or 'MODEL_DELTA_WITHOUT_SSD_RESTORE')
            record['request']=stream_request(url+'/v1/chat/completions',{'Content-Type':'application/json',
                'X-Llama-Conversation-Id':CID,'X-Llama-Branch-Id':'main'},payload,out,1,model_delta_callback=on_delta)
            if monitor.inspect():raise RuntimeError(monitor.failure)
            metrics=record['request'];timing=metrics.get('server_timings') or {}
            if metrics.get('cached_prompt_tokens')!=32044 or metrics.get('new_prompt_tokens')!=4 or timing.get('cache_source')!='ssd':
                raise RuntimeError('Exact32,044SSDcached+4new proof absent')
            record['storage_status']=trusted.capture_storage_status(url,out/'storage-status.private.json',True)
            dump(out/'props-after.private.json',get_json(url+'/props'))
            dump(out/'slots-after.private.json',get_json(url+'/slots'))
            record['modules_after']=trusted.capture_modules(child,args,out/'loaded-modules-after.private.json')
            record['passed']=monitor.restored and not guard.violation
    except Exception as exc:
        record['error_type']=type(exc).__name__;record['error']=str(exc)
        if getattr(exc,'partial_stats',None):record['partial_request']=exc.partial_stats
    finally:
        if monitor:monitor.close();record['restore_monitor_failure']=monitor.failure
        stop_tree(child,created)
        if guard:guard.close();record['guard_violation']=guard.violation
        record['server_exit_code']=child.returncode if child else None
        dump(out/'replay-result.private.json',record)
    return record['passed']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--existing-run',type=Path,default=trusted.EVIDENCE/'phase2-verification/qwen4-integrated-storage'/ACCEPTED_RUN/'off')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--server',type=Path,required=True);p.add_argument('--runtime-bin',type=Path,required=True)
    p.add_argument('--runtime-env',type=Path,default=trusted.R2_ENV)
    p.add_argument('--preset-catalog',type=Path,default=trusted.ROOT/'packaging/windows/presets/models.json')
    p.add_argument('--model-root',type=Path,default=Path(r'D:\models'))
    p.add_argument('--port',type=int,default=11566)
    p.add_argument('--ready-timeout',type=int,default=120)
    p.add_argument('--restore-deadline',type=int,default=10)
    p.add_argument('--request-deadline',type=int,default=30)
    args=p.parse_args()
    if not 1<=args.restore_deadline<=30 or not args.restore_deadline<=args.request_deadline<=60:raise ValueError('Bounded replay deadlines required')
    run,payload,argv,env,pins=prepare(args)
    if not args.execute:print('PREPARED_ONLY: exact payload/module/profile pins saved; no server launched');return 0
    ok=execute(args,run,payload,argv,env,pins);print('PASS' if ok else 'FAIL_OR_STOP: see private replay receipt');return 0 if ok else 1

if __name__=='__main__':raise SystemExit(main())
