"""Qwen4 Phase 6 SPEED-Bench sample gate; execution requires explicit --execute.

Uses only the locally pinned three-row SPEED-Bench selection. It never downloads
data and never claims the complete benchmark. No all-model sweep or import-time work.
"""
import argparse, copy, hashlib, json, os, socket, subprocess, sys, time
import statistics, urllib.request, urllib.error
from pathlib import Path
import psutil
from qwen4_spec_support import RuntimeGuard, RESERVE, IO_WORKSPACE, dump, stream_request

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(r'D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213')
MODEL = 'Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf'
DATASET_REVISION = '9a5e0b3efca111030a2c0fbaa05180d33f06d0d4'
PINNED_SELECTED = EVIDENCE/'inputs/speed-bench-selected.private.json'
PINNED_SELECTED_SHA256 = '32ee7fc79739770dc82275d3b225c97134c0b24a820360aa0d7be2fdf391601a'
R2_ENV = ROOT/'packaging/windows/config/runtime-env.json'

def load(path): return json.loads(Path(path).read_bytes())
def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(64*1024),b''):value.update(block)
    return value.hexdigest()
def bytes_json(value): return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()

def selected_modes(value):
    modes=value.split(',')
    order=['off','ngram-mod','draft-mtp']
    if not modes or any(x not in order for x in modes):raise ValueError('Unsupported or empty mode selection')
    if modes[0]!='off' or len(set(modes))!=len(modes) or modes!=[x for x in order if x in modes]:
        raise ValueError('Choose an off-first ordered subsequence such as off,ngram-mod; MTP is opt-in')
    return modes

def artifact_manifest(args):
    roots=[]
    if args.server and args.server.is_file():roots.append(args.server.resolve().parent)
    if args.runtime_bin and args.runtime_bin.is_dir():roots.append(args.runtime_bin.resolve())
    files=[]
    for root in roots:
        for path in sorted(root.iterdir(),key=lambda p:p.name.lower()):
            if path.is_file() and path.suffix.lower() in ('.exe','.dll'):
                files.append({'path':str(path.resolve()),'name':path.name,'bytes':path.stat().st_size,'sha256':digest(path)})
    return files if roots else None

def preset_for_context(original_flags, context_size):
    expected={'c':'500000','n-gpu-layers':'99','np':'1','b':'512','ub':'64','threads':'8','threads-batch':'8',
              'cache-type-k':'q8_0','cache-type-v':'q8_0','flash-attn':'on','lazy-mode':'on','load-mode':'dio',
              'ctx-checkpoints':'32','checkpoint-min-step':'8192','n-predict':'32768','temp':'0.4',
              'image-max-tokens':'512','jinja':'true','ple':'@MODEL_ROOT@/Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf_file',
              'model':'@MODEL_ROOT@/'+MODEL,'device':'ROCm0'}
    if context_size not in (262144,500000):raise ValueError('Unsupported Qwen4 context capacity')
    if any(original_flags.get(k)!=v for k,v in expected.items()):raise ValueError('Saved Qwen4 preset changed; review before testing')
    flags=dict(original_flags)
    flags['c']=str(context_size)
    return flags

def check_plan_identity(previous, expected):
    mismatches=[key for key,value in expected.items() if previous.get(key)!=value]
    if mismatches:raise ValueError('Existing prepared plan differs in '+', '.join(mismatches)+'; use a fresh output root')

def official_rows():
    if not PINNED_SELECTED.is_file() or digest(PINNED_SELECTED) != PINNED_SELECTED_SHA256:
        raise ValueError('Pinned local SPEED-Bench selection is missing or changed; no network fallback is allowed')
    data = load(PINNED_SELECTED)
    if data.get('dataset') != 'nvidia/SPEED-Bench' or data.get('revision') != DATASET_REVISION or \
            data.get('config') != 'throughput_1k' or data.get('split') != 'test' or len(data.get('rows', [])) != 3:
        raise ValueError('Pinned local SPEED-Bench selection has the wrong identity or row count')
    categories = {item.get('row', {}).get('category') for item in data['rows']}
    if categories != {'high_entropy', 'mixed', 'low_entropy'}:
        raise ValueError('Pinned selection must contain one row from each throughput category')
    return data

def prepare(args):
    modes=selected_modes(args.modes)
    out = (args.output_root or EVIDENCE/'speed-gate-runs'/str(args.context_size)).resolve()
    if out.drive.upper() != 'D:': raise ValueError('Working data must stay on D:')
    out.mkdir(parents=True, exist_ok=True)
    preset = next(x for x in load(args.preset_catalog)['models'] if x['model_id']==MODEL)
    flags = preset_for_context(preset['ini'],args.context_size)
    model_path = (args.model_root / MODEL).resolve(strict=True)
    model_stat = model_path.stat()
    model_state = {'path':str(model_path),'size_bytes':model_stat.st_size,'mtime_ns':model_stat.st_mtime_ns}
    server_sha = digest(args.server) if args.server and args.server.is_file() else None
    runtime_bin = str(args.runtime_bin.resolve()) if args.runtime_bin and args.runtime_bin.is_dir() else None
    runtime_artifacts = artifact_manifest(args)
    plan_identity = {
        'model':MODEL,'context_size':args.context_size,'preset':flags,
        'model_state':model_state,'model_root':str(args.model_root.resolve()),
        'runtime_env_sha256':digest(args.runtime_env),'runtime_bin':runtime_bin,
        'server_sha256':server_sha,'runtime_artifact_manifest':runtime_artifacts,
        'preset_catalog_sha256':digest(args.preset_catalog),'canonical_input_sha256':digest(args.canonical_request),
        'selected_modes':modes,'seed':args.seed,
        'official_data_sha256':digest(PINNED_SELECTED),
        'synthetic_acceptance':args.synthetic_acceptance,
        'synthetic_length':args.synthetic_length if args.synthetic_acceptance else None,
    }
    prior_plan = out/'plan.private.json'
    if prior_plan.is_file():
        check_plan_identity(load(prior_plan),plan_identity)
    base = load(args.canonical_request)
    if len(base.get('tools',[]))!=134: raise ValueError('Expected the unchanged full134-tool setup')
    if len({x['function']['name'] for x in base['tools']})!=134: raise ValueError('Duplicate advertised function names')
    if not base.get('messages') or base['messages'][0]['role']!='system': raise ValueError('Missing canonical system/persona/skills')
    base.update(preset['request']);base['model']=MODEL;base['stream']=True;base['stream_options']={'include_usage':True};base['cache_prompt']=True
    expected_request={'max_tokens':32768,'temperature':0.4,'top_p':0.95,'top_k':20,'min_p':0.0,
        'repeat_penalty':1.0,'presence_penalty':0.0,'frequency_penalty':0.0,
        'parallel_tool_calls':False,'tool_choice':'auto','reasoning_effort':'xhigh',
        'chat_template_kwargs':{'enable_thinking':True}}
    if preset['request'] != expected_request:raise ValueError('Saved Qwen4 request sampler/tool/reasoning settings changed')
    if any(base.get(k)!=v for k,v in expected_request.items()):raise ValueError('Canonical Qwen4 request settings changed')
    data = official_rows()
    cases=[]
    for i, sample in enumerate(data['rows']):
        payload=copy.deepcopy(base)
        while payload['messages'] and payload['messages'][-1]['role']=='user':payload['messages'].pop()
        turns=sample['row']['turns']
        if not turns or not isinstance(turns[0],str):raise ValueError('Official row lacks an initial textual turn')
        payload['messages'].append({'role':'user','content':turns[0]})
        payload['seed'] = args.seed
        file=out/f'speed-case-{i+1:02d}.request.private.json';dump(file,payload)
        cases.append(dict(id=i+1, file=file.name, sha256=digest(file), source_question_id=sample['row']['question_id'], category=sample['row']['category'], scope='First turn from one of three pinned official rows; sample only, no full benchmark claim'))
    ready=copy.deepcopy(base)
    while ready['messages'] and ready['messages'][-1]['role']=='user':ready['messages'].pop()
    ready['messages'].append({'role':'user','content':'Reply with READY only.'})
    ready['seed'] = args.seed
    dump(out/'ready.request.private.json',ready)
    plan=dict(schema=1,model=MODEL,preset=flags,request_settings=preset['request'],tool_count=134,
              canonical_input_sha256=digest(args.canonical_request),static_system_tools_sha256=hashlib.sha256(bytes_json({'system':base['messages'][0],'tools':base['tools']})).hexdigest(),
              preset_catalog_sha256=digest(args.preset_catalog),runtime_env_sha256=digest(args.runtime_env),dataset_revision=DATASET_REVISION,cases=cases,
              scope='Focused three-row Qwen4 SPEED-Bench sample comparison; not the complete official benchmark.',
              modes_order=['off','ngram-mod','draft-mtp'],maximum_output_tokens=32768,context_requested=args.context_size,
              context_size=args.context_size,context_scope='isolated qualification capacity override; only preset c differs from the saved Qwen4 baseline',
              model_state=model_state,model_root=str(args.model_root.resolve()),runtime_bin=runtime_bin,server_sha256=server_sha,
              runtime_artifact_manifest=runtime_artifacts,selected_modes=modes,
              seed=args.seed,official_data={'path':str(PINNED_SELECTED),'sha256':digest(PINNED_SELECTED),'rows':len(data['rows']),
                  'revision':DATASET_REVISION,'coverage':'selected_rows_only','complete_official_dataset_available':False},
              quality_method='fixed request seed; exact assistant-content/reasoning/tool-name/arguments match against off control; not ground-truth scoring',
              speculative_parameters={'ngram_match':args.ngram_match,'ngram_min':args.ngram_min,'ngram_max':args.ngram_max,'MTP_draft_max':args.draft_max,'draft_KV':'q8_0/q8_0'},
              synthetic_acceptance=args.synthetic_acceptance,
              synthetic_length=args.synthetic_length if args.synthetic_acceptance else None,
              full_speed_bench_qualification=False)
    plan['official_data_sha256'] = digest(PINNED_SELECTED)
    if any(plan.get(key) != value for key,value in plan_identity.items()):
        raise ValueError('Prepared Qwen4 plan identity is internally inconsistent')
    dump(out/'plan.private.json',plan)
    return out,plan

def argv_for(args, plan, mode, arm):
    synthetic = mode.endswith('-synthetic')
    base_mode = mode[:-10] if synthetic else mode
    argv=['--host','127.0.0.1','--port',str(args.port),'--alias',MODEL,'--fit','off','--cache-ram','0','--slots','--metrics','--log-prompts-dir',str(arm/'prompt-logs')]
    for key,value in plan['preset'].items():
        value=str(value).replace('@MODEL_ROOT@',str(args.model_root))
        if key=='mmproj':continue
        if key=='jinja':argv.append('--jinja' if value.lower() in ('true','1','on') else '--no-jinja')
        else:argv+=['--'+{'c':'ctx-size','np':'parallel','b':'batch-size','ub':'ubatch-size'}.get(key,key),value]
    argv+=['--spec-type','none' if base_mode=='off' else base_mode]
    if base_mode=='ngram-mod':argv+=['--spec-ngram-mod-n-match',str(args.ngram_match),'--spec-ngram-mod-n-min',str(args.ngram_min),'--spec-ngram-mod-n-max',str(args.ngram_max)]
    if base_mode=='draft-mtp':
        if not args.draft_model.is_file():raise ValueError('Explicit official auxiliary MTP head is absent')
        argv+=['--spec-draft-model',str(args.draft_model),'--spec-draft-ngl',str(args.draft_ngl),'--spec-draft-n-max',str(args.draft_max),'--spec-draft-type-k','q8_0','--spec-draft-type-v','q8_0','--spec-draft-n-ubatch','0']
    if synthetic:
        if base_mode == 'off': raise ValueError('Synthetic acceptance requires a speculative implementation')
        argv += ['--spec-synth-len', str(args.synthetic_length)]
    return argv

def execution_environment(args,arm):
    env={k:os.environ[k] for k in ['SystemRoot','WINDIR','SystemDrive','ComSpec','PATHEXT','PROCESSOR_ARCHITECTURE','NUMBER_OF_PROCESSORS'] if k in os.environ}
    if not args.runtime_bin or not args.runtime_bin.is_dir():raise ValueError('Explicit --runtime-bin must point to the matching existing TheRock dependency bin')
    env['PATH']=str(args.server.parent)+';'+str(args.runtime_bin)+';'+os.environ['SystemRoot']+'\\System32;'+os.environ['SystemRoot']
    values=load(args.runtime_env)['environment']
    if values.get('GGML_CUDA_DISABLE_GRAPHS')=='1':raise ValueError('Frozen baseline execution requires graphs active')
    if values.get('ROCBLAS_USE_HIPBLASLT')!='0':raise ValueError('Use the frozen baseline Lt0 environment; tuning profiles must be separate')
    env.update({str(k):str(v) for k,v in values.items()})
    for key,name in [('TEMP','tmp'),('TMP','tmp'),('TMPDIR','tmp'),('APPDATA','AppData'),('LOCALAPPDATA','LocalAppData'),('LLAMA_MEMORY_ARCHIVE_DIR','archive'),('LLAMA_CACHE','llama-cache'),('AMD_COMGR_CACHE_DIR','comgr-cache'),('HIP_CACHE_DIR','hip-cache')]:env[key]=str(arm/name)
    env['PYTHONDONTWRITEBYTECODE']='1'
    return env

def wait_ready(child,guard,url,timeout):
    deadline=time.monotonic()+timeout
    while True:
        if child.poll() is not None or guard.violation:raise RuntimeError('Owned server load/guard stop')
        try:
            with urllib.request.urlopen(url+'/health',timeout=2) as h:
                if h.status==200:return
        except (urllib.error.URLError,TimeoutError):pass
        if time.monotonic()>deadline:raise TimeoutError('Server readiness deadline')
        time.sleep(1)

def stop_owned(child,guard):
    if child and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
    if guard:guard.close()

def capture_modules(child,args,target):
    expected=[args.server.parent.resolve(),args.runtime_bin.resolve()];windows=Path(os.environ['SystemRoot']).resolve();files=[];unexpected=[]
    for mapping in psutil.Process(child.pid).memory_maps():
        file=Path(mapping.path)
        if file.suffix.lower() not in ('.exe','.dll'):continue
        file=file.resolve()
        if file.is_relative_to(windows):continue
        if not any(file.is_relative_to(root) for root in expected):unexpected.append(str(file));continue
        files.append({'path':str(file),'name':file.name,'sha256':digest(file),'bytes':file.stat().st_size})
    dump(target,{'native_and_runtime_modules':files,'unexpected_non_windows_modules':unexpected,'runtime_bin':str(args.runtime_bin)})
    if unexpected:raise RuntimeError('Unexpected non-Windows module lookup outside explicit native/runtime bins')
    return files

def capture_storage_status(url,target,require_restore=False):
    # Read the real endpoint; log strings cannot substitute for its counters.
    deadline=time.monotonic()+5
    while True:
        with urllib.request.urlopen(url+'/props',timeout=10) as response:
            raw=response.read(2*1024*1024+1)
        if len(raw)>2*1024*1024:raise ValueError('Storage status response exceeds bound')
        native=json.loads(raw).get('native_storage')
        if not isinstance(native,dict):raise ValueError('Missing native storage status')
        workspace=native.get('workspace',{})
        if workspace.get('limit_bytes')!=IO_WORKSPACE or not 0<=workspace.get('reserved_bytes',-1)<=IO_WORKSPACE:
            raise ValueError('Actual shared storage workspace differs from required budget')
        transfers=native.get('recent_transfers',[])
        wanted='restore' if require_restore else 'save'
        observed=any(x.get('direction')==wanted and x.get('succeeded') is True for x in transfers)
        dump(target,{'native_storage':native,'required_direction':wanted,'observed_successful_transfer':observed})
        if observed and native.get('enabled') is True:return {'passed':True,'direction':wanted,'workspace':workspace}
        if time.monotonic()>=deadline:raise RuntimeError('Storage endpoint did not report the completed native transfer')
        time.sleep(.1)

def output_signature(stats):
    assistant = stats.get('assistant') or {}
    calls = []
    for call in assistant.get('tool_calls') or []:
        function = call.get('function') or {}
        calls.append({'name':function.get('name',''), 'arguments':function.get('arguments','')})
    return {
        'content':assistant.get('content'),
        'reasoning_content':assistant.get('reasoning_content'),
        'tool_calls':calls,
        'finish_reasons':stats.get('finish_reasons',[]),
    }

def validate_tool_output(stats, allowed_tools):
    assistant = stats.get('assistant') or {}
    failures = []
    for index, call in enumerate(assistant.get('tool_calls') or []):
        function = call.get('function') or {}
        name = function.get('name')
        raw = function.get('arguments')
        if name not in allowed_tools:
            failures.append({'index':index,'kind':'unknown_tool_name'})
            continue
        try:
            arguments = json.loads(raw)
        except Exception:
            failures.append({'index':index,'kind':'arguments_not_json'})
            continue
        if not isinstance(arguments,dict):failures.append({'index':index,'kind':'arguments_not_object'})
    return failures

def summarize_requests(requests):
    complete = [x for x in requests if x.get('done') and x.get('http_status') == 200]
    synthetic = any((x.get('quality') or {}).get('status') == 'not_applicable_synthetic_output' for x in complete)
    generated = [x.get('generated_tokens') for x in complete if isinstance(x.get('generated_tokens'),int)]
    wall = [x.get('wall_seconds') for x in complete if isinstance(x.get('wall_seconds'),(int,float))]
    decode = [x.get('decode_tokens_per_second') for x in complete if isinstance(x.get('decode_tokens_per_second'),(int,float))]
    ttft = [(x.get('timing_seconds') or {}).get('first_model_delta_s') for x in complete]
    ttft = [x for x in ttft if isinstance(x,(int,float))]
    prompt = [x.get('prompt_tokens') for x in complete if isinstance(x.get('prompt_tokens'),int)]
    cached = [x.get('cached_prompt_tokens') for x in complete if isinstance(x.get('cached_prompt_tokens'),int)]
    new_prompt = [x.get('new_prompt_tokens') for x in complete if isinstance(x.get('new_prompt_tokens'),int)]
    draft_n=sum((x.get('server_timings') or {}).get('draft_n',0) or 0 for x in complete)
    accepted=sum((x.get('server_timings') or {}).get('draft_n_accepted',0) or 0 for x in complete)
    return {
        'completed_requests':len(complete), 'output_tokens':sum(generated),
        'wall_seconds':sum(wall),
        'generated_output_tokens_per_wall_second':sum(generated)/sum(wall) if wall and sum(wall)>0 else None,
        'useful_output_tokens_per_wall_second':None if synthetic else (sum(generated)/sum(wall) if wall and sum(wall)>0 else None),
        'median_decode_tokens_per_second':statistics.median(decode) if decode else None,
        'median_first_model_delta_seconds':statistics.median(ttft) if ttft else None,
        'prompt_tokens':sum(prompt), 'cached_prompt_tokens':sum(cached), 'new_prompt_tokens':sum(new_prompt),
        'draft_n':draft_n, 'draft_n_accepted':accepted,
        'real_output_accept_rate':accepted/draft_n if draft_n else None,
        'synthetic_output_valid_for_quality':False,
    }

def classify_execution_error(error, guard, child):
    if guard is not None and guard.violation:return 'runtime_resource_guard'
    if child is not None and child.poll() is not None:return 'runtime_server_exit'
    partial=getattr(error,'partial_stats',None)
    if isinstance(partial,dict):
        if 'Invalid tool-call IDs/names' in str(partial.get('stream_error','')):return 'model_tool_output'
        if partial.get('http_status') not in (None,200):return 'runtime_http_error'
        return 'stream_or_harness_error'
    if isinstance(error,(TimeoutError,urllib.error.URLError)):return 'runtime_or_network_timeout'
    return 'harness_or_configuration_error'

def execute(args,out,plan):
    if not args.server or not args.server.is_file():raise ValueError('--server must name the accepted new build executable')
    if not args.runtime_bin or not args.runtime_bin.is_dir():raise ValueError('Explicit matching --runtime-bin is required')
    model_path=(args.model_root/MODEL).resolve(strict=True);model_stat=model_path.stat()
    current_model_state={'path':str(model_path),'size_bytes':model_stat.st_size,'mtime_ns':model_stat.st_mtime_ns}
    if plan.get('context_size') != args.context_size or plan.get('preset',{}).get('c') != str(args.context_size):
        raise ValueError('Prepared plan context differs from this execution; prepare a matching plan')
    if plan.get('model') != MODEL or plan.get('model_state') != current_model_state:
        raise ValueError('Prepared plan model identity/state changed; prepare a matching plan')
    if plan.get('runtime_env_sha256') != digest(args.runtime_env) or plan.get('runtime_bin') != str(args.runtime_bin.resolve()):
        raise ValueError('Prepared plan runtime identity differs; prepare a matching plan')
    if plan.get('preset_catalog_sha256') != digest(args.preset_catalog) or plan.get('canonical_input_sha256') != digest(args.canonical_request):
        raise ValueError('Prepared plan preset or canonical request changed; prepare a matching plan')
    if plan.get('server_sha256') != digest(args.server):
        raise ValueError('Prepared plan server build differs; prepare a matching plan')
    if plan.get('runtime_artifact_manifest') != artifact_manifest(args):
        raise ValueError('Prepared plan server/runtime DLL manifest differs; prepare a matching plan')
    modes=selected_modes(args.modes)
    if plan.get('selected_modes') != modes or plan.get('seed') != args.seed or \
            plan.get('official_data',{}).get('sha256') != PINNED_SELECTED_SHA256:
        raise ValueError('Prepared plan mode, seed or pinned dataset differs; prepare a matching plan')
    if plan.get('synthetic_acceptance') != args.synthetic_acceptance or \
            plan.get('synthetic_length') != (args.synthetic_length if args.synthetic_acceptance else None):
        raise ValueError('Prepared plan synthetic-acceptance settings differ; prepare a matching plan')
    run_modes=list(modes)
    if args.synthetic_acceptance:
        run_modes.extend(mode+'-synthetic' for mode in modes if mode!='off')
    canonical=load(args.canonical_request)
    allowed_tools={x['function']['name'] for x in canonical.get('tools',[]) if isinstance(x,dict) and isinstance(x.get('function'),dict) and isinstance(x['function'].get('name'),str)}
    for p in psutil.process_iter(['name']):
        if (p.info['name'] or '').lower()=='llama-server.exe':raise RuntimeError('Another native server is running; no process was stopped')
    run=out/('run-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime()))
    run.mkdir(exist_ok=False);results=[];baseline_signatures={}
    for mode in run_modes:
        if psutil.virtual_memory().available<RESERVE+IO_WORKSPACE:raise RuntimeError('Prelaunch RAM reserve refused')
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',args.port))==0:raise RuntimeError('Port occupied; no process was stopped')
        arm=run/mode;arm.mkdir()
        for name in ['tmp','AppData','LocalAppData','archive','llama-cache','comgr-cache','hip-cache','prompt-logs']:(arm/name).mkdir()
        synthetic_mode=mode.endswith('-synthetic')
        argv=argv_for(args,plan,mode,arm);env=execution_environment(args,arm);child=None;guard=None
        record={'mode':mode,'completed':False,'model':MODEL,
                'measurement_type':'synthetic_acceptance' if synthetic_mode else 'real_output',
                'scope':'Three pinned official sample rows only; not the complete SPEED-Bench qualification',
                'requests':[],'quality_failures':[]}
        dump(arm/'launch.private.json',{'executable':str(args.server),'argv':argv,'environment':env,'server_sha256':digest(args.server),'runtime_env_sha256':digest(args.runtime_env),'source_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
        try:
            with (arm/'server.stdout.log').open('wb') as stdout,(arm/'server.stderr.log').open('wb') as stderr:
                child=subprocess.Popen([str(args.server),*argv],cwd=args.server.parent,env=env,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));guard=RuntimeGuard(child,arm);guard.start();dump(arm/'server-process.private.json',{'pid':child.pid,'created':psutil.Process(child.pid).create_time(),'executable':str(args.server)})
                url='http://127.0.0.1:'+str(args.port);wait_ready(child,guard,url,args.ready_timeout)
                with urllib.request.urlopen(url+'/slots',timeout=10) as f:slots=json.load(f)
                dump(arm/'slots.private.json',slots)
                if len(slots)!=1 or slots[0].get('n_ctx')!=plan['context_size']:raise ValueError('Actual context/parallel split differs from selected qualification capacity')
                record['loaded_modules_before']=capture_modules(child,args,arm/'loaded-modules-before.private.json')
                selected=[{'file':'ready.request.private.json','id':0}] if args.ready_only else plan['cases'][:args.case_count]
                for i,case in enumerate(selected,1):
                    payload=load(out/case['file']);headers={'Content-Type':'application/json','X-Llama-Conversation-Id':run.name+'-'+mode+'-'+str(case['id']),'X-Llama-Branch-Id':'main'}
                    try:
                        metrics=stream_request(url+'/v1/chat/completions',headers,payload,arm,i,
                                validate_tool_calls=not synthetic_mode)
                    except Exception as error:
                        partial=getattr(error,'partial_stats',None)
                        if isinstance(partial,dict):
                            partial.update({'case_id':case['id'],'category':case.get('category'),'cold_prefill':i==1})
                            record['requests'].append(partial)
                        record['failure_class']=classify_execution_error(error,guard,child)
                        raise
                    metrics['case_id']=case['id'];metrics['category']=case.get('category')
                    metrics['cold_prefill']=i==1
                    metrics['cold_prefill_tokens']=metrics.get('new_prompt_tokens') if i==1 else None
                    tools_invalid=validate_tool_output(metrics,allowed_tools)
                    signature=output_signature(metrics)
                    metrics['output_signature_sha256']=hashlib.sha256(bytes_json(signature)).hexdigest()
                    if synthetic_mode:
                        metrics['quality']={'status':'not_applicable_synthetic_output'}
                    elif mode=='off':
                        baseline_signatures[case['id']]=signature
                        metrics['quality']={'status':'control_reference','tool_validation_errors':tools_invalid}
                        if tools_invalid:record['quality_failures'].append({'case_id':case['id'],'classification':'model_tool_output','issues':tools_invalid})
                    else:
                        same=baseline_signatures.get(case['id'])==signature
                        quality_status='exact_match_to_seeded_control' if same and not tools_invalid else 'output_divergence'
                        metrics['quality']={'status':quality_status,'same_as_control':same,'tool_validation_errors':tools_invalid}
                        if tools_invalid:
                            record['quality_failures'].append({'case_id':case['id'],'classification':'model_tool_output','issues':tools_invalid})
                        elif not same:
                            record['quality_failures'].append({'case_id':case['id'],'classification':'model_output_divergence'})
                    record['requests'].append(metrics)
                    if args.storage_status_check:record.setdefault('storage_status',[]).append(capture_storage_status(url,arm/f'storage-status-{i:02d}.private.json'))
                    if guard.violation:raise RuntimeError('Owned runtime memory guard stopped server')
                record['performance_summary']=summarize_requests(record['requests'])
                record['quality_passed']=synthetic_mode or not record['quality_failures']
                record['loaded_modules_after']=capture_modules(child,args,arm/'loaded-modules-after.private.json')
                if args.prefix_restore_check and not synthetic_mode:
                    # Exactly one focused repeat after restarting this OWNED process.
                    # Keep the same namespace/flags; no archive/compaction/all-model probes.
                    stop_owned(child,guard);child=None;guard=None
                    restored=arm/'focused-prefix-restart';restored.mkdir()
                    with (restored/'server.stdout.log').open('wb') as rout,(restored/'server.stderr.log').open('wb') as rerr:
                        child=subprocess.Popen([str(args.server),*argv],cwd=args.server.parent,env=env,stdout=rout,stderr=rerr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));guard=RuntimeGuard(child,restored);guard.start()
                        dump(restored/'server-process.private.json',{'pid':child.pid,'created':psutil.Process(child.pid).create_time(),'executable':str(args.server)})
                        wait_ready(child,guard,url,args.ready_timeout)
                        capture_modules(child,args,restored/'loaded-modules.private.json')
                        payload=load(out/selected[0]['file'])
                        headers={'Content-Type':'application/json','X-Llama-Conversation-Id':run.name+'-'+mode+'-'+str(selected[0]['id']),'X-Llama-Branch-Id':'main'}
                        metrics=stream_request(url+'/v1/chat/completions',headers,payload,restored,1)
                        if args.storage_status_check:record['restart_storage_status']=capture_storage_status(url,restored/'storage-status.private.json',True)
                        log=(restored/'server.stderr.log').read_bytes().decode('utf8','replace')
                        proof={'scope':'One focused prefix reuse after owned process restart; no archive/compaction probe','request':metrics,'ssd_restore_log_observed':'auto_ssd restored:' in log,'cached_tokens_positive':(metrics.get('cached_prompt_tokens') or 0)>0,'server_sha256':digest(args.server),'MTP_pending_state_path_required_by_native_mode':mode=='draft-mtp'}
                        proof['passed']=proof['ssd_restore_log_observed'] and proof['cached_tokens_positive'] and not guard.violation
                        record['focused_prefix_restart']=proof;dump(restored/'focused-proof.private.json',proof)
                        if not proof['passed']:raise RuntimeError('Focused prefix restart did not demonstrate native SSD restore')
                record['completed']=True
        except Exception as error:
            record['error_type']=type(error).__name__;record['error']=str(error)
            record['failure_class']=record.get('failure_class') or classify_execution_error(error,guard,child)
            record['resource_guard']=guard.violation if guard else None
        finally:
            stop_owned(child,guard)
            record['server_exit_code']=child.returncode if child else None
            if 'performance_summary' not in record:record['performance_summary']=summarize_requests(record['requests'])
            record['quality_passed']=record.get('quality_passed',False)
            dump(arm/'component-result.private.json',record);results.append(record)
        if not record['completed']:break
    quality_passed=all(x.get('quality_passed',False) for x in results if x['measurement_type']=='real_output')
    executed_cases=sorted({request.get('case_id') for item in results for request in item.get('requests',[]) if request.get('case_id') is not None})
    by_mode={item['mode']:item for item in results}
    comparisons=[]
    baseline=by_mode.get('off')
    if baseline:
        base_summary=baseline.get('performance_summary',{})
        for candidate in results:
            if candidate['measurement_type']!='real_output' or candidate['mode']=='off':continue
            candidate_summary=candidate.get('performance_summary',{})
            def ratio(a,b):return a/b if isinstance(a,(int,float)) and isinstance(b,(int,float)) and b>0 else None
            candidate['comparison_to_off']={
                'decode_tps_speedup':ratio(candidate_summary.get('median_decode_tokens_per_second'),base_summary.get('median_decode_tokens_per_second')),
                'generated_output_wall_rate_speedup':ratio(candidate_summary.get('generated_output_tokens_per_wall_second'),base_summary.get('generated_output_tokens_per_wall_second')),
                'first_model_delta_latency_speedup':ratio(base_summary.get('median_first_model_delta_seconds'),candidate_summary.get('median_first_model_delta_seconds')),
                'exact_output_matches':sum(1 for x in candidate['requests'] if (x.get('quality') or {}).get('same_as_control') is True),
                'compared_requests':sum(1 for x in candidate['requests'] if x.get('case_id') is not None),
                'comparison_quality_gate_passed':candidate.get('quality_passed',False),
            }
            comparisons.append({'mode':candidate['mode'],**candidate['comparison_to_off']})
    dump(run/'aggregate.private.json',{'schema':1,'model':MODEL,
        'scope':'Three locally pinned official rows; selected-sample diagnostics, not complete SPEED-Bench qualification',
        'official_dataset_revision':DATASET_REVISION,'official_rows_available':3,'executed_case_ids':executed_cases,
        'executed_sample_count':len(executed_cases),'complete_official_dataset_available':False,
        'quality_method':'fixed-seed exact output match against off control; tool names/JSON object arguments validated; no reference-answer ground truth',
        'modes':results,'candidate_comparisons':comparisons,
        'quality_passed_on_selected_rows':quality_passed,'default_promotion_qualified':False})
    return all(x['completed'] for x in results) and len(results)==len(run_modes) and quality_passed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--execute',action='store_true')
    p.add_argument('--output-root',type=Path,default=None)
    p.add_argument('--canonical-request',type=Path,default=EVIDENCE/'inputs/canonical-request.private.json')
    p.add_argument('--preset-catalog',type=Path,default=ROOT/'packaging/windows/presets/models.json')
    p.add_argument('--runtime-env',type=Path,default=R2_ENV);p.add_argument('--model-root',type=Path,default=Path(r'D:\models'))
    p.add_argument('--context-size',type=int,choices=[262144,500000],default=500000,help='Qualification context capacity; changes only launch-time c, not the saved preset')
    p.add_argument('--server',type=Path);p.add_argument('--runtime-bin',type=Path)
    p.add_argument('--draft-model',type=Path,default=Path(r'D:\models\mtp-Qwen4-35B-A3B-Q8_0.gguf_file'))
    p.add_argument('--modes',default='off,ngram-mod',help='Off-first ordered subsequence; include draft-mtp explicitly after the ngram arm')
    p.add_argument('--port',type=int,default=11565);p.add_argument('--seed',type=int,default=20261210)
    p.add_argument('--draft-max',type=int,default=3);p.add_argument('--ngram-max',type=int,default=64);p.add_argument('--ngram-match',type=int,default=24);p.add_argument('--ngram-min',type=int,default=48);p.add_argument('--draft-ngl',default='99')
    p.add_argument('--case-count',type=int,choices=[1,2,3],default=3);p.add_argument('--ready-only',action='store_true')
    p.add_argument('--prefix-restore-check',action='store_true');p.add_argument('--ready-timeout',type=int,default=600);p.add_argument('--storage-status-check',action='store_true')
    p.add_argument('--synthetic-acceptance',action='store_true',help='Run a separate synthetic-length arm; synthetic output is not quality-valid')
    p.add_argument('--synthetic-length',type=float,default=3.0)
    args=p.parse_args()
    if args.execute and args.prepare_only:raise ValueError('Choose preparation or explicit execution')
    if not 1 <= args.seed <= 2**31-1:raise ValueError('Seed must be a positive 31-bit integer')
    if args.synthetic_acceptance and not (1.0 <= args.synthetic_length <= 64.0):raise ValueError('Synthetic mean length must be in [1, 64]')
    if not 1<=args.draft_max<=64 or not 0<=args.ngram_min<=args.ngram_max<=64 or args.ngram_match<16:raise ValueError('Invalid documented speculative parameters')
    modes=selected_modes(args.modes)
    if args.synthetic_acceptance and not any(x!='off' for x in modes):raise ValueError('Synthetic acceptance needs a selected speculative arm')
    out,plan=prepare(args)
    print(json.dumps({'prepared':True,'GPU_execution_requested':args.execute,'model':MODEL,'tool_count':134,'context':args.context_size,'context_scope':'isolated launch-time capacity override; saved preset/catalog unchanged','modes':args.modes,'official_rows':3,'complete_official_dataset_available':False,'plan':str(out/'plan.private.json')}),flush=True)
    return 0 if not args.execute or execute(args,out,plan) else 1

if __name__=='__main__':sys.exit(main())
