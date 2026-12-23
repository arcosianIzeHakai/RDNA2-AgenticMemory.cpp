"""Sanitize existing native Qwen4 receipts and render charts. Never executes tests.

Use --run with the private .../run-*/off directory to refresh measured data.
Without --run, renders only the adjacent sanitized JSON.
"""
import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
STEM = 'phase2-native-qwen4-cache-2026-12-11'

def load(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(v):
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items() if k not in {'path','volume_id','model_id','argv','environment'}
                and not (isinstance(x,str) and re.search(r'[A-Za-z]:[\\/]',x))}
    if isinstance(v,list): return [clean(x) for x in v]
    return v

def request(p):
    d=load(p)
    return {k:d[k] for k in ['http_status','request_sha256','timing_seconds','wall_seconds','usage','server_timings',
        'prompt_tokens','cached_prompt_tokens','new_prompt_tokens','generated_tokens','prefill_tokens_per_second',
        'decode_tokens_per_second','finish_reasons','done','stream_error']}

def resources(p):
    rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return dict(sample_count=len(rows),owned_resident_peak_bytes=max(x['rss'] for x in rows),
        owned_private_commit_peak_bytes=max(x['private_commit'] for x in rows),
        minimum_windows_available_bytes=min(x['system_available'] for x in rows),
        minimum_system_commit_headroom_bytes=min(x['commit_headroom'] for x in rows),
        guard_stop_observed=any(x.get('reason') for x in rows))

def transfers(status):
    rows=clean(status['recent_transfers'])
    for row in rows:
        if row['kind'].startswith('rolling_'): row['kind']='rolling'
    return rows

def collect(run):
    restart=run/'focused-prefix-restart';component=load(run/'component-result.private.json')
    launch=load(run/'launch.private.json');payload=load(run/'request-001.json')
    cold_status=load(run/'storage-status-01.private.json');restore_status=load(restart/'storage-status.private.json')
    args=launch['argv']
    def arg(flag): return args[args.index(flag)+1] if flag in args else None
    preset={flag.lstrip('-').replace('-','_'):arg(flag) for flag in ['--ctx-size','--n-gpu-layers','--batch-size',
        '--ubatch-size','--threads','--cache-type-k','--cache-type-v','--flash-attn','--load-mode','--lazy-mode',
        '--ctx-checkpoints','--checkpoint-min-step','--n-predict','--spec-type','--fit']}
    log=(run/'server.stderr.log').read_text(errors='replace')
    ctx=re.search(r'n_ctx_slot = (\d+)',log)
    preset['allocated_context']=int(ctx[1]) if ctx else None
    preset['tool_definition_count']=len(payload.get('tools',[]))
    preset['sampler']={k:payload[k] for k in ['seed','max_tokens','temperature','top_p','top_k','min_p',
        'repeat_penalty','presence_penalty','frequency_penalty','parallel_tool_calls','reasoning_effort','chat_template_kwargs'] if k in payload}
    preset['ple_external_table_present']='--ple' in args
    preset['model_filename']=Path(arg('--model')).name
    preset['hipblaslt_environment']=launch.get('environment',{}).get('ROCBLAS_USE_HIPBLASLT')
    modules=load(run/'loaded-modules-after.private.json')
    pins=[{k:m[k] for k in ['name','sha256','bytes']} for m in modules['native_and_runtime_modules']]
    proof=component['focused_prefix_restart']
    cold_native=cold_status['native_storage'];restart_native=restore_status['native_storage']
    cold_transfers=transfers(cold_native);restart_transfers=transfers(restart_native)
    assert component['completed'] is True and proof['passed'] is True
    assert proof['ssd_restore_log_observed'] and proof['cached_tokens_positive']
    restored=request(restart/'request-001-result.json')
    assert restored['done'] and restored['cached_prompt_tokens']==32044 and restored['new_prompt_tokens']==4
    assert restored['server_timings']['cache_source']=='ssd'
    previous=[]
    for name,kind,detail in [('run-20261210T234907Z','CAPTURE_METADATA_FAILURE',
        'JSON metadata boundary type error; capture skipped; interrupted before a completed response.'),
        ('run-20261210T235229Z','RESTORE_CHECKPOINT_ACCOUNTING_FAILURE',
        'Cold capture completed, but retained checkpoint payload was charged to temporary workspace; restore rejected and full prefill fallback completed.')]:
        old=run.parent.parent/name/'off';f=old/'component-result.private.json'
        row=dict(run_id=name,classification=kind,detail=detail,component_completed=load(f).get('completed'),component_receipt_sha256=sha(f))
        r=old/'request-001-result.json'
        if r.exists():row['request_component_metrics']=request(r)
        previous.append(row)
    artifacts=[]
    for p in [run/'component-result.private.json',run/'launch.private.json',run/'request-001.json',
            run/'request-001-result.json',run/'storage-status-01.private.json',run/'resources.jsonl',
            restart/'request-001-result.json',restart/'storage-status.private.json',restart/'resources.jsonl',
            run/'server.stderr.log',restart/'server.stderr.log',run/'loaded-modules-after.private.json']:
        artifacts.append(dict(role=('restart/' if p.parent==restart else 'cold/')+p.name,sha256=sha(p),bytes=p.stat().st_size))
    return dict(schema=1,run_id=run.parent.name,scope='One short READY cold request and one owned-server-process SSD restart; not a complex workload or throughput acceptance matrix',
        feature_verification_passed=True,complex_workload_qualified=False,phase2_95percent_gate_passed=False,
        hardware='RX 6800 XT 16GB / gfx1030 / Windows ROCm 10.2',preset=preset,
        provenance=dict(recorded_source_head=launch['source_head'],uncommitted_worktree_changes_present=True,
            launch_source_diff_sha256_not_recorded=True,server_executable_sha256=launch['server_sha256'],
            runtime_env_sha256=launch['runtime_env_sha256'],loaded_module_pins=pins,
            unexpected_non_windows_module_count=len(modules.get('unexpected_non_windows_modules',[]))),
        cold=request(run/'request-001-result.json'),restart=restored,
        native=dict(cold_saved_transfers=cold_transfers,restart_transfers=restart_transfers,
            cold_workspace=cold_native['workspace'],restart_workspace=restart_native['workspace'],
            cold_status_success=cold_status['observed_successful_transfer'],restart_status_success=restore_status['observed_successful_transfer'],
            restart_recent_streams=clean(restart_native.get('recent_streams',[]))),
        resources=dict(cold=resources(run/'resources.jsonl'),restart=resources(restart/'resources.jsonl')),
        previous_failed_stages=previous,input_artifact_hashes=artifacts,
        limitations=['Single short READY result; no complex tool execution or model-quality pass is inferred.',
            'One cold request plus one process restart; no repeated 3-size/3-repeat matched raw matrix and no 95% claim.',
            'Restart prefill rate covers only 4 new tokens; it is not comparable to cold 32,048-token prefill.',
            'Native engine/stage/operation intervals overlap; do not sum them. Hash CPU time is not recorded; zero hash-wait is not zero hash CPU.',
            'Actual restore read bytes exceed physical generation length; no one-physical-read claim is made.',
            'Native512MiB emergency floor/14GBRSS/shared192MiB workspace and outer2GiBAvailable/192MiBcommit-headroom scopes are separate.',
            'Private prompts, persona, tool schemas, output reasoning, paths, volume IDs and credentials are excluded.',
            'Loaded binary hashes identify tested artifacts; recorded HEAD has uncommitted changes and is not a complete immutable source pin.'])

def collect_pair(pair):
    receipt=load(pair/'profile-pair.private.json')
    rows=[]
    for name in ['buffered-current','unbuffered-prior']:
        arm=pair/name;result=load(arm/'replay-result.private.json');plan=load(arm/'replay-plan.private.json')
        status=load(arm/'storage-status.private.json')['native_storage']
        assert result['passed'] and result.get('guard_violation') is None
        rows.append(dict(arm=name,passed=result['passed'],request=request(arm/'request-001-result.json'),
            restore=next(x for x in transfers(status) if x['direction']=='restore'),
            native_transfers=transfers(status),native_recent_streams=clean(status.get('recent_streams',[])),
            workspace=status['workspace'],resources=resources(arm/'resources.jsonl'),
            guard_violation=result.get('guard_violation'),restore_monitor_failure=result.get('restore_monitor_failure'),
            module_pins=[{k:m[k] for k in ['name','sha256','bytes']} for m in result['modules_after']],
            settings=dict(tool_count=plan['full_tool_count'],preset=clean(plan['preset']),request_settings=plan['request_settings'],
                request_sha256=plan['request_sha256'],runtime_env_sha256=plan['runtime_env_sha256']),
            input_artifact_hashes=[dict(role=f.name,sha256=sha(f),bytes=f.stat().st_size) for f in [
                arm/'replay-result.private.json',arm/'replay-plan.private.json',arm/'request-001-result.json',
                arm/'storage-status.private.json',arm/'resources.jsonl',arm/'server.stderr.log',arm/'loaded-modules-after.private.json']]))
    plans=[load(pair/x/'replay-plan.private.json') for x in ['buffered-current','unbuffered-prior']]
    return dict(pair_id=pair.name,scope=receipt['scope'],server_sha256=receipt['server_sha256'],arms=rows,
        pair_receipt_sha256=sha(pair/'profile-pair.private.json'),original_profiles_restored_byte_exact=receipt['original_profiles_restored'],
        original_profile_file_sha256=sorted(receipt['profiles_before'].values()),
        restored_profile_file_sha256=sorted(receipt['profiles_after'].values()),seed_profile_file_sha256=receipt['seed_sha256'],
        same_wire_request_sha256=rows[0]['request']['request_sha256']==rows[1]['request']['request_sha256'],
        same_conversation_identity=plans[0]['CID']==plans[1]['CID'],same_cache_namespace=plans[0]['existing_run']==plans[1]['existing_run'],
        same_restored_logical_and_physical_lengths=all(rows[0]['restore']['metrics'][k]==rows[1]['restore']['metrics'][k] for k in ['logical_bytes','physical_bytes']),
        snapshot_mutation_performed_by_replay_helper=False,
        limitations=['One ordered pair only; not randomized/repeated, no causal profile speedup claim or95% acceptance.',
            'Both read and write profiles change: buffered256KiB/QD8 +unbuffered2MiB/QD8 versus unbuffered1MiB/QD8 +unbuffered4MiB/QD1.',
            'Same exact wire request/CID/cache namespace and restored frame lengths; no manual snapshot edits or fingerprint bypass. Byte-identical snapshot root was not independently captured in the pair receipt.',
            'read_at_calls is API-call count, not physical disk request count. Hash leaf work is summed worker wall time, not thread CPU time.',
            'Later engine/metadata batching candidate is not tested by these receipts.'])


def render(j):
    stem=ROOT/STEM;c=j['cold'];r=j['restart'];restore=next(x for x in j['native']['restart_transfers'] if x['direction']=='restore');m=restore['metrics']
    W,H=1540,2280;im=Image.new('RGB',(W,H),'#101217');d=ImageDraw.Draw(im)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#101217"/>']
    def rect(x,y,w,h,col):
        d.rectangle((x,y,x+w,y+h),fill=col);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')
    def text(x,y,t,size=23,col='#f3f1ef',bold=False):
        font=ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib.ttf' if bold else 'segoeui.ttf'),size)
        assert d.textbbox((x,y),t,font=font)[2]<W-25,(t,x)
        d.text((x,y),t,font=font,fill=col);svg.append(f'<text x="{x}" y="{y+size}" font-family="Segoe UI,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{col}">{html.escape(t)}</text>')
    def bar(y,label,value,maximum,unit,col):
        text(48,y,label,22);rect(410,y+2,780,27,'#343a45');rect(410,y+2,780*value/maximum,27,col);text(1210,y-1,f'{value:,.3f} {unit}',23,col,True)
    red='#e26761';orange='#efac78';muted='#b0b5bf'
    text(40,22,'Qwen4: SSD verification and profile observations',36,bold=True)
    text(40,78,'FEATURE PASS ONLY — no complex workload pass / no 95% throughput acceptance',26,orange,True)
    text(40,123,'500K requested / 500,224 allocated • NGL 99 • Q8 / Q8 KV • 134 tool definitions • spec OFF',23,muted)
    text(40,160,'b 512 / ub 64 / 8 threads • DIO / PLE lazy • temp 0.4 / top-k 20 / min-p 0 / max 32,768',23,muted)
    rect(28,210,1484,285,'#191d24');text(48,220,'First successful component: 00:23:42 UTC / TTFT seconds',27,bold=True)
    bar(270,'Cold first model / reasoning',c['timing_seconds']['first_model_delta_s'],90,'s',red)
    bar(315,'Restart first model / reasoning',r['timing_seconds']['first_model_delta_s'],90,'s',orange)
    bar(360,'Cold first visible',c['timing_seconds']['first_visible_s'],90,'s',red)
    bar(405,'Restart first visible',r['timing_seconds']['first_visible_s'],90,'s',orange)
    text(48,456,'Same request SHA; cold 32,048 new / 0 cached → restart 4 new / 32,044 SSD cached.',22,muted)
    rect(28,515,1484,220,'#191d24');text(48,526,'Completed token components',27,bold=True)
    bar(577,'Cold decode',c['decode_tokens_per_second'],48,'tok/s',red)
    bar(622,'Restart decode',r['decode_tokens_per_second'],48,'tok/s',orange)
    text(48,675,f"Cold prefill {c['prefill_tokens_per_second']:.3f} tok/s; both responses 54 tokens (52 reasoning + 2 visible).",23)
    text(48,708,f"Restart new-token prefill {r['prefill_tokens_per_second']:.3f} tok/s covers only {r['new_prompt_tokens']} tokens; not a cold-throughput comparison.",21,muted)
    rect(28,755,1484,325,'#191d24');text(48,768,'Successful real-state restore / overlapping intervals',27,bold=True)
    bar(820,'Whole restore operation',restore['operation_ms'],800,'ms',orange)
    bar(863,'Native engine total',m['total_ms'],800,'ms',red)
    bar(906,'Read I/O interval',m['read_io_ms'],800,'ms',red)
    text(48,957,f"Generation {m['physical_bytes']/1e6:.3f} MB; actual bytes read {m['read_bytes']/1e6:.3f} MB; I/O empty {m['trace']['io_empty_ms']:.3f} ms.",22)
    text(48,998,f"Device copy {m['tensor_copy_bytes']/1e6:.3f} MB / {m['tensor_copy_ms']:.3f} ms; parser {m['deserialize_ms']:.3f} ms.",22)
    text(48,1037,f"Read {m['profile']['read']['block_bytes']/1024**2:g} MiB / QD {m['profile']['read']['queue_depth']}; write {m['profile']['write']['block_bytes']/1024**2:g} MiB / QD {m['profile']['write']['queue_depth']}; unbuffered. Hash CPU time N/R; intervals are not additive.",21,muted)
    text(40,1112,'Earlier failures preserved separately',27,orange,True)
    text(40,1156,'Attempt 1: capture JSON metadata boundary error; no completed response.',23)
    text(40,1195,'Attempt 2: checkpoint-workspace restore rejected; cold + fallback responses completed.',23)
    text(40,1246,f"Shared workspace peak: cold {j['native']['cold_workspace']['peak_reserved_bytes']/1e6:.3f} MB / restart {j['native']['restart_workspace']['peak_reserved_bytes']/1e6:.3f} MB (limit 201.327 MB).",23)
    text(40,1285,f"Owned RSS peak: cold {j['resources']['cold']['owned_resident_peak_bytes']/1e9:.3f} GB / restart {j['resources']['restart']['owned_resident_peak_bytes']/1e9:.3f} GB; no guard stop observed.",23)
    text(40,1324,f"Windows Available minima {j['resources']['cold']['minimum_windows_available_bytes']/1e9:.3f} / {j['resources']['restart']['minimum_windows_available_bytes']/1e9:.3f} GB; commit headroom {j['resources']['cold']['minimum_system_commit_headroom_bytes']/1e9:.3f} / {j['resources']['restart']['minimum_system_commit_headroom_bytes']/1e9:.3f} GB.",23,muted)
    follow=j.get('followup_native_runs',[]);pair=j.get('controlled_profile_pair')
    rect(28,1375,1484,435,'#191d24');text(48,1388,'Later instrumented build / controlled profile pair',27,bold=True)
    text(48,1433,'Observed rows only. Same request; first pass used an earlier binary. Pair shares one current binary.',22,muted)
    text(48,1479,'Restore observation',22,bold=True);text(640,1479,'Model TTFT',22,bold=True);text(900,1479,'Operation',22,bold=True);text(1165,1479,'Engine',22,bold=True)
    observations=[]
    if follow:
        f=follow[0];t=next(x for x in f['native']['restart_transfers'] if x['direction']=='restore')
        observations.append(('00:51:10 current build',f['restart'],t))
    if pair:observations += [(row['arm'],row['request'],row['restore']) for row in pair['arms']]
    for i,(label,req,t) in enumerate(observations):
        y=1523+i*44;text(48,y,label,22);text(640,y,f"{req['timing_seconds']['first_model_delta_s']:.6f} s",22,orange)
        text(900,y,f"{t['operation_ms']:.3f} ms",22);text(1165,y,f"{t['metrics']['total_ms']:.4f} ms",22)
    if pair:
        text(48,1668,'Each controlled arm: 32,044 SSD cached + 4 new; 54 generated; no guard stop.',22)
        text(48,1706,'Pair wire/CID/cache namespace and frame lengths match. Profiles restored byte-exact: TRUE.',22)
        text(48,1744,'One ordered pair; both read + write geometry change. Not isolated causality or a >=95% result.',22,orange)
    text(40,1848,'Controlled pair: recorded work and remaining overhead',27,orange,True)
    if pair:
        a,b=pair['arms'];am=a['restore']['metrics'];bm=b['restore']['metrics']
        text(40,1894,f"Both: {am['read_at_calls']:,} read_at API calls; {am['read_bytes']/1e6:.3f} MB read; {am['read_reread_bytes']/1e6:.3f} MB reread.",23)
        text(40,1933,f"Physical I/O requests: {am['trace']['io_requests']:,} buffered / {bm['trace']['io_requests']:,} unbuffered (different block sizes).",23)
        text(40,1972,'Read: buffered 256 KiB / QD 8 versus unbuffered 1 MiB / QD 8.',23)
        text(40,2011,'Write: unbuffered 2 MiB / QD 8 versus unbuffered 4 MiB / QD 1.',23)
        text(40,2050,'Leaf work is summed worker wall time, NOT CPU time; hash CPU remains N/R. Intervals overlap.',22,muted)
    text(40,2111,'Two earlier failure stages remain separate. Full cold/restart/pair TTFT, token, resource and module pins in JSON.',22,muted)
    text(40,2153,'No complex tool-workload pass, repeated-size matrix, matched denominator, adoption or speedup claim.',23,orange)
    text(40,2194,'Engine/metadata batching is a separate untested candidate. These measurements are not substituted for its results.',22,muted)
    text(40,2235,'Native cache feature works in these short components; Phase 2 storage performance acceptance remains open.',22,muted)
    svg.append('</svg>');im.save(stem.with_suffix('.png'));stem.with_suffix('.svg').write_bytes(('\n'.join(svg)+'\n').encode())
    lines=['# Qwen4 native SSD restart verification','',f'![Native SSD cache component]({stem.name}.png)','',f'[SVG chart]({stem.name}.svg) | [All sanitized measurements and artifact hashes]({stem.name}.json)','',
        '**Focused feature verification PASS. Complex workload quality and the Phase 2 >=95% throughput gate are not qualified.**','',
        'The same short READY request completed cold and after an owned-server process restart. SSD restored 32,044 tokens; 4 tokens were reprocessed. No tools were executed.','',
        'Saved preset:500,000 requested /500,224 allocated context; NGL 99; Q8_0/Q8_0 KV; FA on; b 512 / ub 64; 8 threads; DIO; external PLE lazy; spec none; 134 canonical private tool definitions. Temperature 0.4, top-p 0.95, top-k 20, min-p 0, repeat 1.0, presence/frequency 0, max 32,768; low reasoning with thinking enabled. This records the tested payload, not an inferred different profile.','',
        '| Measured request | Cold | SSD restart |','|---|---:|---:|']
    for label,key in [('Prompt tokens','prompt_tokens'),('Cached','cached_prompt_tokens'),('New','new_prompt_tokens'),('Generated','generated_tokens'),('Prefill tok/s','prefill_tokens_per_second'),('Decode tok/s','decode_tokens_per_second'),('Wall seconds','wall_seconds')]:lines.append(f'| {label} | {c[key]} | {r[key]} |')
    for key in c['timing_seconds']:lines.append(f"| {key} | {c['timing_seconds'][key]} | {r['timing_seconds'][key]} |")
    lines+=['','Both responses: 52 reasoning +2 visible tokens, finish stop. No first-tool delta (null). Restart prefill is a 4-token residual component and is not comparable to 32K cold prefill.','',
        '| Restore measurement | Value |','|---|---:|']
    for label,value in [('Operation ms',restore['operation_ms']),('Engine total ms',m['total_ms']),('Logical bytes',m['logical_bytes']),('Physical generation bytes',m['physical_bytes']),('Actual read bytes',m['read_bytes']),('Read I/O ms',m['read_io_ms']),('I/O empty ms',m['trace']['io_empty_ms']),('Native prepare ms',m['native_prepare_ms']),('Parser/deserializer ms',m['deserialize_ms']),('Device tensor bytes',m['tensor_copy_bytes']),('Device copy ms',m['tensor_copy_ms']),('Consumer copy ms',m['copy_ms']),('Verify ms',m['verify_ms']),('Workspace peak bytes',m['workspace_peak_bytes'])]:lines.append(f'| {label} | {value} |')
    lines+=['','The parser interval excludes source/tensor API calls and is not CPU-cycle measurement. Hash CPU time is N/R; hash wait 0 does not establish zero hashing cost. Stage intervals overlap. Read1MiB/QD8 and write4MiB/QD1 were selected in this run; prior symmetric raw sweeps do not automatically match.','',
        '| Cold saved generation | Logical bytes | Physical bytes | Operation ms | Engine ms | Device export bytes / ms |','|---|---:|---:|---:|---:|---|']
    for row in j['native']['cold_saved_transfers']:
        mm=row['metrics'];e=mm.get('tensor_export',{});lines.append(f"| {row['kind']} | {mm['logical_bytes']} | {mm['physical_bytes']} | {row['operation_ms']} | {mm['total_ms']} | {e.get('device_bytes','N/R')} / {e.get('device_ms','N/R')} |")
    lines+=['','Recent-transfer history is bounded; its earliest two checkpoint exports are absent from this ring. Host/unknown tensor-export callback bytes are 0 in retained cold entries; that does not mean there is no CPU framing/checkpoint data.','',
        '| Resource observation | Cold | Restart |','|---|---:|---:|']
    for key in j['resources']['cold']:lines.append(f"| {key} | {j['resources']['cold'][key]} | {j['resources']['restart'][key]} |")
    lines+=['','Outer qualification reserves2GiB Available and 192 MiB commit headroom. Native I/O retains 512 MiB emergency Available,14GB resident and shared192MiB tickets. Current sampled values passed these measured outer limits; they do not prove OS-wide Phase3 enforcement.','',
        '| Earlier stage | Outcome |','|---|---|']
    for old in j['previous_failed_stages']:lines.append(f"| {old['run_id']} | {old['classification']}: {old['detail']} |")
    lines+=['',f"Recorded HEAD `{j['provenance']['recorded_source_head']}` had uncommitted changes. The launch did not record a full dirty diff hash; exact tested executable/library hashes and runtime-env hash are in JSON. No immutable full-source provenance is invented.",'',
        'No archived raw payload, private prompt, persona, tool schema, reasoning, path or credentials are published. All required raw GPU cache folders remain private and retained.','']+['- '+s for s in j['limitations']]
    if follow:
        lines += ['', '## Later instrumented build: 00:51:10 UTC', '',
            'This is a separate tested binary, not a rewrite of the first successful component. Its exact module hashes and all cold/restart metrics are retained in JSON.', '',
            '| Request | Cold | Restart |','|---|---:|---:|']
        f=follow[0]
        for key in ['prompt_tokens','cached_prompt_tokens','new_prompt_tokens','generated_tokens','prefill_tokens_per_second','decode_tokens_per_second','wall_seconds']:
            lines.append(f"| {key} | {f['cold'][key]} | {f['restart'][key]} |")
        for key in f['cold']['timing_seconds']:lines.append(f"| {key} | {f['cold']['timing_seconds'][key]} | {f['restart']['timing_seconds'][key]} |")
        t=next(x for x in f['native']['restart_transfers'] if x['direction']=='restore');mm=t['metrics']
        lines += ['', '| Later native restore field | Value |','|---|---:|']
        for key in ['total_ms','logical_bytes','physical_bytes','read_bytes','read_unique_bytes','read_reread_bytes','read_at_calls','visit_verified_calls','read_io_ms','native_prepare_ms','deserialize_ms','tensor_copy_bytes','tensor_copy_ms','copy_ms','verify_ms','hash_leaf_work_wall_sum_ms','hash_cpu_ms','hash_wait_ms','workspace_peak_bytes']:
            lines.append(f"| {key} | {mm.get(key,'N/R')} |")
        lines += [f"| operation_ms | {t['operation_ms']} |",'', '| Later resources | Cold | Restart |','|---|---:|---:|']
        for key in f['resources']['cold']:lines.append(f"| {key} | {f['resources']['cold'][key]} | {f['resources']['restart'][key]} |")
        lines += ['', f"Later executable SHA256: `{f['provenance']['server_executable_sha256']}`. Full loaded DLL pins are in JSON. Its recorded HEAD also has uncommitted changes; no complete launch dirty-diff SHA is available.", '',
            'First-pass and later-build results are separate observations, not an isolated patch comparison. Metadata/read_at counters absent from the older first-pass instrumentation remain N/R, never backfilled from later runs.']
    if pair:
        lines += ['', '## Same-binary controlled profile pair', '',
            'Both exact requests used the same CID, existing cache namespace, 134 tools and saved preset. No snapshot edits or fingerprint bypass were performed. Restored logical/physical frame lengths match; the pair receipt does not independently pin a byte-identical snapshot Merkle root.', '',
            '| Observation | Model TTFT s | Visible TTFT s | Decode tok/s | Restore operation ms | Engine ms | Read I/O ms |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for row in pair['arms']:
            req=row['request'];t=row['restore'];mm=t['metrics']
            lines.append(f"| {row['arm']} | {req['timing_seconds']['first_model_delta_s']} | {req['timing_seconds']['first_visible_s']} | {req['decode_tokens_per_second']} | {t['operation_ms']} | {mm['total_ms']} | {mm['read_io_ms']} |")
        lines += ['', '| Exact per-arm detail | Buffered current | Prior unbuffered profile |','|---|---:|---:|']
        for key in ['logical_bytes','physical_bytes','read_bytes','read_unique_bytes','read_reread_bytes','read_at_calls','visit_verified_calls','hash_leaf_work_wall_sum_ms','hash_cpu_ms','hash_wait_ms','native_prepare_ms','deserialize_ms','tensor_copy_bytes','tensor_copy_ms','copy_ms','verify_ms','workspace_peak_bytes']:
            lines.append('| '+key+' | '+' | '.join(str(row['restore']['metrics'].get(key,'N/R')) for row in pair['arms'])+' |')
        for key in ['io_requests','io_empty_ms','io_submit_api_ms','io_completion_wait_ms','error_mutex_acquisitions','error_mutex_wait_ms','mean_outstanding','peak_outstanding']:
            lines.append('| trace.'+key+' | '+' | '.join(str(row['restore']['metrics']['trace'].get(key,'N/R')) for row in pair['arms'])+' |')
        lines += ['', '| Pair resource observations | Buffered current | Prior unbuffered profile |','|---|---:|---:|']
        for key in pair['arms'][0]['resources']:lines.append('| '+key+' | '+' | '.join(str(row['resources'][key]) for row in pair['arms'])+' |')
        lines += ['', '**Original profile generations restored byte-exact: '+str(pair['original_profiles_restored_byte_exact'])+'.** File hashes before/after are retained; raw profile contents and identifiers remain private.','']
        lines += ['- '+item for item in pair['limitations']]
        lines += ['', 'All per-request timing fields (including first SSE, model, reasoning, visible and absent tool delta), token usage, native phases, resources and binary pins for both arms are retained in JSON. No later batching candidate result is inferred.']
    stem.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path);parser.add_argument('--followup',type=Path);parser.add_argument('--pair',type=Path);args=parser.parse_args()
    target=ROOT/(STEM+'.json')
    if args.run:
        j=collect(args.run)
        if args.followup:
            follow=collect(args.followup);follow.pop('previous_failed_stages',None);j['followup_native_runs']=[follow]
        if args.pair:j['controlled_profile_pair']=collect_pair(args.pair)
        j['schema']=2;target.write_bytes((json.dumps(j,indent=2,allow_nan=False)+'\n').encode())
    else:j=load(target)
    render(j);print(STEM)
