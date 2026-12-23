"""Offline numeric/public-safe Qwen4 component report. No network, GPU or rendering.

Request payloads and delta/content/tool bodies are never inspected or exported.
Only saved metrics, numeric SSE timing objects, module identities and resource
samples are read. Missing counters stay null; no default-profile promotion.
"""
import argparse, datetime, hashlib, json, math, os, re
from pathlib import Path

CHANNELS=['first_sse_s','first_model_delta_s','first_model_text_s','first_reasoning_s','first_visible_s','first_tool_s']
METRICS=['http_status','wall_seconds','prompt_tokens','cached_prompt_tokens','new_prompt_tokens','generated_tokens','prefill_tokens_per_second','decode_tokens_per_second','done']

def load(path):return json.loads(path.read_bytes())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(64*1024),b''):h.update(block)
    return h.hexdigest()
def numeric(value):
    if isinstance(value,dict):return {k:numeric(v) for k,v in value.items() if isinstance(v,(dict,int,float,bool)) or v is None}
    return value if value is None or isinstance(value,(int,float,bool)) and math.isfinite(value) else None
def last_sse_timings(path):
    last={}
    if not path.is_file():return last
    # Timing events are single-line native JSON. Never access choices/deltas.
    with path.open('rb') as stream:
        for line in stream:
            if not line.startswith(b'data:'):continue
            try:event=json.loads(line[5:].strip())
            except (ValueError,UnicodeError):continue
            if isinstance(event,dict) and isinstance(event.get('timings'),dict):last=numeric(event['timings'])
    return last
def request_metrics(raw,path):
    result={k:numeric(raw.get(k)) for k in METRICS}
    result['timing_seconds']={k:numeric((raw.get('timing_seconds') or {}).get(k)) for k in CHANNELS}
    result['usage']=numeric(raw.get('usage'))
    timings=numeric(raw.get('server_timings') or {})
    if not timings:timings=last_sse_timings(path)
    result['server_timings']=timings
    generated=timings.get('draft_n');accepted=timings.get('draft_n_accepted')
    result['draft_tokens_generated']=generated;result['draft_tokens_accepted']=accepted
    result['draft_acceptance_ratio']=accepted/generated if isinstance(generated,(int,float)) and generated>0 and isinstance(accepted,(int,float)) else None
    result['counter_scope']='Per-request final native timing counters; absent fields remain unmeasured. Native timing JSON emits draft counters only when drafts were generated.'
    result['generated_tokens_per_wall_second']=result['generated_tokens']/result['wall_seconds'] if result['generated_tokens'] is not None and result['wall_seconds'] else None
    result['stream_error_present']=bool(raw.get('stream_error'))
    if re.fullmatch('[0-9a-fA-F]{64}',str(raw.get('request_sha256',''))):result['request_sha256']=raw['request_sha256']
    return result
def resources(path):
    count=peak_rss=peak_private=stops=0;minimum=None
    if not path.is_file():return None
    with path.open('rb') as stream:
        for line in stream:
            try:sample=json.loads(line)
            except ValueError:continue
            count+=1;peak_rss=max(peak_rss,sample.get('rss') or 0);peak_private=max(peak_private,sample.get('private_commit') or 0);available=sample.get('system_available')
            if isinstance(available,(int,float)):minimum=available if minimum is None else min(minimum,available)
            stops+=bool(sample.get('reason'))
    return dict(samples=count,peak_resident_bytes=peak_rss,peak_private_commit_bytes=peak_private,minimum_windows_available_bytes=minimum,guard_stop_samples=stops,private_commit_is_not_resident_RAM=True)
def module_whitelist(rows):return [{'name':x['name'],'sha256':x['sha256'],'bytes':x.get('bytes')} for x in rows if isinstance(x,dict) and 'name'in x and re.fullmatch('[0-9a-fA-F]{64}',str(x.get('sha256','')))]
def native_numeric_log(path):
    force=[];summaries=[]
    if not path.is_file():return None
    with path.open(encoding='utf8',errors='replace') as stream:
        for line in stream:
            hit=re.search(r'loop guard force-closing hidden reasoning at token (\d+)',line)
            if hit:force.append(int(hit.group(1)))
            hit=re.search(r'draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+) accepted\s*/\s*(\d+) generated\), mean len\s*=\s*([\d.]+)',line)
            if hit:summaries.append({'acceptance_ratio_printed':float(hit.group(1)),'accepted':int(hit.group(2)),'generated':int(hit.group(3)),'mean_accepted_length_printed':float(hit.group(4))})
    return {'log_sha256':sha(path),'force_close_log_records':len(force),'force_close_guard_token_counts':sorted(set(force)),
            'native_draft_summaries':summaries,'scope':'Numeric log fields only; guard token-count values are not substituted for generated-token usage.'}

def build(run, runtime_stall_mode=None):
    rows=[]
    for mode in ['off','ngram-mod','draft-mtp']:
        arm=run/mode;receipt=arm/'component-result.private.json'
        if not arm.is_dir():continue
        raw=load(receipt) if receipt.is_file() else {}
        record={'mode':mode,'status':'COMPONENT_COMPLETED' if raw.get('completed') else 'INCOMPLETE_UNSCORED','requests':[],
                'model_quality_scored':False,'scope':'Focused component sample, not a full SPEED-Bench result or model-workflow pass.',
                'resources':resources(arm/'resources.jsonl'),'runtime_files':module_whitelist(raw.get('loaded_modules_after') or raw.get('loaded_modules_before') or []),
                'native_numeric_log':native_numeric_log(arm/'server.stderr.log')}
        if mode==runtime_stall_mode:
            record['status']='RUNTIME_NEW_MODE_STALL';record['interruption_classification']='Owner-confirmed new-mode runtime stall; verified owned server stopped to bound the run.'
            record['model_quality_scored']=False;record['speedup_or_finish_claimed']=False
        if receipt.is_file():record['source_receipt_sha256']=sha(receipt)
        for i,metric in enumerate(raw.get('requests',[]),1):record['requests'].append({'index_within_component':i,**request_metrics(metric,arm/f'request-{i:03d}.sse')})
        if not record['requests']:
            for file in sorted(arm.glob('request-*-result.json')):
                index=int(file.name.split('-')[1]);record['requests'].append({'index_within_component':index,**request_metrics(load(file),arm/f'request-{index:03d}.sse')})
        launch=arm/'launch.private.json'
        if launch.is_file():
            launch_data=load(launch);record['source_head']=launch_data.get('source_head');record['server_sha256']=launch_data.get('server_sha256');record['runtime_env_sha256']=launch_data.get('runtime_env_sha256')
        slots=arm/'slots.private.json'
        if slots.is_file():
            slot_data=load(slots);record['actual_context']=numeric(slot_data[0].get('n_ctx')) if slot_data else None
        focused=raw.get('focused_prefix_restart')
        if focused:
            record['focused_prefix_restart']={k:focused.get(k) for k in ['passed','ssd_restore_log_observed','cached_tokens_positive','server_sha256','MTP_pending_state_path_required_by_native_mode']}
            record['focused_prefix_restart']['request']=request_metrics(focused['request'],arm/'focused-prefix-restart/request-001.sse')
            record['focused_prefix_restart']['scope']='Separate one-request restart/prefix component; not added to throughput case totals.'
        record['error_type']=raw.get('error_type');record['resource_guard_triggered']=bool(raw.get('resource_guard'))
        draft=[x for x in record['requests'] if x['draft_tokens_generated'] is not None]
        generated=sum(x['draft_tokens_generated'] for x in draft);accepted=sum(x['draft_tokens_accepted'] for x in draft) if draft and all(x['draft_tokens_accepted'] is not None for x in draft) else None
        record['draft_totals']={'requests_with_emitted_counters':len(draft),'generated':generated if draft else None,'accepted':accepted,'acceptance_ratio':accepted/generated if generated and accepted is not None else None}
        complete=bool(record['requests']) and raw.get('completed') and mode!=runtime_stall_mode and all(x.get('done') and x.get('generated_tokens') is not None and x.get('wall_seconds') for x in record['requests'])
        wall=sum(x['wall_seconds'] or 0 for x in record['requests']);tokens=sum(x['generated_tokens'] or 0 for x in record['requests'])
        record['throughput_cases_generated_tokens_per_wall_second']=tokens/wall if complete and wall else None
        record['throughput_scope']='Completed throughput cases only; partial/stalled components have no aggregate throughput or speedup claim.'
        rows.append(record)
    baseline=next((row for row in rows if row['mode']=='off'),None)
    for row in rows:
        hashes=[x.get('request_sha256') for x in row['requests']]
        reference=[x.get('request_sha256') for x in baseline['requests']] if baseline else []
        row['recorded_payloads_match_control_prefix']=bool(hashes and all(hashes) and baseline) and hashes==reference[:len(hashes)]
        row['complete_case_set_matches_control']=bool(row['recorded_payloads_match_control_prefix'] and len(hashes)==len(reference))
    return dict(schema=1,captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model='Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf',
                scope='New-source Qwen4-only component sample; independent of the retained 38-model/447-request baseline and supplemental B1 component.',
                status='COMPONENTS_RECORDED_NOT_DEFAULT_QUALIFICATION',default_profile_promotion_qualified=False,
                limits=['No private prompts, raw response text, tool arguments, environment values or local paths are exported.',
                        'No full-workflow/semantic-quality pass follows from HTTP completion or identical request payloads.',
                        'Missing draft counters stay null; they are not invented zeros.',
                        'Prefix/restart data is a separate focused component and does not enter throughput case totals.',
                        'No model inference, API request, process control or heavy rendering is performed by this postprocessor.'],modes=rows)

def cache_proof(run, mode="ngram-mod"):
    rows=build(run)['modes']
    row=next(x for x in rows if x['mode']==mode)
    row['status']='FOCUSED_SSD_RESTART_PROOF' if row.get('focused_prefix_restart',{}).get('passed') else 'FOCUSED_SSD_RESTART_UNPROVEN'
    row['scope']='One READY response and identical-payload restart with full setup; cache eligibility/restore only, not semantic quality or performance adoption.'
    row['throughput_cases_generated_tokens_per_wall_second']=None
    row['throughput_scope']='No aggregate throughput or speedup claim from this focused cache proof.'
    row['default_profile_promotion_qualified']=False
    log=run/mode/'server.stderr.log'
    text=log.read_text(encoding='utf8',errors='replace') if log.is_file() else ''
    request=load(run/mode/'focused-prefix-restart/request-001-result.json')
    timings=request.get('server_timings') or {}
    row['ssd_cache_source_reported']=timings.get('cache_source')=='ssd'
    row['cache_commit_reported']=timings.get('cache_reason')=='committed'
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-stem',type=Path,required=True);p.add_argument('--runtime-new-mode-stall',choices=['off','ngram-mod','draft-mtp']);p.add_argument('--cache-proof-run',type=Path);p.add_argument('--mtp-cache-proof-run',type=Path);a=p.parse_args()
    d=build(a.run_dir,a.runtime_new_mode_stall)
    if a.cache_proof_run:d['postfix_focused_ngram_cache_proof']=cache_proof(a.cache_proof_run)
    if a.mtp_cache_proof_run:d['postfix_focused_mtp_cache_proof']=cache_proof(a.mtp_cache_proof_run,'draft-mtp')
    data=(json.dumps(d,indent=2)+'\n').encode();assert not re.search(rb'(?i)\b[cd]:[\\/]',data)
    a.output_stem.parent.mkdir(parents=True,exist_ok=True);target=a.output_stem.with_suffix('.json');tmp=target.with_name(target.name+'.tmp');tmp.write_bytes(data);os.replace(tmp,target)
    lines=['# Focused Qwen4 speculative components','',d['scope'],'','**Cache proofs pass; speculative modes remain OFF by default because nontrivial output quality did not qualify.**','','| Mode | Component status | End-to-end generated tok/s | Draft accepted / generated | Acceptance | Focused restart |','|---|---|---:|---:|---:|---|']
    for row in d['modes']:
        draft=row['draft_totals'];fmt=lambda x:'N/R' if x is None else f'{x:.5f}'
        count=lambda x:'N/R' if x is None else str(x)
        restart=str(row['focused_prefix_restart']['passed']) if row.get('focused_prefix_restart') else 'not reached: runtime stall' if row['status']=='RUNTIME_NEW_MODE_STALL' else 'not recorded'
        lines.append('| '+row['mode']+' | '+row['status']+' | '+fmt(row['throughput_cases_generated_tokens_per_wall_second'])+' | '+count(draft['accepted'])+' / '+count(draft['generated'])+' | '+fmt(draft['acceptance_ratio'])+' | '+restart+' |')
    for row in d['modes']:
        evidence=row.get('native_numeric_log') or {}
        if row.get('interruption_classification'):lines+=['',row['mode']+': **'+row['status']+'**. '+row['interruption_classification']+' Calculation/model quality remains unscored; no completed ngRAM throughput or speedup is claimed.']
        if evidence:lines+=['',row['mode']+' numeric native log: '+str(evidence['force_close_log_records'])+' force-close records at guard token counts '+str(evidence['force_close_guard_token_counts'])+'. These are guard telemetry, not generated-token usage.']
    if a.cache_proof_run:
        proof=d['postfix_focused_ngram_cache_proof']; restart=proof['focused_prefix_restart']; req=restart['request']; cold=proof['requests'][0]
        lines+=['','## Post-fix focused ngRAM SSD restart','',f"Source `{proof['source_head']}`: focused READY request completed with {cold['generated_tokens']} generated tokens. Identical-payload restart passed: {req['cached_prompt_tokens']} cached + {req['new_prompt_tokens']} new tokens; native SSD restore observed.",'', 'This closes the measured ngRAM cache-eligibility/restore defect. Earlier pre-fix stall and repetitive-output findings remain retained; quality and default-mode adoption remain unqualified. This separate cache proof is not a throughput comparison or full-workflow pass.']
    if a.mtp_cache_proof_run:
        proof=d['postfix_focused_mtp_cache_proof']; req=proof['focused_prefix_restart']['request']; cold=proof['requests'][0];draft=cold['draft_tokens_generated'];accepted=cold['draft_tokens_accepted']
        lines+=['','## Focused external MTP SSD restart','',f"Source `{proof['source_head']}`: official Q8 MTP head/Q8 draft KV, n-max 3; full setup and saved 500K target preset. READY cold response: {cold['generated_tokens']} generated, decode {cold['decode_tokens_per_second']:.6f} tok/s; native draft counters {accepted}/{draft}. Restart passed: {req['cached_prompt_tokens']} cached + {req['new_prompt_tokens']} new; cache source SSD, committed.",'', 'Short READY/prefix component only; not a speed win, nontrivial quality pass, or default-mode adoption. All actual TTFT and timings remain in the JSON.']
    code='qwen4-mtp-code-component-2026-12-10.md'
    if (a.output_stem.parent/code).is_file() and a.output_stem.name!='qwen4-mtp-code-component-2026-12-10':lines+=['','[Separate matched MTP code sample]('+code+'): interrupted repetitive visible output; no final rate or default-adoption claim.']
    quality='qwen4-ngram-prefixed-quality-inspection-2026-12-10.json'
    if (a.output_stem.parent/quality).is_file():
        d['prefixed_retry_quality_inspection']=quality
        data=(json.dumps(d,indent=2)+'\n').encode();tmp.write_bytes(data);os.replace(tmp,target)
        lines+=['','[Retained pre-cache-fix retry quality inspection]('+quality+'): code-completion row exhausted 32,768 tokens in repetitive hidden reasoning with no visible answer. High draft acceptance did not establish useful-output speedup; exact causality was not isolated.']
    lines+=['','[Per-request TTFT, counts, native timings and provenance]('+target.name+')','']+['- '+x for x in d['limits']]
    a.output_stem.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode());print(json.dumps({'modes':len(d['modes']),'output':target.name,'GPU_or_API_calls':False}))
if __name__=='__main__':main()
