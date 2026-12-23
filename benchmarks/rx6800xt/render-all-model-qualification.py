"""CPU-only public reporting for an actual all-model qualification aggregate.
Reads private receipts locally; publishes only whitelisted metrics, outcomes and hashes.
Never launches models, tools, servers, compilers, or historical builds.
"""
import argparse,collections,csv,datetime,hashlib,html,io,json,math,re
from pathlib import Path

def load(p):return json.loads(Path(p).read_bytes())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def numeric(v):
    if isinstance(v,dict):return {k:numeric(x) for k,x in v.items() if isinstance(x,(dict,list,int,float,bool)) or x is None}
    if isinstance(v,list):return [numeric(x) for x in v if isinstance(x,(dict,list,int,float,bool)) or x is None]
    return v if v is None or isinstance(v,(bool,int,float)) and math.isfinite(v) else None

def score(v):
    if not isinstance(v,dict):return None
    out={k:v[k] for k in ('passed','fields_passed','fields_total','applicable') if k in v and isinstance(v[k],(bool,int,float))}
    if isinstance(v.get('extra_fields'),list):out['extra_field_count']=len(v['extra_fields'])
    return out

def category(v):return v if isinstance(v,str) and re.fullmatch(r'[a-zA-Z0-9_ -]{1,80}',v) else 'unspecified'
def request_metrics(v,index,raw=None):
    out={'index':index,'raw_prompt_tokens_before_compaction':raw}
    for k in ('http_status','wall_seconds','prompt_tokens','cached_prompt_tokens','new_prompt_tokens','generated_tokens','prefill_tokens_per_second','decode_tokens_per_second','done'):
        out[k]=numeric(v.get(k))
    out.update(timing_seconds=numeric(v.get('timing_seconds',{})),usage=numeric(v.get('usage',{})),server_timings=numeric(v.get('server_timings',{})),stream_error_present=bool(v.get('stream_error')))
    out['request_sha256']=v.get('request_sha256') if re.fullmatch('[0-9a-f]{64}',str(v.get('request_sha256',''))) else None
    return out

def normalize(aggregate,inventory,historical):
    inv={x['file']:x for x in inventory['models']};hist={x['model']:x for x in historical['current_models']};rows=[]
    for name in aggregate['planned_models']:
        model=inv[name];record=aggregate.get('models',{}).get(name);old=hist.get(name,{});row={'model':name,'architecture':model.get('architecture'),'actual_tensor_type_counts':model.get('tensor_type_counts'),'preset':{k:model.get(k) for k in ('saved_context','sweep_context','allowed_context_fallbacks','ngl','kv_k','kv_v')},'historical':{k:old.get(k) for k in ('historical_match','cold_prefill_tps','cold_prefill_tps_derived','cold_decode_tps','cold_metric_source_id','same_complex_tool_compaction_baseline')},'historical_scoped_records':old.get('historical_records',[]),'status':'PENDING','category':'not recorded in aggregate','requests':[],'restart':None,'resources':{},'cold_request':None}
        if not record:rows.append(row);continue
        for k in ('passed','workload_passed','runtime_passed','tool_integrity_valid','model_quality_scored','recovered_to_correct_task','context_requested','context_actual','request_count','tool_count','harness_error_count','native_tool_error_count','transport_error_count','model_tool_syntax_error_count','qualification_completed'):
            row[k]=numeric(record.get(k))
        row['category']=category(record.get('category'));row['reports']={k:score(v) for k,v in (record.get('reports') or {}).items() if k in ('baseline','final','audit')};row['recall']=score(record.get('recall'));row['archive']={k:numeric(v) for k,v in (record.get('archive') or {}).items() if isinstance(v,(int,float,bool)) or v is None}
        row['archive']['category']=category((record.get('archive') or {}).get('category')) if (record.get('archive') or {}).get('category') else None;row['restart_status']=category(record.get('restart_status'));row['first_crossing']={k:(category(v) if k=='reason' else numeric(v)) for k,v in (record.get('first_crossing') or {}).items() if k in ('request','raw_tokens','reason','threshold85','output_reserve_trigger')}
        row['effective_request_settings']={k:numeric(v) if not isinstance(v,str) else v for k,v in (record.get('effective_request_settings') or {}).items() if k in ('temperature','top_k','top_p','min_p','repeat_penalty','presence_penalty','frequency_penalty','max_tokens','reasoning_effort','thinking')}
        private=record.get('private_result_file');attempt={};rawcounts={}
        if private and Path(private).is_file():
            row['model_directory_id']=Path(private).parent.name;receipt=load(private);attempt=(receipt.get('attempts') or [{}])[-1];ap=Path(attempt.get('attempt_directory',''))
            for p in (ap/'workflow').glob('request-*-raw-count.json'):
                try:rawcounts[int(p.name.split('-')[1])]=load(p).get('input_tokens')
                except (ValueError,OSError,json.JSONDecodeError):pass
            rp=ap/'resources.jsonl'
            if rp.is_file():
                samples=[]
                for line in rp.read_text().splitlines():
                    try:samples.append(json.loads(line))
                    except json.JSONDecodeError:pass
                if samples:row['resources']={'samples':len(samples),'peak_resident_bytes':max(x.get('rss',0) for x in samples),'minimum_system_available_bytes':min(x.get('system_available',float('inf')) for x in samples),'peak_private_commit_bytes':max(x.get('private_commit') or 0 for x in samples),'guard_stops':sum(bool(x.get('reason')) for x in samples),'private_commit_includes_gpu_backing_store':True}
            bp=ap/'binary-provenance.json'
            if bp.is_file():row['runtime_files']=[{'name':Path(x['file']).name,'bytes':x['bytes'],'sha256':x['sha256']} for x in load(bp).get('files',[])]
            row['receipt_sha256']=digest(private)
            row['post_crossing_tool_calls']=attempt.get('post_crossing_tool_calls');row['input_unchanged']=attempt.get('input_unchanged');row['updated_csv_exact']=attempt.get('updated_csv_exact')
        row['requests']=[request_metrics(r,i,rawcounts.get(i)) for i,r in enumerate(record.get('per_request_metrics') or [],1)]
        crossing=row['first_crossing'].get('request')
        if isinstance(crossing,int) and 0<crossing<=len(row['requests']):row['compaction_before_after']={'request':crossing,'raw_before_tokens':row['first_crossing'].get('raw_tokens'),'projected_after_tokens':row['requests'][crossing-1].get('prompt_tokens'),'trigger':row['first_crossing'].get('reason')}
        first=row['requests'][0] if row['requests'] else None;cold=first if first and first['http_status']==200 and first['done'] and not first['stream_error_present'] and first['cached_prompt_tokens']==0 else None
        if cold:row['cold_request']={k:cold[k] for k in ('index','prompt_tokens','cached_prompt_tokens','new_prompt_tokens','generated_tokens','prefill_tokens_per_second','decode_tokens_per_second','timing_seconds')}
        restart=record.get('restart')
        if isinstance(restart,dict):row['restart']={'passed':restart.get('passed'),'category':category(restart.get('category')),'cache':{k:numeric(v) for k,v in (restart.get('cache') or {}).items() if isinstance(v,(bool,int,float)) or v is None},'recall':score(restart.get('recall')),'archive':{k:numeric(v) for k,v in (restart.get('archive') or {}).items() if isinstance(v,(bool,int,float)) or v is None},'request':request_metrics(restart.get('metrics') or {},1)}
        if row['restart'] and row['restart']['category']=='skipped_owner_already_verified':row['restart'].update(passed=None,scope='SKIP: previously verified under owner waiver; no new SSD/restart pass claim')
        if row['restart'] and row['restart']['category']=='pass_cache_probe_cancelled':row['restart'].update(cache_probe_passed=True,full_generation_completed=False,recall_completion_claimed=False,scope='SSD reuse/first-output/archive partial-cancel proof only; no completed generation or recall claim')
        if row.get('passed') and all(row.get(k) is True for k in ('workload_passed','runtime_passed','tool_integrity_valid')) and row['restart'] and (row['restart']['passed'] is True or row['restart']['category']=='skipped_owner_already_verified'):
            row['status']='PASS_WITH_RECOVERY' if row.get('recovered_to_correct_task') else 'PASS'
        elif row.get('model_quality_scored') and row.get('workload_passed') is False and row.get('tool_integrity_valid') is True:row['status']='FAIL_WORKLOAD'
        elif row.get('workload_passed') is True and row.get('runtime_passed') is True and row.get('tool_integrity_valid') is True and row['restart'] is None:row['status']='PENDING_RESTART'
        else:row['status']='UNSCORED_INFRASTRUCTURE'
        rows.append(row)
    counts=dict(collections.Counter(x['status'] for x in rows));finished=bool(aggregate.get('finished_utc')) and all(x['model'] in aggregate.get('models',{}) for x in rows)
    return {'schema':1,'status':'SWEEP_FINISHED' if finished else 'DRAFT_IN_PROGRESS_NOT_COMPLETE','run_id':aggregate.get('run_id'),'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'started_utc':aggregate.get('started_utc'),'finished_utc':aggregate.get('finished_utc'),'planned_models':len(rows),'recorded_models':len(aggregate.get('models',{})),'status_counts':counts,'configuration_scope':'Corrected release-presets sweep only: top-k20/min-p0/temp0.4/output32768, saved contexts/ngl, q8_0 K/V; Qwen4 accepted low thinking. Actual per-model readback is retained where present.','historical_comparison_scope':'Published historical observations, exact filename/quant only; no old build rerun, no matched-toolchain A/B or causal speedup claim. Contexts/offload/cache/workloads differ.','excluded_prior_attempts':'newbuild-20261210 and Qwen4 workload-run01/run02 are prior component/diagnostic receipts; their complex scores are excluded from this corrected release-presets sweep.','models':rows,'limits':['PENDING is not a model failure. Infrastructure/tool/harness failures remain unscored model quality unless the independent workload score was valid.','Workload, runtime compaction/archive, tool integrity and restart are separate fields. Recovered model syntax can pass when final task and integrity pass.','Cold throughput requires canonical first payload completed HTTP200 with zero cached prompt tokens; later zero-cache misses are not substituted. Absent values stay null.','Old direct-inference rates with unverified coldness and cached follow-ups are not substituted into the cold comparison.','Historical NVFP4 cold prefill marked derived is new_tokens / reported prompt time; it is not a kernel-only measurement.','Per-request streaming timings and tokens are in the machine JSON; private prompt/tool bodies, fixture answers, user paths and credentials are excluded.']}

def enrich_partial(data,path):
    if not path.is_file():return
    review=load(path);by={m['model']:m for m in review.get('models',[])};data['independent_written_report_scores']=review
    for row in data['models']:
        item=by.get(row['model'])
        if not item:continue
        row['written_report_scores_offline']=item['scores'];row['independent_runtime_components']=item['independent_runtime_components'];row['workflow_tool_round_cap_reached']=item['workflow_tool_round_cap_reached']
        if item['workflow_tool_round_cap_reached']:
            row['status']='FAIL_TOOL_LOOP';row['observed_workflow_completion']=False
            row['runtime_gate_interpretation']='workflow aggregate incomplete at tool round cap; independent restart/archive/cache proof is separate'
    data['status_counts']=dict(collections.Counter(x['status'] for x in data['models']))

def enrich_causality(data):
    reviews={x['model_directory_id']:x for x in (data.get('error_causality_review') or {}).get('models',[])}
    for row in data['models']:
        review=reviews.get(row.get('model_directory_id'))
        if not review:continue
        counts=review.get('counts',{});row['reviewed_error_cause_counts']=counts
        if counts.get('reviewed_model_tool_output_json',0)>0 and not row['status'].startswith('PASS'):
            row['status']='FAIL_MODEL_TOOL_OUTPUT';row['reviewed_cause_label']='model-generated malformed tool JSON';row['posthoc_interpretation']='Observed malformed model tool arguments; frozen harness label is retained in raw category, not interpreted as a framework malfunction.'
        elif row['status']=='FAIL_TOOL_LOOP' and counts.get('reviewed_model_tool_input',0)>0:
            row['reviewed_cause_label']='tool loop / reviewed model commands'
    data['status_counts']=dict(collections.Counter(x['status'] for x in data['models']))

def render(data,stem,fontdir):
    from PIL import Image,ImageDraw,ImageFont
    C={'bg':'#101217','panel':'#191d24','fg':'#f3f1ef','muted':'#aeb4bf','grid':'#343a45','red':'#e26761','orange':'#efac78','green':'#91c7a4'};W=3200;RH=91;H=720+RH*len(data['models']);im=Image.new('RGB',(W,H),C['bg']);draw=ImageDraw.Draw(im);svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="{C["bg"]}"/>'];F=Path(fontdir)
    def text(x,y,s,n=23,col='fg',bold=False):
        f=ImageFont.truetype(str(F/('segoeuib.ttf' if bold else 'segoeui.ttf')),n);fill=C.get(col,col);draw.text((x,y),s,font=f,fill=fill);svg.append(f'<text x="{x}" y="{y+n}" fill="{fill}" font-size="{n}" font-family="Segoe UI,Arial,sans-serif" font-weight="{700 if bold else 400}">{html.escape(s)}</text>')
    def rect(x,y,w,h,col):draw.rounded_rectangle((x,y,x+w,y+h),radius=4,fill=C[col]);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{C[col]}"/>')
    text(55,29,'ALL DOWNLOADED MAIN MODELS  /  NEW-BUILD QUALIFICATION',46,bold=True);text(55,96,data['status'].replace('_',' ')+'  |  '+str(data['recorded_models'])+' / '+str(data['planned_models'])+' recorded in corrected aggregate',32,'orange',True)
    text(55,154,'No ROCm 7.x reruns. Historical cold observations are exact-file matches with different contexts/settings; no A/B speedup attribution.',26,'muted')
    text(55,200,'New = red/orange; historical = gray. n/r means not recorded. W/R/T/S = workload / runtime / tool integrity / restart; C = component/cache-probe proof only; SKIP = previously verified, not a new pass.',26,'muted');text(55,245,'Counts: '+', '.join(k.replace('_',' ')+' '+str(v) for k,v in data['status_counts'].items()),25)
    text(55,320,'Exact downloaded model filename',25,'muted');text(1160,320,'Outcome / cause',25,'muted');text(1640,320,'COLD PREFILL  tokens/s',25,'muted');text(2200,320,'COLD DECODE  tokens/s',25,'muted');text(2775,320,'W / R / T / S',25,'muted')
    pref=[];dec=[]
    for r in data['models']:
        cold=r.get('cold_request') or {};h=r['historical'];pref += [cold.get('prefill_tokens_per_second') or 0,h.get('cold_prefill_tps') or h.get('cold_prefill_tps_derived') or 0];dec += [cold.get('decode_tokens_per_second') or 0,h.get('cold_decode_tps') or 0]
    scales=[max(pref+[1])*1.05,max(dec+[1])*1.05]
    for i,r in enumerate(data['models']):
        y=370+i*RH;rect(40,y,3110,RH-8,'panel');text(55,y+8,r['model'],23,bold=True);partial=r.get('written_report_scores_offline',{});part=' | '+ ' '.join(k[0].upper()+':'+('not written' if not v.get('written') else str(v.get('fields_passed'))+'/'+str(v['required_fields'])) for k,v in partial.items()) if partial else '';text(55,y+45,str(r.get('architecture'))+' | ctx '+str(r.get('context_requested') or r['preset'].get('sweep_context'))+'/'+str(r.get('context_actual') or 'n/r')+part,20,'muted')
        col='green' if r['status'].startswith('PASS') and r['status']!='PENDING_RESTART' else 'red' if r['status'].startswith('FAIL') else 'orange' if r['status']=='UNSCORED_INFRASTRUCTURE' else 'muted';text(1160,y+6,r['status'].replace('_',' '),21,col,True);text(1160,y+43,r.get('reviewed_cause_label',r['category'])[:37],19,'muted')
        cold=r.get('cold_request') or {};hist=r['historical']
        for x,key,hkey,scale,color in [(1640,'prefill_tokens_per_second','cold_prefill_tps',scales[0],'red'),(2200,'decode_tokens_per_second','cold_decode_tps',scales[1],'orange')]:
            n=cold.get(key);o=hist.get(hkey);derived=False
            if hkey=='cold_prefill_tps' and o is None:o=hist.get('cold_prefill_tps_derived');derived=o is not None
            text(x,y+3,'new '+('n/r' if n is None else f'{n:.3f}')+'  |  old '+('n/r' if o is None else f'{o:.3f}'+('*' if derived else '')),21)
            rect(x,y+34,465,14,'grid');rect(x,y+57,465,9,'grid')
            if n is not None:rect(x,y+34,max(1,465*n/scale),14,color)
            if o is not None:rect(x,y+57,max(1,465*o/scale),9,'muted')
        mark=lambda v:'P' if v is True else 'F' if v is False else '-';component=r.get('independent_runtime_components',{});rm='C' if r.get('workflow_tool_round_cap_reached') and component.get('ssd_restore_passed') and (component.get('archive_after_restart') or {}).get('passed') else mark(r.get('runtime_passed'));text(2775,y+16,mark(r.get('workload_passed'))+' / '+rm+' / '+mark(r.get('tool_integrity_valid'))+' / '+('SKIP' if (r.get('restart') or {}).get('category')=='skipped_owner_already_verified' else 'C' if (r.get('restart') or {}).get('category')=='pass_cache_probe_cancelled' else mark((r.get('restart') or {}).get('passed'))),27,col,True)
    yy=390+RH*len(data['models']);text(55,yy,'* Historical derived prefill = new tokens / published prompt seconds. Gray bars do not establish a controlled speedup comparison.',25,'muted');text(55,yy+47,'All existing downloaded weight formats are permitted; q8_0 K/V remains mandatory. Projectors, adapters and PLE sidecars are not main-model rows.',24,'muted');text(55,yy+94,'Original private receipts retained. Per-request TTFT channels, raw/projected/cache/new/generated counts, resources and component results: linked JSON.',24,'muted');text(55,yy+141,'In-progress or infrastructure-affected rows do not count as completed model-quality failures. See report for exact status and limits.',24,'muted')
    svg.append('</svg>');im.save(stem.with_suffix('.png'));stem.with_suffix('.svg').write_bytes(('\n'.join(svg)+'\n').encode())
    def fmt(v):return 'not recorded' if v is None else f'{v:.3f}'
    lines=['# All-model qualification â€” corrected release-presets sweep','', '**'+data['status'].replace('_',' ')+'**. '+str(data['recorded_models'])+' of '+str(data['planned_models'])+' model records are present. A finished sweep does not mean every model passed.','',f'![Model outcomes and cold rates]({stem.name}.png)','',f'[SVG]({stem.name}.svg) Â· [All request timings and sanitized data]({stem.name}.json) Â· [Historical metrics index](historical-metrics-index.json)','',data['configuration_scope'],'',data['historical_comparison_scope'],'', '## Current outcomes and cold observations','', '| Exact model filename | Status / cause | Context requested / actual | W / R / T / restart | New cold prefill / decode t/s | Historical cold prefill / decode t/s |','|---|---|---|---|---|---|']
    for r in data['models']:
        cold=r.get('cold_request') or {};h=r['historical'];hp=h.get('cold_prefill_tps');hs=fmt(hp) if hp is not None else fmt(h.get('cold_prefill_tps_derived'))+(' (derived)' if h.get('cold_prefill_tps_derived') is not None else '');status=lambda v:'pass' if v is True else 'fail' if v is False else 'pending';lines.append('| '+r['model']+' | '+r['status']+' / '+r.get('reviewed_cause_label',r['category'])+' | '+str(r.get('context_requested') or r['preset'].get('sweep_context'))+' / '+str(r.get('context_actual') or 'not recorded')+' | '+' / '.join(status(r.get(k)) for k in ('workload_passed','runtime_passed','tool_integrity_valid'))+' / '+('SKIP previously verified' if (r.get('restart') or {}).get('category')=='skipped_owner_already_verified' else 'cache probe pass; cancelled generation' if (r.get('restart') or {}).get('category')=='pass_cache_probe_cancelled' else status((r.get('restart') or {}).get('passed')))+' | '+fmt(cold.get('prefill_tokens_per_second'))+' / '+fmt(cold.get('decode_tokens_per_second'))+' | '+hs+' / '+fmt(h.get('cold_decode_tps'))+' |')
    lines+=['','## Other exact-file historical observations','','These are not silently substituted into the cold bars. Direct inference rows do not establish zero-cache coldness; cached request2 rates remain cached.','', '| Exact historical filename | Historical record class | Context | K/V | Published non-cold prefill / decode t/s | Workload outcome |','|---|---|---:|---|---|---|']
    for row in data['models']:
        for h in row.get('historical_scoped_records',[]):
            if h.get('reported_inference_prefill_tps') is None and h.get('request2_decode_tps') is None:continue
            lines.append('| '+row['model']+' | '+h['record_class']+' | '+str(h.get('context') or 'not recorded')+' | '+str(h.get('kv'))+' | '+fmt(h.get('reported_inference_prefill_tps'))+' / '+fmt(h.get('reported_inference_decode_tps',h.get('request2_decode_tps')))+' | '+str(h.get('workload_status'))+' |')
    if data.get('owner_verification_waiver'):
        waiver=data['owner_verification_waiver'];lines+=['','## Owner-adjusted verification scope','',waiver['scope'],'','Skipped checks retain `passed: null` and category `skipped_owner_already_verified`. SKIP is neutral: neither a new pass nor a failure. A workload can pass with the repeated archive/restart checks waived when its actual main-loop compaction and tool-integrity requirements pass. The four previously measured proofs remain separate historical components.','']
        if waiver.get('direct_owner_quote'):lines+=['Owner wording: '+waiver['direct_owner_quote'],'']
        else:lines+=['Exact root relay (not represented as a direct user quotation): `'+waiver['root_relay_exact']+'`','']
    if data.get('independent_written_report_scores'):
        lines+=['','## Independently scored written artifacts','','Only reports actually written before termination are scored offline. Missing reports are not an arithmetic-error claim. Frozen aggregate classifications stay available in JSON; the observed tool-round cutoff is separately labeled FAIL_TOOL_LOOP. R=C in the chart means archive/SSD component proof passed after restart while the workflow runtime gate remained incomplete.','', '| Model | Baseline | Final | Audit | Independent restart / SSD / archive |','|---|---|---|---|---|']
        for row in data['models']:
            scores=row.get('written_report_scores_offline')
            if not scores:continue
            label=lambda v:'not written' if not v.get('written') else str(v.get('fields_passed'))+'/'+str(v['required_fields'])+'; '+v['status']
            co=row.get('independent_runtime_components',{});lines.append('| '+row['model']+' | '+' | '.join(label(scores[k]) for k in ['baseline','final','audit'])+' | '+str(co.get('restart_passed'))+' / '+str(co.get('ssd_restore_passed'))+' / '+str((co.get('archive_after_restart') or {}).get('passed'))+' |')
            if scores['baseline'].get('written') and scores['baseline'].get('baseline_numeric_fields_present') is False:lines+=['',row['model']+': baseline numeric fields are absent; its zero strict-schema score does not establish wrong baseline arithmetic.']
            for key,v in scores.items():
                if v.get('mismatched_present_fields'):lines+=['',row['model']+' '+key+': mismatched present fields '+', '.join(v['mismatched_present_fields'])+'. Required missing-field count '+str(v.get('missing_field_count'))+'.']
    if data.get('actual_sampler_readback',{}).get('models'):
        lines+=['','## Actual owned-server sampler snapshots','','Each snapshot is one read-only /slots response after PID, creation time, executable and listening-port ownership checks. API fields absent from a snapshot remain unverified. These snapshots do not change running settings.','', '| Model | Processing observed | Top-k | Min-p | Temperature | Output cap |','|---|---|---|---|---|---|']
        for model,snapshot in data['actual_sampler_readback']['models'].items():
            checks=snapshot['sampler_checks'];label=lambda key:('not exposed' if not checks[key]['observed_values'] else str(checks[key]['observed_values'])+' / '+('matches' if checks[key]['matches_required'] else 'MISMATCH'));lines.append('| '+model+' | '+str(snapshot['slot_processing_states'])+' | '+' | '.join(label(key) for key in ['top_k','min_p','temperature','max_output_tokens'])+' |')
    if data.get('error_causality_review'):
        lines+=['','## Independent tool-error causality review','','Frozen runner categories and integrity booleans are retained. A tool_affected or harness_affected category alone is not proof of a defective provider/framework. Malformed actual model arguments are reviewed as model output. The independent counts below distinguish reviewed model tool inputs; they do not silently rescore the frozen runner.','']
        for item in data['error_causality_review'].get('models',[]):lines.append('- '+item['model_directory_id']+': '+str(item.get('counts',{}))+'; qualification finalized: '+str(item.get('qualification_finalized')))
    lines+=['','## Component and timing interpretation','', '- **Workload** scores the baseline/final/audit reports, updated CSV, readback and recall. **Runtime** scores actual tool-loop threshold crossing, post-compaction tools, full archive/projection integrity and unchanged inputs. **Tool integrity** separates harness/provider failures from recoverable model command mistakes. **Restart** separately verifies a new worker and SSD reuse. Cancelled cache probes are marked C: first-output/partial archive proof only, not a completed generation or recall pass; full replay receipts retain their applicable checks.','- Every saved streaming channel is retained in JSON: first SSE, first model delta/text, first reasoning, first visible text and first tool. Missing channels stay null. Request wall time and prefill time are not TTFT substitutes.','- Raw transcript input tokens, projected prompt usage and cache/new/generated tokens are separate fields. Cached-token sums are not unique-token counts.','- Host resident RAM, available system RAM and private commit are separate. Commit can include GPU backing store and is not resident RAM.','', '## Limits','']+['- '+v for v in data['limits']]+['','Excluded earlier diagnostics: '+data['excluded_prior_attempts'],'','Only public-safe counts, hashes, model basenames and reviewed outcome categories are published; private persona, tool bodies, fixture answers, local paths and credentials remain excluded.']
    stem.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--aggregate',type=Path,required=True);ap.add_argument('--inventory',type=Path,required=True);ap.add_argument('--historical-index',type=Path,required=True);ap.add_argument('--output-stem',type=Path,required=True);ap.add_argument('--font-dir',default='C:/Windows/Fonts');a=ap.parse_args();d=normalize(load(a.aggregate),load(a.inventory),load(a.historical_index));enrich_partial(d,a.aggregate.parent/'offline-written-report-scores.public.json');review=a.aggregate.parent/'error-causality-public-safe.json';d['error_causality_review']=load(review) if review.is_file() else None;enrich_causality(d);sampler=a.aggregate.parent/'sampler-readback.public-safe.json';d['actual_sampler_readback']=load(sampler) if sampler.is_file() else {'models':{}};waiver=a.output_stem.parent/'archive-restart-owner-waiver.json';d['owner_verification_waiver']=load(waiver) if waiver.is_file() else None;d['aggregate_sha256']=digest(a.aggregate);d['inventory_sha256']=digest(a.inventory);a.output_stem.with_suffix('.json').write_bytes((json.dumps(d,indent=2)+'\n').encode());render(d,a.output_stem,a.font_dir);print(json.dumps({'status':d['status'],'recorded':d['recorded_models'],'planned':d['planned_models'],'counts':d['status_counts']}))
if __name__=='__main__':main()
