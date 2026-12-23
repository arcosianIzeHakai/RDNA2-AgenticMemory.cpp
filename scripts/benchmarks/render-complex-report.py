#!/usr/bin/env python3
"""Render only whitelisted metrics from a private complex-workload receipt.

No request, response, expected answer, tool arguments, schema or trace is exported.
Pillow is needed only to create the supplementary PNG, not for native inference.
"""
import argparse,csv,datetime,html,json,os,re
from pathlib import Path

LABELS={
 'Huihui-Qwythos-9B-Claude-Mythos-5-1M-abliterated-Q4_K.gguf':'Huihui Qwythos',
 'PINQWEN-3.5-9B-1M-BF16.i1-Q4_K_S.gguf':'PINQWEN',
 'Qwen2.5-7B-Instruct-1M-Q4_K_S.gguf':'Qwen2.5 Instruct',
 'Qwythos-9B-Claude-Mythos-5-1M-Q4_K_M.gguf':'Qwythos standard',
 'Qwythos-9B-Claude-Mythos-5-1M-heretic-abliterated.i1-Q4_K_S.gguf':'Qwythos Heretic',
 'glm-4-9b-chat-1m.i1-Q4_K_S.gguf':'GLM Q4_K_S'}
METRICS=['requests','cached_tokens_sum_across_requests','new_tokens_sum','generated_tokens_sum','prefill_t_s','decode_t_s','wall_seconds']
RESOURCES=['CPU_peak_percent','CPU_mean_percent','peak_owned_system_RAM_GB','minimum_free_system_RAM_GB','observed_peak_dedicated_VRAM_GB','VRAM_samples']
LATENCY_FIELDS=['http_open_seconds','http_to_first_sse_event_seconds','http_to_first_generated_delta_seconds','http_to_first_reasoning_seconds','http_to_first_visible_text_seconds','http_to_first_tool_call_seconds','selection_to_first_generated_delta_seconds','request_wall_seconds']
def numeric(value):return isinstance(value,(int,float)) and not isinstance(value,bool)
def fixed(value,digits=2,suffix=''):
 return f'{value:.{digits}f}{suffix}' if numeric(value) else 'Not measured'
def count(value):return f'{int(value):,}' if numeric(value) else '—'
def select(value,keys):return {key:value[key] for key in keys if numeric(value.get(key))}
def derived_metrics(turns):
 result={'requests':len(turns)}
 for field,values in [
  ('cached_tokens_sum_across_requests',[(t.get('usage',{}).get('prompt_tokens_details') or {}).get('cached_tokens') for t in turns]),
  ('new_tokens_sum',[(t.get('timings') or {}).get('prompt_n') for t in turns]),
  ('generated_tokens_sum',[(t.get('usage') or {}).get('completion_tokens') for t in turns]),
  ('wall_seconds',[t.get('wall_seconds') for t in turns])]:
  if values and all(numeric(v) for v in values):result[field]=sum(values)
 for field,rate_key,time_key in [('prefill_t_s','prompt_per_second','prompt_ms'),('decode_t_s','predicted_per_second','predicted_ms')]:
  observations=[((t.get('timings') or {}).get(rate_key),(t.get('timings') or {}).get(time_key)) for t in turns]
  observations=[(rate,ms) for rate,ms in observations if numeric(rate) and numeric(ms) and ms>0]
  if observations:result[field]=sum(rate*ms for rate,ms in observations)/sum(ms for _,ms in observations)
 return result
def sanitize(source):
 out={'schema':1,'workload':'complex multi-prompt native tool workload','context_requested':750000,'CPU_threads':8,
      'memory_unit':'decimal GB','speed_unit':'tokens per second','cached_token_accounting':'sum across requests; repeated prefixes counted again',
      'prefill_timer_includes_synchronous_snapshot_IO':True,'cases':[]}
 for case in source.get('cases',[]):
  mid=case.get('model');
  if mid not in LABELS:raise ValueError('Receipt contains an unknown model ID; explicit export review required')
  clean={'model_id':mid,'label':LABELS[mid],'K':case.get('K'),'V':case.get('V'),'passed':case.get('passed') is True,'model_prepare_load_seconds':None,'case_resources':select(case.get('resources') or {},RESOURCES),'prompts':[]}
  for prompt in case.get('prompts',[]):
   accuracy=prompt.get('accuracy') or {};tools=prompt.get('tool_calls') or []
   item={'prompt_index':prompt.get('user_prompt_index'),'passed':prompt.get('passed') is True,
         'metrics':select(prompt.get('metrics') or {},METRICS),'resources':select(prompt.get('resources') or {},RESOURCES),
         'accuracy':select(accuracy,['correct_fields','total_fields']),'tool_call_attempts':len(tools),
         'distinct_MCP_services':len({str(tool.get('server')) for tool in tools if tool.get('server')}),'requests':[]}
   derived=derived_metrics(prompt.get('turns') or [])
   missing=[k for k in METRICS if k not in item['metrics'] and k in derived]
   item['metrics'].update({k:derived[k] for k in missing})
   if missing:item['derived_metric_fields']=missing;item['derived_metrics_scope']='recorded completed requests only; not proof the prompt completed'
   for index,turn in enumerate(prompt.get('turns') or []):
    usage=turn.get('usage') or {};timing=turn.get('timings') or {}
    request={'request_index':index+1,**select({'prompt_tokens':usage.get('prompt_tokens'),'cached_tokens':(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),'new_tokens':timing.get('prompt_n'),'generated_tokens':usage.get('completion_tokens'),'prefill_t_s':timing.get('prompt_per_second'),'decode_t_s':timing.get('predicted_per_second'),'wall_seconds':turn.get('wall_seconds')},['prompt_tokens','cached_tokens','new_tokens','generated_tokens','prefill_t_s','decode_t_s','wall_seconds'])}
    if timing.get('cache_source') in {'ssd','live','none','ram','checkpoint'}:request['cache_source']=timing['cache_source']
    item['requests'].append(request)
   item['client_latency_measured']=False
   item['client_latency']={key:None for key in LATENCY_FIELDS}
   for request in item['requests']:
    request['client_latency_measured']=False;request['client_latency']={key:None for key in LATENCY_FIELDS}
   clean['prompts'].append(item)
  out['cases'].append(clean)
 out['all_six_passed']=len(out['cases'])==6 and all(case['passed'] and len(case['prompts'])==3 and all(p['passed'] for p in case['prompts']) for case in out['cases'])
 out['attempts_finished']=len(source.get('cases',[]))==6 and all(case.get('finished_utc') for case in source['cases'])
 out['qualified_models']=sum(case['passed'] for case in out['cases'])
 for case in out['cases']:case['unreached_prompt_indices']=[n for n in [1,2,3] if n not in {p['prompt_index'] for p in case['prompts']}]
 return out
def latency_data(source):
 rows=[]
 for case in source.get('cases',[]):
  mid=case.get('model')
  if mid not in LABELS:raise ValueError('Unknown latency-probe model requires export review')
  request=case.get('request') or {};latency=request.get('client_latency') or {};u=request.get('usage') or {};t=request.get('timings') or {}
  resources={'peak_owned_system_RAM_GB':case.get('peak_owned_RAM_GB'),'minimum_free_system_RAM_GB':case.get('minimum_free_RAM_GB')}
  csv_path=case.get('resource_CSV')
  if csv_path and case.get('started_utc') and case.get('finished_utc'):
   try:
    def dt(v):return datetime.datetime.fromisoformat(v.replace('Z','+00:00'))
    begin,end=dt(case['started_utc']),dt(case['finished_utc']);samples=[]
    with Path(csv_path).open(encoding='utf-8-sig',newline='') as stream:
     for row in csv.DictReader(stream):
      try:
       if begin<=dt(row['Time'])<=end:samples.append(float(row['MstyCpuPercent']))
      except (ValueError,KeyError,TypeError):pass
    if samples:resources.update(CPU_peak_percent=max(samples),CPU_mean_percent=sum(samples)/len(samples),CPU_samples=len(samples))
   except OSError:pass
  rows.append({'model_id':mid,'label':LABELS[mid],'probe_completed':case.get('completed') is True,'prior_attempt_preserved':bool(case.get('prior_attempt')),'model_prepare_load_seconds':case.get('model_prepare_load_seconds'),'resources':{k:v for k,v in resources.items() if numeric(v)},'wall_seconds':request.get('wall_seconds'),
   'client_latency':{key:latency[key] if numeric(latency.get(key)) else None for key in LATENCY_FIELDS},
   'cached_tokens':(u.get('prompt_tokens_details') or {}).get('cached_tokens'),'new_tokens':t.get('prompt_n'),
   'generated_tokens':u.get('completion_tokens'),'prefill_t_s':t.get('prompt_per_second'),'decode_t_s':t.get('predicted_per_second'),'cache_source':t.get('cache_source')})
 return {'scope':'supplementary single-request cached probes; no tool execution or complex-workload requalification','native_prepare_clock_is_not_UI_click':True,'missing_probe_event_means_not_observed':True,'rows':rows}
def latency_markdown(data):
 source=data.get('TTFT_probes')
 intro='''\n### Client TTFT and stream latency\n\n**Historical initial-build, setup/rolling smoke, complex-workload and cached/cold-control client TTFT was not measured.** Their streams lack client arrival timestamps. All such TTFT entries are N/A; engine prompt time and request wall time minus decode are not TTFT estimates.\n\n'''
 if not source:return intro+'Supplementary timestamped latency probes are pending; no latency values are invented.\n'
 lines=[intro,'The following are **separate small cached probes**, not new complex workload passes. HTTP clocks start immediately before the request; native prepare/load is reported separately. The prepare-to-delta clock starts at native preparation, not an observed UI click. A dash means that output channel was not observed in the probe, not zero delay. First-generated excludes empty role and host-generated tool-ID-only events. Tool announcement includes the API announcement, possibly an ID-only event, and is not necessarily a generated model token. HTTP open marks completed response-header parsing, not a token.','',
 '| Model | HTTP headers / open | First SSE event | First generated delta | First reasoning | First visible text | First tool announcement | Native model ready | Native prepare → first generated |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 def value(v):return fixed(v,3,' s') if numeric(v) else '—'
 for row in source['rows']:
  t=row['client_latency'];values=[t.get(k) for k in LATENCY_FIELDS[:6]]+[row.get('model_prepare_load_seconds'),t.get('selection_to_first_generated_delta_seconds')]
  lines.append('| '+row['label']+' | '+' | '.join(value(v) for v in values)+' |')
 incomplete=[row['label'] for row in source['rows'] if not row.get('probe_completed')]
 if incomplete:lines+=['','Incomplete probes: **'+', '.join(incomplete)+'**. Missing observations are not successful zero-latency results.']
 retries=[row['label'] for row in source['rows'] if row.get('prior_attempt_preserved')]
 if retries:lines+=['','Retried probe: **'+', '.join(retries)+'**. The earlier model-preparation HTTP 400 attempt is retained in the local evidence; this table reports the successful retry rather than inventing latency for the failed preparation.']
 lines+=['','Probe token accounting (kept separate from older requests):','',
  '| Model | Cache source | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Wall time | Client TTFT |',
  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for row in source['rows']:lines.append(f"| {row['label']} | {row.get('cache_source','Not recorded')} | {count(row.get('cached_tokens'))} | {count(row.get('new_tokens'))} | {fixed(row.get('prefill_t_s'),2,' t/s')} | {count(row.get('generated_tokens'))} | {fixed(row.get('decode_t_s'),2,' t/s')} | {fixed(row.get('wall_seconds'),3,' s')} | {value(row['client_latency'].get('http_to_first_generated_delta_seconds'))} |")
 lines+=['','Separate probe-window resources (includes native preparation where observed):','',
  '| Model | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum |',
  '|---|---:|---:|---:|---:|---:|']
 for row in source['rows']:
  v=row.get('resources') or {};lines.append(f"| {row['label']} | {fixed(v.get('CPU_peak_percent'),2,'%')} | {fixed(v.get('CPU_mean_percent'),2,'%')} | {fixed(v.get('peak_owned_system_RAM_GB'),3,' GB')} | {fixed(v.get('minimum_free_system_RAM_GB'),3,' GB')} |")
 return '\n'.join(lines)+'\n'
def apply_audit(data,audit):
 by_id={c['model']:c for c in audit.get('cases',[])}
 for case in data['cases']:
  original=by_id.get(case['model_id'],{})
  for prompt in case['prompts']:
   evidence=next((x for x in original.get('prompts',[]) if x.get('user_prompt_index')==prompt['prompt_index']),{})
   if 'final_answer_available' in evidence:prompt['final_answer_available']=evidence['final_answer_available'] is True
   if 'format_adherence' in evidence:prompt['format_adherence']=evidence['format_adherence'] is True
   if evidence.get('accuracy'):prompt['accuracy']=select(evidence['accuracy'],['correct_fields','total_fields'])
   if evidence.get('saved_report_accuracy'):prompt['saved_report_accuracy']=select(evidence['saved_report_accuracy'],['correct_fields','total_fields'])
   if evidence.get('final_answer_available') is False:prompt['failure_category']='request loop limit; no final answer'
   elif evidence.get('accuracy',{}).get('correct_fields')==0:prompt['failure_category']='required structured final answer absent'
   elif evidence.get('format_adherence') is False:prompt['failure_category']='format adherence and strict structured-result accuracy failed'
 data['accuracy_method']='Offline scoring of preserved replies; exact schema/key/type/value checks, not a pure arithmetic score. No answers repaired.'
def accuracy(prompt):
 a=prompt['accuracy'];return count(a.get('correct_fields'))+'/'+count(a.get('total_fields'))
def control_data(source):
 rows=[]
 for request in source.get('requests',[]):
  u=request.get('usage') or {};t=request.get('timings') or {}
  rows.append({'cache_prompt':request.get('cache_prompt') is True,'cache_source':t.get('cache_source'),'prompt_tokens':u.get('prompt_tokens'),'cached_tokens':(u.get('prompt_tokens_details') or {}).get('cached_tokens'),'new_tokens':t.get('prompt_n'),'prefill_t_s':t.get('prompt_per_second'),'generated_tokens':u.get('completion_tokens'),'decode_t_s':t.get('predicted_per_second'),'wall_seconds':request.get('wall_seconds'),'peak_owned_system_RAM_GB':request.get('peak_owned_RAM_GB'),'minimum_free_system_RAM_GB':request.get('minimum_free_RAM_GB')})
 return {'model_id':source.get('model'),'temperature':source.get('temperature'),'tools_executed':source.get('tools_executed'),'exact_generated_output_equal_excluding_tool_ids':source.get('exact_generated_output_equal_excluding_tool_ids'),'quality_assessed':False,'rows':rows}
def control_markdown(data):
 source=data.get('cache_control')
 if not source:return ''
 lines=['','### PINQWEN cached versus cold diagnostic','',
  'Two fresh-worker requests replayed the same saved input at temperature 0; only the cache flag changed. No tools were executed or generated calls followed, and response quality was not assessed.','',
  '| Mode | Input tokens | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Request wall time | Client TTFT |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---|']
 for row in source['rows']:
  lines.append(f"| {'SSD cache' if row['cache_prompt'] else 'Cache disabled'} | {count(row.get('prompt_tokens'))} | {count(row.get('cached_tokens'))} | {count(row.get('new_tokens'))} | {fixed(row.get('prefill_t_s'),2,' t/s')} | {count(row.get('generated_tokens'))} | {fixed(row.get('decode_t_s'),2,' t/s')} | {fixed(row.get('wall_seconds'),3,' s')} | N/A |")
 lines+=['', '**The generated outputs differed**, excluding tool-call IDs. This is not an equivalence proof or a universal no-quality-loss result. It also does not prove SSD corruption or establish the cause of the complex task failures; restore/replay batching and numerical differences remain possible. The smaller cached suffix and full cold prefill are different amounts of computation, not a controlled GPU-kernel speed comparison.','']
 return '\n'.join(lines)
def markdown(data):
 text=['# Complex multi-prompt workload results','',
  '**'+('All six models passed.' if data['all_six_passed'] else ('Qualification failed: zero models qualified; prompts 2 and 3 were not reached.' if data.get('attempts_finished') and data['qualified_models']==0 else 'In progress: complex qualification is not complete.'))+'**', '',
  'These are separate complex workloads, not renamed single-tool smoke tests or historical initial-build benchmarks. Each model uses 750k configured context and eight CPU threads. Actual populated token counts are recorded per request below.', '',
  '**Prefill includes synchronous durable snapshot I/O in the engine prompt-processing timer. Cached/new/generated totals in the overview are sums across requests within that user prompt; repeated cached prefixes are counted again.** These sums are not unique history size or a fully populated context. Request wall time also includes tool/client work.', '',
  '| Model | Prompt | Cached tokens, sum | New tokens prefilled, sum | Prefill | Generated tokens, sum | Decode | Tool attempts | Field accuracy | Client TTFT |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
 for case in data['cases']:
  for p in case['prompts']:
   m=p['metrics'];text.append(f"| {case['label']} | {p['prompt_index']} | {count(m.get('cached_tokens_sum_across_requests'))} | {count(m.get('new_tokens_sum'))} | {fixed(m.get('prefill_t_s'),2,' t/s')} | {count(m.get('generated_tokens_sum'))} | {fixed(m.get('decode_t_s'),2,' t/s')} | {p['tool_call_attempts']} | {accuracy(p)} | N/A |")
 text+=['','## Task adherence and accuracy','',data.get('accuracy_method','Field accuracy follows the workload receipt.'),'',
 '| Model | First-stage result | Reply fields | Saved-report fields | Exact JSON-only format | Prompts 2 / 3 |',
 '|---|---|---:|---:|---|---|']
 for case in data['cases']:
  p=case['prompts'][0] if case['prompts'] else {};a=p.get('saved_report_accuracy') or {}
  saved=count(a.get('correct_fields'))+'/'+count(a.get('total_fields')) if a else 'No final report scored'
  reply=accuracy(p) if p.get('accuracy') else 'No final answer scored'
  text.append(f"| {case['label']} | {p.get('failure_category','Not qualified' if not case['passed'] else 'Passed')} | {reply} | {saved} | {'Passed' if p.get('format_adherence') is True else ('Failed' if p.get('format_adherence') is False else 'No final answer')} | {'Not reached' if case.get('unreached_prompt_indices') else 'Attempted'} |")
 text+=['','The simple rolling cache smoke passes remain separate. Cache hits do not establish planning or calculation accuracy. A cached/cold causal comparison, if performed, must be reported independently; these failures alone do not establish a cache or KV-quantization cause.','',
 '## Whole-case sampled resources','',
 '| Model | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum |',
 '|---|---:|---:|---:|---:|']
 for case in data['cases']:
  s=case.get('case_resources') or {};text.append(f"| {case['label']} | {fixed(s.get('CPU_peak_percent'),2,'%')} | {fixed(s.get('CPU_mean_percent'),2,'%')} | {fixed(s.get('peak_owned_system_RAM_GB'),3,' GB')} | {fixed(s.get('minimum_free_system_RAM_GB'),3,' GB')} |")
 text+=['','## Sampled resources by user prompt','',
  'CPU percent is normalized across all logical processors; eight threads remain allowed. RAM uses decimal GB. Unavailable GPU counters are labelled **Not measured**, and earlier Q4 VRAM observations are not substituted for this run. Sampling cannot establish that unobserved peaks were absent.','',
  '| Model | Prompt | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum | Dedicated VRAM peak | VRAM samples |',
  '|---|---:|---:|---:|---:|---:|---:|---:|']
 for case in data['cases']:
  for p in case['prompts']:
   s=p['resources'];text.append(f"| {case['label']} | {p['prompt_index']} | {fixed(s.get('CPU_peak_percent'),2,'%')} | {fixed(s.get('CPU_mean_percent'),2,'%')} | {fixed(s.get('peak_owned_system_RAM_GB'),3,' GB')} | {fixed(s.get('minimum_free_system_RAM_GB'),3,' GB')} | {fixed(s.get('observed_peak_dedicated_VRAM_GB'),3,' GB')} | {count(s.get('VRAM_samples'))} |")
 for case in data['cases']:
  text+=['',f"## {case['label']} — {case['K']} / {case['V']}",'',
         'Status: **'+('Passed' if case['passed'] else ('Failed complex qualification' if data.get('attempts_finished') else 'Not yet passed'))+'**. Field accuracy is the receipt’s deterministic workload check; it is not a general model-IQ score.']
  if case.get('case_resources'):
   s=case['case_resources'];text+=['',f"Whole-case sampled resource window (not substituted for missing per-prompt counters): CPU peak {fixed(s.get('CPU_peak_percent'),2,'%')}; owned RAM peak {fixed(s.get('peak_owned_system_RAM_GB'),3,' GB')}; free RAM minimum {fixed(s.get('minimum_free_system_RAM_GB'),3,' GB')}; dedicated VRAM {fixed(s.get('observed_peak_dedicated_VRAM_GB'),3,' GB')}."]
  for p in case['prompts']:
   text+=['',f"### Prompt {p['prompt_index']} — {'passed' if p['passed'] else 'not yet passed'}",'',
          f"{p['tool_call_attempts']} tool-call attempts across {p['distinct_MCP_services']} MCP services; verified fields **{accuracy(p)}**. Total observed prompt wall time: **{fixed(p['metrics'].get('wall_seconds'),3,' s')}**.",'',
          '| Request | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |',
          '|---|---|---:|---:|---:|---:|---:|---|']
   if p.get('derived_metric_fields'):text.insert(len(text)-2,'Derived totals/rates use only recorded completed requests; this failed/incomplete prompt is not counted as a workload success.\n')
   for q in p['requests']:
    text.append(f"| {q['request_index']} | {q.get('cache_source','Not recorded')} | {count(q.get('cached_tokens'))} | {count(q.get('new_tokens'))} | {fixed(q.get('prefill_t_s'),2,' t/s')} | {count(q.get('generated_tokens'))} | {fixed(q.get('decode_t_s'),2,' t/s')} | N/A |")
  if case.get('unreached_prompt_indices'):text+=['','Planned user prompts **'+', '.join(str(x) for x in case['unreached_prompt_indices'])+' were not reached**. No metrics or success is invented for them.']
 text+=['','The export contains no private prompt, persona, skill body, tool schema, arguments, expected/actual answer text, tool result or cache payload. Vision qualification and historical static-prefix results remain separate. No Windows reboot, full750k populated prompt or 12 GB snapshot stress test is implied.','']
 return '\n'.join(text)+control_markdown(data)+latency_markdown(data)
def render(data,out):
 from PIL import Image,ImageDraw,ImageFont
 rows=[(c,p) for c in data['cases'] for p in c['prompts']]
 width=1800;mainheight=max(660,330+52*len(rows));height=mainheight+(370 if data.get('TTFT_probes') else 0);bg='#101820';ink='#e8eef4';muted='#a4b5c5';green='#63e4b8';yellow='#ffd580'
 image=Image.new('RGB',(width,height),bg);draw=ImageDraw.Draw(image)
 windir=Path(os.environ.get('WINDIR','C:/Windows'))
 fonts=[windir/'Fonts/segoeui.ttf',Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
 fontfile=next((p for p in fonts if p.is_file()),None)
 def font(size):return ImageFont.truetype(str(fontfile),size) if fontfile else ImageFont.load_default()
 svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><title>Complex multi-prompt workload metrics</title><rect width="100%" height="100%" fill="{bg}"/>']
 def text(x,y,value,size=19,color=ink):
  value=str(value);draw.text((x,y),value,font=font(size),fill=color)
  svg.append(f'<text x="{x}" y="{y+size}" fill="{color}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}">{html.escape(value)}</text>')
 title='COMPLEX MULTI-PROMPT · SIX MODELS VERIFIED' if data['all_six_passed'] else ('COMPLEX WORKLOAD · ZERO OF SIX QUALIFIED' if data.get('attempts_finished') and data['qualified_models']==0 else 'COMPLEX MULTI-PROMPT · QUALIFICATION IN PROGRESS')
 text(40,32,title,37,green if data['all_six_passed'] else yellow)
 text(40,87,'RX 6800 XT · 750k configured context · 8 CPU threads · exact workload field checks',22,muted)
 text(40,124,'Prefill includes synchronous snapshot I/O. Cached/new/generated = sums across requests per prompt.',19,yellow)
 xs=[40,255,330,480,610,750,895,1020,1100,1210,1320,1460,1600,1690]
 headers=['Model / K,V','Prompt','Cached, sum','New, sum','Prefill t/s','Generated','Decode t/s','Tools','Accuracy','CPU peak','RAM GB','VRAM GB','Pass','TTFT s']
 for x,label in zip(xs,headers):text(x,180,label,17,green)
 for index,(c,p) in enumerate(rows):
  y=218+index*52
  if index%2==0:
   draw.rectangle((30,y-3,width-30,y+47),fill='#16232e');svg.append(f'<rect x="30" y="{y-3}" width="1740" height="50" fill="#16232e"/>')
  m=p['metrics'];r=p['resources'];whole=c.get('case_resources') or {}
  values=[c['label'],p['prompt_index'],count(m.get('cached_tokens_sum_across_requests')),count(m.get('new_tokens_sum')),fixed(m.get('prefill_t_s')),count(m.get('generated_tokens_sum')),fixed(m.get('decode_t_s')),p['tool_call_attempts'],accuracy(p) if p.get('accuracy') else 'No final',fixed(r.get('CPU_peak_percent',whole.get('CPU_peak_percent')),1,'%'),fixed(r.get('peak_owned_system_RAM_GB',whole.get('peak_owned_system_RAM_GB')),3),fixed(r.get('observed_peak_dedicated_VRAM_GB'),3),'PASS' if p['passed'] else ('FAIL' if data.get('attempts_finished') else 'PENDING'),'N/A']
  for x,value in zip(xs,values):text(x,y,value,17,green if x==1600 and p['passed'] else ink)
  text(40,y+24,f"{c['K']} / {c['V']}",12,muted)
 y=mainheight-78
 text(40,y,'Prompts 2 / 3 not reached. CPU/RAM use whole-case windows when per-prompt aggregates are unavailable.',18,muted)
 text(40,y+30,'Repeated cached prefixes count again. Full request metrics, strict field scoring and coverage: Markdown/JSON.',18,muted)
 if data.get('TTFT_probes'):
  y=mainheight+16;text(40,y,'SEPARATE CACHED LATENCY PROBES · seconds · no complex requalification',24,green)
  lx=[40,270,390,520,680,840,1000,1160,1390]
  lh=['Model','HTTP open','First SSE','Generated','Reasoning','Visible','Tool announce','Model ready','Prepare → generated']
  for x,label in zip(lx,lh):text(x,y+47,label,16,green)
  for index,row in enumerate(data['TTFT_probes']['rows']):
   t=row['client_latency'];values=[row['label']]+[fixed(t.get(k),3) if numeric(t.get(k)) else '—' for k in LATENCY_FIELDS[:6]]+[fixed(row.get('model_prepare_load_seconds'),3),fixed(t.get('selection_to_first_generated_delta_seconds'),3)]
   for x,value in zip(lx,values):text(x,y+80+index*33,value,17)
  text(40,height-36,'N/A: original request TTFT unmeasured. —: probe channel not observed. Prepare clock is not a UI click.',17,muted)
 svg.append('</svg>');(out/'complex-workload.svg').write_text('\n'.join(svg),encoding='utf-8')
 image.save(out/'complex-workload.png',optimize=True)
def update_docs(repo,data):
 marker='<!-- BEGIN RDNA2 COMPLEX RESULTS -->';end='<!-- END RDNA2 COMPLEX RESULTS -->'
 status='All six passed three user prompts each.' if data['all_six_passed'] else ('All six attempts ended in failure during stage 1 and **zero qualified**. Prompts 2 and 3 were **not reached**. The v0.1.8 release is held; nothing is published on this evidence.' if data.get('attempts_finished') and data['qualified_models']==0 else 'Complex qualification remains in progress; no complete pass is claimed.')
 for rel,prefix in [('README.md','benchmarks/rx6800xt/'),('docs/q4-and-rolling-cache.md','../benchmarks/rx6800xt/')]:
  path=repo/rel;text=path.read_text(encoding='utf-8-sig')
  if rel!='README.md':
   text=re.sub(r'\n## Complex multi-prompt workload qualification\n\n\*\*Pending\.\*\*.*?(?=\n## |\Z)','\n',text,flags=re.S)
  block=f'{marker}\n\n## Complex multi-prompt results\n\n{status} These results remain separate from the earlier single-tool rolling smoke tests. Reported prefill includes synchronous snapshot I/O.\n\n[Visual chart]({prefix}complex-workload.png) · [SVG]({prefix}complex-workload.svg) · [Every prompt/request and resource metric]({prefix}complex-workload.md) · [Sanitized numeric data]({prefix}complex-workload.json)\n'+control_markdown(data)+latency_markdown(data)+f'\n{end}\n'
  if marker in text:text=re.sub(re.escape(marker)+r'.*?'+re.escape(end),lambda _:block.rstrip(),text,flags=re.S)
  elif rel=='README.md':text=text.replace('## Prebuilt Windows HIP preview\n',block+'\n## Prebuilt Windows HIP preview\n',1)
  else:text+='\n'+block
  path.write_text(text,encoding='utf-8',newline='\n')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--input',required=True,type=Path);parser.add_argument('--output-dir',required=True,type=Path);parser.add_argument('--update-docs',type=Path);parser.add_argument('--gpu-metrics',type=Path);parser.add_argument('--accuracy-audit',type=Path);parser.add_argument('--cache-control',type=Path);parser.add_argument('--ttft-probes',type=Path)
 args=parser.parse_args()
 if args.input.stat().st_size>64*1024**2:raise ValueError('Receipt exceeds the bounded64 MiB renderer input limit')
 source=json.loads(args.input.read_text(encoding='utf-8-sig'))
 if args.gpu_metrics:
  if args.gpu_metrics.stat().st_size>64*1024**2:raise ValueError('GPU observations exceed the bounded renderer input limit')
  def stamp(v):return datetime.datetime.fromisoformat(v.replace('Z','+00:00'))
  observations=[]
  for line in args.gpu_metrics.read_text(encoding='utf-8-sig').splitlines():
   try:
    row=json.loads(line)
    # Exclude UI-only/empty observations when the model counter was absent.
    if numeric(row.get('dedicated_bytes')) and row['dedicated_bytes']>1_000_000_000:observations.append((stamp(row['utc']),row['dedicated_bytes']))
   except (ValueError,KeyError):continue
  for case in source.get('cases',[]):
   for prompt in case.get('prompts',[]):
    turns=prompt.get('turns') or []
    starts=[stamp(x['started_utc']) for x in turns if x.get('started_utc')];ends=[stamp(x['finished_utc']) for x in turns if x.get('finished_utc')]
    if starts and ends:
     selected=[amount for when,amount in observations if min(starts)<=when<=max(ends)]
     if selected:
      resources=prompt.setdefault('resources',{});resources['observed_peak_dedicated_VRAM_GB']=max(selected)/1e9;resources['VRAM_samples']=len(selected)
 data=sanitize(source)
 if args.accuracy_audit:apply_audit(data,json.loads(args.accuracy_audit.read_text(encoding='utf-8-sig')))
 if args.cache_control:data['cache_control']=control_data(json.loads(args.cache_control.read_text(encoding='utf-8-sig')))
 if args.ttft_probes:data['TTFT_probes']=latency_data(json.loads(args.ttft_probes.read_text(encoding='utf-8-sig')))
 args.output_dir.mkdir(parents=True,exist_ok=True)
 (args.output_dir/'complex-workload.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 (args.output_dir/'complex-workload.md').write_text(markdown(data),encoding='utf-8')
 render(data,args.output_dir)
 if args.update_docs:update_docs(args.update_docs,data)
 print(json.dumps({'models':len(data['cases']),'prompts':sum(len(x['prompts']) for x in data['cases']),'all_six_passed':data['all_six_passed'],'export':'numeric whitelist only'}))
if __name__=='__main__':main()
