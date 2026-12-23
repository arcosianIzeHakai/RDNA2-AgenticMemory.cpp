#!/usr/bin/env python3
"""Whitelisted reports for actual rolling-response sequences; no private text."""
import argparse,csv,datetime,html,importlib.util,json,os,re
from pathlib import Path
spec=importlib.util.spec_from_file_location('report_common',Path(__file__).with_name('render-complex-report.py'))
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
STAGES={'tool_request':'Tool request','tool_result_answer':'After tool result','live_followup':'Live follow-up','title':'Auxiliary title','fresh_rolling_followup':'Reloaded follow-up'}
def sanitize(source):
 result={'schema':1,'scope':'three user prompts and five actual API responses per model; native Msty setup and tools','complex_workload_qualification_unchanged':'zero of six qualified in the separate complex run','latency_units':'seconds from client monotonic timestamps','speed_units':'tokens per second','cases':[]}
 for case in source.get('cases',[]):
  mid=case.get('model')
  if mid not in common.LABELS:raise ValueError('Unknown model ID requires explicit export review')
  clean={'model_id':mid,'label':common.LABELS[mid],'K':case.get('K'),'V':case.get('V'),'passed':case.get('passed') is True,
   'context':case.get('context'),'threads':case.get('threads'),'full_tool_count':case.get('full_tool_count'),'enabled_skills':case.get('enabled_skills'),
   'model_prepare_load_seconds':case.get('model_prepare_load_seconds'),'model_reload_seconds':case.get('model_reload_seconds'),
   'peak_owned_system_RAM_GB':case.get('peak_owned_RAM_GB'),'minimum_free_system_RAM_GB':case.get('minimum_free_RAM_GB'),'responses':[]}
  observations=[]
  if case.get('resource_CSV'):
   try:
    with Path(case['resource_CSV']).open(encoding='utf-8-sig',newline='') as stream:
     for sample in csv.DictReader(stream):
      try:observations.append((datetime.datetime.fromisoformat(sample['Time'].replace('Z','+00:00')),sample))
      except (ValueError,KeyError,TypeError):pass
   except OSError:pass
  for index,response in enumerate(case.get('responses',[])):
   label=response.get('label')
   if label not in STAGES:raise ValueError('Unknown response label requires explicit export review')
   usage=response.get('usage') or {};timing=response.get('timings') or {};latency=response.get('client_latency') or {}
   row={'ordinal':response.get('ordinal',index+1),'label':label,'category':response.get('category'),
    'cache_source':timing.get('cache_source'),'prompt_tokens':usage.get('prompt_tokens'),'cached_tokens':(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
    'new_tokens':timing.get('prompt_n'),'generated_tokens':usage.get('completion_tokens'),'prefill_t_s':timing.get('prompt_per_second'),'decode_t_s':timing.get('predicted_per_second'),
    'wall_seconds':response.get('wall_seconds'),'client_latency':{k:latency[k] if common.numeric(latency.get(k)) else None for k in common.LATENCY_FIELDS}}
   row['resources']={'dedicated_VRAM_measured':False,'observed_peak_dedicated_VRAM_GB':None}
   if response.get('started_utc') and response.get('finished_utc'):
    start=datetime.datetime.fromisoformat(response['started_utc'].replace('Z','+00:00'));end=datetime.datetime.fromisoformat(response['finished_utc'].replace('Z','+00:00'))
    selected=[]
    for when,sample in observations:
     if start<=when<=end:
      try:selected.append((float(sample['MstyCpuPercent']),float(sample['SystemRamAggregateMiB'])*1048576/1e9,float(sample['AvailableMiB'])*1048576/1e9))
      except (ValueError,KeyError,TypeError):pass
    row['resources']['CPU_RAM_samples']=len(selected)
    if selected:row['resources'].update(CPU_peak_percent=max(x[0] for x in selected),CPU_mean_percent=sum(x[0] for x in selected)/len(selected),peak_owned_system_RAM_GB=max(x[1] for x in selected),minimum_free_system_RAM_GB=min(x[2] for x in selected))
   clean['responses'].append(row)
  result['cases'].append(clean)
 result['all_six_sequences_passed']=len(result['cases'])==6 and all(c['passed'] and len(c['responses'])==5 for c in result['cases'])
 result['response_count']=sum(len(c['responses']) for c in result['cases'])
 return result
def f(value,suffix=''):return common.fixed(value,3,suffix) if common.numeric(value) else '—'
def markdown(data):
 lines=['# Rolling response TTFT','',
  f"**{data['response_count']} actual API responses recorded.** "+('All six bounded rolling sequences passed.' if data['all_six_sequences_passed'] else 'Sequence verification is incomplete.'),'',
  'Each model receives three user prompts: the initial real tool request, a live follow-up, and a follow-up after model unload/reload. The tool-result continuation and auxiliary chat-title request produce the other two API responses. This is a cache/latency sequence, not a successful rerun of the separate complex workload; its zero-of-six qualification result remains unchanged. Main requests retain the configured persona, nine skill catalogue entries and 123 definitions; the auxiliary title has its own smaller setup.','',
  'TTFT means the first client-observed **generated delta**, excluding empty role and host-generated tool-ID-only events. First reasoning, visible text and tool API announcement are recorded separately. An announcement may contain only metadata and is not necessarily a generated token. HTTP open measures completion of response-header parsing. A dash means that channel was not observed, not zero time.','',
  'Each row is one actual response; cached/new tokens are not sums across repeated requests. Reported prefill includes synchronous snapshot work in the native prompt-processing timer. Model readiness/reload durations are separate native preparation measurements, not UI-click latency.','',
  '| Model | Response | Stage | Cache | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | Client TTFT |',
  '|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
 for case in data['cases']:
  for row in case['responses']:
   lines.append(f"| {case['label']} | {row['ordinal']} | {STAGES[row['label']]} | {row.get('cache_source') or 'Not recorded'} | {common.count(row.get('cached_tokens'))} | {common.count(row.get('new_tokens'))} | {common.fixed(row.get('prefill_t_s'),2,' t/s')} | {common.count(row.get('generated_tokens'))} | {common.fixed(row.get('decode_t_s'),2,' t/s')} | {f(row['client_latency'].get('http_to_first_generated_delta_seconds'),' s')} |")
 lines+=['','## Every response: latency channels','',
  '| Model | Response | HTTP headers/open | First SSE | First generated | First reasoning | First visible | First tool announcement | Request wall time | Native prepare → first generated |',
  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for case in data['cases']:
  for row in case['responses']:
   lat=row['client_latency'];values=[lat.get(k) for k in common.LATENCY_FIELDS[:6]]+[row.get('wall_seconds'),lat.get('selection_to_first_generated_delta_seconds')]
   lines.append('| '+case['label']+' | '+str(row['ordinal'])+' | '+' | '.join(f(v,' s') for v in values)+' |')
 lines+=['','## Native model readiness and whole-sequence RAM','',
  '| Model | K / V | Native prepare/load | Native reload | Owned RAM peak | Free RAM minimum |',
  '|---|---|---:|---:|---:|---:|']
 for case in data['cases']:
  lines.append(f"| {case['label']} | {case['K']} / {case['V']} | {f(case.get('model_prepare_load_seconds'),' s')} | {f(case.get('model_reload_seconds'),' s')} | {f(case.get('peak_owned_system_RAM_GB'),' GB')} | {f(case.get('minimum_free_system_RAM_GB'),' GB')} |")
 lines+=['','## Sampled resources for each response','',
  'CPU is normalized across all logical processors; eight threads remained allowed. Values come only from samples inside each response window. Short windows can have no sample. Dedicated VRAM was not measured for this sequence and is not replaced by an earlier run’s peak.','',
  '| Model | Response | CPU peak | CPU mean | Owned RAM peak | Free RAM minimum | Samples | Dedicated VRAM |',
  '|---|---:|---:|---:|---:|---:|---:|---|']
 for case in data['cases']:
  for row in case['responses']:
   v=row['resources'];lines.append(f"| {case['label']} | {row['ordinal']} | {common.fixed(v.get('CPU_peak_percent'),2,'%')} | {common.fixed(v.get('CPU_mean_percent'),2,'%')} | {f(v.get('peak_owned_system_RAM_GB'),' GB')} | {f(v.get('minimum_free_system_RAM_GB'),' GB')} | {v.get('CPU_RAM_samples',0)} | Not measured |")
 lines+=['','The source receipt retains private requests and raw streams locally. This export contains no persona, skill body, tool schema, arguments, tool result or generated answer. Earlier uninstrumented requests remain TTFT N/A; these measurements are not substituted into those older rows. The release remains held pending the separate complex qualification.','']
 return '\n'.join(lines)
def render(data,out):
 from PIL import Image,ImageDraw,ImageFont
 rows=[(case,row) for case in data['cases'] for row in case['responses']]
 width=2920;height=max(700,330+39*len(rows));bg='#101820';ink='#e8eef4';muted='#a4b5c5';green='#63e4b8';yellow='#ffd580'
 image=Image.new('RGB',(width,height),bg);draw=ImageDraw.Draw(image)
 candidates=[Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf',Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]
 fontfile=next((x for x in candidates if x.is_file()),None)
 def font(size):return ImageFont.truetype(str(fontfile),size) if fontfile else ImageFont.load_default()
 svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><title>Rolling response TTFT: every measured response</title><rect width="100%" height="100%" fill="{bg}"/>']
 def text(x,y,value,size=17,color=ink):
  value=str(value);draw.text((x,y),value,font=font(size),fill=color);svg.append(f'<text x="{x}" y="{y+size}" fill="{color}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}">{html.escape(value)}</text>')
 text(40,25,'ROLLING RESPONSE TTFT · EVERY RESPONSE',38,green)
 text(40,78,f"{len(data['cases'])} models · {data['response_count']} API responses · 3 user prompts per model · 750k configured context · 8 CPU threads",23,muted)
 text(40,115,'First generated delta is client TTFT. These bounded rolling sequences do not qualify the failed complex workloads.',20,yellow)
 xs=[40,240,290,510,600,715,825,955,1085,1215,1335,1460,1595,1730,1865,2015,2180,2300,2440,2570,2730]
 heads=['Model','No.','Response','Cache','Cached','New','Prefill t/s','Generated','Decode t/s','Headers s','SSE s','TTFT s','Reason s','Visible s','Tool API s','Wall s','CPU %','RAM GB','Free GB','VRAM GB','Prepare→TTFT s']
 for x,label in zip(xs,heads):text(x,165,label,16,green)
 for index,(case,row) in enumerate(rows):
  y=202+39*index
  if (index//5)%2==0:draw.rectangle((30,y-2,width-30,y+36),fill='#16232e');svg.append(f'<rect x="30" y="{y-2}" width="2860" height="38" fill="#16232e"/>')
  lat=row['client_latency'];name=case['label'] if row['ordinal']==1 else ''
  v=row['resources'];values=[name,row['ordinal'],STAGES[row['label']],row.get('cache_source') or '—',common.count(row.get('cached_tokens')),common.count(row.get('new_tokens')),common.fixed(row.get('prefill_t_s')),common.count(row.get('generated_tokens')),common.fixed(row.get('decode_t_s'))]+[f(lat.get(k)) for k in common.LATENCY_FIELDS[:6]]+[f(row.get('wall_seconds')),f(v.get('CPU_peak_percent')),f(v.get('peak_owned_system_RAM_GB')),f(v.get('minimum_free_system_RAM_GB')),'N/M',f(lat.get('selection_to_first_generated_delta_seconds'))]
  for x,value in zip(xs,values):text(x,y,value,16)
  if row['ordinal']==1:text(40,y+20,case['K']+' / '+case['V'],10,muted)
 readiness='Native model prepare / reload (s): '+'; '.join(c['label']+' '+f(c.get('model_prepare_load_seconds'))+' / '+f(c.get('model_reload_seconds')) for c in data['cases'])
 text(40,height-80,readiness,17,muted)
 text(40,height-40,'— means no observed channel/counter sample; VRAM N/M means not measured this run. Tool API announcement is not necessarily a generated token.',18,muted)
 svg.append('</svg>');(out/'rolling-response-ttft.svg').write_text('\n'.join(svg),encoding='utf-8');image.save(out/'rolling-response-ttft.png',optimize=True)
def docs(repo,data):
 begin='<!-- BEGIN RDNA2 ROLLING RESPONSE TTFT -->';end='<!-- END RDNA2 ROLLING RESPONSE TTFT -->'
 for rel,prefix in [('README.md','benchmarks/rx6800xt/'),('docs/q4-and-rolling-cache.md','../benchmarks/rx6800xt/')]:
  p=repo/rel;s=p.read_text(encoding='utf-8-sig');block=f'{begin}\n\n## Rolling response TTFT: every response\n\n{data["response_count"]} actual API responses are timed separately: initial tool request, tool-result answer, live follow-up, auxiliary title and follow-up after model reload. These bounded sequences remain separate from the failed complex qualification.\n\n[PNG]({prefix}rolling-response-ttft.png) · [SVG]({prefix}rolling-response-ttft.svg) · [Every response and latency channel]({prefix}rolling-response-ttft.md) · [Sanitized JSON]({prefix}rolling-response-ttft.json)\n\n{end}'
  if begin in s:s=re.sub(re.escape(begin)+'.*?'+re.escape(end),lambda _:block,s,flags=re.S)
  elif rel=='README.md':s=s.replace('## Prebuilt Windows HIP preview\n',block+'\n\n## Prebuilt Windows HIP preview\n',1)
  else:s+='\n\n'+block+'\n'
  p.write_text(s,encoding='utf-8',newline='\n')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--update-docs',type=Path)
 args=parser.parse_args()
 if args.input.stat().st_size>64*1024**2:raise ValueError('Receipt exceeds bounded64 MiB renderer input limit')
 import rolling_report_style as style
 data=style.enrich(sanitize(json.loads(args.input.read_text(encoding='utf-8-sig'))));args.output_dir.mkdir(parents=True,exist_ok=True)
 (args.output_dir/'rolling-response-ttft.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 (args.output_dir/'rolling-response-ttft.md').write_text(style.markdown(data),encoding='utf-8');style.render(data,args.output_dir)
 if args.update_docs:style.docs(args.update_docs,data)
 print(json.dumps({'models':len(data['cases']),'responses':data['response_count'],'all_six_sequences_passed':data['all_six_sequences_passed'],'no_private_content_exported':True}))
if __name__=='__main__':main()
