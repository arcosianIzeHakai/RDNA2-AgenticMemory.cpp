"""Red/black measured-response report. Original data stays in historical files."""
import html,json,os,re,subprocess
from pathlib import Path

STAGES=[('tool_request','Initial tool request'),('tool_result_answer','Answer after the real tool result'),('live_followup','Live rolling-cache follow-up'),('title','Auxiliary chat-title response'),('fresh_rolling_followup','SSD rolling-cache follow-up after reload')]
HISTORICAL=[('Huihui Qwythos',29161,429.29,94,69.83),('PINQWEN',29162,439.45,104,72.64),('Qwen2.5 Instruct',28483,401.75,14,29.76),('Qwythos standard',29187,423.72,98,69.96),('Qwythos Heretic',29237,455.60,117,73.40),('GLM Q4_K_S',35490,299.87,12,21.39)]
WEIGHTS=['Q4_K','Q4_K_S','Q4_K_S','Q4_K_M','Q4_K_S','Q4_K_S']
def n(v,d=2):return f'{v:.{d}f}' if isinstance(v,(float,int)) else ''
def count(v):return f'{int(v):,}' if isinstance(v,(float,int)) else ''
def response(case,label):return next(x for x in case['responses'] if x['label']==label)
def ttft(row):return row['client_latency']['http_to_first_generated_delta_seconds']
def enrich(data):
 for case in data['cases']:
  peaks=[case.get('peak_owned_system_RAM_GB')]+[r['resources'].get('peak_owned_system_RAM_GB') for r in case['responses']]
  free=[case.get('minimum_free_system_RAM_GB')]+[r['resources'].get('minimum_free_system_RAM_GB') for r in case['responses']]
  case['peak_owned_system_RAM_GB']=max(v for v in peaks if isinstance(v,(int,float)))
  case['minimum_free_system_RAM_GB']=min(v for v in free if isinstance(v,(int,float)))
 data['summary']={}
 for label,key,prefix in [('live_followup','live_followup','Live rolling-cache follow-up TTFT'),('fresh_rolling_followup','after_reload','After reload, SSD rolling-cache follow-up TTFT')]:
  data['summary'][key]=prefix+': '+', '.join(c['label']+' '+n(ttft(response(c,label)),3)+' s' for c in data['cases'])+'.'
 data['historical_original_zero_cached']=[{'model':a,'new_tokens_prefilled':b,'prefill_t_s':c,'generated_tokens':d,'decode_t_s':e,'cached_tokens':0,'scope':'historical first request; snapshot construction enabled; mixed KV presets'} for a,b,c,d,e in HISTORICAL]
 data['current_disk_policy']={'max_file_bytes':80000000000,'max_model_total_bytes':80000000000,'global_quota':None,'minimum_free_SSD_bytes':20000000000}
 return data
def narrative():
 return '''## Task adherence and accuracy

### Passed cache-function workload

All six models completed the bounded rolling-cache sequence: **three user prompts and five actual API responses per model, 30 responses total**. The initial prompt requested one real filesystem read. The model received the real tool result and answered; a later user prompt checked the remembered fact in the live slot. An auxiliary chat-title request then ran. After the model worker was unloaded/reloaded, a third user prompt checked the saved fact again through SSD restore. The tested saved facts were correct and the cache survived that lifecycle.

The main requests included the active persona, nine enabled skill catalogue entries and 123 offered tool definitions. **Offered definitions are not executed tool calls**: this sequence executed one filesystem read per model, rather than exercising every tool. The title response intentionally used its smaller auxiliary setup. Context was 750,000 requested / 750,080 allocated, with roughly 29k–36k input tokens populated, not a filled 750k prompt.

Earlier four-model q4_0/q4_0 checks separately passed two dependent filesystem reads, image recognition and title/follow-up lifecycle checks for the four 9B vision models. The original six-model rolling fact checks and those vision checks remain narrower evidence than a general autonomous-agent benchmark.

### Failed complex agent workload

The separate planned challenge used 24 CSV task rows, followed by a planned six-row delta. The first stage required seven eligibility conditions involving status, group, owner, cost, minutes, due date and blocked state; selected IDs, group aggregates, numeric sorting and the highest-cost task then had to be written as nested JSON and read back. **Every model failed that first baseline stage**, so delta and restart-continuation stages 2 and 3 were not performed.

Huihui, Qwen2.5 and Heretic reached the 12-request loop limit without a final answer. PINQWEN's preserved reply met 6/13 strict fields and its saved report 4/13, with wrong group/top-cost results and format issues. Qwythos standard met 5/13 in both reply and saved report, with incorrect required nesting/types and report structure. GLM did not supply the required structured final answer (0/13 reply fields, 1/13 saved-report fields). These are strict required-schema/key/type/value checks, not a pure arithmetic score; formatting and answer-content problems were distinguished in the detailed audit.

Some HTTP error bodies were lost in the first complex harness, a diagnostic limitation. An improved diagnostic was prepared but not run as a new qualification. These failures do **not** establish that the models are universally unusable, nor do they establish cache corruption as their cause. A separate two-response cached/cold control generated different outputs, executed no tools and did not assess answer quality; it proved neither numerical equivalence nor a universal quality benefit/loss. The successful cache sequence is not relabelled as a successful complex CSV task.
'''
def complex_metrics_table():
 path=Path(__file__).resolve().parents[2]/'benchmarks/rx6800xt/complex-workload.json'
 if not path.exists():return ''
 payload=json.loads(path.read_text(encoding='utf-8'))
 lines=['### Recorded complex stage-1 metrics','',
 'Totals below sum the recorded completed requests for the failed first stage; they are not completed-task throughput. Reused prefixes are counted again on every request. All models failed qualification before the planned delta and restart stages.','',
 '| Model | New tokens prefilled | Prefill | Generated tokens | Decode | Cached tokens, summed | Tool attempts | Reply / saved strict fields | Failure |',
 '|---|---:|---:|---:|---:|---:|---:|---|---|']
 for case in payload['cases']:
  p=case['prompts'][0];m=p['metrics']
  def score(v):return str(v['correct_fields'])+'/'+str(v['total_fields']) if v and 'correct_fields' in v else 'No final answer'
  accuracy=score(p.get('accuracy'))+' / '+score(p.get('saved_report_accuracy'))
  reason=p.get('failure_category','First stage failed')
  lines.append(f"| {case['label']} | {m['new_tokens_sum']:,} | {m['prefill_t_s']:.2f} t/s | {m['generated_tokens_sum']:,} | {m['decode_t_s']:.2f} t/s | {m['cached_tokens_sum_across_requests']:,} | {p['tool_call_attempts']} | {accuracy} | {reason} |")
 return '\n'.join(lines)

def markdown(data):
 lines=['# Rolling response TTFT and token results','',data['summary']['live_followup'],'',data['summary']['after_reload'],'',
 'Each row below is one measured response. TTFT is request-to-first client-observed generated delta; empty role and host-generated tool-ID-only events are excluded. Prefill includes synchronous snapshot I/O inside the native prompt-processing timer. Cache sources are listed below each table.','']
 for label,title in STAGES:
  lines+=['## '+title,'','| Model | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cached tokens |','|---|---:|---:|---:|---:|---:|---:|']
  for c in data['cases']:
   r=response(c,label);lines.append(f"| {c['label']} | {count(r['new_tokens'])} | {n(r['prefill_t_s'])} t/s | {count(r['generated_tokens'])} | {n(r['decode_t_s'])} t/s | {n(ttft(r),3)} s | {count(r['cached_tokens'])} |")
  lines+=['','Cache source: '+'; '.join(c['label']+' — '+str(response(c,label)['cache_source']) for c in data['cases'])+'.','']
 lines+=['## Original first request — no cached tokens','',
  'These recorded historical first requests reused zero tokens while snapshot construction was enabled. They are **not SSD-disabled controls**. The four 9B models then used q4_0/q3_1 and Qwen2.5 KVarN4/3; current presets use q4_0/q4_0 and KVarN4/4. GLM remains KVarN2/2. These are different preset generations, not a controlled before/after kernel benchmark.','',
  '| Model | New tokens prefilled | Prefill | Generated tokens | Decode |','|---|---:|---:|---:|---:|']
 for a,b,c,d,e in HISTORICAL:lines.append(f'| {a} | {b:,} | {c:.2f} t/s | {d:,} | {e:.2f} t/s |')
 lines+=['','## Current presets','',
  'All retain their downloaded weight quantization, full GPU offload, Flash Attention, batch 512, eight CPU/batch threads, 750k requested context and 32,768 maximum output. GLM retains its 2,048-token FP16 recent tail.','',
  '| Model | Weight quantization | K / V | Micro-batch | Context | Threads |','|---|---|---|---:|---:|---:|']
 for i,c in enumerate(data['cases']):lines.append(f"| {c['label']} | {WEIGHTS[i]} | {c['K']} / {c['V']} | {64 if i in (2,5) else 16} | 750,000 | 8 |")
 lines+=['','## Recorded CPU, system RAM and model readiness','',
  'CPU peaks below are sampled inside the measured response windows, normalized across all logical processors; eight threads were allowed. RAM uses decimal GB and the whole-sequence owned-process observations. Native preparation/reload durations are separate from HTTP-origin TTFT.','',
  '| Model | CPU peak | Owned RAM peak | Free RAM minimum | Native prepare/load | Native reload |','|---|---:|---:|---:|---:|---:|']
 for c in data['cases']:
  cpu=[r['resources'].get('CPU_peak_percent') for r in c['responses'] if r['resources'].get('CPU_peak_percent') is not None]
  lines.append(f"| {c['label']} | {n(max(cpu))+'%' if cpu else ''} | {n(c.get('peak_owned_system_RAM_GB'),3)} GB | {n(c.get('minimum_free_system_RAM_GB'),3)} GB | {n(c.get('model_prepare_load_seconds'),3)} s | {n(c.get('model_reload_seconds'),3)} s |")
 lines+=['','## Recorded first-token timing','',
  'First generated delta is the TTFT used above. First reasoning and first visible text are shown separately when emitted. Empty role events, HTTP headers and host-generated tool identifiers are not model tokens. This table includes only measured generated-output channels.','',
  '| Model | Response | Recorded event | Time from HTTP request |','|---|---|---|---:|']
 names={'http_to_first_generated_delta_seconds':'First generated delta','http_to_first_reasoning_seconds':'First reasoning','http_to_first_visible_text_seconds':'First visible text'}
 for c in data['cases']:
  for r in c['responses']:
   for key,name in names.items():
    v=r['client_latency'].get(key)
    if isinstance(v,(int,float)):lines.append(f"| {c['label']} | {r['ordinal']} — {dict(STAGES)[r['label']]} | {name} | {v:.3f} s |")
 lines+=['',narrative(),'',complex_metrics_table(),'','## SSD and resource limits','',
  'Each model has an independent **80 GB** allowance and an **80 GB** per-file ceiling, without a global cache quota. Admission preserves **20 GB free SSD space**; these are ceilings, not reservations. Six full allowances require 480 GB, so available disk space can still refuse a save. Bounded 8 MiB transfers and metadata limits remain; no 80 GB RAM allocation or snapshot stress test is implied. The existing eight-thread and 6 GiB (6.44 GB) owned-system-RAM limits remain unchanged.','',
  'The export excludes prompts, persona/skill bodies, tool schemas, arguments, tool results and generated answers. Original benchmark files and detailed diagnostics are retained separately.','']
 return '\n'.join(lines)
def render(data,out):
 from PIL import Image,ImageDraw,ImageFont
 width=1600;height=3420;bg='#0B0B0D';card='#161216';ink='#F5F2F3';muted='#B7AEB3';red='#FF424B';line='#492128'
 image=Image.new('RGB',(width,height),bg);draw=ImageDraw.Draw(image)
 fonts=[Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf',Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')];fp=next((p for p in fonts if p.is_file()),None)
 def font(size):return ImageFont.truetype(str(fp),size) if fp else ImageFont.load_default()
 svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><title>Verified rolling cache response timing</title><rect width="100%" height="100%" fill="{bg}"/>']
 def text(x,y,value,size=21,color=ink):
  value=str(value);draw.text((x,y),value,font=font(size),fill=color);svg.append(f'<text x="{x}" y="{y+size}" fill="{color}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}">{html.escape(value)}</text>')
 def rect(x,y,w,h,color,radius=12):
  draw.rounded_rectangle((x,y,x+w,y+h),radius=radius,fill=color);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{color}"/>')
 text(44,25,'ROLLING CACHE · EVERY RESPONSE MEASURED',44,red)
 text(44,84,'6 models · 30 actual responses · 3 user prompts each · RX 6800 XT',26,ink)
 text(44,124,'750k allocated context; roughly 29k–36k input tokens populated. Full tool catalogue offered.',21,muted)
 for j,(label,heading) in enumerate([('live_followup','Live rolling-cache follow-up TTFT'),('fresh_rolling_followup','After reload: SSD rolling-cache follow-up TTFT')]):
  text(44,166+j*72,heading,20,red)
  for half in range(2):text(44,190+j*72+half*23,' · '.join(c['label']+' '+n(ttft(response(c,label)),3)+' s' for c in data['cases'][half*3:half*3+3]),18,ink)
 y=335
 xs=[58,448,662,862,1078,1245,1400]
 def table(title,headers,rows,foot,height=328):
  nonlocal y
  rect(32,y,1536,height,card);rect(32,y,6,height,red,0);text(56,y+14,title,27,red)
  for x,h in zip(xs,headers):text(x,y+60,h,18,muted)
  for idx,row in enumerate(rows):
   yy=y+98+idx*31
   for x,v in zip(xs,row):text(x,yy,v,20)
  text(56,y+height-30,foot,16,muted);y+=height+16
 headers=['Model','New tokens prefilled','Prefill','Generated tokens','Decode','TTFT','Cached tokens']
 for label,title in STAGES:
  rows=[]
  for c in data['cases']:
   r=response(c,label);rows.append([c['label'],count(r['new_tokens']),n(r['prefill_t_s'])+' t/s',count(r['generated_tokens']),n(r['decode_t_s'])+' t/s',n(ttft(r),3)+' s',count(r['cached_tokens'])])
  sources=', '.join(sorted({str(response(c,label)['cache_source']) for c in data['cases']}))
  table(title,headers,rows,'Measured source(s): '+sources+'. Prefill includes durable snapshot I/O. TTFT is first generated delta.')
 table('Original first request — no cached tokens',headers[:5],[[a,f'{b:,}',f'{c:.2f} t/s',f'{d:,}',f'{e:.2f} t/s'] for a,b,c,d,e in HISTORICAL],
       'Historical mixed KV presets; cache construction enabled. Zero reused tokens does not mean SSD was disabled.')
 rows=[]
 for i,c in enumerate(data['cases']):rows.append([c['label'],WEIGHTS[i],c['K']+' / '+c['V'],str(64 if i in (2,5) else 16),'750,000','8','32,768'])
 table('Current presets',['Model','Weight quantization','K / V','Micro-batch','Context','Threads','Max output'],rows,
       'Full GPU offload · Flash Attention · batch 512 · GLM FP16 recent tail 2,048 · downloaded weight quants retained.')
 rows=[]
 for c in data['cases']:
  cpu=[r['resources'].get('CPU_peak_percent') for r in c['responses'] if r['resources'].get('CPU_peak_percent') is not None]
  rows.append([c['label'],n(max(cpu))+'%' if cpu else '',n(c.get('peak_owned_system_RAM_GB'),3),n(c.get('minimum_free_system_RAM_GB'),3),n(c.get('model_prepare_load_seconds'),3)+' s',n(c.get('model_reload_seconds'),3)+' s',''])
 table('Recorded CPU and system RAM',['Model','CPU peak','Owned RAM GB','Free RAM GB','Native load','Native reload',''],rows,
       'CPU sampled inside response windows; RAM is whole-sequence. Native preparation is separate from request TTFT.')
 rect(32,y,1536,270,card);text(56,y+14,'WHAT PASSED · WHAT DID NOT',27,red)
 notes=['Passed: one real filesystem read, tool-result answer, live follow-up, title retention and fresh-worker SSD follow-up.',
        '123 tools were offered; this sequence did not execute all 123. Earlier four 9B vision/read checks passed separately.',
        'The harder CSV/grouping/nested-JSON task failed stage 1 on all six models; stages 2 and 3 were not performed.',
        'Those agent failures are retained in the detailed report. These cache timings do not claim complex-task accuracy.',
        '80 GB per model / per file · no global quota · 20 GB free SSD reserve · CPU/RAM limits unchanged.']
 for i,note in enumerate(notes):text(56,y+65+i*35,note,20,ink if i!=2 else red)
 actualheight=y+300
 svg.append('</svg>');svg[0]=svg[0].replace(f'height="{height}"',f'height="{actualheight}"').replace(f'0 0 {width} {height}',f'0 0 {width} {actualheight}')
 # Background may extend beyond the cropped viewport; all actual cards fit.
 (out/'rolling-response-ttft.svg').write_text('\n'.join(svg),encoding='utf-8');image.crop((0,0,width,actualheight)).save(out/'rolling-response-ttft.png',optimize=True)
def docs(repo,data):
 history=repo/'docs/history';history.mkdir(exist_ok=True)
 original=subprocess.check_output(['git','-C',str(repo),'show','030ad7a4bf878acc8b50f7c67f79a5d2670a752d:README.md']).decode('utf-8-sig')
 old=history/'README-v0.1.7.md'
 if not old.exists():old.write_text(re.sub(r'\]\((?!https?://|#|/)([^)]+)\)',lambda m:'](../../'+m.group(1)+')',original),encoding='utf-8')
 snapshot=history/'v0.1.8-development-diagnostics.md'
 if not snapshot.exists():snapshot.write_text((repo/'README.md').read_text(encoding='utf-8-sig'),encoding='utf-8')
 intro='''# RDNA2 16 GB Runtime

Windows HIP runtime and automatic SSD prefix caching for compatible 16 GB RDNA 2 GPUs, benchmarked on the RX 6800 XT with a Ryzen 7 7800X3D and 16 GB DDR5 RAM.

The current runtime/cache update completed all six bounded rolling sequences and all 30 timed responses. Msty proprietary app files, private prompts/tool schemas, model weights and cache payloads are excluded.

Download the [v0.1.8 Windows HIP preview](https://github.com/nahshongraham97/RDNA2-16GB-Runtime/releases/tag/v0.1.8-windows-hip-preview) and run **Start-RDNA2.cmd**. Optional **Setup-Msty.cmd** combines supported Msty chat identity and MCP guard setup; Python 3.10+ is required only for that guard. [Release notes](docs/releases/v0.1.8-windows-hip-preview.md) · [App guides](docs/app-integration.md) · [Build instructions](docs/build-windows-hip.md).

'''
 body=markdown(data)
 links='[Bar chart PNG](benchmarks/rx6800xt/runtime-performance-report.png) | [Bar chart SVG](benchmarks/rx6800xt/runtime-performance-report.svg) | [PNG report](benchmarks/rx6800xt/rolling-response-ttft.png) · [SVG report](benchmarks/rx6800xt/rolling-response-ttft.svg) · [Measured JSON](benchmarks/rx6800xt/rolling-response-ttft.json)\n\n'
 images='![Measured runtime performance](benchmarks/rx6800xt/runtime-performance-report.png)\n\n![All 30 measured response tables](benchmarks/rx6800xt/rolling-response-ttft.png)\n\n'
 (repo/'README.md').write_text(intro+links+images+body.replace('# Rolling response TTFT and token results','## Rolling response TTFT and token results',1)+'\n[Original README and all historical results](docs/history/README-v0.1.7.md) · [Detailed earlier diagnostics](docs/history/v0.1.8-development-diagnostics.md).\n',encoding='utf-8',newline='\n')
 (repo/'docs/q4-and-rolling-cache.md').write_text(body+'\n[Original measurements](history/README-v0.1.7.md) · [Earlier diagnostic record](history/v0.1.8-development-diagnostics.md).\n',encoding='utf-8',newline='\n')
