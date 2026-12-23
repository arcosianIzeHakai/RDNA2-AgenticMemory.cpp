"""File-only normal36-task qualification reporting. No model/API/feature-test calls."""
import argparse,collections,datetime,hashlib,html,importlib.util,json,math,os,re,time
from pathlib import Path

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,d):
 tmp=p.with_name(p.name+'.tmp-report');tmp.write_bytes((json.dumps(d,indent=2)+'\n').encode());os.replace(tmp,p)
def num(v):
 if isinstance(v,dict):return {k:num(x) for k,x in v.items() if isinstance(x,(dict,int,float,bool)) or x is None}
 return v if v is None or isinstance(v,(bool,int,float)) and math.isfinite(v) else None
KEYS=['stage','stage_tool_round','http_status','timing_seconds','wall_seconds','usage','server_timings','prompt_tokens','cached_prompt_tokens','new_prompt_tokens','generated_tokens','prefill_tokens_per_second','decode_tokens_per_second','done']
def metric(r,i):return {'index':i,**{k:num(r.get(k)) for k in KEYS},'stream_error_present':bool(r.get('stream_error'))}
def valid_first(r):return r.get('http_status')==200 and r.get('done') is True and not r.get('stream_error') and r.get('cached_prompt_tokens')==0

def partial_score(path,oracle,expected):
 result={'written':path.is_file(),'passed':None,'fields_passed':None,'fields_total':13,'status':'not_written'}
 if not path.is_file():return result
 result['sha256']=sha(path)
 try:
  actual=load(path);a=dict(oracle.leaves(actual));e=dict(oracle.leaves(expected));checks={k:k in a and type(a[k]) is type(v) and a[k]==v for k,v in e.items()};result.update(passed=all(checks.values()) and set(a)==set(e),fields_passed=sum(checks.values()),field_checks={k:'PASS' if v else 'MISSING' if k not in a else 'WRONG_TYPE' if type(a[k]) is not type(e[k]) else 'WRONG_VALUE' for k,v in checks.items()},missing_fields_count=len(set(e)-set(a)),extra_fields_count=len(set(a)-set(e)),status='written_scored_exact_schema')
 except Exception:result.update(status='written_but_unparseable')
 return result

def build(aggregate,inventory,history,root,prior):
 inv={m['file']:m for m in inventory['models']};hist={m['model']:m for m in history['current_models']};cold_index=load(prior) if prior and prior.is_file() else {'models':{}};rows=[]
 for name in aggregate['planned_models']:
  m=inv[name];r=aggregate.get('models',{}).get(name);h=hist.get(name,{});row={'model':name,'architecture':m.get('architecture'),'actual_tensor_type_counts':m.get('tensor_type_counts'),'context_requested':m['sweep_context'],'context_actual':None,'status':'PENDING','category':'not recorded','baseline':None,'final':None,'updated_csv_exact':None,'requests':[],'attempt_components':[],'cold_sample':None,'historical_cold':{k:h.get(k) for k in ['cold_prefill_tps','cold_prefill_tps_derived','cold_decode_tps','cold_metric_source_id','historical_match']}}
  if r:
   row.update(passed=r.get('passed'),category=r.get('category'),model_quality_scored=r.get('model_quality_scored'),context_requested=r.get('context_requested'),context_actual=r.get('context_actual'),model_tool_error_count=r.get('model_tool_error_count'),infrastructure_error_count=r.get('infrastructure_error_count'))
   row['status']='PASS_WITH_RECOVERY' if r.get('passed') and r.get('model_tool_error_count',0) else 'PASS' if r.get('passed') else 'FAIL_NORMAL_WORKLOAD' if r.get('model_quality_scored') else 'UNSCORED'
   if r.get('category')=='runtime_memory_guard':row['status']='RESOURCE_LIMITED_UNSCORED';row['display_cause']='RAM guard; workflow unscored; owner accepts resource limit'
   if r.get('category')=='model_tool_loop_training_required':row['status']='INCOMPLETE_TOOL_WORKFLOW';row['display_cause']='INCOMPLETE_TOOL_LOOP: repeated tool-call failures; workflow unfinished; unwritten reports unscored'
   if name=='OpenSCAD-Code-Qwen3.5-Preview.Q8_0.gguf' and row['status']=='INCOMPLETE_TOOL_WORKFLOW':row['reviewed_workflow_failure']='Repeated relative-path/working-directory file-open failures; provider defect not demonstrated.'
   row['requests']=[metric(x,i) for i,x in enumerate(r.get('per_request_metrics',[]),1)]
   for stage in r.get('stages',[]):
    key='baseline' if stage['stage']==1 else 'final';v=stage.get('report_score',{});row[key]={'passed':stage.get('passed'),'report_score':{k:v.get(k) for k in ['passed','fields_passed','fields_total']},'readback_checks':{k:v for k,v in stage.get('readback',{}).items() if isinstance(v,bool)},'baseline_unchanged':stage.get('baseline_unchanged')}
    if stage['stage']==2:row['updated_csv_exact']=stage.get('updated_csv_exact')
   private=Path(r.get('private_result_file',''))
   if private.is_file():
    receipt=load(private);a=(receipt.get('attempts') or [{}])[-1];ap=Path(a.get('attempt_directory',''));mapfile=ap/'project-location.json';op=ap/'oracle.private.py'
    if mapfile.is_file() and op.is_file():
     project=Path(load(mapfile)['project_path']);spec=importlib.util.spec_from_file_location('normal_offline_'+hashlib.sha256(name.encode()).hexdigest()[:10],op);oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle);oracle.PROJECT=project;b,f,updated=oracle.expected(True);row['written_reports_offline']={'baseline':partial_score(project/'reports/baseline-report.json',oracle,b),'final':partial_score(project/'reports/final-report.json',oracle,f)}
     csvpath=project/'reports/updated-tasks.csv'
     if csvpath.is_file():
      import csv
      with csvpath.open(encoding='utf-8-sig',newline='') as stream:row['written_updated_csv_exact']=list(csv.DictReader(stream))==updated
    bp=ap/'binary-provenance.json'
    if bp.is_file():row['runtime_files']=[{'name':Path(x['file']).name,'bytes':x['bytes'],'sha256':x['sha256']} for x in load(bp).get('files',[])]
    row['receipt_sha256']=sha(private)
    resources=ap/'resources.jsonl';sample_count=peak_resident=peak_private=guard_count=0;minimum_available=None
    if resources.is_file():
     with resources.open(encoding='utf8') as stream:
      for line in stream:
       try:
        x=json.loads(line);sample_count+=1;peak_resident=max(peak_resident,x['rss']);peak_private=max(peak_private,x.get('private_commit') or 0);minimum_available=x['system_available'] if minimum_available is None else min(minimum_available,x['system_available']);guard_count+=bool(x.get('reason'))
       except ValueError:pass
    if sample_count:row['resources']={'peak_resident_bytes':peak_resident,'minimum_system_available_bytes':minimum_available,'peak_private_commit_bytes':peak_private,'guard_stop_count':guard_count,'private_commit_is_not_resident_RAM':True}
  # Preserve completed per-request components from all normal attempts, including owner-interrupted retries, without scoring them as finished workflows.
  prefix=re.sub('[^a-z0-9]+','-',name.lower()).strip('-')[:72]+'-'+hashlib.sha256(name.encode()).hexdigest()[:8]
  for directory in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)):
   for ap in sorted(directory.glob('ctx*')):
    rr=[]
    for p in sorted((ap/'workflow').glob('request-*-result.json')):
     try:rr.append(metric(load(p),int(p.name.split('-')[1])))
     except (ValueError,UnicodeError):continue
    if rr:row['attempt_components'].append({'attempt_id':directory.name+'/'+ap.name,'outer_receipt_present':(directory/'result.private.json').is_file(),'requests':rr,'scope':'Normal-arm request components; partial attempts are not workload pass/fail scores.'})
  first=row['requests'][0] if row['requests'] else None
  if first and valid_first({'stream_error':first['stream_error_present'],**first}):row['cold_sample']={'source_arm':'current normal36-task baseline/delta','provenance':'completed canonical first request with zero cached tokens','request':first}
  elif name in cold_index.get('models',{}):row['cold_sample']=cold_index['models'][name]
  rows.append(row)
 finished=bool(aggregate.get('finished_utc')) and len(aggregate.get('models',{}))==len(rows)
 return {'release_qualification_status':'PENDING_NATIVE_PLE_MTP_SPECULATIVE_AND_GFX1030_HIPBLASLT_GATES','measurement_profile':'current compiled baseline; MTP/speculative decoding OFF; later Qwen4-only acceleration profiles remain separate','schema':3,'version':'normal36-task-report-v1','status':'SWEEP_FINISHED' if finished else 'DRAFT_IN_PROGRESS_NOT_COMPLETE','run_id':aggregate['run_id'],'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'planned_models':len(rows),'recorded_models':len(aggregate.get('models',{})),'status_counts':dict(collections.Counter(x['status'] for x in rows)),'scope':'Normal original 36 tasks + 8 ordered deltas; baseline 13/final 13 exact fields + updated CSV. Existing cache/archive/compaction features stay ON; MTP/speculative decoding stays OFF. No forced stress or feature probes. Report-field accuracy is distinct from completed workflow verification; resource-limited partial results are UNSCORED, with no retry requested.','previous_verification_context':'Archive integrity and SSD restoration were already verified on four models; no new feature checks are requested or claimed in this arm.','prior_interruption_context':'Earlier forced-stress arm was interrupted by an OS crash/reboot. Crash cause remains unconfirmed here; last saved Windows available RAM 5.450 GB. Its workload scores are excluded; only explicitly validated same-build canonical first-zero-cache components may appear as labeled prior-arm rate samples.','models':rows,'limits':['Historical 7.x rates remain separately sourced observations, not a new A/B causal speedup comparison.','Numeric mismatches can result from wrong eligibility/subset selection; they do not alone isolate arithmetic ability or a PowerShell cause. Typed report, selection/ranking and tool errors remain separate.','Warm current requests are never relabeled cold. Prior same-build components keep their original workload-arm label and do not score the normal task.','All recorded SSE/model/reasoning/visible/tool timing fields and prompt/cache/new/generated counts are preserved in request JSON. Missing values remain null.','Partial request components from interrupted attempts are retained without a completed-workload score.','Only model basenames, counts, typed scores, timings and artifact hashes are published; private prompts/tool bodies/local paths/answers are excluded.']}

def apply_causality(d,path):
 if not path.is_file():return
 review=load(path);d['causality_review_scope']=review.get('scope');d['causality_review_sha256']=sha(path)
 for row in d['models']:
  raw=review.get('models',{}).get(row['model'])
  if not raw:continue
  clean={k:raw.get(k) for k in ['runner_category','independent_findings','tool_error_counts','stages','private_review_sha256','source_receipt_sha256']};row['independent_causality']=clean
  missing=[('baseline' if x.get('stage')==1 else 'final') for x in raw.get('stages',[]) if x.get('classification')=='missing_report']
  if missing and row['status'].startswith('FAIL'):row['status']='FAIL_REPORT_MISSING';row['display_cause']='report missing: '+', '.join(missing)+'; missing report values unscored'
  if any((stage.get('failure_types') or {}) for stage in raw.get('stages',[])) and row['status'].startswith('FAIL'):
   row['status']='FAIL_REPORT_ACCURACY';counts={}
   for stage in raw.get('stages',[]):
    for k,v in (stage.get('failure_types') or {}).items():counts[k]=counts.get(k,0)+v
   row['display_cause']='numeric '+str(counts.get('arithmetic_or_predicate_wrong_value',0))+'; rank '+str(counts.get('ranking_or_tie_break',0))+'; selection '+str(counts.get('eligibility_selection_or_order',0))+'; structure '+str(sum(v for k,v in counts.items() if k not in ['arithmetic_or_predicate_wrong_value','ranking_or_tie_break','eligibility_selection_or_order']))
  if row['status']=='FAIL_NORMAL_WORKLOAD' and any(any(value is False for value in (row.get(stage) or {}).get('readback_checks',{}).values()) for stage in ['baseline','final']):row['status']='FAIL_WORKFLOW_READBACK';row['display_cause']='required workflow readbacks missing; report values correct where scored'
 subtypes=path.with_name('causality-failure-subtypes.json')
 if subtypes.is_file():
  annotations=load(subtypes);d['failure_subtypes_sha256']=sha(subtypes)
  for row in d['models']:
   annotation=annotations.get('models',{}).get(row['model'])
   if annotation:row['failure_subtype_annotation']={k:annotation.get(k) for k in ['stage','field','failure_subtypes','reviewed_cause','native_error_count','calculation_status','raw_error_enum_preserved']}
 d['status_counts']=dict(collections.Counter(x['status'] for x in d['models']))

def apply_supplemental_components(d):
 d['workflow_request_count']=sum(len(row['requests']) for row in d['models']);d['supplemental_component_request_count']=0
 path=Path(__file__).with_name('b1-packaged-cold-component-2026-12-10.json')
 if not path.is_file():return
 component=load(path);request=component['request']
 if not (component.get('component_passed') and component.get('core_runtime_hashes_match_baseline') and request.get('cached_prompt_tokens')==0 and request.get('done') and request.get('http_status')==200):raise ValueError('Supplemental cold component failed evidence checks')
 row=next(row for row in d['models'] if row['model']==component['model'])
 row['supplemental_components']=[component]
 if row.get('cold_sample') is None:row['cold_sample']=component
 d['supplemental_component_request_count']=component['request_count'];d['supplemental_component_receipt']={'file':path.name,'sha256':sha(path),'scope':component['scope']}

def semantic_review(path):
 if not path.is_file():return ''
 def clean(x):
  if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if not any(t in k.lower() for t in ['sha256','utc','private_review'])}
  if isinstance(x,list):return [clean(v) for v in x]
  return x
 return hashlib.sha256(json.dumps(clean(load(path)),sort_keys=True).encode()).hexdigest()

def score_label(row,key):
 stage=row.get(key)
 offline=(row.get('written_reports_offline') or {}).get(key,{})
 if row.get('status','').endswith('UNSCORED') and not offline.get('written'):return 'not evaluated'
 if key=='final' and not stage and not offline.get('written'):return 'not reached' if row.get('status')!='PENDING' else 'not run'
 if offline.get('written') is False:return 'not written'
 if offline.get('status')=='written_but_unparseable':return 'invalid JSON'
 if offline.get('fields_passed') is not None:return str(offline['fields_passed'])+'/'+str(offline.get('fields_total',13))
 if not stage:return 'not run'
 score=stage.get('report_score') or {}
 return 'not scored' if score.get('fields_passed') is None else str(score['fields_passed'])+'/'+str(score.get('fields_total',13))

def failure_detail(row):
 parts=[]
 for key in ['baseline','final']:
  report=(row.get('written_reports_offline') or {}).get(key,{})
  wrong=[field.replace('summary.','')+':'+status.lower() for field,status in report.get('field_checks',{}).items() if status!='PASS']
  if wrong:parts.append(key+' '+', '.join(wrong))
  elif report.get('written') is False and row.get(key):parts.append(key+' report missing')
  missing_reads=[name for name,verified in (row.get(key) or {}).get('readback_checks',{}).items() if verified is False]
  if missing_reads:parts.append(key+' required readback missing: '+', '.join(missing_reads))
 annotation=row.get('failure_subtype_annotation') or {}
 if annotation:parts.append((('stage '+str(annotation['stage'])+' ') if annotation.get('stage') is not None else '')+(annotation.get('field') or '')+' '+', '.join(annotation.get('failure_subtypes') or [])+(' (reviewed '+str(annotation['native_error_count'])+' '+str(annotation.get('reviewed_cause'))+')' if annotation.get('native_error_count') else ''))
 if row.get('status')=='RESOURCE_LIMITED_UNSCORED':parts.append(('written report values only; workflow verification unfinished' if any(x.get('written') for x in (row.get('written_reports_offline') or {}).values()) else 'resource interruption; no completed report verification')+'; owner accepts resource limit/no retry')
 if row.get('reviewed_workflow_failure'):parts.append(row['reviewed_workflow_failure'])
 detail='; '.join(parts)
 return (row.get('display_cause','')+' | '+detail).strip(' |') if detail else row.get('display_cause',row.get('category','not recorded'))

def tool_detail(row):
 counts=(row.get('independent_causality') or {}).get('tool_error_counts') or {}
 keys=[('model_command_syntax','PS syntax'),('model_argument_json','argument JSON'),('model_argument_or_schema','argument/schema'),('model_argument_or_scope','argument/scope'),('harness_policy_rejection','policy'),('infrastructure_transport','transport'),('infrastructure_or_provider','infra/provider unseparated'),('path_or_input_missing','path/input'),('unattributed_execution_error','unattributed')]
 return ' | '.join(label+' '+str(counts.get(key,0)) for key,label in keys)+' | full-task recovery '+('verified task completion' if row.get('passed') and row.get('model_tool_error_count') else 'not established')

def render(d,stem):
 from PIL import Image,ImageDraw,ImageFont
 W=3400;RH=150;H=660+RH*len(d['models']);C={'bg':'#101217','panel':'#191d24','fg':'#f3f1ef','muted':'#aeb4bf','grid':'#343a45','red':'#e26761','orange':'#efac78','green':'#91c7a4'};im=Image.new('RGB',(W,H),C['bg']);draw=ImageDraw.Draw(im);svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="{C["bg"]}"/>']
 def t(x,y,s,n=23,col='fg',bold=False):
  fill=C[col];font=ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib.ttf' if bold else 'segoeui.ttf'),n);draw.text((x,y),s,font=font,fill=fill);svg.append(f'<text x="{x}" y="{y+n}" font-family="Segoe UI,Arial,sans-serif" font-size="{n}" font-weight="{700 if bold else 400}" fill="{fill}">{html.escape(s)}</text>')
 def box(x,y,w,h,col):draw.rounded_rectangle((x,y,x+w,y+h),radius=4,fill=C[col]);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{C[col]}"/>')
 t(45,25,'NORMAL COMPLEX WORKLOAD  /  ALL DOWNLOADED MAIN MODELS',46,bold=True);t(45,91,d['status'].replace('_',' ')+f"  |  {d['recorded_models']} / {d['planned_models']} recorded",31,'orange',True);t(45,145,'Original 36 tasks + 8 ordered deltas; baseline 13 / final 13 exact fields + updated CSV. Previous forced-stress workload scores excluded.',25,'muted');t(45,190,'Rate bars: normal, supplemental packaged, or labeled prior same-build cold components; historical 7.x gray. No matched A/B speedup claim.',25,'muted');t(45,235,'Outcomes: '+', '.join(k.replace('_',' ')+' '+str(v) for k,v in d['status_counts'].items()),25)
 headers=[(45,'Exact model filename'),(1090,'Normal workload outcome'),(1580,'Baseline fields'),(1780,'Final fields'),(1970,'CSV'),(2180,'Cold prefill tokens/s'),(2780,'Cold decode tokens/s')]
 for x,s in headers:t(x,302,s,25,'muted')
 scales=[]
 for key,old in [('prefill_tokens_per_second','cold_prefill_tps'),('decode_tokens_per_second','cold_decode_tps')]:
  vals=[1]
  for r in d['models']:
   vals += [(r.get('cold_sample') or {}).get('request',{}).get(key) or 0,r['historical_cold'].get(old) or (r['historical_cold'].get('cold_prefill_tps_derived') or 0 if old=='cold_prefill_tps' else 0)]
  scales.append(max(vals)*1.05)
 for i,r in enumerate(d['models']):
  y=352+i*RH;box(30,y,3340,RH-6,'panel');t(45,y+5,r['model'],22,bold=True);t(45,y+41,str(r['architecture'])+' | ctx '+str(r['context_requested'])+'/'+str(r['context_actual'] or 'not recorded'),19,'muted');col='green' if r['status'].startswith('PASS') else 'red' if r['status'].startswith('FAIL') else 'orange' if r['status'].endswith('UNSCORED') or r['status']=='INCOMPLETE_TOOL_WORKFLOW' else 'muted';t(1090,y+3,r['status'].replace('_',' '),21,col,True);t(1090,y+39,str(r.get('display_cause',r.get('category')))[:42],18,'muted')
  import textwrap
  detail=failure_detail(r)
  wrapped=textwrap.wrap(detail,320)
  if len(wrapped)>2:wrapped[1]=wrapped[1][:280]+' ... full field checks in Markdown'
  for j,line in enumerate(wrapped[:2]):t(45,y+78+j*24,line,19,'muted')
  t(45,y+122,tool_detail(r),18,'muted')
  for x,key in [(1580,'baseline'),(1780,'final')]:
   s=(r.get(key) or {}).get('report_score');t(x,y+7,score_label(r,key),25,'muted' if not s else 'green' if s.get('passed') else 'red')
  t(1970,y+7,'n/r' if r['updated_csv_exact'] is None else 'exact' if r['updated_csv_exact'] else 'mismatch',22,'muted')
  for n,(x,key,old) in enumerate([(2180,'prefill_tokens_per_second','cold_prefill_tps'),(2780,'decode_tokens_per_second','cold_decode_tps')]):
   sample=r.get('cold_sample') or {};v=sample.get('request',{}).get(key);h=r['historical_cold'].get(old);derived=False
   if h is None and old=='cold_prefill_tps':h=r['historical_cold'].get('cold_prefill_tps_derived');derived=h is not None
   label='packaged component' if sample.get('source_arm')=='supplemental packaged canonical request' else 'prior component' if sample and sample.get('source_arm')!='current normal36-task baseline/delta' else 'normal';t(x,y+2,label+' '+('n/r' if v is None else f'{v:.3f}')+' | old '+('n/r' if h is None else f'{h:.3f}'+('*' if derived else '')),20)
   box(x,y+36,545,13,'grid');box(x,y+58,545,8,'grid')
   if v is not None:box(x,y+36,max(1,545*v/scales[n]),13,'red' if n==0 else 'orange')
   if h is not None:box(x,y+58,max(1,545*h/scales[n]),8,'muted')
 y=380+RH*len(d['models']);t(45,y,'Previous feature verification on four models is context only; no new feature-probe columns or scores are part of this normal arm.',24,'muted');t(45,y+43,'* Historical derived prefill uses published tokens/prompt time. Prior same-build cold components keep their original arm/provenance label in JSON.',24,'muted');t(45,y+86,'447 original workflow requests remain unchanged; one separate packaged B1 cold component is labeled. All recorded timings/counts are in JSON.',24,'muted');t(45,y+129,'Numeric counts are aggregate mismatches; wrong selection can change totals. They do not isolate arithmetic ability or a provider defect.',24,'muted');svg.append('</svg>');im.save(stem.with_suffix('.png'));im.close();stem.with_suffix('.svg').write_bytes(('\n'.join(svg)+'\n').encode())
 write_markdown(d,stem)

def render_comparisons(d,history,inventory,output):
 path=Path(__file__).with_name('render-rocm-comparison.py');spec=importlib.util.spec_from_file_location('historical_observation_charts',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 provenance=Path(__file__).with_name('baseline-build-provenance-2026-12-10.json')
 return module.write_comparison(d,history,inventory,load(provenance),output)

def write_markdown(d,stem):
 f=lambda v:'not recorded' if v is None else f'{v:.4f}';lines=['# Normal complex-workload qualification','', '**'+d['status'].replace('_',' ')+'**. '+str(d['recorded_models'])+' of 38 saved model records. A finished sweep does not imply all models passed.','',f'![Normal workload results]({stem.name}.png)','',f'[SVG]({stem.name}.svg) · [All request metrics and provenance]({stem.name}.json) · [Historical metrics index](historical-metrics-index.json)','',('Live JSON/Markdown are current; PNG/SVG remain frozen partial snapshots during GPU qualification. Final charts render only after the sweep.' if d.get('charts_deferred') else 'Final visual snapshot matches this measured report.'),'',d['scope'],'',d['previous_verification_context'],'',d['prior_interruption_context'],'','| Exact model filename | Outcome | Baseline report fields | Final report fields | Updated CSV | Cold prefill / decode t/s | Cold sample arm |','|---|---|---|---|---|---|---|']
 lines[4:4]=['Numeric aggregate mismatches are observed output differences, not automatically isolated arithmetic inability: incorrect eligibility or included-task selection can change totals. Selection, ranking, schema/type and tool-command errors remain separate. Tema provides a narrower confirmed total-minutes inconsistency despite correct selection and group totals; no causal PowerShell failure is inferred from wrong output alone.','','This is the current-build baseline sweep. Release qualification remains pending native PLE repair plus separate Qwen4-only MTP/speculative applicability and gfx1030 hipBLASLt tuning evidence. Baseline tests use MTP/speculative decoding OFF; no advanced all-model rerun is requested. Completing 38 baseline records does not make the release ready; later acceleration profiles will remain separate measurements.','']
 for r in d['models']:
  label=lambda k:score_label(r,k);c=r.get('cold_sample') or {};q=c.get('request',{});lines.append('| '+r['model']+' | '+r['status']+' / '+str(r.get('display_cause',r['category']))+' | '+label('baseline')+' | '+label('final')+' | '+str(r['updated_csv_exact'])+' | '+f(q.get('prefill_tokens_per_second'))+' / '+f(q.get('decode_tokens_per_second'))+' | '+c.get('source_arm','not recorded')+' |')
 if d.get('supplemental_component_request_count'):lines+=['','The original **447 workflow requests remain unchanged**. One separate [supplemental packaged B1 cold component](b1-packaged-cold-component-2026-12-10.json) supplies its zero-cache rate: no MCP execution, warm request, workflow rerun or new-feature qualification. This component does not change B1 workload accuracy. Its client recorded first-event time only; channel-specific TTFT values remain unmeasured.','']
 lines+=['','## Independent failure causes','','Runner categories are retained in JSON. Independent stage scores distinguish wrong numeric values, ranking/selection errors, model command errors and policy rejections; a broad tool-use label does not hide an observed report-value mismatch. No provider defect is inferred without evidence.','']
 for r in d['models']:
  if r.get('independent_causality'):
   lines+=['### '+r['model'],'',failure_detail(r)+'.','',tool_detail(r)+'. Model tool errors are counts, not an inferred recovery count.','']
   for key in ['baseline','final']:
    report=(r.get('written_reports_offline') or {}).get(key,{})
    stage=r.get(key) or {};readback=stage.get('readback_checks') or {}
    lines+=['**'+key+' report fields**: '+score_label(r,key)+'. Runner stage passed: '+str(stage.get('passed','not completed'))+'; recorded readback checks: '+str(sum(readback.values()))+'/'+str(len(readback))+'. Report-field accuracy alone does not establish workflow completion.','']
    if report.get('field_checks'):lines+=['| Exact field | Check |','|---|---|']+['| '+field+' | '+status+' |' for field,status in report['field_checks'].items()]+['']
 lines+=['','## Request metrics and limits','','The JSON preserves every recorded timing channel (first SSE, model delta/text, reasoning, visible text and tool), usage, prompt/cached/new/generated counts, server timings and completed partial-attempt requests. Prompt or wall time is not substituted for TTFT. No private persona, tool bodies, fixture answers or local paths are published.','']+['- '+x for x in d['limits']];stem.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode())

def owner_identity(pid):
 import ctypes
 from ctypes import wintypes
 k=ctypes.WinDLL('kernel32',use_last_error=True);k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE;k.GetProcessTimes.argtypes=[wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4;k.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)];k.CloseHandle.argtypes=[wintypes.HANDLE]
 h=k.OpenProcess(0x1000,False,pid)
 if not h:return None
 try:
  exitcode=wintypes.DWORD()
  if not k.GetExitCodeProcess(h,ctypes.byref(exitcode)) or exitcode.value!=259:return None
  c,e,kt,u=[wintypes.FILETIME() for _ in range(4)]
  if not k.GetProcessTimes(h,ctypes.byref(c),ctypes.byref(e),ctypes.byref(kt),ctypes.byref(u)):return None
  return (c.dwHighDateTime<<32)|c.dwLowDateTime
 finally:k.CloseHandle(h)

def main():
 p=argparse.ArgumentParser();p.add_argument('--aggregate',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--historical',type=Path,required=True);p.add_argument('--prior-cold',type=Path);p.add_argument('--output-stem',type=Path,required=True);p.add_argument('--follow',action='store_true');p.add_argument('--owner-pid',type=int);p.add_argument('--data-only',action='store_true');a=p.parse_args();last=None;owner_initial=owner_identity(a.owner_pid) if a.owner_pid else None
 while True:
  try:
   signature=sha(a.aggregate)+sha(Path(__file__))+(sha(a.prior_cold) if a.prior_cold and a.prior_cold.is_file() else '')+semantic_review(a.aggregate.parent/'causality-review.json')
   if signature!=last:
    agg=load(a.aggregate)
    if agg.get('version')!='simple-two-stage-v1':raise ValueError('Refusing a non-normal aggregate')
    # The final aggregate can arrive just before the independent CPU review.
    # Wait only after the completed sweep, so its last model is not omitted from final visuals.
    if not a.data_only and agg.get('finished_utc') and len(agg.get('models',{}))==len(agg.get('planned_models',[])):
     review_path=a.aggregate.parent/'causality-review.json'
     for _ in range(25):
      if review_path.is_file() and set(agg['models']).issubset(load(review_path).get('models',{})):break
      time.sleep(2)
    d=build(agg,load(a.inventory),load(a.historical),a.aggregate.parent,a.prior_cold);apply_causality(d,a.aggregate.parent/'causality-review.json');apply_supplemental_components(d);d['aggregate_sha256']=sha(a.aggregate);d['charts_deferred']=a.data_only;atomic(a.output_stem.with_suffix('.json'),d);write_markdown(d,a.output_stem) if a.data_only else render(d,a.output_stem);last=signature;status={'updated_utc':d['generated_utc'],'pid':os.getpid(),'status':d['status'],'recorded':d['recorded_models'],'planned':d['planned_models'],'counts':d['status_counts'],'model_or_api_calls':False};atomic(a.aggregate.parent/'normal-report-monitor-status.json',status);print(json.dumps(status),flush=True)
    if d['status']=='SWEEP_FINISHED':
     if not a.data_only:print(json.dumps({'comparison_charts':render_comparisons(d,load(a.historical),load(a.inventory),a.output_stem.parent)}),flush=True)
     break
  except Exception as e:
   print(json.dumps({'event':'report_blocker','error_type':type(e).__name__,'detail':str(e)}),flush=True)
   if not a.follow:raise SystemExit(1)
  if not a.follow:break
  if owner_initial and owner_identity(a.owner_pid)!=owner_initial:print('{"event":"owner_batch_ended_monitor_exit"}',flush=True);break
  if (a.aggregate.parent/'stop-report-monitor.json').exists():print('{"event":"owner_stop_control"}',flush=True);break
  time.sleep(5)
if __name__=='__main__':main()
