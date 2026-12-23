"""Offline score only reports actually written by completed qualification records.
Never executes model/tools or publishes oracle answers. Does not alter frozen run receipts.
"""
import argparse,datetime,hashlib,importlib.util,json
from pathlib import Path

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(aggregate):
 data=load(aggregate);models=[]
 for name,record in data.get('models',{}).items():
  receipt_path=Path(record.get('private_result_file',''))
  if not receipt_path.is_file():continue
  receipt=load(receipt_path);attempt=(receipt.get('attempts') or [{}])[-1];ap=Path(attempt.get('attempt_directory',''));mapfile=ap/'project-location.json'
  if not mapfile.is_file():continue
  location=load(mapfile);project=Path(location.get('actual_project_path') or location.get('project_path') or attempt.get('project_directory',''));oracle_path=ap/'oracle.private.py'
  if not oracle_path.is_file():raise ValueError('Copied attempt-specific oracle unavailable; refusing another fixture')
  spec=importlib.util.spec_from_file_location('offline_'+hashlib.sha256(name.encode()).hexdigest()[:12],oracle_path);oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle);oracle.PROJECT=project
  baseline,final=oracle.expected();wanted={'baseline':baseline,'final':final,'audit':oracle.expected_audit()};scores={}
  for label,expected in wanted.items():
   path=project/'reports'/(label+'-report.json');total=len(dict(oracle.leaves(expected)))
   score={'written':path.is_file(),'required_fields':total,'fields_passed':None,'passed':None,'status':'not_written'}
   if path.is_file():
    score['report_sha256']=sha(path)
    try:
     s=oracle.score(path,expected);actual=dict(oracle.leaves(load(path)));wanted_fields=dict(oracle.leaves(expected));score.update(missing_field_count=len(set(wanted_fields)-set(actual)),mismatched_present_fields=[k for k in wanted_fields if k in actual and (type(actual[k]) is not type(wanted_fields[k]) or actual[k]!=wanted_fields[k])],baseline_numeric_fields_present=any(k.startswith('summary.') for k in actual) if label=='baseline' else None);score.update(fields_passed=s['fields_passed'],passed=s['passed'],extra_field_count=len(s['extra_fields']),status='exact' if s['passed'] else 'written_value_or_schema_mismatch',failed_field_count=s['fields_total']-s['fields_passed'])
    except (ValueError,TypeError,UnicodeError,json.JSONDecodeError):score.update(status='written_but_unparseable')
   scores[label]=score
  models.append({'model':name,'aggregate_category_unchanged':record.get('category'),'receipt_sha256':sha(receipt_path),'oracle_script_sha256':sha(oracle_path),'project_map_sha256':sha(mapfile),'workflow_tool_round_cap_reached':'exceeded28toolrounds' in str(attempt.get('error','')).replace(' ',''),'scores':scores,'independent_runtime_components':{'restart_passed':(record.get('restart') or {}).get('passed'),'ssd_restore_passed':((record.get('restart') or {}).get('cache') or {}).get('passed'),'archive_after_restart':{k:v for k,v in ((record.get('restart') or {}).get('archive') or {}).items() if isinstance(v,(bool,int,float))}},'score_scope':'Only existing written artifacts; missing final reports are not a claim that computed arithmetic was wrong.'})
 return {'schema':1,'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Independent offline partial artifact scores; completed aggregate records only; no oracle answers/model calls; frozen classifications unchanged','models':models}
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--aggregate',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();d=run(a.aggregate);a.output.write_bytes((json.dumps(d,indent=2)+'\n').encode());print(json.dumps({'models_scored':len(d['models']),'model_scores':[{m['model']:m['scores']} for m in d['models']]},indent=2))
