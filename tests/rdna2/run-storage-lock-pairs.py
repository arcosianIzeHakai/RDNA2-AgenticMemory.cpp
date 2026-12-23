"""Three guarded CPU component pairs; no native model/GPU or95% claim."""
import argparse,hashlib,json,os,statistics,subprocess,sys
from pathlib import Path
import psutil

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def dump(path,value):path.write_bytes((json.dumps(value,indent=2)+'\n').encode())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['held-exe','unlocked-exe','profile-root','seed','output']:p.add_argument('--'+name,required=True,type=Path)
    a=p.parse_args();out=a.output.resolve()
    if out.drive.upper()!='D:' or out.exists():raise ValueError('Fresh D result directory required')
    forbidden={'clang++.exe','clang.exe','ninja.exe','cmake.exe','llama-server.exe','diskspd.exe'}
    if any((x.info['name'] or '').lower() in forbidden for x in psutil.process_iter(['name'])):raise RuntimeError('Competing build/model/disk job active')
    out.mkdir(parents=True);seed_hash=sha(a.seed);exes={'held':a.held_exe.resolve(),'unlocked':a.unlocked_exe.resolve()}
    result={'scope':__doc__,'logical_bytes':635847688,'chunk_bytes':8388608,'seed_sha256':seed_hash,'binary_sha256':{k:sha(v) for k,v in exes.items()},'order':[[1,'held'],[1,'unlocked'],[2,'unlocked'],[2,'held'],[3,'held'],[3,'unlocked']],'rows':[],'note':'Odd pair count uses alternating pair order; no handpicked samples/default adoption.'}
    fingerprint=None
    for pair,arm in result['order']:
        run=out/f'p{pair}-{arm}'
        command=[sys.executable,'-B',str(Path(__file__).with_name('run-storage-throughput.py')),'--binary',str(exes[arm]),'--output',str(run),'--trace-profile-root',str(a.profile_root.resolve()),'--worker-arg','8388608','--worker-arg',str(a.seed.resolve()),'--worker-arg','635847688','--scope',f'PairedCPUcomponent pair{pair}/{arm}; sameprofile/seed/bytes; noGPU/no95claim']
        subprocess.run(command,check=True)
        completion=json.loads((run/'completion.json').read_bytes());data=json.loads((run/'fixture/results.json').read_bytes())
        if not completion['passed'] or len(data['cases'])!=2:raise RuntimeError('Component/guard did not pass')
        first,second=data['cases'];s=first['save'];r=first['restore']
        current=[data['profile_schema'],data['profile_revision'],data['profile_calibrated_unix_seconds'],data['volume_identity'],s['io_mode'],s['io_block_bytes'],s['io_queue_depth'],r['io_mode'],r['io_block_bytes'],r['io_queue_depth']]
        if fingerprint is None:fingerprint=current
        if current!=fingerprint or data['volume_profile_status']!=1:raise RuntimeError('Profile changed; comparison not matched')
        if sha(run/'fixture/producer-seed.bin')!=seed_hash:raise RuntimeError('Input seed mismatch')
        for case in data['cases']:
            if not case['passed_integrity'] or not case['single_payload_read'] or case['logical_bytes']!=635847688:raise RuntimeError('Payload verification mismatch')
        result['rows'].append({'pair':pair,'arm':arm,'save_MBps':first['save_MBps'],'restore_first_MBps':first['restore_MBps'],'restore_second_MBps':second['restore_MBps'],'save_total_ms':first['save_total_ms'],'writefile_api_ms':s['io_submit_api_ms'],'submit_mutex_wait_ms':s['io_submit_mutex_wait_ms'],'error_mutex_wait_ms':s['io_error_mutex_wait_ms'],'ring_producer_wait_ms':s['producer_wait_ms'],'hash_leaf_work_wall_sum_ms':s['hash_leaf_work_wall_sum_ms'],'profile_fingerprint':current,'actual_framed_bytes':first['actual_framed_bytes'],'run':str(run)})
        dump(out/'comparison.json',result)
    result['median_MBps']={arm:{field:statistics.median(x[field] for x in result['rows'] if x['arm']==arm) for field in ['save_MBps','restore_first_MBps','restore_second_MBps']} for arm in exes}
    result['paired_save_ratios']=[next(x['save_MBps'] for x in result['rows'] if x['pair']==pair and x['arm']=='unlocked')/next(x['save_MBps'] for x in result['rows'] if x['pair']==pair and x['arm']=='held') for pair in range(1,4)]
    result['completed']=True;result['new_default_adopted']=False;result['native_95percent_gate_passed']=False
    dump(out/'comparison.json',result);print(json.dumps({'medians':result['median_MBps'],'paired_save_ratios':result['paired_save_ratios']},indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
