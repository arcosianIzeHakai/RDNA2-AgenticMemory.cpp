"""One guarded three-size engine diagnostic; no model/GPU or final95% claim."""
import argparse,hashlib,json,os,subprocess,time
from pathlib import Path
import psutil
from qwen4_spec_support import RuntimeGuard,dump

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(65536),b''):h.update(chunk)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binary',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--trace-profile-root',type=Path);p.add_argument('--worker-arg',action='append',default=[]);p.add_argument('--native-sample-id',default=None,help='Driver-assigned distinct native sample identity for this invocation (strict per-repeat pairing); stamped into launch/completion receipts');p.add_argument('--scope',default='Three-size CPU engine component; no GPU/native-KV or95percent promotion');a=p.parse_args()
    out=a.output.resolve()
    if out.drive.upper()!='D:' or out.exists():raise ValueError('Fresh D result directory required')
    if any((x.info['name'] or '').lower() in ('llama-server.exe','diskspd.exe') for x in psutil.process_iter(['name'])):raise RuntimeError('Native model or disk workload already running')
    out.mkdir(parents=True);(out/'tmp').mkdir();env=os.environ.copy();env.update(TEMP=str(out/'tmp'),TMP=str(out/'tmp'),PYTHONDONTWRITEBYTECODE='1')
    command=[str(a.binary.resolve()),str(out/'fixture')]
    if a.trace_profile_root:command.append(str(a.trace_profile_root.resolve()))
    command.extend(a.worker_arg)
    dump(out/'launch.json',{'argv':command,'binary_sha256':sha(a.binary),'scope':a.scope,'native_sample_id':a.native_sample_id})
    child=None;guard=None;code=None;error=None;start=time.monotonic()
    try:
        with (out/'stdout.log').open('wb') as stdout,(out/'stderr.log').open('wb') as stderr:
            child=subprocess.Popen(command,cwd=out,env=env,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));guard=RuntimeGuard(child,out);guard.start()
            dump(out/'owned-process.json',{'pid':child.pid,'created':psutil.Process(child.pid).create_time()})
            code=child.wait(timeout=120)
    except Exception as failure:error=repr(failure)
    finally:
        if child and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
        if guard:guard.close()
    passed=code==0 and guard is not None and not guard.violation and error is None
    dump(out/'completion.json',{'exit_code':code,'seconds':time.monotonic()-start,'guard_violation':guard.violation if guard else None,'error':error,'passed':passed,'native_sample_id':a.native_sample_id})
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
