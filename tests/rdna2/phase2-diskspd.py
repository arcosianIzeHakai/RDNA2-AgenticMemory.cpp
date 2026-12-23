"""Independent Microsoft DiskSpd initial-ceiling harness. Default is preparation only."""
import argparse,ctypes,datetime,hashlib,json,os,subprocess,time,xml.etree.ElementTree as ET
from pathlib import Path
import psutil
BASE=Path(r'D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase1-20261210\phase2-verification')
SIZES=(100*1024**2,1024**3,3*1024**3)
EXE_SHA='dd4e57e1e8ccaf5d6437938f8aab7f17e9a1e6d8fba8a093006b7cadf16faea2'
def dump(p,j):p.write_bytes((json.dumps(j,indent=2)+'\n').encode())
def commit_headroom():
 from ctypes import wintypes
 class Performance(ctypes.Structure):
  _fields_=[('cb',wintypes.DWORD)]+[(k,ctypes.c_size_t)for k in('CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable','SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[(k,wintypes.DWORD)for k in('HandleCount','ProcessCount','ThreadCount')]
 api=ctypes.WinDLL('psapi',use_last_error=True).GetPerformanceInfo;api.argtypes=[ctypes.POINTER(Performance),wintypes.DWORD];api.restype=wintypes.BOOL
 info=Performance();info.cb=ctypes.sizeof(info)
 if not api(ctypes.byref(info),info.cb):raise ctypes.WinError(ctypes.get_last_error())
 return (info.CommitLimit-info.CommitTotal)*info.PageSize

def guard():
 if psutil.virtual_memory().available<2*1024**3:raise RuntimeError('Windows available RAM below 2GiB reserve')
 if psutil.Process().memory_info().rss>192*1024**2:raise RuntimeError('Harness resident memory exceeds192MiB workspace bound')
 headroom=commit_headroom()
 if headroom<192*1024**2:raise RuntimeError('System commit headroom below192MiB')
 return headroom
def flush_file(p):
 k=ctypes.WinDLL('kernel32',use_last_error=True);k.CreateFileW.restype=ctypes.c_void_p
 h=k.CreateFileW(str(p),0x40000000,3,None,3,0,None)
 if h==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
 try:
  start=time.perf_counter()
  if not k.FlushFileBuffers(ctypes.c_void_p(h)):raise ctypes.WinError(ctypes.get_last_error())
  return time.perf_counter()-start
 finally:k.CloseHandle(ctypes.c_void_p(h))
def initialize(p,size):
 # Independent untimed initialization, aligned unbuffered writes; no application cache files.
 k=ctypes.WinDLL('kernel32',use_last_error=True);k.CreateFileW.restype=ctypes.c_void_p;k.VirtualAlloc.restype=ctypes.c_void_p
 h=k.CreateFileW(str(p),0x40000000,0,None,1,0x20000000,None)
 if h==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
 chunk=4*1024**2;buf=k.VirtualAlloc(None,chunk,0x3000,4)
 if not buf:k.CloseHandle(ctypes.c_void_p(h));raise ctypes.WinError(ctypes.get_last_error())
 start=time.perf_counter()
 try:
  ctypes.memmove(buf,os.urandom(chunk),chunk)
  for offset in range(0,size,chunk):
   guard();count=min(chunk,size-offset);w=ctypes.c_ulong()
   if not k.WriteFile(ctypes.c_void_p(h),ctypes.c_void_p(buf),count,ctypes.byref(w),None)or w.value!=count:raise ctypes.WinError(ctypes.get_last_error())
  if not k.FlushFileBuffers(ctypes.c_void_p(h)):raise ctypes.WinError(ctypes.get_last_error())
 finally:k.VirtualFree(ctypes.c_void_p(buf),0,0x8000);k.CloseHandle(ctypes.c_void_p(h))
 return time.perf_counter()-start

def parse_xml(path):
 root=ET.fromstring(path.read_bytes());spans=root.findall('./TimeSpan')
 if not spans:raise ValueError('Unexpected DiskSpd XML schema; retain raw XML and stop')
 rows=[]
 for span in spans:
  seconds=float(span.findtext('TestTimeSeconds'));targets=span.findall('./Thread/Target')
  rb=sum(int(t.findtext('ReadBytes','0'))for t in targets);wb=sum(int(t.findtext('WriteBytes','0'))for t in targets)
  rows.append(dict(measured_seconds=seconds,read_bytes=rb,write_bytes=wb,read_decimal_MBps=rb/seconds/1e6,write_decimal_MBps=wb/seconds/1e6))
 return rows

def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--execute',action='store_true');a.add_argument('--disk-idle-confirmed',action='store_true');a.add_argument('--block-kib',type=int,default=1024);a.add_argument('--queue-depth',type=int,default=8);a.add_argument('--seconds',type=int,default=5);a.add_argument('--sizes-bytes',default=','.join(map(str,SIZES)));args=a.parse_args()
 sizes=tuple(int(x)for x in args.sizes_bytes.split(','))
 if len(sizes)!=3 or len(set(sizes))!=3 or any(x<=0 or x>4*1024**3 or x%512 for x in sizes):raise ValueError('Require three distinct bounded sector-aligned file lengths')
 if args.block_kib not in (64,256,1024,4096)or args.queue_depth not in(1,4,8)or not 1<=args.seconds<=5:raise ValueError('Outside bounded agreed candidate grid')
 if args.block_kib*1024*args.queue_depth>32*1024**2:raise ValueError('Raw I/O buffers exceed32MiB bound')
 exe=BASE/'tools/diskspd.exe'
 if hashlib.sha256(exe.read_bytes()).hexdigest()!=EXE_SHA:raise ValueError('Official executable pin mismatch')
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=BASE/('raw-'+stamp if args.execute else 'prepared-raw');out.mkdir(exist_ok=not args.execute)
 plan=dict(schema=1,scope='INITIAL independent raw component; NOT final matched runtime95%save/restore gate',tool='Microsoft DiskSpd v2.3',executable_sha256=EXE_SHA,sizes_bytes=sizes,block_bytes=args.block_kib*1024,queue_depth=args.queue_depth,threads=1,mode='unbuffered overlapped sequential',io_priority='normal',measurement_seconds_each=args.seconds,total_timed_seconds=6*args.seconds,calibration_not_simultaneous=True,durability='DiskSpd -Su excludes write-through; separate final FlushFileBuffers time recorded',workspace_budget_bytes=192*1024**2,raw_io_buffer_bound_bytes=args.block_kib*1024*args.queue_depth,system_available_reserve_bytes=2*1024**3,system_commit_headroom_reserve_bytes=192*1024**2,executed=args.execute)
 dump(out/'plan.json',plan)
 if not args.execute:print(json.dumps({'prepared':True,'executed':False,'plan':str(out/'plan.json')}));return
 if not args.disk_idle_confirmed:raise ValueError('Explicit coordination confirmation required before disk load')
 rows=[]
 for size in sizes:
  guard()
  if psutil.disk_usage(str(out)).free<size+4*1024**3:raise RuntimeError('Insufficient free-space headroom')
  target=out/f'owned-{size}.dat';init=initialize(target,size)
  try:
   for direction,write in [('read',0),('write',100)]:
    guard();stem=out/f'{size}-{direction}';cmd=[str(exe),f'-b{args.block_kib}K',f'-o{args.queue_depth}','-t1','-s',f'-w{write}','-Su',f'-d{args.seconds}','-W0','-C0','-I3','-D1000','-Rxml',str(target)]
    if write:cmd.insert(-1,'-Z1M')
    dump(stem.with_suffix('.command.json'),{'argv':cmd,'scope':'Owned regular file only'})
    peak=combined_peak=0;minimum=psutil.virtual_memory().available;minimum_commit=guard();start=time.perf_counter()
    with stem.with_suffix('.xml').open('wb')as stdout,stem.with_suffix('.stderr.txt').open('wb')as stderr:
     child=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
     try:
      while child.poll()is None:
       proc=psutil.Process(child.pid);rss=proc.memory_info().rss;peak=max(peak,rss);combined_peak=max(combined_peak,rss+psutil.Process().memory_info().rss);minimum=min(minimum,psutil.virtual_memory().available);minimum_commit=min(minimum_commit,guard())
       if rss+psutil.Process().memory_info().rss>192*1024**2:raise RuntimeError('Combined raw-tool+harness resident memory exceeds192MiB')
       if time.perf_counter()-start>args.seconds+20:raise TimeoutError('Bounded raw tool duration exceeded')
       time.sleep(.1)
     except BaseException:child.terminate();child.wait(timeout=10);raise
    if child.returncode:raise RuntimeError(f'DiskSpd exit{child.returncode}; retain stderr')
    flush=flush_file(target)if write else None
    row=dict(size_bytes=size,direction=direction,initialization_seconds_excluded=init,subprocess_wall_seconds=time.perf_counter()-start,final_flush_seconds=flush,tool_peak_resident_bytes=peak,combined_tool_harness_peak_resident_bytes=combined_peak,minimum_windows_available_bytes=minimum,minimum_system_commit_headroom_bytes=minimum_commit,rates=parse_xml(stem.with_suffix('.xml')),xml_sha256=hashlib.sha256(stem.with_suffix('.xml').read_bytes()).hexdigest(),verdict='RAW_COMPONENT_ONLY_NOT_RUNTIME_ACCEPTANCE')
    rows.append(row);dump(out/'results.json',{'plan':plan,'rows':rows,'completed':False});print(json.dumps(row),flush=True)
  finally:
   # Newly created regular scratch file only. No application cache is targeted.
   if target.parent.resolve()!=out.resolve()or not target.name.startswith('owned-'):raise RuntimeError('Unsafe scratch cleanup target')
   target.unlink(missing_ok=True)
 dump(out/'results.json',{'plan':plan,'rows':rows,'completed':True});print(json.dumps({'completed':True,'rows':len(rows),'output':str(out)}))
if __name__=='__main__':main()
