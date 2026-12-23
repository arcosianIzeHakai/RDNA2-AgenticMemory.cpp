"""Focused Qwen4 resource guard and lossless SSE capture; no import-time execution."""
import ctypes,hashlib,json,os,threading,time,urllib.request,urllib.error
from pathlib import Path
import psutil
CEILING=14_000_000_000
RESERVE=2*1024**3
IO_WORKSPACE=192*1024**2
def compact(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
def sha(data):return hashlib.sha256(data).hexdigest()
def dump(path,value):
 path=Path(path);data=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode();tmp=path.with_name(path.name+'.tmp-'+str(os.getpid()));tmp.write_bytes(data);os.replace(tmp,path);json.loads(path.read_bytes())

class RuntimeGuard:
    def __init__(self,child,attempt):
        self.child=child;self.process=psutil.Process(child.pid);self.created=self.process.create_time();self.attempt=attempt;self.stopped=threading.Event();self.violation=None
        self.thread=threading.Thread(target=self.watch,daemon=True)
        dump(attempt/'test-guard-policy.json',{'runtime_owned_resident_ceiling':CEILING,'windows_available_reserve':RESERVE,'separate_IO_workspace':IO_WORKSPACE,'scope':'Owned server and descendant processes only; not futurePhase3 OSwide enforcement'})
    def start(self):self.thread.start()
    def watch(self):
        from ctypes import wintypes
        class Performance(ctypes.Structure):
            _fields_=[('cb',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ('CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable','SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[(k,wintypes.DWORD) for k in ('HandleCount','ProcessCount','ThreadCount')]
        info_api=ctypes.WinDLL('psapi',use_last_error=True).GetPerformanceInfo
        info_api.argtypes=[ctypes.POINTER(Performance),wintypes.DWORD];info_api.restype=wintypes.BOOL
        with (self.attempt/'resources.jsonl').open('x',encoding='utf8') as log:
            while not self.stopped.is_set() and self.child.poll() is None:
                try:
                    info=Performance();info.cb=ctypes.sizeof(info)
                    if not info_api(ctypes.byref(info),info.cb):raise ctypes.WinError(ctypes.get_last_error())
                    mem=self.process.memory_info();rss=mem.rss
                    for p in self.process.children(recursive=True):
                        try:rss+=p.memory_info().rss
                        except psutil.NoSuchProcess:pass
                    available=psutil.virtual_memory().available;headroom=(info.CommitLimit-info.CommitTotal)*info.PageSize
                    reason='available_below_2GiB' if available<RESERVE else 'owned_resident_above14GB' if rss>CEILING else 'commit_headroom_below192MiB' if headroom<IO_WORKSPACE else None
                    sample={'unix':time.time(),'rss':rss,'private_commit':getattr(mem,'private',None),'system_available':available,'commit_headroom':headroom,'reason':reason}
                    log.write(compact(sample)+'\n');log.flush()
                    if reason:
                        self.violation=sample;dump(self.attempt/'memory-guard-stop.json',sample)
                        if abs(self.process.create_time()-self.created)<.01:self.process.terminate()
                        break
                except psutil.NoSuchProcess:break
                except Exception as e:
                    self.violation={'reason':'guard_monitor_failed','error':str(e)};dump(self.attempt/'memory-guard-stop.json',self.violation)
                    if self.child.poll() is None:self.child.terminate()
                    break
                self.stopped.wait(.2)
    def close(self):self.stopped.set();self.thread.join(timeout=5)

def stream_request(url, headers, payload, rundir, ordinal, tool_progress_validator=None, model_delta_callback=None, validate_tool_calls=True):
    body=compact(payload).encode('utf-8');stem=f'request-{ordinal:03d}';dump(rundir/(stem+'.json'),payload)
    timing={k:None for k in ['first_sse_s','first_model_delta_s','first_model_text_s','first_reasoning_s','first_visible_s','first_tool_s']}
    content=[];reasoning=[];calls={};usage=None;server_timings=None;finish=[];done=False;start=time.perf_counter();http_status=None;stream_error=None;caught_error=None
    rawfile=(rundir/(stem+'.sse')).open('xb');events=(rundir/(stem+'-events.jsonl')).open('x',encoding='utf-8')
    def mark(key,elapsed):
        if timing[key] is None:timing[key]=elapsed
    def event(data):
        nonlocal usage,server_timings,done
        elapsed=time.perf_counter()-start;mark('first_sse_s',elapsed)
        if data=='[DONE]':done=True;return
        try:obj=json.loads(data)
        except Exception:
            events.write(compact({'elapsed_s':elapsed,'invalid_data':data})+'\n');events.flush();return
        events.write(compact({'elapsed_s':elapsed,'event':obj})+'\n');events.flush()
        if obj.get('usage') is not None:usage=obj['usage']
        if obj.get('timings') is not None:server_timings=obj['timings']
        if obj.get('error'):raise RuntimeError('Server stream error: '+compact(obj['error']))
        for choice in obj.get('choices',[]):
            if choice.get('index',0)!=0:raise RuntimeError('Unexpected multiple-choice stream')
            d=choice.get('delta') or {};visible=d.get('content');reason=d.get('reasoning_content') or d.get('reasoning')
            if visible:mark('first_model_delta_s',elapsed);mark('first_model_text_s',elapsed);mark('first_visible_s',elapsed);content.append(visible)
            if reason:mark('first_model_delta_s',elapsed);mark('first_model_text_s',elapsed);mark('first_reasoning_s',elapsed);reasoning.append(reason)
            for tc in d.get('tool_calls') or []:
                fn=tc.get('function') or {}
                # Host-assigned call IDs and empty role chunks are not generated
                # model tokens. Count the first actual function-name/argument delta.
                if fn.get('name') or fn.get('arguments'):
                    mark('first_model_delta_s',elapsed);mark('first_tool_s',elapsed)
                idx=tc.get('index',0);call=calls.setdefault(idx,{'id':'','type':'function','function':{'name':'','arguments':''}})
                if tc.get('id'):call['id']+=tc['id']
                fn=tc.get('function') or {};call['function']['name']+=fn.get('name','');call['function']['arguments']+=fn.get('arguments','')
                if tool_progress_validator is not None and fn.get('arguments'):tool_progress_validator(call)
            actual_delta=visible or reason or any((t.get('function') or {}).get('name') or (t.get('function') or {}).get('arguments') for t in d.get('tool_calls',[]))
            if actual_delta and model_delta_callback is not None:model_delta_callback({'elapsed_s':elapsed,'delta':d})
            if choice.get('finish_reason') is not None:finish.append(choice['finish_reason'])
    try:
        request=urllib.request.Request(url,data=body,headers=headers,method='POST')
        with urllib.request.urlopen(request,timeout=3600) as response:
            http_status=response.status;data=[]
            for line in response:
                rawfile.write(line);rawfile.flush();text=line.decode('utf-8','replace').rstrip('\r\n')
                if text.startswith('data:'):data.append(text[5:].lstrip(' '))
                elif not text and data:event('\n'.join(data));data=[]
            if data:event('\n'.join(data))
    except urllib.error.HTTPError as error:
        http_status=error.code;data=error.read();rawfile.write(data);stream_error=data.decode('utf-8','replace')
    except Exception as error:stream_error=str(error);caught_error=error
    finally:rawfile.close();events.close()
    ordered=[calls[k] for k in sorted(calls)];ids=[c['id'] for c in ordered]
    if validate_tool_calls and (any(not c['id'] or not c['function']['name'] for c in ordered) or len(ids)!=len(set(ids))):stream_error=(stream_error or '')+' Invalid tool-call IDs/names'
    assistant={'role':'assistant','content':''.join(content) or None}
    if reasoning:assistant['reasoning_content']=''.join(reasoning)
    if ordered:assistant['tool_calls']=ordered
    prompt=usage.get('prompt_tokens') if isinstance(usage,dict) else None;cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens') if isinstance(usage,dict) else None
    stats={'http_status':http_status,'request_sha256':sha(body),'timing_seconds':timing,'wall_seconds':time.perf_counter()-start,'usage':usage,'server_timings':server_timings,'prompt_tokens':prompt,'cached_prompt_tokens':cached,'new_prompt_tokens':prompt-cached if isinstance(prompt,int) and isinstance(cached,int) else None,'generated_tokens':usage.get('completion_tokens') if isinstance(usage,dict) else None,'prefill_tokens_per_second':server_timings.get('prompt_per_second') if isinstance(server_timings,dict) else None,'decode_tokens_per_second':server_timings.get('predicted_per_second') if isinstance(server_timings,dict) else None,'finish_reasons':finish,'done':done,'stream_error':stream_error,'assistant':assistant}
    if caught_error is not None and getattr(caught_error,'category',None):stats['stream_error_category']=caught_error.category
    dump(rundir/(stem+'-result.json'),stats)
    if stream_error or http_status!=200 or not done:
        failure=RuntimeError('Request failed; raw/partial stream and result preserved: '+str(stream_error))
        if caught_error is not None and getattr(caught_error,'category',None):
            failure.category=caught_error.category
        failure.partial_stats=stats
        raise failure from caught_error
    return stats

SOURCE_HELPER_SHA256={'resource_guard': '4577bd988c67394413d270fdfbd1a6af2105813e11b945d3d500796faaff4b4c', 'SSE_consumer': 'febcef2500eb19a19043af49439fad1b8725683d19ac151d2d401f1c951d64ee'}
