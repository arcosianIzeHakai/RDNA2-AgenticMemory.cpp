import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='8'
import ctypes as C
import json
import math
from pathlib import Path
import struct
import numpy as np

import argparse
parser=argparse.ArgumentParser(description='CPU codec/online-softmax checks; loads only ggml-base.dll, never a model or GPU')
parser.add_argument('--runtime-dir',type=Path,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
out=args.output_dir.resolve()
out.mkdir(parents=True,exist_ok=True)
k=C.WinDLL('kernel32');k.GetCurrentProcess.restype=C.c_void_p
k.SetProcessAffinityMask.argtypes=[C.c_void_p,C.c_size_t]
k.SetPriorityClass.argtypes=[C.c_void_p,C.c_uint]
assert k.SetProcessAffinityMask(k.GetCurrentProcess(),255)
assert k.SetPriorityClass(k.GetCurrentProcess(),0x4000)
runtime=args.runtime_dir.resolve()
directory=os.add_dll_directory(str(runtime))
lib=C.CDLL(str(runtime/'ggml-base.dll'))
class Traits(C.Structure):
    _fields_=[('name',C.c_char_p),('block',C.c_longlong),('interleave',C.c_longlong),
              ('size',C.c_size_t),('quant',C.c_bool),('to_float',C.c_void_p),('from_float',C.c_void_p)]
lib.ggml_get_type_traits.argtypes=[C.c_int];lib.ggml_get_type_traits.restype=C.POINTER(Traits)
to_float=C.CFUNCTYPE(None,C.c_void_p,C.POINTER(C.c_float),C.c_longlong)
rng=np.random.default_rng(72413)
checked=0
def check(value):
    global checked
    checked+=1
    if not value: raise AssertionError(checked)

def decode(blob,kind):
    d=struct.unpack('<e',blob[:2])[0]
    values=np.empty(32,np.float32)
    if kind==2:
        for i in range(16):
            values[i]=np.float32((blob[2+i]&15)-8)*np.float32(d)
            values[i+16]=np.float32((blob[2+i]>>4)-8)*np.float32(d)
    else:
        offset=2 if kind==45 else 4
        minimum=np.float32(0) if kind==45 else np.float32(struct.unpack('<e',blob[2:4])[0])
        qh=int.from_bytes(blob[offset:offset+4],'little')
        for i in range(16):
            b=blob[offset+4+i%8];p=i//8
            lo=((b>>(2*p))&3)|(((qh>>i)&1)<<2)
            hi=((b>>(2*p+4))&3)|(((qh>>(i+16))&1)<<2)
            if kind==45:
                values[i]=np.float32(lo-4)*np.float32(d)
                values[i+16]=np.float32(hi-4)*np.float32(d)
            else:
                values[i]=np.float32(lo)*np.float32(d)+minimum
                values[i+16]=np.float32(hi)*np.float32(d)+minimum
    return values

for kind,size,name in ((2,18,b'q4_0'),(45,14,b'q3_0'),(46,16,b'q3_1')):
    trait=lib.ggml_get_type_traits(kind).contents
    check(trait.name==name and trait.block==32 and trait.size==size)
    fn=to_float(trait.to_float)
    for _ in range(128):
        lead=struct.pack('<ee',float(rng.uniform(-2,2)),float(rng.uniform(-2,2))) if kind==46 else struct.pack('<e',float(rng.uniform(-2,2)))
        blob=lead+rng.bytes(size-len(lead))
        source=C.create_string_buffer(blob);target=(C.c_float*32)()
        fn(source,target,32)
        check(np.array_equal(np.ctypeslib.as_array(target),decode(blob,kind)))

# Exact source index mapping: each side/head/token writes every D256 element once.
mapping=[]
for thread in range(256):
    side,pair=divmod(thread,128);ib,iqs=divmod(pair,16)
    mapping.extend(((side,ib*32+iqs),(side,ib*32+iqs+16)))
check(len(mapping)==512 and len(set(mapping))==512)
for length in (1,255,256,257,4095,4096,4097,8191,8192,8193):
    seen=[]
    for begin in range(0,length,4096):
        true=min(4096,length-begin);padded=(true+255)//256*256
        check(padded<=4096 and padded>=true)
        seen.extend(range(begin,begin+true))
        check(all(begin+i>=length for i in range(true,padded)))
    check(seen==list(range(length)))

# FP32 online merge compared with full softmax. Include all-masked partials,
# all-masked rows, causal suffixes, highly skewed maxima and softcaps.
max_abs=max_rel=0.0;cases=0
for length in (255,257,4095,4096,4097,8191,8192,8193):
  for softcap in (0.0,1.7):
    rows,D=12,256
    logits=rng.normal(0,3,(rows,length)).astype(np.float32)
    if softcap: logits=np.float32(softcap)*np.tanh(logits/np.float32(softcap))
    logits[0,:]=-np.inf
    logits[1,1:]=-np.inf
    logits[2,:min(4096,length)]=-np.inf
    for row in range(3,rows): logits[row,min(length,max(1,length-(rows-row))):]=-np.inf
    values=rng.normal(0,.2,(length,D)).astype(np.float32)
    def partial(l,v):
        m=np.max(l,axis=1);safe=np.where(np.isfinite(m),m,np.float32(0))
        w=np.exp(l-safe[:,None]).astype(np.float32);den=w.sum(axis=1,dtype=np.float32)
        n=w@v;o=np.divide(n,den[:,None],out=np.zeros_like(n),where=den[:,None]>0)
        return o,m,den
    reference,_,_=partial(logits,values)
    accum=np.zeros((rows,D),np.float32);am=np.full(rows,-np.inf,np.float32);ad=np.zeros(rows,np.float32)
    for begin in range(0,length,4096):
        o,bm,bd=partial(logits[:,begin:begin+4096],values[begin:begin+4096])
        havea=ad>0;haveb=bd>0;m=np.where(havea&haveb,np.maximum(am,bm),np.where(havea,am,np.where(haveb,bm,-np.inf)))
        wa=np.zeros(rows,np.float32);wb=np.zeros(rows,np.float32)
        np.exp(am-m,out=wa,where=havea);np.exp(bm-m,out=wb,where=haveb)
        accum=accum*wa[:,None]+o*(bd*wb)[:,None]
        ad=ad*wa+bd*wb;am=m
    actual=np.divide(accum,ad[:,None],out=np.zeros_like(accum),where=ad[:,None]>0)
    abs_err=float(np.max(np.abs(actual-reference)))
    rel=float(np.sqrt(np.sum((actual-reference)**2)/max(float(np.sum(reference**2)),1e-30)))
    max_abs=max(max_abs,abs_err);max_rel=max(max_rel,rel);cases+=1
    check(np.all(np.isfinite(actual)));check(abs_err<2e-6 and rel<2e-5)
result={'cpu_assertions_passed':checked,'online_merge_cases':cases,'max_abs':max_abs,'relative_rms':max_rel,
        'codec_reference':'actual existing ggml-base.dll q4_0/q3_0 CPU to_float','gpu_executed':False}
(out/'cpu-parity.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
