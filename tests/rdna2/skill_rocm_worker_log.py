"""Strict retained-startup facts for an owner-created ROCm direct-I/O worker."""
import os
from pathlib import Path
import re

from golden_trace_gate import require


def parse_rocm_dio_log(text, expected_model):
    require(isinstance(text,str))
    require(not re.search(r"fall(?:ing)?\s+back\s+to\s+buffered|failed to open[^\n]*unbuffered|falling back[^\n]*I/O",text,re.I))
    modes=set(re.findall(r"loading model tensors[^\n]*\(load_mode\s*=\s*([^)]+)\)",text))
    require(modes=={"dio"})
    loaded=set(re.findall(r"loaded meta data[^\n]*? from (.+?) \(version GGUF",text))
    target=os.path.normcase(str(Path(expected_model).resolve(strict=True)))
    require(len(loaded)==1 and {os.path.normcase(str(Path(path).resolve(strict=True))) for path in loaded}=={target})
    require(not re.search(r"additional\s+[1-9]\d*\s+GGUF|appended extra GGUF|GGUF split",text))
    require(re.search(r"\bsrv\b[^\n]*\bmodel loaded\b",text))
    endpoints=set(re.findall(r"listening on http://127\.0\.0\.1:(\d+)\b",text))
    require(len(endpoints)==1)
    devices=set(re.findall(r"using device (ROCm\d+)\b",text))
    require(len(devices)==1)
    device=next(iter(devices))
    architectures={index:set() for index in re.findall(r"Device\s+(\d+):",text)}
    for index,arch in re.findall(r"Device\s+(\d+):[^\n]*?\b(gfx[0-9a-f]+)\b",text):architectures.setdefault(index,set()).add(arch)
    require(architectures.get(device[4:])=={"gfx1030"})
    def number(name,context=False):
        prefix=r"llama_context:[^\n]*?" if context else ""
        values=set(re.findall(prefix+rf"\b{name}\s*=\s*(\d+)\b",text))
        require(len(values)==1)
        return int(next(iter(values)))
    kv=set(re.findall(r"K \(([^)]+)\):[^\n]*V \(([^)]+)\):",text))
    require(len(kv)==1)
    kv_devices=sorted(set(re.findall(r"\b(CPU|ROCm\d+) KV buffer size",text)))
    require(device in kv_devices)
    flash=set(re.findall(r"\bflash_attn\s*=\s*(enabled|disabled)\b",text))
    require(len(flash)==1)
    offload=set(re.findall(r"offloaded (\d+)/(\d+) layers to GPU",text))
    require(len(offload)==1)
    offloaded,total=map(int,next(iter(offload)))
    require(0<offloaded<=total)
    settings={"n_ctx":number("n_ctx",True),"n_ctx_slot":number("n_ctx_slot"),
        "n_batch":number("n_batch",True),"n_ubatch":number("n_ubatch",True),
        "n_seq_max":number("n_seq_max",True),"n_threads":number("n_threads"),
        "flash_attention":next(iter(flash))=="enabled","kv_k":next(iter(kv))[0],"kv_v":next(iter(kv))[1],
        "kv_device":"+".join(kv_devices),"kv_devices":kv_devices,"device":device,"gfx_arch":"gfx1030",
        "load_mode":"dio","offloaded_layers":offloaded,"model_layers":total}
    return {"effective_settings":settings,"loaded_model_path":target,"listener_port":int(next(iter(endpoints))),
            "loading_proof":"prelaunch_file_pin_and_complete_dio_startup_without_fallback"}
