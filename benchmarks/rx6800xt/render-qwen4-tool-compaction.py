"""Render the sanitized Qwen4 tool-loop/compaction evidence; never reads private prompts.
Input is a manually reviewed metrics-only JSON produced AFTER the actual run.
No network/model/tool execution occurs here. Pillow is the only optional raster dependency.
"""
import argparse,html,json,math,datetime
from pathlib import Path

def validate(d):
    allowed={'schema','status','date','workload_label','source_checkpoint','runtime_files','device','model','binary_sha256','source_commit','upstream_commit','requested_context','allocated_context','configuration','setup','requests','compaction','checks','resources','limitations','raw_evidence_sha256'}
    if set(d)-allowed:raise ValueError('Unreviewed top-level fields; public data must contain metrics only')
    if not d.get('requests'):raise ValueError('No actual request measurements provided')
    for r in d['requests']:
        keys={'index','phase','prompt_tokens_raw_before_compaction','prompt_tokens','cached_tokens','new_tokens','generated_tokens','prefill_tps','decode_tps','first_sse_s','first_model_delta_s','first_model_text_s','first_reasoning_s','first_visible_s','first_tool_s','http_status','stream_complete','actual_tool_calls'}
        if set(r)-keys:raise ValueError('Unreviewed request fields; response content must stay private')
        for k,v in r.items():
            if k not in ('phase',) and v is not None and (not isinstance(v,(int,float,bool)) or not math.isfinite(v)):raise ValueError('Metric must be finite numeric/bool or null: '+k)
    if d.get('status')=='pass' and (not d.get('checks') or not all(v is True for v in d['checks'].values())):raise ValueError('PASS requires all explicit checks true')

def render(data,stem,font_dir=None):
    validate(data)
    from PIL import Image,ImageDraw,ImageFont
    N=len(data['requests']);W=2000;H=1210+N*190
    C={'bg':'#101217','panel':'#191d24','fg':'#f3f1ef','muted':'#aeb4bf','grid':'#343a45','red':'#e26761','orange':'#efac78'}
    im=Image.new('RGB',(W,H),C['bg']);draw=ImageDraw.Draw(im);svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',f'<rect width="{W}" height="{H}" fill="{C["bg"]}"/>']
    fonts=Path(font_dir or ('C:/Windows/Fonts' if Path('C:/Windows/Fonts').exists() else '/usr/share/fonts/truetype/dejavu'))
    def font(n,b=False):
        for name in (('segoeuib.ttf' if b else 'segoeui.ttf'),('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')):
            if (fonts/name).is_file():return ImageFont.truetype(str(fonts/name),n)
        return ImageFont.load_default()
    def text(x,y,s,n=24,color='fg',bold=False):
        fill=C.get(color,color);draw.text((x,y),s,font=font(n,bold),fill=fill);svg.append(f'<text x="{x}" y="{y+n}" fill="{fill}" font-family="Segoe UI,Arial,sans-serif" font-size="{n}" font-weight="{700 if bold else 400}">{html.escape(s)}</text>')
    def rect(x,y,w,h,col):
        fill=C[col];draw.rounded_rectangle((x,y,x+w,y+h),radius=5,fill=fill);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}"/>')
    text(65,35,'QWEN4  /  MEASURED REQUEST EVIDENCE',40,bold=True)
    text(65,93,'Observed status: '+data['status'].upper()+'  |  Single completed run; no controlled speedup attribution.',26,'orange')
    text(65,143,f"Requested {data['requested_context']:,} / allocated {data['allocated_context']:,} context; actual q8_0 K/V.",25)
    text(65,188,data.get('workload_label','Live tool loop + native compaction; short initial user request.'),24,'muted')
    text(65,233,'Raw input size, evaluated tokens and projected prompt size are separate measurements.',24,'muted')
    rect(65,285,1870,90,'panel');text(90,302,'REQUEST METRICS',26,bold=True);text(90,339,'Bars use per-column scales; unavailable values are labeled, never replaced with zero.',22,'muted')
    xcols=[(650,'Prefill tokens/s','prefill_tps','red'),(1110,'Decode tokens/s','decode_tps','orange'),(1550,'Streaming TTFT seconds','first_model_delta_s','red')]
    maxima={k:max([r.get(k) or 0 for r in data['requests']]+[1])*1.07 for _,_,k,_ in xcols}
    text(90,400,'Request / raw -> projected / cache / new / generated',21,'muted')
    for x,label,k,col in xcols:text(x,400,label,22,'muted')
    timing_fields=[('SSE','first_sse_s'),('Model delta','first_model_delta_s'),('Model text','first_model_text_s'),('Reasoning','first_reasoning_s'),('Visible','first_visible_s'),('Tool','first_tool_s')]
    for i,r in enumerate(data['requests']):
        y=447+i*190;rect(65,y-5,1870,180,'panel');text(90,y,f"{r['index']:02d}  {r.get('phase','request')}",25,bold=True)
        fmt=lambda v:'n/r' if v is None else f'{v:,}'
        text(90,y+40,' / '.join(fmt(r.get(k)) for k in ['prompt_tokens_raw_before_compaction','prompt_tokens','cached_tokens','new_tokens','generated_tokens']),19,'muted')
        text(90,y+83,f"HTTP {r.get('http_status','n/r')} / actual tool calls {r.get('actual_tool_calls','n/r')}",20,'muted')
        for x,label,k,col in xcols[:2]:
            v=r.get(k);rect(x,y+65,300,22,'grid')
            if v is not None:rect(x,y+65,max(1,300*v/maxima[k]),22,col)
            text(x,y+8,'not recorded' if v is None else f'{v:,.4f}',28,bold=True)
        for j,(label,key) in enumerate(timing_fields):
            v=r.get(key);text(1550,y+j*25,label,19,'muted');text(1710,y+j*25,'not observed' if v is None else f'{v:.6f}',19)
    y=467+N*190;checks=data.get('checks',{});text(65,y,f'Verification: {sum(v is True for v in checks.values())} / {len(checks)} explicit checks passed; complete checks are in the report.',23,'muted')
    comp=data.get('compaction',{});before=comp.get('raw_before_tokens');after=comp.get('projected_after_tokens')
    rect(65,y+55,905,245,'panel');text(90,y+70,'COMPACTION / RAW VS PROJECTED TOKENS',25,bold=True)
    scale=max(before or 0,after or 0,1)*1.05
    for j,(label,v,col) in enumerate([('Before',before,'red'),('After',after,'orange')]):
        yy=y+119+j*76;text(90,yy,label+': '+('not recorded' if v is None else f'{v:,}'),23)
        rect(90,yy+36,845,18,'grid')
        if v is not None:rect(90,yy+36,max(1,845*v/scale),18,col)
    rect(1000,y+55,935,245,'panel');text(1025,y+70,'MEASURED HOST RESOURCES',25,bold=True)
    resources=data.get('resources',{});resource_fields=[('Guard peak resident','peak_resident_bytes_guarded'),('Minimum system available','minimum_system_available_bytes_guarded'),('Process peak resident','peak_resident_bytes_entire500k_process'),('Process private commit','peak_private_commit_bytes_entire500k_process')]
    for j,(label,key) in enumerate(resource_fields):
        v=resources.get(key);text(1025,y+113+j*36,label+': '+('not recorded' if v is None else f'{v/2**30:.3f} GiB'),23)
    text(65,y+330,'Memory sampler scopes differ. Private commit includes GPU backing store; it is not resident CPU RAM.',23,'muted')
    for j,s in enumerate(data.get('limitations',[])[:4]):text(65,y+375+j*34,s[:165],21,'muted')
    text(65,H-55,'Source: sanitized metrics JSON; prompts, persona, tool bodies, credentials and local paths are excluded.',21,'muted')
    svg.append('</svg>');stem=Path(stem);im.save(stem.with_suffix('.png'));stem.with_suffix('.svg').write_bytes(('\n'.join(svg)+'\n').encode())
    f=lambda v,places=4:'not recorded' if v is None else f'{v:,.{places}f}'
    lines=['# Qwen4 measured request evidence','',f"**Status: {data['status']}**. {data['date']}. This is one completed run, not controlled performance attribution.",'',f"![Measured request metrics]({stem.name}.png)",'',f"[SVG]({stem.name}.svg) Ã‚Â· [Sanitized data]({stem.name}.json)",'','| Configuration | Recorded value |','|---|---|']
    for k in ['device','model','binary_sha256','source_commit','source_checkpoint','upstream_commit','requested_context','allocated_context']:lines.append('| '+k+' | '+str(data.get(k,'not recorded'))+' |')
    lines+=['','## Measured requests','','Raw token counts describe input before native compaction; prompt usage describes the evaluated projection. Repeated cache-prefix counts are not unique tokens.','', '| Request | Phase | Raw prompt | Projected prompt | Cached | New | Generated | Prefill t/s | Decode t/s | First model delta s |','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in data['requests']:lines.append('| '+' | '.join([str(r['index']),r.get('phase','request')]+[str(r.get(k,'not recorded')) for k in ['prompt_tokens_raw_before_compaction','prompt_tokens','cached_tokens','new_tokens','generated_tokens']]+[f(r.get(k)) for k in ['prefill_tps','decode_tps','first_model_delta_s']])+' |')
    lines+=['','## Streaming timing fields','','Seconds from client request start; absent fields are not observed.','', '| Request | First SSE | First model delta | First model text | First reasoning | First visible | First tool |','|---:|---:|---:|---:|---:|---:|---:|']
    for r in data['requests']:lines.append('| '+str(r['index'])+' | '+' | '.join(f(r.get(key),6) for _,key in timing_fields)+' |')
    lines+=['',data.get('workload_label','Actual tool workflow; see explicit checks and limitations.'),'']
    for section in ['setup','configuration','compaction','checks','resources']:
        lines+=['','## '+section.replace('_',' ').capitalize(),'']
        for k,v in data.get(section,{}).items():lines.append('- '+k.replace('_',' ')+': '+json.dumps(v,ensure_ascii=False))
    lines+=['','## Limits','']+['- '+s for s in data.get('limitations',[])];lines+=['','Private persona, original messages, tool response bodies, credentials and local source paths are not included. Original evidence is retained privately; the public data contains only reviewed measurements and verification outcomes.']
    stem.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode())

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('sanitized_json',type=Path);ap.add_argument('--output-stem',type=Path);ap.add_argument('--font-dir');args=ap.parse_args();data=json.loads(args.sanitized_json.read_bytes());stem=args.output_stem or args.sanitized_json.with_suffix('');render(data,stem,args.font_dir)
