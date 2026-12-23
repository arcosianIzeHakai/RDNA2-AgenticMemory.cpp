"""Render sanitized measured spec findings; no model/network/runtime operations."""
import json,html
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
j=json.loads((ROOT/'qwen4-spec-components-2026-12-10.json').read_bytes())
W,H=1400,1110
im=Image.new('RGB',(W,H),'#101217');d=ImageDraw.Draw(im)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="#101217"/>']
def rect(x,y,w,h,color):
 d.rectangle((x,y,x+w,y+h),fill=color);svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
def text(x,y,t,size=23,color='#f3f1ef',bold=False):
 f=ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib.ttf' if bold else 'segoeui.ttf'),size)
 assert d.textbbox((x,y),t,font=f)[2]<W-24,t
 d.text((x,y),t,font=f,fill=color)
 svg.append(f'<text x="{x}" y="{y+size}" font-family="Segoe UI, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}">{html.escape(t)}</text>')
text(44,26,'Qwen4 speculative features: cache proof vs output quality',34,bold=True)
text(44,78,'RX 6800 XT | ROCm 10.x | full 134-tool setup | requested 500K / allocated 500,224',22,'#b0b5bf')
text(44,113,'Target Q4 weights + Q8 K/V; official Q8 MTP head + Q8 draft K/V, n-max 3. Spec remains OFF by default.',21,'#b0b5bf')
rect(32,166,1336,357,'#191d24')
text(52,181,'POST-FIX FOCUSED READY + SSD RESTART: BOTH COMPONENTS PASS',26,'#efac78',True)
text(52,224,'Source 1be5e9c3b0ef | short probes only; measured decode bars do not establish a speed win.',21,'#b0b5bf')
for i,(key,label) in enumerate([('postfix_focused_ngram_cache_proof','ngRAM-mod'),('postfix_focused_mtp_cache_proof','External MTP')]):
 r=j[key];q=r['requests'][0];z=r['focused_prefix_restart']['request'];y=270+i*117
 text(52,y,label,25,bold=True)
 rect(270,y+5,560,32,'#343a45');rect(270,y+5,560*q['decode_tokens_per_second']/60,32,'#e26761' if i==0 else '#efac78')
 text(850,y,f"{q['decode_tokens_per_second']:.4f} tok/s | {q['generated_tokens']} generated",23)
 text(270,y+48,f"Restart SSD: {z['cached_prompt_tokens']:,} cached + {z['new_prompt_tokens']} new | {z['decode_tokens_per_second']:.4f} decode tok/s",22,'#b0b5bf')
text(52,495,'MTP cold draft counters: 40 accepted / 57 generated (70.1754%); short READY response only.',19,'#b0b5bf')
rect(32,547,1336,378,'#191d24')
text(52,563,'RETAINED FAILURE / QUALITY STAGES — NO DEFAULT ADOPTION',26,'#e26761',True)
rows=[('Initial ngRAM native stall','2,815 force-close log records at guard count 960; stream interrupted.','RUNTIME_NEW_MODE_STALL; token guard counts are not generated-token usage.'),('Guard-fix ngRAM code row','32,768 generated; length stop; 142,368 hidden-reasoning characters; zero visible answer.','Repeated paragraphs 36 times. High acceptance (30,879 / 31,005) coincided with repetition.'),('Matched MTP code row','2,281 reasoning + 23,805 visible characters; repeated class scaffolding four times.','Root bounded quality stop after third regeneration; final token/rate counters unavailable.')]
for i,(title,a,b) in enumerate(rows):
 y=612+i*98;text(52,y,title,23,bold=True);text(70,y+33,a,21);text(70,y+61,b,20,'#b0b5bf')
text(44,951,'Cache restoration works in the focused probes. Nontrivial useful-output quality did not qualify.',24,'#efac78',True)
text(44,996,'Exact native-versus-model cause remains unisolated. No compilation/correctness oracle or useful-output speedup claimed.',20,'#b0b5bf')
text(44,1031,'Earlier control book response also repeated; it is not a quality gold standard. Official row 1024 subset is not full SPEED-Bench.',20,'#b0b5bf')
text(44,1066,'All actual per-request TTFT, native timings, tokens, resource peaks and hashes: adjacent component JSON reports.',20,'#b0b5bf')
svg.append('</svg>');stem=ROOT/'qwen4-spec-findings-2026-12-10';im.save(stem.with_suffix('.png'));stem.with_suffix('.svg').write_bytes('\n'.join(svg).encode())
print(stem.name)
