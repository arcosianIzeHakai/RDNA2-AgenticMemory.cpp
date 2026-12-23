"""Draw the measured bar report in the established black/red SVG design."""
import html,json,re
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'benchmarks/rx6800xt'
DATA=json.loads((OUT/'rolling-response-ttft.json').read_text(encoding='utf-8'))
COMPLEX=json.loads((OUT/'complex-workload.json').read_text(encoding='utf-8'))
W,H=1200,2780
im=Image.new('RGB',(W,H)); draw=ImageDraw.Draw(im)
for y in range(H):
 t=y/H; draw.line((0,y,W,y),fill=(int(11+14*t),int(11-3*t),int(13-t)))
original=(OUT/'performance-chart.svg').read_text(encoding='utf-8-sig')
defs=re.search(r'<defs>(.*?)</defs>',original,re.S).group(1)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI,Arial,sans-serif"><title>Measured Windows HIP runtime and rolling SSD cache performance</title><defs>{defs}</defs><rect width="1200" height="2780" fill="url(#bg)"/>']
WHITE='#F8F7F8'; MUTED='#B8B4BA'; RED='#FF4D42'; GRAY='#666570'
fonts={}
def font(size,bold=False):
 key=(size,bold)
 if key not in fonts: fonts[key]=ImageFont.truetype(r'C:\Windows\Fonts\seguisb.ttf' if bold else r'C:\Windows\Fonts\segoeui.ttf',size)
 return fonts[key]
def text(x,y,s,size=17,color=WHITE,bold=False):
 s=str(s);draw.text((x,y),s,font=font(size,bold),fill=color)
 svg.append(f'<text x="{x}" y="{y+size}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{html.escape(s)}</text>')
def rect(x,y,w,h,fill='#19191E',radius=10,stroke=None):
 draw.rounded_rectangle((x,y,x+w,y+h),radius=radius,fill=fill,outline=stroke,width=1)
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def bar(x,y,w,h,value,maximum,color='red'):
 rect(x,y,w,h,'#2A282F',4)
 length=max(1,w*value/maximum)
 if color=='red':
  for k in range(max(1,int(length))):
   q=k/max(1,length);draw.line((x+k,y,x+k,y+h),fill=(int(237+18*q),int(28+78*q),int(36+25*q)))
  svg.append(f'<rect x="{x}" y="{y}" width="{length:.2f}" height="{h}" rx="4" fill="url(#red)"/>')
 else:rect(x,y,length,h,color,4)
def icon(kind,x,y):
 svg.append(f'<use href="#icon-{kind}" x="{x}" y="{y}" width="25" height="25" color="{RED}"/>')
 # Match the reference outline symbols in the raster without an SVG dependency.
 if kind=='vision':
  draw.ellipse((x+1,y+5,x+24,y+19),outline=RED,width=2);draw.ellipse((x+9,y+9,x+16,y+16),outline=RED,width=2)
 elif kind=='text':
  draw.rectangle((x+2,y+3,x+23,y+20),outline=RED,width=2)
  draw.line((x+6,y+8,x+19,y+8),fill=RED,width=2);draw.line((x+6,y+13,x+16,y+13),fill=RED,width=2)
 else:
  draw.line((x+4,y+21,x+19,y+6),fill=RED,width=4);draw.arc((x+11,y+1,x+25,y+15),0,280,fill=RED,width=3)
def card(y,h,title,subtitle,kind='text'):
 rect(28,y,1144,h,'#16161B',16,'#38313A');icon(kind,48,y+22)
 text(86,y+17,title,25,bold=True);text(48,y+56,subtitle,15,MUTED)
def num(v):return f'{v:,}'
def ttft(r):return r['client_latency']['http_to_first_generated_delta_seconds']
cases=DATA['cases'];hist=DATA['historical_original_zero_cached'];weights=['Q4_K','Q4_K_S','Q4_K_S','Q4_K_M','Q4_K_S','Q4_K_S']
names=[c['label'] for c in cases]

# Original header treatment: red corner, white title and hardware line.
draw.polygon([(0,0),(1200,0),(1200,61),(175,61),(136,29),(0,29)],fill='#ED1C24')
svg.append('<path d="M0 0H1200V61H175L136 29H0Z" fill="url(#red)"/>')
text(1020,8,'750K',36,bold=True);text(40,79,'Msty Studio',44,bold=True)
text(40,132,'RX 6800 XT 16 GB  /  Windows HIP',28,bold=True)
text(40,177,'Ryzen 7 7800X3D   |   16 GB DDR5   |   8 CPU threads   |   6 measured model presets',17,MUTED)

card(220,548,'Decode after an SSD rolling-cache restore','Response 5, after worker reload. Higher t/s is better; TTFT measures the first generated delta.','text')
for i,c in enumerate(cases):
 r=c['responses'][4];y=312+i*70
 text(49,y,c['label'],19,bold=True)
 text(49,y+26,f'{weights[i]}  |  K {c["K"]} / V {c["V"]}',13,MUTED)
 bar(325,y+2,555,21,r['decode_t_s'],80)
 text(900,y-2,f'{r["decode_t_s"]:.2f} t/s',22,bold=True)
 text(325,y+30,f'{num(r["cached_tokens"])} cached  +  {num(r["new_tokens"])} new  ->  {num(r["generated_tokens"])} generated',14,MUTED)
 text(900,y+30,f'TTFT {ttft(r):.3f} s',15)

card(786,552,'Prefill: historical first request and current SSD restore','Gray: original first request, zero cached tokens. Red: current after-reload response.','tools')
for i,c in enumerate(cases):
 old=hist[i];r=c['responses'][4];y=879+i*65
 text(49,y,c['label'],18,bold=True)
 bar(325,y,518,13,old['prefill_t_s'],500,GRAY);text(860,y-5,f'{old["prefill_t_s"]:.2f} t/s',17,MUTED)
 bar(325,y+22,518,13,r['prefill_t_s'],500);text(860,y+17,f'{r["prefill_t_s"]:.2f} t/s',17)
 text(49,y+26,f'{num(old["new_tokens_prefilled"])} new / 0 cached',12,MUTED)
 text(325,y+40,f'Current: {num(r["new_tokens"])} new / {num(r["cached_tokens"])} cached',13,MUTED)
text(49,1283,'Different KV generations and input lengths; these are not an isolated same-KV before/after comparison.',14,MUTED)
text(49,1305,'Original snapshot creation was enabled. Current prompt timing includes synchronous snapshot I/O.',14,MUTED)

card(1356,536,'TTFT: live rolling cache and SSD restore after reload','Time from HTTP request to first generated delta. Lower seconds are better.','text')
text(325,1435,'LIVE CACHE',13,MUTED,bold=True);text(647,1435,'SSD AFTER RELOAD',13,RED,bold=True)
for i,c in enumerate(cases):
 live=ttft(c['responses'][2]);ssd=ttft(c['responses'][4]);y=1474+i*61
 text(49,y+3,c['label'],18,bold=True)
 bar(325,y,555,16,live,12,GRAY);text(900,y-5,f'{live:.3f} s',18,MUTED)
 bar(325,y+25,555,16,ssd,12);text(900,y+19,f'{ssd:.3f} s',20,bold=True)
text(49,1850,'Live and SSD values above map every model explicitly; native model load/reload is timed separately.',14,MUTED)

card(1910,350,'Verified presets and measured CPU / system RAM','Full GPU offload  |  Flash Attention  |  batch 512  |  output limit 32,768  |  requested context 750,000','tools')
for x,label in [(49,'MODEL / WEIGHTS'),(350,'K / V'),(610,'MICRO-BATCH'),(766,'CPU PEAK'),(916,'OWNED / FREE RAM')]:text(x,1990,label,12,MUTED,bold=True)
for i,c in enumerate(cases):
 y=2020+i*30;cpu=max(r['resources'].get('CPU_peak_percent',0) for r in c['responses'])
 text(49,y,f'{c["label"]}  |  {weights[i]}',15)
 text(350,y,f'{c["K"]} / {c["V"]}',15);text(640,y,'64' if i in (2,5) else '16',15)
 text(790,y,f'{cpu:.0f}%',15);text(921,y,f'{c["peak_owned_system_RAM_GB"]:.3f} / {c["minimum_free_system_RAM_GB"]:.3f} GB',14)
text(49,2218,'CPU peak is sampled across measured response windows; RAM is the sequence peak / minimum free.',13,MUTED)

card(2278,402,'Task adherence and accuracy','Measured cache-function tests passed; the separate complex agent challenge did not.','tools')
text(49,2364,'6 / 6 cache sequences passed  |  30 actual responses  |  3 user prompts per model',21,bold=True)
text(49,2400,'One real filesystem read, tool-result answer, live fact follow-up, title retention and SSD fact recall.',15,MUTED)
text(49,2428,'Active persona + 9 skill catalogue entries + 123 offered tools; not 123 executed tools.',15,MUTED)
icon('vision',49,2460);text(86,2458,'Earlier four 9B checks: two dependent reads + image recognition passed.',16)
text(49,2499,'Complex CSV stage 1: 0 / 6 passed. Stages 2 and 3 were not reached.',19,RED,bold=True)
reasons=['12-request loop; no final','reply 6/13  |  saved 4/13','12-request loop; no final','reply 5/13  |  saved 5/13','12-request loop; no final','reply 0/13  |  saved 1/13']
for i,c in enumerate(COMPLEX['cases']):
 col=i%2;row=i//2;text(49+col*555,2537+row*29,f'{c["label"]}: {reasons[i]}',14,MUTED)
text(49,2639,'Field scores check required schema, nesting, types and values; they are not pure arithmetic scores.',13,MUTED)
text(40,2702,'80 GB per-file / per-model SSD ceiling  |  20 GB free-disk reserve  |  bounded 8 MiB transfers',16,bold=True)
text(40,2732,'750k context allocated; approximately 29k-36k tokens populated in these cache tests. Detailed tables and scope in README.',13,MUTED)
svg.append('</svg>')
(OUT/'runtime-performance-report.svg').write_text('\n'.join(svg),encoding='utf-8',newline='\n')
im.save(OUT/'runtime-performance-report.png',optimize=True)
print(json.dumps({'PNG':str(OUT/'runtime-performance-report.png'),'size':[W,H],'measured_responses':DATA['response_count']}))
