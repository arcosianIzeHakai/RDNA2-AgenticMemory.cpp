#!/usr/bin/env python3
"""Render the sanitized exploratory model qualification update."""
import html
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[2]
out = root / "benchmarks" / "rx6800xt"
data = json.loads((out / "model-qualification-update.json").read_text(encoding="utf-8"))
W, H = 2400, 2520
BG, PANEL, ALT = "#110d10", "#171518", "#211c20"
INK, MUTED, GREEN, GOLD, RED, LINE = "#f0edf0", "#b8b5bb", "#69d9ac", "#ff554f", "#ff5b63", "#393137"
image = Image.new("RGB", (W, H), BG)
draw = ImageDraw.Draw(image)
font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf"
bold_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeuib.ttf"
def font(size, bold=False):
    path = bold_path if bold and bold_path.exists() else font_path
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()

svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><title>RDNA2 exploratory model qualification</title><rect width="100%" height="100%" fill="{BG}"/>']

def txt(x, y, text, size=18, color=INK, bold=False):
    text = str(text)
    draw.text((x, y), text, font=font(size, bold), fill=color)
    weight = "700" if bold else "400"
    svg.append(f'<text x="{x}" y="{y+size}" fill="{color}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}" font-weight="{weight}">{html.escape(text)}</text>')

def panel(y, height, title, subtitle):
    draw.rounded_rectangle((34, y, W-34, y+height), radius=22, fill=PANEL, outline=LINE, width=2)
    svg.append(f'<rect x="34" y="{y}" width="{W-68}" height="{height}" rx="22" fill="{PANEL}" stroke="{LINE}" stroke-width="2"/>')
    txt(62, y+24, title, 29, GOLD, True)
    txt(62, y+66, subtitle, 18, MUTED)

def row_bg(y, height, index):
    if index % 2 == 0:
        draw.rectangle((52, y, W-52, y+height), fill=ALT)
        svg.append(f'<rect x="52" y="{y}" width="{W-104}" height="{height}" fill="{ALT}"/>')

def short_status(status):
    if status.startswith("PASS ON TARGETED"): return "PASS (TARGETED)", GREEN
    if status.startswith("PASS AFTER"): return "PASS AFTER RETRIES", GREEN
    if status.startswith("PASS WITH"): return "PASS; VISION CAVEAT", GOLD
    if status.startswith("PASS"): return "PASS", GREEN
    if status.startswith("PARTIAL"): return "PARTIAL", GOLD
    return "FAILED", RED

evidence_short = {
    "Mellum2.1 Instruct": "CSV correct; SSD fact recall",
    "Mellum2.1 Thinking": "CSV corrected; initial fact omitted",
    "Moon-Beam Research": "Exact CSV; SSD reload recall",
    "Moon-Beam-2": "CSV exact; SSD fact recall",
    "Moon-Beam Preview": "Wrong headers; no validated result",
    "Moon-Beam 8B A1B": "Invalid CSV calculations; repeated errors",
    "LFM Qwen3.8 NEO MAX": "Code as prose; wrong grouping",
    "LFM Hermes v3": "Repeated READY; unavailable tool",
    "Qwen3.6 FableVibes": "CSV + SSD recall; vision names inaccurate",
    "LFM2.5 Base": "Invalid PowerShell; output loop stopped",
    "LFM Hermes v2": "29k tokens without tool; SSD recall",
}

txt(60, 42, "RDNA2 MODEL QUALIFICATION - EXPLORATORY UPDATE", 38, INK, True)
txt(60, 100, data["hardware"], 22, MUTED)
txt(60, 139, "December 6, 2026 · " + data["global"], 18, MUTED)

panel(190, 730, "USER-SELECTED MODELS · Q8 KV AND COMPLEX WORKLOAD", "Latest measured response per model; requests are from different stages and are not a controlled speed comparison. TTFT = first generated model delta.")
headers = [(62,"Model / weight",17),(395,"KV / context",17),(665,"Cached",17),(790,"New",17),(890,"Prefill t/s",17),(1035,"Generated",17),(1175,"Decode t/s",17),(1325,"TTFT s",17),(1455,"Cache",17),(1570,"Task result",17),(1780,"Complex-workload evidence",17)]
for x,label,size in headers: txt(x, 280, label, size, GOLD, True)
for i,item in enumerate(data["candidate_models"]):
    y=315+i*51
    row_bg(y,47,i)
    status,color=short_status(item["status"])
    values=[(62,item["name"]+" · "+item["weight"]),(395,"q8_0/q8_0 · "+f'{item["context"]:,}'),(665,f'{item["cached"]:,}'),(790,f'{item["new"]:,}'),(890,f'{item["prefill"]:.2f}'),(1035,str(item["generated"])),(1175,f'{item["decode"]:.2f}'),(1325,f'{item["ttft"]:.3f}'),(1455,item["cache"]),(1570,status)]
    for x,value in values: txt(x,y+10,value,16,color if x==1570 else INK)
    txt(1780,y+10,evidence_short[item["name"]],15,MUTED)

panel(940, 342, "ORIGINAL SIX · CURRENT Q4/KV PRESETS AT MODEL-MAX ALLOCATION", "Load checks only at GGUF metadata context; no 1M-token prompt was populated. The Msty profile remains configured at 750,000 for these six models.")
load_headers=[(62,"Model",17),(410,"K / V",17),(700,"Allocated context",17),(930,"Ubatch",17),(1080,"Load s",17),(1215,"Process WS GB",17),(1450,"Free RAM min GB",17),(1690,"Result",17)]
for x,label,size in load_headers: txt(x,1032,label,size,GOLD,True)
for i,item in enumerate(data["original_max_q4_loads"]):
    y=1068+i*32;row_bg(y,30,i)
    vals=[(62,item["name"]),(410,item["kv"]),(700,f'{item["context"]:,}'),(930,item["ubatch"]),(1080,f'{item["load"]:.2f}'),(1215,f'{item["working_set"]:.2f}'),(1450,f'{item["free_min"]:.2f}'),(1690,"READY")]
    for x,value in vals: txt(x,y+4,value,16,GREEN if x==1690 else INK)

panel(1300, 316, "ORIGINAL SIX · Q8_0/Q8_0 AT MODEL-MAX CONTEXT", "The original 1M-family context settings were held to GGUF metadata for this isolated exploratory load sweep; current saved context was not edited.")
for x,label in [(62,"Model"),(410,"Context"),(650,"Ubatch"),(820,"Load outcome"),(1280,"Observed limit")]: txt(x,1392,label,17,GOLD,True)
for i,item in enumerate(data["original_max_q8_failures"]):
    y=1427+i*29;row_bg(y,27,i)
    outcome="GPU allocation failure" if "GPU KV" in item["failure"] else "Stopped by host RAM floor"
    for x,value in [(62,item["name"]),(410,f'{item["context"]:,}'),(650,item["ubatch"]),(820,outcome),(1280,item["failure"])]:
        txt(x,y+3,value,15,RED if x==820 else INK)

panel(1640, 390, "HERETIC TOOL-ERROR LOOP · Q4_0/Q3_1 DIAGNOSTIC", "Isolated one-tool test at 1,048,576 allocated context; not the complete Msty setup. Each request remained cached, but repeated PowerShell errors prevented task completion.")
for x,label in [(62,"Request"),(440,"Cached / new"),(700,"Generated"),(860,"Prefill t/s"),(1030,"Decode t/s"),(1200,"TTFT s"),(1370,"Wall s"),(1540,"Cache"),(1690,"Observed behavior")]: txt(x,1732,label,17,GOLD,True)
diagnostic_short = [
    "Guessed headers; invalid PowerShell",
    "Guessed UnitPrice; invalid .Sum.ToString()",
    "Misused grouped output and totals",
    "Repeated invalid group/sum expression; no call",
]
for i,item in enumerate(data["heretic_diagnostic"]):
    y=1768+i*48;row_bg(y,44,i)
    vals=[(62,item["request"]),(440,f'{item["cached"]:,} / {item["new"]:,}'),(700,item["generated"]),(860,f'{item["prefill"]:.2f}'),(1030,f'{item["decode"]:.2f}'),(1200,f'{item["ttft"]:.3f}'),(1370,f'{item["wall"]:.3f}'),(1540,item["cache"]),(1690,diagnostic_short[i])]
    for x,value in vals: txt(x,y+9,value,15,INK)

post = data["moonresearch_postguard"]
panel(2070, 400, "MOON-BEAM RESEARCH · POST-GUARD ROLLING RETEST", "Q8_0/Q8_0 · 131,072 allocated context · exact CSV result and SSD-restored fact recall. TTFT is first generated token; visible TTFT is first user-facing text.")
post_headers = [(62,"Response",17),(565,"Cached / new",17),(850,"Generated",17),(1010,"Prefill t/s",17),(1180,"Decode t/s",17),(1350,"TTFT s",17),(1510,"Visible TTFT s",17),(1740,"Cache",17),(1880,"Observed result",17)]
for x,label,size in post_headers: txt(x,2162,label,size,GOLD,True)
post_labels = ["CSV read", "PowerShell calculation", "Final answer", "After process reload"]
post_results = ["File read", "Exact totals", "Correct summary", "Facts recalled"]
for i,item in enumerate(post["responses"]):
    y=2198+i*44;row_bg(y,41,i)
    visible="—" if item["visible_ttft"] is None else f'{item["visible_ttft"]:.3f}'
    vals=[(62,post_labels[i]),(565,f'{item["cached"]:,} / {item["new"]:,}'),(850,item["generated"]),(1010,f'{item["prefill"]:.2f}'),(1180,f'{item["decode"]:.2f}'),(1350,f'{item["ttft"]:.3f}'),(1510,visible),(1740,item["cache_source"]),(1880,post_results[i])]
    for x,value in vals: txt(x,y+8,value,15,INK)
txt(62, 2390, f"At model startup: {post['startup_load_s']:.2f} s load · {post['load_process_working_set_peak_gb']:.2f} GB process working set · {post['load_min_free_ram_gb']:.2f} GB minimum free RAM. These are startup samples, not workload peaks.", 16, MUTED)
txt(60, 2482, "No new preset was promoted: model load, SSD reuse, and a passing complex workflow are separate gates.", 19, GOLD, True)
svg.append("</svg>")
(out / "model-qualification-update.svg").write_text("\n".join(svg), encoding="utf-8")
image.save(out / "model-qualification-update.png", optimize=True)

md = [
    "# Exploratory model qualification update (2026-12-06)",
    "",
    "![Exploratory model qualification metrics](model-qualification-update.png)",
    "",
    f"Hardware: {data['hardware']}. Tests used an isolated runtime and cache root. {data['global']}.",
    "",
    "This is a supplementary exploratory record. It preserves the existing 750k results in the main README. Candidate context values below are allocated windows from GGUF metadata; they are not claims that the full context was populated. The table reports the latest measured response per candidate, which may occur at a different workflow stage for each model. TTFT is request-to-first generated model delta, including reasoning when it is the first generated channel.",
    "",
    "## User-selected candidate set: q8 KV load and complex task",
    "",
    "| Model | Weight | KV | Allocated context | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Cache | Task outcome |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
]
for m in data["candidate_models"]:
    md.append(f"| {m['name']} | {m['weight']} | q8_0/q8_0 | {m['context']:,} | {m['cached']:,} | {m['new']:,} | {m['prefill']:.2f} t/s | {m['generated']} | {m['decode']:.2f} t/s | {m['ttft']:.3f} s | {m['cache']} | {m['status']} |")
md += ["", "### Complex-workload findings", "", "| Model | Result | Observed failure or qualification limit |", "|---|---|---|"]
for m in data["candidate_models"]:
    md.append(f"| {m['name']} | {m['status']} | {m['result']} |")
md += ["", "## Original six: maximum-context allocation checks", "", "All six current KV formats loaded at the GGUF context metadata shown below, using their existing microbatch settings. These were allocation/load checks only; the six saved Msty profiles remain configured at 750,000 context. No long-context prompt or complex workload was run at the larger allocated windows.", "", "| Model | K / V | Allocated context | Ubatch | Load | Process working set peak | Minimum free RAM |", "|---|---|---:|---:|---:|---:|---:|"]
for m in data["original_max_q4_loads"]:
    md.append(f"| {m['name']} | {m['kv']} | {m['context']:,} | {m['ubatch']} | {m['load']:.2f} s | {m['working_set']:.2f} GB | {m['free_min']:.2f} GB |")
md += ["", "## Original six: q8_0/q8_0 at maximum context", "", "| Model | Context | Ubatch | Outcome | Observed resource boundary |", "|---|---:|---:|---|---|"]
for m in data["original_max_q8_failures"]:
    outcome="GPU KV allocation failure" if "GPU KV" in m["failure"] else "Stopped by configured host-memory guard"
    md.append(f"| {m['name']} | {m['context']:,} | {m['ubatch']} | {outcome} | {m['failure']} |")
md += ["", "## Heretic: observed tool-error retry sequence", "", "The isolated prompt used one `execute_command` tool and did not reproduce the full Msty persona plus 123-tool schema. It still demonstrates the loop mechanism: the model guessed CSV columns, then generated new but invalid PowerShell after each detailed error. The dataset columns were `order_id`, `region`, `units`, and `unit_price`.", "", "| Request | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Wall | Cache | Outcome |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
for m in data["heretic_diagnostic"]:
    md.append(f"| {m['request']} | {m['cached']:,} | {m['new']:,} | {m['prefill']:.2f} t/s | {m['generated']} | {m['decode']:.2f} t/s | {m['ttft']:.3f} s | {m['wall']:.3f} s | {m['cache']} | {m['result']} |")
md += ["", "## Moon-Beam Research: post-guard rolling retest", "", "The earlier run failed after repeated PowerShell syntax errors. After updating the bridge guidance and CSV checks, the isolated Q8_0/Q8_0 candidate completed the exact CSV task with one read and one calculation tool call. The server was then restarted, and the same conversation identity restored the snapshot from SSD before the model repeated the tool-returned facts without tools. This is one targeted candidate retest; it does not qualify the other models or reproduce the full Msty tool suite.", "", f"Allocated context: {post['context']:,}; load time: {post['startup_load_s']:.2f} s; process working set peak during startup: {post['load_process_working_set_peak_gb']:.2f} GB; minimum free RAM during startup: {post['load_min_free_ram_gb']:.2f} GB. These resource values cover startup sampling only, not peak workload usage.", "", "| Response | Cached tokens | New tokens prefilled | Prefill | Generated tokens | Decode | TTFT | Visible TTFT | Cache |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
for item in post["responses"]:
    visible="not observed before tool call" if item["visible_ttft"] is None else f"{item['visible_ttft']:.3f} s"
    md.append(f"| {item['request']} | {item['cached']:,} | {item['new']:,} | {item['prefill']:.2f} t/s | {item['generated']} | {item['decode']:.2f} t/s | {item['ttft']:.3f} s | {visible} | {item['cache_source']} |")
md += ["", "Verified tool result: 6 rows; 21 units; gross sales $398.50; South highest at $137.00 (8 units). After restart, the SSD restore reported 30,808 cached tokens and 689 new prompt tokens. The model returned the ticket and all requested values correctly.", "", "## Preset decision", "", data["conclusion"], "", "The exploratory q8 results do not establish that q8 KV improves coherence. No candidate preset was promoted because the combined compatibility, cache, and complex-workload qualification did not pass for most candidates.", ""]
(out / "model-qualification-update.md").write_text("\n".join(md), encoding="utf-8")
print(f"Wrote {out / 'model-qualification-update.md'}")
print(f"Wrote {out / 'model-qualification-update.svg'}")
print(f"Wrote {out / 'model-qualification-update.png'}")
