"""Export model-free protocol/stop evidence; never starts a model or server."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFont


def read(path):
    raw=path.read_bytes()
    return raw.decode("utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")


def pin(path):
    return {"path":str(path),"bytes":path.stat().st_size,
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    repo=args.project/"source/main"
    evidence=args.project/"evidence/phase4-prefix-flight-20261212"
    suites=ET.parse(evidence/"test-protocol-complete-final.xml").findall(".//testcase")
    if len(suites)!=8 or any(c.find(t) is not None for c in suites for t in ("failure","error","skipped")):
        raise ValueError("expected eight passing component executables")
    text=read(evidence/"test-protocol-complete-final-detail.log")
    def count(pattern):return int(re.search(pattern,text).group(1))
    rows=[("Partial-aware response collection",f'{count(r"response reader partial observation: (\d+)")} checks'),
          ("Document attempt / fallback / durable note",f'{count(r"document note helper: (\d+)")} checks'),
          ("Responses function-call completion events","Passed / exact argument bytes"),
          ("Server and worker trust boundary",f'{count(r"tests\s+: (\d+)")} cases / {count(r"assertions\s+: (\d+)")} assertions'),
          ("Per-choice partial archive retention",f'{count(r"partial-archive checks passed: (\d+)")} checks'),
          ("Request completion aggregation",f'{count(r"completion-archive checks passed: (\d+)")} checks'),
          ("Exact archive retrieval routes",f'{count(r"working-state route: (\d+)")} checks'),
          ("Idle retry / sleep / shutdown regression",f'{count(r"queue idle lifecycle: (\d+)")} checks')]
    logs=["build-protocol-stop-final-hip.log","build-protocol-stop-qualified-hip.log",
          "build-protocol-stop-final-cpu.log","build-protocol-stop-qualified-cpu.log",
          "build-protocol-stop-tested-cpu.log","test-protocol-stop-final.xml",
          "test-protocol-stop-final.log","test-protocol-stop-final-detail.log",
          "build-protocol-durable-final-cpu.log","build-protocol-durable-final-hip.log",
          "test-protocol-durable-final.xml","test-protocol-durable-final-detail.log",
          "build-protocol-complete-final-cpu.log","build-protocol-complete-final-hip.log",
          "test-protocol-complete-final.xml","test-protocol-complete-final.log","test-protocol-complete-final-detail.log"]
    for name in ("build-protocol-complete-final-cpu.log","build-protocol-complete-final-hip.log"):
        if re.search(r"^FAILED:|\berror:",read(evidence/name),re.M):raise ValueError("build failure: "+name)
    names=["tools/server/server-context.cpp","tools/server/server-context.h","tools/server/server-http.h",
           "tools/server/server-queue.cpp","tools/server/server-queue.h","tools/server/server-task.cpp",
           "tools/server/server-task.h","tools/server/server-document-note.cpp","tools/server/server-document-note.h",
           "tools/server/server-partial-archive.cpp","tools/server/server-partial-archive.h",
           "tools/server/server-completion-archive.cpp","tools/server/server-completion-archive.h",
           "tests/test-server-component.cpp","tests/rdna2/test-response-reader.cpp",
           "tests/rdna2/test-response-tool-events.cpp","tests/rdna2/test-document-note.cpp",
           "tests/CMakeLists.txt","tools/server/CMakeLists.txt","scripts/rdna2/report-protocol-stop.py"]
    receipt={"scope":"unreleased source and model-free component checkpoint","date":"2026-12-12",
        "models_loaded":False,"vocabularies_loaded":False,"inference_started":False,
        "installed_app_changed":False,"launcher_changed":False,"presets_changed":False,
        "phase4_complete":False,"rows":rows,"sources":[pin(repo/name) for name in names],
        "logs":[pin(evidence/name) for name in logs],
        "master":pin(Path("C:/Users/nahsh/Downloads/master_agent_instructions.md")),
        "binaries":[pin(args.project/"build/live-rocm102/bin"/name)
            for name in ("llama-server.exe","llama-server-impl.dll","llama.dll")],
        "remaining":["Live streaming across hidden archive-tool rounds remains buffered.",
            "Live multi-protocol cancellation, real setup-prefix S and full catalog inference remain unqualified.",
            "No new model quality, inference-speed, GPU or SSD-throughput claim."]}
    args.output.with_suffix(".json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    width,height=1560,1190
    canvas=Image.new("RGB",(width,height),"#0b0b0e");draw=ImageDraw.Draw(canvas)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
         f'<rect width="{width}" height="{height}" fill="#0b0b0e"/>']
    def rect(x,y,w,h,color):
        draw.rounded_rectangle((x,y,x+w,y+h),radius=16,fill=color)
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{color}"/>')
    def label(x,y,value,size=24,color="#f4f4f7",bold=False):
        font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",size)
        draw.text((x,y),value,font=font,fill=color)
        svg.append(f'<text x="{x}" y="{y+size}" font-family="Segoe UI,sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{html.escape(value)}</text>')
    label(55,40,"PHASE 4 / STOP + TOOL PROTOCOLS",48,bold=True)
    label(55,112,"Production helper and protocol codec checks / no model loaded",27,"#b4b4c2")
    rect(55,172,790,55,"#19191f")
    label(78,180,"CPU + HIP BUILT    |    8 COMPONENT SUITES PASS",24,"#56dfa2",True)
    label(55,262,"VERIFIED COMPONENT",23,"#ff482f",True)
    label(1000,262,"RECORDED RESULT",23,"#ff482f",True)
    for i,(name,result) in enumerate(rows):
        y=306+i*83;rect(55,y,1450,69,"#17171e")
        label(77,y+15,name,26,bold=True);label(1000,y+17,result,23,"#56dfa2")
    rect(55,1000,1450,143,"#211711")
    label(78,1016,"LIVE STREAMING QUALIFICATION REMAINS OPEN",25,"#ffad30",True)
    label(78,1058,"Hidden archive-tool rounds still buffer client SSE; live TTFT is not qualified.",23)
    label(78,1095,"No launcher, preset, installed app or installed-cache changes.",23,"#b4b4c2")
    svg.append("</svg>")
    args.output.with_suffix(".svg").write_text("\n".join(svg),encoding="utf-8")
    canvas.save(args.output.with_suffix(".png"))
    print("Saved eight-suite protocol/stop receipt and matching PNG/SVG.")


if __name__=="__main__":main()
