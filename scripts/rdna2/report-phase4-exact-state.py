"""Build a model-free Phase 4 receipt and visual from saved passing evidence."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFont


def read(path):
    raw = path.read_bytes()
    return raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def pin(path):
    return {"path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = args.project / "source/main"
    evidence = args.project / "evidence/phase4-prefix-flight-20261212"
    initial = read(evidence / "test-exact-idle-initial-detail.log")
    corrected = read(evidence / "test-exact-state-final-detail.log")
    frozen = read(evidence / "test-frozen-fixture-final-detail.log")
    cases = {c.attrib["name"]: c for c in ET.parse(evidence / "test-exact-state-corrected.xml").findall(".//testcase")}
    for name in ("test-working-state-v2", "test-working-state-route"):
        case = cases[name]
        if any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
            raise ValueError(f"not passed: {name}")
    integration = {c.attrib["name"]: c for c in ET.parse(evidence / "test-frozen-fallback-final.xml").findall(".//testcase")}
    integration.update({c.attrib["name"]: c for c in ET.parse(evidence / "test-frozen-fixture-final.xml").findall(".//testcase")})
    for name in ("test-frozen-state", "test-working-state-route", "test-server-component"):
        case = integration[name]
        if any(case.find(tag) is not None for tag in ("failure", "error", "skipped")):
            raise ValueError(f"final integration check not passed: {case.attrib['name']}")
    for name in ("test-memory-archive", "test-memory-archive-storage", "test-server-component",
                 "test-queue-idle-lifecycle", "test-router-cache-flush", "test-rolling-capture"):
        block = re.search(rf'\d+/\d+ Testing: {re.escape(name)}\r?\n(.*?)"{re.escape(name)}" end time:', initial, re.S)
        if not block or "Test Passed." not in block.group(1):
            raise ValueError(f"missing passing evidence: {name}")
    def count(pattern, text):
        return int(re.search(pattern, text).group(1))
    rows = [
        ("Exact working-state persistence", str(count(r"working-state-v2: (\d+)", corrected)) + " checks"),
        ("Exact archive retrieval routes", str(count(r"working-state route: (\d+)", corrected)) + " checks"),
        ("Rolling capture identity and retention", str(count(r"rolling capture controller: (\d+)", initial)) + " checks"),
        ("Idle retry, sleep and shutdown", str(count(r"queue idle lifecycle: (\d+)", initial)) + " checks"),
        ("Archive storage regression", str(count(r"archive storage: (\d+)", initial)) + " checks"),
        ("Server component regression", "71 cases / 423 assertions"),
        ("Core archive regression", "Passed"),
        ("Router flush parsing and ordering", "Passed / assertions enabled"),
        ("Frozen preview size and archive fallback", str(count(r"frozen state: (\d+)", frozen)) + " checks"),
    ]
    sources = ["tests/CMakeLists.txt", "tools/server/CMakeLists.txt", "tools/server/server.cpp",
               "scripts/rdna2/report-phase4-exact-state.py"]
    for name in ("server-context", "server-task", "server-queue", "server-models", "server-rolling-capture",
                 "server-working-state-v2", "server-memory-archive", "server-router-flush", "server-frozen-state"):
        sources.extend(str(p.relative_to(repo)) for p in (repo / "tools/server").glob(name + ".*") if p.suffix in (".h", ".cpp"))
    sources.extend(["tests/test-working-state-v2.cpp", "tests/rdna2/test-working-state-route.cpp",
                    "tests/rdna2/test-queue-idle-lifecycle.cpp", "tests/rdna2/test-rolling-capture.cpp",
                    "tests/rdna2/test-router-cache-flush.cpp", "tests/rdna2/test-frozen-state.cpp"])
    logs = ["build-exact-idle-final-cpu.log", "build-exact-idle-final-hip.log", "build-exact-state-fixtures-final.log",
            "test-exact-idle-final-ctest.log", "test-exact-idle-initial-detail.log",
            "test-exact-state-corrected.log", "test-exact-state-corrected.xml", "test-exact-state-final-detail.log",
            "build-frozen-fallback-final-cpu.log", "build-frozen-fallback-final-hip.log",
            "test-frozen-fallback-final.log", "test-frozen-fallback-final.xml", "test-frozen-fallback-final-detail.log",
            "build-frozen-fixture-final.log", "test-frozen-fixture-final.log", "test-frozen-fixture-final.xml",
            "test-frozen-fixture-final-detail.log"]
    for name in [p for p in logs if p.startswith("build-")]:
        if re.search(r"^FAILED:|\berror:", read(evidence / name), re.M):
            raise ValueError(f"build error in {name}")
    record = {"date": "2026-12-12", "scope": "unreleased source and model-free component checkpoint",
        "models_loaded": False, "vocabularies_loaded": False, "inference_started": False,
        "launcher_changed": False, "presets_changed": False, "installed_app_changed": False,
        "phase4_complete": False, "rows": rows, "sources": [pin(repo / p) for p in sorted(set(sources))],
        "logs": [pin(evidence / p) for p in logs],
        "master": pin(Path("C:/Users/nahsh/Downloads/master_agent_instructions.md")),
        "binaries": [pin(args.project / "build/live-rocm102/bin" / p)
                     for p in ("llama-server.exe", "llama-server-impl.dll", "llama.dll")],
        "notes": ["Six suites passed initially. Two fixture errors were corrected; only those suites were rerun.",
                  "The final frozen-preview change adds its fixture and reruns the affected route/server components only.",
                  "Its near-boundary test initially assumed archive-only mode; ordinary pruning correctly fit. The assertion was corrected and that fixture alone rerun.",
                  "Initial failures and corrected logs are retained; no live inference or speed claim."]}
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    width, height = 1560, 1273
    canvas = Image.new("RGB", (width, height), "#0b0b0e")
    draw = ImageDraw.Draw(canvas)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           f'<rect width="{width}" height="{height}" fill="#0b0b0e"/>']
    def rect(x, y, w, h, color):
        draw.rounded_rectangle((x,y,x+w,y+h), radius=16, fill=color)
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{color}"/>')
    def text(x, y, value, size=24, color="#f4f4f7", bold=False):
        font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf", size)
        draw.text((x,y), value, font=font, fill=color)
        svg.append(f'<text x="{x}" y="{y+size}" font-family="Segoe UI, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{html.escape(value)}</text>')
    text(55,40,"PHASE 4 / EXACT STATE + IDLE EXPORT",47,bold=True)
    text(55,112,"Model-free component verification / unreleased source candidate",27,"#b4b4c2")
    rect(55,172,790,55,"#19191f")
    text(78,180,"CPU + HIP BUILT    |    9 COMPONENT SUITES PASS",24,"#56dfa2",True)
    text(55,262,"VERIFIED COMPONENT",23,"#ff482f",True)
    text(1000,262,"RECORDED RESULT",23,"#ff482f",True)
    for i, (name,result) in enumerate(rows):
        y=306+i*83
        rect(55,y,1450,69,"#17171e")
        text(77,y+15,name,26,bold=True)
        text(1000,y+17,result,23,"#56dfa2")
    rect(55,1083,1450,143,"#211711")
    text(78,1099,"LIVE QUALIFICATION REMAINS OPEN",25,"#ffad30",True)
    text(78,1141,"No model or vocabulary loads. No inference-speed or full Phase 4 pass claim.",23)
    text(78,1178,"Launcher, presets, installed app and installed cache remain untouched.",23,"#b4b4c2")
    svg.append("</svg>")
    args.output.with_suffix(".svg").write_text("\n".join(svg),encoding="utf-8")
    canvas.save(args.output.with_suffix(".png"))
    print("Saved source/binary/log receipt and matching PNG/SVG for nine passing component suites.")


if __name__ == "__main__":
    main()
