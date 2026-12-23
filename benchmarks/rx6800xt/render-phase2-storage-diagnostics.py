"""Collect existing receipts optionally, then render sanitized storage diagnostics.

No benchmarks are executed. With no --evidence-root, render the adjacent JSON.
"""
import argparse
import hashlib
import html
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


LABELS = {
    "engine-throughput-initial-20261210": "Initial finite engine",
    "engine-trace-pair-20261210": "Trace instrumentation",
    "engine-allocation-pair-20261210": "Allocation / EOF experiment",
    "engine-guard-batch-pair-20261210": "20 ms guard-query batching",
    "engine-selected-profile-pair-20261210": "Selected schema 3 profile",
    "engine-median-profile-pair-20261210": "Selected schema 4 median profile",
}


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    """Drop private filesystem/volume/process fields; retain every numeric sample."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()
                if k not in {"file", "argv", "cwd", "volume_identity", "volume_id", "host_id", "pid", "path", "fixture"}
                and not (isinstance(v, str) and re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\\?\\", v))}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def provenance(run):
    launch = load(run / "launch.json") if (run / "launch.json").exists() else {}
    recorded = load(run / "source-provenance.json") if (run / "source-provenance.json").exists() else None
    return {"binary_sha256": launch.get("binary_sha256"),
            "recorded_source_provenance": clean(recorded),
            "source_pins_missing": recorded is None,
            "launch_receipt_sha256": sha(run / "launch.json") if launch else None,
            "flags": [x for x in launch.get("argv", []) if x.startswith("--")]}


def resources(run):
    path = run / "resources.jsonl"
    samples = [clean(json.loads(s)) for s in path.read_text().splitlines()] if path.exists() else []
    return {"samples": samples,
            "observed_peak_resident_bytes": max((s["rss"] for s in samples), default=None),
            "observed_minimum_windows_available_bytes": min((s["system_available"] for s in samples), default=None),
            "observed_minimum_commit_headroom_bytes": min((s["commit_headroom"] for s in samples if "commit_headroom" in s), default=None)}


def calibration_samples(run):
    path = run if run.is_file() else run / "stderr.log"
    result = []
    for line in path.read_text().splitlines() if path.exists() else []:
        if line.startswith(("llama_storage_candidate:", "llama_storage_finalist:")):
            entry = {"kind": line.split(":", 1)[0]}
            for key, value in re.findall(r"(\w+)=([\w.+-]+)", line):
                try:
                    entry[key] = float(value) if any(c in value.lower() for c in ".e") else int(value)
                except ValueError:
                    entry[key] = value
            result.append(entry)
    return result


def collect(root):
    engine = []
    for name, label in LABELS.items():
        run = root / name
        path = run / "fixture/results.json"
        if not path.exists():
            continue
        engine.append({"id": name, "label": label, "results_sha256": sha(path),
                       "provenance": provenance(run), "completion": clean(load(run / "completion.json")),
                       "result": clean(load(path)), "resources": resources(run),
                       "calibration_samples": calibration_samples(run)})
    finite = []
    for path in sorted(root.glob("raw-first-touch*/fixture/results.json")):
        run = path.parents[1]
        finite.append({"id": run.name, "results_sha256": sha(path), "provenance": provenance(run),
                       "completion": clean(load(run / "completion.json")), "result": clean(load(path)),
                       "resources": resources(run)})
    windows = []
    for path in sorted(root.glob("raw-*/results.json")):
        windows.append({"id": path.parent.name, "results_sha256": sha(path), "result": clean(load(path))})
    calibration = root / "calibration-schema4-receipt.json"
    comparison = root / "diagnostic-comparison-receipt.json"
    historical_path = root / "step2.1-receipt.json"
    historical = load(historical_path)
    return {"schema": 1, "status": "RECORDED_COMPONENT_DIAGNOSTICS_ONLY",
            "native_95_percent_gate_passed": False, "gpu_model_acceptance": None,
            "units": {"throughput": "decimal MB/s = measured bytes / seconds / 1000000", "time": "milliseconds"},
            "rate_byte_basis": {"engine": "logical payload bytes", "finite_WriteFile": "actual physical bytes", "DiskSpd": "actual transferred bytes during the timed repeated sweep"},
            "engine_runs": engine, "raw_finite_runs": finite, "raw_time_window_runs": windows,
            "schema4_calibration_receipt": clean(load(calibration)),
            "schema4_calibration_receipt_sha256": sha(calibration),
            "schema4_focused_calibration_samples": calibration_samples(root / "storage-profile-schema4-detail.log"),
            "historical_step2_1": {"receipt_sha256":sha(historical_path),
                "recorded_worktree_head":historical.get("source_head"),
                "source_uncommitted":historical.get("source_uncommitted"),
                "source_sha256":{v["path"]:v["sha256"] for v in historical.get("source",[])},
                "focused_test":clean(historical.get("focused_test")),
                "integration_scope":clean(historical.get("integration_scope"))},
            "diagnostic_comparison_receipt": clean(load(comparison)),
            "diagnostic_comparison_receipt_sha256": sha(comparison),
            "limitations": [
                "CPU finite engine serialization/hash/IO/verification/copy only; no native KV or GPU model acceptance.",
                "Sequential single-save/two-restore diagnostics are not randomized repeated A/B trials. Reused save values are not additional saves.",
                "The 720.035 MB/s first restore is retained. Its recorded completion wait is 132.9853 ms; the cause is unproven.",
                "Fresh CREATE_NEW first-touch includes file creation/port setup; initialized overwrite reuses the same handle. Neither is a repeated DiskSpd time window.",
                "DiskSpd uses 5-second repeated sweeps. Its final flush is separate; finite engine/raw-write durable timing includes final flush.",
                "Software outstanding counts requests submitted until completion dequeue, not physical SSD queue occupancy.",
                "Stage intervals overlap. Submission-to-hash-callback latency is not hash CPU time; missing hash CPU time remains null.",
                "Individual finalist repeat values were not recorded in stderr; recorded medians/candidate values are retained without inventing the underlying trials.",
                "Per-run binary hashes are recorded. Source pins are included only where a source-provenance receipt exists; the shared comparison receipt is not assigned to every binary.",
                "Resource values are observed samples and recorded guard verdicts, not an inferred continuous peak.",
                "No convenient raw denominator or percentage qualification is selected from these different protocols."]}


def render(j, stem):
    width, height = 1600, 1650
    image = Image.new("RGB", (width, height), "#151922")
    draw = ImageDraw.Draw(image)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#151922"/>']
    fonts = {}
    def font(size):
        if size not in fonts:
            try: fonts[size] = ImageFont.truetype("segoeui.ttf", size)
            except OSError: fonts[size] = ImageFont.truetype("DejaVuSans.ttf", size)
        return fonts[size]
    def text(x, y, value, size=20, color="#e5e9f1"):
        draw.text((x, y), value, font=font(size), fill=color)
        svg.append(f'<text x="{x}" y="{y+size}" fill="{color}" font-size="{size}" font-family="Segoe UI,DejaVu Sans,sans-serif">{html.escape(value)}</text>')
    def rect(x,y,w,h,color):
        draw.rectangle((x,y,x+w,y+h),fill=color)
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    colors = ["#6ab7ef", "#70d9bb", "#edb971"]
    def bar(y, value, color):
        if value is None: return
        rect(540,y,780,13,"#303746");rect(540,y,780*value/3500,13,color)
        text(1337,y-7,f"{value:,.3f}",18,color)
    text(40,25,"Phase 2 storage diagnostics — recorded component trials",34)
    text(40,76,"No 95% gate claim · no GPU model claim · all throughput is decimal MB/s",22,"#edb971")
    text(40,124,"Finite CPU engine: complete save / first restore / second restore (logical MB/s)",25)
    text(540,164,"Save (includes publication)",18,colors[0]);text(856,164,"Restore 1",18,colors[1]);text(1110,164,"Restore 2",18,colors[2])
    y=200
    for run in j["engine_runs"]:
        cases=run["result"]["cases"]
        groups = [[c] for c in cases] if len({c["logical_bytes"] for c in cases})>1 else [cases]
        for group in groups:
            c=group[0];size=c["logical_bytes"]/1024**2
            text(40,y+5,run["label"],20);text(40,y+31,f"{size:g} MiB logical · {c['save']['io_block_bytes']//1024} KiB / QD{c['save']['io_queue_depth']} write",17,"#aeb7c7")
            bar(y,c["save_MBps"],colors[0]);bar(y+19,c["restore_MBps"],"#f18787" if c["restore_MBps"]<1000 else colors[1])
            if len(group)>1:bar(y+38,group[1]["restore_MBps"],colors[2])
            y+=74
    text(40,y+3,"Outlier retained: schema 4 first restore 720.035 MB/s; cause unproven. No samples removed.",20,"#f18787")
    y+=62
    text(40,y,"Independent raw WriteFile: finite fresh versus same-handle overwrite",25);y+=43
    text(40,y,"Physical MB/s · 104,865,792 bytes · unbuffered QD8 · final flush included · no hash/engine",19,"#aeb7c7");y+=35
    for run in sorted(j["raw_finite_runs"],key=lambda r:r["result"]["geometry"]["block_bytes"]):
        result=run["result"];text(40,y+2,f"{result['geometry']['block_bytes']//1024} KiB blocks",21)
        bar(y,result["passes"][0]["MBps"],colors[0]);bar(y+20,result["passes"][1]["MBps"],colors[2]);y+=56
    text(540,y,"Blue: fresh CREATE_NEW first touch",18,colors[0]);text(1000,y,"Gold: initialized overwrite",18,colors[2]);y+=56
    text(40,y,"Independent DiskSpd: 5-second repeated-sweep reference",25);y+=43
    text(40,y,"1 MiB / QD8 / -Su · separate final flush · green: read, blue: write · no finite-write denominator",19,"#aeb7c7");y+=35
    latest=j["raw_time_window_runs"][-1]["result"]
    for size in sorted({r["size_bytes"] for r in latest["rows"]}):
        text(40,y,f"{size:,} physical bytes",20)
        for index,direction in enumerate(("read","write")):
            row=next(r for r in latest["rows"] if r["size_bytes"]==size and r["direction"]==direction)
            bar(y+index*20,row["rates"][0][direction+"_decimal_MBps"],colors[1] if direction=="read" else colors[0])
        y+=57
    text(40,y+8,"Schema 4 calibration: 114 checks PASS; 64 MiB fresh writes / 32 MiB reads; 3-trial medians.",20)
    text(40,y+40,"192 MiB shared workspace is separate from resident model state. Full native acceptance remains pending.",19,"#aeb7c7")
    text(40,y+72,"Overlapping timing intervals must not be summed. Source/binary pins and every recorded sample: adjacent JSON.",19,"#aeb7c7")
    svg.append('</svg>')
    image.save(stem.with_suffix('.png'));stem.with_suffix('.svg').write_bytes('\n'.join(svg).encode())


def markdown(j,stem):
    lines=["# Phase 2 storage diagnostic trials", "", f"![Recorded diagnostic samples]({stem.name}.png)", "",
           f"[SVG]({stem.name}.svg) · [All samples, stages, guards and recorded provenance]({stem.name}.json)", "",
           "**Component diagnostics only. Native ≥95% save/restore acceptance and GPU model acceptance remain unqualified.**", "",
           "The CPU engine runs use finite data, hash/integrity verification, synchronous CPU producers/consumers and durable final flush. Engine MB/s uses logical payload bytes; finite raw MB/s uses actual physical bytes, and DiskSpd uses actual repeated transferred bytes. Save rates include the recorded publication interval. A second restore reuses the same saved generation; its repeated save value is not another save sample.", "",
           "| Engine trial | Logical bytes | Save MB/s | First restore MB/s | Second restore MB/s |", "|---|---:|---:|---:|---:|"]
    for run in j['engine_runs']:
        cases=run['result']['cases'];groups=[[c] for c in cases] if len({c['logical_bytes'] for c in cases})>1 else [cases]
        for group in groups:
            c=group[0];second=f"{group[1]['restore_MBps']:.3f}" if len(group)>1 else 'not recorded'
            lines.append(f"| {run['label']} | {c['logical_bytes']:,} | {c['save_MBps']:.3f} | {c['restore_MBps']:.3f} | {second} |")
    lines += ["", "The schema 4 first-restore outlier is retained at **720.035 MB/s**. Recorded IOCP completion wait was 132.9853 ms and setup was 3.9672 ms; these observations do not establish its cause. Sequential single samples do not prove a profile speedup.", "",
              "The 20 ms guard-batching diagnostic recorded 2 save guard queries / 0.161 ms, versus 103 / 2.3732 ms in the trace run. Thresholds were unchanged. These are guard-query observations, not an end-to-end percentage claim.", "",
              "| Independent finite WriteFile geometry (QD8) | Fresh CREATE_NEW MB/s | Initialized overwrite MB/s |", "|---|---:|---:|"]
    for run in sorted(j['raw_finite_runs'],key=lambda r:r['result']['geometry']['block_bytes']):
        r=run['result'];lines.append(f"| {r['geometry']['block_bytes']:,} bytes/block | {r['passes'][0]['MBps']:.3f} | {r['passes'][1]['MBps']:.3f} |")
    lines += ["", "Fresh first-touch includes file creation and completion-port setup; overwrite reuses the same initialized file/handle. Both use final flush and 104,865,792 physical bytes. Geometry/order/noise affect individual observations; no best sample is promoted to a hardware ceiling.", "",
              "Both original-logical-size and framed-size DiskSpd sweeps are retained in the JSON. DiskSpd repeatedly transfers bytes for five seconds, with its final flush timed separately. Its read/write numbers are not substituted as a matching finite durable denominator. [Initial independent raw report](phase2-initial-raw-storage-2026-12-10.md).", "",
              "Calibration schema 4 receipt records 114 checks, 46 candidates/trials, 64 MiB fresh writes and 32 MiB independent reads, a shared 32 MiB reservation with 16 MiB backing, three finalists per direction and three-repeat medians. A 3% median noise band prefers deeper queues, then larger blocks. The 8-second limit is a scheduling deadline; OS flush/drain can extend wall time. The historical Step 2.1 98-check receipt is preserved and is not rewritten as this later protocol.", "",
              "Recorded candidate values and finalist medians from selected-profile stderr are retained. Individual finalist repeat rates were not emitted; they are not reconstructed or invented. Missing per-run source pins remain explicitly null. Recorded worktree HEAD is distinct from a clean compiled-source commit.", "",
              "[Separate CPU CNG hash scaling](storage-cng-hash-scaling-2026-12-10.md).", ""]
    lines.extend('- '+s for s in j['limitations'])
    stem.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root',type=Path)
    parser.add_argument('--output-stem',type=Path,default=Path(__file__).with_name('phase2-storage-diagnostics-2026-12-10'))
    args=parser.parse_args();stem=args.output_stem
    data=collect(args.evidence_root) if args.evidence_root else load(stem.with_suffix('.json'))
    raw=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if re.search(r'(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\\?\\',raw):raise ValueError('private absolute path survived sanitization')
    stem.with_suffix('.json').write_bytes(raw.encode())
    render(data,stem);markdown(data,stem)
    print(json.dumps({'engine_runs':len(data['engine_runs']),'raw_finite_runs':len(data['raw_finite_runs']),'raw_time_window_runs':len(data['raw_time_window_runs']),'report':stem.name}))
