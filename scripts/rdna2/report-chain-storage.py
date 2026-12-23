"""Report fixed synthetic chain-storage runs; never describes GPU/model throughput."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import statistics

from PIL import Image, ImageDraw, ImageFont

METRICS = {
    "chain_first_total_write_ms": "First snapshot: create through publication",
    "chain_delta_total_write_ms": "Delta snapshot: create through publication",
    "chain_probe_next63_ms": "63 subsequent four-byte reads in one block",
    "chain_full_visit_compare_ms": "Authenticated full read plus CPU byte comparison",
    "chain_verify_all_ms": "Integrity recheck after all blocks were authenticated",
}


def read_log(path):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    fields = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9]+(?:\.[0-9]+)?)", text)}
    if fields.get("probe_bytes") != 536870912 or fields.get("block_bytes") != 8388608 or fields.get("models") != 0:
        raise ValueError(f"unexpected benchmark geometry: {path}")
    if any(k not in fields for k in METRICS):
        raise ValueError(f"incomplete benchmark: {path}")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "fields": fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path, help="output basename without extension")
    args = parser.parse_args()
    arms = {}
    for arm in ("before", "after"):
        runs = [read_log(p) for p in sorted(args.evidence.glob(f"chain-throughput-{arm}-warm-*.log"))]
        if len(runs) != 3:
            raise ValueError(f"expected exactly three {arm} runs, found {len(runs)}")
        arms[arm] = {"runs": runs, "metrics": {key: {
            "median_ms": statistics.median(r["fields"][key] for r in runs),
            "minimum_ms": min(r["fields"][key] for r in runs),
            "maximum_ms": max(r["fields"][key] for r in runs),
        } for key in METRICS}}
    record = {"scope": "unreleased model-free synthetic CPU benchmark", "snapshot_bytes": 536870912,
              "block_bytes": 8388608, "rounds_per_arm": 3, "arms": arms,
              "notes": ["Warm profile; first-use calibration excluded from both cohorts.",
                        "Write wall time includes create, collection, synthetic generation, commit and publication.",
                        "Full read includes CPU byte-by-byte comparison; this is not raw SSD or GPU restore throughput.",
                        "The separate integrity recheck may reuse prior authentication of pinned immutable data.",
                        "No model loads, inference timings, launcher changes or preset changes."]}
    for arm in arms:
        pin = args.evidence / f"chain-throughput-{arm}-pin.json"
        record[f"{arm}_pin"] = json.loads(pin.read_text(encoding="utf-8-sig"))
    args.output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    width, height = 1500, 1120
    colors = {"bg": "#0b0b0e", "card": "#16161d", "text": "#f5f5f7", "muted": "#aaaab9",
              "before": "#ff482f", "after": "#56dfa2"}
    image = Image.new("RGB", (width, height), colors["bg"])
    draw = ImageDraw.Draw(image)
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    bold_path = Path("C:/Windows/Fonts/segoeuib.ttf")
    fonts = {n: ImageFont.truetype(str(bold_path if n >= 32 else font_path), n) for n in (19, 23, 26, 32, 48)}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<rect width="{width}" height="{height}" fill="{colors["bg"]}"/>']

    def text(x, y, value, size=23, color="text"):
        draw.text((x, y), value, font=fonts[size], fill=colors[color])
        svg.append(f'<text x="{x}" y="{y + size}" font-family="Segoe UI, sans-serif" font-size="{size}" fill="{colors[color]}">{html.escape(value)}</text>')

    def rect(box, fill):
        draw.rounded_rectangle(box, radius=8, fill=colors[fill])
        x, y, x2, y2 = box
        svg.append(f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" rx="8" fill="{colors[fill]}"/>')

    text(55, 36, "PHASE 4 | SNAPSHOT CHAIN READS", 48)
    text(55, 108, "512 MiB synthetic state | 8 MiB blocks | three warm runs per arm", 26, "muted")
    text(55, 153, "MODEL-FREE CANDIDATE - milliseconds, lower is better", 23, "after")
    rows = []
    for i, (key, label) in enumerate(METRICS.items()):
        y = 220 + i * 140
        rect((42, y, 1458, y + 123), "card")
        text(62, y + 8, label, 26)
        old, new = [arms[a]["metrics"][key]["median_ms"] for a in ("before", "after")]
        maximum = max(old, new, 0.001)
        for j, (name, value, color) in enumerate((("Before", old, "before"), ("After", new, "after"))):
            by = y + 53 + j * 30
            text(65, by - 4, name, 19, color)
            rect((155, by, 155 + max(1, value / maximum * 940), by + 18), color)
            text(1120, by - 6, f"{value:,.3f} ms", 23)
        reduction=(1-new/old)*100
        reduction_text=">99.99%" if reduction>99.99 else f"{reduction:.2f}%"
        rows.append(f"| {label} | {old:,.3f} | {new:,.3f} | {reduction_text} |")
    text(55, 950, "Checksum format, authentication and the 192 MiB shared budget are preserved.", 23)
    text(55, 993, "Synthetic fill and comparison are included. No GPU, model or raw-drive speed claim.", 23, "muted")
    text(55, 1034, "Integrity recheck skips already verified blocks held under immutable file pins.", 23, "muted")
    svg.append("</svg>")
    args.output.with_suffix(".svg").write_text("\n".join(svg), encoding="utf-8")
    image.save(args.output.with_suffix(".png"))
    stem = args.output.name
    markdown = f"""# Phase 4 snapshot-chain performance correction

Unreleased, model-free candidate. The same 512 MiB synthetic state and 8 MiB block geometry were run three times before and after the correction, with the same warm volume profile. Existing first-use calibration is excluded from both cohorts.

![Synthetic chain-storage comparison]({stem}.png)

[SVG]({stem}.svg) | [Raw samples, scope and exact hashes]({stem}.json)

[Component checks and HIP build receipt](phase4-receipts-verification-2026-12-12.json)

| Operation | Before median (ms) | After median (ms) | Wall-time reduction |
| --- | ---: | ---: | ---: |
{chr(10).join(rows)}

Repeated small reads previously rehashed their entire 8 MiB block even when no additional disk bytes were read. The candidate caches one authenticated block, tracks authenticated blocks under immutable file pins, and avoids a redundant full verification pass. Large block hashes use CNG with the same ordinary SHA-256 bytes; existing Merkle framing is unchanged. Provider allocations and the verification bitmap remain charged to the shared workspace. Cancellation remains checked on cached reads.

Write timings include snapshot creation, collection, synthetic data generation, hashing, commit and publication. Full-read timings include CPU byte comparison. Microsecond-scale cached-read/recheck samples are near the timer/output resolution and do not establish precise throughput multiples. These are CPU component measurements, not raw NVMe throughput, GPU restoration, inference speed, or a Phase 4 completion claim. Logs retain individual samples and minimum/maximum values. Launcher, presets and installed app/cache were not changed.
"""
    args.output.with_suffix(".md").write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()
