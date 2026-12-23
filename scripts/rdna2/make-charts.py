#!/usr/bin/env python3
"""Generate the SVG bar charts referenced by docs/rdna2/metrics-2026-12-21.md.

No external dependencies: the SVG markup is written directly. The values are
the measured numbers recorded in the metrics document (see its table for the
source of each one).

Usage:
    python scripts/rdna2/make-charts.py [--out docs/rdna2]
"""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

WIDTH = 780
ROW = 30
TOP = 48
LABEL_W = 340
BAR_W = 300


def bar_chart(title: str, unit: str, bars: list[tuple[str, float]], fmt: str = "{:.2f}") -> str:
    height = TOP + ROW * len(bars) + 16
    peak = max(v for _, v in bars) if bars else 1.0
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{escape(title)}">',
        "<style>"
        "text{font-family:'Segoe UI',Arial,sans-serif;font-size:13px;fill:#1f2328}"
        ".t{font-size:16px;font-weight:600}"
        ".v{font-weight:600}"
        ".u{fill:#57606a;font-size:12px}"
        "</style>",
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
        f'<text class="t" x="16" y="26">{escape(title)} <tspan class="u">({escape(unit)})</tspan></text>',
    ]
    for i, (label, value) in enumerate(bars):
        y = TOP + i * ROW
        w = max(2.0, BAR_W * value / peak)
        color = "#1f77b4" if i % 2 == 0 else "#4c9be8"
        out.append(f'<text x="16" y="{y + 15}">{escape(label)}</text>')
        out.append(f'<rect x="{LABEL_W}" y="{y + 3}" width="{w:.1f}" height="18" rx="3" fill="{color}"/>')
        out.append(f'<text class="v" x="{LABEL_W + w + 8:.1f}" y="{y + 17}">{fmt.format(value)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=None, help="output directory (default: docs/rdna2 next to the metrics file)")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out_dir = Path(args.out) if args.out else root / "docs" / "rdna2"
    out_dir.mkdir(parents=True, exist_ok=True)

    charts = {
        # decode tok/s per configuration, 9B Q8 unless the label says otherwise
        "metrics-2026-12-21-decode.svg": bar_chart(
            "Decode throughput by configuration", "tok/s", [
                ("Qwen3.8-9B Q8 baseline", 54.05),
                ("Phase 9 #12 (ornith Q8)", 51.02),
                ("SSSD agent replay", 107.12),
                ("SSSD adversarial", 26.59),
                ("MTP on", 27.80),
                ("Palette P=32", 2.58),
                ("Palette P=64", 1.80),
            ]),
        # pure SSD read path versus raw, D: X15 SSD 1TB
        "metrics-2026-12-21-ssd.svg": bar_chart(
            "SSD throughput: raw versus restore path", "MB/s", [
                ("Raw QD8 sequential read", 2941.0),
                ("Native component restore (3.2 GB)", 3053.0),
                ("Production cohort restore", 2879.0),
                ("Final cohort restore", 2860.5),
            ], fmt="{:.1f}"),
        # MTP: acceptance does not translate into speed on a 16 GB card
        "metrics-2026-12-21-mtp.svg": bar_chart(
            "MTP: draft acceptance versus decode speed", "%", [
                ("Draft acceptance (352/561)", 62.7),
                ("Decode speed vs off (0.535x)", 53.5),
            ], fmt="{:.1f}"),
    }
    for name, svg in charts.items():
        path = out_dir / name
        path.write_text(svg, encoding="utf-8")
        print(f"wrote {path} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
