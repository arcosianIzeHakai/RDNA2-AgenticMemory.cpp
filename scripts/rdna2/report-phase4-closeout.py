#!/usr/bin/env python3
"""Create a sanitized Phase 4 functional-closeout report and charts from evidence."""
import argparse
import hashlib
import json
import math
import os
import pathlib
import struct
import zlib
from phase4_closeout_integrity import pin_bytes, validate_gate_names, verify_pinned_bytes, verify_receipt_bindings, verify_source_hashes


def read_json(path):
    return json.loads(path.read_bytes().decode("utf-8"))


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json_pinned(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), pin_bytes(path.resolve(), raw)


def read_bound_receipt(root, relative, pins):
    if not isinstance(relative, str) or not relative:
        raise SystemExit("final report withheld: native receipt path is missing")
    rel = pathlib.Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise SystemExit("final report withheld: receipt path must be relative to the evidence root")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise SystemExit("final report withheld: referenced receipt is missing or outside the evidence root")
    expected = pins.get(relative)
    if not isinstance(expected, str) or len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise SystemExit("final report withheld: receipt SHA-256 pin is missing or malformed")
    raw = path.read_bytes()
    if not verify_pinned_bytes(raw, {"bytes": len(raw), "sha256": expected}):
        raise SystemExit(f"final report withheld: receipt SHA-256 mismatch for {relative}")
    try:
        return json.loads(raw.decode("utf-8")), pin_bytes(path, raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"final report withheld: referenced receipt is invalid JSON: {relative}") from exc


def write_json(path, obj):
    raw = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    if json.loads(tmp.read_bytes().decode("utf-8")) != obj:
        raise RuntimeError(f"JSON verification failed: {path}")
    os.replace(tmp, path)


def pick(mapping, *keys):
    for key in keys:
        value = mapping.get(key) if isinstance(mapping, dict) else None
        if value is not None:
            return value
    return None


def seconds(value, key=""):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if key.lower().endswith("_ms") or "millisecond" in key.lower():
        return float(value) / 1000.0
    return float(value)


def find_latency(obj):
    keys = {"compaction_latency_seconds", "compaction_seconds", "compaction_elapsed_seconds",
            "compaction_latency_ms", "compaction_elapsed_ms", "duration_ms", "elapsed_ms",
            "elapsed_seconds", "duration_seconds", "total_elapsed_ms"}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in keys:
                result = seconds(value, key)
                if result is not None:
                    return result
        for value in obj.values():
            result = find_latency(value)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_latency(value)
            if result is not None:
                return result
    return None


def normalize_cycle(record):
    usage = record.get("usage") or {}
    prompt = pick(record, "prompt_tokens", "tokens_before")
    if prompt is None:
        prompt = pick(usage, "prompt_tokens", "input_tokens")
    cached = pick(record, "cached_tokens", "cache_tokens")
    if cached is None:
        detail = usage.get("prompt_tokens_details", {}) if isinstance(usage, dict) else {}
        cached = pick(detail, "cached_tokens", "cache_read_tokens")
    new = pick(record, "new_tokens", "reprocessed_tokens")
    if new is None and isinstance(prompt, (int, float)) and isinstance(cached, (int, float)):
        new = max(0, prompt - cached)
    # The runner records end-to-end request wall time in answer_seconds. Its
    # response timings are model prompt/decode timings, not compaction time.
    # Do not relabel either as TTFT or compaction latency.
    request_seconds = pick(record, "request_seconds", "answer_seconds", "elapsed_seconds")
    latency = pick(record, "compaction_latency_seconds", "compaction_seconds", "compaction_elapsed_seconds")
    receipt = (record.get("compaction_status") or record.get("compaction_receipt") or {}).get("receipt", {})
    projection_prepare_ms = receipt.get("projection_prepare_ms")
    return {"cycle": pick(record, "cycle", "index"), "prompt_tokens": prompt, "cached_tokens": cached,
            "new_tokens": new, "request_seconds": seconds(request_seconds),
            "answer_format_valid_json_array": record.get("answer_format_valid_json_array"),
            "compaction_latency_seconds": seconds(latency),
            "projection_prepare_seconds": seconds(projection_prepare_ms, "projection_prepare_ms"),
            "compaction_tokens_before": receipt.get("tokens_before"),
            "compaction_tokens_after": receipt.get("tokens_after"),
            "cache_n_after": receipt.get("cache_n_after"),
            "compaction_reprocessed_tokens": receipt.get("reprocessed_tokens")}


def normalize_control(control, label):
    if not isinstance(control, dict):
        return {"label": label, "prompt_tokens": None, "cached_tokens": None, "new_tokens": None,
                "request_seconds": None, "ttft_seconds": None, "compaction_latency_seconds": None}
    usage = control.get("usage") or {}
    prompt = pick(control, "prompt_tokens", "input_tokens")
    if prompt is None:
        prompt = pick(usage, "prompt_tokens", "input_tokens")
    cached = pick(control, "cached_tokens", "cache_tokens")
    if cached is None:
        cached = pick(usage.get("prompt_tokens_details", {}), "cached_tokens", "cache_read_tokens")
    new = pick(control, "new_tokens", "reprocessed_tokens")
    if new is None and isinstance(prompt, (int, float)) and isinstance(cached, (int, float)):
        new = max(0, prompt - cached)
    # Current closeout controls record Python HTTP wall time as `seconds`;
    # there is no first-token timestamp in this runner.
    request_seconds = pick(control, "request_seconds", "seconds", "elapsed_seconds")
    ttft = pick(control, "ttft_seconds", "first_token_seconds", "first_token_latency_seconds")
    latency = pick(control, "compaction_latency_seconds", "compaction_seconds", "compaction_elapsed_seconds")
    return {"label": label, "prompt_tokens": prompt, "cached_tokens": cached, "new_tokens": new,
            "request_seconds": seconds(request_seconds), "ttft_seconds": seconds(ttft),
            "compaction_latency_seconds": seconds(latency)}


def crc_chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff)


FONT = {
    "0": ("111", "101", "101", "101", "111"), "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"), "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"), "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"), "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"), "9": ("111", "101", "111", "001", "111"),
    "A": ("010", "101", "111", "101", "101"), "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"), "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"), "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"), "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"), "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"), "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "111", "101", "101"), "N": ("101", "111", "111", "111", "101"),
    "O": ("010", "101", "101", "101", "010"), "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "111", "011"), "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"), "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "111"), "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"), "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"), "Z": ("111", "001", "010", "100", "111"),
    "-": ("000", "000", "111", "000", "000"), ".": ("000", "000", "000", "000", "010"),
    ":": ("000", "010", "000", "010", "000"), "/": ("001", "001", "010", "100", "100"),
    " ": ("000", "000", "000", "000", "000"),
}


class Raster:
    def __init__(self, width, height, color):
        self.width, self.height = width, height
        self.pixels = bytearray(color * width * height)

    def rect(self, x, y, w, h, color):
        x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(self.width, int(x+w)), min(self.height, int(y+h))
        if x1 <= x0 or y1 <= y0: return
        row = bytes(color) * (x1-x0)
        for yy in range(y0, y1):
            at = (yy*self.width+x0)*3
            self.pixels[at:at+len(row)] = row

    def line(self, x0, y0, x1, y1, color):
        x0, y0, x1, y1 = map(int, (x0, y0, x1, y1))
        dx, dy = abs(x1-x0), -abs(y1-y0); sx = 1 if x0 < x1 else -1; sy = 1 if y0 < y1 else -1; err = dx+dy
        while True:
            self.rect(x0, y0, 1, 1, color)
            if x0 == x1 and y0 == y1: break
            e2 = 2*err
            if e2 >= dy: err += dy; x0 += sx
            if e2 <= dx: err += dx; y0 += sy

    def text(self, x, y, value, color=(235, 235, 235), scale=2):
        cursor = int(x)
        for char in str(value).upper():
            glyph = FONT.get(char, FONT[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1": self.rect(cursor+gx*scale, int(y)+gy*scale, scale, scale, color)
            cursor += 4*scale

    def png(self):
        raw = b"".join(b"\x00" + self.pixels[y*self.width*3:(y+1)*self.width*3] for y in range(self.height))
        ihdr = struct.pack(">2I5B", self.width, self.height, 8, 2, 0, 0, 0)
        return b"\x89PNG\r\n\x1a\n" + crc_chunk(b"IHDR", ihdr) + crc_chunk(b"IDAT", zlib.compress(raw, 9)) + crc_chunk(b"IEND", b"")


def build_chart(cycles, controls, svg_path, png_path, partial=False):
    width, height = 1280, 760
    bg, panel, grid, orange, pale, white, gray = "#101216", "#191d24", "#3a414d", "#f07832", "#f6b26b", "#f2f1ef", "#a9b0ba"
    rgb = lambda s: tuple(int(s[i:i+2],16) for i in (1,3,5))
    raster = Raster(width, height, rgb(bg))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<rect width="100%" height="100%" fill="{bg}"/>',
           f'<text x="48" y="46" fill="{white}" font-family="Segoe UI,Arial" font-size="28" font-weight="700">CONTROLLED TOOL-RESULT MEMORY TEST{" (PARTIAL)" if partial else ""}</text>',
           f'<text x="50" y="75" fill="{gray}" font-family="Segoe UI,Arial" font-size="15">Measured cache tokens and latency; missing metrics are labeled not recorded.</text>']
    raster.text(48, 30, "CONTROLLED TOOL-RESULT MEMORY TEST PARTIAL" if partial else "CONTROLLED TOOL-RESULT MEMORY TEST", rgb(white), 3)
    raster.text(50, 65, "MEASURED CACHE TOKENS AND LATENCY", rgb(gray), 2)
    for y, title in ((100, "PROMPT TOKENS"), (440, "REQUEST WALL SECONDS")):
        svg.append(f'<rect x="40" y="{y}" width="1200" height="310" rx="14" fill="{panel}"/>')
        svg.append(f'<text x="65" y="{y+30}" fill="{white}" font-family="Segoe UI,Arial" font-size="18" font-weight="700">{title}</text>')
        raster.rect(40,y,1200,310,rgb(panel)); raster.text(65,y+17,title,rgb(white),3)
    labels = [f"C{c.get('cycle',i+1)}" for i,c in enumerate(cycles)] + ["LAYERED", "FRESH"]
    items = cycles + controls
    token_values = [(x.get("cached_tokens"), x.get("new_tokens")) for x in items]
    max_token = max([v for pair in token_values for v in pair if isinstance(v,(int,float))] or [1])
    base_y, chart_h, x0, slot = 355, 190, 105, 150
    for i,(label,(cached,new)) in enumerate(zip(labels,token_values)):
        x=x0+i*slot
        for j,(val,col) in enumerate(((cached,orange),(new,pale))):
            if isinstance(val,(int,float)):
                h=max(1,chart_h*val/max_token); bx=x+j*43; by=base_y-h
                svg.append(f'<rect x="{bx}" y="{by}" width="31" height="{h}" fill="{col}"/>'); raster.rect(bx,by,31,h,rgb(col))
                # Exact decimal labels sit above their corresponding bars;
                # small centered text keeps the cached/new pair distinct.
                value_label=str(int(val)) if float(val).is_integer() else f"{val:g}"
                label_y=max(148,by-5)
                svg.append(f'<text x="{bx+15.5}" y="{label_y}" fill="{white}" font-family="Segoe UI,Arial" font-size="10" text-anchor="middle">{value_label}</text>')
                raster.text(bx+max(0,(31-4*len(value_label))//2),label_y-9,value_label,rgb(white),1)
        svg.append(f'<text x="{x-10}" y="{base_y+22}" fill="{gray}" font-family="Segoe UI,Arial" font-size="12">{label}</text>');raster.text(x-10,base_y+7,label,rgb(gray),2)
    svg.extend([f'<rect x="850" y="120" width="14" height="14" fill="{orange}"/><text x="872" y="132" fill="{gray}" font-family="Segoe UI,Arial" font-size="13">CACHED</text>',
                f'<rect x="950" y="120" width="14" height="14" fill="{pale}"/><text x="972" y="132" fill="{gray}" font-family="Segoe UI,Arial" font-size="13">NEW / REPROCESSED</text>'])
    raster.rect(850,120,14,14,rgb(orange));raster.text(872,120,"CACHED",rgb(gray),2);raster.rect(950,120,14,14,rgb(pale));raster.text(972,120,"NEW",rgb(gray),2)
    latencies = [c.get("request_seconds") for c in cycles] + [c.get("request_seconds") for c in controls]
    finite = [v for v in latencies if isinstance(v,(int,float))]; max_latency=max(finite or [1]); ybase=690; hmax=175
    for i,(label,val) in enumerate(zip(labels,latencies)):
        x=x0+i*slot
        if isinstance(val,(int,float)):
            h=max(1,hmax*val/max_latency);by=ybase-h
            svg.append(f'<rect x="{x+18}" y="{by}" width="48" height="{h}" fill="{orange}"/>');raster.rect(x+18,by,48,h,rgb(orange))
            txt=f"{val:.2f}";svg.append(f'<text x="{x+16}" y="{by-7}" fill="{white}" font-family="Segoe UI,Arial" font-size="12">{txt}</text>');raster.text(x+16,by-14,txt,rgb(white),2)
        else:
            svg.append(f'<text x="{x+10}" y="{ybase-10}" fill="{gray}" font-family="Segoe UI,Arial" font-size="11">not recorded</text>')
        svg.append(f'<text x="{x-10}" y="{ybase+20}" fill="{gray}" font-family="Segoe UI,Arial" font-size="12">{label}</text>');raster.text(x-10,ybase+6,label,rgb(gray),2)
    svg.append(f'<text x="850" y="470" fill="{gray}" font-family="Segoe UI,Arial" font-size="12">Cycles and controls: HTTP request wall time</text>')
    svg.append(f'<text x="850" y="490" fill="{gray}" font-family="Segoe UI,Arial" font-size="12">TTFT and compaction duration: not recorded</text>')
    raster.text(850,458,"HTTP REQUEST WALL TIME",rgb(gray),2);raster.text(850,478,"TTFT/COMPACTION NOT RECORDED",rgb(gray),2)
    svg.append("</svg>")
    svg_path.write_text("\n".join(svg)+"\n",encoding="utf-8",newline="")
    png_path.write_bytes(raster.png())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=pathlib.Path,required=True,help="D: evidence root containing final summary and cycle results")
    parser.add_argument("--summary",type=pathlib.Path,required=True)
    parser.add_argument("--gates",type=pathlib.Path,required=True,help="sanitized gate receipt JSON; no raw request/persona/answer fields")
    parser.add_argument("--out",type=pathlib.Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pass",dest="pass_flag",action="store_true",help="assert the complete targeted functional gate set passed; Phase 4 remains open pending independent master audit")
    mode.add_argument("--partial",dest="partial_flag",action="store_true",help="render passing core cycles with failed gates clearly marked; Phase 4 remains open")
    args=parser.parse_args();root=args.root.resolve();out=args.out.resolve()
    droot=pathlib.Path(r"D:\Codex\work\RDNA2-16GB-Runtime\evidence").resolve()
    if not root.is_relative_to(droot) or not out.is_relative_to(droot):raise SystemExit("root and output must remain under the D: evidence tree")
    summary_path=args.summary.resolve();gates_path=args.gates.resolve()
    if not summary_path.is_relative_to(droot) or not gates_path.is_relative_to(droot):raise SystemExit("summary and gate receipts must remain under D: evidence")
    summary,summary_pin=read_json_pinned(summary_path);gate_doc,gates_pin=read_json_pinned(gates_path)
    project=root.parents[1]
    source_ok,source_error=verify_source_hashes(project/"source"/"main",gate_doc.get("source_sha256"))
    if not source_ok: raise SystemExit("final report withheld: "+source_error)
    required_source_pins={"tests/rdna2/finish-phase4-closeout.py", "scripts/rdna2/report-phase4-closeout.py",
                          "scripts/rdna2/phase4_closeout_integrity.py"}
    if not required_source_pins.issubset(set(gate_doc.get("source_sha256",{}))):
        raise SystemExit("final report withheld: gate receipt does not pin the harness, report generator, and strict verifier")
    if args.pass_flag and summary.get("pass") is not True:
        raise SystemExit("final report withheld: --pass requires a passing overall summary")
    setup=summary.get("setup",summary)
    context=pick(setup,"context","context_tokens")
    max_output=pick(setup,"test_max_output_tokens","max_output_tokens")
    server_default=pick(setup,"server_default_max_output_tokens","server_default_n_predict","server_default_max_tokens","server_max_output_tokens")
    if server_default is None:server_default=pick(summary,"server_default_max_output_tokens","server_default_n_predict","server_default_max_tokens")
    tool_count=setup.get("tool_count")
    if (context!=40960 or max_output!=512 or server_default!=32768 or tool_count!=134):
        raise SystemExit("final report withheld: setup must record ctx=40960, test max output=512, server default=32768, tools=134")
    extras=gate_doc.get("extras",summary.get("extras",gate_doc))
    if not isinstance(extras.get("pass"), bool):raise SystemExit("report withheld: extras receipt must record a boolean pass status")
    if args.pass_flag and extras.get("pass") is not True:
        raise SystemExit("final report withheld: --pass requires a passing sanitized extras receipt")
    gates=extras.get("gates")
    if not gates:raise SystemExit("final report withheld: sanitized extras.gates is missing")
    names_ok,missing_names,unexpected_names=validate_gate_names(gates)
    if not names_ok:
        raise SystemExit("final report withheld: required 8-gate set mismatch; missing="+",".join(missing_names)+" unexpected="+",".join(unexpected_names))
    gate_items=[(name,item) for name,item in gates.items()] if isinstance(gates,dict) else [(None,item) for item in gates] if isinstance(gates,list) else []
    if not gate_items or any(not isinstance(item,dict) or not isinstance(item.get("pass"), bool) for _,item in gate_items):
        raise SystemExit("report withheld: every recorded extra gate must include a boolean pass status")
    if args.pass_flag and any(item.get("pass") is not True for _,item in gate_items):
        raise SystemExit("final report withheld: --pass requires every recorded extra gate to pass")
    receipt_pins=gate_doc.get("receipt_sha256")
    native_receipt,native_pin=read_bound_receipt(root,gate_doc.get("native_stop_receipt"),receipt_pins)
    model_receipt,model_pin=read_bound_receipt(root,gate_doc.get("model_qualification_receipt"),receipt_pins)
    bindings_ok,bindings_error=verify_receipt_bindings(gates,native_receipt,model_receipt)
    if args.pass_flag and not bindings_ok:
        raise SystemExit("final report withheld: native receipt binding failed: "+bindings_error)
    if args.pass_flag:
        stop=native_receipt.get("gates",{}).get("stopped_partial",{})
        trace_path=pathlib.Path(stop.get("trace_path","")).resolve()
        if not trace_path.is_relative_to(root) or not trace_path.is_file():
            raise SystemExit("final report withheld: stopped-stream SSE is missing or outside evidence root")
        trace_hash=sha256_file(trace_path)
        trace_meta_path=trace_path.with_suffix(".json")
        trace_meta=read_json(trace_meta_path)
        branch=trace_meta.get("branch",""); choices=trace_meta.get("branch_choices",[])
        if (trace_hash!=stop.get("response_sha256") or trace_hash!=trace_meta.get("response_sha256") or
                trace_meta.get("pass") is not True or trace_meta.get("native_stop_status")!=204 or
                trace_meta.get("marker_seen") is not True or not branch or
                not any(isinstance(choice,dict) and choice.get("branch_id")==branch for choice in choices) or
                trace_meta.get("archive_get",{}).get("source_id")!=stop.get("source_id")):
            raise SystemExit("final report withheld: stopped-stream bytes/branch/archive receipt do not agree")
        recall = model_receipt.get("gates",{}).get("model_recall_after_restart",{})
        expected_sources={
            (root/"documents"/f"cycle-{i}.txt").resolve():
                (root/"documents"/f"cycle-{i}-manifest.json").resolve()
            for i in range(1,4)
        }
        expected_sources[(root/"raw-trace"/"032-extra-two-text-parts-overflow-request.json").resolve()]=None
        source_receipts=recall.get("source_receipts",[])
        actual_sources={pathlib.Path(row.get("path","")).resolve() for row in source_receipts if isinstance(row,dict)}
        if actual_sources!=set(expected_sources) or len(source_receipts)!=len(expected_sources):
            raise SystemExit("final report withheld: strict recall source receipts are incomplete or unexpected")
        for row in source_receipts:
            source_path=pathlib.Path(row["path"]).resolve()
            if not source_path.is_relative_to(root) or not source_path.is_file() or sha256_file(source_path)!=row.get("sha256"):
                raise SystemExit("final report withheld: strict recall source hash mismatch")
            manifest=pathlib.Path(row["manifest_path"]).resolve() if row.get("manifest_path") else None
            if manifest!=expected_sources[source_path]:
                raise SystemExit("final report withheld: unexpected manifest for the strict recall source")
            if manifest is not None and (not manifest.is_relative_to(root) or not manifest.is_file() or
                    sha256_file(manifest)!=row.get("manifest_sha256")):
                raise SystemExit("final report withheld: manifest source hash mismatch")
    cycles=summary.get("cycles")
    if not isinstance(cycles,list) or not cycles:
        paths=sorted(root.glob("cycle*-result.json"))
        cycles=[read_json(p) for p in paths]
    if len(cycles)!=3:raise SystemExit(f"final report withheld: expected three functional cycles, found {len(cycles)}")
    host_fixture=summary.get("host_tool_fixture") is True
    if any(c.get("host_tool_fixture") is not host_fixture or
           c.get("model_emitted_tool_call") is not (not host_fixture) for c in cycles):
        raise SystemExit("final report withheld: tool execution mode is missing or inconsistent across cycles")
    if any(not isinstance(c.get("answer_format_valid_json_array"), bool) for c in cycles):
        raise SystemExit("final report withheld: strict-format results are not recorded for every cycle")
    if any(not isinstance(c.get("exact_checks"), list) or
           len(c.get("exact_checks", [])) != int(c.get("cycle", 0)) or
           not all(isinstance(check, dict) and check.get("pass") is True for check in c.get("exact_checks", [])) or
           (c.get("archive_get") or {}).get("pass") is not True for c in cycles):
        raise SystemExit("final report withheld: one or more cycle recall/archive checks failed")
    if not host_fixture and any(c.get("answer_format_valid_json_array") is not True for c in cycles):
        raise SystemExit("final report withheld: model-tool mode requires strict raw JSON array format")
    completed_compactions=0
    for c in cycles:
        receipt=(c.get("compaction_status") or c.get("compaction_receipt") or {}).get("receipt",{})
        if receipt.get("status")=="completed":completed_compactions+=1
    if completed_compactions<1:raise SystemExit("final report withheld: no completed compaction receipt recorded")
    normalized=[normalize_cycle(x) for x in cycles]
    control=summary.get("layered_vs_rewrite") or (extras.get("gates", {}).get("layered_vs_rewrite")
        if isinstance(extras.get("gates"), dict) else None) or {}
    controls=[normalize_control(control.get("layered"),"LAYERED"),normalize_control(control.get("fresh_explicit"),"FRESH EXPLICIT")]
    if not control:raise SystemExit("final report withheld: layered-vs-fresh-explicit control is not recorded")
    format_control=control.get("format_valid_json_array") or {}
    semantic_control=control.get("semantic_exact") or {}
    if not all(isinstance(format_control.get(mode), bool) for mode in ("layered", "fresh_explicit")):
        raise SystemExit("final report withheld: strict-format results are not recorded for both controls")
    if not all(semantic_control.get(mode) is True for mode in ("layered", "fresh_explicit")):
        raise SystemExit("final report withheld: layered/fresh control exact semantic recall is not passing")
    if not host_fixture and not all(format_control.get(mode) is True for mode in ("layered", "fresh_explicit")):
        raise SystemExit("final report withheld: model-tool mode requires strict JSON format in both controls")
    out.mkdir(parents=True,exist_ok=True)
    build_chart(normalized,controls,out/"phase4-closeout-cache-latency.svg",out/"phase4-closeout-cache-latency.png",args.partial_flag)
    allowed={"name","pass","checks","passed","total","status","evidence_id","evidence_path"}
    public_gates=[]
    for name,item in gate_items:
        safe={k:item[k] for k in allowed if k in item}
        if name is not None and "name" not in safe:safe["name"]=str(name)
        public_gates.append(safe)
    format_cycle_values=[c.get("answer_format_valid_json_array") is True for c in cycles]
    format_results={"cycles":{"valid":sum(format_cycle_values),"total":len(format_cycle_values)},
      "layered_vs_fresh_explicit":{"layered":format_control.get("layered"),"fresh_explicit":format_control.get("fresh_explicit")},
      "strict_json_required_for_memory_gate":not host_fixture}
    tool_execution={"mode":"host_tool_fixture" if host_fixture else "model_emitted_tool_call",
      "host_tool_fixture":host_fixture,"model_emitted_tool_call":not host_fixture,
      "claim":"controlled tool-result memory path; no model tool-selection pass is claimed" if host_fixture else "model emitted the read_text_file call"}
    failed_gates=[g for g in public_gates if g.get("pass") is False]
    closed=args.pass_flag
    public={"phase4_closed":False,"targeted_functional_gates_passed":closed,
      "phase_status":"TARGETED_FUNCTIONAL_PASS_PHASE4_OPEN" if closed else "OPEN_PARTIAL_EVIDENCE",
      "independent_master_audit_required":True,
      "overall_summary_pass":summary.get("pass") is True,
      "scope":"targeted controlled functional gates only; not a full-workload benchmark or full Phase 4 closure",
      "tested_overrides":{"context_tokens":context,"test_max_output_tokens":max_output,"server_default_max_output_tokens":server_default,"full_recorded_tool_count":tool_count},
      "input_provenance":{"summary":summary_pin,"sanitized_gates":gates_pin,
        "native_stop_receipt":native_pin,"model_qualification_receipt":model_pin,
        "declared_source_sha256":gate_doc.get("source_sha256")},
      "receipt_binding":{"pass":bindings_ok,"failure":bindings_error or None},
      "tool_execution":tool_execution,"format_results":format_results,
      "extras":{"pass":extras.get("pass"),"gates":public_gates},"failed_gates":failed_gates,
      "cycles":normalized,"layered_vs_rewrite":controls,
      "charts":{"svg":"phase4-closeout-cache-latency.svg","png":"phase4-closeout-cache-latency.png"},
      "unrecorded_metrics":"not recorded"}
    write_json(out/"phase4-closeout-public.json",public)
    gate_lines=[f"- {g.get('name','Recorded gate')}: {'PASS' if g.get('pass') is True else 'FAIL'}"+(f" ({g['checks']} checks)" if "checks" in g else "") for g in public_gates]
    report_status="TARGETED FUNCTIONAL GATES PASS; Phase 4 remains OPEN" if closed else "PARTIAL EVIDENCE; Phase 4 remains OPEN"
    lines=["# Controlled tool-result memory test","",f"Status: {report_status}. Scope: targeted functional gates only; an independent master audit is required for full Phase 4 closure.","",
      f"Tested settings: context {context} tokens; request max output {max_output}; server default output {server_default}; recorded tool definitions {tool_count}.","",
      ("Tool execution: the host fixture executed and verified the real file read; the model did not emit a tool call. This does not claim model tool-selection success." if host_fixture else "Tool execution: the model emitted the read_text_file call."),
      f"Strict raw JSON array format: {sum(format_cycle_values)}/{len(format_cycle_values)} cycle answers; layered/fresh controls {format_control.get('layered')} / {format_control.get('fresh_explicit')}. These counts are separate from semantic exact-recall and archive gates.","",
      f"Overall runner summary: {'PASS' if summary.get('pass') is True else 'FAIL'}. Recorded extras: {'PASS' if extras.get('pass') is True else 'FAIL'}.","Recorded extra gates:",*gate_lines,"",
      "Cycle cache tokens, request wall times, compaction token counts, and native projection-preparation milliseconds are reported separately. Projection preparation is not total compaction time; TTFT was not recorded. Layered-versus-fresh-explicit results are shown without a speed-gain claim.","",
      "The report omits persona text, request bodies, and generated answer content."]
    (out/"phase4-closeout-report.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="")
    print(json.dumps({"event":"phase4_closeout_report_written","out":str(out),"cycles":len(normalized),"phase4_closed":False,"targeted_functional_gates_passed":closed,"partial":args.partial_flag}))


if __name__=="__main__":main()
