"""Historical/current observation charts. CPU only; call after GPU sweep ends."""
import argparse
import datetime
import html
import json
import os
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, text):
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temporary.write_bytes(text.encode('utf-8'))
    os.replace(temporary, path)


def historical_metric(records, metric):
    candidates = []
    for record in records:
        fields = ([('cold_prefill_tps', 'reported cold first request', False),
                   ('cold_prefill_tps_derived', 'cold first request; rate derived from prompt timer', True),
                   ('reported_inference_prefill_tps', 'direct inference; coldness unconfirmed', False)]
                  if metric == 'prefill' else
                  [('cold_decode_tps', 'reported cold first request', False),
                   ('reported_inference_decode_tps', 'direct inference; coldness unconfirmed', False),
                   ('request2_decode_tps', 'cached request 2; NOT cold', False)])
        for priority, (key, scope, derived) in enumerate(fields):
            if record.get(key) is not None:
                candidates.append((priority, record.get('date', ''), {
                    'rate': record[key], 'scope': scope, 'derived': derived,
                    'context': record.get('context'), 'ngl': record.get('ngl'),
                    'weights': record.get('weights'), 'kv': record.get('kv'),
                    'source_id': record['source_id'], 'json_pointer': record['json_pointer'],
                    'date': record.get('date'), 'workload_status': record.get('workload_status'),
                    'binary_hash': record.get('binary_hash'),
                }))
    if not candidates:
        reference = historical_metric(records, 'decode') if metric == 'prefill' else {}
        return {**reference, 'rate': None, 'scope': 'N/R: rate not recorded', 'derived': False}
    priority = min(x[0] for x in candidates)
    return sorted((x for x in candidates if x[0] == priority), key=lambda x: x[1])[-1][2]


def comparison_data(normal, historical, inventory, provenance):
    current = {x['model']: x for x in normal['models']}
    presets = {x['file']: x for x in inventory['models']}
    pairs = []
    for old in historical['current_models']:
        name = old['model']
        if not old.get('historical_records') or name not in current:
            continue
        new = current[name]
        preset = presets[name]
        sample = new.get('cold_sample') or {}
        request = sample.get('request') or {}
        pairs.append({
            'model': name, 'filename_match_only_not_weight_hash_equivalence': True,
            'actual_weight_types': old.get('actual_current_tensor_types') or preset.get('tensor_type_counts'),
            'historical': {m: historical_metric(old['historical_records'], m) for m in ('prefill', 'decode')},
            'new': {
                'prefill': request.get('prefill_tokens_per_second'),
                'decode': request.get('decode_tokens_per_second'),
                'source_arm': sample.get('source_arm', 'N/R: no accepted zero-cache first-request rate'),
                'context_requested': sample.get('context_requested', new.get('context_requested')),
                'context_actual': sample.get('context_actual_if_captured', new.get('context_actual')),
                'ngl': preset.get('ngl'), 'kv': str(preset.get('kv_k')) + '/' + str(preset.get('kv_v')),
                'normal_workload_status': new['status'],
                'source_request_sha256': sample.get('source_request_sha256'),
                'scope': 'Completed canonical zero-cache first-request observation only; prior-arm samples are explicitly labeled.',
            },
        })
    return {
        'schema': 1, 'as_of_utc': normal['generated_utc'], 'sweep_status': normal['status'],
        'recorded_models': normal['recorded_models'], 'planned_models': normal['planned_models'],
        'workflow_request_count': normal.get('workflow_request_count'),
        'supplemental_component_request_count': normal.get('supplemental_component_request_count',0),
        'supplemental_component_receipt': normal.get('supplemental_component_receipt'),
        'exact_filename_pairs': len(pairs), 'historical_published_commit': historical['published_repository_commit'],
        'historical_sources': historical['sources'], 'pairs': pairs,
        'patches_integrated': provenance['navi21']['patches_integrated'],
        'source': provenance['source'], 'toolchain': {k: provenance['toolchain'][k] for k in ('distribution', 'rocm_version', 'distribution_package_version', 'commit')},
        'limits': [
            'No ROCm 7.x tests were rerun. No percentage speedups or matched A/B attribution are computed.',
            'Exact filenames are paired; different quantizations/variants are not substituted. Historical weight hashes are not established by filename matching.',
            'Three historical direct-inference prefill rates have unconfirmed coldness. The Tema historical decode rate is cached request 2, not cold.',
            'Historical derived prefill uses new tokens divided by published prompt seconds, not a GPU-kernel-only timer.',
            'New rate bars require an accepted completed canonical zero-cache first request. A reused same-build component retains its prior workload-arm label.',
            'Contexts, offload, prompt size, cache state, workload, source and toolchain differ. Bars do not isolate any patch or compiler effect.',
            'Missing values are N/R and have no value bar; they are not zero-throughput measurements.',
        ],
    }


def chart(data, metric, path):
    from PIL import Image, ImageDraw, ImageFont
    width, row_height = 2500, 258
    height = 460 + row_height * len(data['pairs']) + 245
    colors = {'bg': '#101217', 'panel': '#191d24', 'fg': '#f3f1ef', 'muted': '#b0b5bf',
              'grid': '#343a45', 'old': '#9299a6', 'new': '#e26761' if metric == 'prefill' else '#efac78'}
    image = Image.new('RGB', (width, height), colors['bg'])
    draw = ImageDraw.Draw(image)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           f'<rect width="{width}" height="{height}" fill="{colors["bg"]}"/>']

    def text(x, y, value, size=24, color='fg', bold=False):
        font = ImageFont.truetype('C:/Windows/Fonts/' + ('segoeuib.ttf' if bold else 'segoeui.ttf'), size)
        draw.text((x, y), value, font=font, fill=colors[color])
        svg.append(f'<text x="{x}" y="{y + size}" fill="{colors[color]}" font-family="Segoe UI,Arial,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}">{html.escape(value)}</text>')

    def box(x, y, w, h, color):
        draw.rounded_rectangle((x, y, x + w, y + h), radius=5, fill=colors[color])
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{colors[color]}"/>')

    def condition(value):
        return 'N/R' if value is None else str(value)

    text(55, 35, 'ROCm 7.x vs ROCm 10.2  /  ' + metric.upper() + ' TOKENS / SECOND', 43, bold=True)
    text(55, 103, f"{data['recorded_models']} / {data['planned_models']} normal records  |  {data['exact_filename_pairs']} exact historical filename pairs", 29, 'new', True)
    text(55, 155, 'Published historical observations vs accepted new zero-cache components; no rerun of ROCm 7.x.', 26, 'muted')
    text(55, 201, 'Coldness and workload are NOT matched for every pair. No causal A/B or per-patch percentage claim.', 26, 'muted')
    text(55, 247, 'GRAY = historical 7.x   RED/ORANGE = 10.2   N/R = not recorded, with no zero-value bar', 25, 'muted')
    values = [1]
    for pair in data['pairs']:
        values += [pair['historical'][metric]['rate'] or 0, pair['new'][metric] or 0]
    scale = max(values) * 1.06
    text(55, 306, f'Common rate axis: 0–{scale:.1f} tokens/s', 23, 'muted')
    for i, pair in enumerate(data['pairs']):
        y = 365 + i * row_height
        box(35, y, 2430, row_height - 13, 'panel')
        text(55, y + 8, pair['model'], 26, bold=True)
        old, new = pair['historical'][metric], pair['new']
        text(55, y + 52, '7.x — ' + old['scope'], 22, 'muted')
        if old['rate'] is None:
            text(55, y + 88, 'N/R', 28, 'muted', True)
        else:
            box(55, y + 87, 1420 * old['rate'] / scale, 29, 'old')
            text(1510, y + 79, f"{old['rate']:.4f}" + (' *' if old['derived'] else ''), 27, bold=True)
        source = 'N/R: no completed zero-cache rate component' if new[metric] is None else 'supplemental packaged canonical request' if new['source_arm']=='supplemental packaged canonical request' else 'normal-arm zero-cache first request' if new['source_arm'] == 'current normal36-task baseline/delta' else 'prior same-build arm; canonical zero-cache component'
        text(55, y + 139, '10.2 — ' + source, 22, 'new')
        if new[metric] is None:
            text(55, y + 176, 'N/R — ' + new['normal_workload_status'].replace('_', ' '), 25, 'muted')
        else:
            box(55, y + 175, 1420 * new[metric] / scale, 29, 'new')
            text(1510, y + 167, f"{new[metric]:.4f}", 27, 'new', True)
        old_mode = 'rate not recorded' if old['rate'] is None else 'cold' if old['scope'].startswith('reported cold') or old['derived'] else 'cached' if 'cached' in old['scope'] else 'cold unconfirmed'
        labels = [
            '7.x context / NGL: ' + condition(old.get('context')) + ' / ' + condition(old.get('ngl')),
            '7.x KV: ' + condition(old.get('kv')),
            '7.x mode: ' + old_mode,
            '10.2 context / NGL: ' + condition(new['context_requested']) + ' / ' + condition(new['ngl']),
            '10.2 KV: ' + new['kv'],
            'Weight identity: exact filename only',
            'Workload/settings differ; see data',
        ]
        for j, label in enumerate(labels):
            text(1780, y + 51 + j * 24, label, 20, 'muted')
    y = 388 + row_height * len(data['pairs'])
    text(55, y, '* Derived historical prefill = published new tokens / prompt seconds; historical binary hash was not recorded for that run.', 23, 'muted')
    text(55, y + 43, 'Historical direct-inference/cached observations are labeled explicitly; new bars do not silently inherit their workload or coldness.', 23, 'muted')
    text(55, y + 86, 'All 38 current model outcomes and request timing channels are in the main report. Other historical matches remain N/R.', 23, 'muted')
    text(55, y + 129, 'Applied 14 Navi21 patches and pinned stack provenance are explained AFTER the visuals in the accompanying report.', 23, 'muted')
    svg.append('</svg>')
    temporary = path.with_name(path.stem + '.tmp-' + str(os.getpid()) + '.png')
    image.save(temporary)
    image.close()
    os.replace(temporary, path)
    atomic(path.with_suffix('.svg'), '\n'.join(svg) + '\n')


def write_comparison(normal, historical, inventory, provenance, output):
    data = comparison_data(normal, historical, inventory, provenance)
    prefill = output / 'rocm7-vs-rocm10-prefill-2026-12-10'
    decode = output / 'rocm7-vs-rocm10-decode-2026-12-10'
    atomic(prefill.with_suffix('.json'), json.dumps(data, indent=2) + '\n')
    # Deliberately sequential; each image buffer is released before the next plot.
    chart(data, 'prefill', prefill.with_suffix('.png'))
    chart(data, 'decode', decode.with_suffix('.png'))
    source = data['source']
    lines = [
        '# ROCm 7.x / ROCm 10.2 measured observations', '',
        f"As of {data['as_of_utc']}: {data['recorded_models']}/{data['planned_models']} normal model records. Historical rates are reused from publication; no ROCm 7.x tests were rerun.", '',
        'These are current-build baseline observations. Native PLE repair plus separate Qwen4-only MTP/speculative applicability and gfx1030 hipBLASLt tuning qualification remains required before release; later acceleration profiles are not folded into these bars.', '',
        'B1 rates include one [supplemental packaged canonical cold request](b1-packaged-cold-component-2026-12-10.json) with matching frozen baseline core binaries. The original 447 workflow requests and B1 workload result remain unchanged; this component does not execute MCP tools or retest the workflow.', '',
        '![Prefill comparison](rocm7-vs-rocm10-prefill-2026-12-10.png)', '',
        '[Prefill SVG](rocm7-vs-rocm10-prefill-2026-12-10.svg)', '',
        '![Decode comparison](rocm7-vs-rocm10-decode-2026-12-10.png)', '',
        '[Decode SVG](rocm7-vs-rocm10-decode-2026-12-10.svg) · [Comparison data for both metrics](rocm7-vs-rocm10-prefill-2026-12-10.json) · [All-model results](all-model-qualification-2026-12-10.md)', '',
        '## Applied RDNA2 patches and source provenance', '',
        f"All **{data['patches_integrated']} Navi21/RDNA2 patches are integrated** alongside compatibility and kernel-safety fixes. The stack is pinned to upstream llama.cpp [`{source['upstream_commit'][:9]}`](https://github.com/ggml-org/llama.cpp/commit/{source['upstream_commit']}). The [frozen baseline provenance](baseline-build-provenance-2026-12-10.json) records source snapshot `{source['compiled_source_snapshot']}`, embedded build identifier `{source['embedded_build_identifier']}`, and TheRock ROCm `{data['toolchain']['distribution_package_version']}`.", '',
        'These graphs compare recorded observations across multiple stack and workload variables. They do **not** isolate the effect of any individual patch, the patch set, or ROCm itself. No attributable percentage speedup is claimed.', '',
        '## Reading the paired observations', '',
    ]
    lines += ['- ' + value for value in data['limits']]
    lines += ['', 'The historical package lineage identifies ROCm 7.2, but individual historical rows retain their own weaker or missing binary provenance. Context, GPU-layer count, weight format, KV type, cache state and workload must be read with each row; exact filename matching does not establish byte-identical weights.', '',
              '[Historical source index](historical-metrics-index.json) · [Earlier report tables](../../docs/history/runtime-metrics-through-v0.2.2.md)', '']
    atomic(prefill.with_suffix('.md'), '\n'.join(lines))
    return {'prefill': prefill.with_suffix('.png').name, 'decode': decode.with_suffix('.png').name, 'pairs': len(data['pairs'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--normal-data', type=Path, required=True)
    parser.add_argument('--historical-index', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_comparison(load(args.normal_data), load(args.historical_index), load(args.inventory), load(args.provenance), args.output_directory)))
