"""Collect existing CPU native-state/raw receipts; render diagnostics, never run tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
STEM = 'phase2-native-state-2026-12-11'


def load(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def collect(base, raw_dir):
    raw, raw_hash = load(raw_dir / 'results.json')
    assert raw['completed'] and raw['full18sample_matrix_completed']
    assert raw['access_pattern'] == 'framed_metadata_first_v1'
    rows, pins = [], [{'role': 'independent_raw_results', 'sha256': raw_hash}]
    for size in ('small', 'medium', 'large'):
        folder = base / ('native-state-' + size + '-contiguous2m-20261211')
        native, native_hash = load(folder / 'fixture/results-12.json')
        launch, launch_hash = load(folder / 'launch.private.json')
        completion, _ = load(folder / 'completion.private.json')
        assert native['completed'] and completion['passed'] and not completion['guard_violation']
        assert len(native['cases']) == 3 and all(c['passed'] for c in native['cases'])
        assert native['configured_integrity_chunk_bytes'] == 2097152
        pins += [{'role': size + '_native_results', 'sha256': native_hash},
                 {'role': size + '_native_launch', 'sha256': launch_hash}]
        native_bytes = {c['physical_bytes'] for c in native['cases']}
        assert len(native_bytes) == 1
        for direction, field in (('save', 'save'), ('restore', 'restore')):
            independent = [s['raw'] for s in raw['samples']
                           if s['case'] == size and s['direction'] == direction]
            assert len(independent) == 3
            assert all(r['physical_file_bytes'] in native_bytes and not r['guard_triggered']
                       for r in independent)
            expected_pattern = ('finite_single_pass_framed_payload_then_table_footer_v1'
                                if direction == 'save' else 'finite_single_pass_framed_metadata_first_v1')
            assert all(r['io_contract']['access_pattern'] == expected_pattern for r in independent)
            stages = []
            for case in native['cases']:
                expected_frame = {key: case[key] for key in ('logical_bytes', 'leaf_count', 'alignment_bytes')}
                expected_frame['integrity_chunk_bytes'] = case['chunk_bytes']
                assert all(r['frame_descriptor'] == expected_frame for r in independent)
                metric = case[field]
                common = ('total_ms', 'setup_ms', 'hash_leaf_work_wall_sum_ms', 'hash_wait_ms',
                          'io_peak_outstanding', 'io_mean_outstanding', 'io_empty_ms',
                          'io_ready_holes_ms', 'workspace_peak_bytes')
                specific = (('write_io_ms', 'flush_ms') if direction == 'save' else
                            ('read_io_ms', 'copy_ms', 'authentication_tail_ms', 'setup_frame_io_ms'))
                stages.append({k: metric[k] for k in common + specific})
                applicable = (('producer_wall_ms', 'writer_release_ms', 'publish_ms')
                              if direction == 'save' else
                              ('deserialize_ms', 'logical_commit_ms', 'tensor_copy_ms', 'reader_release_ms'))
                stages[-1].update({k: case[k] for k in applicable})
                if direction == 'save':
                    stages[-1]['export'] = case['export']
            rates = [c[field + '_MBps'] for c in native['cases']]
            raw_rates = [r['decimal_MBps'] for r in independent]
            row = dict(size=size, direction=direction, physical_bytes=native_bytes.pop(),
                       native_MBps=rates, raw_MBps=raw_rates,
                       native_median_MBps=statistics.median(rates),
                       raw_median_MBps=statistics.median(raw_rates), stages=stages,
                       logical_bytes=native['cases'][0]['logical_bytes'],
                       canonical_roots=[c['canonical_merkle_root_hex'] for c in native['cases']],
                       native_direction_profile=native['selected_profile']['write' if direction == 'save' else 'read'],
                       raw_geometry=independent[0]['geometry'],
                       raw_guard_samples=[{k: r[k] for k in ('minimum_windows_available_bytes',
                           'minimum_system_commit_headroom_bytes', 'owned_resident_peak_bytes',
                           'guard_triggered')} for r in independent],
                       native_binary_sha256=launch['binary_sha256'],
                       native_guard= native['resource_guard_cumulative'])
            row['median_ratio'] = row['native_median_MBps'] / row['raw_median_MBps']
            rows.append(row)
            native_bytes = {c['physical_bytes'] for c in native['cases']}
    return dict(schema=1, scope='Three-repeat CPU native KV-memory serialization/parser/commit '
                'diagnostic versus independent framed-access raw I/O; not loaded-model, GPU or context C API',
                integrity_chunk_bytes=2097152, runtime_default_chunk_changed=False,
                actual_model_presets_changed=False, phase2_95percent_gate_passed=False,
                all_native_roundtrips_passed=True, comparisons=rows, artifacts=pins,
                raw_binary_sha256=raw['tool_binary_sha256'],
                effective_io_profile=raw['effective_profile'],
                shared_seed_sha256=raw['seed_tile_sha256'],
                native_geometry=native['geometry'],
                limitations=[
                    'Medians describe diagnostics; final acceptance requires every matched sample plus all integration gates.',
                    'First-write outliers retained. Separate native and raw processes; not an interleaved causal experiment.',
                    'A median ratio above 100% reflects separate measured runs; it does not establish throughput above a physical drive ceiling.',
                    'Same initialized Q8 seed and entropy; raw buffer phase resets differ from native tensor phase resets.',
                    'Native wall includes actual serializer, parser, verified copy and logical commit. Raw omits those operations.',
                    'Hash worker wall sums overlap I/O; they are neither CPU time nor additive critical-path durations.',
                    'Short finite samples do not qualify sustained thermal/SLC behavior.',
                    'Default-chunk accounting, public/manual file paths and real GPU/archive matrix remain open.'])


def render(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': '#eeeeee',
                         'axes.labelcolor': '#eeeeee', 'xtick.color': '#c3c5ce',
                         'ytick.color': '#c3c5ce', 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), facecolor='#0b0b0e')
    for ax, direction in zip(axes, ('save', 'restore')):
        rows = [r for r in data['comparisons'] if r['direction'] == direction]
        ax.set_facecolor('#111116')
        for offset, key, color, label in ((-.18, 'raw', '#459fff', 'Independent raw'),
                                          (.18, 'native', '#60dda6', 'Native CPU state')):
            values = [r[key + '_median_MBps'] for r in rows]
            ax.bar([i + offset for i in range(3)], values, width=.34,
                   color=color, label=label)
            for i, (row, value) in enumerate(zip(rows, values)):
                samples = row[key + '_MBps']
                ax.vlines(i + offset, min(samples), max(samples), color='#dddddd', lw=1.2)
                ax.text(i + offset, max(samples) + 75, f'{value:,.0f}',
                        ha='center', fontsize=10, color=color)
        ax.set_xticks(range(3), ['107 MB', '1.07 GB', '3.21 GB'])
        ax.set_title(direction.upper(), color='#ff4b32', loc='left', fontsize=17, pad=18)
        ax.set_ylabel('MB/s (decimal)')
        ax.set_ylim(0, 3800)
        ax.grid(axis='y', color='#33333d', alpha=.5)
        ax.set_axisbelow(True)
        for spine in ax.spines.values(): spine.set_color('#33333d')
        for i, row in enumerate(rows):
            ax.text(i, -420, f'Median ratio: {row["median_ratio"]:.1%}',
                    ha='center', color='#c3c5ce', fontsize=10)
    axes[0].legend(frameon=False, labelcolor='#eeeeee', loc='lower right')
    fig.text(.06, .925, 'NATIVE Q8 SNAPSHOT I/O', fontsize=28, weight='bold', color='white')
    fig.text(.06, .875, 'CPU component diagnostic | 3 repeats per size/direction | 95% gate remains open',
             fontsize=12, color='#c3c5ce')
    fig.text(.06, .09, 'Bars: medians. Whiskers: all recorded samples, including first-write outliers.',
             fontsize=11, color='#c3c5ce')
    fig.text(.06, .05, '2 MiB diagnostic integrity chunks; Q8 K/V, exact state readback, final durable flush retained. No GPU/workload claim.',
             fontsize=10, color='#c3c5ce')
    fig.subplots_adjust(left=.07, right=.97, bottom=.24, top=.79, wspace=.22)
    for suffix in ('png', 'svg'):
        fig.savefig(HERE / (STEM + '.' + suffix), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-base', type=Path)
    parser.add_argument('--raw-results', type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    args = parser.parse_args()
    assert args.cache.absolute().drive.upper() == 'D:'
    target = HERE / (STEM + '.json')
    if args.evidence_base or args.raw_results:
        assert args.evidence_base and args.raw_results
        data = collect(args.evidence_base, args.raw_results)
        encoded = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
        temporary = target.with_suffix('.json.tmp')
        temporary.write_bytes(encoded)
        os.replace(temporary, target)
        assert json.loads(target.read_bytes()) == data
    else:
        data, _ = load(target)
    lines = ['# Native Q8 state I/O: CPU diagnostic', '', data['scope'] + '.', '',
             '**Phase 2 acceptance remains open.** Every native round trip passed exact readback.', '',
             '| Size | Direction | Native median MB/s | Raw median MB/s | Median ratio |',
             '| --- | --- | ---: | ---: | ---: |']
    for r in data['comparisons']:
        lines.append(f'| {r["physical_bytes"]:,} B | {r["direction"]} | '
                     f'{r["native_median_MBps"]:,.3f} | {r["raw_median_MBps"]:,.3f} | {r["median_ratio"]:.2%} |')
    lines += ['', *['- ' + text for text in data['limitations']], '',
              f'[PNG]({STEM}.png) | [SVG]({STEM}.svg) | [All samples, stages and source pins]({STEM}.json)', '']
    (HERE / (STEM + '.md')).write_bytes('\n'.join(lines).encode())
    render(data, args.cache)


if __name__ == '__main__':
    main()
