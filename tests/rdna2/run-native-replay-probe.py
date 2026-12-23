"""Prepare or explicitly run a guarded persistent replay-memo probe.

The probe seeds a real model-generated read_text_file call, restarts the
owned server with the same archive/cache roots, then submits a naturally edited
read_text_file request. Returned tool calls are captured and validated but
never executed. Preparation is local CPU work; --execute is required to start
servers.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = Path(r'D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213')
MODEL = 'Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf'
SOURCE_A = (ROOT / 'common/suffix-automaton.h').resolve(strict=True)
SOURCE_B = (ROOT / 'common/speculative-replay.h').resolve(strict=True)
REPLAY_MARKER = re.compile(
    r'replay_memo provider: mode=(completion|decision) restored=([01]) installed=([01]) '
    r'tokens=(\d+) status=(\d+) source_verified=([01]) origin_selected=([01]) '
    r'origin_payload_sha256=([0-9a-f]{64}|none) origin_source_id_sha256=([0-9a-f]{64}|none)')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


trusted = module('trusted_qwen_replay_runner', HERE / 'run-qwen4-spec-ab.py')
grammar = module('qwen4_replay_runtime_helpers', HERE / 'run-grammar-spec-check.py')
from qwen4_spec_support import dump, stream_request


def load(path):
    return json.loads(Path(path).read_bytes())


def compact_sha(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def build_payload(canonical, preset, target):
    value = copy.deepcopy(canonical)
    value.update(preset['request'])
    value.update(model=MODEL, stream=True, stream_options={'include_usage': True},
                 cache_prompt=True, tool_choice='required', parallel_tool_calls=False)
    while value['messages'] and value['messages'][-1].get('role') == 'user':
        value['messages'].pop()
    value['messages'].append({'role': 'user', 'content':
        'Use the read_text_file tool to read the complete contents of this project source file. '
        'Make exactly one tool call and stop without prose. Path: ' + str(target)})
    return value


def prepare(args):
    out = args.output_root.resolve()
    if out.drive.upper() != 'D:':
        raise ValueError('Replay probe output must stay on D:')
    if args.context_size not in (262144, 500000):
        raise ValueError('Context capacity must be 262144 or 500000')
    catalog = load(args.preset_catalog)
    preset = next(x for x in catalog['models'] if x['model_id'] == MODEL)
    flags = trusted.preset_for_context(preset['ini'], args.context_size)
    expected = {'temperature': 0.4, 'max_tokens': 32768, 'top_k': 20,
                'min_p': 0, 'reasoning_effort': 'xhigh'}
    if any(preset['request'].get(key) != val for key, val in expected.items()):
        raise ValueError('Saved Qwen4 sampler/reasoning settings changed')
    canonical = load(args.canonical_request)
    tools = canonical.get('tools')
    if not isinstance(tools, list) or len(tools) != 134:
        raise ValueError('Canonical request must retain all 134 tools')
    if len({x.get('function', {}).get('name') for x in tools}) != 134:
        raise ValueError('Canonical tool names are not unique')
    tool = next((x for x in tools if x.get('function', {}).get('name') == 'read_text_file'), None)
    schema = (tool or {}).get('function', {}).get('parameters', {})
    if not isinstance(schema, dict) or schema.get('type') != 'object' or 'path' not in schema.get('properties', {}):
        raise ValueError('Canonical read_text_file path schema is unavailable')
    for path in (SOURCE_A, SOURCE_B):
        if not path.is_file():
            raise ValueError('Probe source file is missing: ' + str(path))
    payloads = [build_payload(canonical, preset, SOURCE_A), build_payload(canonical, preset, SOURCE_B)]
    if payloads[0]['tools'] != payloads[1]['tools'] or payloads[0]['tools'] != tools:
        raise ValueError('The full canonical tool catalog changed between requests')
    if payloads[0]['messages'][:-1] != payloads[1]['messages'][:-1]:
        raise ValueError('Seed and edited request differ outside the final user turn')
    model_path = (args.model_root / MODEL).resolve(strict=True)
    model_stat = model_path.stat()
    artifacts = trusted.artifact_manifest(args)
    plan = {
        'schema': 1, 'status': 'prepared_not_executed', 'model': MODEL,
        'model_state': {'path': str(model_path), 'bytes': model_stat.st_size, 'mtime_ns': model_stat.st_mtime_ns},
        'context_size': args.context_size,
        'context_scope': 'isolated launch-time capacity; saved preset/catalog unchanged',
        'preset': flags, 'request_settings': preset['request'], 'full_tool_count': 134,
        'tool_name': 'read_text_file', 'source_paths': [str(SOURCE_A), str(SOURCE_B)],
        'source_file_sha256': [trusted.digest(SOURCE_A), trusted.digest(SOURCE_B)],
        'canonical_request_sha256': trusted.digest(args.canonical_request),
        'preset_catalog_sha256': trusted.digest(args.preset_catalog),
        'runtime_env_sha256': trusted.digest(args.runtime_env),
        'server_sha256': trusted.digest(args.server) if args.server and args.server.is_file() else None,
        'runtime_artifact_manifest': artifacts,
        'runtime_bin': str(args.runtime_bin.resolve()) if args.runtime_bin and args.runtime_bin.is_dir() else None,
        'request_sha256': [compact_sha(x) for x in payloads],
        'request_intent': ['seed prior natural tool-call completion', 'edited request reads a different project source'],
        'modes': [{'name': 'control', 'spec_type': 'none'},
                  {'name': 'candidate', 'spec_type': 'replay-memo', 'n_max': args.replay_n_max}],
        'selected_modes': ['candidate'] if args.candidate_only else ['control', 'candidate'],
        'same_logical_conversation_and_branch': True,
        'storage': 'isolated per-arm archive/cache roots; identical arm roots reused across the owned worker restart',
        'pairing': 'seed and edited request bodies identical across control/candidate; rendered prompts must also match per stage',
        'native_replay_evidence_required': 'numeric replay_memo provider marker with restored=1, installed=1, source_verified=1, origin_selected=1; draft/accepted metric deltas are not provenance by themselves',
        'ordinary_target_verification_required': True, 'generated_tool_calls_executed': False,
        'scope': 'Qwen4 replay-memo probe only; no full Phase6/SPEED-Bench qualification claim',
    }
    if args.execute and (not args.server or not args.server.is_file() or not args.runtime_bin or not args.runtime_bin.is_dir()):
        raise ValueError('--execute requires explicit existing --server and --runtime-bin paths')
    out.mkdir(parents=True, exist_ok=True)
    planned_files = [(out / 'plan.private.json', plan)] + [
        (out / f'request-{index:03d}.private.json', payload)
        for index, payload in enumerate(payloads, 1)]
    existing = [path.exists() for path, _ in planned_files]
    if any(existing):
        if not all(existing) or any(load(path) != value for path, value in planned_files):
            raise ValueError('Existing prepared files differ; select a fresh --output-root')
    else:
        for path, value in planned_files:
            dump(path, value)
    return out, plan, payloads


def argv_for(args, plan, mode, arm):
    argv = trusted.argv_for(args, {'preset': plan['preset']}, 'off', arm)
    index = argv.index('--spec-type')
    if mode == 'control':
        argv[index + 1] = 'none'
    else:
        argv[index + 1] = 'replay-memo'
        argv.extend(['--spec-replay-memo-n-max', str(args.replay_n_max)])
    return argv


def counters(url):
    names = ('spec_decode_num_draft_tokens_total', 'spec_decode_num_accepted_tokens_total')
    with urllib.request.urlopen(url + '/metrics', timeout=10) as response:
        raw = response.read().decode('utf-8')
    found = {}
    for name in names:
        match = re.search(r'^llamacpp:' + re.escape(name) + r'\s+([0-9.eE+\-]+)\s*$', raw, re.M)
        if not match:
            raise RuntimeError('REQUIRED_METRIC_MISSING: ' + name)
        number = float(match.group(1))
        if number < 0 or not number.is_integer():
            raise RuntimeError('INVALID_COUNTER: ' + name)
        found[name] = int(number)
    return found


def validate_call(stats, target):
    calls = grammar.normalized_tool_calls(stats)
    if len(calls) != 1 or calls[0]['name'] != 'read_text_file':
        return False
    try:
        arguments = json.loads(calls[0]['arguments'])
        return set(arguments) == {'path'} and Path(arguments['path']).resolve(strict=True) == target.resolve(strict=True) and \
            stats.get('done') is True and not stats.get('stream_error') and \
            stats.get('finish_reasons') == ['tool_calls'] and not (stats.get('assistant') or {}).get('content')
    except (ValueError, TypeError, OSError):
        return False


def parse_replay_markers(path):
    lines = Path(path).read_text(encoding='utf-8', errors='replace').splitlines()
    output = []
    for line in lines:
        if 'replay_memo provider:' not in line:
            continue
        match = REPLAY_MARKER.search(line)
        if not match:
            output.append({'parse_error': True})
        else:
            mode, restored, installed, tokens, status, verified, selected, payload_hash, source_hash = match.groups()
            output.append({'mode': mode, 'restored': restored == '1', 'installed': installed == '1',
                'tokens': int(tokens), 'status': int(status), 'source_verified': verified == '1',
                'origin_selected': selected == '1', 'origin_payload_sha256': payload_hash,
                'origin_source_id_sha256': source_hash})
    return output


def validate_launch(process_arm, mode, context_size, replay_n_max):
    launch = load(process_arm / 'launch.private.json')
    argv = launch.get('argv')
    if not isinstance(argv, list):
        raise RuntimeError('LAUNCH_ARGV_MISSING')
    expected_spec = 'none' if mode == 'control' else 'replay-memo'
    if '--spec-type' not in argv or argv[argv.index('--spec-type') + 1] != expected_spec:
        raise RuntimeError('LAUNCHED_SPEC_TYPE_MISMATCH')
    if '--ctx-size' not in argv or argv[argv.index('--ctx-size') + 1] != str(context_size):
        raise RuntimeError('LAUNCHED_CONTEXT_MISMATCH')
    if '--cache-ram' not in argv or argv[argv.index('--cache-ram') + 1] != '0':
        raise RuntimeError('FROZEN_CACHE_RAM_FLAG_MISSING')
    if mode == 'candidate' and ('--spec-replay-memo-n-max' not in argv or
            argv[argv.index('--spec-replay-memo-n-max') + 1] != str(replay_n_max)):
        raise RuntimeError('REPLAY_MEMO_DRAFT_BOUND_MISMATCH')
    return {'mode': mode, 'context_size_requested': context_size,
            'replay_n_max': replay_n_max if mode == 'candidate' else None,
            'cache_ram': '0', 'server_sha256': launch.get('server_sha256'),
            'runtime_env_sha256': launch.get('runtime_env_sha256'),
            'runtime_bin': launch.get('runtime_bin')}


def run_arm(args, run, plan, payloads, mode):
    arm = run / mode
    grammar.make_dirs(arm)
    result = {'mode': mode, 'completed': False, 'requests': [], 'request_sha256': plan['request_sha256']}
    child = guard = None
    storage_roots = None
    exit_codes = []
    try:
        for ordinal, payload in enumerate(payloads, 1):
            process_arm = arm / f'process-{ordinal:03d}'
            grammar.make_dirs(process_arm)
            child, guard, slots, modules, roots = grammar.start_server(args, plan, mode, process_arm,
                storage_arm=arm, argv_builder=argv_for)
            launch_identity = validate_launch(process_arm, mode, args.context_size, args.replay_n_max)
            storage_roots = roots if storage_roots is None else storage_roots
            if roots != storage_roots:
                raise RuntimeError('ARCHIVE_OR_CACHE_ROOT_CHANGED_ACROSS_RESTART')
            if slots[0]['n_ctx'] < args.context_size:
                raise RuntimeError('ACTUAL_CONTEXT_BELOW_REQUESTED_CAPACITY')
            process_record = {'ordinal': ordinal, 'pid': child.pid,
                'context_requested': args.context_size, 'context_actual': slots[0]['n_ctx'],
                'modules': modules, 'storage_roots': roots, 'launch_identity': launch_identity,
                'conversation_id': run.name + '-replay-probe', 'requested_branch_id': 'main',
                'branch_resolution': 'runtime may fork this requested branch after an edit'}
            result.setdefault('processes', []).append(process_record)
            url = f'http://127.0.0.1:{args.port}'
            before = counters(url)
            request_dir = process_arm / 'requests'
            request_dir.mkdir()
            cid = process_record['conversation_id']
            target = Path(plan['source_paths'][ordinal - 1])
            stats = stream_request(url + '/v1/chat/completions',
                {'Content-Type': 'application/json', 'X-Llama-Conversation-Id': cid,
                 'X-Llama-Branch-Id': 'main'}, payload, request_dir, ordinal)
            if stats.get('request_sha256') != plan['request_sha256'][ordinal - 1]:
                raise RuntimeError('ACTUAL_REQUEST_BYTES_DIFFER_FROM_PREPARED_IDENTITY')
            after = counters(url)
            delta = {key: after[key] - before[key] for key in before}
            if any(value < 0 for value in delta.values()):
                raise RuntimeError('COUNTER_RESET_DURING_REQUEST')
            valid = validate_call(stats, target)
            result['requests'].append({'ordinal': ordinal, 'request_sha256': stats['request_sha256'],
                'result': stats, 'valid_expected_call': valid, 'counter_before': before,
                'counter_after': after, 'counter_delta': delta, 'rendered_prompt_files':
                [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': trusted.digest(p)}
                 for p in sorted((process_arm / 'prompt-logs').glob('*.txt'))]})
            if not valid:
                raise RuntimeError('EXPECTED_READ_TEXT_FILE_CALL_NOT_OBSERVED')
            if guard.violation:
                raise RuntimeError('OWNED_MEMORY_GUARD')
            grammar.stop_owned(child, guard)
            process_record['replay_provider_markers'] = parse_replay_markers(
                process_arm / 'server.stderr.log')
            exit_codes.append(child.returncode)
            child = guard = None
        result['completed'] = True
    except Exception as exc:
        result.update(error_type=type(exc).__name__, error=str(exc), partial=getattr(exc, 'partial_stats', None))
    finally:
        if child or guard:
            grammar.stop_owned(child, guard)
            if child:
                exit_codes.append(child.returncode)
        result['server_exit_codes'] = exit_codes
        dump(arm / 'arm-result.private.json', result)
    if mode == 'control' and any(any(v for v in x['counter_delta'].values()) for x in result['requests']):
        result['completed'] = False
        result['error'] = 'CONTROL_SPECULATION_COUNTERS_NONZERO'
        dump(arm / 'arm-result.private.json', result)
    if mode == 'candidate' and result['completed']:
        last = result['requests'][-1]['counter_delta']
        processes = result.get('processes', [])
        markers = processes[-1].get('replay_provider_markers', []) if processes else []
        valid_markers = [m for m in markers if m.get('mode') == 'completion' and m.get('restored') and m.get('installed') and
                   m.get('source_verified') and m.get('origin_selected') and m.get('tokens', 0) > 0 and
                   m.get('status') == 0 and re.fullmatch(r'[0-9a-f]{64}', m.get('origin_payload_sha256', '')) and
                   re.fullmatch(r'[0-9a-f]{64}', m.get('origin_source_id_sha256', ''))]
        if (not valid_markers or any(m.get('parse_error') for m in markers) or
                len({(m['origin_payload_sha256'], m['origin_source_id_sha256']) for m in valid_markers}) != 1):
            result['completed'] = False
            result['error'] = 'NATIVE_REPLAY_RESTORE_OR_SOURCE_PROVENANCE_NOT_OBSERVED'
        if not any(v > 0 for v in last.values()):
            result['completed'] = False
            result['error'] = 'REPLAY_DRAFT_COUNTERS_ZERO'
        dump(arm / 'arm-result.private.json', result)
    return result


def compare_prompts(run):
    pairs = {}
    for mode in ('control', 'candidate'):
        per_stage = {}
        for ordinal in (1, 2):
            files = sorted((run / mode / f'process-{ordinal:03d}' / 'prompt-logs').glob('*.txt'))
            if len(files) != 1:
                raise RuntimeError(f'RENDERED_PROMPT_COUNT_{mode}_{ordinal}_{len(files)}')
            per_stage[str(ordinal)] = {'sha256': trusted.digest(files[0]), 'bytes': files[0].stat().st_size}
        pairs[mode] = per_stage
    equal = all(pairs['control'][str(i)] == pairs['candidate'][str(i)] for i in (1, 2))
    dump(run / 'rendered-prompt-comparison.private.json',
         {'arms': pairs, 'byte_identical_per_stage': equal,
          'request_body_sha256': load(run / 'plan.private.json')['request_sha256']})
    if not equal:
        raise RuntimeError('RENDERED_PROMPTS_DIFFER; no matched comparison')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--candidate-only', action='store_true',
                        help='Focused restore regression only; never a paired speed qualification')
    parser.add_argument('--server', type=Path)
    parser.add_argument('--runtime-bin', type=Path)
    parser.add_argument('--context-size', type=int, choices=(262144, 500000), default=500000)
    parser.add_argument('--replay-n-max', type=int, default=8)
    parser.add_argument('--port', type=int, default=11570)
    parser.add_argument('--ready-timeout', type=int, default=600)
    parser.add_argument('--output-root', type=Path, default=EVIDENCE / 'native-replay-probe')
    parser.add_argument('--canonical-request', type=Path, default=EVIDENCE / 'inputs/canonical-request.private.json')
    parser.add_argument('--preset-catalog', type=Path, default=ROOT / 'packaging/windows/presets/models.json')
    parser.add_argument('--runtime-env', type=Path, default=ROOT / 'packaging/windows/config/runtime-env.json')
    parser.add_argument('--model-root', type=Path, default=Path(r'D:\models'))
    args = parser.parse_args()
    if not 1 <= args.replay_n_max <= 1024:
        raise ValueError('--replay-n-max must be in 1..1024')
    if args.execute and (not args.server or not args.runtime_bin):
        raise ValueError('--execute requires explicit --server and --runtime-bin')
    out, plan, payloads = prepare(args)
    run = out / ('run-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    if not args.execute:
        print(json.dumps({'event': 'prepared', 'output_root': str(out), 'plan': str(out / 'plan.private.json'),
                          'execute': False, 'request_sha256': plan['request_sha256']}), flush=True)
        return
    if args.server is None or args.runtime_bin is None:
        raise ValueError('Missing explicit native server/runtime paths')
    if run.exists():
        raise FileExistsError(str(run))
    run.mkdir(parents=True)
    shutil.copy2(out / 'plan.private.json', run / 'plan.private.json')
    for index, payload in enumerate(payloads, 1):
        dump(run / f'request-{index:03d}.private.json', payload)
    results = []
    for mode in plan['selected_modes']:
        results.append(run_arm(args, run, plan, payloads, mode))
        dump(run / 'results.private.json', {'arms': results, 'phase6_complete': False})
        if not results[-1]['completed']:
            break
    if len(results) == 2 and all(result['completed'] for result in results):
        contexts = [p['context_actual'] for arm_result in results for p in arm_result.get('processes', [])]
        module_sets = [sorted((m['name'].lower(), m['sha256']) for m in p['modules'])
                       for arm_result in results for p in arm_result.get('processes', [])]
        if len(set(contexts)) != 1:
            raise RuntimeError('ACTUAL_CONTEXT_DIFFERS_ACROSS_PAIRED_REQUESTS')
        if any(value != module_sets[0] for value in module_sets[1:]):
            raise RuntimeError('LOADED_NATIVE_RUNTIME_MODULES_DIFFER_ACROSS_ARMS')
        compare_prompts(run)
    elif not (args.candidate_only and len(results) == 1 and results[0]['completed']):
        raise RuntimeError('ONE_OR_MORE_ARMS_INCOMPLETE; raw logs and arm results preserved at ' + str(run))
    print(json.dumps({'event': 'finished', 'run': str(run),
                      'completed': [x['completed'] for x in results], 'phase6_complete': False}), flush=True)


if __name__ == '__main__':
    main()
