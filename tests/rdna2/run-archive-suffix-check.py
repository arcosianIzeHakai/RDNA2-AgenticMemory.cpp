"""Prepare or explicitly run a guarded Qwen4 archive-suffix copy pilot.

Preparation is CPU-only. --execute is required to launch owned servers. The
pilot uses a verified prior read_text_file exchange and never executes output
tool calls.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import psutil
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path(r'D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase6-speculative-20261213')
MODEL = 'Qwen4-35B-A3B-10GB-REAP25-UD-Q4_K_XL.gguf'
SOURCE_RECORD = EVIDENCE / 'actual-source-tool-record.private.json'
SOURCE_PATH = ROOT / 'common' / 'suffix-automaton.h'
N_MAX, MIN_MATCH, RESIDENT_MIB = 8, 8, 16

def load(path):
    return json.loads(Path(path).read_bytes())

SPEC = importlib.util.spec_from_file_location('trusted_qwen_spec_runner', HERE / 'run-qwen4-spec-ab.py')
trusted = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trusted)
GRAMMAR_SPEC = importlib.util.spec_from_file_location('grammar_spec_runner', HERE / 'run-grammar-spec-check.py')
grammar = importlib.util.module_from_spec(GRAMMAR_SPEC)
GRAMMAR_SPEC.loader.exec_module(grammar)
from qwen4_spec_support import dump, stream_request

DEFAULT_OUTPUT = EVIDENCE / 'archive-suffix-check'

class PilotFailure(RuntimeError):
    def __init__(self, message, category, partial_stats=None):
        super().__init__(message)
        self.category = category
        if partial_stats is not None:
            self.partial_stats = partial_stats

def classify_failure(exc, partial_stats=None):
    category = getattr(exc, 'category', None)
    if category:
        return category
    if partial_stats and (partial_stats.get('stream_error') or partial_stats.get('http_status') not in (None, 200)):
        return 'RUNTIME_INDEX_CACHE_OR_GUARD'
    message = str(exc).upper()
    if any(x in message for x in ('PROPOSALS_NOT_OBSERVED', 'PROPOSALS_NOT_ACCEPTED', 'DRAFT_NOT_ACCEPTED')):
        return 'PROPOSAL_NOT_EXERCISED_OR_ACCEPTED'
    if any(x in message for x in ('INDEX', 'CACHE', 'PREFIX', 'RESTORE', 'GUARD', 'ARCHIVE_PATHS')):
        return 'RUNTIME_INDEX_CACHE_OR_GUARD'
    if any(x in message for x in ('SOURCE_COPY', 'TOOL_CALL', 'FINISH_REASON', 'REPETITION')):
        return 'MODEL_COPY_OR_FORMAT'
    return 'HARNESS_OR_ENVIRONMENT'

def compact_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')).hexdigest()

def source_exchange(canonical, source_file, record_path):
    record = load(record_path)
    if record.get('tool_name') != 'read_text_file' or not isinstance(record.get('arguments'), dict):
        raise ValueError('Source record is not a successful read_text_file exchange')
    if record.get('result', {}).get('isError', False):
        raise ValueError('read_text_file source record reports an error')
    path = source_file.resolve(strict=True)
    expected_path = Path(record['arguments'].get('path', '')).resolve(strict=True)
    data = path.read_bytes()
    source = record.get('source_text')
    if path != expected_path or not isinstance(source, str) or data.decode('utf-8', 'strict') != source:
        raise ValueError('MCP read path/content no longer matches the actual D: source file')
    if not path.is_relative_to(ROOT.resolve()) or not data or len(data) > 8192 or b'\0' in data:
        raise ValueError('Source must be a bounded project file on D:')

    tools = canonical.get('tools')
    if not isinstance(tools, list) or len(tools) != 134:
        raise ValueError('Canonical request must preserve all 134 tools')
    functions = [x.get('function', {}) for x in tools if isinstance(x, dict)]
    if len({x.get('name') for x in functions}) != 134:
        raise ValueError('Canonical tool names are not unique')
    tool = next((x for x in functions if x.get('name') == 'read_text_file'), None)
    schema = tool.get('parameters') if tool else None
    if not isinstance(schema, dict) or schema.get('type') != 'object':
        raise ValueError('Canonical read_text_file schema is missing')
    prop = (schema.get('properties') or {}).get('path')
    if not isinstance(prop, dict) or prop.get('type') != 'string' or 'path' not in schema.get('required', []):
        raise ValueError('Canonical read_text_file schema does not require a string path')

    call_id = 'archive-suffix-read-' + hashlib.sha256(data).hexdigest()[:16]
    args_text = json.dumps(record['arguments'], ensure_ascii=False, separators=(',', ':'))
    message_content = record['result']['content']
    if not isinstance(message_content, list) or not message_content or message_content[0].get('type') != 'text':
        raise ValueError('Read record does not contain a normal text result')
    tool_text = message_content[0].get('text')
    if tool_text != source:
        raise ValueError('Read result text differs from the verified source bytes')
    messages = copy.deepcopy(canonical.get('messages') or [])
    while messages and messages[-1].get('role') == 'user':
        messages.pop()
    if not messages or messages[0].get('role') != 'system':
        raise ValueError('Canonical request must retain system/persona/skills')
    messages.extend([
        {'role': 'user', 'content': 'Read this project source file.'},
        {'role': 'assistant', 'content': None, 'tool_calls': [{
            'id': call_id, 'type': 'function',
            'function': {'name': 'read_text_file', 'arguments': args_text},
        }]},
        {'role': 'tool', 'tool_call_id': call_id, 'name': 'read_text_file', 'content': tool_text},
        {'role': 'user', 'content': 'Repeat the preceding read_text_file result exactly, from its first character through its last. The final answer may omit only the single optional terminal line-feed after the final source character. Preserve every internal character and whitespace byte. Do not call tools, add explanation, or use a code fence. Output only the source text.'},
    ])
    return messages, source, data, tool

def prepare(args):
    out = args.output_root.resolve()
    if out.drive.upper() != 'D:':
        raise ValueError('Archive suffix pilot output must stay on D:')
    canonical = load(args.canonical_request)
    preset = next(x for x in load(args.preset_catalog)['models'] if x['model_id'] == MODEL)
    expected_request = {'temperature': 0.4, 'max_tokens': 32768, 'top_k': 20, 'min_p': 0, 'reasoning_effort': 'xhigh'}
    if any(preset['request'].get(k) != v for k, v in expected_request.items()):
        raise ValueError('Saved Qwen4 sampling/reasoning settings changed')
    if args.context_size not in (262144, 500000):
        raise ValueError('Context capacity must be 262144 or 500000')
    flags = trusted.preset_for_context(preset['ini'], args.context_size)
    path = (args.model_root / MODEL).resolve(strict=True)
    stat = path.stat()
    messages, source, source_bytes, tool = source_exchange(canonical, args.source_file, args.source_record)
    payload = copy.deepcopy(canonical)
    payload.update(preset['request'])
    payload.update(model=MODEL, messages=messages, tools=copy.deepcopy(canonical['tools']),
                   tool_choice='none', parallel_tool_calls=False, stream=True,
                   stream_options={'include_usage': True}, cache_prompt=True)
    if payload['tools'] != canonical['tools'] or len(payload['tools']) != 134:
        raise ValueError('The complete tool catalog changed')

    source_sha = hashlib.sha256(source_bytes).hexdigest()
    identity = {
        'model': MODEL, 'model_state': {'path': str(path), 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns},
        'context_size': args.context_size, 'preset': flags,
        'canonical_request_sha256': trusted.digest(args.canonical_request),
        'preset_catalog_sha256': trusted.digest(args.preset_catalog),
        'runtime_env_sha256': trusted.digest(args.runtime_env),
        'runtime_bin': str(args.runtime_bin.resolve()) if args.runtime_bin and args.runtime_bin.is_dir() else None,
        'server_sha256': trusted.digest(args.server) if args.server and args.server.is_file() else None,
        'runtime_artifact_manifest': trusted.artifact_manifest(args),
        'pilot_harness_sha256': trusted.digest(Path(__file__)),
        'trusted_runner_sha256': trusted.digest(HERE / 'run-qwen4-spec-ab.py'),
        'grammar_helper_sha256': trusted.digest(HERE / 'run-grammar-spec-check.py'),
        'support_module_sha256': trusted.digest(HERE / 'qwen4_spec_support.py'),
        'source_record_sha256': trusted.digest(args.source_record), 'source_path': str(args.source_file.resolve()),
        'source_sha256': source_sha, 'source_bytes': len(source_bytes),
        'output_oracle': 'exact_internal_source_text_optional_terminal_LF',
        'raw_source_bytes_sha256_separately_recorded': True,
        'read_text_file_schema_sha256': compact_sha(tool), 'request_sha256': compact_sha(payload),
        'archive_suffix_n_max': N_MAX, 'archive_suffix_min_match': MIN_MATCH,
        'archive_suffix_resident_mib': RESIDENT_MIB,
    }
    plan_path, request_path = out / 'archive-suffix-plan.private.json', out / 'archive-suffix-request.private.json'
    if plan_path.is_file():
        old = load(plan_path)
        mismatch = [k for k, v in identity.items() if old.get(k) != v]
        if mismatch:
            raise ValueError('Existing archive suffix plan differs in ' + ', '.join(mismatch) + '; use a fresh D: output root')
    out.mkdir(parents=True, exist_ok=True)
    dump(request_path, payload)
    plan = {
        'schema': 1, 'status': 'prepared_not_executed', 'request_file': str(request_path),
        'request_is_identical_across_modes': True, 'tool_choice': 'none', 'full_tool_count': 134,
        'source_tool_record_is_real_mcp_read': True, 'history_is_not_model_generated': True,
        'comparison_modes': [{'name': 'control', 'spec_type': 'none'},
                             {'name': 'candidate', 'spec_type': 'archive-suffix', 'n_max': N_MAX,
                              'min_match': MIN_MATCH, 'resident_mib': RESIDENT_MIB}],
        'proposal_gate': 'candidate final draft_n > 0 and draft_n_accepted > 0; initial zero-draft flights are expected until copied source prefix has been emitted',
        'restart_gate': 'only after exact output, accepted suffix proposals and faster warm wall than control',
        'tool_execution_by_runner': False, 'speed_claim': False, 'promotion_claim': False,
        'scope': 'One bounded source-copy component pilot; not SPEED-Bench or archive-wide qualification',
    }
    plan.update(identity)
    dump(plan_path, plan)
    return out, plan, payload, source

def argv_builder(args, plan, mode, arm):
    argv = trusted.argv_for(args, {'preset': plan['preset']}, 'off', arm)
    i = argv.index('--spec-type')
    argv[i + 1] = 'none' if mode == 'control' else 'archive-suffix'
    if mode == 'candidate':
        argv.extend(['--spec-archive-suffix-n-max', str(N_MAX),
                     '--spec-archive-suffix-min-match', str(MIN_MATCH),
                     '--spec-archive-suffix-resident-mib', str(RESIDENT_MIB)])
    return argv

def counters(stats):
    timing = stats.get('server_timings') or {}
    return {'draft_n': timing.get('draft_n'), 'draft_n_accepted': timing.get('draft_n_accepted')}

def install_events(text):
    rows = re.findall(r'archive suffix index: installed=(true|false) source_count=(\d+) frontier=([0-9a-f]+)', text)
    return any(ok == 'true' and int(n) > 0 for ok, n, _ in rows), rows

def capture(url, payload, run_dir, ordinal, cid, child, expected, monitor=None):
    detector = grammar.RepetitionDetector()
    def on_delta(event):
        delta = event.get('delta') or {}
        if delta.get('tool_calls'):
            if child.poll() is None:
                child.terminate()
            raise PilotFailure('UNEXPECTED_TOOL_CALL', 'MODEL_COPY_OR_FORMAT')
        try:
            detector.observe(delta)
        except Exception as exc:
            if child.poll() is None:
                child.terminate()
            raise PilotFailure(str(exc), 'MODEL_COPY_OR_FORMAT') from exc
        if monitor:
            failure = monitor.inspect()
            if failure:
                raise PilotFailure(failure, 'RUNTIME_INDEX_CACHE_OR_GUARD')
            if not monitor.restored:
                raise PilotFailure('MODEL_DELTA_BEFORE_RESTART_RESTORE', 'RUNTIME_INDEX_CACHE_OR_GUARD')
    if monitor:
        monitor.begin_request()
    try:
        result = stream_request(url + '/v1/chat/completions',
            {'Content-Type': 'application/json', 'X-Llama-Conversation-Id': cid, 'X-Llama-Branch-Id': 'main'},
            payload, run_dir, ordinal, model_delta_callback=on_delta)
    except Exception as exc:
        partial = getattr(exc, 'partial_stats', None)
        raise PilotFailure(str(exc), classify_failure(exc), partial) from exc
    assistant = result.get('assistant') or {}
    if assistant.get('tool_calls'):
        raise PilotFailure('UNEXPECTED_TOOL_CALL', 'MODEL_COPY_OR_FORMAT', result)
    content = assistant.get('content')
    if not isinstance(content, str) or content.removesuffix('\n') != expected.removesuffix('\n'):
        raise PilotFailure('SOURCE_COPY_OUTPUT_MISMATCH', 'MODEL_COPY_OR_FORMAT', result)
    reasons = result.get('finish_reasons') or []
    if not reasons or reasons[-1] != 'stop':
        raise PilotFailure('UNEXPECTED_FINISH_REASON', 'MODEL_COPY_OR_FORMAT', result)
    result['exact_source_copy'] = True
    result['output_oracle'] = 'exact_internal_source_text_optional_terminal_LF'
    result['raw_source_byte_equal'] = content.encode('utf-8') == expected.encode('utf-8')
    result['repetition_stop'] = detector.repeat
    if monitor:
        failure = monitor.inspect()
        if failure:
            raise PilotFailure(failure, 'RUNTIME_INDEX_CACHE_OR_GUARD', result)
        if not monitor.restored:
            raise PilotFailure('RESTART_CACHE_RESTORE_NOT_OBSERVED', 'RUNTIME_INDEX_CACHE_OR_GUARD', result)
    return result

def run_arm(args, run, plan, payload, source, mode, cid):
    arm = run / mode
    grammar.make_dirs(arm)
    record = {'mode': mode, 'spec_type': 'none' if mode == 'control' else 'archive-suffix',
              'completed': False, 'requests': [], 'request_sha256': plan['request_sha256'],
              'returned_tool_calls_are_executed': False, 'speed_claim': False}
    child = guard = None
    try:
        child, guard, slots, modules, roots = grammar.start_server(args, plan, mode, arm, argv_builder=argv_builder)
        record.update(actual_context=slots[0].get('n_ctx'), loaded_modules=modules, cache_archive_identity=roots)
        for ordinal, stage in ((1, 'cold'), (2, 'same-process repeat')):
            stats = capture(f'http://127.0.0.1:{args.port}', payload, arm, ordinal, cid, child, source)
            entry = {'stage': stage, 'result': stats}
            if stage == 'same-process repeat':
                cached = stats.get('cached_prompt_tokens')
                record['same_process_cached_prompt_tokens'] = cached
                if not isinstance(cached, int) or cached <= 0:
                    raise PilotFailure('SAME_PROCESS_PREFIX_REUSE_NOT_OBSERVED', 'RUNTIME_INDEX_CACHE_OR_GUARD')
            record['requests'].append(entry)
            if mode == 'candidate':
                logs = (arm / 'server.stderr.log').read_text(encoding='utf-8', errors='replace')
                installed, rows = install_events(logs)
                entry['suffix_install_log'] = rows
                entry['draft_counters'] = counters(stats)
                if not installed:
                    raise PilotFailure('ARCHIVE_SUFFIX_INDEX_NOT_INSTALLED', 'RUNTIME_INDEX_CACHE_OR_GUARD')
            if guard.violation:
                raise PilotFailure('OWNED_MEMORY_GUARD', 'RUNTIME_INDEX_CACHE_OR_GUARD')
        if mode == 'candidate':
            values = [counters(x['result']) for x in record['requests']]
            if not any(isinstance(x['draft_n'], int) and x['draft_n'] > 0 for x in values):
                raise PilotFailure('ARCHIVE_SUFFIX_PROPOSALS_NOT_OBSERVED', 'PROPOSAL_NOT_EXERCISED_OR_ACCEPTED')
            if not any(isinstance(x['draft_n_accepted'], int) and x['draft_n_accepted'] > 0 for x in values):
                raise PilotFailure('ARCHIVE_SUFFIX_PROPOSALS_NOT_ACCEPTED', 'PROPOSAL_NOT_EXERCISED_OR_ACCEPTED')
        record['completed'] = True
    except Exception as exc:
        record.update(error_type=type(exc).__name__, error=str(exc))
        partial = getattr(exc, 'partial_stats', None)
        record['failure_classification'] = classify_failure(exc, partial)
        if partial:
            record['partial_result'] = partial
    finally:
        if child:
            grammar.stop_owned(child, guard)
        if guard:
            record['memory_guard_violation'] = guard.violation
        record['server_exit_code'] = child.returncode if child else None
        dump(arm / 'arm-result.private.json', record)
    return record

def promising(control, candidate):
    try:
        c, d = control['requests'][1]['result'], candidate['requests'][1]['result']
        accepted = counters(d)['draft_n_accepted']
        return candidate['completed'] and isinstance(accepted, int) and accepted > 0 and d['wall_seconds'] < c['wall_seconds']
    except (IndexError, KeyError, TypeError):
        return False

def run_restart(args, run, plan, payload, source, candidate, cid):
    arm, restart = run / 'candidate', run / 'candidate' / 'restart'
    grammar.make_dirs(restart)
    child = guard = monitor = None
    record = {'stage': 'owned-worker restart repeat', 'completed': False, 'request_sha256': plan['request_sha256']}
    try:
        child, guard, slots, modules, roots = grammar.start_server(args, plan, 'candidate', restart,
                storage_arm=arm, argv_builder=argv_builder)
        if roots != candidate['cache_archive_identity']:
            raise PilotFailure('RESTART_CACHE_ARCHIVE_PATHS_CHANGED', 'RUNTIME_INDEX_CACHE_OR_GUARD')
        record.update(actual_context=slots[0].get('n_ctx'), loaded_modules=modules, cache_archive_identity=roots)
        monitor = grammar.RestartRestoreMonitor(child, restart / 'server.stderr.log')
        monitor.start()
        if monitor.inspect():
            raise PilotFailure(monitor.failure, 'RUNTIME_INDEX_CACHE_OR_GUARD')
        stats = capture(f'http://127.0.0.1:{args.port}', payload, restart, 1, cid, child, source, monitor)
        record['result'] = stats
        logs = (restart / 'server.stderr.log').read_text(encoding='utf-8', errors='replace')
        installed, rows = install_events(logs)
        record.update(result=stats, suffix_install_log=rows, draft_counters=counters(stats), restored=monitor.restored)
        if not installed:
            raise PilotFailure('RESTART_ARCHIVE_SUFFIX_INDEX_NOT_INSTALLED', 'RUNTIME_INDEX_CACHE_OR_GUARD', stats)
        if counters(stats)['draft_n'] <= 0 or counters(stats)['draft_n_accepted'] <= 0:
            raise PilotFailure('RESTART_ARCHIVE_SUFFIX_DRAFT_NOT_ACCEPTED', 'PROPOSAL_NOT_EXERCISED_OR_ACCEPTED', stats)
        if not isinstance(stats.get('cached_prompt_tokens'), int) or stats['cached_prompt_tokens'] <= 0:
            raise PilotFailure('RESTART_PREFIX_REUSE_NOT_OBSERVED', 'RUNTIME_INDEX_CACHE_OR_GUARD', stats)
        record['completed'] = True
    except Exception as exc:
        partial = getattr(exc, 'partial_stats', None)
        record.update(error_type=type(exc).__name__, error=str(exc),
                      failure_classification=classify_failure(exc, partial))
        if partial is not None:
            record['partial_result'] = partial
    finally:
        if monitor:
            monitor.close()
            record['restart_restore_log_observed'] = monitor.restored
        if child:
            grammar.stop_owned(child, guard)
        if guard:
            record['memory_guard_violation'] = guard.violation
        record['server_exit_code'] = child.returncode if child else None
        dump(restart / 'restart-result.private.json', record)
    return record

def execute(args, out, plan, payload, source):
    if not args.server or not args.server.is_file() or not args.runtime_bin or not args.runtime_bin.is_dir():
        raise ValueError('--execute requires explicit existing --server and --runtime-bin')
    for proc in psutil.process_iter(['name']):
        if (proc.info.get('name') or '').lower() == 'llama-server.exe':
            raise RuntimeError('Another llama-server exists; none was stopped')
    if (trusted.digest(args.server) != plan['server_sha256'] or
            trusted.artifact_manifest(args) != plan['runtime_artifact_manifest'] or
            trusted.digest(Path(__file__)) != plan['pilot_harness_sha256'] or
            trusted.digest(HERE / 'run-qwen4-spec-ab.py') != plan['trusted_runner_sha256'] or
            trusted.digest(HERE / 'run-grammar-spec-check.py') != plan['grammar_helper_sha256'] or
            trusted.digest(HERE / 'qwen4_spec_support.py') != plan['support_module_sha256']):
        raise ValueError('Prepared server/runtime/helper identity changed')
    run = out / ('run-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()))
    run.mkdir(exist_ok=False)
    cid = run.name + '-archive-suffix'
    results = []
    for mode in ('control', 'candidate'):
        item = run_arm(args, run, plan, payload, source, mode, cid)
        results.append(item)
        if not item['completed']:
            break
    restart = None
    if len(results) == 2 and all(x['completed'] for x in results) and promising(results[0], results[1]):
        restart = run_restart(args, run, plan, payload, source, results[1], cid)
    arms_complete = len(results) == 2 and all(x['completed'] for x in results)
    restart_failed = restart is not None and not restart.get('completed')
    status = ('candidate_restart_failed' if restart_failed else
              'both_arms_completed_component_only' if arms_complete else 'stopped_on_first_arm_failure')
    summary = {'schema': 1,
        'status': status,
        'run_directory': str(run), 'model': MODEL, 'context_size': plan['context_size'],
        'request_sha256': plan['request_sha256'], 'full_tool_count': 134,
        'modes_order': ['control:none', 'candidate:archive-suffix'], 'arms': results,
        'candidate_restart': restart, 'candidate_restart_attempted': restart is not None,
        'speed_claim': False, 'promotion_claim': False,
        'scope': 'One exact source-copy component pilot; not SPEED-Bench or full archive qualification'}
    dump(run / 'run-result.private.json', summary)
    return summary

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute', action='store_true', help='Explicitly start only owned control/candidate servers')
    p.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--canonical-request', type=Path, default=trusted.EVIDENCE / 'packaged-runtime-smoke/canonical-request.private.json')
    p.add_argument('--preset-catalog', type=Path, default=trusted.ROOT / 'packaging/windows/presets/models.json')
    p.add_argument('--runtime-env', type=Path, default=trusted.R2_ENV)
    p.add_argument('--model-root', type=Path, default=Path(r'D:\models'))
    p.add_argument('--source-file', type=Path, default=SOURCE_PATH)
    p.add_argument('--source-record', type=Path, default=SOURCE_RECORD)
    p.add_argument('--context-size', type=int, choices=[262144, 500000], default=500000)
    p.add_argument('--server', type=Path)
    p.add_argument('--runtime-bin', type=Path)
    p.add_argument('--port', type=int, default=11569)
    p.add_argument('--ready-timeout', type=int, default=600)
    args = p.parse_args()
    out, plan, payload, source = prepare(args)
    print(json.dumps({'prepared': True, 'execute_requested': args.execute, 'model': MODEL,
        'context_size': args.context_size, 'tool_count': 134, 'source_path': plan['source_path'],
        'source_sha256': plan['source_sha256'], 'request_sha256': plan['request_sha256'],
        'plan': str(out / 'archive-suffix-plan.private.json')}), flush=True)
    if not args.execute:
        return 0
    result = execute(args, out, plan, payload, source)
    print(json.dumps({'status': result['status'], 'run_result': str(Path(result['run_directory']) / 'run-result.private.json'),
        'candidate_restart': bool(result['candidate_restart'])}), flush=True)
    return 0 if result['status'] == 'both_arms_completed_component_only' else 1

if __name__ == '__main__':
    sys.exit(main())
