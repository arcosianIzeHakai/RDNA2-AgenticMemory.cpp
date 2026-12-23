# SPDX-License-Identifier: MIT
"""Measure repeated Qwen4 SSD restores with opt-in stage traces; root runs this."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = Path(r'D:\Codex\work\RDNA2-16GB-Runtime\evidence\phase1-20261210')
DEFAULT_RUN = EVIDENCE / 'phase2-verification/qwen4-integrated-storage/run-20261211T012710Z/off'
OLD_TARGET_BYTES = 769_048_576
STAGE_NAMES = {1: 'read', 2: 'hash', 3: 'copy', 4: 'raw_read'}

spec = importlib.util.spec_from_file_location('trusted_qwen_runner', HERE / 'run-qwen4-spec-ab.py')
trusted = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trusted)
from qwen4_spec_support import IO_WORKSPACE, RESERVE, RuntimeGuard, compact, dump


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def regular(path, directory=False):
    path = Path(path).absolute()
    for entry in [*reversed(path.parents), path]:
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Path has a reparse/link component: ' + str(entry))
    if directory and not path.is_dir():
        raise ValueError('Required directory missing: ' + str(path))
    if not directory and not path.is_file():
        raise ValueError('Required regular file missing: ' + str(path))
    return path.resolve()


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError('Endpoint response exceeded 2 MiB')
        return response.status, json.loads(raw)


def erase_slot(url, out, ordinal):
    request = urllib.request.Request(url + '/slots/0?action=erase', data=b'', method='POST')
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read(1024 * 1024 + 1)
        if response.status != 200 or len(raw) > 1024 * 1024:
            raise RuntimeError('Slot erase did not return bounded HTTP 200')
        body = json.loads(raw) if raw else {}
        dump(out / f'erase-{ordinal:02d}.private.json', {'http_status': response.status, 'body': body})
    _, slots = get_json(url + '/slots')
    dump(out / f'slots-after-erase-{ordinal:02d}.private.json', slots)
    if len(slots) != 1 or slots[0].get('id') != 0 or slots[0].get('n_ctx') != 500224 or slots[0].get('is_processing'):
        raise RuntimeError('Slot 0 was not idle after erase')
    return body


def request_ready(url, headers, payload, out, ordinal, timeout):
    body = compact(payload).encode('utf-8')
    stem = f'request-{ordinal:02d}'
    dump(out / (stem + '.private.json'), payload)
    raw_path = out / (stem + '.sse.private')
    event_path = out / (stem + '-events.private.jsonl')
    timing = {'first_sse_s': None, 'first_model_delta_s': None, 'first_model_text_s': None,
              'first_reasoning_s': None, 'first_visible_s': None, 'first_tool_s': None}
    content, reasoning, finish = [], [], []
    tools, usage, server_timings = [], None, None
    start = time.perf_counter()
    deadline = start + timeout
    http_status, done, error, caught = None, False, None, None
    raw_file = raw_path.open('xb')
    events = event_path.open('x', encoding='utf-8')

    def mark(key, elapsed):
        if timing[key] is None:
            timing[key] = elapsed

    def dispatch(data):
        nonlocal usage, server_timings, done
        elapsed = time.perf_counter() - start
        mark('first_sse_s', elapsed)
        if data == '[DONE]':
            done = True
            return
        obj = json.loads(data)
        events.write(compact({'elapsed_s': elapsed, 'event': obj}) + '\n')
        events.flush()
        if obj.get('usage') is not None:
            usage = obj['usage']
        if obj.get('timings') is not None:
            server_timings = obj['timings']
        if obj.get('error'):
            raise RuntimeError('Server stream error: ' + compact(obj['error']))
        for choice in obj.get('choices', []):
            delta = choice.get('delta') or {}
            visible = delta.get('content') or ''
            thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if visible:
                mark('first_model_delta_s', elapsed)
                mark('first_model_text_s', elapsed)
                mark('first_visible_s', elapsed)
                content.append(visible)
            if thought:
                mark('first_model_delta_s', elapsed)
                mark('first_model_text_s', elapsed)
                mark('first_reasoning_s', elapsed)
                reasoning.append(thought)
            if delta.get('tool_calls'):
                tools.extend(delta['tool_calls'])
                if any((c.get('function') or {}).get('name') or (c.get('function') or {}).get('arguments')
                       for c in delta['tool_calls']):
                    mark('first_model_delta_s', elapsed)
                    mark('first_tool_s', elapsed)
            if choice.get('finish_reason') is not None:
                finish.append(choice['finish_reason'])

    try:
        req = urllib.request.Request(url + '/v1/chat/completions', data=body, headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=timeout) as response:
            http_status = response.status
            data = []
            for line in response:
                raw_file.write(line)
                raw_file.flush()
                if time.perf_counter() > deadline:
                    raise TimeoutError('READY request exceeded its wall deadline')
                line = line.decode('utf-8', 'replace').rstrip('\r\n')
                if line.startswith('data:'):
                    data.append(line[5:].lstrip(' '))
                elif not line and data:
                    dispatch('\n'.join(data))
                    data = []
            if data:
                dispatch('\n'.join(data))
    except urllib.error.HTTPError as exc:
        http_status = exc.code
        error = exc.read(1024 * 1024).decode('utf-8', 'replace')
    except Exception as exc:
        caught, error = exc, str(exc)
    finally:
        raw_file.close()
        events.close()
    elapsed = time.perf_counter() - start
    assistant_text = ''.join(content)
    result = {
        'http_status': http_status, 'request_sha256': hashlib.sha256(body).hexdigest(),
        'wall_seconds': elapsed, 'timing_seconds': timing, 'usage': usage,
        'server_timings': server_timings, 'finish_reasons': finish, 'done': done,
        'tool_delta_count': len(tools), 'ready_text_verified': assistant_text == 'READY',
        'assistant_text_sha256': hashlib.sha256(assistant_text.encode()).hexdigest(),
        'reasoning_chars': sum(map(len, reasoning)), 'stream_error': error,
        'raw_stream_path': raw_path.name, 'event_path': event_path.name,
    }
    dump(out / (stem + '-result.private.json'), result)
    if caught is not None:
        result['error_type'] = type(caught).__name__
    return result


class NativeRestoreFailureWatch:
    markers = (b'E state_seq_prepare_stream', b'state payload read failed:')

    def __init__(self, session):
        self.session = session
        self.path = session['process_dir'] / 'server.stderr.log'
        self.start_offset = self.path.stat().st_size
        self.stop_event = threading.Event()
        self.failure = None
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def start(self):
        self.thread.start()

    def _watch(self):
        cursor = self.start_offset
        overlap = b''
        while not self.stop_event.wait(0.1):
            try:
                with self.path.open('rb') as stream:
                    stream.seek(cursor)
                    data = stream.read(8192)
            except OSError:
                continue
            if not data:
                continue
            combined = overlap + data
            base_offset = cursor - len(overlap)
            cursor += len(data)
            for marker in self.markers:
                at = combined.find(marker)
                if at < 0:
                    continue
                lo = max(0, at - 512)
                hi = min(len(combined), at + len(marker) + 1536)
                failure = {
                    'match': marker.decode('ascii'),
                    'stderr_path': str(self.path),
                    'match_offset': base_offset + at,
                    'context_bytes': min(2048, hi - lo),
                    'context': combined[lo:hi][:2048].decode('utf-8', 'replace'),
                    'child_pid': self.session['child'].pid,
                    'child_create_time': self.session['created'],
                    'child_executable': self.session['server_path'],
                    'termination_requested': False,
                    'ownership_verified': False,
                }
                try:
                    import psutil
                    process = psutil.Process(self.session['child'].pid)
                    owned = (abs(process.create_time() - self.session['created']) < 0.01 and
                             str(Path(process.exe()).resolve()).lower() == self.session['server_path'].lower())
                    failure['ownership_verified'] = owned
                    if owned and self.session['child'].poll() is None:
                        self.session['child'].terminate()
                        failure['termination_requested'] = True
                except Exception as exc:
                    failure['ownership_check_error'] = type(exc).__name__
                self.failure = failure
                dump(self.session['process_dir'] / 'native-restore-failure.private.json', failure)
                return
            overlap = combined[-128:]

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        return self.failure


def archive_blobs(archive):
    namespaces = [p / 'blobs' for p in archive.iterdir()
                  if p.is_dir() and not p.name.startswith('.') and (p / 'blobs').is_dir()]
    if len(namespaces) > 1:
        raise ValueError('Expected one archive blob namespace, found multiple')
    blobs = namespaces[0] if namespaces else archive / '__missing_blobs__'
    if not blobs.is_dir():
        return {'bytes': 0, 'files': [], 'tree_sha256': None}
    rows = []
    for path in sorted(blobs.rglob('*')):
        if path.is_symlink() or getattr(path.lstat(), 'st_file_attributes', 0) & 0x400:
            raise ValueError('Reparse point in archive blob tree')
        if path.is_file():
            rows.append({'path': path.relative_to(blobs).as_posix(), 'bytes': path.stat().st_size,
                         'sha256': file_sha(path)})
    encoded = compact(rows).encode('utf-8')
    return {'bytes': sum(x['bytes'] for x in rows), 'files': rows,
            'tree_sha256': hashlib.sha256(encoded).hexdigest()}


def trace_metrics(events, stage):
    def event_stage_name(event):
        value = event.get('stage')
        return STAGE_NAMES.get(value, value) if isinstance(value, int) else value
    selected = [e for e in events if event_stage_name(e) == stage]
    intervals, byte_count = [], 0
    for e in selected:
        start, end = e.get('start_ns'), e.get('end_ns')
        if not isinstance(start, int) or not isinstance(end, int) or end < start:
            raise ValueError('Malformed restore diagnostic interval')
        if not isinstance(e.get('bytes'), int) or e['bytes'] < 0:
            raise ValueError('Malformed restore diagnostic byte count')
        intervals.append((start, end))
        byte_count += e['bytes']
    intervals.sort()
    merged, gaps = [], []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            if merged:
                gaps.append(start - merged[-1][1])
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    union_ns = sum(end - start for start, end in merged)
    work_ns = sum(end - start for start, end in intervals)
    span_ns = (max((end for _, end in intervals), default=0) -
               min((start for start, _ in intervals), default=0)) if intervals else 0
    return {'event_count': len(selected), 'bytes': byte_count,
            'interval_union_ms': union_ns / 1e6, 'interval_work_ms': work_ns / 1e6,
            'span_ms': span_ns / 1e6, 'gap_count': len(gaps),
            'gap_total_ms': sum(gaps) / 1e6, 'gap_max_ms': max(gaps, default=0) / 1e6,
            'average_inflight': work_ns / span_ns if span_ns else None}


def summarize_trace(path):
    trace = json.loads(path.read_bytes())
    if trace.get('schema') != 1 or trace.get('clock_epoch') != 'steady_clock_ns':
        raise ValueError('Unexpected restore trace schema or clock')
    events = trace.get('events')
    event_limit = trace.get('event_limit')
    if not isinstance(event_limit, int) or not 1 <= event_limit <= 16384:
        raise ValueError('Restore trace declares an invalid event limit')
    if (not isinstance(events, list) or len(events) > event_limit or
            trace.get('events_recorded') != len(events) or trace.get('events_dropped') != 0):
        raise ValueError('Restore trace is truncated, count-mismatched, or exceeds its event cap')
    modes = trace.get('modes')
    if not isinstance(modes, dict):
        controls = trace.get('controls')
        if not isinstance(controls, dict):
            raise ValueError('Restore trace lacks mode/control accounting')
        modes = controls
    event_modes = {e.get('mode') for e in trace.get('events', [])}
    output = {}
    for mode in ('raw_read', 'hash_only', 'full_restore'):
        meta = modes.get(mode, {})
        if not isinstance(meta, dict):
            meta = {}
        mode_events = [e for e in trace.get('events', []) if e.get('mode') == mode]
        metrics = meta.get('metrics')
        if metrics is None and mode == 'full_restore':
            metrics = trace.get('full_restore_metrics')
        output[mode] = {'ran': meta.get('ran') is True or bool(mode_events), 'metrics': metrics,
                        'event_count': len(mode_events),
                        'stages': {name: trace_metrics(mode_events, name)
                                   for name in STAGE_NAMES.values()
                                   if any((STAGE_NAMES.get(e.get('stage'), e.get('stage'))
                                           if isinstance(e.get('stage'), int) else e.get('stage')) == name
                                          for e in mode_events)}}
        if not output[mode]['ran'] or not mode_events:
            raise ValueError('Trace is missing a completed ' + mode + ' diagnostic')
    snap = trace.get('snapshot')
    if not isinstance(snap, dict):
        raise ValueError('Restore trace has no snapshot identity')
    descriptor = snap.get('descriptor')
    if isinstance(descriptor, str):
        try:
            descriptor = json.loads(descriptor)
        except json.JSONDecodeError:
            descriptor = None
    if not isinstance(descriptor, dict):
        descriptor = {}
    normalized_snapshot = dict(snap)
    for key in ('format_version', 'integrity_algorithm', 'alignment_bytes',
                'logical_bytes', 'physical_bytes', 'chunk_bytes', 'leaf_count', 'root'):
        if key not in normalized_snapshot and key in descriptor:
            normalized_snapshot[key] = descriptor[key]
    if not normalized_snapshot.get('root') and not normalized_snapshot.get('descriptor'):
        raise ValueError('Restore trace has no snapshot descriptor/root')
    return {'trace_file': path.name, 'trace_sha256': file_sha(path), 'capture_id': trace.get('capture_id'),
            'task_id': trace.get('task_id'), 'model_id': trace.get('model_id'),
            'cache_kind': trace.get('cache_kind'), 'snapshot': normalized_snapshot,
            'modes': output}


def stop_owned(child, created, guard):
    if child is not None:
        try:
            parent = __import__('psutil').Process(child.pid)
            if abs(parent.create_time() - created) < .01:
                descendants = [(p, p.create_time()) for p in parent.children(recursive=True)]
                for process, born in reversed(descendants):
                    try:
                        if abs(process.create_time() - born) < .01:
                            process.terminate()
                    except Exception:
                        pass
                if child.poll() is None:
                    child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    if abs(parent.create_time() - created) < .01:
                        child.kill()
                    child.wait(timeout=10)
        except Exception:
            pass
    if guard is not None:
        guard.close()


def prepare(args):
    run = regular(args.existing_run, True)
    if run.drive.upper() != 'D:' or run.name != 'off' or run.parent.name != 'run-20261211T012710Z':
        raise ValueError('Only the reviewed saved Qwen4 READY run is accepted as the seed source')
    source_ready = regular(run.parent.parent / 'ready.request.private.json')
    catalog_path = regular(args.preset_catalog)
    model_entry = next(x for x in trusted.load(catalog_path)['models'] if x['model_id'] == trusted.MODEL)
    expected = {'c': '500000', 'n-gpu-layers': '99', 'np': '1', 'b': '512', 'ub': '64',
                'threads': '8', 'threads-batch': '8', 'cache-type-k': 'q8_0', 'cache-type-v': 'q8_0',
                'lazy-mode': 'on', 'load-mode': 'dio', 'n-predict': '32768'}
    if any(model_entry['ini'].get(k) != v for k, v in expected.items()):
        raise ValueError('Qwen4 catalog preset differs from c500k/ngl99/q8_0 expectations')
    payload = trusted.load(source_ready)
    request_sha = hashlib.sha256(compact(payload).encode('utf-8')).hexdigest()
    if payload.get('model') != trusted.MODEL or len(payload.get('tools', [])) != 134:
        raise ValueError('Saved READY payload must target Qwen4 and advertise all 134 tools')
    if len({t['function']['name'] for t in payload['tools']}) != 134:
        raise ValueError('Saved READY payload has duplicate tool names')
    if (not payload.get('messages') or payload['messages'][0].get('role') != 'system' or
            payload['messages'][-1] != {'role': 'user', 'content': 'Reply with READY only.'}):
        raise ValueError('Saved exact READY request does not match expected setup/turn')
    for key, value in model_entry['request'].items():
        if payload.get(key) != value:
            raise ValueError('READY request setting differs from catalog: ' + key)
    args.server = regular(args.server)
    args.runtime_bin = regular(args.runtime_bin, True)
    args.runtime_env = regular(args.runtime_env)
    model_file = regular(args.model_root / trusted.MODEL)
    if not regular(args.runtime_bin / 'amdhip64_7.dll'):
        raise ValueError('Expected matching ROCm runtime DLL is absent')
    profile_candidates = [p for p in (run / 'archive').glob('.llama-storage-v2-*.profile') if p.is_file()]
    if len(profile_candidates) != 1 or profile_candidates[0].stat().st_size > 4096:
        raise ValueError('Expected exactly one bounded saved D: volume profile')
    output = Path(args.output_dir).absolute()
    prior_result = None
    if args.resume_seed:
        output = regular(output, True)
        if output.drive.upper() != 'D:':
            raise ValueError('Resume seed output must stay on D:')
        receipt_path = regular(output / 'prepare.private.json')
        failed_path = regular(output / 'restore-stage-result.private.json')
        receipt = json.loads(receipt_path.read_bytes())
        prior_result = json.loads(failed_path.read_bytes())
        if receipt.get('current_server_sha256') != file_sha(args.server):
            raise ValueError('Resume server hash differs from the successful seed binary')
        if receipt.get('runtime_env_sha256') != file_sha(args.runtime_env):
            raise ValueError('Resume runtime environment differs from the successful seed')
        if receipt.get('ready_request_sha256') != request_sha or prior_result.get('request_sha256') != request_sha:
            raise ValueError('Resume READY request fingerprint differs from the seed')
        seed = prior_result.get('seed') or {}
        seed_request = seed.get('request') or {}
        if (seed_request.get('http_status') != 200 or seed_request.get('done') is not True or
                seed_request.get('ready_text_verified') is not True):
            raise ValueError('Resume requires a prior result containing a verified successful READY seed')
        tree = None if args.diagnostics_off else archive_blobs(output / 'archive')
        expected_tree = (seed.get('archive_blob_tree_after_seed') or {}).get('tree_sha256')
        if not expected_tree:
            raise ValueError('Preserved seed receipt lacks its original archive tree identity')
        for name in ('tmp', 'AppData', 'LocalAppData', 'archive', 'llama-cache', 'comgr-cache',
                     'hip-cache', 'prompt-logs', 'processes'):
            regular(output / name, True)
        copied_profile = output / 'archive' / profile_candidates[0].name
        if file_sha(copied_profile) != receipt.get('copied_profile_sha256'):
            raise ValueError('Resume archive profile differs from the seed receipt')
        args.resume_receipt = receipt_path
        args.resume_result = failed_path
        args.resume_record = prior_result
        args.resume_seed_tree = tree
        args.resume_expected_seed_tree_sha256 = expected_tree
    else:
        if output.drive.upper() != 'D:' or output.exists() or not output.parent.is_dir():
            raise ValueError('Choose a fresh D: output directory under an existing D: parent')
        output.mkdir(exist_ok=False)
        for name in ('tmp', 'AppData', 'LocalAppData', 'archive', 'llama-cache', 'comgr-cache',
                     'hip-cache', 'prompt-logs', 'processes'):
            (output / name).mkdir(exist_ok=False)
        copied_profile = output / 'archive' / profile_candidates[0].name
        shutil.copyfile(profile_candidates[0], copied_profile)
        if file_sha(copied_profile) != file_sha(profile_candidates[0]):
            raise ValueError('Saved volume profile copy did not verify')
    args.output_dir = output
    plan = {'preset': model_entry['ini'], 'request_settings': model_entry['request']}
    argv = trusted.argv_for(args, plan, 'off', output)
    env = trusted.execution_environment(args, output)
    env.pop('GGML_STORAGE_PIN_STAGING', None)
    if args.pageable_staging:
        env['GGML_STORAGE_PIN_STAGING'] = '0'
    if args.diagnostics_off:
        env.pop('GGML_SSD_RESTORE_DIAGNOSTICS', None)
        env.pop('GGML_SSD_RESTORE_TRACE_DIR', None)
    else:
        env['GGML_SSD_RESTORE_DIAGNOSTICS'] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    plan_receipt = {
        'schema': 1, 'scope': 'One new-binary READY seed followed by five same-snapshot restore attempts; no model-quality claim.',
        'existing_run_source': str(run), 'ready_request_source': str(source_ready),
        'ready_request_sha256': request_sha, 'model_id': trusted.MODEL,
        'preset': model_entry['ini'], 'request_settings': model_entry['request'], 'tool_count': 134,
        'model_file': {'path': str(model_file), 'bytes': model_file.stat().st_size},
        'current_server_sha256': file_sha(args.server), 'runtime_env_sha256': file_sha(args.runtime_env),
        'runtime_bin': str(args.runtime_bin), 'profile_source_sha256': file_sha(profile_candidates[0]),
        'copied_profile_sha256': file_sha(copied_profile), 'old_target_physical_bytes': OLD_TARGET_BYTES,
        'launch_argv': argv, 'pin_staging': 'pageable_diagnostic' if args.pageable_staging else 'automatic_default',
        'trace_schema': 'disabled' if args.diagnostics_off else 'restore-diagnostics-v1',
        'execute_requested': args.execute,
    }
    if not args.resume_seed:
        dump(output / 'prepare.private.json', plan_receipt)
    return run, source_ready, payload, argv, env, request_sha, prior_result


def launch(args, argv, base_env, ordinal):
    import psutil
    for proc in psutil.process_iter(['name']):
        if (proc.info.get('name') or '').lower() == 'llama-server.exe':
            raise RuntimeError('Another llama-server process exists; nothing was stopped')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', args.port)) == 0:
            raise RuntimeError('Chosen restore port is occupied')
    if psutil.virtual_memory().available < RESERVE + IO_WORKSPACE:
        raise RuntimeError('Memory reserve refused before Qwen4 process launch')
    process_dir = args.output_dir / 'processes' / f'process-{ordinal:02d}'
    process_dir.mkdir(exist_ok=False)
    env = base_env.copy()
    diagnostics_enabled = env.get('GGML_SSD_RESTORE_DIAGNOSTICS') == '1'
    trace_dir = process_dir / 'trace' if diagnostics_enabled else None
    if trace_dir is not None:
        trace_dir.mkdir(exist_ok=False)
        env['GGML_SSD_RESTORE_TRACE_DIR'] = str(trace_dir)
    else:
        env.pop('GGML_SSD_RESTORE_TRACE_DIR', None)
    child = guard = None
    created = None
    with (process_dir / 'server.stdout.log').open('xb') as stdout, (process_dir / 'server.stderr.log').open('xb') as stderr:
        child = subprocess.Popen([str(args.server), *argv], cwd=args.server.parent, env=env,
                                 stdout=stdout, stderr=stderr,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        import psutil
        created = psutil.Process(child.pid).create_time()
        guard = RuntimeGuard(child, process_dir)
        guard.start()
        dump(process_dir / 'process.private.json', {'pid': child.pid, 'created': created,
              'server_sha256': file_sha(args.server), 'trace_dir': str(trace_dir) if trace_dir else None,
              'diagnostics_enabled': diagnostics_enabled,
              'pin_staging': env.get('GGML_STORAGE_PIN_STAGING', 'default')})
        url = f'http://127.0.0.1:{args.port}'
        trusted.wait_ready(child, guard, url, args.ready_timeout)
        modules = trusted.capture_modules(child, args, process_dir / 'loaded-modules.private.json')
        if guard.violation:
            raise RuntimeError('Memory guard stopped Qwen4 during load')
    return {'child': child, 'guard': guard, 'created': created, 'process_dir': process_dir,
            'trace_dir': trace_dir, 'url': url, 'modules': modules,
            'server_path': str(args.server.resolve()).lower()}


def latest_restore(status):
    native = status.get('native_storage')
    if not isinstance(native, dict) or native.get('enabled') is not True:
        raise RuntimeError('SSD storage is not enabled in the live server')
    workspace = native.get('workspace', {})
    if workspace.get('limit_bytes') != IO_WORKSPACE or workspace.get('reserved_bytes', -1) > IO_WORKSPACE:
        raise RuntimeError('Live storage workspace differs from the 192 MiB shared budget')
    restores = [x for x in native.get('recent_transfers', []) if x.get('direction') == 'restore']
    if not restores:
        return None
    row = restores[-1]
    if row.get('succeeded') is not True:
        return None
    return row


def wait_trace(directory, before_names, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        candidates = sorted(p for p in directory.glob('restore-diagnostics-*.json') if p.name not in before_names)
        if candidates:
            if len(candidates) != 1:
                raise RuntimeError('Expected exactly one new diagnostic trace for one restore attempt')
            return candidates[0]
        time.sleep(.1)
    return None


def do_request(args, session, payload, ordinal, cid, phase, erase=True):
    url = session['url']
    _, before_slots = get_json(url + '/slots')
    if len(before_slots) != 1 or before_slots[0].get('id') != 0 or before_slots[0].get('n_ctx') != 500224:
        raise RuntimeError('Live server slot/context no longer matches the chosen Qwen4 preset')
    if erase:
        try:
            erase_slot(url, session['process_dir'], ordinal)
        except urllib.error.HTTPError as exc:
            if exc.code != 501:
                raise
            sample = {'ordinal': ordinal, 'phase': phase, 'process_pid': session['child'].pid,
                      'erase_unsupported': True, 'erase_http_status': exc.code,
                      'restore_confirmed_by_ssd_status': False, 'restore_path': None, 'trace': None}
            dump(session['process_dir'] / f'restore-sample-{ordinal:02d}.private.json', sample)
            return sample
    archive_identity_before = None if args.diagnostics_off else archive_blobs(args.output_dir / 'archive')
    old_trace_names = ({p.name for p in session['trace_dir'].glob('restore-diagnostics-*.json')}
                       if session['trace_dir'] is not None else set())
    request_start_ns = time.perf_counter_ns()
    failure_watch = NativeRestoreFailureWatch(session)
    failure_watch.start()
    try:
        stats = request_ready(url, {'Content-Type': 'application/json',
                                    'X-Llama-Conversation-Id': cid, 'X-Llama-Branch-Id': 'main'},
                              payload, session['process_dir'], ordinal, args.request_timeout)
    finally:
        native_restore_failure = failure_watch.close()
    props_status, props = get_json(url + '/props')
    dump(session['process_dir'] / f'storage-status-{ordinal:02d}.private.json', props)
    _, after_slots = get_json(url + '/slots')
    trace_path = (wait_trace(session['trace_dir'], old_trace_names, args.trace_timeout)
                  if session['trace_dir'] is not None else None)
    restore = latest_restore(props)
    timing = stats.get('server_timings') or {}
    cache_n = timing.get('cache_n')
    cache_source = timing.get('cache_source')
    restored = cache_source == 'ssd' and isinstance(cache_n, int) and cache_n > 0 and restore is not None
    trace = summarize_trace(trace_path) if trace_path else None
    snapshot = trace.get('snapshot') if trace else None
    archive_identity_after = None if args.diagnostics_off else archive_blobs(args.output_dir / 'archive')
    changed = (archive_identity_before['tree_sha256'] != archive_identity_after['tree_sha256']
               if archive_identity_before is not None else None)
    sample = {
        'ordinal': ordinal, 'phase': phase, 'process_pid': session['child'].pid,
        'request_start_perf_counter_ns': request_start_ns,
        'client_to_first_trace_event_ms': None,
        'client_wall_seconds': stats['wall_seconds'], 'request_sha256': stats['request_sha256'],
        'http_status': stats['http_status'], 'done': stats['done'], 'ready_text_verified': stats['ready_text_verified'],
        'tool_delta_count': stats['tool_delta_count'], 'server_timings': timing,
        'native_restore_failure': native_restore_failure,
        'cache_source': cache_source, 'cache_n': cache_n,
        'restore_confirmed_by_ssd_status': restored,
        'restore_path': restore.get('metrics', {}).get('restore_path') if restore else None,
        'restore_kind': restore.get('kind') if restore else None,
        'restore_metrics': restore.get('metrics') if restore else None,
        'operation_ms': restore.get('operation_ms') if restore else None,
        'operation_physical_MB_per_second': restore.get('operation_physical_MB_per_second') if restore else None,
        'trace': trace, 'snapshot_identity': snapshot,
        'archive_blob_tree_before': archive_identity_before,
        'archive_blob_tree_after': archive_identity_after,
        'snapshot_blob_tree_changed_during_restore': changed,
        'slots_after': after_slots,
        'properties_http_status': props_status,
    }
    if trace and trace.get('modes', {}).get('full_restore', {}).get('stages'):
        stages = trace['modes']['full_restore']['stages']
        first = min((e.get('start_ns', 0) for e in json.loads(trace_path.read_bytes()).get('events', [])), default=None)
        if first is not None:
            delta = (first - request_start_ns) / 1e6
            sample['client_to_first_trace_event_ms'] = delta if delta >= 0 else None
        sample['server_cache_slot_ms'] = timing.get('cache_slot_ms')
    dump(session['process_dir'] / f'restore-sample-{ordinal:02d}.private.json', sample)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing-run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--server', type=Path, required=True)
    parser.add_argument('--runtime-bin', type=Path, required=True)
    parser.add_argument('--runtime-env', type=Path, default=trusted.R2_ENV)
    parser.add_argument('--preset-catalog', type=Path, default=ROOT / 'packaging/windows/presets/models.json')
    parser.add_argument('--model-root', type=Path, default=Path(r'D:\models'))
    parser.add_argument('--port', type=int, default=11567)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--control-probe', action='store_true', help='One separated-stage probe after a validated seed; not throughput qualification.')
    parser.add_argument('--ready-timeout', type=int, default=180)
    parser.add_argument('--request-timeout', type=int, default=600)
    parser.add_argument('--trace-timeout', type=int, default=30)
    parser.add_argument('--pageable-staging', action='store_true')
    parser.add_argument('--restart-only', action='store_true', help='Seed once, then use five fresh-process restores without slot erase.')
    parser.add_argument('--resume-seed', action='store_true',
                        help='Resume a preserved incomplete run containing a successful READY seed')
    parser.add_argument('--diagnostics-off', action='store_true',
                        help='Disable stage instrumentation to measure the production retained-reader path')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    control_probe = args.control_probe and args.repeats == 1 and (args.resume_seed or args.restart_only)
    if args.control_probe and not control_probe:
        raise ValueError('--control-probe requires --repeats 1 and either --resume-seed or --restart-only')
    if not control_probe and (args.repeats < 5 or args.repeats > 10):
        raise ValueError('Use five to ten bounded restore repeats')
    if not 1 <= args.ready_timeout <= 300 or not 60 <= args.request_timeout <= 1200:
        raise ValueError('Readiness/request timeout outside conservative bounds')
    if not 1 <= args.trace_timeout <= 120:
        raise ValueError('Trace collection timeout outside bound')
    run, ready_path, payload, argv, env, request_sha, prior_result = prepare(args)
    if not args.execute:
        print(json.dumps({'prepared_only': True, 'model_id': trusted.MODEL, 'tools': 134,
                          'request_sha256': request_sha, 'output_dir': str(args.output_dir),
                          'no_server_launched': True}), flush=True)
        return 0

    output = args.output_dir
    cid = 'restore-stages-' + output.name
    url = f'http://127.0.0.1:{args.port}'
    record = {'schema': 1, 'capture_complete': False,
              'scope': 'New-binary process-cold READY seed, then five exact-READY restores of one unchanged snapshot; OS disk cache not controlled.',
              'old_snapshot_target_physical_bytes': OLD_TARGET_BYTES,
              'seed_process_state': 'new server process and empty new archive; not disk-cold',
              'repeat_process_state': 'same process after slot erase unless automatic restart fallback is needed',
              'diagnostics_enabled': not args.diagnostics_off,
              'trace_control_order': ('stage diagnostics disabled; production retained-reader path' if args.diagnostics_off else
                'raw_read and hash_only run before full_restore in each diagnostic trace; controls may prime file data or metadata, so results are not unprimed or disk-cold.'),
              'same_snapshot_required': True, 'repeat_count_requested': args.repeats,
              'request_sha256': request_sha, 'CID': cid, 'samples': []}
    session = None
    archive_seed_tree = None
    if args.resume_seed:
        record['scope'] = 'Resume the preserved successful READY seed; five fresh-process SSD restores; OS disk cache uncontrolled.'
        record['seed_process_state'] = 'reused successful seed from prior run; no new READY prefill'
        record['repeat_process_state'] = 'fresh server process per restore; slot starts empty; no erase endpoint call'
        record['resumed_from_result'] = str(args.resume_result)
        record['seed'] = prior_result['seed']
        record['new_binary_seed_fingerprint'] = prior_result.get('new_binary_seed_fingerprint')
        archive_seed_tree = args.resume_seed_tree
        record['archive_at_resume'] = archive_seed_tree
        record['seed_archive_tree_sha256'] = args.resume_expected_seed_tree_sha256
        record['archive_changed_since_seed'] = (None if archive_seed_tree is None else
            archive_seed_tree.get('tree_sha256') != args.resume_expected_seed_tree_sha256)
    else:
        archive_seed_tree = archive_blobs(output / 'archive')
        record['archive_before_seed'] = archive_seed_tree
    if control_probe:
        record['scope'] = ('One bounded separated-stage control probe; not an N>=5 throughput qualification.'
                           if not args.diagnostics_off else
                           'One bounded production-no-diagnostics control probe; not an N>=5 throughput qualification.')
        record['not_N5_qualification'] = True
    try:
        trace_snapshot_identity = None
        restart_fallback = bool(args.resume_seed)
        if args.resume_seed:
            record['fallback_reason'] = ('Resume mode measures the production path with diagnostics disabled.'
                                         if args.diagnostics_off else
                                         'Resume mode uses fresh server processes because the slot erase API returned HTTP 501.')
            record['snapshot_generation_variation_policy'] = 'Record each exact trace identity; do not abort if READY causes a later rolling generation to replace the prior one.'
        else:
            session = launch(args, argv, env, 1)
            _, before_slots = get_json(session['url'] + '/slots')
            if len(before_slots) != 1 or before_slots[0].get('n_ctx') != 500224:
                raise RuntimeError('Loaded Qwen4 context differs from the catalog')
            seed_stats = request_ready(session['url'], {'Content-Type': 'application/json',
                'X-Llama-Conversation-Id': cid, 'X-Llama-Branch-Id': 'main'}, payload,
                session['process_dir'], 0, args.request_timeout)
            _, seed_props = get_json(session['url'] + '/props')
            dump(session['process_dir'] / 'seed-storage-status.private.json', seed_props)
            seed_status = latest_restore(seed_props)
            archive_seed_tree = archive_blobs(output / 'archive')
            record['seed'] = {
                'process_state': 'new server process; new archive with copied volume profile only',
                'os_disk_cache_state': 'not controlled; no disk-cold claim',
                'request': seed_stats,
                'storage_save': next((x for x in seed_props.get('native_storage', {}).get('recent_transfers', [])
                                      if x.get('direction') == 'save' and x.get('succeeded') is True), None),
                'archive_blob_tree_after_seed': archive_seed_tree,
            }
            if seed_stats['http_status'] != 200 or not seed_stats['done'] or not seed_stats['ready_text_verified']:
                raise RuntimeError('New-binary READY seed did not complete exactly')
            if not archive_seed_tree['files']:
                raise RuntimeError('Cold READY seed produced no saved archive blob')
            seed_modules = session['modules']
            seed_fingerprint_data = {'server_sha256': file_sha(args.server),
                'module_sha256': sorted((m['name'].lower(), m['sha256']) for m in seed_modules),
                'request_sha256': request_sha, 'preset': record['seed'],
                'archive_blob_tree_sha256': archive_seed_tree['tree_sha256']}
            record['new_binary_seed_fingerprint'] = hashlib.sha256(compact(seed_fingerprint_data).encode()).hexdigest()
            trace_snapshot_identity = None
            restart_fallback = bool(args.restart_only)
            if restart_fallback:
                record['fallback_reason'] = 'Explicit fresh-process restore plan; slot erase unsupported.'
                stop_owned(session['child'], session['created'], session['guard'])
                session = None
            for ordinal in ([] if restart_fallback else range(1, args.repeats + 1)):
                sample = do_request(args, session, payload, ordinal, cid, 'same_process_after_slot_erase')
                is_private = sample.get('restore_path') == 'private_empty_single_pass'
                usable = (sample['restore_confirmed_by_ssd_status'] and is_private and
                          (args.diagnostics_off or sample.get('trace')) and
                          sample.get('http_status') == 200 and sample.get('done') and sample.get('ready_text_verified'))
                if ordinal == 1 and not usable:
                    record['same_process_attempt'] = sample
                    stop_owned(session['child'], session['created'], session['guard'])
                    session = None
                    restart_fallback = True
                    break
                if not usable:
                    raise RuntimeError(f'Restore {ordinal} did not reproduce the same private SSD snapshot')
                snapshot = sample.get('snapshot_identity') or {}
                current_identity = (snapshot.get('file'), snapshot.get('root'),
                                    snapshot.get('logical_bytes'), snapshot.get('physical_bytes'))
                if trace_snapshot_identity is None:
                    trace_snapshot_identity = current_identity
                elif current_identity != trace_snapshot_identity:
                    raise RuntimeError('Restore diagnostic snapshot identity changed between repetitions')
                record['samples'].append(sample)
        if restart_fallback:
            if not args.resume_seed and not args.restart_only:
                record['fallback_reason'] = 'Slot erase did not yield private_empty_single_pass or a confirmed SSD restore; process restart path used.'
            existing_ordinals = [int(p.name.removeprefix('process-')) for p in
                                 (output / 'processes').glob('process-*') if p.name.removeprefix('process-').isdigit()]
            next_process_ordinal = max([99, *existing_ordinals]) + 1
            record['fallback_process_ordinals'] = list(range(next_process_ordinal,
                                                               next_process_ordinal + args.repeats))
            record['fallback_snapshot_identities'] = []
            for ordinal in range(1, args.repeats + 1):
                process_ordinal = next_process_ordinal + ordinal - 1
                session = launch(args, argv, env, process_ordinal)
                if not args.diagnostics_off:
                    before = archive_blobs(output / 'archive')
                    record.setdefault('fallback_archive_tree_before_each_restore', []).append(before)
                phase = ('server_restarted_production_no_diagnostics' if args.diagnostics_off
                         else 'server_restarted_process_cold')
                sample = do_request(args, session, payload, ordinal, cid, phase, erase=False)
                if (not sample['restore_confirmed_by_ssd_status'] or
                        (not args.diagnostics_off and not sample.get('trace')) or
                        sample.get('restore_path') != 'private_empty_single_pass' or
                        sample.get('http_status') != 200 or not sample.get('done') or
                        not sample.get('ready_text_verified')):
                    raise RuntimeError(f'Restarted process did not restore the unchanged SSD snapshot on repeat {ordinal}')
                snapshot = sample.get('snapshot_identity') or {}
                metrics = sample.get('restore_metrics') or {}
                identity = ((snapshot.get('file'), snapshot.get('root'),
                             snapshot.get('logical_bytes'), snapshot.get('physical_bytes')) if snapshot else
                            (sample.get('restore_kind'), metrics.get('logical_bytes'), metrics.get('physical_bytes')))
                if trace_snapshot_identity is None:
                    trace_snapshot_identity = identity
                record['fallback_snapshot_identities'].append(identity)
                record['samples'].append(sample)
                stop_owned(session['child'], session['created'], session['guard'])
                session = None
        physical_sizes = [((s.get('snapshot_identity') or {}).get('physical_bytes')
                           if s.get('snapshot_identity') else
                           (s.get('restore_metrics') or {}).get('physical_bytes'))
                          for s in record['samples']]
        record['actual_snapshot_physical_bytes'] = physical_sizes
        record['snapshot_matches_769MB_prior_target'] = bool(physical_sizes) and all(x == OLD_TARGET_BYTES for x in physical_sizes)
        record['snapshot_trace_identity'] = trace_snapshot_identity
        if record.get('fallback_snapshot_identities'):
            record['fallback_snapshot_identity_stable'] = len(set(
                tuple(x) for x in record['fallback_snapshot_identities'])) == 1
        record['capture_complete'] = (len(record['samples']) == args.repeats and all(
            s['restore_confirmed_by_ssd_status'] and (args.diagnostics_off or s.get('trace')) and
            s.get('restore_path') == 'private_empty_single_pass' and s.get('http_status') == 200 and
            s.get('done') and s.get('ready_text_verified') for s in record['samples']))
    except Exception as exc:
        record['error_type'] = type(exc).__name__
        record['error'] = str(exc)
    finally:
        if session is not None:
            stop_owned(session['child'], session['created'], session['guard'])
        record['completed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        result_name = ('restore-stage-resume-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) +
                       '-' + str(os.getpid()) + '.private.json'
                       if args.resume_seed else 'restore-stage-result.private.json')
        dump(output / result_name, record)
    print(json.dumps({'capture_complete': record['capture_complete'], 'samples': len(record['samples']),
                      'fallback': bool(record.get('fallback_reason')),
                      'result': str(output / result_name)}), flush=True)
    return 0 if record['capture_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
