"""Guarded native CPU memory-state measurements; never a model/GPU claim.

Default prepares a pinned plan. Only --execute starts the reviewed worker.
"""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

import psutil
from qwen4_spec_support import RuntimeGuard, dump

ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = (
    'tests/rdna2/storage-native-state-throughput.cpp',
    'src/llama-io-storage.h', 'src/llama-storage-stream.cpp',
    'src/llama-storage-stream.h', 'src/llama-storage-integrity.cpp',
    'src/llama-storage.cpp', 'src/llama-kv-cache.cpp',
    'src/llama-kv-cells.h', 'src/llama-memory-restore.h',
    'src/llama-memory-export.h', 'src/llama-storage-workspace.h',
)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def checked(path, directory=False):
    path = path.absolute()
    if path.drive.upper() != 'D:':
        raise ValueError('Worker data and inputs must remain on D:')
    for entry in [*reversed(path.parents), path]:
        info = entry.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Reparse/link path refused')
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError('Required regular input is missing')
    return path.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--binary-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--profile-root', required=True, type=Path)
    parser.add_argument('--seed', required=True, type=Path)
    parser.add_argument('--seed-sha256', required=True)
    parser.add_argument('--cells', choices=('16384', '163840', '491520', 'all'), default='all')
    parser.add_argument('--chunk-bytes', type=int,
                        help='Diagnostic integrity chunk override; default worker value stays 8 MiB')
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--keep-last', action='store_true')
    parser.add_argument('--reserve-extents', action='store_true',
                        help='Diagnostic exact known file allocation inside the worker timer')
    parser.add_argument('--reuse-ring-buffers', action='store_true',
                        help='Opt-in continuously budgeted idle ring reuse; worker clocks unchanged')
    parser.add_argument('--presize-file', action='store_true',
                        help='Diagnostic exact known EOF inside worker timer; never sets VDL')
    parser.add_argument('--sparse-presize', action='store_true',
                        help='Diagnostic fresh sparse control plus exact EOF; every byte still written')
    parser.add_argument('--warm-restore', action='store_true')
    args = parser.parse_args()
    binary = checked(args.binary)
    profile_root = checked(args.profile_root, True)
    seed = checked(args.seed)
    if binary.name != 'storage-native-state-throughput.exe' or digest(binary) != args.binary_sha256:
        raise ValueError('Reviewed native worker identity differs')
    if seed.stat().st_size > 1024 * 1024 or digest(seed) != args.seed_sha256:
        raise ValueError('Shared seed identity/bound differs')
    if not 1 <= args.timeout <= 600:
        raise ValueError('Bounded worker deadline required')
    if args.chunk_bytes is not None and not (
            64 * 1024 <= args.chunk_bytes <= 64 * 1024 * 1024
            and args.chunk_bytes & (args.chunk_bytes - 1) == 0):
        raise ValueError('Integrity chunk must be a power of two from 64 KiB through 64 MiB')
    output = args.output.absolute()
    checked(output.parent, True)
    if output.drive.upper() != 'D:' or output.exists():
        raise ValueError('Fresh D: output required')
    output.mkdir(exist_ok=False)
    (output / 'tmp').mkdir()
    command = [str(binary), '--execute', str(output / 'fixture'),
               str(profile_root), str(seed), args.seed_sha256, args.cells]
    if args.chunk_bytes is not None:
        command.extend(('--chunk-bytes', str(args.chunk_bytes)))
    if args.keep_last:
        command.append('--keep-last')
    if args.reserve_extents:
        command.append('--reserve-extents')
    if args.reuse_ring_buffers:
        command.append('--reuse-ring-buffers')
    if args.presize_file:
        command.append('--presize-file')
    if args.warm_restore:
        command.append('--warm-restore')
    if args.sparse_presize:
        command.append('--sparse-presize')
    plan = {
        'scope': 'Native CPU KV-memory serializer/parser/commit; geometry-only object, '
                 'not model inference, context C API, GPU or complete95% acceptance',
        'argv': command, 'binary_sha256': args.binary_sha256,
        'seed_sha256': args.seed_sha256,
        'source_sha256_at_launch': {name: digest(ROOT / name) for name in SOURCE_FILES},
        'source_provenance_note': 'Launch-time source only; a separately pinned compile receipt '
                                  'is required to bind source to this executable.',
        'runner_sha256': digest(Path(__file__)),
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'execute_requested': args.execute,
        'diagnostic_chunk_bytes': args.chunk_bytes,
        'diagnostic_reuse_ring_buffers_requested': args.reuse_ring_buffers,
        'diagnostic_presize_file_requested': args.presize_file,
        'diagnostic_sparse_presize_requested': args.sparse_presize,
        'ring_reuse_scope': 'Opt-in bounded idle cache; first allocation inside first worker '
                            'operation; continuously shared192MiB-charged; no outside-clock purge '
                            'or timer changes; actual reuse must be established by worker metrics.',
    }
    dump(output / 'launch.private.json', plan)
    if not args.execute:
        print('PREPARED_ONLY: no worker or model allocation started')
        return 0
    busy = {'llama-server.exe', 'diskspd.exe', 'ninja.exe', 'clang++.exe',
            'storage-native-state-throughput.exe', 'bench-storage-raw-matched.exe'}
    if any((p.info['name'] or '').lower() in busy for p in psutil.process_iter(['name'])):
        raise RuntimeError('Another build/model/disk worker exists; none was stopped')
    if digest(binary) != args.binary_sha256:
        raise ValueError('Worker changed after preparation')
    env = {key: os.environ[key] for key in ('SystemRoot', 'WINDIR', 'SystemDrive', 'ComSpec',
            'PATHEXT', 'PROCESSOR_ARCHITECTURE', 'NUMBER_OF_PROCESSORS') if key in os.environ}
    env.update(PATH=str(binary.parent) + ';' + os.environ['SystemRoot'] + '\\System32;' + os.environ['SystemRoot'],
               TEMP=str(output / 'tmp'), TMP=str(output / 'tmp'), PYTHONDONTWRITEBYTECODE='1')
    child = None
    guard = None
    code = None
    error = None
    started = time.perf_counter()
    try:
        with (output / 'stdout.log').open('xb') as stdout, (output / 'stderr.log').open('xb') as stderr:
            child = subprocess.Popen(command, cwd=binary.parent, env=env, stdout=stdout, stderr=stderr,
                                     creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            guard = RuntimeGuard(child, output)
            guard.start()
            dump(output / 'owned-process.private.json', {'pid': child.pid,
                 'created': psutil.Process(child.pid).create_time(), 'executable': str(binary)})
            code = child.wait(timeout=args.timeout)
    except Exception as failure:
        error = repr(failure)
    finally:
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        if guard:
            guard.close()
        result = {'exit_code': code, 'error': error, 'guard_violation': guard.violation if guard else None,
                  'wall_seconds': time.perf_counter() - started,
                  'passed': code == 0 and error is None and guard is not None and guard.violation is None}
        dump(output / 'completion.private.json', result)
    print(str(output) + ': ' + ('PASS' if result['passed'] else 'FAIL; see retained receipts'))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
