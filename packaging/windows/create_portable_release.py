# SPDX-License-Identifier: MIT
"""Package tested artifacts without rebuilding, running models, or changing settings."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import zipfile
from tool_worker_contract import TOOL_RESOURCES, validate_worker_image
from release_webui import webui_files, webui_identity, verify_webui_copy
from openmp_contract import openmp_build_identity, LICENSE_PATH, LICENSE_SHA256

# single version source shared with validate_portable_release.py
VERSION = json.loads((Path(__file__).resolve().parent / 'version.json').read_text(encoding='utf-8'))
PACKAGE = VERSION['package']
NATIVE = ('llama-server.exe', 'llama-tool-worker.exe', 'rdna2-media-worker.exe', 'rdna2-audio-worker.exe', 'audiocpp.dll', 'llama-server-impl.dll',
          'llama-cli.exe', 'llama-cli-impl.dll', 'llama-common.dll', 'llama.dll', 'mtmd.dll', 'ggml.dll',
          'ggml-base.dll', 'ggml-cpu.dll', 'ggml-hip.dll')
DYNAMIC = ('amd_comgr.dll', 'hiprtc0717.dll', 'hiprtc-builtins0717.dll')
SYSTEM = set(('kernel32 user32 gdi32 advapi32 shell32 shlwapi ole32 oleaut32 ntdll ws2_32 '
              'bcrypt crypt32 setupapi psapi version winmm comdlg32 rpcrt4 secur32 dbghelp d3d11 dxgi winhttp userenv').split())
VC = {'msvcp140.dll', 'msvcp140_codecvt_ids.dll', 'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll', 'libomp140.x86_64.dll'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))


def validate_baseline(receipt):
    required = ('source_commit', 'embedded_build_identifier', 'embedded_build_commit',
                'embedded_build_dirty', 'embedded_build_number', 'native_version', 'artifacts')
    missing = [name for name in required if name not in receipt]
    if missing:
        raise ValueError('Final build receipt is missing: ' + ', '.join(missing))
    for name in ('source_commit', 'embedded_build_commit'):
        if not isinstance(receipt[name], str) or not re.fullmatch('[a-fA-F0-9]{40}', receipt[name]):
            raise ValueError('Invalid ' + name + ' in final build receipt')
    if not isinstance(receipt['embedded_build_identifier'], str) or not receipt['embedded_build_identifier'].strip():
        raise ValueError('Invalid embedded_build_identifier in final build receipt')
    if not isinstance(receipt['embedded_build_dirty'], bool):
        raise ValueError('Invalid embedded_build_dirty in final build receipt')
    if not isinstance(receipt['embedded_build_number'], int) or receipt['embedded_build_number'] < 0:
        raise ValueError('Invalid embedded_build_number in final build receipt')
    if not isinstance(receipt['native_version'], str) or not receipt['native_version'].strip():
        raise ValueError('Invalid native_version in final build receipt')
    artifacts = receipt['artifacts']
    if not isinstance(artifacts, list) or len(artifacts) != len(NATIVE):
        raise ValueError('Final build receipt must enumerate the complete native artifact set, including the isolated tool worker')
    by_name = {}
    for row in artifacts:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str):
            raise ValueError('Malformed native artifact row in final build receipt')
        name = row['name']
        if name in by_name or not isinstance(row.get('bytes'), int) or row['bytes'] <= 0:
            raise ValueError('Invalid or duplicate native artifact: ' + name)
        if not re.fullmatch('[a-fA-F0-9]{64}', str(row.get('sha256', ''))):
            raise ValueError('Invalid SHA-256 for native artifact: ' + name)
        by_name[name] = row
    if set(by_name) != set(NATIVE):
        missing_names = sorted(set(NATIVE) - set(by_name))
        extra_names = sorted(set(by_name) - set(NATIVE))
        raise ValueError(f'Native artifact receipt mismatch; missing={missing_names}, extra={extra_names}')
    return by_name


def validate_owner_accepted_gate(gate):
    authorization = gate.get('owner_authorization')
    date = gate.get('owner_authorization_date')
    scope = gate.get('scope')
    limitations = gate.get('limitations')
    if not isinstance(authorization, str) or not authorization.strip():
        raise ValueError('owner_accepted gate requires owner_authorization text')
    if not isinstance(date, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', date):
        raise ValueError('owner_accepted gate requires owner_authorization_date (YYYY-MM-DD)')
    try:
        datetime.date.fromisoformat(date)
    except ValueError as exc:
        raise ValueError('Invalid owner_authorization_date') from exc
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError('owner_accepted gate requires an explicit scope')
    if (not isinstance(limitations, list) or not limitations or
            any(not isinstance(item, str) or not item.strip() for item in limitations)):
        raise ValueError('owner_accepted gate requires non-empty limitations')
    if gate.get('strict_storage_gate_passed') is not False:
        raise ValueError('owner_accepted gate must explicitly retain strict_storage_gate_passed=false')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'sdk', 'notice-package', 'baseline-manifest', 'output', 'source-commit'):
        ap.add_argument('--' + name, required=True)
    ap.add_argument('--release', default=VERSION['release'])
    ap.add_argument('--gate-receipt')
    ap.add_argument('--media-worker-build', default='',
                    help='Build directory containing rdna2-media-worker.exe (default: sibling worker-hip)')
    ap.add_argument('--audio-worker-build', default='',
                    help='Build directory containing rdna2-audio-worker.exe/audiocpp.dll/espeak-ng data (default: sibling audio-worker-hip)')
    a = ap.parse_args()
    if a.release != VERSION['release'] or not re.fullmatch('[a-fA-F0-9]{40}', a.source_commit):
        raise ValueError('Unexpected release ID or packaging commit')
    repo = Path(__file__).resolve().parents[2]
    packaging = repo / 'packaging/windows'
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()
    if head.lower() != a.source_commit.lower():
        raise ValueError('Packaging source commit must match the checked-out HEAD')
    packaging_dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=normal', '--',
        'packaging/windows', 'docs/install.md', 'docs/release.md',
        VERSION['notes'], '.github/workflows/portable-windows-release.yml'],
        cwd=repo, check=True, capture_output=True, text=True).stdout.strip())
    build, sdk, notices = (Path(p).resolve(strict=True) for p in (a.build, a.sdk, a.notice_package))
    bindir = build / 'bin'
    media_build = (Path(a.media_worker_build).resolve() if a.media_worker_build
                   else build.resolve().parent / 'worker-hip')
    audio_build = (Path(a.audio_worker_build).resolve() if a.audio_worker_build
                   else build.resolve().parent / 'audio-worker-hip')

    def native_source(name):
        if name == 'rdna2-media-worker.exe':
            return media_build / name
        if name in ('rdna2-audio-worker.exe', 'audiocpp.dll'):
            return audio_build / name
        return bindir / name

    readobj = sdk / 'lib/llvm/bin/llvm-readobj.exe'
    if not readobj.is_file() or not (sdk / 'bin/amdhip64_7.dll').is_file():
        raise ValueError('Expected matching TheRock 10.2 SDK and inspection tool')
    if not (sdk / '.info/version').read_text().strip().startswith('10.2.'):
        raise ValueError('Only the matching ROCm 10.2 runtime can be packaged')
    baseline_path = Path(a.baseline_manifest).resolve(strict=True)
    baseline_bytes = baseline_path.read_bytes()
    baseline = json.loads(baseline_bytes.decode('utf-8-sig'))
    baseline_artifacts = validate_baseline(baseline)
    ancestor = subprocess.run(['git', 'merge-base', '--is-ancestor', baseline['source_commit'].lower(), a.source_commit.lower()],
                              cwd=repo, capture_output=True, text=True)
    if ancestor.returncode != 0:
        raise ValueError('Final build source commit must be an ancestor of the packaging commit')
    for name, row in baseline_artifacts.items():
        p = native_source(name)
        if not p.is_file() or p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            raise ValueError('Final tested baseline differs: ' + name)
    validate_worker_image((bindir / 'llama-tool-worker.exe').read_bytes())
    # GGML_OPENMP=OFF builds (the v0.2.5.2+ default) ship no libomp.dll and no
    # LLVM OpenMP license files; only require the OpenMP contract when the
    # build actually contains the pinned LLVM OpenMP runtime.
    ggml_openmp = (bindir / 'libomp.dll').is_file()
    openmp_identity = openmp_build_identity(build) if ggml_openmp else None
    if ggml_openmp and openmp_identity['runtime_sha256'] != baseline_artifacts['libomp.dll']['sha256'].lower():
        raise ValueError('LLVM OpenMP runtime differs from final native build receipt')
    for source_rel, _, allowed_shas in TOOL_RESOURCES:
        if sha(repo / source_rel) not in allowed_shas:
            raise ValueError('Trusted tool compilation resource changed: ' + source_rel)
    out = Path(a.output).resolve()
    if out.drive.upper() != 'D:':
        raise ValueError('Task-controlled release output must be on D:')
    dest, archive = out / PACKAGE, out / (PACKAGE + '.zip')
    if dest.exists() or archive.exists():
        raise ValueError('Choose fresh output; existing files are never replaced')
    dest.mkdir(parents=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(out)

    def copy(source, rel):
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise ValueError('Missing regular release input: ' + str(source))
        target = dest / rel
        if target.exists():
            if sha(target) != sha(source):
                raise ValueError('Conflicting release input: ' + str(rel))
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def tree(source, rel):
        for p in sorted(Path(source).rglob('*')):
            if p.is_symlink():
                raise ValueError('Symlink input refused: ' + str(p))
            if p.is_file():
                copy(p, Path(rel) / p.relative_to(source))

    deps, prerequisites, seen = [], set(), set()
    queue = [(native_source(n), 'tested-build') for n in NATIVE]
    queue += [(sdk / 'bin' / n, 'TheRock-10.2-dynamic') for n in DYNAMIC]
    while queue:
        source, origin = queue.pop(0)
        key = source.name.lower()
        if key in seen:
            continue
        seen.add(key)
        copy(source, 'bin/' + source.name)
        r = subprocess.run([str(readobj), '--coff-imports', str(source)],
                           check=True, capture_output=True, text=True, timeout=30)
        imports = re.findall(r'^  Name: (\S+)', r.stdout, re.M)
        if not imports:
            raise ValueError('PE inspection yielded no imports: ' + source.name)
        deps.append({'path': 'bin/' + source.name, 'origin': origin,
                     'source_sha256': sha(source), 'imports': imports})
        for name in imports:
            lower = name.lower()
            if lower.removesuffix('.dll') in SYSTEM or lower in VC or lower.startswith(('api-ms-win-', 'ext-ms-win-')):
                prerequisites.add(name)
            elif (bindir / name).is_file():
                queue.append((bindir / name, 'tested-build'))
            elif (media_build / name).is_file():
                queue.append((media_build / name, 'tested-build'))
            elif (audio_build / name).is_file():
                queue.append((audio_build / name, 'tested-build'))
            elif (sdk / 'bin' / name).is_file():
                queue.append((sdk / 'bin' / name, 'TheRock-10.2-import'))
            else:
                matches = list((sdk / 'lib/rocm_sysdeps').rglob(name))
                if len(matches) != 1:
                    raise ValueError('Unresolved/ambiguous non-system import: ' + name)
                queue.append((matches[0], 'TheRock-10.2-import'))
    # The pinned TheRock SDK has no .kpack directory; when it is absent this
    # runtime uses rocBLAS's Tensile .dat/.hsaco data only.
    if (sdk / '.kpack').is_dir():
        packs = sorted((sdk / '.kpack').glob('*_gfx1030.kpack'))
        if not any(p.name == 'blas_lib_gfx1030.kpack' for p in packs):
            raise ValueError('Matching gfx1030 packs missing')
        for p in packs:
            copy(p, '.kpack/' + p.name)
    data = [p for p in (sdk / 'bin/rocblas/library').iterdir()
            if p.is_file() and ('gfx1030' in p.name or 'gfx' not in p.name)]
    if not any(p.name == 'TensileLibrary_lazy_gfx1030.dat' for p in data):
        raise ValueError('Matching rocBLAS gfx1030 solution data missing')
    for p in data:
        copy(p, 'bin/rocblas/library/' + p.name)
    for p in (sdk / 'bin').glob('lgbm*'):
        if p.is_file() and p.suffix.lower() in ('.json', '.txt', '.model'):
            copy(p, 'bin/' + p.name)
    for rel in ('.info/version', 'share/hip/version', 'share/therock/dist_info.json'):
        copy(sdk / rel, 'runtime-info/' + rel.replace('/', '-'))
    for n in ('README-FIRST.txt', 'RDNA2.Cache.ps1', 'RDNA2.Job.cs', 'RDNA2.Launcher.ps1',
              'RDNA2.Gui.ps1', 'RDNA2.Hud.ps1', 'RDNA2.ico', 'RDNA2.Router.ps1',
              'Setup-Msty.cmd', 'Start-RDNA2.cmd', 'Start-RDNA2.ps1', 'Start-RDNA2-Gui.cmd',
              'Start-RDNA2-Gui.vbs', 'Create-Shortcuts.ps1', 'Start-RDNA2-Router.cmd',
              'Start-RDNA2-Router.ps1', 'refresh-policy.py', 'LICENSE-LAUNCHER.txt'):
        copy(packaging / n, n)
    tree(packaging / 'config', 'config')
    ui_files = webui_files(repo)
    for source, target in ui_files:
        copy(source, target)
    ui_identity = webui_identity(ui_files)
    verify_webui_copy(dest, ui_identity)
    dump(dest / 'ui-build-identity.json', {'schema': 1, 'files': ui_identity})
    tool_resources = []
    for source_rel, rel, allowed_shas in TOOL_RESOURCES:
        copy(repo / source_rel, rel)
        tool_resources.append({'source': source_rel, 'path': rel, 'sha256': sha(dest / rel),
                               'bytes': (dest / rel).stat().st_size,
                               'version': 'nlohmann-json-3.12.0-with-repository-patches'})
    # Package-only correction authorized for the tested current graph behavior.
    # Never modify an installed launcher's configuration or a saved preset.
    environment_file = dest / 'config/runtime-env.json'
    environment = json.loads(environment_file.read_text(encoding='utf-8-sig'))
    removed = {}
    if 'GGML_CUDA_DISABLE_GRAPHS' in environment['environment']:
        removed['GGML_CUDA_DISABLE_GRAPHS'] = environment['environment'].pop('GGML_CUDA_DISABLE_GRAPHS')
    dump(environment_file, environment)
    copy(packaging / 'presets/models.json', 'presets/models.json')
    catalog = json.loads((dest / 'presets/models.json').read_bytes())
    catalog_count = len(catalog['models'])
    # 36 is the shipped catalog: the two 750K-context presets were deleted by
    # owner instruction (MANIFEST.md).
    if catalog_count != 36 or catalog_count != catalog['model_count']:
        raise ValueError('Expected the release catalog with exactly 36 presets')
    # Include the current browser extension and all operational Msty helpers.
    extension = repo / 'tools/browser-extension'
    for p in sorted(extension.rglob('*')):
        if p.is_file() and p.suffix.lower() in ('.js', '.json', '.html', '.css', '.png', '.svg', '.md'):
            copy(p, Path('browser-extension') / p.relative_to(extension))
    for name in ('tool_guard.py', 'requirements.txt'):
        copy(repo / 'scripts/agent-tools' / name, Path('scripts/agent-tools') / name)
    copy(repo / 'scripts/rdna2-media.py', Path('scripts/rdna2-media.py'))
    for p in sorted((repo / 'scripts/msty').iterdir()):
        if p.is_file() and p.suffix in ('.ps1', '.cjs', '.js') and (not p.name.lower().startswith('test') or p.name == 'Test-MstyHooks.cjs'):
            copy(p, Path('scripts/msty') / p.name)
    for n in ('AUTHORS', 'LICENSE'):
        copy(repo / n, n)
    # Static eSpeak-ng data and full GPL corresponding-source/build-script tree
    # for the audio worker (matches the staged audio worker build inputs).
    espeak_data = audio_build / 'espeak-ng-data.bin'
    espeak_tree = audio_build / 'licenses' / 'espeak-ng'
    if not espeak_data.is_file() or not (espeak_tree / 'COPYING').is_file():
        raise ValueError('Static eSpeak-ng data or GPL license/source tree missing from audio worker build')
    copy(espeak_data, 'bin/espeak-ng-data.bin')
    tree(espeak_tree, 'licenses/espeak-ng')
    licenses = json.loads((notices / 'dependency-license-manifest.json').read_text(encoding='utf-8-sig'))['licenses']
    for row in licenses:
        rel = Path(row['notice_file'])
        if (rel.is_absolute() or '..' in rel.parts or
                not (rel.parts[0] == 'licenses' or rel.parts[:3] == ('resources', 'tool-evolution', 'nlohmann'))):
            raise ValueError('Unsafe recovered notice path')
        if sha(notices / rel) != row['sha256']:
            raise ValueError('Recovered notice hash mismatch: ' + str(rel))
        copy(notices / rel, rel)
    for row in licenses:
        for file_key, sha_key in (('corresponding_source', 'corresponding_source_sha256'),
                                  ('data_file', 'data_sha256')):
            if row.get(file_key):
                rel = Path(row[file_key])
                if rel.is_absolute() or '..' in rel.parts:
                    raise ValueError('Unsafe license dependency path: ' + str(rel))
                target = dest / rel
                if not target.is_file() or sha(target) != row.get(sha_key):
                    raise ValueError('License dependency mismatch: ' + str(rel))
    for p in sorted((sdk / 'share/doc').rglob('*')):
        if p.is_file() and ('license' in p.name.lower() or 'copyright' in p.name.lower()):
            rel = Path('licenses/TheRock-10.2') / p.relative_to(sdk / 'share/doc')
            copy(p, rel)
            licenses.append({'component': 'TheRock 10.2 / ' + p.parent.name,
                             'notice_file': rel.as_posix(), 'sha256': sha(p),
                             'provenance': 'Exact notice from matching installed SDK'})
    if ggml_openmp:
        copy(bindir / 'LICENSE-LLVM-OpenMP', LICENSE_PATH)
        licenses.append({'component': 'LLVM OpenMP 22.1.8', 'notice_file': LICENSE_PATH,
                         'sha256': LICENSE_SHA256, 'provenance': 'LLVM llvmorg-22.1.8 openmp/LICENSE.TXT'})
    copy(repo / 'LICENSE', 'licenses/current-runtime-MIT.txt')
    licenses.append({'component': 'Current native runtime', 'notice_file': 'licenses/current-runtime-MIT.txt',
                     'sha256': sha(repo / 'LICENSE'), 'source_commit': baseline['source_commit'].lower()})
    licenses.append({'component': 'Native tool compilation / nlohmann JSON 3.12.0',
                     'notice_file': 'resources/tool-evolution/nlohmann/LICENSE.txt',
                     'sha256': sha(dest / TOOL_RESOURCES[1][1]), 'source_commit': a.source_commit.lower()})
    dump(dest / 'dependency-license-manifest.json', {'licenses': licenses})
    copy(notices / 'THIRD_PARTY_NOTICES.md', 'THIRD_PARTY_NOTICES.md')
    toolchain = json.loads((repo / 'docs/rdna2/windows-release/therock-source-provenance.json').read_text())
    dump(dest / 'toolchain-provenance.json', toolchain)
    dump(dest / 'runtime-dependencies.json', {'schema': 1, 'files': deps, 'target': 'gfx1030',
        'dynamic_rocm_libraries_explicitly_included': list(DYNAMIC),
        'system_or_vc_redist_prerequisites': sorted(prerequisites)})
    gate = {'status': 'pending', 'build_source_commit': baseline['source_commit'].lower(),
            'strict_storage_gate_passed': False,
            'reason': 'Owner release qualification receipt not supplied'}
    if a.gate_receipt:
        gate = json.loads(Path(a.gate_receipt).read_text(encoding='utf-8-sig'))
        if gate.get('build_source_commit', '').lower() != baseline['source_commit'].lower():
            raise ValueError('Gate receipt must match the final build receipt source commit')
        if gate.get('status') == 'owner_accepted':
            validate_owner_accepted_gate(gate)
        elif gate.get('status') == 'passed':
            if gate.get('strict_storage_gate_passed') is not True:
                raise ValueError('A passed release gate must explicitly pass the strict storage gate')
        elif gate.get('status') != 'pending':
            raise ValueError('Gate receipt status must be passed, owner_accepted, or pending')
        if gate.get('status') in ('passed', 'owner_accepted') and packaging_dirty:
            raise ValueError('Accepted release requires committed packaging inputs')
    native = [{'path': d['path'], 'sha256': d['source_sha256'],
               'bytes': (dest / d['path']).stat().st_size, 'origin': d['origin']}
              for d in deps if d['origin'] == 'tested-build']
    dump(dest / 'build-provenance.json', {
        'schema': 2, 'release': a.release, 'release_commit': a.source_commit.lower(),
        'package_source_commit': a.source_commit.lower(), 'package_name': PACKAGE,
        'packaging_source_dirty': packaging_dirty,
        'build_source_commit': baseline['source_commit'].lower(),
        'embedded_build_commit': baseline['embedded_build_commit'].lower(),
        'embedded_build_identifier': baseline['embedded_build_identifier'],
        'embedded_build_dirty': baseline['embedded_build_dirty'],
        'embedded_build_number': baseline['embedded_build_number'],
        'native_version': baseline['native_version'],
        'compiler': 'Clang 24.0.0 for Windows AMD64',
        'build_origin': 'Owner-tested live-rocm102; no rebuild by packager',
        'binary_origin': 'Current Phase 1 baseline, not reused v0.2.1/ROCm 7.2 binaries',
        'upstream_repository': 'https://github.com/ggml-org/llama.cpp',
        'upstream_commit': baseline.get('upstream_commit'),
        'architecture': 'Windows x64 / gfx1030', 'rocm': '10.2.0',
        'rocm_package_version': toolchain.get('rocm_package_version'), 'hip_graphs_compiled': True,
        'hip_graphs_runtime_policy': 'Default enabled, matching owner current-baseline graph-reuse evidence',
        'package_environment_changes': {'removed_overrides': removed},
        'launcher_environment_carried_forward_unchanged': not bool(removed), 'navi21_patch_count_integrated': 14,
        'attributable_decode_speedup_percentage': None,
        'baseline_build_receipt_sha256': hashlib.sha256(baseline_bytes).hexdigest(),
        'baseline_artifacts': [baseline_artifacts[name] for name in NATIVE],
        'tool_evolution_resources': tool_resources, 'ggml_openmp': ggml_openmp,
        **({'llvm_openmp': openmp_identity} if openmp_identity is not None else {}),
        'release_gate': gate, 'rebuilt_runtime_artifacts': native,
        'qualification_scope': 'Packaging checks are not model tests; see owner gate receipt/source reports'})
    rows = []
    for p in sorted(dest.rglob('*')):
        if p.is_file():
            rel = p.relative_to(dest).as_posix()
            if re.search(r'(^|/)(tests?|benchmarks?|historical)/', rel, re.I) or p.suffix.lower() == '.gguf':
                raise ValueError('Forbidden user-package content: ' + rel)
            rows.append({'path': rel, 'bytes': p.stat().st_size, 'sha256': sha(p)})
    dump(dest / 'package-manifest.json', {'schema': 1, 'package': PACKAGE, 'release': a.release,
        'packaging_source_commit': a.source_commit.lower(), 'curated_contents': True,
        'models_or_projectors_included': False, 'preset_catalog_model_count': catalog_count,
        'file_count_excluding_package_manifest': len(rows), 'files': rows})
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(dest).as_posix())
    digest = sha(archive)
    archive.with_name(archive.name + '.sha256').write_bytes((digest + '  ' + archive.name + '\n').encode('ascii'))
    print(json.dumps({'package_directory': str(dest), 'zip': str(archive), 'sha256': digest,
                      'release_gate': gate['status'], 'files': len(rows) + 1, 'native_build_files': len(native)}))


if __name__ == '__main__':
    main()
