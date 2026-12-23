# SPDX-License-Identifier: MIT
"""Prepare a clean, unpublished package from verified immutable release inputs."""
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

from release_document_links import rewrite_document_links, validate_document_links
from release_webui import webui_files, webui_identity, verify_webui_copy

REPO = Path(__file__).resolve().parents[2]
PACKAGING = REPO / 'packaging/windows'
VERSION = json.loads((PACKAGING / 'version.json').read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    data = (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    temp = path.with_name(path.name + '.tmp')
    temp.write_bytes(data)
    json.loads(temp.read_bytes())
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--sdk', required=True)
    args = parser.parse_args()
    original = Path(args.input).resolve(strict=True)
    output = Path(args.output).resolve()
    if output.drive.upper() != 'D:' or output == original or output.is_relative_to(original):
        raise ValueError('Use a separate clean output directory on D:')
    destination = output / VERSION['package']
    archive = output / (VERSION['package'] + '.zip')
    if destination.exists() or archive.exists():
        raise ValueError('Output exists; preserve it and select an unused output directory')
    subprocess.run([os.sys.executable, '-B', str(PACKAGING/'validate_portable_release.py'),
                    str(original), '--allow-pending', '--ignore-user-data'], check=True)
    manifest_bytes = (original / 'package-manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    # Validate every immutable input before creating the new package. Never
    # copy a live cache, archive, saved setting, log or model from user-data.
    for row in manifest['files']:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0].lower() == 'user-data':
            raise ValueError('Unsafe or mutable manifest input: ' + row['path'])
        path = original / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Immutable input no longer matches: ' + row['path'])
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()
    destination.mkdir(parents=True)
    for row in manifest['files']:
        if Path(row['path']).parts[0].lower() in ('webui', 'ui-build-identity.json'):
            continue
        target = destination / row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / row['path'], target)

    ui_files = webui_files(REPO)
    # Retain a manifest-verified legacy UI already present in the input.
    existing_legacy = [row for row in manifest['files'] if row['path'].startswith('webui-legacy/')]
    if existing_legacy and not any(row['path'] == 'webui-legacy/index.html' for row in existing_legacy):
        raise ValueError('Input legacy UI is missing its entry point')
    selected = [(source, target) for source, target in ui_files
                if not existing_legacy or target.parts[0] != 'webui-legacy']
    for source, target in selected:
        output = destination / target
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output)
    ui_identity = webui_identity(selected)
    ui_identity.extend({'source': 'input/' + row['path'], 'path': row['path'],
                        'bytes': row['bytes'], 'sha256': row['sha256']} for row in existing_legacy)
    verify_webui_copy(destination, ui_identity)
    write_json(destination / 'ui-build-identity.json', {'schema': 1, 'files': ui_identity})

    copied_sources = {}
    def overlay(source_relative, package_relative=None):
        package_relative = package_relative or source_relative
        source = REPO / source_relative
        target = destination / package_relative
        if not source.is_file() or source.is_symlink():
            raise ValueError('Missing corrected source: ' + source_relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied_sources[source_relative] = package_relative

    for name in ('README-FIRST.txt', 'RDNA2.Cache.ps1', 'RDNA2.Launcher.ps1', 'RDNA2.Gui.ps1', 'RDNA2.Hud.ps1',
                 'Start-RDNA2.ps1', 'Start-RDNA2.cmd', 'Start-RDNA2-Gui.cmd', 'Start-RDNA2-Gui.vbs',
                 'Create-Shortcuts.ps1', 'RDNA2.Router.ps1', 'Start-RDNA2-Router.ps1', 'Start-RDNA2-Router.cmd'):
        overlay('packaging/windows/' + name, name)
    overlay('packaging/windows/presets/models.json', 'presets/models.json')
    # Ship the same directly loadable extension as the current source tree.
    for path in sorted((REPO / 'tools/browser-extension').rglob('*')):
        if path.is_file() and path.suffix.lower() in ('.js', '.json', '.html', '.css', '.png', '.svg', '.md'):
            relative = path.relative_to(REPO / 'tools/browser-extension').as_posix()
            overlay('tools/browser-extension/' + relative, 'browser-extension/' + relative)
    for path in sorted((REPO / 'scripts/msty').iterdir()):
        if path.is_file() and path.suffix in ('.ps1', '.cjs', '.js') and not path.name.lower().startswith('test'):
            overlay(path.relative_to(REPO).as_posix())
    overlay('scripts/msty/Test-MstyHooks.cjs')
    for source, target in {
        'docs/runtime-explained-and-reddit-draft-PENDING-REVIEW.md': 'docs/runtime-explained-and-reddit-draft-PENDING-REVIEW.md',
        'docs/release.md': 'docs/release.md', 'docs/msty-integration.md': 'docs/msty-integration.md',
        'docs/releases/v0.2.4-windows-hip.md': 'docs/v0.2.4-windows-hip.md',
        'docs/rdna2/logs.md': 'docs/rdna2/logs.md', 'docs/remoe-router-delta.md': 'docs/remoe-router-delta.md',
        'docs/beellama-features.md': 'docs/beellama-features.md',
        'docs/rdna2/windows-release/THIRD_PARTY_NOTICES.md': 'THIRD_PARTY_NOTICES.md',
        'RDNA2-Integration-Progress.md': 'docs/RDNA2-Integration-Progress.md',
        'evidence/release-fixes-v0.2.4-2026-12-22/msty/report.md': 'reports/msty-integration.md',
        'evidence/release-fixes-v0.2.4-2026-12-22/msty/test-results.json': 'reports/msty-integration.json',
        'evidence/release-fixes-v0.2.4-2026-12-22/msty/preflight-result.json': 'reports/msty-preflight.json',
    }.items():
        overlay(source, target)

    # Original copied documents retain their source coordinates for link
    # translation. Current prose overlays above take precedence.
    coordinates = {
        'docs/RDNA2-Integration-Progress.md': 'RDNA2-Integration-Progress.md',
        'docs/v0.2.3-windows-hip.md': 'docs/releases/v0.2.3-windows-hip.md',
        'browser-extension/README.md': 'tools/browser-extension/README.md',
        'reports/final-report.md': 'evidence/rdna2-final-report-2026-12-16/README.md',
        'reports/speed-table.md': 'evidence/rdna2-phase9-final-2026-12-16/speed-table-2026-12-16.md',
        'reports/ssd-throughput.md': 'evidence/rdna2-phase9-final-2026-12-16/ssd-throughput-2026-12-16.md',
        'reports/phase9-gate-matrix.md': 'evidence/rdna2-phase9-final-2026-12-16/README.md',
    }
    for path in destination.rglob('*.md'):
        relative = path.relative_to(destination).as_posix()
        if relative.startswith('docs/') and relative not in coordinates:
            coordinates[relative] = relative
    coordinates.update({target: source for source, target in copied_sources.items() if target.endswith('.md')})
    mapping = {source: target for target, source in coordinates.items()}
    mapping.update({'packaging/windows/presets/models.json': 'presets/models.json',
                    'tools/browser-extension': 'browser-extension'})
    # The license index is written in package coordinates already.
    for target, source in coordinates.items():
        if target == 'THIRD_PARTY_NOTICES.md':
            continue
        path = destination / target
        if path.is_file():
            text = path.read_text(encoding='utf-8-sig')
            text = rewrite_document_links(REPO, source, target, text, mapping, commit)
            if target.startswith('reports/') and target.endswith('.md'):
                text = ('> Historical measurement report. Model, settings and binary identities belong to the original runs. '
                        'Current package identities are in `binary-identity.json`; newer behavior is described in `../docs/v0.2.4-windows-hip.md`.\n\n' + text)
            path.write_bytes(text.encode('utf-8'))

    natives = []
    dependencies = []
    inspector = Path(args.sdk) / 'lib/llvm/bin/llvm-readobj.exe'
    if not inspector.is_file():
        raise ValueError('Native import inspector is unavailable')
    for path in sorted((destination / 'bin').iterdir()):
        if not path.is_file() or path.suffix.lower() not in ('.exe', '.dll'):
            continue
        row = {'file': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size}
        natives.append(row)
        imports = subprocess.run([str(inspector), '--coff-imports', str(path)], check=True, capture_output=True, text=True)
        names = re.findall(r'^  Name: (\S+)', imports.stdout, re.M)
        dependencies.append({'path': 'bin/' + path.name, 'sha256': row['sha256'], 'imports': names})
    write_json(destination / 'reports/binary-identity.json', natives)
    write_json(destination / 'runtime-dependencies.json', {
        'schema': 1, 'scope': 'Actual PE imports and file hashes of the unchanged verified release inputs',
        'target': 'gfx1030', 'files': dependencies})
    provenance = json.loads((destination / 'build-provenance.json').read_bytes())
    historical_gate = provenance['release_gate']
    provenance['historical_storage_gate'] = historical_gate
    provenance['release_gate'] = {'status': 'pending', 'build_source_commit': provenance['build_source_commit'],
        'strict_storage_gate_passed': False, 'reason': 'Corrected local package prepared for owner review; publication is not authorized.'}
    provenance['packaging_source_dirty'] = True
    provenance['packaging_source_dirty_note'] = 'Reviewed packaging and documentation changes are local and uncommitted; native runtime bytes are unchanged.'
    provenance['release_preparation'] = {'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(), 'native_rebuilt': False,
        'user_data_included': False, 'published': False, 'source_commit': commit}
    write_json(destination / 'build-provenance.json', provenance)
    shutil.copyfile(destination/'build-provenance.json', destination/'docs/v0.2.4-build-provenance.json')
    lines = ['# RDNA2 v0.2.4 portable package', '', '**Prepared locally for owner review. Publication remains pending.**', '',
             'The package contains runtime binaries, dependencies, launchers, UI, presets, documentation and evidence.',
             'Runtime data is created on first use. Existing installations keep their own cache, archive and settings.', '',
             '## Current binary identity', '', '| File | SHA-256 | Bytes |', '| --- | --- | ---: |']
    for row in natives:
        lines.append(f"| {row['file']} | `{row['sha256']}` | {row['bytes']:,} |")
    lines += ['', 'All native inputs are copied unchanged from the manifest-verified package reviewed on 2026-12-22.',
              'Historical performance receipts retain their original model, settings and binary scope.',
              'Use Start-RDNA2.cmd for one selected model, or Start-RDNA2-Router.cmd for shared-client model selection.',
              'Msty setup and provider instructions are in docs/msty-integration.md.', '']
    (destination/'MANIFEST.md').write_bytes('\n'.join(lines).encode())
    errors = validate_document_links(destination, list(destination.rglob('*.md')))
    if errors:
        raise ValueError('Unresolved package documentation links: ' + repr(errors[:12]))
    write_json(destination/'reports/release-preparation.json', {
        'schema': 1, 'source_commit': commit, 'input_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
        'source_overlays': [{'source': source, 'path': target, 'sha256': sha(destination/target)}
                            for source,target in sorted(copied_sources.items())],
        'native_artifact_count': len(natives), 'unresolved_local_links': 0, 'native_rebuilt': False,
        'models_loaded': 0, 'user_data_included': False, 'published': False})
    rows = []
    for path in sorted(destination.rglob('*')):
        if path.is_file() and path.name != 'package-manifest.json':
            relative = path.relative_to(destination).as_posix()
            if relative.startswith('user-data/'):
                raise ValueError('Mutable installation data entered the clean package')
            rows.append({'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path)})
    write_json(destination/'package-manifest.json', {'schema': 1, 'package': VERSION['package'], 'release': VERSION['release'],
        'packaging_source_commit': commit, 'preset_catalog_model_count': 36, 'files': rows})
    subprocess.run([os.sys.executable, '-B', str(PACKAGING/'validate_portable_release.py'),
                    str(destination), '--allow-pending'], check=True)
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=6) as zipped:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                zipped.write(path, path.relative_to(destination).as_posix())
    digest = sha(archive)
    archive.with_name(archive.name + '.sha256').write_bytes((digest+'  '+archive.name+'\n').encode('ascii'))
    subprocess.run([os.sys.executable, '-B', str(PACKAGING/'validate_portable_release.py'),
                    str(archive), '--allow-pending'], check=True)
    print(json.dumps({'directory': str(destination), 'archive': str(archive), 'sha256': digest,
                      'files': len(rows)+1, 'published': False}))


if __name__ == '__main__':
    main()
