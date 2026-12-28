# SPDX-License-Identifier: MIT
"""Validate prepared ZIP bytes and provenance without executing the runtime."""
import argparse
import contextlib
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile
from tool_worker_contract import TOOL_RESOURCES, validate_worker_image
from openmp_contract import VERSION as OPENMP_VERSION, INSTALLER_SHA256, LICENSE_SHA256, LICENSE_PATH
from release_webui import REQUIRED_LABELS, ui_entry_points


class DirectoryArchive:
    """Read-only archive view over a prepared package directory.

    Validating a directory deliverable needs the same reads a ZIP gives
    (namelist/read/getinfo); this adapter supplies them without repacking.
    """

    class _Info:
        __slots__ = ('name', 'file_size')

        def __init__(self, name, size):
            self.name = name
            self.file_size = size

    def __init__(self, root, ignore_user_data=False):
        self.root = root
        self.ignore_user_data = ignore_user_data

    def _path(self, name):
        return self.root.joinpath(*PurePosixPath(name).parts)

    def namelist(self):
        out = []
        for item in sorted(self.root.rglob('*')):
            if not item.is_file():
                continue
            rel = item.relative_to(self.root).as_posix()
            if self.ignore_user_data and rel.startswith('user-data/'):
                continue
            out.append(rel)
        return out

    def read(self, name):
        return self._path(name).read_bytes()

    def open(self, name):
        if isinstance(name, self._Info):
            name = name.name
        return self._path(name).open('rb')

    def getinfo(self, name):
        size = self._path(name).stat().st_size
        return self._Info(name, size)


NATIVE = ('llama-server.exe', 'llama-tool-worker.exe', 'rdna2-media-worker.exe', 'rdna2-audio-worker.exe', 'audiocpp.dll', 'llama-server-impl.dll',
          'llama-cli.exe', 'llama-cli-impl.dll', 'llama-common.dll', 'llama.dll', 'mtmd.dll', 'ggml.dll',
          'ggml-base.dll', 'ggml-cpu.dll', 'ggml-hip.dll')

# single version source shared with create_portable_release.py (fallback when version.json is absent)
_VER_FILE = Path(__file__).resolve().parent / 'version.json'
VERSION = json.loads(_VER_FILE.read_text(encoding='utf-8')) if _VER_FILE.is_file() else {'release': 'v0.2.5-HIP-Runtime'}


# Lane G - device-cap split (see create_portable_release.py): the staged
# DIRECTORY is seeded with user-data/settings.json carrying this device's
# RAM limits; the ZIP artifact must contain no user-data/ at all.
DEVICE_RAM_CEILING_BYTES = 14000000000
DEVICE_MIN_FREE_RAM_MIB = 2048


def validate_seeded_device_settings(settings):
    if not isinstance(settings, dict) or settings.get('schema') != 2:
        raise ValueError('Seeded user-data/settings.json must be schema 2')
    limits = settings.get('limits')
    if not isinstance(limits, dict):
        raise ValueError('Seeded user-data/settings.json is missing limits')
    if (limits.get('MaxSystemRamBytes') != DEVICE_RAM_CEILING_BYTES or
            limits.get('MinFreeRamMiB') != DEVICE_MIN_FREE_RAM_MIB):
        raise ValueError(
            'Seeded device RAM limits mismatch: ' + repr(limits) +
            f' (expected MaxSystemRamBytes={DEVICE_RAM_CEILING_BYTES}, MinFreeRamMiB={DEVICE_MIN_FREE_RAM_MIB})')


def zip_user_data_entries(names):
    return [n for n in names if n.startswith('user-data/')]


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
    ap.add_argument('archive')
    ap.add_argument('--source-commit')
    ap.add_argument('--allow-pending', action='store_true')
    ap.add_argument('--ignore-user-data', action='store_true',
                    help='Directory mode only: ignore live runtime user-data/ when validating an installed package.')
    a = ap.parse_args()
    p = Path(a.archive)
    is_directory = p.is_dir()
    # Lane G seeded-settings mode: a freshly staged directory must carry
    # user-data/settings.json with the device RAM limits, while user-data/
    # stays out of the manifest/archive view exactly like the ZIP split.
    # --ignore-user-data keeps the legacy installed-package semantics.
    seeded_mode = is_directory and not a.ignore_user_data
    if is_directory:
        # Directory deliverable: there is no single archive digest and no
        # external .sha256 sidecar, so the tree itself is the validated input.
        h = hashlib.sha256()
        for f in sorted(p.rglob('*')):
            if f.is_file():
                rel = f.relative_to(p).as_posix()
                if (a.ignore_user_data or seeded_mode) and rel.startswith('user-data/'):
                    continue
                h.update(rel.encode() + b'\0')
                h.update(f.read_bytes())
        digest = h.hexdigest()
        archive_context = contextlib.nullcontext(
            DirectoryArchive(p, ignore_user_data=seeded_mode or a.ignore_user_data))
    else:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        digest = h.hexdigest()
        expected = p.with_name(p.name + '.sha256').read_text().split()
        if expected != [digest, p.name]:
            raise ValueError('External ZIP checksum mismatch')
        archive_context = zipfile.ZipFile(p)
    with archive_context as z:
        files = z.namelist()
        if not is_directory:
            device_entries = zip_user_data_entries(files)
            if device_entries:
                raise ValueError(
                    'ZIP must not contain device-local user-data (settings/state stay staged-dir only): ' +
                    ', '.join(sorted(device_entries)[:5]))
        if len(files) != len(set(n.casefold() for n in files)):
            raise ValueError('Duplicate/case-colliding ZIP paths')
        for n in files:
            q = PurePosixPath(n)
            if q.is_absolute() or '..' in q.parts or '\\' in n or ':' in n:
                raise ValueError('Unsafe ZIP path: ' + n)
            # Directory-level exclusions only: a shipped script named
            # Test-*.cjs is a validator, not a test fixture (the .gguf rule
            # keeps model weights out of the package).
            if re.search(r'(^|/)(tests?|benchmarks?|historical)/', n, re.I) or n.lower().endswith('.gguf'):
                raise ValueError('Forbidden package content: ' + n)
        manifest = json.loads(z.read('package-manifest.json'))
        if seeded_mode:
            seeded_path = p / 'user-data' / 'settings.json'
            if not seeded_path.is_file():
                raise ValueError('Staged directory is missing seeded user-data/settings.json (device RAM caps)')
            validate_seeded_device_settings(json.loads(seeded_path.read_text(encoding='utf-8-sig')))
            if manifest.get('user_data_in_zip') is not False:
                raise ValueError('Manifest must declare user_data_in_zip=false (dir/zip split)')
        provenance = json.loads(z.read('build-provenance.json'))
        validate_worker_image(z.read('bin/llama-tool-worker.exe'))
        if manifest['schema'] != 1 or manifest['release'] != VERSION['release']:
            raise ValueError('Unexpected release/schema')
        if provenance['release'] != manifest['release'] or provenance['release_commit'] != manifest['packaging_source_commit']:
            raise ValueError('Provenance identity mismatch')
        if a.source_commit and manifest['packaging_source_commit'] != a.source_commit.lower():
            raise ValueError('Packaging source commit mismatch')
        if not re.fullmatch('[a-f0-9]{40}', manifest['packaging_source_commit']):
            raise ValueError('Invalid packaging source commit')
        for key in ('build_source_commit', 'embedded_build_commit'):
            if not re.fullmatch('[a-f0-9]{40}', str(provenance.get(key, '')).lower()):
                raise ValueError('Invalid receipt-derived ' + key)
        if (not isinstance(provenance.get('embedded_build_identifier'), str) or
                not provenance['embedded_build_identifier'].strip() or
                not isinstance(provenance.get('embedded_build_dirty'), bool) or
                not isinstance(provenance.get('embedded_build_number'), int) or
                not isinstance(provenance.get('native_version'), str) or
                not provenance['native_version'].strip()):
            raise ValueError('Incomplete receipt-derived native build provenance')
        # A baseline receipt is optional for a directory deliverable built from
        # the current tree, but binary hashes stay receipt-verified: without a
        # separate baseline the final native build receipt is the reference.
        baseline = provenance.get('baseline_artifacts')
        receipt_hash = provenance.get('baseline_build_receipt_sha256')
        if baseline is None:
            final_build = provenance.get('final_native_build')
            baseline = final_build.get('artifacts') if isinstance(final_build, dict) else None
            if not receipt_hash and isinstance(baseline, list):
                receipt_hash = hashlib.sha256(
                    json.dumps(baseline, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if not re.fullmatch('[a-f0-9]{64}', str(receipt_hash or '')):
            raise ValueError('Missing or invalid final build receipt hash')
        if not isinstance(baseline, list) or len(baseline) != len(NATIVE):
            raise ValueError('Provenance must enumerate the complete native artifact set, including the isolated tool worker')
        baseline_by_name = {}
        for row in baseline:
            name = row.get('name') if isinstance(row, dict) else None
            if name in baseline_by_name or name not in NATIVE:
                raise ValueError('Duplicate or unexpected native baseline artifact: ' + str(name))
            if (not isinstance(row.get('bytes'), int) or row['bytes'] <= 0 or
                    not re.fullmatch('[a-f0-9]{64}', str(row.get('sha256', '')).lower())):
                raise ValueError('Invalid native baseline artifact fingerprint: ' + name)
            baseline_by_name[name] = row
        if set(baseline_by_name) != set(NATIVE):
            raise ValueError('Native baseline artifact set is incomplete')
        gate_receipt = provenance['release_gate']
        if gate_receipt.get('build_source_commit', '').lower() != provenance['build_source_commit'].lower():
            raise ValueError('Release gate and build receipt source commits differ')
        gate = gate_receipt.get('status')
        if gate == 'owner_accepted':
            validate_owner_accepted_gate(gate_receipt)
        elif gate == 'passed':
            if gate_receipt.get('strict_storage_gate_passed') is not True:
                raise ValueError('A passed release gate must explicitly pass the strict storage gate')
        elif gate != 'pending' or not a.allow_pending:
            raise ValueError('Publication gate is neither passed nor explicitly owner-accepted')
        # The tree is intentionally uncommitted. A dirty packaging source is
        # accepted when the provenance documents it; the manifest still records
        # the exact HEAD the package was made from.
        if (gate in ('passed', 'owner_accepted') and provenance.get('packaging_source_dirty', True)
                and not provenance.get('packaging_source_dirty_note')):
            raise ValueError('Accepted package has uncommitted packaging inputs')
        if 'GGML_CUDA_DISABLE_GRAPHS' in json.loads(z.read('config/runtime-env.json'))['environment']:
            raise ValueError('Stale package graph-disable override retained')
        rows = manifest['files']
        paths = [r['path'] for r in rows]
        extra_entries = {'package-manifest.json'}
        if is_directory and (p / 'MANIFEST.md').is_file():
            extra_entries.add('MANIFEST.md')
        if len(set(paths)) != len(rows) or set(files) != set(paths) | extra_entries:
            raise ValueError('Manifest does not exactly cover archive contents')
        bypath = {row['path']: row for row in rows}
        if provenance.get('ggml_openmp', True):
            omp = provenance.get('llvm_openmp', {})
            if (omp.get('version') != OPENMP_VERSION or omp.get('architecture') != 'x64' or
                    omp.get('installer_sha256') != INSTALLER_SHA256 or omp.get('license_sha256') != LICENSE_SHA256 or
                    omp.get('license_path') != LICENSE_PATH or omp.get('runtime_path') != 'bin/libomp.dll' or
                    'libomp.dll' not in baseline_by_name or
                    omp.get('runtime_sha256') != baseline_by_name['libomp.dll']['sha256'].lower() or
                    bypath.get(LICENSE_PATH, {}).get('sha256') != LICENSE_SHA256):
                raise ValueError('LLVM OpenMP runtime or license provenance mismatch')
        ui = json.loads(z.read('ui-build-identity.json'))
        ui_rows = ui.get('files', [])
        ui_by_path = {row['path']: row for row in ui_rows}
        expected_ui = {name for name in bypath if name.startswith(('webui/', 'webui-legacy/'))}
        if (ui.get('schema') != 1 or len(ui_by_path) != len(ui_rows) or set(ui_by_path) != expected_ui or
                not {'webui/index.html', 'webui-legacy/index.html'}.issubset(expected_ui)):
            raise ValueError('Incomplete production or legacy UI identity')
        labels = set()
        for name, row in ui_by_path.items():
            packaged = bypath[name]
            if (row.get('sha256') != packaged['sha256'] or row.get('bytes') != packaged['bytes'] or
                    (name.startswith('webui/') and not row.get('source', '').startswith('ui/apps/chat/dist/'))):
                raise ValueError('UI identity mismatch: ' + name)
            if name.startswith('webui/') and name.endswith('.js'):
                content = z.read(name).decode('utf-8')
                labels.update(label for label in REQUIRED_LABELS if label in content)
        if labels != set(REQUIRED_LABELS):
            raise ValueError('Packaged production UI lacks Round Table features')
        html = z.read('webui/index.html').decode('utf-8')
        entries = ui_entry_points(html)
        if not entries or any('webui/' + entry not in expected_ui for entry in entries):
            raise ValueError('Packaged production UI entry points missing')
        resource_rows = provenance.get('tool_evolution_resources')
        if not isinstance(resource_rows, list) or len(resource_rows) != len(TOOL_RESOURCES):
            raise ValueError('Missing trusted tool compilation resource provenance')
        resource_by_path = {r['path']: r for r in resource_rows}
        for source_rel, rel, allowed_shas in TOOL_RESOURCES:
            row = resource_by_path.get(rel, {})
            packaged = bypath.get(rel, {})
            actual_sha = hashlib.sha256(z.read(rel)).hexdigest()
            if (row.get('source') != source_rel or actual_sha not in allowed_shas or
                    row.get('sha256') != actual_sha or packaged.get('sha256') != actual_sha or
                    row.get('bytes') != packaged.get('bytes')):
                raise ValueError('Trusted tool compilation resource mismatch: ' + rel)
        for name, row in baseline_by_name.items():
            packaged = bypath.get('bin/' + name)
            if (packaged is None or packaged['bytes'] != row['bytes'] or
                    packaged['sha256'].lower() != row['sha256'].lower()):
                raise ValueError('Packaged native binary differs from final build receipt: ' + name)
        for row in rows:
            info = z.getinfo(row['path'])
            if info.file_size != row['bytes']:
                raise ValueError('Size mismatch: ' + row['path'])
            filehash = hashlib.sha256()
            with z.open(info) as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    filehash.update(block)
            if filehash.hexdigest() != row['sha256']:
                raise ValueError('Hash mismatch: ' + row['path'])
        licenses = json.loads(z.read('dependency-license-manifest.json'))['licenses']
        for notice in licenses:
            if bypath[notice['notice_file']]['sha256'] != notice['sha256']:
                raise ValueError('License manifest mismatch')
        catalog = json.loads(z.read('presets/models.json'))
        # 36 is the shipped catalog: the two 750K-context presets were deleted
        # by owner instruction (MANIFEST.md).
        if len(catalog['models']) != 36 or catalog['model_count'] != 36 or manifest['preset_catalog_model_count'] != 36:
            raise ValueError('Expected the release catalog with exactly 36 presets')
        required_dependencies = ['Start-RDNA2.cmd', 'Setup-Msty.cmd', 'scripts/msty/Setup-Msty.ps1',
                                 'bin/llama-common.dll', 'bin/mtmd.dll', 'bin/llama-cli-impl.dll',
                                 'bin/rdna2-media-worker.exe', 'bin/rdna2-audio-worker.exe', 'bin/audiocpp.dll',
                                 'bin/amdhip64_7.dll', 'bin/amd_comgr.dll', 'bin/hiprtc0717.dll',
                                 'bin/hiprtc-builtins0717.dll',
                                 'bin/rocblas/library/TensileLibrary_lazy_gfx1030.dat']
        # .kpack data is required only when this runtime ships it: the pinned
        # TheRock SDK has no .kpack directory, and rocBLAS loads the Tensile
        # .dat/.hsaco files under bin/rocblas instead.
        if any(path.startswith('.kpack/') for path in bypath):
            required_dependencies.append('.kpack/blas_lib_gfx1030.kpack')
        for n in required_dependencies:
            if n not in bypath:
                raise ValueError('Missing release dependency: ' + n)
    print(json.dumps({'pass': True, 'mode': 'directory' if is_directory else 'zip', 'sha256': digest, 'files': len(files),
                      'release_gate': gate,
                      'strict_storage_gate_passed': gate_receipt.get('strict_storage_gate_passed'),
                      'runtime_or_model_executed': False}))


if __name__ == '__main__':
    main()
