# SPDX-License-Identifier: MIT
"""Identity contract for the LLVM OpenMP runtime used by the Windows build."""
import hashlib
from pathlib import Path

VERSION = '22.1.8'
INSTALLER_SHA256 = '16e5709785fef73c854646241c4a92c5cd574318d1b33c63330dd7721903e55c'
LICENSE_SHA256 = 'fdad1758a9e1f9d5a81e18879b3406772115edc92c24bfa36b70c654f325e8e4'
LICENSE_PATH = 'licenses/LLVM-OpenMP-22.1.8.txt'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def openmp_build_identity(build):
    build = Path(build)
    extracted = build / '_deps' / ('llvm-openmp-' + VERSION + '-x64')
    runtime = build / 'bin/libomp.dll'
    source = extracted / 'bin/libomp.dll'
    license_file = build / 'bin/LICENSE-LLVM-OpenMP'
    if not all(p.is_file() and not p.is_symlink() for p in (runtime, source, license_file, extracted/'LICENSE.TXT')):
        raise ValueError('Missing pinned LLVM OpenMP build inputs')
    runtime_sha = digest(runtime)
    if digest(source) != runtime_sha:
        raise ValueError('Built LLVM OpenMP runtime differs from extracted dependency')
    if digest(license_file) != LICENSE_SHA256 or digest(extracted/'LICENSE.TXT') != LICENSE_SHA256:
        raise ValueError('LLVM OpenMP license differs from pinned upstream license')
    return {'version': VERSION, 'architecture': 'x64',
            'installer_sha256': INSTALLER_SHA256, 'runtime_sha256': runtime_sha,
            'license_sha256': LICENSE_SHA256, 'license_path': LICENSE_PATH,
            'runtime_path': 'bin/libomp.dll'}
