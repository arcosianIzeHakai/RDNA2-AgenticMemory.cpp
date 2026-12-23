# SPDX-License-Identifier: MIT
"""Select the production Chat build and the standalone fallback for releases."""
from pathlib import Path
import hashlib
import re
import shutil

# These labels are compiled into the Round Table UI. Fail closed on stale builds.
REQUIRED_LABELS = ('Add models', 'Definition of done', 'Copy outcome', 'Export outcome', 'Review reasoning')


def webui_files(repo):
    repo = Path(repo)
    current = repo / 'ui/apps/chat/dist'
    legacy = repo / 'packaging/windows/webui'
    index = current / 'index.html'
    if not index.is_file():
        raise ValueError('Production Chat build missing. Run npm run build in ui/apps/chat first.')
    html = index.read_text(encoding='utf-8')
    entries = re.findall(r'["\']\./(_app/[^"\']+\.js)["\']', html)
    if not entries or any(not (current / entry).is_file() for entry in entries):
        raise ValueError('Production Chat entry points are missing')
    labels = set()
    files = []
    for root, prefix in ((current, 'webui'), (legacy, 'webui-legacy')):
        if not (root / 'index.html').is_file():
            raise ValueError('Missing UI entry point: ' + str(root))
        for source in sorted(root.rglob('*')):
            if source.is_symlink():
                raise ValueError('Symlink UI input refused: ' + str(source))
            if not source.is_file():
                continue
            if root == current and source.suffix == '.js':
                content = source.read_text(encoding='utf-8')
                labels.update(label for label in REQUIRED_LABELS if label in content)
            files.append((source, Path(prefix) / source.relative_to(root)))
    missing = set(REQUIRED_LABELS) - labels
    if missing:
        raise ValueError('Production Chat build lacks Round Table labels: ' + ', '.join(sorted(missing)))
    return files


def webui_identity(files):
    return [{'source': (('ui/apps/chat/dist/' if target.parts[0] == 'webui' else 'packaging/windows/webui/') + Path(*target.parts[1:]).as_posix()),
             'path': target.as_posix(),
             'bytes': source.stat().st_size,
             'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
            for source, target in files]


def verify_webui_copy(destination, identity):
    """Check every copied UI file against the source snapshot."""
    for row in identity:
        path = Path(destination) / row["path"]
        if (not path.is_file() or path.stat().st_size != row["bytes"] or
                hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]):
            raise ValueError("Copied UI file differs: " + row["path"])


def ui_entry_points(html):
    return re.findall(r'["\']\./(_app/[^"\']+\.js)["\']', html)
