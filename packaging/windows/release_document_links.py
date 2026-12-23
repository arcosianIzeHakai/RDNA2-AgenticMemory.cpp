"""Translate Markdown links from source-tree coordinates to portable coordinates."""
from pathlib import Path
from functools import lru_cache
import posixpath
import re
import subprocess
from urllib.parse import quote, unquote, urlsplit

REPOSITORY = 'https://github.com/arcosianIzeHakai/RDNA2-AgenticMemory.cpp'
# Inline Markdown destinations, including image destinations and optional titles.
INLINE = re.compile(r'(!?\[[^\]\n]*\])\((<[^>\n]+>|[^\s()]+(?:\([^()]*\)[^\s()]*)*)([^\n)]*\))')


@lru_cache(maxsize=32)
def _tracked_paths(repo, commit):
    result = subprocess.run(['git', 'ls-tree', '-r', '--name-only', '-z', commit],
                            cwd=repo, check=True, capture_output=True)
    files = set(result.stdout.decode('utf-8').split('\0')) - {''}
    dirs = set()
    for name in files:
        parent = posixpath.dirname(name)
        while parent:
            dirs.add(parent)
            parent = posixpath.dirname(parent)
    return files, dirs


def _prose_parts(text):
    """Yield (is_prose, text) while preserving fenced and inline code verbatim."""
    fence = None
    for line in text.splitlines(keepends=True):
        marker = re.match(r'^ {0,3}(`{3,}|~{3,})(.*)$', line)
        if fence:
            yield False, line
            if (marker and marker.group(1)[0] == fence[0]
                    and len(marker.group(1)) >= len(fence) and not marker.group(2).strip()):
                fence = None
        elif marker:
            fence = marker.group(1)
            yield False, line
        else:
            cursor = 0
            for code in re.finditer(r'(`+)(?!`)(.*?)(?<!`)\1(?!`)', line):
                yield True, line[cursor:code.start()]
                yield False, code.group(0)
                cursor = code.end()
            yield True, line[cursor:]


def _norm(path):
    return posixpath.normpath(str(path).replace('\\', '/'))


def _local(destination):
    raw = destination[1:-1] if destination.startswith('<') else destination
    parsed = urlsplit(raw)
    if parsed.scheme or parsed.netloc or not parsed.path or parsed.path.startswith('/'):
        return None
    return parsed


def rewrite_document_links(repo, source_rel, package_rel, text, source_to_package, commit):
    """Rewrite links against source_rel. Mapping keys and values are root-relative POSIX paths."""
    repo = Path(repo)
    tracked_files, tracked_dirs = _tracked_paths(str(repo.resolve()), commit)
    mapping = {_norm(k): _norm(v) for k, v in source_to_package.items()}
    source_dir = posixpath.dirname(_norm(source_rel))
    package_dir = posixpath.dirname(_norm(package_rel)) or '.'

    def replace(match):
        dest = match.group(2)
        parsed = _local(dest)
        if parsed is None:
            return match.group(0)
        path = unquote(parsed.path)
        candidate = _norm(posixpath.join(source_dir, path))
        # Some historical ledgers link from the repository root.
        options = [candidate, _norm(path)]
        target = next((p for p in options if p in mapping or
                       (not p.startswith('../') and p != '..' and (repo / p).exists())), None)
        if target is None or (target not in mapping and target not in tracked_files and target not in tracked_dirs):
            # Historical entries sometimes refer to evidence outside this checkout.
            # Preserve the label and destination as text without a broken hyperlink.
            label = match.group(1).lstrip('!')[1:-1]
            return f'{label} (source-tree reference: `{raw_destination(dest)}`)'
        if target in mapping:
            new = quote(posixpath.relpath(mapping[target], package_dir), safe='/@:+')
        else:
            kind = 'tree' if target in tracked_dirs else 'blob'
            new = f'{REPOSITORY}/{kind}/{commit}/{quote(target, safe="/")}'
        if parsed.query:
            new += '?' + parsed.query
        if parsed.fragment:
            new += '#' + parsed.fragment
        if dest.startswith('<'):
            new = '<' + new + '>'
        return match.group(1) + '(' + new + match.group(3)

    return ''.join(INLINE.sub(replace, part) if prose else part for prose, part in _prose_parts(text))


def raw_destination(dest):
    return dest[1:-1] if dest.startswith('<') else dest


def validate_document_links(package_root, markdown_paths):
    """Return missing local Markdown destinations. Paths may be absolute or package-relative."""
    root = Path(package_root).resolve()
    errors = []
    for name in markdown_paths:
        file = Path(name)
        if not file.is_absolute():
            file = root / file
        for prose, part in _prose_parts(file.read_text(encoding='utf-8-sig')):
            if not prose:
                continue
            for match in INLINE.finditer(part):
                parsed = _local(match.group(2))
                if parsed is None:
                    continue
                target = (file.parent / unquote(parsed.path)).resolve()
                if not target.is_relative_to(root) or not target.exists():
                    errors.append((file.relative_to(root).as_posix(), match.group(2)))
    return errors
