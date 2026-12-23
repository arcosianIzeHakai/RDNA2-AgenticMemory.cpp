"""Offline source-identity diagnostics, never a golden acceptance gate.

Only completed assistant_output rows with identical full payload digests and
indexed text/metadata can share an identity. Runtime source IDs and timestamps
are retained in the snapshot provenance. No generic hex/UUID scrubbing occurs.
This reads closed fixture archives; it does not authenticate archive blobs.
"""
import hashlib
from contextlib import closing
from pathlib import Path
import re
import sqlite3

from golden_trace_gate import digest, is_sha256, require

SOURCE = re.compile(r"(?<![A-Za-z0-9_-])aux-[0-9a-f]{64}(?![A-Za-z0-9_-])")


def snapshot(root, copy_root):
    root = Path(root)
    copy_root = Path(copy_root)
    databases = sorted(root.rglob("archive.sqlite"))
    require(bool(databases))
    require(not copy_root.exists() and copy_root.resolve().drive.upper() == "D:")
    copy_root.mkdir(parents=True)
    sources, provenance = {}, {}
    for path in databases:
        # Preserve WAL state and query a private copy. Even a read-only SQLite
        # connection may update shared-memory reader marks beside its database.
        inputs = [path] + [Path(str(path) + suffix) for suffix in ("-wal",) if Path(str(path) + suffix).exists()]
        original = {p: p.read_bytes() for p in inputs}
        for source, raw in original.items():
            target = copy_root / source.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        private = copy_root / path.relative_to(root)
        with closing(sqlite3.connect(private.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",))
            rows = db.execute("SELECT e.source_id,e.payload_sha256,e.role,e.kind,e.status,"
                              "e.text,e.payload_schema_version,m.conversation_id "
                              "FROM events e JOIN branch_archive_events m ON m.source_id=e.source_id "
                              "WHERE e.role='assistant' AND e.kind='assistant_output' "
                              "AND e.status='completed'").fetchall()
        require(all(p.read_bytes() == raw for p, raw in original.items()))
        require(Path(str(path) + "-wal").exists() == (Path(str(path) + "-wal") in original))
        for source, raw in original.items():
            provenance[str(source.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        for source, payload, role, kind, status, text, schema, conversation in rows:
            require(SOURCE.fullmatch(source) is not None and is_sha256(payload))
            identity = digest([conversation, payload, role, kind, status, text, schema])
            require(source not in sources or sources[source] == identity)
            sources[source] = identity
    return {"sources": sources, "database_sha256": provenance}


def compare_identity(a, b, left=None, right=None):
    """Compare tagged fragments; all other characters remain exact.

    Reject ambiguous repeated payload identities rather than mapping many IDs
    to one. A result of True explains an ID-only change; it cannot qualify
    changed rendered prompts, generated tokens, requests, or cache receipts.
    """
    if left is None or right is None:
        return {"available": False, "equal": None, "mapped_occurrences": [0, 0]}
    def fragments(prompt, snap):
        sources = snap["sources"]
        counts = {}
        for identity in sources.values():
            counts[identity] = counts.get(identity, 0) + 1
        result, start, mapped = [], 0, 0
        for match in SOURCE.finditer(prompt):
            source = match.group()
            identity = sources.get(source)
            if identity is None or counts[identity] != 1:
                continue
            result.extend([("text", prompt[start:match.start()]), ("source", identity)])
            start = match.end()
            mapped += 1
        result.append(("text", prompt[start:]))
        return result, mapped
    x, xc = fragments(a, left)
    y, yc = fragments(b, right)
    return {"available": True, "equal": x == y, "mapped_occurrences": [xc, yc],
            "snapshot_sha256": [digest(left["database_sha256"]), digest(right["database_sha256"])]}
