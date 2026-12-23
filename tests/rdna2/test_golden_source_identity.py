"""Semantic explanation cannot turn changed prompt/token/cache evidence green."""
import copy
from pathlib import Path
import sqlite3
import tempfile
import unittest

from golden_source_identity import compare_identity, snapshot
from qualify_golden_corpus import prompt_difference, receipt_comparison


def sources(source="aux-" + "a" * 64, identity="c" * 64):
    return {"sources": {source: identity}, "database_sha256": {"archive.sqlite": "d" * 64}}


class SourceIdentityTest(unittest.TestCase):
    def test_same_payload_identity_explains_changed_ids_but_preserves_raw_difference(self):
        x, y = "aux-" + "a" * 64, "aux-" + "b" * 64
        report = prompt_difference("source=" + x, "source=" + y, sources(x), sources(y))
        self.assertFalse(report["equal"])
        self.assertTrue(report["source_identity_diagnostic"]["equal"])
        self.assertNotIn("equal_after_id_normalization", report)

    def test_content_hash_uuid_unmapped_id_and_known_id_payload_changes_stay_visible(self):
        x, y = "aux-" + "a" * 64, "aux-" + "b" * 64
        for a, b in [("a" * 64, "b" * 64), ("uuid-aaaaaaaa-1111", "uuid-bbbbbbbb-1111"),
                     (x, y), ("text " + x, "changed " + y)]:
            result = compare_identity(a, b, sources(x), sources(y, "e" * 64))
            self.assertFalse(result["equal"])
        self.assertIsNone(compare_identity(x, y)["equal"])

    def test_ambiguous_repeated_payload_is_not_aliased(self):
        x, y = "aux-" + "a" * 64, "aux-" + "b" * 64
        left = sources(x)
        left["sources"]["aux-" + "f" * 64] = "c" * 64
        self.assertFalse(compare_identity(x, y, left, sources(y))["equal"])

    def test_literal_canonical_marker_cannot_collide_with_tagged_source(self):
        x = "aux-" + "a" * 64
        self.assertFalse(compare_identity(x, "<source:" + "c" * 64 + ">", sources(x), sources())["equal"])

    def test_real_sqlite_wal_snapshot_reads_only_private_copy(self):
        with tempfile.TemporaryDirectory(dir="D:/Codex/work") as temp:
            root = Path(temp)
            archive = root / "archive"
            archive.mkdir()
            path = archive / "archive.sqlite"
            db = sqlite3.connect(path)
            db.executescript("PRAGMA journal_mode=WAL; CREATE TABLE events (source_id,payload_sha256,role,kind,status,text,payload_schema_version);"
                             "CREATE TABLE branch_archive_events (source_id,conversation_id);")
            source = "aux-" + "a" * 64
            db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)", (source, "b" * 64, "assistant", "assistant_output", "completed", "exact", 1))
            db.execute("INSERT INTO branch_archive_events VALUES (?,?)", (source, "fixture-conversation"))
            db.commit()
            before = {p.name: p.read_bytes() for p in archive.iterdir()}
            result = snapshot(archive, root / "private-copy")
            self.assertIn(source, result["sources"])
            self.assertIn("archive.sqlite-wal", result["database_sha256"])
            self.assertEqual(before, {p.name: p.read_bytes() for p in archive.iterdir()})
            db.close()

    def test_receipts_reject_truncation_reorder_duplicates_missing_and_changed_cache(self):
        receipts = [{"case_id": "case", "turn_index": i, "request_sha256": "a" * 64,
                     "rendered_prompt_sha256": "b" * 64, "generated_tokens_sha256": "c" * 64,
                     "generated_token_count": 2, "prompt_token_count": 20, "cached_token_count": 0}
                    for i in (1, 3)]
        expected = [("case", i) for i in (1, 3)]
        self.assertTrue(receipt_comparison(receipts, receipts, expected)["passed"])
        self.assertFalse(receipt_comparison(receipts[:-1], receipts[:-1], expected)["passed"])
        for changed in [receipts[:-1], list(reversed(receipts)), receipts + [receipts[0]]]:
            self.assertFalse(receipt_comparison(receipts, changed, expected)["passed"])
        for key in ("cached_token_count", "prompt_token_count", "generated_token_count"):
            changed = copy.deepcopy(receipts)
            changed[0][key] += 1
            self.assertFalse(receipt_comparison(receipts, changed, expected)["passed"])
            del changed[0][key]
            self.assertFalse(receipt_comparison(receipts, changed, expected)["passed"])


if __name__ == "__main__":
    unittest.main()
