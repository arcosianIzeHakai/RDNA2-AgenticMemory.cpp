"""Archive snapshot integrity checks without model or GPU execution."""
from pathlib import Path
import shutil
import tempfile
import unittest

from qualify_setting_experiment import archive_seed_hash, verify_archive_seed


class ArchiveSeedTest(unittest.TestCase):
    def test_copy_preserves_exact_archive_tree_and_detects_mutation(self):
        with tempfile.TemporaryDirectory(dir="D:/Codex/work") as temporary:
            root = Path(temporary)
            seed = root / "seed"
            seed.mkdir()
            (seed / "archive.sqlite").write_bytes(b"fixture database bytes")
            (seed / "blobs").mkdir()
            (seed / "blobs" / "source.bin").write_bytes(b"exact source bytes")
            original = archive_seed_hash(seed)
            copied = root / "copied"
            shutil.copytree(seed, copied)
            self.assertEqual(archive_seed_hash(copied), original)
            (copied / "archive.sqlite").write_bytes(b"private worker output")
            verify_archive_seed(seed, original)
            (seed / "blobs" / "source.bin").write_bytes(b"changed source")
            with self.assertRaises(ValueError):
                verify_archive_seed(seed, original)

    def test_missing_archive_rejected(self):
        with tempfile.TemporaryDirectory(dir="D:/Codex/work") as temporary:
            with self.assertRaises(ValueError):
                archive_seed_hash(Path(temporary) / "missing")


if __name__ == "__main__":
    unittest.main()
