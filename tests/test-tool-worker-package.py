"""CPU worker package contract; set RDNA2_TOOL_WORKER_BINARY for real PE checks."""
import hashlib
import os
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'packaging/windows'))
from tool_worker_contract import TOOL_RESOURCES, validate_worker_image
import create_portable_release as create
import validate_portable_release as validate


class PackageContract(unittest.TestCase):
    def test_trusted_source_resources_match_pins(self):
        for source, _, allowed in TOOL_RESOURCES:
            raw = (ROOT / source).read_bytes()
            self.assertIn(hashlib.sha256(raw).hexdigest(), allowed)
            # Assert both exact checkout forms are approved, with no runtime
            # normalization of delivered bytes or receipts.
            lf = raw.replace(b'\r\n', b'\n')
            crlf = lf.replace(b'\n', b'\r\n')
            self.assertEqual({hashlib.sha256(lf).hexdigest(), hashlib.sha256(crlf).hexdigest()}, set(allowed))
            self.assertNotIn(hashlib.sha256(raw + b' ').hexdigest(), allowed)

    def test_worker_required_in_native_receipt(self):
        self.assertEqual(create.NATIVE, validate.NATIVE)
        self.assertIn('llama-tool-worker.exe', create.NATIVE)
        self.assertIn('rdna2-media-worker.exe', create.NATIVE)
        receipt = dict(source_commit='a' * 40, embedded_build_identifier='fixture',
                       embedded_build_commit='b' * 40, embedded_build_dirty=False,
                       embedded_build_number=1, native_version='fixture',
                       artifacts=[dict(name=n, bytes=1, sha256='c' * 64) for n in create.NATIVE])
        self.assertEqual(set(create.validate_baseline(receipt)), set(create.NATIVE))
        for worker in ('llama-tool-worker.exe', 'rdna2-media-worker.exe'):
            missing = [r for r in receipt['artifacts'] if r['name'] != worker]
            with self.assertRaises(ValueError):
                create.validate_baseline(dict(receipt, artifacts=missing))
        self.assertIn('msvcp140_codecvt_ids.dll', create.VC)


@unittest.skipUnless(os.environ.get('RDNA2_TOOL_WORKER_BINARY'), 'requires actual compiled worker')
class ActualWorkerContract(unittest.TestCase):
    def setUp(self):
        self.image = Path(os.environ['RDNA2_TOOL_WORKER_BINARY']).read_bytes()

    def test_standalone_cpu_closure(self):
        self.assertIn('bcrypt.dll', validate_worker_image(self.image))

    def test_foreign_dependency_rejected(self):
        modified = self.image.replace(b'bcrypt.dll', b'ggmlxx.dll')
        self.assertNotEqual(modified, self.image)
        with self.assertRaises(ValueError):
            validate_worker_image(modified)

    def test_delayed_import_rejected(self):
        modified = bytearray(self.image)
        pe = struct.unpack_from('<I', modified, 0x3c)[0]
        optional = pe + 24
        magic = struct.unpack_from('<H', modified, optional)[0]
        directories = optional + (112 if magic == 0x20b else 96)
        struct.pack_into('<I', modified, directories + 13 * 8, 1)
        with self.assertRaises(ValueError):
            validate_worker_image(modified)


if __name__ == '__main__':
    unittest.main()
