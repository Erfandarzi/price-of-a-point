"""Integrity checks for the compact package's lossless data restoration."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unpack_data import ensure_data


class UnpackDataTests(unittest.TestCase):
    def fixture(self, root):
        records = {'results/runs/example.json': b'{"recorded": [1, 0, 1]}\r\n',
                   'logs/runs/example.log': b'original log\n'}
        archive = root / 'scientific_data.tar.xz'
        with tarfile.open(archive, 'w:xz') as out:
            for name, data in records.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                out.addfile(member, io.BytesIO(data))
        manifest = {'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
                    'files': {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                              for name, data in records.items()}}
        (root / 'scientific_data_manifest.json').write_text(json.dumps(manifest), encoding='utf8')
        return records

    def test_exact_roundtrip_and_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = self.fixture(root)
            self.assertEqual(ensure_data(root), len(records))
            for name, expected in records.items():
                self.assertEqual((root / name).read_bytes(), expected)
            self.assertEqual(ensure_data(root), 0)

    def test_modified_record_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = self.fixture(root)
            ensure_data(root)
            target = root / next(iter(records))
            target.write_bytes(b'local edited record')
            with self.assertRaisesRegex(ValueError, 'Existing record differs'):
                ensure_data(root)
            self.assertEqual(target.read_bytes(), b'local edited record')

    def test_corrupt_payload_is_rejected_before_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            with (root / 'scientific_data.tar.xz').open('ab') as out:
                out.write(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'archive checksum mismatch'):
                ensure_data(root)
            self.assertFalse((root / 'results').exists())
