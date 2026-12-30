"""Offline tests for the audio-only checkpoint. No GPU or remote archive is used."""
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from recoop import fetch_audio as download, opaudio as op
    finally:
        sys.path.pop(0)


@unittest.skipIf(torch is None, "Install PyTorch to test the audio encoder")
class AudioWeightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arch = op.Architecture(width=8, heads=2, hidden=16, layers=1, conv=4, groups=2)
        cls.spec = op.audio_shapes(cls.arch)
        cls.bucket = op.ADAPTER + "rp_bucket"
        cls.key = "audio_proj.weight"
        cls.arrays = {name: np.zeros(shape, np.int64 if name == cls.bucket else np.float32)
                      for name, shape in cls.spec.items()}
        cls.arrays[cls.key] = np.arange(64, dtype=np.float32).reshape(8, 8).T
        state = {k: torch.from_numpy(a) for k, a in cls.arrays.items()}
        state[op.ADAPTER + "mask_embedding"] = torch.ones(1)
        # Serialize a real PyTorch archive with an ordinary floating-point weight,
        # a non-contiguous weight, and integer position indices.
        stream = io.BytesIO()
        torch.save({"model": state}, stream)
        cls.archive = stream.getvalue()

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "audio_tensors"
        self.root.mkdir()
        self.keyfile = self.root / (self.key + ".npy")
        self.marker = self.root / "complete"
        # Supply local byte ranges to the real index parser and CRC checker.
        self.requests = []
        self.patch = patch.multiple(download, LENGTH=len(self.archive), get=self._range)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def _range(self, start, end):
        if not 0 <= start <= end < len(self.archive):
            raise ValueError("Invalid mock archive range")
        self.requests.append((start, end))
        return self.archive[start:end + 1]

    def legacy(self):
        for name, values in self.arrays.items():
            np.save(self.root / (name + ".npy"), values, allow_pickle=False)
        np.save(self.root / "unused_adapter.npy", np.ones(1), allow_pickle=False)

    def validate(self):
        return op.validate_audio_subset(self.root, arch=self.arch)

    def test_legacy_and_full_checkpoint(self):
        self.assertEqual(len(op.audio_shapes()), 883)
        self.legacy()
        self.assertEqual(self.validate(), len(self.spec))
        pt = self.root.parent / "toy.pt"
        pt.write_bytes(self.archive)
        full = op.load_audio_model(pt, device="cpu", arch=self.arch)
        subset = op.load_audio_model(self.root, device="cpu", arch=self.arch)
        torch.testing.assert_close(full.audio_proj.weight, subset.audio_proj.weight)
        del full, subset

    def test_missing_corrupt_wrong_shape_dtype_and_nonfinite(self):
        self.legacy()
        self.keyfile.unlink()
        with self.assertRaisesRegex(ValueError, self.key):
            self.validate()
        for bad in (np.zeros((8, 7), "f4"), np.zeros((8, 8), "f8"),
                    np.full((8, 8), np.nan, "f4"), np.full((8, 8), np.inf, "f4")):
            np.save(self.keyfile, bad)
            with self.assertRaisesRegex(ValueError, self.key):
                self.validate()
        np.save(self.keyfile, self.arrays[self.key])
        payload = self.keyfile.read_bytes()
        for bad in (b"not a numpy file", payload[:-1], payload + b"trailing data"):
            self.keyfile.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, self.key):
                self.validate()

    def test_relative_position_indices(self):
        self.legacy()
        for dtype, value in (("i4", 0), ("i8", -1), ("i8", 1026)):
            bad = np.full(self.spec[self.bucket], value, dtype=dtype)
            np.save(self.root / (self.bucket + ".npy"), bad)
            with self.assertRaisesRegex(ValueError, "rp_bucket"):
                self.validate()

    def test_resume_rechecks_existing_members_and_skips_unrelated_files(self):
        self.legacy()
        self.marker.write_text(download.EA)
        # Every expected file exists, but one finite value is incorrect.
        np.save(self.keyfile, np.full((8, 8), .2, np.float32))
        self.assertEqual(download.fetch(self.root, self.arch), len(self.spec))
        self.assertGreater(len(self.requests), 2)
        np.testing.assert_array_equal(np.load(self.keyfile), self.arrays[self.key])
        self.assertEqual(self.marker.read_text(), download.EA)
        self.assertTrue((self.root / op.SUBSET_HASHES).is_file())
        self.requests.clear()
        download.fetch(self.root, self.arch)
        self.assertFalse(self.requests)
        # A later same-shape finite edit must fail the local SHA-256 check.
        np.save(self.keyfile, np.zeros((8, 8), np.float32))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.validate()
        download.fetch(self.root, self.arch)
        np.testing.assert_array_equal(np.load(self.keyfile), self.arrays[self.key])
        self.assertTrue((self.root / "unused_adapter.npy").exists())

    def test_failed_crc_invalidates_marker_and_allows_retry(self):
        download.fetch(self.root, self.arch)
        self.keyfile.unlink()
        self.requests.clear()
        def broken(start, end):
            buf = self._range(start, end)
            if len(self.requests) >= 3:
                pos = 30 + sum(int.from_bytes(buf[i:i + 2], "little") for i in (26, 28))
                return buf[:pos] + bytes([buf[pos] ^ 1]) + buf[pos + 1:]
            return buf
        with patch.object(download, "get", broken):
            with self.assertRaisesRegex(ValueError, "CRC"):
                download.fetch(self.root, self.arch)
        self.assertFalse(self.marker.exists())
        self.assertEqual(download.fetch(self.root, self.arch), len(self.spec))
        self.assertEqual(self.validate(), len(self.spec))


if __name__ == "__main__":
    unittest.main()
