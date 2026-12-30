"""Offline checks for the two-file downloader. No requests leave the process."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch


_spec = importlib.util.spec_from_file_location(
    "get_pair", Path(__file__).resolve().parents[1] / "recoop" / "get_pair.py")
gp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gp)


class Response(io.BytesIO):
    def __init__(self, data, status=200, span=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": span}


class PairDownloadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.target = self.root / "doa.pth"
        self.data = {"doa": b"abcdefghijklm", "sde": b"9876543210"}
        self.items = {k:(hashlib.sha256(data).hexdigest(), len(data)) for k,data in self.data.items()}
        self.requests = []
        self.batch = []
        self.host = "objects.githubusercontent.com"
        self.special_response = None
        self.messages = io.StringIO()
        capture = redirect_stdout(self.messages)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)
        for obj, attr, value in ((gp, "items", self.items), (gp, "CHUNK", 5),
                                 (gp.u, "urlopen", self.fake_open),
                                 (gp.time, "sleep", lambda _:None)):
            stub = patch.object(obj, attr, value)
            stub.start()
            self.addCleanup(stub.stop)

    def fake_open(self, request, timeout=None):
        """Serve an in-memory LFS batch and bounded byte ranges."""
        if request.full_url == gp.LFS:
            obj = json.loads(request.data)["objects"][0]
            name = next(k for k, (oid, _) in self.items.items() if obj["oid"] == oid)
            self.batch.append(name)
            url = f"https://{self.host}/{name}?test=never-log-this"
            obj["actions"] = {"download":{"href":url}}
            return Response(json.dumps({"objects":[obj]}).encode())
        name = request.full_url.split("?")[0].rsplit("/", 1)[-1]
        body = self.data[name]
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
        start, end = map(int, match.groups())
        self.assertTrue(0 <= start <= end < len(body))
        self.requests.append((name, start, end))
        if self.special_response:
            result = self.special_response(name, start, end)
            if result is not None:
                return result
        return Response(body[start:end+1], 206, f"bytes {start}-{end}/{len(body)}")

    def test_cli_download_both_and_offline_reuse(self):
        gp.main([str(self.root)])
        self.assertEqual(self.batch, ["doa", "sde"])
        for name, body in self.data.items():
            self.assertEqual((self.root / f"{name}.pth").read_bytes(), body)
        self.requests.clear()
        self.batch.clear()
        gp.main([str(self.root)])
        self.assertEqual((self.batch, self.requests), ([], []))

    def test_import_legacy_partial_and_complete_blocks(self):
        a = self.root / "doa-000.tmp"
        b = self.root / "doa-001.tmp"
        a.write_bytes(b"abc")
        b.write_bytes(b"fghij")
        gp.fetch("doa", self.root)
        self.assertCountEqual(self.requests, [("doa", 3, 4), ("doa", 10, 12)])
        self.assertEqual(self.target.read_bytes(), self.data["doa"])
        self.assertEqual((a.read_bytes(), b.read_bytes()), (b"abc", b"fghij"))

    def test_short_response_resumes_at_first_missing_byte(self):
        self.special_response = lambda name, a, b: (
            Response(b"ab", 206, "bytes 0-4/13") if a == 0 else None)
        gp.fetch("doa", self.root)
        self.assertIn(("doa", 2, 4), self.requests)
        self.assertEqual(self.target.read_bytes(), self.data["doa"])

    def test_malformed_range_then_next_run(self):
        self.special_response = lambda name, a, b: (
            Response(b"abcde", 200) if a == 0 else None)
        with self.assertRaises(RuntimeError):
            gp.fetch("doa", self.root)
        self.assertFalse(self.target.exists())
        self.special_response = None
        self.requests.clear()
        gp.fetch("doa", self.root)
        self.assertEqual(self.requests, [("doa", 0, 4)])
        self.assertEqual(self.target.read_bytes(), self.data["doa"])

    def test_bad_complete_chunk_is_isolated(self):
        stale = self.root / "doa-001.tmp"
        stale.write_bytes(b"xxxxx")
        gp.fetch("doa", self.root)
        self.assertEqual(self.batch, ["doa", "doa"])
        self.assertIn(("doa", 5, 9), self.requests)
        self.assertEqual(self.target.read_bytes(), self.data["doa"])
        self.assertEqual(stale.read_bytes(), b"xxxxx")

    def test_persistent_bad_content_never_published(self):
        self.special_response = lambda name, a, b: (
            Response(b"XXXXX", 206, "bytes 0-4/13") if a == 0 else None)
        with self.assertRaises(RuntimeError):
            gp.fetch("doa", self.root)
        self.assertEqual(len(self.batch), gp.ATTEMPTS)
        self.assertFalse(self.target.exists())
        self.special_response = None
        gp.fetch("doa", self.root)
        self.assertEqual(self.target.read_bytes(), self.data["doa"])

    def test_interrupted_at_publish_can_resume_offline(self):
        with patch.object(gp, "_commit", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                gp.fetch("doa", self.root)
        self.assertFalse(self.target.exists())
        self.assertFalse(list(self.root.glob(".doa.pth-*.part")))
        self.requests.clear()
        self.batch.clear()
        gp.fetch("doa", self.root)
        self.assertEqual(self.target.read_bytes(), self.data["doa"])
        self.assertEqual((self.batch, self.requests), ([], []))

    def test_keep_existing_partial_or_unrelated_file(self):
        for original in (b"abc", b"unknown value"):
            self.target.write_bytes(original)
            with self.assertRaises(FileExistsError):
                gp.fetch("doa", self.root)
            self.assertEqual(original, self.target.read_bytes())
        self.assertEqual(self.batch, [])

    def test_late_competing_writer_keeps_its_file(self):
        def competing_writer(src, dest):
            Path(dest).write_bytes(b"keep")
            raise FileExistsError("created concurrently")
        with patch.object(gp, "_commit", side_effect=competing_writer):
            with self.assertRaises(FileExistsError):
                gp.fetch("doa", self.root)
        self.assertEqual(self.target.read_bytes(), b"keep")

    def test_untrusted_host_rejected_without_logging_link(self):
        self.host = "githubusercontent.com.example.invalid"
        with self.assertRaises(RuntimeError):
            gp.fetch("doa", self.root)
        self.assertFalse(self.requests)
        self.assertNotIn("never-log-this", self.messages.getvalue())


if __name__ == "__main__":
    unittest.main()
