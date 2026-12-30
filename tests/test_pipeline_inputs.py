"""Integration checks for the release layout. No downloads or user data."""
import argparse
from contextlib import chdir
import io
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    import run_pipeline as pipeline

PATHS = [str(ROOT/"src"), *(str(ROOT/d) for d in pipeline.SOURCE if "/" not in d), str(ROOT)]
with patch.object(sys, "path", PATHS + sys.path):
    from stereo_seld.config import load_config, resolve_experiment
    from stereo_seld.splits import build_split_manifest
    from wav_archive import StereoAudio


def recordings(root):
    for site, room, fold in (("tau",4,3),("tau",6,3),("sony",21,3),("sony",22,3),("sony",24,4)):
        stem = f"fold{fold}_room{room}_mix1_deg0_start0"
        folder = f"dev-{'train' if fold == 3 else 'test'}-{site}"
        wav = root/"stereo_dev"/folder/(stem+".wav")
        csv = root/"metadata_dev"/folder/(stem+".csv")
        wav.parent.mkdir(parents=True, exist_ok=True)
        csv.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wav, np.zeros((120000, 2), np.float32), 24000)
        csv.write_text("time,class,source,az,cm,screen\n0,0,1,8,151,0\n", encoding="utf-8")


class PipelineTests(unittest.TestCase):
    def test_config_outside_repo(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            cfg = load_config()
            self.assertEqual(set(cfg["stage1"]["arms"]), set(cfg["experiments"]))
            for name in cfg["experiments"]:
                arm = resolve_experiment(name)
                self.assertEqual(arm["channels"], cfg["channel_presets"][arm["channel_preset"]])
                self.assertEqual(arm["seed"], 42)

    def test_extracted_audio_wins_and_missing_wav_is_not_silently_replaced(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = "stereo_dev/dev-test-sony/test.wav"
            audio = np.full((120000, 2), .25, np.float32)
            buf = io.BytesIO()
            sf.write(buf, -audio, 24000, format="WAV")
            with zipfile.ZipFile(root/"stereo_dev.zip", "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr(rel, buf.getvalue())
            np.testing.assert_equal(StereoAudio(root).load(rel), -audio.T)
            (root/rel).parent.mkdir(parents=True)
            sf.write(root/rel, audio, 24000)
            for partial in (True, False):
                np.testing.assert_equal(StereoAudio(root, partial).load(rel), audio.T)
            (root/"parts").mkdir()
            (root/"parts"/"stale.clips").write_bytes(b"truncated")
            source = StereoAudio(root, True)
            source.refresh()
            np.testing.assert_equal(source.load(rel), audio.T)
            (root/rel).unlink()
            self.assertFalse(StereoAudio(root).has(rel))

    def test_input_check_matches_written_manifest_and_rejects_bad_wav(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "path", PATHS + sys.path):
            root = Path(tmp)
            recordings(root)
            files = set(root.rglob("*"))
            manifest = build_split_manifest(root, None)
            self.assertEqual(files, set(root.rglob("*")))
            self.assertEqual(manifest, build_split_manifest(root, root/"manifest.json"))
            pipeline.check_recordings(root, manifest["splits"])
            path = root/manifest["splits"]["dev_test"][0]["wav"]
            sf.write(path, np.zeros(1000, np.float32), 16000)
            with self.assertRaisesRegex(RuntimeError, "24 kHz"):
                pipeline.check_recordings(root, manifest["splits"])
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Orphan WAV/CSV"):
                build_split_manifest(root, None)

    def test_marker_is_not_a_checkpoint(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "path", PATHS + sys.path):
            path = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "incomplete audio subset"):
                pipeline.check_encoder(path)
            (path/"complete").write_text(pipeline.ETAG, encoding="ascii")
            with self.assertRaisesRegex(ValueError, "npy"):
                pipeline.check_encoder(path)

    def test_pipeline_arguments_and_audio_roots(self):
        # Stop each real child as soon as its argument parser accepts the plan.
        class Parsed(Exception):
            pass

        def parse(parser, *args, **kwargs):
            _, unknown = parser.parse_known_args(*args, **kwargs)
            self.assertEqual(unknown, [])
            raise Parsed

        pipeline.inspect_sources(ROOT)
        cmds = [c for c in pipeline.plan(Path("weights/audio_tensors")) if not callable(c)]
        self.assertEqual(len(cmds), 42)
        readers = {"pipeline.py", "shift_views.py", "make_proxy.py", "mix_features.py"}
        with chdir(ROOT), patch.object(sys, "path", PATHS + sys.path), \
             patch.object(argparse.ArgumentParser, "parse_args", parse):
            for cmd in cmds:
                if Path(cmd[0]).name in readers:
                    self.assertEqual(cmd[cmd.index("--audio-root")+1], str(pipeline.D))
                with self.subTest(script=cmd[0]), patch.object(sys, "argv", list(cmd)), self.assertRaises(Parsed):
                    if cmd[0] == "-m":
                        sys.argv = list(cmd[1:])
                        previous = sys.modules.pop(cmd[1], None)
                        try:
                            runpy.run_module(cmd[1], run_name="__main__")
                        finally:
                            if previous is not None:
                                sys.modules[cmd[1]] = previous
                    else:
                        runpy.run_path(cmd[0], run_name="__main__")


if __name__ == "__main__":
    unittest.main()
