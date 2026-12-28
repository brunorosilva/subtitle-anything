import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
import wave
from importlib.util import find_spec
from pathlib import Path
from unittest import mock

import srt

from subtitle_anything import separate as sep

HAS_NUMPY = find_spec("numpy") is not None
HAS_TORCH = HAS_NUMPY and find_spec("torch") is not None and find_spec("torchaudio") is not None


def make_wav(path, frames=1600, channels=1, width=2, rate=16000):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(b"\x01" * (frames * channels * width))
    return path


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def names(self):
        return sorted(p.name for p in self.dir.iterdir())


class ImportTest(unittest.TestCase):
    def test_import_and_parser_need_no_optional_dependency(self):
        code = ("import sys; sys.modules.update(dict.fromkeys(['numpy', 'torch', 'torchaudio', 'faster_whisper']));"
                "from subtitle_anything import separate; separate.build_parser()")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class LoadModelTest(unittest.TestCase):
    def load(self, device, cuda=False, rate=8000):
        torch, torchaudio = mock.MagicMock(), mock.MagicMock()
        torch.cuda.is_available.return_value = cuda
        bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
        bundle.sample_rate = rate
        with mock.patch.dict(sys.modules, {"torch": torch, "torchaudio": torchaudio}):
            return sep.load_model(device), bundle.get_model.return_value

    def test_fp32_eval_on_the_device(self):
        for device in ("cpu", "cuda"):
            loaded, model = self.load(device, cuda=True)
            to = model.float.return_value.eval.return_value.to
            to.assert_called_once_with(device)
            self.assertIs(loaded, to.return_value)

    def test_cuda_never_falls_back_to_cpu(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            self.load("cuda")

    def test_unexpected_model_rate(self):
        with self.assertRaisesRegex(ValueError, "8000"):
            self.load("cpu", rate=16000)


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class ReadTest(Folder):
    def test_scales_to_float32(self):
        import numpy as np
        path = self.dir / "a.wav"
        with wave.open(str(path), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", ""))
            file.writeframes(np.array([0, 16384, -32768], "<i2").tobytes())
        samples = sep.read_wav(path)
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(samples.tolist(), [0.0, 0.5, -1.0])

    def test_rejects_other_formats(self):
        for options in ({"channels": 2}, {"width": 1}, {"width": 3}, {"rate": 44100}):
            with self.subTest(options), self.assertRaisesRegex(ValueError, "mono 16 kHz PCM16"):
                sep.read_wav(make_wav(self.dir / "a.wav", **options))

    def test_length_limits(self):
        limit = 60 * 16000
        self.assertEqual(len(sep.read_wav(make_wav(self.dir / "ok.wav", limit))), limit)
        with self.assertRaisesRegex(ValueError, "60 s"):
            sep.read_wav(make_wav(self.dir / "long.wav", limit + 1))
        with self.assertRaisesRegex(ValueError, "no audio"):
            sep.read_wav(make_wav(self.dir / "empty.wav", 0))

    def test_rejects_damaged_files(self):
        path = self.dir / "a.wav"
        for data in (b"", b"not a wav file at all", make_wav(path).read_bytes()[:-100]):
            path.write_bytes(data)
            with self.subTest(len(data)), self.assertRaises(ValueError):
                sep.read_wav(path)
        with self.assertRaisesRegex(ValueError, "existing local file"):
            sep.read_wav(self.dir / "missing.wav")


@unittest.skipUnless(HAS_TORCH, "needs torch and torchaudio")
class SeparateTest(unittest.TestCase):
    """Real resampling and scaling around a stand-in network; no weights are downloaded."""

    def tone(self, frames=16001):
        import numpy as np
        return (0.3 * np.sin(2 * np.pi * 440 * np.arange(frames) / 16000)).astype(np.float32)

    def test_two_normalized_stems_of_the_input_length(self):
        import numpy as np
        import torch
        seen = []

        def model(batch):
            seen.append((tuple(batch.shape), batch.dtype, torch.is_inference_mode_enabled()))
            return torch.cat([batch, -0.01 * batch], dim=1)
        samples = self.tone()
        before = samples.copy()
        stems = sep.separate(model, samples, "cpu")
        self.assertEqual(seen, [((1, 1, 8001), torch.float32, True)])  # the network runs at 8 kHz
        self.assertEqual(len(stems), 2)
        for stem in stems:
            self.assertEqual((stem.dtype, stem.shape), (np.int16, samples.shape))
            self.assertEqual(np.abs(stem.astype(int)).max(), sep.PEAK)
        self.assertGreater(np.corrcoef(stems[0], samples)[0, 1], 0.99)
        self.assertLess(np.corrcoef(stems[1], samples)[0, 1], -0.99)
        self.assertTrue((samples == before).all())

    def test_silent_stem_stays_silent(self):
        import torch
        stems = sep.separate(lambda x: torch.cat([x, 0 * x], dim=1), self.tone(), "cpu")
        self.assertFalse(stems[1].any())

    def test_rejects_bad_samples(self):
        import numpy as np
        good = self.tone(100)
        for bad in (good.astype(np.float64), good[None], good[:0], np.zeros(60 * 16000 + 1, np.float32),
                    np.full(10, np.nan, np.float32)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                sep.separate(mock.Mock(side_effect=AssertionError("model was called")), bad, "cpu")

    def test_rejects_bad_model_output(self):
        import torch
        for model in (lambda x: x, lambda x: torch.cat([x, x * float("nan")], dim=1)):
            with self.assertRaises(ValueError):
                sep.separate(model, self.tone(), "cpu")


class PublishTest(Folder):
    def setUp(self):
        super().setUp()
        self.stage = self.dir / "stage"
        self.stage.mkdir()
        (self.stage / "stem1.wav").write_bytes(b"new")

    def test_moves_everything(self):
        sep.publish(self.stage, self.dir / "out")
        self.assertEqual(self.names(), ["out"])
        self.assertEqual((self.dir / "out/stem1.wav").read_bytes(), b"new")

    def test_never_replaces_even_an_empty_directory(self):
        (self.dir / "out").mkdir()
        with self.assertRaises(OSError):
            sep.publish(self.stage, self.dir / "out")
        self.assertEqual(list((self.dir / "out").iterdir()), [])
        self.assertTrue((self.stage / "stem1.wav").exists())

    def test_failed_move_leaves_no_output(self):
        with mock.patch.object(sep.os, "rename", side_effect=OSError("full")), self.assertRaises(OSError):
            sep.publish(self.stage, self.dir / "out")
        self.assertEqual(self.names(), ["stage"])


@unittest.skipUnless(HAS_NUMPY, "needs numpy")
class MainTest(Folder):
    def setUp(self):
        import numpy as np
        super().setUp()
        self.wav = make_wav(self.dir / "in.wav")
        self.stems = (np.arange(1600, dtype=np.int16), -np.arange(1600, dtype=np.int16))

    def run_main(self, *args, transcribe=None, whisper=True, **separate):
        out, err = io.StringIO(), io.StringIO()
        separate = separate or {"return_value": self.stems}
        with mock.patch.object(sep, "load_model") as self.load, \
                mock.patch.object(sep, "separate", **separate) as self.separate, \
                mock.patch.object(sep, "find_spec", return_value=object() if whisper else None), \
                mock.patch.object(sep.media, "transcribe", side_effect=transcribe) as self.transcribe, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sep.main([str(self.wav), "-o", str(self.dir / "out"), *args])
        return code, err.getvalue()

    def test_writes_two_pcm16_wavs(self):
        code, err = self.run_main("--device", "cuda")
        self.assertEqual(code, 0, err)
        self.load.assert_called_once_with("cuda")
        self.assertEqual(self.separate.call_args.args[2], "cuda")
        self.transcribe.assert_not_called()
        self.assertEqual(self.names(), ["in.wav", "out"])
        self.assertEqual(sorted(p.name for p in (self.dir / "out").iterdir()), ["stem1.wav", "stem2.wav"])
        for number, stem in enumerate(self.stems, 1):
            with wave.open(str(self.dir / f"out/stem{number}.wav"), "rb") as file:
                self.assertEqual(file.getparams()[:4], (1, 2, 16000, 1600))
                self.assertEqual(file.readframes(1600), stem.astype("<i2").tobytes())

    def test_transcripts_are_sidecars_and_a_silent_stem_has_none(self):
        def transcribe(path, whisper, device, *voices):
            self.assertTrue(path.is_file())
            self.assertEqual((whisper, device, voices), ("tiny.en", "cpu", (None, None, None)))
            words = [[0.0, 0.5, " Hello"], [0.5, 0.9, " there."]]
            return ([{"start": 0.0, "end": 1.0, "en": "Hello there.", "words": words}]
                    if path.name == "stem1.wav" else []), []
        code, err = self.run_main("--transcribe", "--whisper-model", "tiny.en", transcribe=transcribe)
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(p.name for p in (self.dir / "out").iterdir()),
                         ["stem1.srt", "stem1.wav", "stem2.wav"])
        cues = list(srt.parse((self.dir / "out/stem1.srt").read_text(encoding="utf-8")))
        self.assertEqual([(c.start.total_seconds(), c.end.total_seconds(), c.content) for c in cues],
                         [(0.0, 1.0, "Hello there.")])
        self.assertIn("no speech recognized in stem2", err)
        self.assertIn("review", err)

    def test_failures_leave_nothing_behind(self):
        for options in ({"side_effect": RuntimeError("out of memory")}, {"side_effect": ValueError("bad")},
                        {"side_effect": ImportError("No module named 'torch'")}):
            with self.subTest(options):
                code, err = self.run_main(**options)
                self.assertEqual(code, 1)
                self.assertIn("error:", err)
                self.assertEqual(self.names(), ["in.wav"])
        self.assertIn("subtitle-anything[separate]", err)
        code, _ = self.run_main("--transcribe", transcribe=ValueError("no model"))
        self.assertEqual((code, self.names()), (1, ["in.wav"]))

    def test_refuses_before_loading_the_model(self):
        self.assertEqual(self.run_main("--whisper-model", "tiny.en")[0], 1)
        self.load.assert_not_called()
        code, err = self.run_main("--transcribe", whisper=False)
        self.assertEqual(code, 1)
        self.assertIn("subtitle-anything[media]", err)
        self.load.assert_not_called()
        (self.dir / "out").mkdir()
        code, err = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("already exists", err)
        self.load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
