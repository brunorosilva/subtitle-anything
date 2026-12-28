"""Offline tests for cross-episode voice hints; sherpa-onnx and faster-whisper are faked."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from subtitle_anything import engine, media, voices

RATE = media.RATE
MARA, LEO, BETWEEN = 0.5, -0.5, 0.25  # constant sample values standing in for voices
VECTORS = {MARA: [1.0, 0.0], LEO: [0.0, 2.0], BETWEEN: [3.0, 3.0]}
HINT = "SPEAKER_00 (uncertain voice match: Mara)"


class Stream:
    def accept_waveform(self, sample_rate, waveform):
        assert sample_rate == RATE
        self.waveform = waveform

    def input_finished(self):
        pass


class Extractor:
    models = []

    def __init__(self, config):
        self.models.append(config.model)

    def create_stream(self):
        return Stream()

    def is_ready(self, stream):
        return True

    def compute(self, stream):
        return VECTORS[stream.waveform[0]]


SHERPA = SimpleNamespace(
    SpeakerEmbeddingExtractorConfig=lambda **options: SimpleNamespace(validate=lambda: True, **options),
    SpeakerEmbeddingExtractor=Extractor)


def write_wav(path, *values, rate=RATE, channels=1):
    """Three seconds of each constant value."""
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        for value in values:
            file.writeframes(array("h", [int(value * 32768)] * 3 * rate * channels).tobytes())


def turn(start, end, number):
    return {"start": start, "end": end, "speaker": f"SPEAKER_{number:02d}"}


class VoiceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        write_wav(self.dir / "old.wav", MARA, LEO)

    def manifest(self, *entries):
        path = self.dir / "voices.json"
        path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
        return path

    def entry(self, **changes):
        return {"name": "Mara", "wav": "old.wav", "start": 0, "end": 3, **changes}

    def test_references_are_cut_from_files_beside_the_manifest(self):
        path = self.manifest(self.entry(name=" Mara "), self.entry(name="Léo", start=3.5, end=6.0))
        (mara, first), (leo, second) = voices.read_references(path)
        self.assertEqual((mara, leo), ("Mara", "Léo"))
        self.assertEqual((len(first), len(second)), (2 * 3 * RATE, 2 * int(2.5 * RATE)))
        self.assertEqual((set(array("h", first)), set(array("h", second))), ({16384}, {-16384}))

    def test_bad_references_are_rejected(self):
        write_wav(self.dir / "stereo.wav", MARA, channels=2)
        write_wav(self.dir / "slow.wav", MARA, rate=8000)
        (self.dir / "text.wav").write_text("not audio", encoding="utf-8")
        (self.dir / "empty.wav").write_bytes(b"")
        bad = [{"name": ""}, {"name": None}, {"name": "x" * 61}, {"name": "a\0b"}, {"extra": 1},
               {"wav": "missing.wav"}, {"wav": str(self.dir / "old.wav")}, {"wav": 1}, {"wav": "stereo.wav"},
               {"wav": "slow.wav"}, {"wav": "text.wav"}, {"wav": "empty.wav"},
               {"start": -1}, {"start": 2}, {"start": "0"}, {"start": False}, {"start": float("nan")},
               {"end": 31}, {"start": 4, "end": 7}, {"start": 8, "end": 11}]
        for changes in bad:
            with self.subTest(changes), self.assertRaises(ValueError):
                voices.read_references(self.manifest(self.entry(**changes)))
        for text in ("", "{}", "[]", "[1]", '[{"name": "Mara"}]'):
            path = self.dir / "voices.json"
            path.write_text(text, encoding="utf-8")
            with self.subTest(text), self.assertRaises(ValueError):
                voices.read_references(path)

    def test_match_needs_a_high_score_and_a_clear_margin(self):
        known = {"Mara": [1.0, 0.0], "Léo": [0.0, 1.0]}
        self.assertEqual(voices.match([0.9, 0.43], known), "Mara")
        self.assertIsNone(voices.match([voices.MIN_SCORE - 0.01, 0.0], known))
        self.assertIsNone(voices.match([0.72, 0.69], known))
        self.assertEqual(voices.match([0.72, 0.69], {"Mara": [1.0, 0.0]}), "Mara")

    def test_hints_keep_voices_distinct_and_skip_doubtful_ones(self):
        samples = [MARA] * 6 * RATE + [BETWEEN] * 3 * RATE + [MARA] * 6 * RATE
        turns = [turn(0, 3, 0), turn(3, 6, 1),       # both sound like Mara
                 turn(6, 9, 2),                      # equally close to both references
                 turn(9, 10, 3),                     # too short
                 turn(10, 13, 4), turn(12, 15, 5)]   # never heard alone
        references = voices.read_references(self.manifest(
            self.entry(), self.entry(end=2.5), self.entry(name="Léo", start=3, end=6)))
        Extractor.models.clear()
        with mock.patch.dict(sys.modules, {"sherpa_onnx": SHERPA}):
            result = voices.label(samples, turns, Path("titanet.onnx"), references)
        self.assertEqual([t["speaker"] for t in result],
                         [HINT, HINT.replace("00", "01"), "SPEAKER_02", "SPEAKER_03", "SPEAKER_04", "SPEAKER_05"])
        self.assertEqual([(t["start"], t["end"]) for t in result], [(t["start"], t["end"]) for t in turns])
        self.assertEqual(Extractor.models, ["titanet.onnx"])
        self.assertEqual(turns[0]["speaker"], "SPEAKER_00")

    def test_load_requires_diarization(self):
        with self.assertRaisesRegex(ValueError, "--voice-references"):
            media.load(self.dir / "old.wav", voice_references=self.manifest(self.entry()))

    def test_load_labels_cues_and_caches_by_reference(self):
        segmentation, embedding, episode = (self.dir / name for name in ("seg.onnx", "emb.onnx", "new.wav"))
        for path in (segmentation, embedding):
            path.write_bytes(b"model")
        write_wav(episode, MARA, LEO)
        segments = [SimpleNamespace(text=" I am ready.", start=0.5, end=2, words=None),
                    SimpleNamespace(text=" So am I.", start=3.5, end=5, words=None)]
        decode = mock.Mock(return_value=[MARA] * 3 * RATE + [LEO] * 3 * RATE)
        whisper = SimpleNamespace(decode_audio=decode, WhisperModel=lambda *_, **__: SimpleNamespace(
            transcribe=lambda *_, **__: (segments, None)))

        def speakers(**options):
            _, groups = media.load(episode, segmentation=segmentation, embedding=embedding,
                                   cache=self.dir / "cache", **options)
            return [group[0]["speaker"] for group in groups]
        with mock.patch.dict(sys.modules, {"sherpa_onnx": SHERPA, "faster_whisper": whisper}), \
                mock.patch.object(media, "diarize", return_value=[turn(0, 3, 0), turn(3, 6, 1)]):
            self.assertEqual(speakers(), ["SPEAKER_00", "SPEAKER_01"])
            references = self.manifest(self.entry())
            for _ in range(2):
                self.assertEqual(speakers(voice_references=references), [HINT, "SPEAKER_01"])
            self.assertEqual(decode.call_count, 2)
            write_wav(self.dir / "old.wav", LEO)  # same manifest, different audio
            self.assertEqual(speakers(voice_references=references),
                             ["SPEAKER_00", "SPEAKER_01 (uncertain voice match: Mara)"])
            self.assertEqual(decode.call_count, 3)

    def test_engine_sends_the_hint_but_does_not_take_it_as_a_spoken_name(self):
        _, groups = media.as_subtitles([
            {"start": 0, "end": 2, "en": "I am ready.", "speaker": HINT, "turn": "normal"}])
        sent = []

        def send(model, instructions, data):
            sent.append(data["clips"][0]["cues"][0]["speaker"])
            if "context" in data:
                return {"translations": [{"id": "1.1", "text": "Vamos lá."}]}
            return {"characters": [{"id": "c1", "name": "Mara", "gender": "unknown", "cue_ids": ["1.1"]}],
                    "cues": [{"id": "1.1", "cue_ids": ["1.1"], "speaker": "c1"}]}
        with contextlib.redirect_stderr(io.StringIO()):
            _, contexts = engine.translate(groups, send=send)
        self.assertEqual(sent, [HINT, HINT])
        self.assertIsNone(contexts[0]["characters"][0]["name"])


if __name__ == "__main__":
    unittest.main()
