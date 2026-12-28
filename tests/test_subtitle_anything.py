"""Offline tests: no network, API key, media or optional dependency is needed."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from subtitle_anything import cli, demo, engine, media, subtitles


def sample(count):
    return "".join(f"{n}\n00:{n // 60:02}:{n % 60:02},000 --> 00:{n // 60:02}:{n % 60:02},900\nLine number {n}\n\n"
                   for n in range(1, count + 1))


class Fake:
    """Stands in for engine.chat, answering any payload with valid replies."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, instructions, data):
        self.calls.append((model, instructions, data))
        ids = [cue["id"] for clip in data["clips"] for cue in clip["cues"]]
        if "context" in data:
            return {"translations": [{"id": i, "grammar": "note", "text": f"Fala {i}"} for i in ids]}
        return {"characters": [], "cues": [{"id": i, "cue_ids": [i], "mode": "self"} for i in ids]}


class Quiet(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.err, self.out = io.StringIO(), io.StringIO()
        for redirect in (contextlib.redirect_stderr(self.err), contextlib.redirect_stdout(self.out)):
            redirect.__enter__()
            self.addCleanup(redirect.__exit__, None, None, None)


class SubtitleTests(Quiet):
    def roundtrip(self, content, texts):
        cues, groups = subtitles.parse(f"7\n00:00:01,000 --> 00:00:03,500\n{content}\n")
        units = [u for group in groups for u in group]
        return units, *subtitles.assemble(cues, groups, dict(zip([u["id"] for u in units], texts)))

    def test_turns_labels_and_timing_survive(self):
        units, done, flags = self.roundtrip("ANNA: Hello\nthere.\n- Hi.", ["Olá.", "Oi."])
        self.assertEqual([(u["id"], u["en"], u["speaker"], u["turn"]) for u in units],
                         [("1.1", "Hello there.", "ANNA", "rapid"), ("1.2", "Hi.", None, "rapid")])
        self.assertEqual(done[0].content, "ANNA: Olá.\n- Oi.")
        self.assertEqual((done[0].index, done[0].start, done[0].end),
                         (7, timedelta(seconds=1), timedelta(seconds=3.5)))
        self.assertEqual(flags, [])

    def test_wrapping_markup_is_restored_and_not_sent(self):
        units, done, flags = self.roundtrip("{\\an8}<i>Wait</i>\n<i>here.</i>", ["Espere aqui."])
        self.assertEqual(units[0]["en"], "Wait here.")
        self.assertEqual((done[0].content, flags), ("{\\an8}<i>Espere aqui.</i>", []))

    def test_inline_markup_never_becomes_unbalanced(self):
        _, done, flags = self.roundtrip("<i>Wait</i> here.", ["Espere aqui."])
        self.assertEqual(done[0].content, "Espere aqui.")
        self.assertEqual(flags, ["cue 1: markup changed"])

    def test_wordless_cue_is_kept_and_not_sent(self):
        cues, groups = subtitles.parse("1\n00:00:01,000 --> 00:00:02,000\n♪ ♪\n")
        self.assertFalse(groups[0][0]["ask"])
        self.assertEqual(subtitles.assemble(cues, groups, {})[0][0].content, "♪ ♪")

    def test_bad_input_is_rejected(self):
        for text in ("", "not subtitles", "1\n00:00:01,000 --> 00:00:02,000\nHi\n00:00:03 --> 00:00:04\nYou\n"):
            with self.subTest(text), self.assertRaises((ValueError, subtitles.srt.SRTParseError)):
                subtitles.parse(text)

    def test_save_never_replaces(self):
        path = self.dir / "out.srt"
        subtitles.save(path, "first")
        with self.assertRaises(FileExistsError):
            subtitles.save(path, "second")
        self.assertEqual(path.read_text(encoding="utf-8"), "first")
        self.assertEqual([p.name for p in self.dir.iterdir()], ["out.srt"])

    def test_save_without_hard_links(self):
        path = self.dir / "out.srt"
        with mock.patch("os.link", side_effect=PermissionError):
            subtitles.save(path, "first")
            with self.assertRaises(FileExistsError):
                subtitles.save(path, "second")
        self.assertEqual(path.read_text(encoding="utf-8"), "first")

    def test_review_flags_problems(self):
        cues = list(subtitles.srt.parse("1\n00:00:01,000 --> 00:00:02,000\n" + "a" * 43
                                        + "\n\n2\n00:00:01,500 --> 00:00:03,000\nb\n"))
        self.assertEqual(len(subtitles.review(cues)), 3)


class EngineTests(Quiet):
    payload = {"clips": [{"id": "1", "cues": [{"id": "1.1", "en": "Hello, Mara."}, {"id": "2.1", "en": "Hi."}]}]}

    def context(self, **character):
        return {"characters": [{"id": "c1", "gender": "female", "cue_ids": ["1.1"], "facts": [], **character}],
                "cues": [{"id": "1.1", "cue_ids": ["1.1"], "mode": "self", "addressee": "c1"},
                         {"id": "2.1", "cue_ids": [], "mode": "quote", "speaker": "c1"}]}

    def test_context_keeps_only_supported_claims(self):
        result = engine.check_context(self.context(name="Mara"), self.payload)
        self.assertEqual(result["characters"][0]["name"], "Mara")
        self.assertEqual(result["cues"][0]["addressee"], "c1")
        self.assertEqual((result["cues"][1]["speaker"], result["cues"][1]["mode"]), (None, "unknown"))
        self.assertIsNone(engine.check_context(self.context(name="Mar"), self.payload)["characters"][0]["name"])
        self.assertEqual(engine.check_context(self.context(cue_ids=[]), self.payload)["characters"][0]["gender"],
                         "unknown")

    def test_context_rejects_unknown_and_missing_cues(self):
        with self.assertRaises(ValueError):
            engine.check_context(self.context(cue_ids=["9.9"]), self.payload)
        reply = self.context()
        reply["cues"].pop()
        with self.assertRaises(ValueError):
            engine.check_context(reply, self.payload)

    def test_translation_ids_are_strict(self):
        good = [{"id": "1", "text": "a"}, {"id": "2", "grammar": "x", "text": " b\nc "}]
        self.assertEqual(engine.validate({"translations": good}, ["1", "2"]), {"1": "a", "2": "b c"})
        for bad in (good[:1], good + good[:1], good + [{"id": "3", "text": "c"}],
                    [good[0], {"id": "2", "text": " "}], [good[0], {"id": 2, "text": "b"}]):
            with self.subTest(bad), self.assertRaises(ValueError):
                engine.validate({"translations": bad}, ["1", "2"])

    def test_batches_are_bounded_with_nearby_context(self):
        _, groups = subtitles.parse(sample(130))
        fake = Fake()
        pt, contexts = engine.translate(groups, send=fake)
        self.assertEqual((len(pt), len(contexts), len(fake.calls)), (130, 3, 6))
        self.assertTrue(all(len(data["clips"][0]["cues"]) <= engine.BATCH for _, _, data in fake.calls))
        _, first, data = fake.calls[2]
        self.assertTrue(first.startswith(engine.CONTEXT))
        self.assertEqual((len(data["before"]), len(data["after"])), (engine.NEARBY, engine.NEARBY))
        self.assertNotIn("pt", data["before"][0])
        self.assertEqual(fake.calls[3][2]["before"][-1]["pt"], "Fala 60.1")

    def test_long_cues_also_bound_a_batch(self):
        groups = [[{"en": "x" * 4000}] for _ in range(3)]
        self.assertEqual(engine.batches(groups), [(0, 1), (1, 2), (2, 3)])

    def test_short_input_uses_the_plain_prompts(self):
        fake = Fake()
        engine.translate(subtitles.parse(sample(2))[1], send=fake)
        self.assertEqual([call[1] for call in fake.calls], [engine.CONTEXT, engine.TRANSLATE])
        self.assertNotIn("before", fake.calls[0][2])

    def test_cache_depends_on_model_and_survives_damage(self):
        groups, fake = subtitles.parse(sample(2))[1], Fake()

        def run(model):
            return engine.translate(groups, model, self.dir, fake)[0]
        first = run("a")
        self.assertEqual((run("a"), len(fake.calls)), (first, 2))
        run("b")
        self.assertEqual(len(fake.calls), 4)
        for path in self.dir.iterdir():
            path.write_text("{", encoding="utf-8")
        self.assertEqual((run("a"), len(fake.calls)), (first, 6))

    def test_invalid_reply_is_not_cached(self):
        with self.assertRaises(ValueError):
            engine.translate(subtitles.parse(sample(1))[1], cache=self.dir, send=lambda *_: {"cues": []})
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_key_comes_only_from_the_environment(self):
        with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            engine.api_key()
        with mock.patch.dict(os.environ, {engine.KEY_NAME: "bad\r\nvalue"}), self.assertRaises(ValueError) as caught:
            engine.api_key()
        self.assertNotIn("value\n", str(caught.exception))
        with mock.patch.dict(os.environ, {engine.KEY_NAME: "test-key"}):
            self.assertEqual(engine.api_key(), "test-key")

    def test_chat_rejects_incomplete_replies(self):
        def reply(reason):
            return json.dumps({"choices": [{"finish_reason": reason, "message": {"content": "{\"a\": 1}"}}]}).encode()
        with mock.patch.dict(os.environ, {engine.KEY_NAME: "test-key"}):
            with mock.patch.object(engine, "post", return_value=reply("stop")) as post:
                self.assertEqual(engine.chat("m", "i", {}), {"a": 1})
                self.assertNotIn(b"test-key", post.call_args[0][0])
            for raw in (reply("length"), b"[]", b"oops"):
                with mock.patch.object(engine, "post", return_value=raw), self.assertRaises(ValueError):
                    engine.chat("m", "i", {})


class MediaTests(Quiet):
    def test_words_become_ordered_clips(self):
        words = [[0, 400, " Hello"], [400, 900, " there."], [2000, 2400, " Second"], [2300, 2900, " line."]]
        clips = media.make_clips(words, 3)
        self.assertEqual([c["en"] for c in clips], ["Hello there.", "Second line."])
        self.assertLessEqual(clips[0]["end"], clips[1]["start"])
        self.assertLessEqual(clips[1]["end"], 3)
        self.assertEqual(media.make_clips([], 3), [])

    def test_incomplete_alignment_keeps_all_text(self):
        segment = SimpleNamespace(text=" one two three", start=1, end=2, words=[
            SimpleNamespace(start=1, end=1.2, word=" one")])
        self.assertEqual("".join(w[2] for w in media.segment_tokens(segment)), " one two three")

    def test_voice_changes_split_cues_and_stay_anonymous(self):
        clips = [{"start": 0, "end": 2, "en": "Are you ready? I am.", "words": [
            [0, 0.3, " Are"], [0.3, 0.6, " you"], [0.6, 1, " ready?"], [1.1, 1.5, " I"], [1.5, 2, " am."]]}]
        turns = [{"start": 0, "end": 1.05, "speaker": "SPEAKER_00"}, {"start": 1.05, "end": 2, "speaker": "SPEAKER_01"}]
        cues = media.build_cues(clips, turns)
        self.assertEqual([(c["en"], c["speaker"], c["turn"]) for c in cues],
                         [("Are you ready?", "SPEAKER_00", "rapid"), ("I am.", "SPEAKER_01", "rapid")])

    def test_overlap_is_flagged(self):
        clips = [{"start": 0, "end": 1, "en": "Hey", "words": [[0, 1, " Hey"]]}]
        turns = [{"start": 0, "end": 1, "speaker": "SPEAKER_00"}, {"start": 0.2, "end": 0.9, "speaker": "SPEAKER_01"}]
        cue = media.build_cues(clips, turns)[0]
        self.assertEqual((cue["turn"], cue["speaker"]), ("simultaneous", None))
        self.assertEqual(media.build_cues(clips, [])[0]["turn"], "normal")

    def test_transcription_is_cached_per_model(self):
        path = self.dir / "clip.wav"
        path.write_bytes(b"RIFF\0\0\0\0")
        clips = [{"start": 0, "end": 1, "en": "Hey", "words": [[0, 1, " Hey"]]}]
        with mock.patch.object(media, "transcribe", return_value=(clips, [])) as run:
            for model in ("small.en", "small.en", "base.en"):
                cues, groups = media.load(path, whisper=model, cache=self.dir / "cache")
        self.assertEqual(run.call_count, 2)
        self.assertEqual((cues[0].content, groups[0][0]["id"], cues[0].end), ("Hey", "1.1", timedelta(seconds=1)))

    def test_playlists_are_rejected(self):
        path = self.dir / "clip.mp4"
        path.write_text("#EXTM3U\nhttps://example.com/a.ts\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            media.load(path)


class CliTests(Quiet):
    def run_cli(self, *args):
        with mock.patch.dict(os.environ, {engine.KEY_NAME: "test-key"}), \
                mock.patch.object(engine, "chat", self.fake):
            return cli.main([*map(str, args), "--cache-dir", str(self.dir / "cache")])

    def setUp(self):
        super().setUp()
        self.fake = Fake()
        self.source, self.target = self.dir / "in.srt", self.dir / "out.srt"
        self.source.write_text(sample(3), encoding="utf-8")

    def test_translates_and_keeps_timing(self):
        evidence = self.dir / "evidence.json"
        self.assertEqual(self.run_cli(self.source, "-o", self.target, "--evidence", evidence), 0, self.err.getvalue())
        old, new = (list(subtitles.srt.parse(p.read_text(encoding="utf-8"))) for p in (self.source, self.target))
        self.assertEqual([(c.index, c.start, c.end) for c in old], [(c.index, c.start, c.end) for c in new])
        self.assertEqual(new[2].content, "Fala 3.1")
        self.assertEqual(len(json.loads(evidence.read_text(encoding="utf-8"))), 1)

    def test_existing_output_costs_nothing(self):
        self.target.write_text("mine", encoding="utf-8")
        self.assertEqual(self.run_cli(self.source, "-o", self.target), 1)
        self.assertEqual((self.target.read_text(encoding="utf-8"), self.fake.calls), ("mine", []))

    def test_option_mistakes_cost_nothing(self):
        for extra in (["--segmentation-model", "x.onnx"], ["--whisper-model", "base.en"], ["--evidence", self.target]):
            with self.subTest(extra):
                self.assertEqual(self.run_cli(self.source, "-o", self.target, *extra), 1)
        self.assertEqual(self.fake.calls, [])

    def test_missing_key_is_a_clean_error(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            code = cli.main([str(self.source), "-o", str(self.target), "--no-cache"])
        self.assertEqual(code, 1)
        self.assertIn(engine.KEY_NAME, self.err.getvalue())
        self.assertFalse(self.target.exists())

    def test_demo_is_offline_and_resolves_the_quote(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(engine, "post", side_effect=AssertionError("network")):
            self.assertEqual(cli.main(["demo", "-o", str(self.target)]), 0, self.err.getvalue())
        text = self.target.read_text(encoding="utf-8")
        self.assertEqual(text, self.out.getvalue())
        cues = list(subtitles.srt.parse(text))
        source = list(subtitles.srt.parse(demo.SOURCE))
        self.assertEqual(source[2].content, source[4].content)
        self.assertEqual((cues[2].content, cues[4].content), ("Estou pronto.", "Estou pronta."))
        self.assertEqual([(c.start, c.end) for c in cues], [(c.start, c.end) for c in source])
        self.assertIn("llustrative", self.err.getvalue())


if __name__ == "__main__":
    unittest.main()
