"""Offline tests for --target and --voice-references."""
import os
import unittest
from pathlib import Path
from unittest import mock

from subtitle_anything import cli, engine, media, subtitles
from test_subtitle_anything import Fake, Quiet, sample

TRANSLATED = {"es": "Spanish", "de": "German", "it": "Italian", "fr": "French"}
# Released wording. Cached replies are keyed by it, so changing it makes users pay again.
PORTUGUESE = """\
Translate every clips[].cues[].en into natural, colloquial, concise spoken Brazilian Portuguese.
context holds an earlier analysis of the same cues: characters with supporting cue_ids, and for each cue
its speaker, addressee and mode. It may be wrong or unknown; the dialogue decides.
Work through each cue in two steps. First resolve the grammar: who "I", "you", "it" and "they" are, the
gender and number they require, whether the line is the speaker's own or a quote or persona, and any idiom.
Then translate from that resolution. Agree with the person being voiced: in a quote or persona, "I" is the
one quoted or imitated, not the speaker. Where gender is unknown, use neutral phrasing.
Return only a JSON object, with every cue id exactly once and nonempty text:
{"translations": [{"id": "...", "grammar": "<brief resolution>", "text": "<Portuguese>"}]}
Do not merge, split or move cues, and do not add speaker labels or dashes. Keep each idiom's meaning,
humour and force with an equivalent Brazilian expression, never word for word. Keep negation, irony and
register, and use você and recurring terms consistently. Keep names as spoken; never add a name that the
cue does not say, and never put character ids or context notes in the text. If the English is misheard,
translate the evident meaning without inventing content. max_chars is a reading-speed target; meaning
comes first."""


class EngineLanguageTests(Quiet):
    def prompts_sent(self, count=2, **options):
        fake = Fake()
        engine.translate(subtitles.parse(sample(count))[1], send=fake, **options)
        return fake.calls

    def test_portuguese_stays_the_default_with_its_released_prompts(self):
        self.assertEqual(engine.TRANSLATE, engine.INPUT + PORTUGUESE)
        for options in ({}, {"target": "pt-BR"}):
            with self.subTest(options):
                self.assertEqual([call[1] for call in self.prompts_sent(**options)],
                                 [engine.CONTEXT, engine.TRANSLATE])

    def test_portuguese_keeps_its_released_cache_keys(self):
        fake = Fake()
        engine.translate(subtitles.parse(sample(2))[1], cache=self.dir, send=fake)
        keys = {engine.digest([engine.PROVIDER, engine.HOST, engine.ENDPOINT, engine.OPTIONS, *call])
                for call in fake.calls}
        self.assertEqual({path.stem for path in self.dir.iterdir()}, keys)

    def test_both_passes_name_the_target_and_nothing_portuguese(self):
        for target, name in TRANSLATED.items():
            for call in self.prompts_sent(target=target):
                with self.subTest(target, final="context" in call[2]):
                    self.assertIn(f"into {name}" if "context" not in call[2] else f"spoken {name}.", call[1])
                    for word in ("Portuguese", "Brazil", "você", "$"):
                        self.assertNotIn(word, call[1])

    def test_both_passes_explain_agreement_and_address(self):
        expected = {"es": ("Estoy listo", "Estoy lista", "usted"), "fr": ("Je suis prêt", "Je suis prête", "vous"),
                    "it": ("Sono pronto", "Sono pronta", "Lei"), "de": ("Arzt", "Ärztin", "Sie")}
        for target, words in expected.items():
            for call in self.prompts_sent(target=target):
                for word in words:
                    with self.subTest(target, word=word, final="context" in call[2]):
                        self.assertIn(word, call[1])

    def test_reply_format_is_the_same_for_every_target(self):
        for target in TRANSLATED:
            context, translation = (call[1] for call in self.prompts_sent(target=target))
            with self.subTest(target):
                self.assertTrue(context.startswith(engine.CONTEXT))
                self.assertTrue(translation.startswith(engine.INPUT))
                self.assertIn('{"translations": [{"id": "...", "grammar": "<brief resolution>", "text": "<',
                              translation)

    def test_earlier_translations_are_labelled_with_their_language(self):
        for target, field in (("pt-BR", "pt"), ("es", "es"), ("de", "de")):
            _, prompt, data = self.prompts_sent(130, target=target)[3]
            with self.subTest(target):
                self.assertEqual(data["before"][-1][field], "Fala 60.1")
                self.assertEqual(set(data["before"][-1]), {"en", "speaker", field})
                self.assertIn(f"translation in {field}.", prompt)

    def test_targets_do_not_share_cached_work(self):
        groups = subtitles.parse(sample(2))[1]
        fakes = {target: Fake() for target in ("pt-BR", *TRANSLATED)}
        for _ in range(2):
            for target, fake in fakes.items():
                engine.translate(groups, cache=self.dir, send=fake, target=target)
        self.assertEqual({target: len(fake.calls) for target, fake in fakes.items()}, dict.fromkeys(fakes, 2))
        self.assertEqual(len(list(self.dir.iterdir())), 2 * len(fakes))

    def test_cache_key_holds_the_target_even_if_prompts_match(self):
        send = mock.Mock(return_value={"a": 1})
        for target in ("pt-BR", "es", "fr", "es"):
            engine.ask(send, "model", "same", {}, lambda reply: reply, self.dir, target)
        self.assertEqual(send.call_count, 3)

    def test_english_returns_the_source_without_a_request(self):
        groups = subtitles.parse(sample(2) + "3\n00:00:05,000 --> 00:00:06,000\n♪ ♪\n")[1]
        send = mock.Mock(side_effect=AssertionError("provider"))
        self.assertEqual(engine.translate(groups, cache=self.dir, send=send, target="en"),
                         ({"1.1": "Line number 1", "2.1": "Line number 2"}, []))
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_unknown_target_is_rejected_before_a_request(self):
        send = mock.Mock(side_effect=AssertionError("provider"))
        with self.assertRaises(ValueError):
            engine.translate(subtitles.parse(sample(1))[1], send=send, target="xx")


class CliLanguageTests(Quiet):
    def setUp(self):
        super().setUp()
        self.fake = Fake()
        self.source, self.clip, self.target = (self.dir / name for name in ("in.srt", "clip.mp4", "out.srt"))
        self.source.write_text(sample(3), encoding="utf-8")
        self.clip.write_bytes(b"\0")

    def run_cli(self, source, *args):
        with mock.patch.dict(os.environ, {engine.KEY_NAME: "test-key"}), \
                mock.patch.object(engine, "chat", self.fake):
            return cli.main([*map(str, (source, "-o", self.target, *args)), "--cache-dir", str(self.dir / "cache")])

    def run_english(self, source, *args):
        """--target en with no key and a provider that fails the test if touched."""
        broken = {name: mock.Mock(side_effect=AssertionError(name)) for name in ("api_key", "chat", "post")}
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.multiple(engine, **broken):
            return cli.main([*map(str, (source, "-o", self.target, "--target", "en", *args)), "--no-cache"])

    def contents(self):
        return [cue.content for cue in subtitles.srt.parse(self.target.read_text(encoding="utf-8"))]

    def speech(self, text="Hey."):
        return media.as_subtitles([{"start": 0, "end": 4, "en": text, "speaker": None, "turn": "normal"}])

    def test_default_target_is_brazilian_portuguese(self):
        self.assertEqual(self.run_cli(self.source), 0, self.err.getvalue())
        self.assertEqual([call[1] for call in self.fake.calls], [engine.CONTEXT, engine.TRANSLATE])

    def test_every_translated_target_reaches_the_prompts(self):
        for target, name in TRANSLATED.items():
            with self.subTest(target):
                self.fake.calls.clear()
                self.assertEqual(self.run_cli(self.source, "--target", target), 0, self.err.getvalue())
                self.assertEqual(self.contents(), ["Fala 1.1", "Fala 2.1", "Fala 3.1"])
                self.assertEqual([name in call[1] for call in self.fake.calls], [True, True])
                self.target.unlink()

    def test_unknown_target_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_cli(self.source, "--target", "xx")
        self.assertEqual((caught.exception.code, self.fake.calls), (2, []))

    def test_english_srt_is_kept_as_written_without_key_or_provider(self):
        long = "This line is much longer than forty-two characters and stays so."
        first = f"<i>Wait</i> here.\n- ANNA: {long}"
        self.source.write_text(f"7\n00:00:01,000 --> 00:00:03,500\n{first}\n\n\n\n"
                               "9\n00:00:04,000 --> 00:00:05,000\nBye.\n", encoding="utf-8")
        self.assertEqual(self.run_english(self.source), 0, self.err.getvalue())
        self.assertEqual(self.contents(), [first, "Bye."])
        old, new = (list(subtitles.srt.parse(p.read_text(encoding="utf-8"))) for p in (self.source, self.target))
        self.assertEqual([(c.index, c.start, c.end) for c in new], [(c.index, c.start, c.end) for c in old])
        self.assertNotIn("markup changed", self.err.getvalue())

    def test_english_media_is_transcribed_and_wrapped_without_provider(self):
        text = "This sentence is much longer than one subtitle line."
        with mock.patch.object(media, "load", return_value=self.speech(text)):
            self.assertEqual(self.run_english(self.clip), 0, self.err.getvalue())
        content, = self.contents()
        self.assertEqual((content.replace("\n", " "), content.count("\n")), (text, 1))

    def test_english_never_replaces_a_file(self):
        self.target.write_text("mine", encoding="utf-8")
        self.assertEqual(self.run_english(self.source), 1)
        self.assertEqual(self.target.read_text(encoding="utf-8"), "mine")

    def test_english_has_no_evidence_to_save(self):
        evidence = self.dir / "evidence.json"
        self.assertEqual(self.run_english(self.source, "--evidence", evidence), 1)
        self.assertIn("--evidence", self.err.getvalue())
        self.assertFalse(self.target.exists() or evidence.exists())

    def test_voice_references_reach_media_only_when_given(self):
        voices = ("--segmentation-model", "s.onnx", "--embedding-model", "e.onnx")
        common = (self.clip, media.WHISPER, "cpu", Path("s.onnx"), Path("e.onnx"), None, self.dir / "cache")
        for extra, keywords in (((), {}), (("--voice-references", "refs"), {"voice_references": Path("refs")})):
            with self.subTest(extra), mock.patch.object(media, "load", return_value=self.speech()) as load:
                self.assertEqual(self.run_cli(self.clip, *voices, *extra), 0, self.err.getvalue())
                load.assert_called_once_with(*common, **keywords)
                self.target.unlink()

    def test_voice_references_need_both_voice_models(self):
        for models in ((), ("--segmentation-model", "s.onnx"), ("--embedding-model", "e.onnx")):
            with self.subTest(models), mock.patch.object(media, "load") as load:
                self.assertEqual(self.run_cli(self.clip, "--voice-references", "refs", *models), 1)
                load.assert_not_called()
        self.assertIn("--voice-references needs", self.err.getvalue())
        self.assertEqual(self.fake.calls, [])

    def test_voice_references_do_not_apply_to_srt(self):
        self.assertEqual(self.run_cli(self.source, "--voice-references", "refs"), 1)
        self.assertIn("audio options", self.err.getvalue())
        self.assertEqual(self.fake.calls, [])


if __name__ == "__main__":
    unittest.main()
