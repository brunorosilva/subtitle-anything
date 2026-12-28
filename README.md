# Subtitle Anything

**[Try the interactive demo →](https://brunorosilva.github.io/subtitle-anything/)**

Turn an English SRT, or the English speech in a local audio or video file, into translated subtitles that
know who is talking.

"I am ready." is *Estou pronta* when Mara says it about herself and *Estou pronto* when she is quoting her
brother. Subtitle Anything first works out speakers, addressees and quotations, then translates.

The demo's speaker graph is precomputed, illustrative and annotated by hand. It explains the idea; it is not
live output or a measure of quality.

## Quickstart

Python 3.10 or newer, from a checkout of this repository:

```sh
pip install .
subtitle-anything demo                    # offline, no key; prints a timed SRT
```

This command uses an original dialogue and **prewritten replies** to show the format and the checks.

To translate, set `DEEP_INFRA_API_KEY` in your environment (no key file is read), then:

```sh
subtitle-anything episode.en.srt -o episode.pt-BR.srt
subtitle-anything episode.en.srt --target es -o episode.es.srt
```

| `--target` | Output |
| --- | --- |
| `pt-BR` (default) | Brazilian Portuguese |
| `es`, `de`, `it`, `fr` | Spanish, German, Italian, French |
| `en` | English; skips translation |

### Audio and video

```sh
pip install ".[media]"
subtitle-anything episode.mp4 -o episode.pt-BR.srt
subtitle-anything episode.mp4 --target en -o episode.en.srt   # transcribe only
```

Speech recognition uses faster-whisper on CPU with `small.en`. A model name is downloaded from Hugging Face
on first use; pass a local folder to `--whisper-model` to avoid that. `--device cuda` uses a GPU.

### Voices

Optional diarization uses sherpa-onnx with two ONNX files you download yourself, a pyannote segmentation
model and a speaker embedding model (see the
[sherpa-onnx documentation](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html)):

```sh
pip install ".[speakers]"
subtitle-anything episode.mp4 -o episode.pt-BR.srt \
  --segmentation-model segmentation.onnx --embedding-model embedding.onnx
```

This splits cues where the voice changes and flags cues where voices overlap. Voices are anonymous
(`SPEAKER_00`) unless you add `--voice-references JSON` to match them against samples you supply. See
[VOICES.md](VOICES.md).

### Overlapping speech (experimental)

`subtitle-anything-separate` is a separate command that splits overlapping voices into stems, on CPU or GPU.
The main command does not run it for you.

```sh
pip install ".[separate]"
subtitle-anything-separate --help
```

See [SEPARATION.md](SEPARATION.md) for setup and limits.

## How it works

1. **Context.** Qwen lists characters and, for each cue, the speaker, the addressee and whether the line is
   their own, a quote or a persona. Each claim must cite cues. Names not spoken in the cited cues and claims
   without evidence are dropped.
2. **Grammar and translation.** A second pass uses that context to resolve who "I", "you" and "they" are and
   the gender and number they need, then translates each cue.
3. **Checks.** Every cue ID must come back exactly once with text; otherwise the run stops and writes
   nothing. SRT times and indexes never change. Long lines, fast cues and overlaps are reported as `flag:`
   lines, not altered.

`--evidence FILE.json` saves the checked context. Existing files are never overwritten. For measurements and
how to reproduce them, see [benchmarks/README.md](benchmarks/README.md).

## Privacy and cost

- Audio, video and voice analysis stay on your machine.
- Translation sends the **English dialogue**, speaker labels and generated context to the hosted API your key
  belongs to. File names are not sent. Treat any names in a voice reference file as sent too, do not submit
  dialogue you may not share, and read the provider's terms.
- Transcripts and model replies are cached unencrypted in `~/.cache/subtitle-anything` (or
  `$XDG_CACHE_HOME/subtitle-anything`) in files only your user can read. Delete that folder at any time, or
  use `--no-cache`.
- You pay for tokens. The default model is `Qwen/Qwen3-235B-A22B-Instruct-2507`. Each batch of up to 60 cues
  takes two requests, never retried automatically. The maximum number of requests is printed first and token
  usage after each. Rerunning a failed run reuses cached replies. There is no built-in spending cap.

## Known limits

- The source must be English. Review every translation; the checks cannot prove one right.
- Speech recognition and voice detection make mistakes, most of all with overlapping voices, music and noise.
- Characters are worked out per batch, so a clue far from a line can be missed.
- Only the first audio track is used. Embedded subtitle tracks are ignored, and a track that starts late in
  its container may need its times shifted.
- Markup inside a line, such as one italic word, is dropped and flagged.

## Tests

```sh
pip install -e .
python -m unittest discover -s tests
```

The tests need no network, key, media or optional dependency.

## License

The code in this repository is under the [MIT License](LICENSE). **The license covers the code only.** It does
not cover third-party footage, dialogue or translations of that dialogue, models or dependencies, including
any shown in the demo. No rights to them are granted here; they belong to their owners and keep their own
terms.
