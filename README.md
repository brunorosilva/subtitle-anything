# Subtitle Anything

Turn an English SRT, or the English speech in a local audio or video file, into Brazilian Portuguese
subtitles that know who is talking.

"I am ready." is *Estou pronta* when Mara says it about herself and *Estou pronto* when she is quoting her
brother. Subtitle Anything first works out speakers, addressees and quotations, then translates.

[Project page](https://brunorosilva.github.io/subtitle-anything/)

## Quickstart

Python 3.10 or newer, from a checkout of this repository:

```sh
pip install .
subtitle-anything demo                    # offline, no key; prints a timed SRT
subtitle-anything demo -o demo.pt-BR.srt  # also writes it
```

The demo uses an original dialogue and **prewritten replies**. It shows the format and the checks, not
model quality.

To translate, set `DEEP_INFRA_API_KEY` in your environment (no key file is read), then:

```sh
subtitle-anything episode.en.srt -o episode.pt-BR.srt
```

### Audio and video

```sh
pip install ".[media]"
subtitle-anything episode.mp4 -o episode.pt-BR.srt
```

Speech recognition uses faster-whisper on CPU with `small.en`. A model name is downloaded from Hugging Face
on first use; pass a local folder to `--whisper-model` to avoid that. `--device cuda` uses a GPU.

Optional voice turns use sherpa-onnx with two ONNX files you download yourself, a pyannote segmentation model
and a speaker embedding model (see the
[sherpa-onnx documentation](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html)):

```sh
pip install ".[speakers]"
subtitle-anything episode.mp4 -o episode.pt-BR.srt \
  --segmentation-model segmentation.onnx --embedding-model embedding.onnx
```

Voices stay anonymous (`SPEAKER_00`). They split cues where the voice changes and flag cues where voices
overlap; labels are never written into the subtitles.

## How it works

1. **Context.** The model lists characters and, for each cue, the speaker, the addressee and whether the line
   is their own, a quote or a persona. Each claim must cite cues. Names not spoken in the cited cues and
   claims without evidence are dropped.
2. **Translation.** The model resolves the grammar of each cue from that context, then translates it.
3. **Checks.** Every cue ID must come back exactly once with text; otherwise the run stops and writes
   nothing. SRT times and indexes never change. Speaker labels, dashes and enclosing markup are restored
   locally. Long lines, fast cues and overlaps are reported as `flag:` lines, not altered.

Batches hold up to 60 cues, or about 6,000 characters, plus 8 neighbouring cues on each side. `--evidence FILE.json`
saves the checked context. Existing files are never overwritten.

## Privacy

- Audio, video and voice analysis stay on your machine.
- The **English dialogue**, speaker labels and generated context are sent to DeepInfra. File names are not.
  Do not submit dialogue you may not share, and read DeepInfra's terms.
- Transcripts and model replies are cached unencrypted in `~/.cache/subtitle-anything` (or
  `$XDG_CACHE_HOME/subtitle-anything`) in files only your user can read. Delete that folder at any time, or
  use `--no-cache`.

## Cost

You pay DeepInfra for tokens; see its [pricing](https://deepinfra.com/pricing). The default model is
`Qwen/Qwen3-235B-A22B-Instruct-2507`. Each batch takes two requests, each limited to 16,384 output tokens and
never retried automatically. The maximum number of requests is printed before the first one and token usage
after each. If a run fails, run it again: valid replies are cached by model, prompt and content, so only
missing work is paid for. There is no built-in spending cap.

## Limits

- English to Brazilian Portuguese only. Review the result; the checks cannot prove a translation right.
- Speech recognition and voice turns make mistakes, most of all with overlapping voices, music and noise.
- Characters are worked out per batch, so a clue far from a line can be missed.
- Only the first audio track is used. Embedded subtitle tracks are ignored, and a track that starts late in
  its container may need its times shifted.
- Markup inside a line, such as one italic word, is dropped and flagged.

**Research, not shipped:** we have experimented with separating overlapping voices into stems and with matching
voices across episodes. Neither is in this package: it does not separate audio, name voices or remember them
between files.

## Tests

```sh
pip install -e .
python -m unittest discover -s tests
```

The tests need no network, key, media or optional dependency.
