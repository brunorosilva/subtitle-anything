# Voice separation (experimental)

`subtitle-anything-separate` splits a short clip in which two people talk at once into two audio stems, so a
person can listen to each voice. It is a separate, optional tool: `subtitle-anything` never runs it or reads
its output.

## Use

From a checkout of this repository:

```sh
pip install ".[separate]"
ffmpeg -ss 00:12:30 -t 20 -i episode.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le clip.wav
subtitle-anything-separate clip.wav -o clip-stems
```

This creates `clip-stems/stem1.wav` and `clip-stems/stem2.wav`, both mono 16 kHz PCM16 and as long as the
input.

- The input must be a mono 16 kHz PCM16 WAV of at most 60 seconds. Anything else is rejected, not converted.
- The output directory must not exist. It appears only once everything in it is complete; a failed run leaves
  no output.
- `--device cuda` runs the network on a GPU, in FP32 as on CPU. It stops if torch sees no GPU.

### Transcripts

```sh
pip install ".[media,separate]"
subtitle-anything-separate clip.wav -o clip-stems --transcribe
```

`--transcribe` also runs English speech recognition on each stem and writes `stem1.srt` and `stem2.srt`, timed
from the start of the clip. A stem with no recognized speech gets no SRT. `--whisper-model` takes a
faster-whisper name or a local folder (default `small.en`), and `--device` applies here too.

## Model

The network is Conv-TasNet from torchaudio's `CONVTASNET_BASE_LIBRI2MIX` pipeline, trained on Libri2Mix:
artificial mixtures of two people reading English aloud. torchaudio downloads the weights on first use and
faster-whisper downloads a named model the same way. The audio itself stays on your machine.

## Limits

**For human review only.** Compare every stem and transcript with the original clip.

- It always returns two stems. With one voice, or three, the result is still two files and may be nonsense.
- Voices can leak between stems or swap partway through. Stem numbers do not identify a speaker.
- Music, effects, noise and acted speech differ from the training data, so expect worse results on them.
- The network works at 8 kHz, so stems hold nothing above 4 kHz and sound duller than the input.
- Each stem is scaled to the same peak. Relative loudness is lost, and a nearly empty stem becomes loud noise.
- Speech recognition can invent words from leakage and artifacts. A fluent transcript is not evidence that
  the separation worked.

## From Python

```python
from pathlib import Path
from subtitle_anything.separate import load_model, read_wav, separate

model = load_model("cpu")                                          # load once, reuse for many clips
first, second = separate(model, read_wav(Path("clip.wav")), "cpu")  # two int16 numpy arrays at 16 kHz
```

`separate` takes a one-dimensional float32 array of 16 kHz audio, at most 60 seconds long, and writes nothing.
