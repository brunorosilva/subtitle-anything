# Local speech benchmark

`bench.py` times the local stages on your own clip of at most 60 seconds: decoding, Whisper on the full mix,
diarization, cue assembly, ConvTasNet separation, then Whisper on both separated stems. Stages run one after
another. It does not translate anything.

| `--profile` | Whisper | Diarization | Separation |
|---|---|---|---|
| `cpu` (baseline) | CUDA float16 | CPU | CPU |
| `hybrid` | CUDA float16 | CPU | CUDA |
| `cuda` | CUDA float16 | CUDA | CUDA |

Every profile needs an NVIDIA GPU. faster-whisper's small voice activity filter runs on CPU in all three.

## Setup

You need `ffmpeg`, PyTorch with CUDA, a torchaudio that includes `CONVTASNET_BASE_LIBRI2MIX`, and, from the
repository root, `pip install ".[speakers]"`. The `cuda` profile also needs a CUDA build of sherpa-onnx; see its
[install page](https://k2-fsa.github.io/sherpa/onnx/python/install.html).

No model is bundled. Download them once, while online:

```sh
python -c "from faster_whisper import download_model; download_model('large-v3', output_dir='models/large-v3')"
python -c "from torchaudio.pipelines import CONVTASNET_BASE_LIBRI2MIX as b; b.get_model()"
```

Get the pyannote segmentation and speaker embedding ONNX files from the
[sherpa-onnx documentation](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html).

## Run

```sh
python benchmarks/bench.py clip.mp4 --profile cuda --whisper models/large-v3 \
  --segmentation segmentation.onnx --embedding embedding.onnx -o cuda.json
```

Python network connections are blocked during the run, so a model that is not cached is an error, not a
download. On Linux, the `cuda` profile stops if sherpa-onnx did not load the ONNX Runtime CUDA provider.
Elsewhere it only warns.

The JSON has load times, the first trial, each warm trial (`--trials`, default 5), warm medians, counts and
versions. It has no transcript and no file paths. CUDA is synchronized around every timing.

## Observed in our lab

These numbers come from an earlier internal script, **not from `bench.py`**: one 23-second MP4 on an RTX 4090
laptop, in seconds, excluding model loading.

| Stage | Baseline | All CUDA |
|---|---:|---:|
| Whisper large-v3 (CUDA in both) | 1.826 | 1.294 |
| Diarization, pyannote segmentation 3.0 + TitaNet Small | 0.912 | 0.999 |
| ConvTasNet separation | 2.946 | 0.227 |
| Whisper on both stems (CUDA in both) | 2.067 | 1.444 |
| **Total** | **7.240** (3 warm trials) | **3.995** (5 warm trials) |

- Totals include decoding and local assembly with cached translations. Rows are separate medians, so they do
  not add up to the total.
- Whisper used the same device in both columns, so its difference is not a gain from moving it to the GPU.
- Diarization was slightly slower on CUDA for this clip, which is why `hybrid` exists.
- Remote context and translation took 89.16 s in a separate run. They are not in the totals and were not rerun.

This is one short example, not a speed guarantee.
