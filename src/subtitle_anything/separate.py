"""Experimental: split a short clip of two overlapping voices into two stems with Conv-TasNet.

Command line: subtitle-anything-separate INPUT.wav -o NEW_DIR. Results are for human review only; the
subtitle pipeline never uses them. numpy, torch and torchaudio are imported only when needed.
"""
import argparse
import os
import sys
import tempfile
import wave
from contextlib import suppress
from importlib.util import find_spec
from pathlib import Path

from . import media, subtitles

RATE, MODEL_RATE = 16000, 8000  # files; network
MAX_SECONDS = 60
PEAK = 26000  # of 32767, for each stem


def read_wav(path):
    """Mono 16 kHz PCM16 WAV of at most MAX_SECONDS as float32 samples in [-1, 1)."""
    import numpy as np
    if not path.is_file():
        raise ValueError(f"input must be an existing local file: {path}")
    try:
        with wave.open(str(path), "rb") as file:
            if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, RATE):
                raise ValueError("input must be a mono 16 kHz PCM16 WAV; see SEPARATION.md to convert it")
            frames = file.getnframes()
            if frames > MAX_SECONDS * RATE:
                raise ValueError(f"input is longer than {MAX_SECONDS} s; cut a shorter clip")
            data = file.readframes(frames)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"input is not a readable PCM WAV ({str(error) or 'unexpected end of file'})") from None
    if not frames:
        raise ValueError("input has no audio")
    if len(data) != 2 * frames:
        raise ValueError("input WAV is truncated")
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768


def write_wav(path, stem):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(stem.astype("<i2").tobytes())


def load_model(device="cpu"):
    """The pretrained FP32 network on device; torchaudio downloads the weights on first use."""
    import torch
    import torchaudio
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("torch sees no CUDA device")
    bundle = torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
    if bundle.sample_rate != MODEL_RATE:
        raise ValueError(f"expected a {MODEL_RATE} Hz model, not {bundle.sample_rate} Hz")
    return bundle.get_model().float().eval().to(device)


def separate(model, samples, device):
    """Two int16 arrays as long as samples (float32 mono 16 kHz); model comes from load_model(device).

    Each stem is scaled to PEAK on its own, so relative loudness is lost. Stem order carries no meaning.
    """
    import numpy as np
    import torch
    from torchaudio.functional import resample
    if samples.dtype != np.float32 or samples.ndim != 1 or not 0 < len(samples) <= MAX_SECONDS * RATE:
        raise ValueError(f"samples must be nonempty 1-D float32 audio of at most {MAX_SECONDS} s")
    if not np.isfinite(samples).all():
        raise ValueError("samples must be finite")
    with torch.inference_mode():
        mix = resample(torch.from_numpy(samples).to(device), RATE, MODEL_RATE)
        stems = model(mix[None, None])[0]
        if stems.shape[0] != 2 or not torch.isfinite(stems).all():
            raise ValueError("the model did not return two finite stems")
        stems = resample(stems, MODEL_RATE, RATE)[:, :len(samples)]
        stems = stems / stems.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) * PEAK
        first, second = stems.round().short().cpu().numpy()
    return first, second


def transcript(path, whisper, device):
    """SRT text of the English recognized in one stem, or None."""
    cues = media.build_cues(*media.transcribe(path, whisper, device, None, None, None))
    return subtitles.render(media.as_subtitles(cues)[0]) if cues else None


def publish(stage, target):
    """Move the finished directory to target, which must not exist."""
    if os.name != "posix":
        os.rename(stage, target)  # refuses an existing target
        return
    target.mkdir()  # reserve the name: a POSIX rename would silently replace an empty directory
    try:
        os.rename(stage, target)
    except BaseException:
        with suppress(OSError):
            target.rmdir()
        raise


def build_parser():
    parser = argparse.ArgumentParser(
        prog="subtitle-anything-separate", description="Experimental: split a clip of two overlapping voices "
        f"(mono 16 kHz PCM16 WAV, at most {MAX_SECONDS} s) into two stems for human review.")
    parser.add_argument("input", type=Path, metavar="INPUT", help="local WAV file")
    parser.add_argument("-o", "--output", type=Path, required=True, metavar="DIR",
                        help="directory to create; must not exist")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="default: %(default)s")
    parser.add_argument("--transcribe", action="store_true", help="also write an English SRT beside each stem")
    parser.add_argument("--whisper-model",
                        help=f"faster-whisper name or local folder for --transcribe (default: {media.WHISPER})")
    return parser


def run(args):
    subtitles.check_target(args.output)
    if args.whisper_model and not args.transcribe:
        raise ValueError("--whisper-model needs --transcribe")
    if args.transcribe and not find_spec("faster_whisper"):  # fail before the slow part
        raise ValueError('--transcribe needs faster-whisper; install "subtitle-anything[media]"')
    samples = read_wav(args.input)
    stems = separate(load_model(args.device), samples, args.device)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".separate-") as tmp:
        stage = Path(tmp) / "stems"
        stage.mkdir()
        for number, stem in enumerate(stems, 1):
            path = stage / f"stem{number}.wav"
            write_wav(path, stem)
            if args.transcribe:
                if text := transcript(path, args.whisper_model or media.WHISPER, args.device):
                    subtitles.save(path.with_suffix(".srt"), text)
                else:
                    print(f"no speech recognized in stem{number}", file=sys.stderr)
        publish(stage, args.output)
    print(f"wrote {args.output}; experimental, so review it by ear against the original", file=sys.stderr)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except ImportError as error:
        print(f'error: {error}; install "subtitle-anything[separate]"', file=sys.stderr)
        return 1
    except (OSError, ValueError, RuntimeError) as error:  # torch reports out-of-memory as RuntimeError
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; nothing was written", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
