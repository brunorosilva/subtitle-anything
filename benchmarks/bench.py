#!/usr/bin/env python3
"""Time the local speech stages on one short clip. See README.md for setup.

Whisper always runs on CUDA float16. The profile places the other two models:
  cpu     diarization and separation on CPU (baseline)
  hybrid  diarization on CPU, separation on CUDA
  cuda    diarization and separation on CUDA

Stages run one after another. Trial 0 is the first run after loading and is reported apart from the
medians. The JSON holds timings, counts and versions: no transcript and no file paths.
"""
import argparse
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"  # before anything imports huggingface_hub

import numpy as np  # noqa: E402

from subtitle_anything import media  # noqa: E402

MAX_SECONDS = 60
PROFILES = {"cpu": ("cpu", "cpu"), "hybrid": ("cpu", "cuda"), "cuda": ("cuda", "cuda")}  # diarization, separation
PACKAGES = ("torch", "torchaudio", "faster-whisper", "ctranslate2", "sherpa-onnx")


def no_network(*_, **__):
    raise RuntimeError("network access is disabled in this benchmark; precache the models (see README.md)")


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def cuda_provider_libs():
    """Names of the ONNX Runtime CUDA provider libraries mapped into this process (Linux only)."""
    lines = Path("/proc/self/maps").read_text().splitlines()
    return sorted({Path(line.split(maxsplit=5)[5]).name for line in lines if "onnxruntime_providers_cuda" in line})


def decode(path):
    """First audio track as 16 kHz mono float32. ffmpeg may only open local files."""
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-i", f"file:{path}",
         "-map", "0:a:0", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(media.RATE), "-f", "s16le", "pipe:1"],
        stdout=subprocess.PIPE)
    if done.returncode or not done.stdout:
        sys.exit("error: ffmpeg could not decode an audio track from the input")
    return to_float(np.frombuffer(done.stdout, dtype="<i2"))


def to_float(samples):
    return samples.astype(np.float32) / 32768


def load_diarizer(segmentation, embedding, provider):
    """Same settings as media.diarize, except for the provider."""
    import sherpa_onnx as so
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation)),
            num_threads=media.THREADS, provider=provider),
        embedding=so.SpeakerEmbeddingExtractorConfig(
            model=str(embedding), num_threads=media.THREADS, provider=provider),
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=media.THRESHOLD),
        min_duration_on=0.2, min_duration_off=0.0)
    if not config.validate():
        sys.exit("error: sherpa-onnx rejected the diarization models")
    return so.OfflineSpeakerDiarization(config)


def diarize(diarizer, samples):
    return [{"start": s.start, "end": s.end, "speaker": f"SPEAKER_{s.speaker:02d}"}
            for s in diarizer.process(samples).sort_by_start_time()]


def recognize(whisper, samples):
    """Timed words, with the same options as media.transcribe. Segments are lazy, so consume them here."""
    segments, _ = whisper.transcribe(
        samples, language="en", beam_size=5, word_timestamps=True, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500}, condition_on_previous_text=False)
    return [word for segment in segments for word in media.segment_tokens(segment)]


def assemble(words, turns, seconds):
    return media.build_cues(media.make_clips(words, seconds), turns)


def positive(value):
    if (number := int(value)) < 1:
        raise ValueError
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help=f"local audio or video, at most {MAX_SECONDS} seconds")
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--whisper", type=Path, required=True, metavar="DIR", help="local faster-whisper model folder")
    parser.add_argument("--segmentation", type=Path, required=True, metavar="ONNX", help="pyannote segmentation model")
    parser.add_argument("--embedding", type=Path, required=True, metavar="ONNX", help="speaker embedding model")
    parser.add_argument("--trials", type=positive, default=5, metavar="N", help="warm trials (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, required=True, metavar="JSON", help="never overwritten")
    args = parser.parse_args()
    needed = [args.input, args.segmentation, args.embedding, *(args.whisper / name for name in media.MODEL_FILES)]
    if missing := [str(path) for path in needed if not path.is_file()]:
        parser.error("missing files: " + ", ".join(missing))
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing folder")
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg is not on PATH")
    return args


def main():
    args = parse_args()
    if len(decode(args.input)) > MAX_SECONDS * media.RATE:
        sys.exit(f"error: input is longer than {MAX_SECONDS} seconds")
    socket.socket.connect = socket.socket.connect_ex = no_network
    socket.create_connection = socket.getaddrinfo = no_network

    started = perf_counter()
    import torch  # first: its CUDA libraries can then serve sherpa-onnx too
    import torchaudio
    import sherpa_onnx  # noqa: F401
    from faster_whisper import WhisperModel
    from subtitle_anything.separate import separate
    loads = {"imports": perf_counter() - started}
    if not torch.cuda.is_available():
        sys.exit("error: torch sees no CUDA device; every profile runs Whisper on CUDA")

    def timed(record, name, function, *values):
        torch.cuda.synchronize()
        start = perf_counter()
        result = function(*values)
        torch.cuda.synchronize()
        record[name] = perf_counter() - start
        return result

    diarization_device, separation_device = PROFILES[args.profile]
    diarizer = timed(loads, "diarization", load_diarizer, args.segmentation, args.embedding, diarization_device)
    libs = None
    if sys.platform == "linux":
        libs = cuda_provider_libs()  # now, before anything else could load the provider
        if diarization_device == "cuda" and not libs:
            sys.exit("error: the ONNX Runtime CUDA provider is not loaded, so sherpa-onnx fell back to CPU")
    elif diarization_device == "cuda":
        print("warning: cannot verify that sherpa-onnx uses CUDA on this system", file=sys.stderr)
    whisper = timed(loads, "whisper", lambda: WhisperModel(
        str(args.whisper), device="cuda", compute_type="float16", local_files_only=True))
    separator = timed(loads, "separation", lambda: torchaudio.pipelines.CONVTASNET_BASE_LIBRI2MIX
                      .get_model().float().eval().to(separation_device))

    trials = []
    for n in range(args.trials + 1):
        times = {}
        begin = perf_counter()
        samples = timed(times, "decode", decode, args.input)
        seconds = len(samples) / media.RATE
        words = timed(times, "whisper", recognize, whisper, samples)
        turns = timed(times, "diarization", diarize, diarizer, samples)
        cues = timed(times, "assembly", assemble, words, turns, seconds)
        first, second = timed(times, "separation", separate, separator, samples, separation_device)
        stems = timed(times, "stems_asr", lambda: [recognize(whisper, to_float(s)) for s in (first, second)])
        times["total"] = perf_counter() - begin
        trials.append({"seconds": times, "counts": {
            "words": len(words), "turns": len(turns), "voices": len({t["speaker"] for t in turns}),
            "cues": len(cues), "stem_words": [len(stem) for stem in stems]}})
        print(f"{'warm ' if n else 'first'} " + " ".join(f"{k}={v:.3f}" for k, v in times.items()), flush=True)

    median = {name: statistics.median(t["seconds"][name] for t in trials[1:]) for name in trials[0]["seconds"]}
    report = {
        "profile": args.profile, "audio_seconds": seconds, "warm_trials": args.trials,
        "devices": {"whisper": f"{whisper.model.device} {whisper.model.compute_type}",
                    "diarization": diarization_device, "separation": separation_device},
        "onnx_cuda_provider_libs": libs, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "torch_threads": torch.get_num_threads(), "diarization_threads": media.THREADS,
        "python": platform.python_version(), "packages": {name: package_version(name) for name in PACKAGES},
        "load_seconds": loads, "first": trials[0], "warm": trials[1:], "warm_median_seconds": median}
    with open(args.output, "x", encoding="utf-8") as file:
        file.write(json.dumps(report, indent=1) + "\n")
    print("median " + " ".join(f"{k}={v:.3f}" for k, v in median.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
