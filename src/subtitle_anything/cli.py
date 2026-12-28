"""Command line: subtitle-anything INPUT -o OUTPUT, or subtitle-anything demo."""
import argparse
import json
import os
import sys
from pathlib import Path

import srt

from . import __version__, demo, engine, media, subtitles


def positive(value):
    if (number := int(value)) < 1:
        raise ValueError
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        prog="subtitle-anything", description="Translate an English SRT, or English speech in a local audio or "
        "video file, into Brazilian Portuguese subtitles.",
        epilog='Run "subtitle-anything demo" for an offline example. Translation sends the English dialogue to '
               f"{engine.PROVIDER} and needs {engine.KEY_NAME} in the environment.")
    parser.add_argument("input", type=Path, metavar="INPUT", help="local .srt, audio or video file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="SRT to create; never overwritten")
    parser.add_argument("--model", default=engine.MODEL, help="DeepInfra model id (default: %(default)s)")
    parser.add_argument("--evidence", type=Path, metavar="JSON", help="also save the checked context analysis")
    parser.add_argument("--cache-dir", type=Path, help="default: subtitle-anything in the user cache directory")
    parser.add_argument("--no-cache", action="store_true", help="neither read nor write cached work")
    parser.add_argument("--version", action="version", version=__version__)
    group = parser.add_argument_group("audio and video input")
    group.add_argument("--whisper-model", help=f"faster-whisper name or local folder (default: {media.WHISPER})")
    group.add_argument("--device", choices=("cpu", "cuda"), help="for speech recognition (default: cpu)")
    group.add_argument("--segmentation-model", type=Path, metavar="ONNX", help="local sherpa-onnx pyannote model")
    group.add_argument("--embedding-model", type=Path, metavar="ONNX", help="local sherpa-onnx voice embedding model")
    group.add_argument("--num-speakers", type=positive, metavar="N", help="exact number of voices, if known")
    return parser


def run(args):
    targets = [args.output] + ([args.evidence] if args.evidence else [])
    for target in targets:
        subtitles.check_target(target)
    if len({target.resolve() for target in targets}) != len(targets):
        raise ValueError("--output and --evidence must be different files")
    if not args.input.is_file():
        raise ValueError(f"input must be an existing local file: {args.input}")
    engine.api_key()  # fail before a long transcription
    cache = None
    if not args.no_cache:
        cache = args.cache_dir or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "subtitle-anything"

    options = (args.whisper_model, args.device, args.segmentation_model, args.embedding_model, args.num_speakers)
    if args.input.suffix.lower() == ".srt":
        if any(options):
            raise ValueError("audio options do not apply to SRT input")
        cues, groups = subtitles.read_srt(args.input)
    else:
        cues, groups = media.load(args.input, args.whisper_model or media.WHISPER, args.device or "cpu",
                                  *options[2:], cache)
    print(f"{len(cues)} cues; at most {2 * len(engine.batches(groups))} requests to {engine.PROVIDER} "
          f"({args.model})", file=sys.stderr)
    translations, contexts = engine.translate(groups, args.model, cache)
    done, flags = subtitles.assemble(cues, groups, translations)
    subtitles.save(args.output, subtitles.render(done))
    if args.evidence:
        subtitles.save(args.evidence, json.dumps(contexts, ensure_ascii=False, indent=1) + "\n")
    flags += [f"cue {n}: voices overlap, so the text may mix speakers" for n, group in enumerate(groups, 1)
              if any(unit["turn"] == "simultaneous" for unit in group)]
    for flag in flags + subtitles.review(done):
        print(f"flag: {flag}", file=sys.stderr)
    print(f"wrote {args.output}", file=sys.stderr)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["demo"]:
        return demo.main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, OverflowError, srt.SRTParseError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; finished batches are cached unless --no-cache was used", file=sys.stderr)
        return 130
    return 0
