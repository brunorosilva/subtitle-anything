"""Offline demo: an original dialogue with prewritten replies, run through the real checks.

The same English line, "I am ready.", is first Mara quoting her brother and then Mara herself.
"""
import argparse
import sys
from pathlib import Path

from . import engine, subtitles

SOURCE = """\
1
00:00:01,000 --> 00:00:03,000
Mara, did your brother call?

2
00:00:03,200 --> 00:00:05,000
He did. He told me:

3
00:00:05,100 --> 00:00:06,600
I am ready.

4
00:00:07,000 --> 00:00:08,200
And you, Mara?

5
00:00:08,400 --> 00:00:09,900
I am ready.
"""
CONTEXT_REPLY = {
    "characters": [
        {"id": "c1", "name": "Mara", "gender": "female", "cue_ids": ["1.1", "4.1"], "facts": []},
        {"id": "c2", "name": None, "gender": "male", "cue_ids": ["1.1", "2.1"],
         "facts": [{"fact": "brother of c1", "cue_ids": ["1.1"]}]},
        {"id": "c3", "name": None, "gender": "unknown", "cue_ids": [], "facts": []}],
    "cues": [
        {"id": "1.1", "speaker": "c3", "addressee": "c1", "mode": "self", "persona": None, "cue_ids": ["1.1"]},
        {"id": "2.1", "speaker": "c1", "addressee": "c3", "mode": "self", "persona": None, "cue_ids": ["1.1", "2.1"]},
        {"id": "3.1", "speaker": "c1", "addressee": "c3", "mode": "quote", "persona": None, "cue_ids": ["2.1", "3.1"]},
        {"id": "4.1", "speaker": "c3", "addressee": "c1", "mode": "self", "persona": None, "cue_ids": ["4.1"]},
        {"id": "5.1", "speaker": "c1", "addressee": "c3", "mode": "self", "persona": None, "cue_ids": ["4.1", "5.1"]}]}
TRANSLATION_REPLY = {"translations": [
    {"id": "1.1", "grammar": "asks Mara about her brother", "text": "Mara, seu irmão ligou?"},
    {"id": "2.1", "grammar": "he = the brother; introduces a quote", "text": "Ligou. Ele me disse:"},
    {"id": "3.1", "grammar": "quote: I = the brother, masculine", "text": "Estou pronto."},
    {"id": "4.1", "grammar": "you = Mara", "text": "E você, Mara?"},
    {"id": "5.1", "grammar": "self: I = Mara, feminine", "text": "Estou pronta."}]}


def scripted(model, instructions, data):
    return TRANSLATION_REPLY if "context" in data else CONTEXT_REPLY


def main(argv=None):
    parser = argparse.ArgumentParser(prog="subtitle-anything demo", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--output", type=Path, help="also write the SRT here; never overwrites")
    args = parser.parse_args(argv)
    try:
        if args.output:
            subtitles.check_target(args.output)
        cues, groups = subtitles.parse(SOURCE)
        text = subtitles.render(subtitles.assemble(cues, groups, engine.translate(groups, send=scripted)[0])[0])
        if args.output:
            subtitles.save(args.output, text)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("Illustrative demo: original dialogue and prewritten replies; no model or network was used.\n"
          'English cues 3 and 5 are both "I am ready.": Mara quotes her brother (pronto), then speaks for '
          "herself (pronta).", file=sys.stderr)
    print(text, end="")
    return 0
