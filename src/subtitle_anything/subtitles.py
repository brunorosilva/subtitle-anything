"""SRT parsing, speaker turns, markup, layout checks and non-clobbering writes."""
import os
import re
import secrets
import sys
from collections import Counter

import srt

MAX_LINE, MAX_LINES, MAX_CPS = 42, 2, 17
ONE_TAG = r"(?:</?[A-Za-z][^>]*>|\{\\[^}]*\})"
TAG = re.compile(ONE_TAG)
HTML = re.compile(r"</?[A-Za-z][^>]*>")
HEAD = re.compile(rf"(?:{ONE_TAG}\s*)*")
TAIL = re.compile(rf"(?:\s*{ONE_TAG})*$")
ITALIC_JOIN = re.compile(r"</i>\s*<i>", re.I)  # italics closed and reopened at a line break
DASH = re.compile(rf"{ONE_TAG}*\s*([-–—](?![-–—])\s*)?")
UPPER = r"[^\W\d_a-zß-öø-ÿ]"
LABEL = re.compile(
    rf"({UPPER}[\w.'’-]*(?: (?:{UPPER}|[#\d])[\w.'’-]*){{0,3}}(?: ?\([^)]*\))?):(?=\s|<|$)\s*")
NOT_NAMES = set("""answer attention caution danger example look listen note question remember reminder
result rule update warning""".split())


def one_line(text):
    return " ".join(text.split())


def visible(text):
    return len(TAG.sub("", text))


def split_marker(line):
    """Split a leading speaker marker ("- ", "ANNA: ", "<i>-JOHN: ") from its text."""
    dash = DASH.match(line)
    rest = line[dash.end():]
    label = LABEL.match(rest)
    if label and label[1].lower() not in NOT_NAMES:
        return dash[0] + label[0], rest[label.end():]
    return (dash[0], rest) if dash[1] else ("", line)


def make_unit(ident, en, seconds, share=1.0, speaker=None, turn="normal", marker="", head="", tail=""):
    """One translatable turn. marker, head and tail are re-added locally and never sent."""
    return {"id": ident, "en": en, "turn": turn, "speaker": speaker,
            "max_chars": max(1, int(seconds * MAX_CPS * share)),
            "marker": marker, "head": head, "tail": tail, "ask": any(map(str.isalpha, en))}


def parse_units(number, cue):
    """One unit per speaker turn; unmarked lines continue the previous turn."""
    turns = []
    for line in filter(None, map(str.strip, cue.content.splitlines())):
        marker, text = split_marker(line)
        if marker or not turns:
            turns.append([marker, text])
        else:
            turns[-1][1] = f"{turns[-1][1]} {line}".strip()
    parts = []
    for marker, text in turns:
        text = ITALIC_JOIN.sub(" ", text)
        head = HEAD.match(text)[0]
        tail = TAIL.search(text, len(head))
        label = TAG.sub("", marker).strip()
        speaker = label.lstrip("-–— ")[:-1].strip() if label.endswith(":") else None
        parts.append((one_line(TAG.sub("", text[len(head):tail.start()])), speaker, marker, head, tail[0]))
    total = sum(len(part[0]) for part in parts) or 1
    seconds = (cue.end - cue.start).total_seconds()
    return [make_unit(f"{number}.{n}", en, seconds, len(en) / total, speaker,
                      "rapid" if len(parts) > 1 else "normal", marker, head, tail)
            for n, (en, speaker, marker, head, tail) in enumerate(parts, 1)]


def parse(text):
    """(cues, units of each cue) from SRT text, or an error before anything is spent."""
    cues = list(srt.parse(text.replace("\r\n", "\n").replace("\r", "\n")))
    if not cues or any(cue.index is None for cue in cues):
        raise ValueError("input has no cues or a cue without an index")
    for number, cue in enumerate(cues, 1):
        if re.search(r"\d\s*-+>", cue.content):
            raise ValueError(f"malformed timing line inside cue {number}")
    render([srt.Subtitle(c.index, c.start, c.end, one_line(c.content), c.proprietary) for c in cues])
    return cues, [parse_units(number, cue) for number, cue in enumerate(cues, 1)]


def read_srt(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
        print("warning: SRT is not UTF-8; read as Windows-1252", file=sys.stderr)
    return parse(text)


def wrap(text):
    """Balance a single speaker's text over two lines when it exceeds one."""
    words = text.split(" ")
    if visible(text) <= MAX_LINE or len(words) == 1:
        return text
    splits = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
    return "\n".join(min(splits, key=lambda pair: max(map(visible, pair))))


def tags(text):
    return Counter(TAG.findall(ITALIC_JOIN.sub(" ", text)))


def balanced(text):
    return Counter(map(str.lower, re.findall(r"<([A-Za-z]+)", text))) \
        == Counter(map(str.lower, re.findall(r"</([A-Za-z]+)", text)))


def assemble(cues, groups, translations):
    """(translated cues with the original index and times, markup flags)."""
    done, flags = [], []
    for number, (cue, group) in enumerate(zip(cues, groups), 1):
        lines = []
        for unit in group:
            text = one_line(TAG.sub("", translations[unit["id"]])) if unit["ask"] else unit["en"]
            gap = " " if unit["marker"].endswith(":") else ""
            lines.append((unit["marker"] + gap + unit["head"] + text + unit["tail"]).rstrip())
        content = "\n".join(lines)
        if tags(content) != tags(cue.content):
            flags.append(f"cue {number}: markup changed")
            if not balanced(content):
                content = HTML.sub("", content)
        content = wrap(content) if len(lines) == 1 else content
        done.append(srt.Subtitle(cue.index, cue.start, cue.end, content, cue.proprietary))
    return done, flags


def as_written(cues):
    """The source cues with their own markup and line breaks, minus blank lines, which SRT cannot hold."""
    return [srt.Subtitle(cue.index, cue.start, cue.end,
                         "\n".join(line for line in cue.content.split("\n") if line.strip()), cue.proprietary)
            for cue in cues]


def review(cues):
    """Flag, never alter, timing and readability problems. Numbers are positions in the file."""
    flags, latest = [], None
    for number, cue in enumerate(cues, 1):
        lines = cue.content.splitlines()
        seconds = (cue.end - cue.start).total_seconds()
        if latest is not None and cue.start < latest:
            flags.append(f"cue {number}: overlaps an earlier cue")
        latest = cue.end if latest is None else max(latest, cue.end)
        flags += [f"cue {number}: line of {visible(line)} chars (max {MAX_LINE})"
                  for line in lines if visible(line) > MAX_LINE]
        if len(lines) > MAX_LINES:
            flags.append(f"cue {number}: {len(lines)} lines (max {MAX_LINES})")
        if seconds <= 0:
            flags.append(f"cue {number}: non-positive duration")
        elif (cps := sum(map(visible, lines)) / seconds) > MAX_CPS:
            flags.append(f"cue {number}: {cps:.1f} chars/s (max {MAX_CPS})")
    return flags


def render(cues):
    text = srt.compose(cues, reindex=False)
    if list(srt.parse(text)) != cues:
        raise ValueError("subtitles do not survive an SRT round trip")
    return text


def check_target(path):
    """Fail early if path cannot be created without replacing something."""
    if os.path.lexists(path):
        raise ValueError(f"output already exists: {path}")
    if not path.parent.is_dir():
        raise ValueError(f"no such directory: {path.parent}")


def save(path, text):
    """Create path with the full text; FileExistsError if anything is already there."""
    tmp = path.parent / f".subtitle-{secrets.token_hex(8)}.tmp"
    try:
        with open(tmp, "x", encoding="utf-8", newline="\n") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise
        except OSError:  # no hard links here: reserve the name, then replace our own placeholder
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
            try:
                os.replace(tmp, path)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)
