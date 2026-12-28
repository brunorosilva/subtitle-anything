"""Local media to timed English cues: faster-whisper, plus optional anonymous voice turns."""
import hashlib
import re
import unicodedata
from collections import Counter
from datetime import timedelta
from pathlib import Path

import srt

from . import engine
from .subtitles import make_unit, one_line

VERSION = 1  # part of every transcription cache key; bump when cue building changes
RATE, THREADS, THRESHOLD = 16000, 4, 0.5  # THRESHOLD: voice clustering when the count is unknown
WHISPER = "small.en"
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json")
MAX_EN, MAX_MS, PAUSE_MS = 72, 6000, 600  # Portuguese runs longer than English
WORD_COVER = 0.5    # a voice must cover this share of a word to claim it
CUE_COVER = 0.6     # and claim this share of a cue's word time to be its voice
MIN_TURN = 0.25     # seconds; shorter voice changes are treated as diarization jitter
MIN_OVERLAP = 0.2   # seconds two voices must coincide to count as simultaneous
RAPID_GAP = 0.3     # seconds between different voices to count as a rapid exchange
ABBREV = re.compile(r"(?:^|\s)(?:mr|mrs|ms|dr|st|vs|jr|sr|prof|sgt|capt|lt|gen|col|[a-z]|(?:[a-z]\.)+[a-z])\.$", re.I)
WEAK_END = set("the a an of to in on at and or my your his her that with for is are".split())


# ---------- words to clips ----------

def sentence_end(text):
    text = text.rstrip().rstrip("\"'”’)]»")
    return text.endswith((".", "!", "?", "…")) and not ABBREV.search(text)


def break_score(left, right):
    """Higher is a better place to break between two pieces of text."""
    score = -abs(len(left) - len(right)) / max(1, len(left) + len(right))
    if sentence_end(left):
        score += 0.5
    elif left[-1:] in tuple(",;:—"):
        score += 0.35
    return score - 0.3 if left.split()[-1:] and left.split()[-1].lower() in WEAK_END else score


def allocate(start, end, weights):
    """Divide [start, end] proportionally into consecutive, non-empty ms intervals."""
    total, n, acc, prev, out = max(1, sum(weights)), len(weights), 0, start, []
    for k, weight in enumerate(weights, 1):
        acc += weight
        stop = end if k == n else min(max(start + (end - start) * acc // total, prev + 1), end - (n - k))
        out.append((prev, stop))
        prev = stop
    return out


def segment_tokens(segment):
    """Words of one Whisper segment as [[start_ms, end_ms, token], ...]; [] if it has no speech."""
    def letters(text):
        return re.sub(r"\W", "", text)
    if not letters(segment.text):
        return []
    words = [[round(w.start * 1000), round(w.end * 1000), w.word] for w in segment.words or [] if w.word.strip()]
    if letters("".join(w[2] for w in words)) != letters(segment.text):  # incomplete alignment: spread evenly
        parts, a, b = segment.text.split(), round(segment.start * 1000), round(segment.end * 1000)
        spans = allocate(a, max(b, a + len(parts)), [len(p) for p in parts])
        words = [[x, y, " " + p] for (x, y), p in zip(spans, parts)]
    if not words[0][2].startswith(" "):
        words[0][2] = " " + words[0][2]
    return words


def fit(words, limit):
    """Make word times increasing, non-overlapping and inside [0, limit] ms; no word is dropped."""
    if len(words) > limit:
        raise ValueError(f"{len(words)} words do not fit in {limit} ms of audio")
    out, prev = [], 0
    for a, b, token in words:
        a = max(a, prev)
        prev = b = max(b, a + 1)
        out.append([a, b, token])
    for word in reversed(out):  # words past the end are pushed back, not lost
        word[1] = min(word[1], limit)
        word[0] = limit = min(word[0], word[1] - 1)
    return out


def segment_words(words):
    """Group timed words by pause, punctuation and length."""
    def text(group):
        return "".join(w[2] for w in group).strip()

    def split(group):
        if len(text(group)) <= MAX_EN and group[-1][1] - group[0][0] <= MAX_MS:
            return [group]
        spots = [i for i in range(1, len(group)) if group[i][2].startswith(" ")]
        if not spots:
            return [group]
        best = max(spots, key=lambda i: break_score(text(group[:i]), text(group[i:]))
                   + 0.6 * min(max(group[i][0] - group[i - 1][1], 0), 500) / 500)
        return split(group[:best]) + split(group[best:])
    chunks = []
    for word in words:
        if chunks and word[2].startswith(" "):
            current = chunks[-1]
            gap = word[0] - current[-1][1]
            full = gap >= 300 or current[-1][1] - current[0][0] >= 1000 or len(text(current)) >= 25
            if gap >= PAUSE_MS or (full and sentence_end(text(current))):
                chunks.append([])
        elif not chunks:
            chunks.append([])
        chunks[-1].append(word)
    return [piece for chunk in chunks for piece in split(chunk)]


def make_clips(words, duration):
    """Short clips in seconds from [[start_ms, end_ms, token], ...], within duration seconds."""
    total = int(duration * 1000)
    groups, clips = segment_words(fit(words, total)), []
    for n, group in enumerate(groups):
        start, end = group[0][0], group[-1][1]
        limit = groups[n + 1][0][0] if n + 1 < len(groups) else total
        end = max(end, min(limit, max(end + 200, start + 1000)))  # linger into the following silence
        clips.append({"start": start / 1000, "end": end / 1000,
                      "en": one_line(unicodedata.normalize("NFC", "".join(w[2] for w in group))),
                      "words": [[a / 1000, b / 1000, token] for a, b, token in group]})
    return clips


# ---------- voices ----------

def shared(a, b):
    """Seconds shared by two (start, end, ...) spans."""
    return min(a[1], b[1]) - max(a[0], b[0])


def owner(word, spans):
    """The one speaker who clearly covers this word, or None."""
    word = (word[0], max(word[1], word[0] + 0.02))
    length, cover = word[1] - word[0], Counter()
    for span in spans:
        if (seconds := shared(word, span)) > 0:
            cover[span[2]] = min(length, cover[span[2]] + seconds)
    best = cover.most_common(2)
    if not best or best[0][1] < WORD_COVER * length:
        return None
    return None if len(best) > 1 and best[1][1] > best[0][1] / 2 else best[0][0]


def whole_words(clip):
    """(words with token pieces rejoined, whether they reproduce the text)."""
    tokens = clip["words"]
    spaced = any(t[2][:1].isspace() for t in tokens[1:])
    words = []
    for start, end, text in tokens:
        if words and spaced and not text[:1].isspace():
            words[-1] = (words[-1][0], max(end, words[-1][1]), words[-1][2] + text.strip())
        else:
            words.append((start, end, text.strip()))
    return words, one_line(" ".join(w[2] for w in words)) == clip["en"]


def voice_turns(words, spans):
    """Group words into runs of one voice; unclear words and jitter join a neighbour."""
    runs = []
    for word in words:
        who = owner(word, spans)
        if runs and (who is None or runs[-1][0] in (None, who)):
            runs[-1][0] = runs[-1][0] or who
            runs[-1][1].append(word)
        else:
            runs.append([who, [word]])
    merged = []
    for who, group in runs:
        short = group[-1][1] - group[0][0] < MIN_TURN
        if merged and (short or merged[-1][0] == who
                       or merged[-1][1][-1][1] - merged[-1][1][0][0] < MIN_TURN):
            if not short:
                merged[-1][0] = who
            merged[-1][1].extend(group)
        else:
            merged.append([who, list(group)])
    return [group for _, group in merged]


def identify(words, spans):
    """The anonymous voice that claims most of the word time, else None."""
    claimed, total = Counter(), 0
    for word in words:
        length = max(word[1] - word[0], 0.02)
        total += length
        claimed[owner(word, spans)] += length
    del claimed[None]
    best = claimed.most_common(1)
    return best[0][0] if best and best[0][1] >= CUE_COVER * total else None


def build_cues(clips, turns):
    """One cue per voice turn, with an anonymous speaker and overlap or rapid-exchange flag."""
    spans, cues = [(t["start"], t["end"], t["speaker"]) for t in turns], []
    for clip in clips:
        words, mapped = whole_words(clip)
        groups = voice_turns(words, spans) if mapped and spans else [words]
        for number, group in enumerate(groups):
            start = clip["start"] if number == 0 else group[0][0]
            end = clip["end"] if number == len(groups) - 1 else group[-1][1]
            near = [(max(start, s[0]), min(end, s[1]), s[2]) for s in spans if shared((start, end), s) > 0]
            overlap = any(a[2] != b[2] and shared(a, b) >= MIN_OVERLAP
                          for i, a in enumerate(near) for b in near[:i])
            cues.append({"start": round(start, 3), "end": round(end, 3),
                         "en": clip["en"] if len(groups) == 1 else " ".join(w[2] for w in group),
                         "speaker": identify(group, spans), "turn": "simultaneous" if overlap else "normal"})
    for a, b in zip(cues, cues[1:]):
        if a["speaker"] and b["speaker"] and a["speaker"] != b["speaker"] and b["start"] - a["end"] <= RAPID_GAP:
            for cue in (a, b):
                if cue["turn"] == "normal":
                    cue["turn"] = "rapid"
    return cues


def diarize(samples, segmentation, embedding, num_speakers=None):
    """[{start, end, speaker}] with SPEAKER_00, SPEAKER_01... in order of appearance, on CPU."""
    import sherpa_onnx as so
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation)),
            num_threads=THREADS, provider="cpu"),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(embedding), num_threads=THREADS, provider="cpu"),
        clustering=so.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=THRESHOLD),
        min_duration_on=0.2,
        min_duration_off=0.0,  # bridging a speaker's pauses would invent overlap
    )
    if not config.validate():
        raise ValueError("sherpa-onnx rejected the diarization models")
    duration = len(samples) / RATE
    ids, turns = {}, []
    for s in so.OfflineSpeakerDiarization(config).process(samples).sort_by_start_time():
        turns.append({"start": round(max(0.0, s.start), 3), "end": round(min(duration, s.end), 3),
                      "speaker": f"SPEAKER_{ids.setdefault(s.speaker, len(ids)):02d}"})
    return [t for t in turns if t["start"] < t["end"]]


# ---------- loading ----------

def transcribe(path, whisper, device, segmentation, embedding, num_speakers, references=None):
    """(clips, voice turns) for the first audio track."""
    try:
        from faster_whisper import WhisperModel, decode_audio
        if segmentation:
            import sherpa_onnx  # noqa: F401  fail before the slow part
    except ImportError as error:
        extra = "speakers" if error.name == "sherpa_onnx" else "media"
        raise ValueError(f'missing optional dependency {error.name}; install "subtitle-anything[{extra}]"') from None
    try:
        samples = decode_audio(str(path), sampling_rate=RATE)
        model = WhisperModel(whisper, device=device, compute_type="int8" if device == "cpu" else "float16",
                             local_files_only=Path(whisper).is_dir())
        segments, _ = model.transcribe(
            samples, language="en", beam_size=5, word_timestamps=True, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500}, condition_on_previous_text=False)
        words = [word for segment in segments for word in segment_tokens(segment)]
        turns = diarize(samples, segmentation, embedding, num_speakers) if segmentation else []
        if references:
            from .voices import label
            turns = label(samples, turns, embedding, references)
    except Exception as error:  # PyAV, CTranslate2 and sherpa-onnx each raise their own types
        raise ValueError(f"could not process the audio ({type(error).__name__}: {error})") from error
    return make_clips(words, len(samples) / RATE), turns


def identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def checksum(path):
    value = hashlib.sha256()
    with open(path, "rb") as file:
        head = file.read(1024)
        # FFmpeg can follow network addresses in text playlists; real media has control bytes early on.
        if not any(byte < 9 or 13 < byte < 32 for byte in head):
            raise ValueError("input is a text file or playlist, not audio or video")
        value.update(head)
        while chunk := file.read(1 << 20):
            value.update(chunk)
    return value.hexdigest()


def as_subtitles(cues):
    """(English cues, one unit per cue), the same shape subtitles.parse returns."""
    subs, groups = [], []
    for n, cue in enumerate(cues, 1):
        start, end = (timedelta(milliseconds=round(cue[k] * 1000)) for k in ("start", "end"))
        subs.append(srt.Subtitle(n, start, end, cue["en"]))
        groups.append([make_unit(f"{n}.1", cue["en"], (end - start).total_seconds(),
                                 speaker=cue["speaker"], turn=cue["turn"])])
    return subs, groups


def load(path, whisper=WHISPER, device="cpu", segmentation=None, embedding=None, num_speakers=None, cache=None,
         voice_references=None):
    """Transcribe a local file, reusing the cached cues when the file, models and references are unchanged."""
    if bool(segmentation) != bool(embedding):
        raise ValueError("voice turns need both --segmentation-model and --embedding-model")
    if num_speakers and not segmentation:
        raise ValueError("--num-speakers needs the two voice models")
    if voice_references and not segmentation:
        raise ValueError("--voice-references needs the two voice models")
    voices = [segmentation, embedding] if segmentation else []
    for model in voices:
        if not model.is_file():
            raise ValueError(f"model not found: {model}")
    speech = whisper
    if (folder := Path(whisper)).is_dir():
        if missing := [name for name in MODEL_FILES if not (folder / name).is_file()]:
            raise ValueError(f"{whisper} lacks {', '.join(missing)}")
        speech = [identity(folder / name) for name in MODEL_FILES]
    parts = ["speech", VERSION, checksum(path), speech, device, list(map(identity, voices)), num_speakers]
    references = None
    if voice_references:
        from .voices import fingerprint, read_references  # voices imports this module
        references = read_references(voice_references)
        parts.append(fingerprint(references))
    key = engine.digest(parts)
    if cache and (result := engine.cached(cache, key, as_subtitles)):
        return result
    cues = build_cues(*transcribe(path, whisper, device, segmentation, embedding, num_speakers, references))
    if not cues:
        raise ValueError("no English speech found")
    if cache:
        engine.store(cache, key, cues)
    return as_subtitles(cues)
