"""Optional hints that a voice resembles a named reference turn from an earlier episode."""
import hashlib
import json
import math
import wave
from array import array
from operator import mul
from pathlib import Path

from .media import RATE, THREADS, shared
from .subtitles import one_line

MIN_SCORE = 0.6  # cosine similarity a match must reach
MARGIN = 0.1     # and its lead over every other name
MIN_SECONDS, MAX_SECONDS = 2, 30  # speech per reference turn, and per voice in the new episode
MAX_NAME = 60


def read_turn(folder, item):
    """(name, 16-bit PCM bytes) for one manifest entry."""
    if not isinstance(item, dict) or set(item) != {"name", "wav", "start", "end"}:
        raise ValueError("needs exactly name, wav, start and end")
    name, file, start, end = (item[key] for key in ("name", "wav", "start", "end"))
    name = one_line(name) if isinstance(name, str) else ""
    if not 0 < len(name) <= MAX_NAME or not name.isprintable():
        raise ValueError(f"name must be 1 to {MAX_NAME} printable characters")
    if type(start) not in (int, float) or type(end) not in (int, float) \
            or not (start >= 0 and MIN_SECONDS <= end - start <= MAX_SECONDS):
        raise ValueError(f"start and end must be seconds, {MIN_SECONDS} to {MAX_SECONDS} apart")
    if not isinstance(file, str) or Path(file).is_absolute() or not (folder / file).is_file():
        raise ValueError("wav must be an existing file, relative to the manifest")
    first, count = round(start * RATE), round(end * RATE) - round(start * RATE)
    try:
        with wave.open(str(folder / file), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE):
                raise ValueError(f"wav must be mono 16-bit PCM at {RATE} Hz")
            audio.setpos(first)
            pcm = audio.readframes(count)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"cannot read this turn from the wav ({error})") from None
    if len(pcm) != 2 * count:
        raise ValueError("turn runs past the end of the wav")
    return name, pcm


def read_references(manifest):
    """[(name, PCM bytes)] from a JSON manifest, or ValueError before any slow work."""
    items = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list) or not items:
        raise ValueError("voice references must be a nonempty JSON list")
    turns = []
    for number, item in enumerate(items, 1):
        try:
            turns.append(read_turn(manifest.parent, item))
        except ValueError as error:
            raise ValueError(f"voice reference {number}: {error}") from None
    return turns


def fingerprint(references):
    """Everything a hint depends on besides the episode and the models, for the cache key."""
    return [MIN_SCORE, MARGIN, MIN_SECONDS, MAX_SECONDS,
            [[name, hashlib.sha256(pcm).hexdigest()] for name, pcm in references]]


def unit(vector):
    """The vector at length 1; an unusable one becomes zeros, which match nothing."""
    size = math.hypot(*vector)
    return [x / size if 0 < size < math.inf else 0.0 for x in vector]


def embedder(model):
    """A function from samples to a unit embedding, using the diarization embedding model."""
    import sherpa_onnx as so
    config = so.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=THREADS, provider="cpu")
    if not config.validate():
        raise ValueError("sherpa-onnx rejected the embedding model")
    extractor = so.SpeakerEmbeddingExtractor(config)

    def embed(samples):
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=RATE, waveform=samples)
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise ValueError("too little speech for a voice embedding")
        return unit(extractor.compute(stream))
    return embed


def alone(samples, turns, speaker):
    """Speech from turns no other voice overlaps, longest first; [] if there is too little."""
    others = [(t["start"], t["end"]) for t in turns if t["speaker"] != speaker]
    spans = [(t["start"], t["end"]) for t in turns if t["speaker"] == speaker]
    speech, limit = [], MAX_SECONDS * RATE
    for span in sorted(spans, key=lambda s: s[0] - s[1]):
        if len(speech) < limit and not any(shared(span, other) > 0 for other in others):
            speech += map(float, samples[round(span[0] * RATE):round(span[1] * RATE)][:limit])
    return speech[:limit] if len(speech) >= MIN_SECONDS * RATE else []


def match(voice, known):
    """The name whose voice is close and clearly closest, or None."""
    ranked = sorted(((sum(map(mul, voice, other)), name) for name, other in known.items()), reverse=True)
    score, name = ranked[0]
    return name if score >= MIN_SCORE and (len(ranked) == 1 or score - ranked[1][0] >= MARGIN) else None


def label(samples, turns, model, references):
    """The turns, with an uncertain name hint after the id of each voice that matches."""
    embed, vectors, labels = embedder(model), {}, {}
    for name, pcm in references:
        vectors.setdefault(name, []).append(embed([x / 32768 for x in array("h", pcm)]))
    known = {name: unit([sum(axis) for axis in zip(*group)]) for name, group in vectors.items()}
    for speaker in {t["speaker"] for t in turns}:
        if (speech := alone(samples, turns, speaker)) and (name := match(embed(speech), known)):
            labels[speaker] = f"{speaker} (uncertain voice match: {name})"
    return [{**t, "speaker": labels.get(t["speaker"], t["speaker"])} for t in turns]
