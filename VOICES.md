# Matching voices across episodes

Optional. You supply short, clean turns of named speakers from earlier episodes. When a voice in the new
episode clearly resembles one of them, the translator is told so, as an uncertain hint.

## Usage

Voice references need both voice models. Install the extra and download the ONNX files as described in the
[README](README.md#audio-and-video). Use a TitaNet embedding model, such as `nemo_en_titanet_small.onnx`; the
same file is used to separate the voices and to compare them.

1. Convert the earlier episode's audio to mono, 16 kHz, 16-bit PCM WAV:

   ```sh
   ffmpeg -i s01e01.mp4 -map 0:a:0 -ac 1 -ar 16000 -c:a pcm_s16le refs/s01e01.wav
   ```

2. List turns in a UTF-8 JSON file, here `refs/voices.json`:

   ```json
   [
     {"name": "Mara", "wav": "s01e01.wav", "start": 62.4, "end": 67.9},
     {"name": "Mara", "wav": "s01e01.wav", "start": 310.0, "end": 316.5},
     {"name": "Léo", "wav": "s01e01.wav", "start": 71.2, "end": 78.0}
   ]
   ```

   - `wav` is relative to the JSON file; absolute paths are rejected.
   - `start` and `end` are seconds in that WAV, 2 to 30 seconds apart.
   - `name` is at most 60 characters. Spell it the same way every time; turns with the same name are averaged.
   - All four fields are required and no others are allowed.

3. Translate the new episode:

   ```sh
   subtitle-anything s01e02.mp4 -o s01e02.pt-BR.srt \
     --segmentation-model segmentation.onnx --embedding-model nemo_en_titanet_small.onnx \
     --voice-references refs/voices.json
   ```

Choose turns where one person speaks normally, with no music, noise or other voices. Include every main
speaker, not just one: a match is judged partly by how far it beats the other names.

## What it does

- Each voice in the new episode is compared using up to 30 seconds of turns that no other voice overlaps.
  Voices with less than 2 seconds of such speech are skipped.
- A match needs a cosine similarity of at least 0.6 and a lead of at least 0.1 over every other name.
  Otherwise the voice stays anonymous.
- A matched voice keeps its own id: `SPEAKER_00 (uncertain voice match: Mara)`. Two voices that match the
  same name are not merged.
- The label is sent as the existing `speaker` field, which the model is told may be wrong. It is never written
  into the subtitles. The saved context still names a character only if the name is spoken in the dialogue.

## Limits

- A hint is not an identification. The thresholds are cautious defaults, not calibrated on your show or model,
  and other embedding models may score differently.
- Someone missing from your list can still match a similar voice. With a single name in the list there is
  nothing to compare against, so only the 0.6 minimum applies.
- Whispering, shouting, singing, accents, phone effects, music and ageing all reduce similarity. Relatives and
  one actor playing several roles can be confused.
- If voice separation puts two people in one `SPEAKER`, the hint is wrong for one of them.
- No gender is inferred from the voice. The translation model does see the name, and may read something into it.
- Changing the list or its audio transcribes the episode again.

## Privacy

Audio and voice embeddings stay on your machine, and embeddings are not saved. Names of matched voices **are
sent to DeepInfra** with the dialogue and stored in the local cache; use a neutral name such as `Voice A` if
that matters. Voices can be personal data: only use recordings you may process this way.
