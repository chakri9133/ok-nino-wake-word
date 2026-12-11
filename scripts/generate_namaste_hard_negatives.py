#!/usr/bin/env python3
"""Generate Namaste hard negatives with the same voices as the positives.

Phrases are near-misses around नमस्ते. They are spoken as text by Rohan and
the five Marathi women, with the same pace scales and prosody settings used
for namaste/generated_samples/. Hindi words are written in Devanagari so the
Hindi and Marathi phonemizers do not turn them back into "namaste".

Output is 16 kHz mono, under namaste/hard_negatives/, named label_00000.wav.

Usage:
  py -3.12 scripts/generate_namaste_hard_negatives.py
  py -3.12 scripts/generate_namaste_hard_negatives.py --count 15000
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import unicodedata
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig
from piper.phonemize_espeak import EspeakPhonemizer

REPO = Path(__file__).resolve().parent.parent
VOICES_DIR = REPO / "piper_voices"
REFERENCE = REPO / "namaste" / "preview_piper" / "04_male_devanagari.wav"
TARGET_SR = 16000
WAKE_PHONEMES = "nəmˈʌsteː"

# label, text spoken by the voice
PHRASES = [
    ("nam", "नाम"),
    ("nama", "नामा"),
    ("namas", "नमस्"),
    ("namast", "नमस्त"),
    ("naste", "नास्ते"),
    ("maste", "मास्ते"),
    ("aste", "आस्ते"),
    ("nanaste", "ननास्ते"),
    ("manaste", "मनास्ते"),
    ("namesta", "नमेस्ता"),
    ("namsate", "नमसाते"),
    ("namasta", "नमस्ता"),
    ("namasti", "नमस्ति"),
    ("lamaste", "लमास्ते"),
    ("namate", "नमते"),
    ("namaskar", "नमस्कार"),
    ("namaskaram", "नमस्कारम्"),
    ("namah", "नमः"),
    ("namo", "नमो"),
    ("naman", "नमन"),
    ("namaz", "नमाज़"),
    ("namak", "नमक"),
    ("namkeen", "नमकीन"),
    ("pranam", "प्रणाम"),
    ("pranaam", "प्रनाम"),
    ("ram_ram", "राम राम"),
    ("namah_shivaya", "नमः शिवाय"),
    ("nasty", "nasty"),
    ("master", "master"),
    ("the_master", "the master"),
    ("must_stay", "must stay"),
    ("nama_stay", "nama stay"),
    ("no_mistake", "no mistake"),
    ("my_mistake", "my mistake"),
    ("name_a_stay", "name a stay"),
]

# Near-misses around maste / aste / manaste / namasti / amaste.
# Existing labels are topped up; the rest are new. Devanagari keeps espeak
# from collapsing a Hindi word back into the wake word.
SOUND_PHRASES = [
    ("maste", "मास्ते"),
    ("mast", "मस्त"),
    ("masti", "मस्ती"),
    ("masta", "मास्ता"),
    ("maasti", "मास्ती"),
    ("master", "master"),
    ("must_stay", "must stay"),
    ("aste", "आस्ते"),
    ("aasta", "आस्ता"),
    ("aasti", "आस्ती"),
    ("haste", "हस्ते"),
    ("vaaste", "वास्ते"),
    ("raaste", "रास्ते"),
    ("manaste", "मनास्ते"),
    ("manasta", "मनास्ता"),
    ("manasti", "मनास्ती"),
    ("manas_te", "मानस ते"),
    ("manste", "मनस्ते"),
    ("namasti", "नमस्ति"),
    ("namastee", "नमस्ती"),
    ("namaasti", "नमास्ती"),
    ("namasti_ji", "नमस्ति जी"),
    ("amaste", "अमास्ते"),
    ("amasta", "अमास्ता"),
    ("amasti", "अमास्ती"),
    ("aamaste", "आमास्ते"),
    ("lamaste", "लमास्ते"),
]

# Words that still fire in live tests. Top these up higher than the rest.
TRIGGER_PHRASES = [
    ("maste", "मास्ते"),
    ("sthe", "स्थे"),
    ("aste", "आस्ते"),
    ("manaste", "मनास्ते"),
]

# First letter of namaste swapped. "n" is the real wake word, so it is omitted.
# camanste is included as spoken, alongside the a-z "xamaste" set.
LETTER_PHRASES = [
    ("amaste", "अमास्ते"),
    ("bamaste", "बमास्ते"),
    ("camaste", "कमास्ते"),
    ("camanste", "कमानस्ते"),
    ("damaste", "दमास्ते"),
    ("eamaste", "एमास्ते"),
    ("famaste", "फमास्ते"),
    ("gamaste", "गमास्ते"),
    ("hamaste", "हमास्ते"),
    ("iamaste", "इमास्ते"),
    ("jamaste", "जमास्ते"),
    ("kamaste", "कामास्ते"),
    ("lamaste", "लमास्ते"),
    ("mamaste", "ममास्ते"),
    ("oamaste", "ओमास्ते"),
    ("pamaste", "पमास्ते"),
    ("qamaste", "क्यूमास्ते"),
    ("ramaste", "रमास्ते"),
    ("samaste", "समास्ते"),
    ("tamaste", "तमास्ते"),
    ("uamaste", "उमास्ते"),
    ("vamaste", "वमास्ते"),
    ("wamaste", "व्हामास्ते"),
    ("xamaste", "एक्समास्ते"),
    ("yamaste", "यमास्ते"),
    ("zamaste", "ज़मास्ते"),
]

VARIANTS = [
    ("04_default", 1.0, 0.667, 0.8),
    ("06_slightly_fast", 0.94, 0.667, 0.8),
    ("07_slightly_slow", 1.08, 0.667, 0.8),
    ("08_a_bit_slower", 1.14, 0.667, 0.8),
    ("09_flatter", 1.0, 0.45, 0.8),
    ("11_tighter_timing", 1.0, 0.667, 0.55),
    ("12_looser_timing", 1.0, 0.667, 1.05),
    ("13_fast_clear", 0.96, 0.50, 0.70),
    ("14_slow_soft", 1.10, 0.55, 0.75),
    ("15_medium_lively", 1.02, 0.90, 0.95),
]

# name, model, speaker id, lock pace to 1.0
VOICE_SPECS = [
    ("rohan", "hi_IN-rohan-medium.onnx", None, True),
    ("mrt_01523", "mr_IN-google-medium.onnx", 0, False),
    ("mrt_02436", "mr_IN-google-medium.onnx", 1, False),
    ("mrt_03349", "mr_IN-google-medium.onnx", 4, False),
    ("mrt_03398", "mr_IN-google-medium.onnx", 6, False),
    ("mrt_09697", "mr_IN-google-medium.onnx", 8, False),
]


def ipa_to_ids(voice: PiperVoice, ipa: str) -> list[int]:
    id_map = voice.config.phoneme_id_map
    ids = list(id_map["^"]) + list(id_map["_"])
    for phoneme in unicodedata.normalize("NFD", ipa):
        if phoneme not in id_map:
            raise ValueError(f"Unknown phoneme {phoneme!r} in {ipa!r}")
        ids.extend(id_map[phoneme])
        ids.extend(id_map["_"])
    ids.extend(id_map["$"])
    return ids


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def to_16k(pcm: bytes, src_sr: int) -> np.ndarray:
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if src_sr == TARGET_SR or len(audio) == 0:
        return audio.astype(np.int16)
    n = int(round(len(audio) * TARGET_SR / src_sr))
    out = np.interp(
        np.linspace(0, 1, n, endpoint=False),
        np.linspace(0, 1, len(audio), endpoint=False),
        audio,
    )
    return np.clip(out, -32768, 32767).astype(np.int16)


def write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(samples.tobytes())


def phoneme_string(phonemizer: EspeakPhonemizer, voice: str, text: str) -> str:
    sentences = phonemizer.phonemize(voice, text)
    return "".join("".join(sentence) for sentence in sentences)


class Speaker:
    def __init__(self, name: str, voice: PiperVoice, espeak_voice: str, speaker_id, pace: float):
        self.name = name
        self.voice = voice
        self.espeak_voice = espeak_voice
        self.speaker_id = speaker_id
        self.pace = pace

    def render(self, text: str, length_scale: float, noise_scale: float, noise_w: float) -> np.ndarray:
        cfg = SynthesisConfig(
            speaker_id=self.speaker_id,
            length_scale=length_scale * self.pace,
            noise_scale=noise_scale,
            noise_w_scale=noise_w,
            normalize_audio=True,
        )
        chunks = list(self.voice.synthesize(text, syn_config=cfg))
        pcm = b"".join(chunk.audio_int16_bytes for chunk in chunks)
        return to_16k(pcm, self.voice.config.sample_rate)


def load_speakers(target_dur: float, log) -> list[Speaker]:
    loaded: dict[str, PiperVoice] = {}
    speakers: list[Speaker] = []
    for name, model_name, speaker_id, lock_pace in VOICE_SPECS:
        if model_name not in loaded:
            model = VOICES_DIR / model_name
            if not model.is_file():
                raise SystemExit(f"Missing Piper model: {model}")
            loaded[model_name] = PiperVoice.load(str(model))
        voice = loaded[model_name]
        espeak_voice = voice.config.espeak_voice
        speaker = Speaker(name, voice, espeak_voice, speaker_id, 1.0)
        if lock_pace:
            pace = 1.0
        else:
            ids = ipa_to_ids(voice, WAKE_PHONEMES)
            probes = []
            for _ in range(5):
                cfg = SynthesisConfig(
                    speaker_id=speaker_id,
                    length_scale=1.0,
                    noise_scale=0.667,
                    noise_w_scale=0.8,
                    normalize_audio=True,
                )
                audio = voice.phoneme_ids_to_audio(ids, cfg)
                probes.append(len(audio) / voice.config.sample_rate)
            pace = target_dur / float(np.median(probes))
        speaker.pace = pace
        log("  %-12s pace %.3f", name, pace)
        speakers.append(speaker)
    return speakers


def existing_count(folder: Path, label: str) -> int:
    prefix = label + "_"
    count = 0
    for path in folder.glob(prefix + "*.wav"):
        if path.stem[len(prefix):].isdigit():
            count += 1
    return count


def next_index(folder: Path) -> int:
    highest = -1
    for path in folder.glob("*.wav"):
        tail = path.stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            highest = max(highest, int(tail))
    return highest + 1


def write_silence(folder: Path, count: int, start: int, log) -> None:
    """Quiet clips so the model stays below 0.50 when nobody is speaking."""
    rng = np.random.default_rng(7)
    for i in range(count):
        n = int(TARGET_SR * float(rng.uniform(0.6, 1.5)))
        kind = i % 5
        if kind == 0:
            samples = np.zeros(n, dtype=np.int16)
        elif kind == 1:
            samples = rng.normal(0, rng.uniform(8, 40), n).astype(np.int16)
        elif kind == 2:
            samples = rng.normal(0, rng.uniform(40, 90), n).astype(np.int16)
        else:
            t = np.linspace(0, n / TARGET_SR, n, endpoint=False)
            hum = 25 * np.sin(2 * np.pi * float(rng.uniform(40, 120)) * t)
            samples = (hum + rng.normal(0, 12, n)).astype(np.int16)
        write_wav(folder / f"silence_{start + i:05d}.wav", samples)
        if (i + 1) % 500 == 0 or i + 1 == count:
            log("  silence %d / %d", i + 1, count)


def generate_phrases(folder: Path, phrases: list[tuple[str, str]], per_phrase: int, log) -> None:
    phonemizer = EspeakPhonemizer()
    wake = {phoneme_string(phonemizer, voice, "नमस्ते") for voice in ("hi", "mr")}
    for label, text in phrases:
        for voice in ("hi", "mr"):
            heard = phoneme_string(phonemizer, voice, text)
            if heard in wake:
                raise SystemExit(f"{label!r} via {voice} phonemizes as the wake word: {heard}")

    if not REFERENCE.is_file():
        raise SystemExit(f"Reference clip missing: {REFERENCE}")
    target_dur = wav_duration(REFERENCE)
    log("Voices:")
    speakers = load_speakers(target_dur, log)
    folder.mkdir(parents=True, exist_ok=True)
    index = next_index(folder)
    for label, text in phrases:
        have = existing_count(folder, label)
        need = max(0, per_phrase - have)
        log("%s: have %d, adding %d", label, have, need)
        made = 0
        while made < need:
            for speaker in speakers:
                if made >= need:
                    break
                for _variant, length, noise, noise_w in VARIANTS:
                    if made >= need:
                        break
                    samples = speaker.render(text, length, noise, noise_w)
                    write_wav(folder / f"{label}_{index:05d}.wav", samples)
                    index += 1
                    made += 1
        log("  %s now %d", label, have + made)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=15000)
    ap.add_argument("--output", type=Path, default=REPO / "namaste" / "hard_negatives")
    ap.add_argument(
        "--sound-phrases",
        type=int,
        default=0,
        help="top every maste/aste/manaste/namasti/amaste phrase up to this many clips",
    )
    ap.add_argument("--silence", type=int, default=0, help="add this many quiet negative clips")
    ap.add_argument(
        "--first-letter",
        type=int,
        default=0,
        help="clips per first-letter variant (amaste, bamaste, ...); triggers are topped up to 2000",
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.info
    if args.sound_phrases or args.silence or args.first_letter:
        if args.sound_phrases:
            generate_phrases(args.output, SOUND_PHRASES, args.sound_phrases, log)
        if args.first_letter:
            generate_phrases(args.output, TRIGGER_PHRASES, 2000, log)
            generate_phrases(args.output, LETTER_PHRASES, args.first_letter, log)
        if args.silence:
            write_silence(args.output, args.silence, next_index(args.output), log)
        return
    if not REFERENCE.is_file():
        raise SystemExit(f"Reference clip missing: {REFERENCE}")
    target_dur = wav_duration(REFERENCE)

    phonemizer = EspeakPhonemizer()
    wake = {phoneme_string(phonemizer, voice, "नमस्ते") for voice in ("hi", "mr")}
    for label, text in PHRASES:
        for voice in ("hi", "mr"):
            heard = phoneme_string(phonemizer, voice, text)
            if heard in wake:
                raise SystemExit(f"{label!r} via {voice} phonemizes as the wake word: {heard}")

    args.output.mkdir(parents=True, exist_ok=True)
    log("Output: %s", args.output)
    log("Phrases: %d  Target: %d", len(PHRASES), args.count)
    log("Voices:")
    speakers = load_speakers(target_dur, log)

    manifest = {
        "voices": [s.name for s in speakers],
        "count": args.count,
        "phrases": [{"label": label, "text": text} for label, text in PHRASES],
        "variants": [
            {"label": label, "length_scale": length, "noise_scale": noise, "noise_w_scale": noise_w}
            for label, length, noise, noise_w in VARIANTS
        ],
    }
    (args.output / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    cycle = itertools.cycle(itertools.product(speakers, PHRASES, VARIANTS))
    counts: dict[str, int] = {label: 0 for label, _ in PHRASES}
    for idx in range(args.count):
        speaker, (label, text), (_variant, length, noise, noise_w) = next(cycle)
        samples = speaker.render(text, length, noise, noise_w)
        write_wav(args.output / f"{label}_{idx:05d}.wav", samples)
        counts[label] += 1
        if (idx + 1) % 500 == 0 or idx + 1 == args.count:
            log("  %d / %d  (last: %s %s)", idx + 1, args.count, speaker.name, label)

    log("Done. %d WAVs in %s", args.count, args.output)
    for label, count in counts.items():
        log("  %s: %d", label, count)


if __name__ == "__main__":
    main()
