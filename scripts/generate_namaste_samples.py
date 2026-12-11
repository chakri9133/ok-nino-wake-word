#!/usr/bin/env python3
"""Generate Namaste positive samples the same way as Ok Nino.

Keeps the smoke-test pronunciation and the pace/prosody settings you approved.
Every clip is the phonemes Rohan uses for नमस्ते: nəmˈʌsteː

Voices stay close to those smoke clips:
  male    hi_IN Rohan                         (04_male_devanagari and the tweaks)
  female  Marathi Google speakers near mrt_03398
          mrt_01523, mrt_02436, mrt_03349, mrt_03398, mrt_09697

Priyamvada, Pratham, and the very high or very low Marathi speakers are
left out. Their pitch does not sit next to the clips you kept.

Each voice is pace-matched so the default take lands on 04_male_devanagari.wav.
Rohan keeps length scale 1.0, which is how his smoke clips were made.
Repeats are not identical: Piper's noise makes a new take each time.

16 kHz mono 16-bit PCM, same as namaste/real_samples/.

Usage:
  py -3.12 scripts/generate_namaste_samples.py
  py -3.12 scripts/generate_namaste_samples.py --count 15000 --output namaste/generated_samples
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

REPO = Path(__file__).resolve().parent.parent
VOICES_DIR = REPO / "piper_voices"
PREVIEW = REPO / "namaste" / "preview_piper"
REFERENCE = PREVIEW / "04_male_devanagari.wav"
TARGET_SR = 16000
PHONEMES = "nəmˈʌsteː"

# label, length relative to the pace-matched default, noise_scale, noise_w_scale
# Same settings as the kept preview clips. 10_livelier is not included.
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

# name, model file, speaker id, lock pace to 1.0 (Rohan) or measure it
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


def to_16k(samples: np.ndarray, src_sr: int) -> np.ndarray:
    audio = samples.astype(np.float32)
    if src_sr == TARGET_SR or len(audio) == 0:
        return np.clip(audio, -32768, 32767).astype(np.int16)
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


class Speaker:
    def __init__(self, name: str, voice: PiperVoice, phoneme_ids: list[int], speaker_id, pace: float):
        self.name = name
        self.voice = voice
        self.phoneme_ids = phoneme_ids
        self.speaker_id = speaker_id
        self.pace = pace

    def render(self, length_scale: float, noise_scale: float, noise_w: float) -> np.ndarray:
        cfg = SynthesisConfig(
            speaker_id=self.speaker_id,
            length_scale=length_scale * self.pace,
            noise_scale=noise_scale,
            noise_w_scale=noise_w,
            normalize_audio=True,
        )
        audio = self.voice.phoneme_ids_to_audio(self.phoneme_ids, cfg)
        pcm = np.clip(audio, -1, 1) * 32767
        return to_16k(pcm, self.voice.config.sample_rate)


def load_speakers(target_dur: float, log) -> list[Speaker]:
    loaded: dict[str, tuple[PiperVoice, list[int]]] = {}
    speakers: list[Speaker] = []
    for name, model_name, speaker_id, lock_pace in VOICE_SPECS:
        if model_name not in loaded:
            model = VOICES_DIR / model_name
            if not model.is_file():
                raise SystemExit(f"Missing Piper model: {model}")
            voice = PiperVoice.load(str(model))
            loaded[model_name] = (voice, ipa_to_ids(voice, PHONEMES))
        voice, phoneme_ids = loaded[model_name]
        speaker = Speaker(name, voice, phoneme_ids, speaker_id, 1.0)
        if lock_pace:
            pace = 1.0
        else:
            probes = []
            for _ in range(5):
                samples = speaker.render(1.0, 0.667, 0.8)
                probes.append(len(samples) / TARGET_SR)
            pace = target_dur / float(np.median(probes))
            speaker.pace = pace
        log("  %-12s pace %.3f  speaker_id %s", name, speaker.pace, speaker_id)
        speakers.append(speaker)
    return speakers


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=15000)
    ap.add_argument("--output", type=Path, default=REPO / "namaste" / "generated_samples")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.info
    if not REFERENCE.is_file():
        raise SystemExit(f"Reference clip missing: {REFERENCE}")
    target_dur = wav_duration(REFERENCE)

    args.output.mkdir(parents=True, exist_ok=True)
    log("Phonemes: %s", PHONEMES)
    log("Reference: %s (%.2fs)", REFERENCE.name, target_dur)
    log("Output: %s", args.output)
    log("Voices:")
    speakers = load_speakers(target_dur, log)

    manifest = {
        "phonemes": PHONEMES,
        "reference": REFERENCE.name,
        "reference_seconds": round(target_dur, 3),
        "sample_rate": TARGET_SR,
        "count": args.count,
        "voices": [
            {"name": s.name, "pace": round(s.pace, 3), "speaker_id": s.speaker_id}
            for s in speakers
        ],
        "variants": [
            {"label": label, "length_scale": length, "noise_scale": noise, "noise_w_scale": noise_w}
            for label, length, noise, noise_w in VARIANTS
        ],
    }
    (args.output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cycle = itertools.cycle(itertools.product(speakers, VARIANTS))
    for idx in range(args.count):
        speaker, (label, length, noise, noise_w) = next(cycle)
        samples = speaker.render(length, noise, noise_w)
        write_wav(args.output / f"{idx}.wav", samples)
        if (idx + 1) % 500 == 0 or idx + 1 == args.count:
            log("  %d / %d  (last: %s %s)", idx + 1, args.count, speaker.name, label)

    log("Done. %d WAVs in %s", args.count, args.output)


if __name__ == "__main__":
    main()
