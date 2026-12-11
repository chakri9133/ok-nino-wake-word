#!/usr/bin/env python3
"""Namaste Piper smoke clips.

Male Rohan takes in namaste/preview_piper/ are already approved and are
not overwritten. 10_livelier.wav was rejected.

Female smoke clips use a Marathi woman (mrt_03398) from the Google
multi-speaker Piper voice. Priyamvada used the same phoneme string as
Rohan but spoke it much higher and faster, so it did not sound like the
same word. These clips lock Rohan's phonemes (n ə m ˈ ʌ s t e ː) and
slow the default take so it matches 04_male_devanagari.wav.

Output is 16 kHz mono 16-bit PCM, matching namaste/real_samples/.

Usage:
  py -3.12 scripts/preview_namaste_variants.py
"""
from __future__ import annotations

import sys
import unicodedata
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig

REPO = Path(__file__).resolve().parent.parent
VOICES = REPO / "piper_voices"
OUT = REPO / "namaste" / "preview_piper"
TARGET_SR = 16000

# Same phonemes espeak gives Rohan for नमस्ते. Fed in directly so the
# female model cannot re-spell the word.
PHONEMES = "nəmˈʌsteː"
FEMALE_MODEL = "mr_IN-google-medium.onnx"
FEMALE_SPEAKER = 6  # mrt_03398, female, closest pace to Rohan
# label, length_scale relative to the pace-matched default,
# noise_scale, noise_w_scale
# 10_livelier (noise 0.85) was rejected and is not repeated.
FEMALE_VARIANTS = [
    ("f04_default", 1.0, 0.667, 0.8),
    ("f06_slightly_fast", 0.94, 0.667, 0.8),
    ("f07_slightly_slow", 1.08, 0.667, 0.8),
    ("f08_a_bit_slower", 1.14, 0.667, 0.8),
    ("f09_flatter", 1.0, 0.45, 0.8),
    ("f11_tighter_timing", 1.0, 0.667, 0.55),
    ("f12_looser_timing", 1.0, 0.667, 1.05),
    ("f13_fast_clear", 0.96, 0.50, 0.70),
    ("f14_slow_soft", 1.10, 0.55, 0.75),
    ("f15_medium_lively", 1.02, 0.90, 0.95),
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


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    rejected = OUT / "10_livelier.wav"
    if rejected.is_file():
        rejected.unlink()
        print(f"deleted {rejected.name}")

    reference = OUT / "04_male_devanagari.wav"
    if not reference.is_file():
        raise SystemExit(f"Reference clip missing: {reference}")
    target_dur = wav_duration(reference)

    model = VOICES / FEMALE_MODEL
    if not model.is_file():
        raise SystemExit(f"Missing Piper model: {model}")
    voice = PiperVoice.load(str(model))
    phoneme_ids = ipa_to_ids(voice, PHONEMES)

    def render(length_scale: float, noise_scale: float, noise_w: float) -> np.ndarray:
        cfg = SynthesisConfig(
            speaker_id=FEMALE_SPEAKER,
            length_scale=length_scale,
            noise_scale=noise_scale,
            noise_w_scale=noise_w,
            normalize_audio=True,
        )
        audio = voice.phoneme_ids_to_audio(phoneme_ids, cfg)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        return to_16k(pcm, voice.config.sample_rate)

    probe = render(1.0, 0.667, 0.8)
    pace = target_dur / (len(probe) / TARGET_SR)

    print(f"Output: {OUT}")
    print("Female voice: Marathi mrt_03398 (speaker 6). Male clips left as they are.")
    print(f"Locked phonemes: {PHONEMES}")
    print(f"Pace scale {pace:.3f} so the default matches {reference.name} ({target_dur:.2f}s)")
    default_dur = None
    for label, length_scale, noise_scale, noise_w in FEMALE_VARIANTS:
        scaled = length_scale * pace
        want_faster = length_scale < 0.99
        want_slower = length_scale > 1.01
        samples = render(scaled, noise_scale, noise_w)
        dur = len(samples) / TARGET_SR
        for _ in range(7):
            if default_dur is None:
                break
            if want_faster and dur < default_dur - 0.03:
                break
            if want_slower and dur > default_dur + 0.03:
                break
            if not want_faster and not want_slower:
                break
            samples = render(scaled, noise_scale, noise_w)
            dur = len(samples) / TARGET_SR
        if default_dur is None:
            default_dur = dur
        path = OUT / f"{label}.wav"
        write_wav(path, samples)
        print(
            f"  {label}.wav  {dur:.2f}s  "
            f"len={scaled:.3f} noise={noise_scale} w={noise_w}"
        )

    print("Listen to namaste/preview_piper/f*.wav")


if __name__ == "__main__":
    main()
