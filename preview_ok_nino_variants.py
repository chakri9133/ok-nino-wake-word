#!/usr/bin/env python3
"""Generate a handful of Ok Nino pronunciation variants for listening tests.

The pause in the original samples came from a *space* in the IPA string
(oʊˈkeɪ ˈniːnoʊ). Piper treats spaces as word boundaries. Linked variants
remove the space so "okay" flows into "nino" like a wake word.

Usage:
  source .venv/bin/activate
  python preview_ok_nino_variants.py
  # listen in preview_ok_nino_v2/ — pick the filename you like best
"""
from __future__ import annotations

import numpy as np
import unicodedata
import wave
from pathlib import Path

from piper import PiperVoice
from piper.config import SynthesisConfig

REPO = Path(__file__).resolve().parent
MODEL = REPO / "piper_voices" / "en_US-libritts_r-medium.onnx"
if not MODEL.is_file():
    MODEL = REPO / "models" / "en_US-libritts_r-medium.pt"
OUT = REPO / "preview_ok_nino_v2"

# (label, text, phoneme_input, length_scale)
VARIANTS = [
    ("01_spaced_ipa_OLD", "oʊˈkeɪ ˈniːnoʊ", True, 1.0),
    ("02_linked_ipa", "oʊˈkeɪniːnoʊ", True, 1.0),
    ("03_okay_linked", "oʊkˈeɪniːnoʊ", True, 1.0),
    ("04_double_stress", "oʊkˈeɪnˈiːnoʊ", True, 1.0),
    ("05_linked_fast", "oʊˈkeɪniːnoʊ", True, 0.82),
    ("06_plain_ok_nino", "Ok Nino", False, 1.0),
    ("07_plain_okay_nino", "okay nino", False, 1.0),
    ("08_plain_oknino", "oknino", False, 1.0),
    # "okneeno" — short ok + long "ee", one flowing wake word
    ("09_plain_okneeno", "okneeno", False, 1.0),
    ("10_plain_ok_neeno", "ok neeno", False, 1.0),
    ("11_plain_Okneeno", "Okneeno", False, 1.0),
    ("12_ipa_okneeno", "oʊkniːnoʊ", True, 1.0),
    ("13_ipa_okneeno_stress", "oʊkˈniːnoʊ", True, 1.0),
    ("14_ipa_okneeno_fast", "oʊkniːnoʊ", True, 0.85),
    ("15_plain_oak_neeno", "oak neeno", False, 1.0),
]


def ipa_to_ids(voice: PiperVoice, ipa: str) -> list[int]:
    """Build phoneme ids from raw IPA (same idea as piper-sample-generator)."""
    id_map = voice.config.phoneme_id_map
    phonemes = list(unicodedata.normalize("NFD", ipa))
    ids = list(id_map["^"]) + list(id_map["_"])
    for phoneme in phonemes:
        if phoneme not in id_map:
            raise ValueError(f"Unknown phoneme {phoneme!r} in {ipa!r}")
        ids.extend(id_map[phoneme])
        ids.extend(id_map["_"])
    ids.extend(id_map["$"])
    return ids


def write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    voice = PiperVoice.load(str(MODEL))
    sr = voice.config.sample_rate

    print(f"Model: {MODEL}")
    print(f"Output: {OUT}/\n")

    for label, text, phoneme_input, length_scale in VARIANTS:
        cfg = SynthesisConfig(speaker_id=0, length_scale=length_scale)
        if phoneme_input:
            ids = ipa_to_ids(voice, text)
            audio = voice.phoneme_ids_to_audio(ids, cfg)
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        else:
            chunks = list(voice.synthesize(text, syn_config=cfg))
            pcm = b"".join(c.audio_int16_bytes for c in chunks)

        path = OUT / f"{label}.wav"
        write_wav(path, pcm, sr)
        dur = len(pcm) / 2 / sr
        print(f"  {label}.wav  ({dur:.2f}s)  {text!r}")

    print("\nListen to preview_ok_nino_v2/*.wav")
    print("Best wake-word flow is usually 02_linked_ipa or 03_okay_linked (no space in IPA).")
    print("Tell me which label you prefer and we'll bulk-generate with that IPA.")


if __name__ == "__main__":
    main()
