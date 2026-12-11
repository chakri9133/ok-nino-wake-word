#!/usr/bin/env python3
"""
Generate Ok Nino positive samples by cycling the preview variants you kept.

Variants match preview_ok_nino_v2/ (linked + plain, no pause in most):

  02_linked_ipa      oʊˈkeɪniːnoʊ
  03_okay_linked       oʊkˈeɪniːnoʊ
  05_linked_fast       oʊˈkeɪniːnoʊ @ 0.82 speed
  06_plain_ok_nino     Ok Nino
  07_plain_okay_nino   okay nino
  10_plain_ok_neeno    ok neeno
  01_spaced_ipa_OLD   oʊˈkeɪ ˈniːnoʊ  (legacy pause — small share)

Usage:
  source .venv/bin/activate
  python scripts/generate_ok_nino_samples.py --count 30000 --output generated_samples_v6
  # listen to a few, then swap dirs or point training at the new folder
"""
from __future__ import annotations

import argparse
import itertools
import logging
import sys
import unicodedata
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "piper_voices" / "en_US-libritts_r-medium.onnx"

# label, text, phoneme_input, length_scale
VARIANTS = [
    ("02_linked_ipa", "oʊˈkeɪniːnoʊ", True, 1.0),
    ("03_okay_linked", "oʊkˈeɪniːnoʊ", True, 1.0),
    ("05_linked_fast", "oʊˈkeɪniːnoʊ", True, 0.82),
    ("06_plain_ok_nino", "Ok Nino", False, 1.0),
    ("07_plain_okay_nino", "okay nino", False, 1.0),
    ("10_plain_ok_neeno", "ok neeno", False, 1.0),
    ("01_spaced_ipa_OLD", "oʊˈkeɪ ˈniːnoʊ", True, 1.0),
]

NOISE_SCALES = (0.667, 0.75, 0.85, 1.0)
NOISE_W_SCALES = (0.8,)


def ipa_to_ids(voice: PiperVoice, ipa: str) -> list[int]:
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


def synthesize(
    voice: PiperVoice,
    text: str,
    phoneme_input: bool,
    speaker_id: int,
    length_scale: float,
    noise_scale: float,
    noise_w: float,
) -> bytes:
    cfg = SynthesisConfig(
        speaker_id=speaker_id,
        length_scale=length_scale,
        noise_scale=noise_scale,
        noise_w_scale=noise_w,
    )
    if phoneme_input:
        audio = voice.phoneme_ids_to_audio(ipa_to_ids(voice, text), cfg)
        return (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    chunks = list(voice.synthesize(text, syn_config=cfg))
    return b"".join(c.audio_int16_bytes for c in chunks)


def write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=30000)
    ap.add_argument("--output", type=Path, default=REPO / "generated_samples_v6")
    ap.add_argument("--max-speakers", type=int, default=904)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not MODEL.is_file():
        sys.exit(f"Missing Piper model: {MODEL}")

    args.output.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(str(MODEL))
    sr = voice.config.sample_rate
    num_speakers = min(args.max_speakers, voice.config.num_speakers)

    variant_cycle = itertools.cycle(VARIANTS)
    setting_cycle = itertools.cycle(itertools.product(NOISE_SCALES, NOISE_W_SCALES))

    log = logging.info
    log("Model: %s", MODEL)
    log("Output: %s", args.output)
    log("Variants: %d  Target: %d WAVs  Speakers: %d", len(VARIANTS), args.count, num_speakers)

    idx = 0
    speaker_id = 0
    while idx < args.count:
        label, text, phoneme_input, base_length = next(variant_cycle)
        noise_scale, noise_w = next(setting_cycle)
        out = args.output / f"{idx}.wav"
        try:
            pcm = synthesize(
                voice, text, phoneme_input, speaker_id,
                base_length, noise_scale, noise_w,
            )
            write_wav(out, pcm, sr)
            idx += 1
            if idx % 500 == 0:
                log("  %d / %d  (last: %s spk=%d)", idx, args.count, label, speaker_id)
        except Exception as exc:
            log("  skip spk=%d %s: %s", speaker_id, label, exc)

        speaker_id += 1
        if speaker_id >= num_speakers:
            speaker_id = 0

    log("Done. %d WAVs in %s", idx, args.output)


if __name__ == "__main__":
    main()
