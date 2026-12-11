#!/usr/bin/env python3
"""
Append Ok Nino-specific hard negatives into confusable_negatives/.

Keeps existing confusables. Focuses on false triggers seen on-device:
  ok ni / ok no / ok nayana / bare ok / silence, etc.

Does NOT generate okay nino / ok neeno (those are v2 positives).

Usage:
  source .venv/bin/activate
  python scripts/generate_ok_nino_hard_negatives.py
  python scripts/generate_ok_nino_hard_negatives.py --per-phrase 1500
"""
from __future__ import annotations

import argparse
import itertools
import logging
import sys
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice
from piper.config import SynthesisConfig

REPO = Path(__file__).resolve().parent.parent
MODEL = REPO / "piper_voices" / "en_US-libritts_r-medium.onnx"
OUT_DIR = REPO / "confusable_negatives"

# Phrases that should NOT trigger "Ok Nino".
# Skip ones already well-covered in the existing 19k set unless listed here
# for an explicit top-up (ok_nina / ok_neo already have 1000 each).
# (filesystem_label, spoken_phrase)
# Labels must not be prefixes of other labels (avoid ok_* matching ok_nina_*).
PHRASES = [
    # Partials that fired on device
    ("ok_ni", "ok ni"),
    ("ok_no", "ok no"),
    ("ok_nin", "ok nin"),
    ("ok_nee", "ok nee"),
    ("ok_bare", "ok"),
    ("okay_bare", "okay"),
    # Near-miss names
    ("ok_nina", "ok nina"),
    ("okay_nina", "okay nina"),
    ("ok_nayana", "ok nayana"),
    ("ok_nintendo", "ok nintendo"),
    ("ok_ninoy", "ok ninoy"),
    ("ok_mini", "ok mini"),
    ("ok_keno", "ok keno"),
    ("ok_nano", "ok nano"),
    ("okay_nayana", "okay nayana"),
    ("okay_nintendo", "okay nintendo"),
    # Bare / related
    ("nina", "nina"),
    ("nayana", "nayana"),
    ("nintendo", "nintendo"),
    ("neeno", "neeno"),
    # Other assistants / wake-ish
    ("hey_nino", "hey nino"),
    ("hi_nino", "hi nino"),
    ("yo_nino", "yo nino"),
    ("ok_computer", "ok computer"),
    # Longer speech with substrings
    ("ok_i_need_to_go", "ok I need to go"),
    ("ok_nice_work", "ok nice work"),
    ("ok_no_problem", "ok no problem"),
    ("my_name_is_nino", "my name is nino"),
    ("nino_is_here", "nino is here"),
    # v4 top-ups from on-device false scores (need no / you know / me no / we know)
    # plus neelu-family near-misses
    ("ok_neelu", "ok neelu"),
    ("ok_neela", "ok neela"),
    ("ok_nilu", "ok nilu"),
    ("okay_neelu", "okay neelu"),
    ("neelu", "neelu"),
    ("need_no", "need no"),
    ("need_no_more", "need no more"),
    ("you_know", "you know"),
    ("you_know_what", "you know what"),
    ("me_no", "me no"),
    ("we_know", "we know"),
    ("we_know_it", "we know it"),
    ("i_know", "I know"),
    ("no_no", "no no"),
    ("oh_no", "oh no"),
]

NOISE_SCALES = (0.667, 0.75, 0.85, 1.0)
NOISE_W_SCALES = (0.8,)


def synthesize(
    voice: PiperVoice,
    text: str,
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
    chunks = list(voice.synthesize(text, syn_config=cfg))
    return b"".join(c.audio_int16_bytes for c in chunks)


def write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def count_existing(label: str) -> int:
    # Exact label_NNN.wav only (avoid ok_no_* matching ok_no_problem_*).
    return sum(
        1
        for p in OUT_DIR.glob(f"{label}_*.wav")
        if p.stem[len(label) + 1 :].isdigit()
    )


def next_index(label: str) -> int:
    idxs = []
    for p in OUT_DIR.glob(f"{label}_*.wav"):
        suffix = p.stem[len(label) + 1 :]
        if suffix.isdigit():
            idxs.append(int(suffix))
    return (max(idxs) + 1) if idxs else 0


def generate_silence(out_dir: Path, count: int, sample_rate: int = 16000) -> int:
    """Near-silent / room-tone clips to suppress silence false triggers."""
    label = "silence_room"
    existing = count_existing(label)
    if existing >= count:
        logging.info("  %s: already have %d, skip", label, existing)
        return 0
    need = count - existing
    idx = next_index(label)
    rng = np.random.default_rng(42)
    made = 0
    for i in range(need):
        dur_s = float(rng.uniform(0.4, 1.2))
        n = int(dur_s * sample_rate)
        # Tiny dither / room tone, not pure digital zero
        amp = float(rng.uniform(2, 40))
        samples = (rng.normal(0, amp, n)).astype(np.int16)
        path = out_dir / f"{label}_{idx + i}.wav"
        write_wav(path, samples.tobytes(), sample_rate)
        made += 1
    logging.info("  %s: wrote %d (total ~%d)", label, made, existing + made)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-phrase", type=int, default=1000,
                    help="target clips per phrase (skip if already at target)")
    ap.add_argument("--silence", type=int, default=2000,
                    help="near-silent room-tone clips to generate")
    ap.add_argument("--skip-silence", action="store_true",
                    help="do not generate/top-up silence_room clips")
    ap.add_argument("--labels", default="",
                    help="comma-separated labels to generate (default: all PHRASES)")
    ap.add_argument("--max-speakers", type=int, default=904)
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.info
    if not MODEL.is_file():
        sys.exit(f"Missing Piper model: {MODEL}")

    wanted = {s.strip() for s in args.labels.split(",") if s.strip()}
    phrases = [(l, p) for l, p in PHRASES if not wanted or l in wanted]
    if wanted:
        known = {l for l, _ in PHRASES}
        missing = wanted - known
        if missing:
            sys.exit(f"Unknown --labels: {sorted(missing)}")

    args.output.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(str(MODEL))
    sr = voice.config.sample_rate
    num_speakers = min(args.max_speakers, voice.config.num_speakers)
    setting_cycle = itertools.cycle(itertools.product(NOISE_SCALES, NOISE_W_SCALES))

    log("Model: %s", MODEL)
    log("Output: %s", args.output)
    log("Phrases: %d  target/phrase: %d  speakers: %d",
        len(phrases), args.per_phrase, num_speakers)

    total_new = 0
    for label, phrase in phrases:
        existing = count_existing(label)
        if existing >= args.per_phrase:
            log("  %s (%r): already have %d, skip", label, phrase, existing)
            continue
        need = args.per_phrase - existing
        idx = next_index(label)
        speaker_id = existing % num_speakers
        made = 0
        attempts = 0
        while made < need and attempts < need * 3:
            attempts += 1
            noise_scale, noise_w = next(setting_cycle)
            length = 1.0 if made % 5 else 0.85
            out = args.output / f"{label}_{idx + made}.wav"
            try:
                pcm = synthesize(voice, phrase, speaker_id, length, noise_scale, noise_w)
                write_wav(out, pcm, sr)
                made += 1
                if made % 200 == 0 or made == need:
                    log("  %s: %d / %d", label, existing + made, args.per_phrase)
            except Exception as exc:
                log("  skip %s spk=%d: %s", label, speaker_id, exc)
            speaker_id = (speaker_id + 1) % num_speakers
        total_new += made

    if not args.skip_silence:
        total_new += generate_silence(args.output, args.silence, sample_rate=sr)
    grand = sum(1 for _ in args.output.glob("*.wav"))
    log("Done. +%d new WAVs; confusable_negatives now has %d", total_new, grand)


if __name__ == "__main__":
    main()
