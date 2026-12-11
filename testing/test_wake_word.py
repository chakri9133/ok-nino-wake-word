#!/usr/bin/env python3
"""Listen on the microphone and beep each time Namaste is detected.

The loop keeps running after a beep. One utterance produces one beep; the
next beep waits until the score falls back under the cutoff.

  py -3.12 testing/test_wake_word.py
"""

from __future__ import annotations

import argparse
import json
import sys
import winsound
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
from ai_edge_litert.interpreter import Interpreter
from pymicro_features import MicroFrontend

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16000
SAMPLES_PER_FRAME = 160  # 10 ms at 16 kHz
BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2
# Quiet rooms sit well under this. A trigger at cutoff 0.50 still needs speech.
SPEECH_RMS = 180.0


class WakeWordDetector:
    """Streaming fp16 microWakeWord model plus the 10 ms audio frontend."""

    def __init__(self, model_path: Path, cutoff: float, window: int):
        self.cutoff = cutoff
        self.window = window
        self.frontend = MicroFrontend()
        self.interpreter = Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        self.frames_per_step = int(self.input_details["shape"][1])
        self._pending: list[np.ndarray] = []
        self._pcm = bytearray()
        self._frame_rms: list[float] = []
        self.recent: deque[float] = deque(maxlen=window)
        self.levels: deque[float] = deque(maxlen=window)
        self.armed = True

    def push_pcm(self, pcm: bytes) -> float | None:
        """Feed int16 PCM. Returns a score each time the model runs."""
        self._pcm.extend(pcm)
        score = None
        while len(self._pcm) >= BYTES_PER_FRAME:
            chunk = bytes(self._pcm[:BYTES_PER_FRAME])
            del self._pcm[:BYTES_PER_FRAME]
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            self._frame_rms.append(float(np.sqrt(np.mean(samples * samples))))
            result = self.frontend.process_samples(chunk)
            if not result.features:
                continue
            self._pending.append(np.asarray(result.features, dtype=np.float32))
            if len(self._pending) < self.frames_per_step:
                continue
            features = np.stack(self._pending[: self.frames_per_step])
            level = float(np.mean(self._frame_rms[-self.frames_per_step :]))
            del self._pending[: self.frames_per_step]
            score = self._score(features, level)
        return score

    def _score(self, features: np.ndarray, level: float) -> float:
        tensor = features.reshape(self.input_details["shape"])
        self.interpreter.set_tensor(self.input_details["index"], tensor)
        self.interpreter.invoke()
        score = float(self.interpreter.get_tensor(self.output_details["index"])[0][0])
        self.recent.append(score)
        self.levels.append(level)
        return score

    def triggered(self) -> tuple[bool, float]:
        """True once per utterance. Cutoff 0.50 still requires audible speech."""
        if len(self.recent) < self.window:
            return False, 0.0
        average = float(np.mean(self.recent))
        loud = float(np.mean(self.levels)) >= SPEECH_RMS
        if average < self.cutoff or not loud:
            if average < self.cutoff:
                self.armed = True
            return False, average
        if not self.armed:
            return False, average
        self.armed = False
        return True, average


def beep() -> None:
    winsound.Beep(880, 180)


def find_respeaker(device: int | None) -> int:
    """Use the ReSpeaker 4 Mic Array unless a device id was passed."""
    if device is not None:
        return device
    hostapis = sd.query_hostapis()
    for index, info in enumerate(sd.query_devices()):
        host = hostapis[info["hostapi"]]["name"]
        if (
            "ReSpeaker 4 Mic Array" in info["name"]
            and info["max_input_channels"] >= 6
            and host == "MME"
        ):
            return index
    sys.exit("ReSpeaker 4 Mic Array not found. Plug it in, or pass --device.")


def listen(detector: WakeWordDetector, device: int, channel: int) -> None:
    info = sd.query_devices(device)
    channels = int(info["max_input_channels"])
    if channel < 0 or channel >= channels:
        sys.exit(f"Channel {channel} is outside 0..{channels - 1} on {info['name']}")
    print(
        f"Mic: {info['name'].strip()}  channel {channel}  "
        f"cutoff={detector.cutoff}  window={detector.window}"
    )
    print("Listening for Namaste. Ctrl+C to stop.")
    block = 0
    frames = SAMPLES_PER_FRAME * 10
    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=channels,
        dtype="int16",
        blocksize=frames,
        device=device,
    ) as stream:
        while True:
            pcm, overflowed = stream.read(frames)
            if overflowed:
                print("\nAudio input overflowed; dropped samples.")
            samples = np.frombuffer(pcm, dtype=np.int16)
            if channels > 1:
                samples = samples.reshape(-1, channels)[:, channel]
            score = detector.push_pcm(samples.tobytes())
            if score is None:
                continue
            fired, average = detector.triggered()
            block += 1
            if fired:
                print(f"\nNamaste  score={average:.2f}")
                beep()
            elif block % 15 == 0:
                shown = average if len(detector.recent) == detector.window else score
                print(f"\rscore {shown:0.2f}   ", end="", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "namaste_v4_large_fp16.tflite",
        help="streaming fp16 TFLite model",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "namaste_v4_large_fp16.json",
        help="manifest with cutoff and sliding window",
    )
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="sounddevice input id (default: ReSpeaker 4 Mic Array)",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=0,
        help="ReSpeaker channel. 0 is the processed beamformed mix",
    )
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    micro = manifest["micro"]
    cutoff = args.cutoff if args.cutoff is not None else float(micro["probability_cutoff"])
    window = args.window if args.window is not None else int(micro["sliding_window_size"])
    if not args.model.is_file():
        sys.exit(f"Model not found: {args.model}")

    device = find_respeaker(args.device)
    detector = WakeWordDetector(args.model, cutoff, window)
    try:
        listen(detector, device, args.channel)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
