# microWakeWord Community Trainer — Complete Project Documentation

> **Privacy-first custom wake words for Home Assistant Voice, ESPHome `micro_wake_word`, M5Stack Atom Echo, Nabu Casa Voice PE, and other ESP32 voice satellites.**

This document describes the full project: purpose, architecture, directory layout, workflows, scripts, configuration, training pipeline, and deployment.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Directory Structure](#directory-structure)
4. [Workflows](#workflows)
5. [Scripts Reference](#scripts-reference)
6. [Configuration](#configuration)
7. [Data & Feature Sets](#data--feature-sets)
8. [Training Pipeline](#training-pipeline)
9. [Model Architecture](#model-architecture)
10. [Deployment (ESPHome)](#deployment-esphome)
11. [Dependencies](#dependencies)
12. [Current Project State (Ok Nino)](#current-project-state-ok-nino)
13. [Vendored / Submodule Code](#vendored--submodule-code)
14. [Troubleshooting](#troubleshooting)
15. [License & Acknowledgements](#license--acknowledgements)

---

## Overview

### What This Project Does

Train **custom on-device wake word models** (`.tflite` + `.json` manifest) that run entirely on ESP32 hardware. No cloud STT for wake-word detection — audio leaves the device only after the wake word fires.

### Problem It Solves

The official [kahrendt/microWakeWord](https://github.com/kahrendt/microWakeWord) training path is powerful but brittle in Colab (OOM on T4, import errors, silent failures). This repo wraps that framework with:

- A **working Google Colab notebook** with fixes baked in
- **Local training** via `scripts/train_local.py` (no Jupyter, GPU on DGX Spark / x86 CUDA)
- **Sample-generation helpers** (Piper, ElevenLabs, real recording splitter)
- A **production-validated example** ([Hey Harold](examples/hey_harold/))

### Target Hardware

| Device | Status |
|--------|--------|
| M5Stack Atom Echo (ESP32) | Proven — 5 units in production |
| Nabu Casa Voice PE | Likely compatible |
| ESP32-S3 Box / Box-3 | Likely compatible |
| Generic ESP32 + I2S mic | Likely compatible |
| Home Assistant Voice Beta | Likely compatible |

### Two Training Modes

| Mode | Where | Best For |
|------|-------|----------|
| **`generate`** | Colab notebook | Fast iteration; Piper TTS generates ~30k positives + confusables from IPA |
| **`bundle`** | Colab notebook | Highest quality; upload your own zip of samples |
| **Local** | `train_local.py` | Full pipeline on your machine with GPU (DGX Spark, CUDA x86) |

---

## Architecture

### End-to-End Flow

```mermaid
flowchart LR
    subgraph SampleGen["Sample Generation"]
        A[Piper TTS] --> S[generated_samples/]
        B[ElevenLabs TTS] --> S
        C[Real recordings] --> R[real_recordings/]
        D[Confusables] --> N[confusable_negatives/]
    end

    subgraph DataPrep["Data Preparation"]
        S --> F[Feature extraction]
        R --> F
        N --> F
        HF[HuggingFace negatives] --> F
        MIT[MIT RIRs + FMA + AudioSet] --> F
    end

    subgraph Training["Training"]
        F --> T[microWakeWord MixedNet]
        T --> M[.tflite model]
        T --> J[.json manifest]
    end

    subgraph Deploy["Deployment"]
        M --> ESP[ESPHome micro_wake_word]
        J --> ESP
        ESP --> HA[Home Assistant Voice]
    end
```

### Detection Pipeline (On Device)

1. **Audio preprocessing** — 16 kHz mono → 40 spectrogram features every 10 ms (micro_speech preprocessor)
2. **Streaming inference** — MixedNet model scores wake-word probability each 30 ms window
3. **Trigger** — Sustained high confidence over `sliding_window_size` frames → wake word detected
4. **Voice assistant** — ESPHome `voice_assistant` starts STT capture (no audio lookback — model must fire fast)

### Local Training Steps

`train_local.py` runs six stages:

```
setup → data → features → train → export
```

| Step | Action |
|------|--------|
| **setup** | Install deps, clone microWakeWord, patch TF/GPU issues |
| **data** | Download negative feature zips, MIT RIRs, FMA, AudioSet |
| **features** | Augment WAVs, extract spectrogram mmap features |
| **train** | MixedNet training (45k steps default), export quantized TFLite |
| **export** | Copy `.tflite` + write ESPHome v2 manifest `.json` |

---

## Directory Structure

```
microwakeword-trainer/
├── README.md                          # Quickstart, gotchas, manifest tuning
├── PROJECT.md                         # This file — complete project docs
├── LICENSE                            # MIT
├── training_parameters.yaml           # Active training config (generated/updated by train_local.py)
│
├── notebooks/
│   └── microWakeWord_train_any_wakeword.ipynb   # Colab training notebook
│
├── scripts/
│   ├── train_local.py                 # Full local training pipeline
│   ├── piper_generate.py              # Bulk Piper TTS positives (US English, 904 speakers)
│   ├── elevenlabs_generate.py         # Accent-diverse TTS via ElevenLabs API
│   ├── split_recording.py             # Slice long recording → individual WAVs
│   └── build_notebook.py              # Regenerate the Colab notebook from source
│
├── docs/
│   ├── bring-your-own-samples.md      # BYOS / bundle mode workflow
│   └── troubleshooting.md             # Notebook + device troubleshooting
│
├── examples/
│   └── hey_harold/                    # Production-validated reference model
│       ├── hey_harold.tflite
│       ├── hey_harold.json
│       └── README.md
│
├── microWakeWord/                     # Cloned kahrendt/microWakeWord (training framework)
│   └── microwakeword/
│       ├── train.py                   # Training loop (patched for TF .numpy())
│       ├── model_train_eval.py        # CLI entry for train + eval + TFLite export
│       ├── mixednet.py                # MixedNet architecture
│       ├── data.py                    # Feature loading, sampling weights
│       ├── inference.py               # Streaming inference helpers
│       └── audio/                     # Clips, augmentation, spectrograms
│
├── piper-sample-generator/            # Vendored Piper sample generator
│
├── preview_ok_nino.py                 # Quick Piper IPA pronunciation test
├── test_ok_nino.py                    # Quick Piper plain-text test
│
│── ── Generated / cached (gitignored) ──
├── generated_samples/                 # Positive wake-word WAVs (16 kHz mono)
├── confusable_negatives/              # Hard-negative WAVs
├── real_recordings/                   # Optional real mic recordings
├── generated_augmented_features/      # Mmap spectrograms (positives)
├── confusable_features/               # Mmap spectrograms (confusables)
├── real_recording_features/           # Mmap spectrograms (real recordings)
├── negative_datasets/                 # Pre-computed negative features (HuggingFace)
│   ├── speech/
│   ├── dinner_party/
│   ├── no_speech/
│   └── dinner_party_eval/
├── mit_rirs/                          # Room impulse responses (~1.2 GB)
├── fma_16k/                           # Background music for augmentation
├── audioset_16k/                      # Background ambient for augmentation
├── piper_voices/                      # Cached Piper ONNX model
├── piper_samples/                     # Piper-generated output
├── trained_models/                    # Checkpoints, best weights, TFLite
│   └── <output_name>/
├── data_bundle.zip                    # Optional bundle for Colab `bundle` mode
└── .venv/                             # Python virtual environment
```

---

## Workflows

### A. Google Colab (Easiest)

1. Open [microWakeWord_train_any_wakeword.ipynb](notebooks/microWakeWord_train_any_wakeword.ipynb) in Colab
2. **Runtime → A100 GPU + High-RAM** (required — T4 OOMs)
3. Edit config cell:
   ```python
   WAKE_WORD = "Hey Jeeves"
   OUTPUT_NAME = "hey_jeeves"
   WAKE_WORD_IPA_US = "hˈeɪ dʒˈivz"
   MODE = "generate"   # or "bundle"
   ```
4. **Runtime → Run all** (~45 minutes)
5. Download `<output_name>.tflite` + `<output_name>.json` from Drive

### B. Local Training (This Machine)

**Prerequisites:** Positive samples in `generated_samples/`, optional confusables in `confusable_negatives/`

```bash
cd ~/Videos/microwakeword-trainer
source .venv/bin/activate

# One-time setup (deps + microWakeWord clone + GPU patches)
python scripts/train_local.py --setup

# Full pipeline
python scripts/train_local.py \
  --output-name ok_nino \
  --wake-word "Ok Nino" \
  --probability-cutoff 0.85

# Or step-by-step
python scripts/train_local.py --step data
python scripts/train_local.py --step features
python scripts/train_local.py --step train
python scripts/train_local.py --step train --resume   # resume from checkpoint
python scripts/train_local.py --step export
```

**GPU support:**
- **DGX Spark (aarch64 / GB10):** Installs CUDA 13 TensorFlow wheel from HuggingFace
- **x86_64 Linux:** `tensorflow[and-cuda]`
- **CPU fallback:** `--cpu` flag

### C. Bring Your Own Samples (BYOS)

See [docs/bring-your-own-samples.md](docs/bring-your-own-samples.md).

**Bundle layout** (zip as `data_bundle.zip`):

```
generated_samples/        # Positive samples (.wav, 16 kHz mono)
real_recordings/          # Optional real mic recordings
confusable_negatives/     # Optional hard negatives
```

**Build samples locally:**

```bash
# Real recordings from one long file
python scripts/split_recording.py path/to/recording.m4a --label your_name

# Piper bulk US-English (~3000 samples, ~10 min on 6-core CPU)
python scripts/piper_generate.py --count 3000

# ElevenLabs accent-diverse (requires API key)
export ELEVENLABS_API_KEY=sk_xxx
python scripts/elevenlabs_generate.py --phrase "Ok Nino" --mode italian --count 2000
```

---

## Scripts Reference

### `scripts/train_local.py`

Main local training orchestrator.

| Flag | Default | Description |
|------|---------|-------------|
| `--step` | `all` | `setup`, `data`, `features`, `train`, `export`, or `all` |
| `--setup` | — | Alias for `--step setup` |
| `--resume` | — | Resume training from `trained_models/<name>/restore/` |
| `--cpu` | — | Allow CPU-only (skip GPU TensorFlow wheel) |
| `--output-name` | `ok_nino` | Model output basename |
| `--wake-word` | `Ok Nino` | Display name in manifest |
| `--author` | `Chakri K` | Author field in manifest |
| `--author-website` | GitHub URL | Website in manifest |
| `--probability-cutoff` | `0.85` | Detection threshold |
| `--sliding-window-size` | `5` | Frames for sustained detection |
| `--tensor-arena-size` | `50000` | ESP32 memory for TFLite runtime |
| `--language` | `en` | Repeatable; trained languages list |

**Patches applied automatically:**
- `train.py` — `.numpy()` guard for newer TensorFlow
- `audio_utils.py` — GPU routing for spectrogram extraction (not hardcoded `/cpu:0`)

### `scripts/piper_generate.py`

Generates US-English positive samples via Piper TTS (904 LibriTTS-R speakers).

```bash
python scripts/piper_generate.py --count 3000
python scripts/piper_generate.py --list-speakers
python scripts/piper_generate.py --count 100 --speakers 0,42,123
```

Output: `piper_samples/` (move to `generated_samples/` for training)

### `scripts/elevenlabs_generate.py`

Accent-diverse samples via ElevenLabs API.

Modes: `italian`, `cloned`, `diverse`

```bash
python scripts/elevenlabs_generate.py --phrase "Ok Nino" --mode italian --count 2000
python scripts/elevenlabs_generate.py --list-italian-voices
```

API key from: `ELEVENLABS_API_KEY` env, `.env`, or `~/.elevenlabs.env`

### `scripts/split_recording.py`

Slices one long recording into individual 16 kHz mono WAVs using ffmpeg `silencedetect`.

```bash
python scripts/split_recording.py recording.m4a --label chakri
python scripts/split_recording.py recording.wav --silence-db -35 --min-silence 0.5
```

Output: `real_recordings/<label>/<label>_0001.wav ...`

### `scripts/build_notebook.py`

Regenerates `notebooks/microWakeWord_train_any_wakeword.ipynb` from Python source cells.

---

## Configuration

### `training_parameters.yaml`

Generated by `train_local.py` before training. Key fields:

| Field | Default | Purpose |
|-------|---------|---------|
| `train_dir` | `trained_models/<output_name>` | Checkpoints, logs, TFLite output |
| `batch_size` | `256` | Training batch size |
| `training_steps` | `[25000, 20000]` | Two-phase training (45k total) |
| `learning_rates` | `[0.001, 0.0001]` | Per-phase learning rate |
| `positive_class_weight` | `[2, 2]` | Weight for wake-word class |
| `negative_class_weight` | `[40, 50]` | Weight for non-wake class |
| `clip_duration_ms` | `1500` | Spectrogram window length |
| `window_step_ms` | `10` | Feature stride |
| `target_minimization` | `0.4` | Target false accepts/hour |
| `minimization_metric` | `ambient_false_positives_per_hour` | Primary metric to minimize |
| `maximization_metric` | `average_viable_recall` | Secondary metric to maximize |

### Feature Sets (in `features:` list)

| Directory | truth | sampling_weight | penalty_weight | Role |
|-----------|-------|-----------------|----------------|------|
| `generated_augmented_features` | true | 8.0 | 2.0 | Positive wake word |
| `negative_datasets/speech` | false | 10.0 | 2.5 | General speech negatives |
| `negative_datasets/dinner_party` | false | 15.0 | 3.0 | Multi-speaker ambient |
| `negative_datasets/no_speech` | false | 5.0 | 1.0 | Non-speech sounds |
| `negative_datasets/dinner_party_eval` | false | 0.0 | 1.0 | Eval-only ambient |
| `confusable_features` | false | 8.0 | 5.0 | Hard phonetic negatives |
| `real_recording_features` | true | 8.0 | 2.0 | Real mic positives (optional) |

### ESPHome Manifest (`.json`)

```json
{
  "type": "micro",
  "wake_word": "Ok Nino",
  "author": "Chakri K",
  "website": "https://github.com/yourname",
  "model": "ok_nino.tflite",
  "trained_languages": ["en"],
  "version": 2,
  "micro": {
    "probability_cutoff": 0.85,
    "feature_step_size": 10,
    "sliding_window_size": 5,
    "tensor_arena_size": 50000,
    "minimum_esphome_version": "2024.7.0"
  }
}
```

### Manifest Tuning (Post-Deploy, No Retraining)

| Symptom | Fix |
|---------|-----|
| Doesn't fire on wake word | Lower `probability_cutoff` (0.7, 0.6) |
| Too many false triggers | Raise `probability_cutoff` (0.92, 0.95) |
| LED fires but no STT | Keep `sliding_window_size: 5`; check leading silence in samples |
| `Failed to allocate tensors` | Raise `tensor_arena_size` (50000, 80000) |

---

## Data & Feature Sets

### Positive Samples

- **Format:** 16 kHz, mono, 16-bit PCM WAV
- **Trim:** ~80 ms head + 80 ms tail silence (helper scripts enforce this)
- **Sources:** Piper TTS, ElevenLabs TTS, real recordings

### Confusables (Hard Negatives)

Phrases that sound like the wake word but should NOT trigger:

- Phonetic neighbors ("Ok Nino" → "Okay Nino", "Oh Nino")
- Bare name without prefix
- Other assistant wake words ("Okay Google", "Hey Siri", "Okay Nabu")
- Generic "hey X" phrases

Each confusable gets heavy `penalty_weight` (5.0) during training.

### Negative Datasets (HuggingFace)

Downloaded from `kahrendt/microwakeword`:

- `speech.zip` — general speech
- `dinner_party.zip` — multi-speaker conversation
- `no_speech.zip` — non-speech ambient
- `dinner_party_eval.zip` — evaluation ambient splits

### Augmentation Corpora

| Source | Size | Purpose |
|--------|------|---------|
| MIT RIRs (OpenSLR 28) | ~1.2 GB | Room impulse response reverb |
| FMA extra-small | ~174 MB | Background music |
| AudioSet shard 09 | 500 clips | Diverse ambient background |

### Augmentation Probabilities

Applied during feature extraction:

| Augmentation | Probability |
|--------------|-------------|
| AddBackgroundNoise | 0.85 |
| Gain | 1.00 |
| RIR (reverb) | 0.60 |
| AddColorNoise | 0.20 |
| SevenBandParametricEQ | 0.15 |
| PitchShift | 0.15 |
| TanhDistortion | 0.10 |
| BandStopFilter | 0.10 |
| GainTransition | 0.25 |

---

## Training Pipeline

### Feature Extraction Splits

| Split | repetition | slide_frames | Purpose |
|-------|------------|--------------|---------|
| training | 3 | 10 | Train set (oversampled) |
| validation | 1 | 10 | Validation during training |
| testing | 1 | 1 | Final test evaluation |

Features stored as **RaggedMmap** folders (`*/wakeword_mmap/`) for fast disk I/O.

### Training Command (Internal)

```bash
PYTHONPATH=microWakeWord python -m microwakeword.model_train_eval \
  --training_config training_parameters.yaml \
  --train 1 \
  --restore_checkpoint 0 \
  --test_tflite_streaming_quantized 1 \
  --use_weights best_weights \
  mixednet \
  --pointwise_filters 64,64,64,64 \
  --repeat_in_block 1,1,1,1 \
  --mixconv_kernel_sizes "[5], [7,11], [9,15], [23]" \
  --residual_connection 0,0,0,0 \
  --first_conv_filters 32 \
  --first_conv_kernel_size 5 \
  --stride 3
```

### Output Artifacts

After training + export:

```
trained_models/<output_name>/
├── restore/                           # Checkpoints (for --resume)
├── best_weights/                      # Best model weights
├── tflite_stream_state_internal_quant/
│   └── stream_state_internal_quant.tflite
├── model_summary.txt
└── training_config.yaml

<output_name>.tflite                   # Copied to repo root on export
<output_name>.json                     # ESPHome manifest
```

---

## Model Architecture

**MixedNet** — streaming keyword spotting with mixed depthwise convolutions.

Based on [Streaming Keyword Spotting on Mobile Devices](https://arxiv.org/pdf/2005.06720.pdf) (Google Research kws_streaming).

| Parameter | Value |
|-----------|-------|
| Architecture | `mixednet` |
| First conv filters | 32 |
| First conv kernel | 5 |
| Stride | 3 |
| Pointwise filters | 64, 64, 64, 64 |
| MixConv kernel sizes | [5], [7,11], [9,15], [23] |
| Input shape | (256, 204, 40) spectrogram features |
| Output | Wake-word probability (0–1) |

Training uses **SpecAugment** (time/freq masking) and quantizes to **int8 TFLite Micro** for ESP32 deployment.

Typical exported model size: **~60 KB** (similar to Hey Harold).

---

## Deployment (ESPHome)

### 1. Copy Files

Place `<output_name>.tflite` and `<output_name>.json` next to your ESPHome YAML (or in a subdirectory).

### 2. ESPHome Config

```yaml
micro_wake_word:
  models:
    - model: ok_nino.json
  on_wake_word_detected:
    - voice_assistant.start:

voice_assistant:
  microphone: ...
  speaker: ...
  # Optional: mute internal speaker on Atom Echo
  # volume_multiplier: 0.001
```

### 3. Compile & Flash

```bash
esphome compile your_device.yaml
esphome upload your_device.yaml
```

### 4. Test & Tune

Say the wake word → LED should fire → voice pipeline activates. Adjust manifest values if needed (no retraining).

---

## Dependencies

### Python (via `train_local.py --setup`)

```
audiomentations>=0.36.0
audio_metadata
datasets>=2.18.0,<3.0.0
mmap_ninja
numpy
pymicro-features
pyyaml
scipy
tensorflow>=2.16          # or CUDA wheel on aarch64/x86
tqdm
webrtcvad-wheels
ai-edge-litert
huggingface_hub
imageio-ffmpeg
tensorboard
git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238...
```

### System Tools

- `ffmpeg` (or bundled via `imageio-ffmpeg`)
- `wget`, `unzip` (for MIT RIR download)
- `git` (to clone microWakeWord)

### Colab Requirements

- **A100 GPU + High-RAM** runtime
- Google Drive mount for output

---

## Current Project State (Ok Nino)

This workspace is actively training a custom **"Ok Nino"** wake word.

| Item | Value |
|------|-------|
| Output name | `ok_nino` |
| Wake word | `Ok Nino` |
| Positive samples | ~30,000 WAVs in `generated_samples/` |
| Confusable negatives | ~19,000 WAVs in `confusable_negatives/` |
| Training dir | `trained_models/ok_nino/` |
| Default cutoff | 0.85 |
| Sliding window | 5 |
| Tensor arena | 50000 |

**IPA pronunciation (Piper):** `oʊˈkeɪ ˈniːnoʊ` — test with `preview_ok_nino.py`

**Resume training:**

```bash
source .venv/bin/activate
python scripts/train_local.py --step train --resume
```

---

## Vendored / Submodule Code

| Path | Source | Purpose |
|------|--------|---------|
| `microWakeWord/` | [kahrendt/microWakeWord](https://github.com/kahrendt/microWakeWord) | Training framework, MixedNet, feature pipeline |
| `piper-sample-generator/` | [rhasspy/piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) | Local TTS sample generation |

Cloned automatically by `train_local.py --setup` if missing.

---

## Troubleshooting

Full guide: [docs/troubleshooting.md](docs/troubleshooting.md)

### Common Issues

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError: microwakeword` | Re-run setup cell / `train_local.py --setup` |
| T4 OOM in Colab | Use A100 + High-RAM |
| No GPU visible | Run `--setup` on DGX; check CUDA wheel |
| `Failed to allocate tensors` (device) | Raise `tensor_arena_size` in manifest |
| Wake word doesn't fire | Lower `probability_cutoff` |
| Too many false positives | Raise cutoff; add more confusables |
| Fires on bare name | Add bare name to confusables, retrain |

### Colab Gotchas (Do Not Undo)

1. A100 + High-RAM required
2. Do NOT `pip install -e ./microWakeWord` (needs kernel restart)
3. Do NOT `pip install ./microWakeWord` (missing `audio/` subpackage)
4. Subprocess training needs `PYTHONPATH=/content/microWakeWord`
5. `voice_assistant` has no audio lookback — model must fire fast

---

## License & Acknowledgements

**License:** MIT — see [LICENSE](LICENSE)

### Upstream Projects

- [kahrendt/microWakeWord](https://github.com/kahrendt/microWakeWord) — training framework
- [malonestar/microWakeWord-data](https://github.com/malonestar/microWakeWord-data) — notebook patterns
- [esphome/micro-wake-word-models](https://github.com/esphome/micro-wake-word-models) — reference manifests
- [rhasspy/piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) — TTS generation
- [Open Home Foundation](https://www.openhomefoundation.org/) — wake-word ecosystem funding

### Reference Example

[examples/hey_harold/](examples/hey_harold/) — production model trained on 4774 positives + 1900 hard negatives, deployed to 5× M5Stack Atom Echo units.

---

*Generated for the microwakeword-trainer workspace. For quick start, see [README.md](README.md).*
