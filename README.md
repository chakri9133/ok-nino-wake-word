# Ok Nino Wake Word

Tools and exported models for training and testing small wake-word detectors based on [microWakeWord](https://github.com/kahrendt/microWakeWord). The repository contains an **Ok Nino** model and several experimental **namaste** models, a local training pipeline, sample-generation scripts, and a browser-based recording tool.

Repository: https://github.com/chakri9133/ok-nino-wake-word

## Models

| Wake word | Model | Manifest | Notes |
| --- | --- | --- | --- |
| Ok Nino | [ok_nino_v6.tflite](ok_nino_v6.tflite) | [ok_nino_v6.json](ok_nino_v6.json) | Small model; manifest cutoff 0.40, window 5, arena 50,000 bytes. |
| namaste | [namaste_v1_fp16.tflite](namaste_v1_fp16.tflite), [v2](namaste_v2_fp16.tflite), [v3](namaste_v3_fp16.tflite), [v4 large](namaste_v4_large_fp16.tflite) | Matching `.json` files alongside the models | FP16 experiments; v4's manifest requests a 2,000,000-byte tensor arena. Check device memory and compatibility before deployment. |

The manifests contain the model filename and detection settings. These files are provided as artifacts; accuracy, false-trigger rate, and hardware performance depend on the microphone and environment and should be measured on the intended device.

### ESPHome example

Place the Ok Nino model and manifest next to your ESPHome configuration, and refer to the local manifest:

```yaml
micro_wake_word:
  models:
    - model: ok_nino_v6.json
  on_wake_word_detected:
    - voice_assistant.start:
```

Integrate this into a complete ESPHome device configuration with a microphone and voice assistant. Test on the actual device and adjust the manifest cutoff and window to balance missed activations against false triggers. The manifest declares a minimum ESPHome version of 2024.7.0.

## Clone

```bash
git clone https://github.com/chakri9133/ok-nino-wake-word.git
cd ok-nino-wake-word
```

Audio samples, datasets, generated features, checkpoints, voice files, virtual environments and local logs are excluded from Git. Exported TFLite models and their JSON manifests are included.

## Record namaste samples

Run the local recorder with Python:

```powershell
python namaste/server.py
```

Open <http://127.0.0.1:8765>, allow microphone access and record. The server saves 16 kHz mono PCM WAV files in `namaste/real_samples/`; that folder is ignored by Git.

## Test a model on Windows

The microphone tester uses `numpy`, `sounddevice`, `ai-edge-litert`, and `pymicro-features`. Install them in a suitable Python environment, then:

```powershell
python -m pip install numpy sounddevice ai-edge-litert pymicro-features
python testing/test_wake_word.py --list-devices
python testing/test_wake_word.py --device <device-id>
```

By default it loads the namaste v4 large model and manifest and plays a beep when it detects the phrase. Use `--model` and `--manifest` to choose another pair; use `--help` for microphone channel and threshold options. The tester uses Windows `winsound`. Microphone selection and model inference need to be checked on your machine.

## Training and sample generation

The local pipeline performs setup, negative-data download, feature extraction, training and export. Linux or WSL with a compatible GPU is recommended for GPU training. Check Python, TensorFlow and GPU availability before a long run. Setup installs packages and may download large resources:

```bash
python3 -m venv .venv
source .venv/bin/activate
python scripts/train_local.py --setup
python scripts/train_local.py --help
```

For CPU setup use `--setup --cpu`. Generate or supply positive WAVs and hard negatives before training. Examples of available generators:

```bash
python scripts/generate_ok_nino_samples.py --help
python scripts/generate_ok_nino_hard_negatives.py --help
python scripts/generate_namaste_samples.py --help
python scripts/generate_namaste_hard_negatives.py --help
```

Piper generation requires the corresponding Piper voice and runtime; see the scripts for their paths and options. The pipeline also downloads negative feature datasets and room impulse responses. Its stages can be invoked with `--step data`, `--step features`, `--step train`, and `--step export`; pass the same relevant output name and data directories to each stage. `--resume` requests checkpoint resumption. `training_parameters.yaml` records a namaste v4 configuration and the trainer may rewrite it for a new run.

**Dataset paths:** Audio in the existing local workspace was consolidated under `dataset/`, preserving its former folder structure. The training and helper scripts still default to paths such as `namaste/generated_samples/`, `namaste/hard_negatives/`, `namaste/real_samples/`, and `mit_rirs/`; they do not automatically search `dataset/`. Restore or copy the required audio to the paths expected by a chosen workflow, or explicitly configure supported input paths. The `data` stage can download missing resources. The WSL convenience scripts contain machine-specific environment paths; inspect them before use. In particular, `train_namaste_wsl.sh` deletes the existing `namaste/confusable_features` directory before regenerating features.

## Project layout

```text
scripts/                 Training, generation, recording-split and notebook helpers
microWakeWord/           Included training and inference framework
piper-sample-generator/  Included Piper sample-generation code
namaste/                 Local recorder and static browser UI
       (ignored)          Samples and generated feature directories
testing/                 Windows microphone tester
notebooks/               Training notebook
docs/                    Sample preparation and troubleshooting guides
*.tflite, *.json         Exported models and matching manifests
```

Piper's augmentation script expects WAV impulse responses under `piper-sample-generator/piper_sample_generator/impulses/`. Audio files are intentionally excluded, so provide those locally before using that augmentation path. The training pipeline separately expects MIT room impulse responses in `mit_rirs/`.

## Further documentation

- [Bring your own samples](docs/bring-your-own-samples.md)
- [Troubleshooting](docs/troubleshooting.md)
- [microWakeWord documentation](microWakeWord/README.md)
- [Piper sample generator documentation](piper-sample-generator/README.md)

These upstream and historical guides may describe older paths or configurations; check the current scripts before running them.

## Credits and license

Built on [microWakeWord](https://github.com/kahrendt/microWakeWord) and [piper-sample-generator](https://github.com/rhasspy/piper-sample-generator). See [LICENSE](LICENSE) and the licenses in the included project directories.
