#!/usr/bin/env python3
"""
Train a microWakeWord model entirely on your machine — no Jupyter, no Colab.

Prerequisites (you already have these for Ok Nino):
  generated_samples/*.wav       positive samples
  confusable_negatives/*.wav    hard negatives (optional but recommended)

Usage:
  cd ~/Videos/microwakeword-trainer
  source .venv/bin/activate
  python scripts/train_local.py --setup          # once: deps + clone microWakeWord
  python scripts/train_local.py                  # full pipeline
  python scripts/train_local.py --step train     # resume from a step

Steps: setup → data → features → train → export
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MWW_DIR = REPO_ROOT / "microWakeWord"

# Standard pip tensorflow on aarch64 is CPU-only. This wheel enables GB10 / CUDA 13:
# https://huggingface.co/Qanatpharma/tensorflow-2.21.0-cuda13-aarch64
TF_GPU_WHEELS = {
    (3, 10): "https://huggingface.co/Qanatpharma/tensorflow-2.21.0-cuda13-aarch64/resolve/main/tensorflow-2.21.0-cp310-cp310-linux_aarch64.whl",
    (3, 11): "https://huggingface.co/Qanatpharma/tensorflow-2.21.0-cuda13-aarch64/resolve/main/tensorflow-2.21.0-cp311-cp311-linux_aarch64.whl",
    (3, 12): "https://huggingface.co/Qanatpharma/tensorflow-2.21.0-cuda13-aarch64/resolve/main/tensorflow-2.21.0-cp312-cp312-linux_aarch64.whl",
    (3, 13): "https://huggingface.co/Qanatpharma/tensorflow-2.21.0-cuda13-aarch64/resolve/main/tensorflow-2.21.0-cp313-cp313-linux_aarch64.whl",
}

DEPS = [
    "audiomentations>=0.36.0",
    "audio_metadata",
    "datasets>=2.18.0,<3.0.0",
    "mmap_ninja",
    "numpy",
    "pymicro-features",
    "pyyaml",
    "scipy",
    "tensorflow>=2.16",
    "tqdm",
    "webrtcvad-wheels",
    "ai-edge-litert",
    "huggingface_hub",
    "imageio-ffmpeg",
    "tensorboard",
    "git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f",
]

NEGATIVE_ZIPS = (
    "speech.zip",
    "dinner_party.zip",
    "no_speech.zip",
    "dinner_party_eval.zip",
)
HF_DATASET = "kahrendt/microwakeword"

SPLIT_CONFIG = {
    "training": {"split_name": "train", "repetition": 3, "slide_frames": 10},
    "validation": {"split_name": "validation", "repetition": 1, "slide_frames": 10},
    "testing": {"split_name": "test", "repetition": 1, "slide_frames": 1},
}


def log(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str] | str, *, shell: bool = False, env: dict | None = None,
        cwd: Path | None = None) -> None:
    log(f"$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    subprocess.run(cmd, check=True, shell=shell, env=env, cwd=cwd)


def count_wavs(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.suffix == ".wav")


def install_tensorflow(use_gpu: bool) -> None:
    """Install TensorFlow — GPU wheel on Linux aarch64 (DGX Spark), else pip default."""
    ver = sys.version_info[:2]
    if use_gpu and platform.machine() == "aarch64" and ver in TF_GPU_WHEELS:
        log(f"Installing GPU TensorFlow for Python {ver[0]}.{ver[1]} (GB10 / CUDA 13)...")
        run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
             TF_GPU_WHEELS[ver]])
        return
    if use_gpu and platform.system() == "Linux" and platform.machine() == "x86_64":
        log("Installing TensorFlow with CUDA (x86_64)...")
        run([sys.executable, "-m", "pip", "install", "-q", "tensorflow[and-cuda]>=2.16"])
        return
    log("Installing TensorFlow (CPU)...")
    run([sys.executable, "-m", "pip", "install", "-q", "tensorflow>=2.16"])


def configure_gpu(required: bool = True) -> None:
    """Enable TensorFlow GPU memory growth and verify a device is visible."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        if required:
            sys.exit(
                "ERROR: No GPU visible to TensorFlow.\n"
                "  On DGX Spark run: python scripts/train_local.py --setup\n"
                "  (installs the GB10 CUDA TensorFlow wheel)\n"
                "  Or pass --cpu to allow CPU-only training."
            )
        log("WARNING: No GPU — training will use CPU")
        return

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    log(f"TensorFlow GPU: {gpus[0].name} (CUDA built: {tf.test.is_built_with_cuda()})")


def patch_mww_for_gpu() -> None:
    """Route TF microfrontend spectrograms to GPU instead of hardcoded /cpu:0."""
    path = MWW_DIR / "microwakeword" / "audio" / "audio_utils.py"
    src = path.read_text(encoding="utf-8")
    marker = "# train_local_gpu"
    if marker in src:
        return
    old = '    with tf.device("/cpu:0"):'
    new = (
        f"    {marker}\n"
        '    _gpus = tf.config.list_physical_devices("GPU")\n'
        '    with tf.device("/GPU:0" if _gpus else "/CPU:0"):'
    )
    if old not in src:
        log("WARNING: could not patch audio_utils.py for GPU — spectrograms may stay on CPU")
        return
    path.write_text(src.replace(old, new, 1), encoding="utf-8")
    log("Patched audio_utils.py — TF spectrograms use GPU when available")


def enable_gpu_feature_extraction() -> None:
    """Use TF (GPU) microfrontend instead of pymicro-features (CPU) for spectrograms."""
    import microwakeword.audio.audio_utils as au

    _orig = au.generate_features_for_clip

    def _gpu_features(audio_samples, step_ms=20, use_c=True):
        return _orig(audio_samples, step_ms, use_c=False)

    au.generate_features_for_clip = _gpu_features


def setup(use_gpu: bool = True, *, force: bool = False) -> None:
    if not force and (MWW_DIR / "microwakeword" / "train.py").is_file():
        try:
            import tensorflow as tf
            if use_gpu and tf.test.is_built_with_cuda() and tf.config.list_physical_devices("GPU"):
                sys.path.insert(0, str(MWW_DIR))
                log("=== setup: already done (GPU TensorFlow + microWakeWord) — skipping ===")
                return
        except ImportError:
            pass
    log("=== setup: install deps + microWakeWord ===")
    deps = [d for d in DEPS if not d.startswith("tensorflow")]
    run([sys.executable, "-m", "pip", "install", "-q"] + deps)
    install_tensorflow(use_gpu)

    if not MWW_DIR.is_dir():
        run(["git", "clone", "--depth", "1", "https://github.com/kahrendt/microWakeWord", str(MWW_DIR)])

    train_py = MWW_DIR / "microwakeword" / "train.py"
    src = train_py.read_text(encoding="utf-8")
    patched = re.sub(
        r'(\b[a-zA-Z_]+\["[a-z]+"\])\.numpy\(\)',
        r'(\1.numpy() if hasattr(\1, "numpy") else \1)',
        src,
    )
    if patched != src:
        train_py.write_text(patched, encoding="utf-8")
        log(f"Patched {patched.count('hasattr') - src.count('hasattr')} .numpy() calls in train.py")

    if use_gpu:
        patch_mww_for_gpu()

    sys.path.insert(0, str(MWW_DIR))
    configure_gpu(required=use_gpu)
    from microwakeword.audio.augmentation import Augmentation  # noqa: F401
    from microwakeword.audio.clips import Clips  # noqa: F401
    from microwakeword.audio.spectrograms import SpectrogramGeneration  # noqa: F401
    log("OK: microwakeword imports clean")


TRAINING_STEPS = [25000, 20000]


def augmented_features_dir(positives_dir: str) -> str:
    """Map generated_samples_v2 → generated_augmented_features_v2."""
    if positives_dir == "generated_samples":
        return "generated_augmented_features"
    return positives_dir.replace("generated_samples", "generated_augmented_features", 1)


def side_features_dir(source_dir: str, default_source: str, default_features: str) -> str:
    """Keep Ok Nino feature folders, and give other datasets their own."""
    if source_dir == default_source:
        return default_features
    return str(Path(source_dir).with_name(default_features))


def ensure_samples(positives_dir: str = "generated_samples", confusable_dir: str = "confusable_negatives") -> None:
    pos = count_wavs(REPO_ROOT / positives_dir)
    neg = count_wavs(REPO_ROOT / confusable_dir)
    log(f"{positives_dir}: {pos} WAVs")
    log(f"{confusable_dir}: {neg} WAVs")
    if pos == 0:
        sys.exit(f"ERROR: {positives_dir}/ is empty — generate positives first.")


def _has_mmap_features(path: Path) -> bool:
    """True if a negative feature dir looks extracted (mmap ninja layout)."""
    if not path.is_dir():
        return False
    # Most zips: training/*_mmap/ ; dinner_party_eval: validation_ambient|testing_ambient/*_mmap/
    return any(path.rglob("*_mmap"))


def download_negative_features() -> None:
    """Download pre-computed negative spectrogram features from HuggingFace."""
    import zipfile
    from huggingface_hub import hf_hub_download

    neg_dir = REPO_ROOT / "negative_datasets"
    neg_dir.mkdir(parents=True, exist_ok=True)

    for fname in NEGATIVE_ZIPS:
        name = fname.replace(".zip", "")
        dest = neg_dir / name
        if _has_mmap_features(dest):
            log(f"negative_datasets/{name}: cached, skipping")
            continue
        log(f"Downloading {fname} from {HF_DATASET} (may take several minutes)...")
        zip_path = Path(hf_hub_download(HF_DATASET, fname, repo_type="dataset"))
        log(f"Extracting {fname}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(neg_dir)
        if not _has_mmap_features(dest):
            sys.exit(f"ERROR: {fname} extracted but {dest} looks empty — check disk space.")


RIRS_ZIP_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
RIRS_ZIP_BYTES = 1_311_166_223


def _has_mit_rirs(mit: Path) -> bool:
    return any(mit.rglob("*.wav"))


def _valid_zip(path: Path) -> bool:
    import zipfile

    try:
        with zipfile.ZipFile(path) as zf:
            return zf.testzip() is None
    except zipfile.BadZipFile:
        return False


def download_mit_rirs() -> None:
    mit = REPO_ROOT / "mit_rirs"
    mit.mkdir(parents=True, exist_ok=True)
    if _has_mit_rirs(mit):
        log("mit_rirs: cached, skipping")
        return

    zip_path = mit / "rirs_noises.zip"
    if zip_path.is_file() and zip_path.stat().st_size == RIRS_ZIP_BYTES and _valid_zip(zip_path):
        pass
    else:
        if zip_path.is_file() and zip_path.stat().st_size < RIRS_ZIP_BYTES:
            mb = zip_path.stat().st_size // 1_048_576
            total_mb = RIRS_ZIP_BYTES // 1_048_576
            log(f"mit_rirs: resuming download ({mb} / {total_mb} MB)...")
        elif zip_path.is_file():
            log("mit_rirs: corrupt zip, re-downloading (~1.2 GB)...")
            zip_path.unlink()
        else:
            log("Downloading MIT room impulse responses (~1.2 GB)...")
        run(f"wget -c -O rirs_noises.zip {RIRS_ZIP_URL}", shell=True, cwd=mit)

    log("Extracting rirs_noises.zip (may take a minute)...")
    run("unzip -q -o rirs_noises.zip", shell=True, cwd=mit)
    if not _has_mit_rirs(mit):
        sys.exit("ERROR: mit_rirs extracted but no .wav impulse responses found")


def _ffmpeg_exe() -> str:
    """System ffmpeg, or bundled binary from imageio-ffmpeg (no sudo needed)."""
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _convert_to_16k_wav(src: Path, dst: Path) -> None:
    """Resample any audio file to 16 kHz mono PCM WAV via ffmpeg."""
    subprocess.run(
        [_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(src), "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(dst)],
        check=True,
    )


def _batch_convert_audio(inputs: list[Path], out_dir: Path, prefix: str, desc: str) -> None:
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Converting {len(inputs)} clips to 16 kHz WAV ({desc})...")
    for i, src in enumerate(tqdm(inputs, desc=desc)):
        dst = out_dir / f"{prefix}_{i:05d}.wav"
        if dst.exists():
            continue
        _convert_to_16k_wav(src, dst)


def download_fma_16k() -> None:
    """Background noise corpus for augmentation (FMA extra-small, converted to 16 kHz WAV)."""
    import zipfile
    from huggingface_hub import hf_hub_download

    out_dir = REPO_ROOT / "fma_16k"
    mp3s = sorted((REPO_ROOT / "fma").rglob("*.mp3")) if (REPO_ROOT / "fma").is_dir() else []
    if out_dir.is_dir() and len(list(out_dir.glob("*.wav"))) >= len(mp3s) and mp3s:
        log("fma_16k: cached, skipping")
        return

    log("Downloading FMA extra-small for background augmentation (~174 MB)...")
    fma_dir = REPO_ROOT / "fma"
    fma_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(hf_hub_download(
        "mchl914/fma_xsmall", "fma_xs.zip", repo_type="dataset",
    ))
    if not mp3s:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(fma_dir)
        mp3s = sorted(fma_dir.rglob("*.mp3"))
    if not mp3s:
        sys.exit("ERROR: fma_xs.zip extracted but no .mp3 files found")

    _batch_convert_audio(mp3s, out_dir, "fma", "fma_16k")


def download_audioset_16k() -> None:
    """One AudioSet parquet shard for background augmentation (16 kHz WAV)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    shard = "data/bal_train/09.parquet"
    out_dir = REPO_ROOT / "audioset_16k"
    expected = 500  # rows in bal_train/09.parquet

    if out_dir.is_dir() and len(list(out_dir.glob("*.wav"))) >= expected:
        log("audioset_16k: cached, skipping")
        return

    log("Downloading AudioSet shard 09 (parquet) for background augmentation...")
    parquet_path = Path(hf_hub_download("agkphysics/AudioSet", shard, repo_type="dataset"))
    table = pq.read_table(parquet_path, columns=["audio"])
    if table.num_rows != expected:
        expected = table.num_rows

    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_exe()
    log(f"Converting {expected} AudioSet clips to 16 kHz WAV...")
    for i in tqdm(range(expected), desc="audioset_16k"):
        dst = out_dir / f"audioset_{i:05d}.wav"
        if dst.exists():
            continue
        flac_bytes = table.column("audio")[i].as_py()["bytes"]
        subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
             "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-acodec", "pcm_s16le", str(dst)],
            input=flac_bytes,
            check=True,
        )


def download_data() -> None:
    log("=== data: download negative feature sets + augmentation corpora ===")
    download_negative_features()
    download_mit_rirs()
    download_fma_16k()
    download_audioset_16k()
    log("All negative datasets ready")


def _build_augmenter():
    from microwakeword.audio.augmentation import Augmentation

    return Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.15,
            "TanhDistortion": 0.10,
            "PitchShift": 0.15,
            "BandStopFilter": 0.10,
            "AddColorNoise": 0.20,
            "AddBackgroundNoise": 0.85,
            "Gain": 1.00,
            "GainTransition": 0.25,
            "RIR": 0.60,
        },
        impulse_paths=["mit_rirs"],
        background_paths=["fma_16k", "audioset_16k"],
        background_min_snr_db=-5,
        background_max_snr_db=20,
        min_jitter_s=0.10,
        max_jitter_s=0.50,
    )


def _extract_features(clips, augmenter, out_root: str) -> None:
    from mmap_ninja.ragged import RaggedMmap
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    os.makedirs(out_root, exist_ok=True)
    for split, cfg in SPLIT_CONFIG.items():
        out = f"{out_root}/{split}"
        mmap = f"{out}/wakeword_mmap"
        if os.path.isdir(mmap) and os.listdir(mmap):
            log(f"  {out_root}/{split}: cached, skipping")
            continue
        if os.path.isdir(mmap):
            shutil.rmtree(mmap)
        os.makedirs(out, exist_ok=True)
        log(f"  {out_root}/{split}: generating (rep={cfg['repetition']}, slide={cfg['slide_frames']})...")
        sg = SpectrogramGeneration(
            clips=clips, augmenter=augmenter,
            slide_frames=cfg["slide_frames"], step_ms=10,
        )
        RaggedMmap.from_generator(
            out_dir=mmap,
            batch_size=200,
            verbose=True,
            sample_generator=sg.spectrogram_generator(
                split=cfg["split_name"], repeat=cfg["repetition"]
            ),
        )


def _has_positive_features(positives_features_dir: str) -> bool:
    mmap = REPO_ROOT / positives_features_dir / "training" / "wakeword_mmap"
    return mmap.is_dir() and any(mmap.iterdir())


def extract_features(
    use_gpu: bool = True,
    positives_dir: str = "generated_samples",
    confusable_dir: str = "confusable_negatives",
    real_dir: str = "real_recordings",
) -> None:
    positives_features = augmented_features_dir(positives_dir)
    log(f"=== features: augment + spectrogram extraction ({positives_dir}) ===")
    download_mit_rirs()
    if not _has_mit_rirs(REPO_ROOT / "mit_rirs"):
        sys.exit("ERROR: mit_rirs has no impulse-response WAVs — wait for download to finish, then re-run --step data")
    sys.path.insert(0, str(MWW_DIR))
    if use_gpu:
        configure_gpu(required=True)
        enable_gpu_feature_extraction()
        log("Spectrogram extraction: TensorFlow on GPU")
    else:
        log("Spectrogram extraction: pymicro-features on CPU")
    sys.path.insert(0, str(MWW_DIR))
    from microwakeword.audio.clips import Clips

    augmenter = _build_augmenter()

    clips = Clips(
        input_directory=positives_dir,
        file_pattern="*.wav",
        max_clip_duration_s=None,
        remove_silence=True,
        random_split_seed=42,
        split_count=0.1,
    )
    _extract_features(clips, augmenter, positives_features)
    log("Positive features ready")

    conf_features = side_features_dir(confusable_dir, "confusable_negatives", "confusable_features")
    conf_dir = REPO_ROOT / confusable_dir
    if conf_dir.is_dir() and any(conf_dir.glob("*.wav")):
        log(f"Generating confusable features from {confusable_dir}...")
        conf_clips = Clips(
            input_directory=confusable_dir,
            file_pattern="*.wav",
            max_clip_duration_s=None,
            remove_silence=True,
            random_split_seed=42,
            split_count=0.1,
        )
        _extract_features(conf_clips, augmenter, conf_features)
        log("Confusable features ready")

    real_features = side_features_dir(real_dir, "real_recordings", "real_recording_features")
    real_path = REPO_ROOT / real_dir
    if real_path.is_dir() and any(real_path.glob("*.wav")):
        log(f"Generating real-recording features from {real_dir}...")
        real_clips = Clips(
            input_directory=real_dir,
            file_pattern="*.wav",
            max_clip_duration_s=None,
            remove_silence=True,
            random_split_seed=42,
            split_count=0.1,
        )
        _extract_features(real_clips, augmenter, real_features)
        log("Real-recording features ready")


def write_training_yaml(
    output_name: str,
    positives_features_dir: str = "generated_augmented_features",
    confusable_features_dir: str = "confusable_features",
    real_features_dir: str = "real_recording_features",
    model_size: str = "small",
) -> Path:
    import yaml

    skip_conf = not (REPO_ROOT / confusable_features_dir / "training" / "wakeword_mmap").is_dir()
    skip_real = not (REPO_ROOT / real_features_dir / "training" / "wakeword_mmap").is_dir()

    config = {
        "window_step_ms": 10,
        "train_dir": f"trained_models/{output_name}",
        "features": [
            dict(features_dir=positives_features_dir, sampling_weight=8.0,
                 penalty_weight=2.0, truth=True, truncation_strategy="truncate_start", type="mmap"),
            dict(features_dir="negative_datasets/speech", sampling_weight=10.0,
                 penalty_weight=2.5, truth=False, truncation_strategy="random", type="mmap"),
            dict(features_dir="negative_datasets/dinner_party", sampling_weight=15.0,
                 penalty_weight=3.0, truth=False, truncation_strategy="random", type="mmap"),
            dict(features_dir="negative_datasets/no_speech", sampling_weight=5.0,
                 penalty_weight=1.0, truth=False, truncation_strategy="random", type="mmap"),
            dict(features_dir="negative_datasets/dinner_party_eval", sampling_weight=0.0,
                 penalty_weight=1.0, truth=False, truncation_strategy="split", type="mmap"),
        ],
        "training_steps": list(TRAINING_STEPS),
        "positive_class_weight": [2, 2],
        # v6+: stronger push against false accepts (esp. near-miss wake phrases)
        "negative_class_weight": [50, 60],
        "learning_rates": [0.001, 0.0001],
        "batch_size": 256,
        "time_mask_max_size": [5, 5],
        "time_mask_count": [1, 1],
        "freq_mask_max_size": [3, 3],
        "freq_mask_count": [1, 1],
        "eval_step_interval": 500,
        "clip_duration_ms": 1500,
        "target_minimization": 0.02 if model_size == "large" else 0.1,
        "minimization_metric": "wakeword_error" if model_size == "large" else "ambient_false_positives_per_hour",
        "maximization_metric": "recall_at_cutoff" if model_size == "large" else "average_viable_recall",
        "operating_cutoff": 0.95,
        "recall_floor": 0.90,
    }
    if not skip_conf:
        # The large model is saved by near-miss rejection, so those clips have to
        # dominate the batch and the loss.
        confusable_sampling = 40.0 if model_size == "large" else 14.0
        confusable_penalty = 25.0 if model_size == "large" else 8.0
        config["features"].append(dict(
            features_dir=confusable_features_dir, sampling_weight=confusable_sampling,
            penalty_weight=confusable_penalty,
            truth=False, truncation_strategy="random", type="mmap"))
    if not skip_real:
        config["features"].append(dict(
            features_dir=real_features_dir, sampling_weight=8.0, penalty_weight=2.0,
            truth=True, truncation_strategy="truncate_start", type="mmap"))

    path = REPO_ROOT / "training_parameters.yaml"
    path.write_text(yaml.dump(config), encoding="utf-8")
    log(f"training_parameters.yaml ready ({len(config['features'])} feature sets, "
        f"{sum(config['training_steps'])} steps)")
    return path


def train_model(
    output_name: str,
    use_gpu: bool = True,
    resume: bool = False,
    positives_dir: str = "generated_samples",
    confusable_dir: str = "confusable_negatives",
    real_dir: str = "real_recordings",
    quant: str = "int8",
    model_size: str = "small",
) -> None:
    positives_features = augmented_features_dir(positives_dir)
    log("=== train ===")
    if not _has_positive_features(positives_features):
        sys.exit(f"ERROR: {positives_features} missing — run --step features first")
    train_dir = REPO_ROOT / f"trained_models/{output_name}"
    if resume:
        if not (train_dir / "restore").is_dir():
            sys.exit(f"ERROR: nothing to resume in {train_dir} — run without --resume")
        log(f"Resuming training in {train_dir} (checkpoint + best weights kept)")
    else:
        shutil.rmtree(train_dir, ignore_errors=True)
    if use_gpu:
        configure_gpu(required=True)
    write_training_yaml(
        output_name,
        positives_features,
        side_features_dir(confusable_dir, "confusable_negatives", "confusable_features"),
        side_features_dir(real_dir, "real_recordings", "real_recording_features"),
        model_size=model_size,
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{MWW_DIR}:{env.get('PYTHONPATH', '')}"
    env["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
    if use_gpu:
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        # The trainer is a subprocess. Without this it cudaMallocs the whole
        # GPU (about 91 GB on this card) in one block and exits.
        env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

    cmd = [
        sys.executable, "-m", "microwakeword.model_train_eval",
        "--training_config", "training_parameters.yaml",
        "--train", "1", "--restore_checkpoint", "1" if resume else "0",
        "--test_tflite_streaming_quantized", "0" if quant == "fp16" else "1",
        "--test_tflite_streaming_fp16", "1" if quant == "fp16" else "0",
        "--use_weights", "best_weights",
        "mixednet",
    ]
    if model_size == "large":
        # About 500k weights. fp16 export lands near 1.1 MB, wide enough to
        # keep a separate pattern for the first consonant of Namaste.
        cmd += [
            "--pointwise_filters", "192,256,320,384,448",
            "--repeat_in_block", "1,1,1,1,1",
            "--mixconv_kernel_sizes", "[5],[7],[9],[13],[21]",
            "--residual_connection", "0,0,0,0,0",
            "--first_conv_filters", "96",
            "--first_conv_kernel_size", "5",
            "--stride", "3",
        ]
    else:
        cmd += [
            "--pointwise_filters", "64,64,64,64",
            "--repeat_in_block", "1, 1, 1, 1",
            "--mixconv_kernel_sizes", "[5], [7,11], [9,15], [23]",
            "--residual_connection", "0,0,0,0",
            "--first_conv_filters", "32",
            "--first_conv_kernel_size", "5",
            "--stride", "3",
        ]
    # BLACKWELL:START
    # TensorFlow trains in a subprocess. Blackwell tracks logged "Step #N"
    # lines; this is not a Lightning loop, so there is no trainer.fit.
    sys.path.insert(0, str(REPO_ROOT))
    from blackwell_sdk import Blackwell
    bw = Blackwell(total_steps=sum(TRAINING_STEPS))
    step_re = re.compile(r"Step #(\d+)")
    # BLACKWELL:END
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
        # BLACKWELL:START
        match = step_re.search(line)
        if match:
            step = int(match.group(1))
            bw.progress(step)
            if bw.checkpoint_due(step, every=5000):
                weights = train_dir / "best_weights.weights.h5"
                bw.checkpoint(step, lambda path, src=weights: shutil.copy2(src, path) if src.is_file() else Path(path).write_bytes(b""))
            if bw.should_stop:
                proc.terminate()
                bw.exit_paused()
                sys.exit(0)
        # BLACKWELL:END
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"Training failed (exit {proc.returncode})")
    # BLACKWELL:START
    bw.complete()
    # BLACKWELL:END


def export_model(
    output_name: str,
    wake_word: str,
    author: str,
    author_website: str,
    probability_cutoff: float,
    sliding_window_size: int,
    tensor_arena_size: int,
    trained_languages: list[str],
    quant: str = "int8",
) -> None:
    log("=== export ===")
    if quant == "fp16":
        rel = "tflite_stream_state_internal_fp16/stream_state_internal_fp16.tflite"
    else:
        rel = "tflite_stream_state_internal_quant/stream_state_internal_quant.tflite"
    tflite_src = REPO_ROOT / f"trained_models/{output_name}" / rel
    if not tflite_src.is_file():
        sys.exit(f"ERROR: no model at {tflite_src}")

    out_tflite = REPO_ROOT / f"{output_name}.tflite"
    out_json = REPO_ROOT / f"{output_name}.json"
    shutil.copy2(tflite_src, out_tflite)
    log(f"wrote {out_tflite} ({out_tflite.stat().st_size / 1024:.1f} KB)")

    manifest = {
        "type": "micro",
        "wake_word": wake_word,
        "author": author,
        "website": author_website,
        "model": out_tflite.name,
        "trained_languages": trained_languages,
        "version": 2,
        "micro": {
            "probability_cutoff": probability_cutoff,
            "feature_step_size": 10,
            "sliding_window_size": sliding_window_size,
            "tensor_arena_size": tensor_arena_size,
            "minimum_esphome_version": "2024.7.0",
        },
    }
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {out_json}")
    log(f"\nDONE at {datetime.now(timezone.utc).isoformat()}")
    log(f"Deploy: copy {out_tflite.name} + {out_json.name} to your ESPHome config")


STEPS = ("setup", "data", "features", "train", "export", "all")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=STEPS, default="all",
                    help="run one step or 'all' (default)")
    ap.add_argument("--setup", action="store_true",
                    help="alias for --step setup")
    ap.add_argument("--resume", action="store_true",
                    help="resume training (keep trained_models/ checkpoint; do not restart from scratch)")
    ap.add_argument("--cpu", action="store_true",
                    help="allow CPU-only training (skip GPU TensorFlow wheel)")
    ap.add_argument("--output-name", default="ok_nino")
    ap.add_argument("--positives-dir", default="generated_samples",
                    help="positive WAV folder (default: generated_samples)")
    ap.add_argument("--real-dir", default="real_recordings",
                    help="real-recording WAV folder (default: real_recordings)")
    ap.add_argument("--confusable-dir", default="confusable_negatives",
                    help="hard-negative WAV folder (default: confusable_negatives)")
    ap.add_argument("--quant", choices=("int8", "fp16"), default="int8",
                    help="TFLite export: int8 for the small ESP model, fp16 for the streaming model")
    ap.add_argument("--model-size", choices=("small", "large"), default="small",
                    help="small is the 80 KB MixedNet; large is the ~1 MB MixedNet")
    ap.add_argument("--wake-word", default="Ok Nino")
    ap.add_argument("--author", default="Chakri K")
    ap.add_argument("--author-website", default="https://github.com/yourname")
    ap.add_argument("--probability-cutoff", type=float, default=0.85)
    ap.add_argument("--sliding-window-size", type=int, default=5)
    ap.add_argument("--tensor-arena-size", type=int, default=50000)
    ap.add_argument("--language", action="append", dest="languages", default=["en"])
    args = ap.parse_args()

    os.chdir(REPO_ROOT)
    step = "setup" if args.setup else args.step
    use_gpu = not args.cpu

    if step in ("setup", "all"):
        setup(use_gpu=use_gpu)
    if step in ("data", "all"):
        ensure_samples(args.positives_dir, args.confusable_dir)
        download_data()
    if step in ("features", "all"):
        extract_features(
            use_gpu=use_gpu,
            positives_dir=args.positives_dir,
            confusable_dir=args.confusable_dir,
            real_dir=args.real_dir,
        )
    if step in ("train", "all"):
        train_model(
            args.output_name,
            use_gpu=use_gpu,
            resume=args.resume,
            positives_dir=args.positives_dir,
            confusable_dir=args.confusable_dir,
            real_dir=args.real_dir,
            quant=args.quant,
            model_size=args.model_size,
        )
    if step in ("export", "all"):
        export_model(
            args.output_name, args.wake_word, args.author, args.author_website,
            args.probability_cutoff, args.sliding_window_size, args.tensor_arena_size,
            args.languages,
            quant=args.quant,
        )


if __name__ == "__main__":
    main()
