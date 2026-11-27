"""
Log-mel feature extraction with frame stacking
(DCASE 2020 Task 2 / Purohit et al. 2019 baseline approach).

Subset: MIMII fan, 0 dB SNR, <machine_id> (CLI argument, default id_00), channel 0.

Usage: python src/extract_logmel_features.py [machine_id]
  e.g. python src/extract_logmel_features.py id_06

Writes to features/<machine_id>/:
  - X_train.npy                 normal only, for training
  - X_val.npy                   normal only, for early stopping / threshold
  - X_test_normal.npy           normal, for evaluation
  - X_test_abnormal.npy         abnormal, for evaluation
  - val_clip_ids.npy            vector -> clip mapping (per-clip threshold)
  - test_normal_clip_ids.npy    vector -> clip mapping (per-clip scoring)
  - test_abnormal_clip_ids.npy
  - normalization_stats.npz     mean / std computed on TRAIN only
  - split_manifest.json         which settings and how many clips per split

The features are meant for a dense autoencoder on stacked-frame vectors,
not a convolutional autoencoder on whole spectrograms.
"""

import json
import sys

import librosa
import numpy as np
import soundfile as sf
from sklearn.model_selection import train_test_split

from paths import DATA_DIR as DATA_ROOT
from paths import FEATURES_DIR as FEATURES_ROOT

MACHINE_ID = sys.argv[1] if len(sys.argv) > 1 else "id_00"
OUTPUT_DIR = FEATURES_ROOT / MACHINE_ID
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNEL = 0

# Log-mel parameters - Purohit et al. 2019 (DCASE / MIMII baseline)
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
N_FRAMES_CONTEXT = 5  # number of log-mel frames stacked per vector

# Split proportions (instead of fixed counts - adapts to the number of
# files actually found on disk)
VAL_FRACTION = 0.20  # share of (train + val) used for validation
TEST_NORMAL_MATCH_ABNORMAL = (
    True  # if True, test_normal has the same size as test_abnormal (balanced evaluation)
)
RANDOM_STATE = 42


def find_class_dir(root, machine_id: str, label: str):
    candidates = list(root.rglob(f"{machine_id}/{label}"))
    if not candidates:
        raise FileNotFoundError(f"No '{label}' folder found for {machine_id} under {root}.")
    return candidates[0]


def load_channel(wav_path, channel: int) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(wav_path))
    if data.ndim > 1:
        data = data[:, channel]
    return data.astype(np.float32), sr


def logmel_frames(signal: np.ndarray, sr: int) -> np.ndarray:
    """Return the log-mel spectrogram, shape (n_mels, T)."""
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)


def stack_context(log_mel: np.ndarray, n_frames: int) -> np.ndarray:
    """
    Stack n_frames consecutive frames of a (n_mels, T) spectrogram
    -> vectors of shape (T - n_frames + 1, n_mels * n_frames)
    """
    n_mels, T = log_mel.shape
    if T < n_frames:
        return np.empty((0, n_mels * n_frames), dtype=np.float32)
    n_vectors = T - n_frames + 1
    vectors = np.empty((n_vectors, n_mels * n_frames), dtype=np.float32)
    for i in range(n_vectors):
        vectors[i] = log_mel[:, i : i + n_frames].flatten(order="F")
    return vectors


def filter_readable(wav_paths: list) -> tuple[list, list]:
    """Drop unreadable wav files (corrupted header, etc.) before the split,
    so that clip_ids stay contiguous downstream."""
    good, bad = [], []
    for wp in wav_paths:
        try:
            sf.read(str(wp), frames=1)
            good.append(wp)
        except Exception:
            bad.append(wp)
    return good, bad


def clip_to_vectors(wav_path) -> np.ndarray:
    sig, sr = load_channel(wav_path, CHANNEL)
    mel = logmel_frames(sig, sr)
    return stack_context(mel, N_FRAMES_CONTEXT)


def build_split(wav_paths: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract the vectors for a list of clips.
    Returns (X, clip_ids), where clip_ids gives, for each vector, the index
    of its source clip in wav_paths (needed to aggregate reconstruction
    errors per clip).
    """
    all_vectors = []
    all_clip_ids = []
    for clip_idx, wp in enumerate(wav_paths):
        vecs = clip_to_vectors(wp)
        all_vectors.append(vecs)
        all_clip_ids.append(np.full(len(vecs), clip_idx, dtype=np.int32))
    X = np.concatenate(all_vectors, axis=0)
    clip_ids = np.concatenate(all_clip_ids, axis=0)
    return X, clip_ids


def main():
    print(f"[INFO] Machine ID : {MACHINE_ID}")
    normal_dir = find_class_dir(DATA_ROOT, MACHINE_ID, "normal")
    abnormal_dir = find_class_dir(DATA_ROOT, MACHINE_ID, "abnormal")

    normal_wavs = sorted(normal_dir.glob("*.wav"))
    abnormal_wavs = sorted(abnormal_dir.glob("*.wav"))

    normal_wavs, bad_normal = filter_readable(normal_wavs)
    abnormal_wavs, bad_abnormal = filter_readable(abnormal_wavs)
    if bad_normal or bad_abnormal:
        print(
            f"[WARNING] {len(bad_normal) + len(bad_abnormal)} unreadable file(s) "
            f"skipped (corrupted header or unknown format):"
        )
        for p in bad_normal + bad_abnormal:
            print(f"    {p}")

    print(f"[INFO] {len(normal_wavs)} normal clips found in {normal_dir}")
    print(f"[INFO] {len(abnormal_wavs)} abnormal clips found in {abnormal_dir}")

    if len(normal_wavs) < 50 or len(abnormal_wavs) < 20:
        raise ValueError(
            f"Too few clips found (normal={len(normal_wavs)}, abnormal={len(abnormal_wavs)}). "
            f"Check DATA_ROOT and MACHINE_ID."
        )

    # Test set: as many normal clips as abnormal clips (balanced evaluation);
    # the remaining normal clips are split into train/val using VAL_FRACTION.
    n_test_normal = len(abnormal_wavs) if TEST_NORMAL_MATCH_ABNORMAL else len(abnormal_wavs)
    if n_test_normal >= len(normal_wavs):
        raise ValueError(
            f"Not enough normal clips ({len(normal_wavs)}) to reserve "
            f"{n_test_normal} for testing and keep some for train/val."
        )

    train_val_wavs, test_normal_wavs = train_test_split(
        normal_wavs, test_size=n_test_normal, random_state=RANDOM_STATE
    )
    train_wavs, val_wavs = train_test_split(
        train_val_wavs, test_size=VAL_FRACTION, random_state=RANDOM_STATE
    )
    print(
        f"[INFO] Final split -> train: {len(train_wavs)}, val: {len(val_wavs)}, "
        f"test_normal: {len(test_normal_wavs)}, test_abnormal: {len(abnormal_wavs)}"
    )

    print("[INFO] Extracting features (this can take several minutes)...")
    X_train, _ = build_split(train_wavs)
    X_val, val_clip_ids = build_split(val_wavs)
    X_test_normal, test_normal_clip_ids = build_split(test_normal_wavs)
    X_test_abnormal, test_abnormal_clip_ids = build_split(abnormal_wavs)

    # Normalization: mean/std computed on TRAIN only
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8  # avoid division by zero

    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    X_test_normal_norm = (X_test_normal - mean) / std
    X_test_abnormal_norm = (X_test_abnormal - mean) / std

    np.save(OUTPUT_DIR / "X_train.npy", X_train_norm)
    np.save(OUTPUT_DIR / "X_val.npy", X_val_norm)
    np.save(OUTPUT_DIR / "X_test_normal.npy", X_test_normal_norm)
    np.save(OUTPUT_DIR / "X_test_abnormal.npy", X_test_abnormal_norm)
    np.save(OUTPUT_DIR / "val_clip_ids.npy", val_clip_ids)
    np.save(OUTPUT_DIR / "test_normal_clip_ids.npy", test_normal_clip_ids)
    np.save(OUTPUT_DIR / "test_abnormal_clip_ids.npy", test_abnormal_clip_ids)
    np.savez(OUTPUT_DIR / "normalization_stats.npz", mean=mean, std=std)

    manifest = {
        "machine_id": MACHINE_ID,
        "channel": CHANNEL,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "n_frames_context": N_FRAMES_CONTEXT,
        "vector_dim": N_MELS * N_FRAMES_CONTEXT,
        "random_state": RANDOM_STATE,
        "n_clips": {
            "train": len(train_wavs),
            "val": len(val_wavs),
            "test_normal": len(test_normal_wavs),
            "test_abnormal": len(abnormal_wavs),
        },
        "n_vectors": {
            "train": int(X_train.shape[0]),
            "val": int(X_val.shape[0]),
            "test_normal": int(X_test_normal.shape[0]),
            "test_abnormal": int(X_test_abnormal.shape[0]),
        },
    }
    with open(OUTPUT_DIR / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[OK] Features saved to {OUTPUT_DIR}")
    print(f"[INFO] Vector dimension: {N_MELS * N_FRAMES_CONTEXT}")
    print(
        f"[INFO] Vectors train/val/test_normal/test_abnormal: "
        f"{X_train.shape[0]}/{X_val.shape[0]}/{X_test_normal.shape[0]}/{X_test_abnormal.shape[0]}"
    )


if __name__ == "__main__":
    main()
