"""
Naive baseline: anomaly score = mean RMS of the clip, AUC-ROC computed on it.

A reference point to check whether the autoencoder adds value over a simple
statistical-process-control approach (signal energy only).

Clips are drawn at RANDOM (rng.choice, seed=42), not with sorted()[:N]:
alphabetical sampling only picked anomalies from the high-RMS subgroup and
produced an artificial AUC-ROC of 1.0.

Usage:
    python src/naive_rms_baseline.py           -> id_00 by default
    python src/naive_rms_baseline.py id_06
"""

import sys

import librosa
import numpy as np
import soundfile as sf
from sklearn.metrics import roc_auc_score

from paths import DATA_DIR as DATA_ROOT

MACHINE_ID = "id_00"
CHANNEL = 0
N_FFT = 1024
HOP_LENGTH = 512
N_CLIPS = 300  # per class, drawn at random
RANDOM_SEED = 42


def find_class_dir(root, machine_id: str, label: str):
    candidates = list(root.rglob(f"{machine_id}/{label}"))
    if not candidates:
        raise FileNotFoundError(f"No '{label}' folder found for {machine_id}.")
    if len(candidates) > 1:
        raise RuntimeError(f"Several '{machine_id}/{label}' folders found.")
    return candidates[0]


def rms_mean(wav_path) -> float:
    data, _ = sf.read(str(wav_path))
    if data.ndim > 1:
        data = data[:, CHANNEL]
    sig = data.astype(np.float32)
    return float(np.mean(librosa.feature.rms(y=sig, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]))


def main():
    machine_id = sys.argv[1] if len(sys.argv) > 1 else MACHINE_ID
    rng = np.random.default_rng(RANDOM_SEED)

    normal_dir = find_class_dir(DATA_ROOT, machine_id, "normal")
    abnormal_dir = find_class_dir(DATA_ROOT, machine_id, "abnormal")

    all_normal = sorted(normal_dir.glob("*.wav"))
    all_abnormal = sorted(abnormal_dir.glob("*.wav"))

    normal_wavs = list(rng.choice(all_normal, size=min(N_CLIPS, len(all_normal)), replace=False))
    abnormal_wavs = list(
        rng.choice(all_abnormal, size=min(N_CLIPS, len(all_abnormal)), replace=False)
    )

    print(f"[INFO] Machine ID : {machine_id}")
    print(
        f"[INFO] RANDOM sample (seed={RANDOM_SEED}): "
        f"{len(normal_wavs)} normal / {len(abnormal_wavs)} abnormal"
    )
    print(f"[INFO] (out of {len(all_normal)} / {len(all_abnormal)} available)")

    rms_normal, skipped = [], 0
    for wp in normal_wavs:
        try:
            rms_normal.append(rms_mean(wp))
        except Exception:
            skipped += 1

    rms_abnormal = []
    for wp in abnormal_wavs:
        try:
            rms_abnormal.append(rms_mean(wp))
        except Exception:
            skipped += 1

    if skipped:
        print(f"[INFO] {skipped} unreadable file(s) skipped")

    y_true = np.concatenate([np.zeros(len(rms_normal)), np.ones(len(rms_abnormal))])
    y_scores = np.concatenate([rms_normal, rms_abnormal])
    auc = roc_auc_score(y_true, y_scores)

    print(f"\n[RESULT] Naive baseline AUC-ROC (RMS only, {machine_id}): {auc:.4f}")
    print(f"[INFO] RMS normal   : mean={np.mean(rms_normal):.6f} std={np.std(rms_normal):.6f}")
    print(f"[INFO] RMS abnormal : mean={np.mean(rms_abnormal):.6f} std={np.std(rms_abnormal):.6f}")
    print("\n[COMPARISON] Autoencoder AUC-ROC: id_00=0.6597, id_06=0.9457")


if __name__ == "__main__":
    main()
