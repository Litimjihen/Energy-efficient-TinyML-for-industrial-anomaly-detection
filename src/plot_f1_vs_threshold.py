"""
Plot F1 / precision / recall as a function of the decision threshold.

Checks whether a low F1 comes from the threshold choice or from the model:
a wide high-F1 region means the model separates the classes and only the
threshold needs care; a narrow peak means the best F1 is fragile.

Uses the selected baseline for <machine_id> (n_mels=128, bottleneck=8,
see models/<machine_id>/baseline_results.json).

Usage: python src/plot_f1_vs_threshold.py [machine_id]   (default: id_00)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from tensorflow import keras

from paths import FEATURES_DIR as FEATURES_ROOT
from paths import FIGURES_DIR, MODELS_DIR

MACHINE_ID = sys.argv[1] if len(sys.argv) > 1 else "id_00"

FEATURES_DIR = FEATURES_ROOT / MACHINE_ID
MODEL_DIR = MODELS_DIR / MACHINE_ID
OUTPUT_DIR = FIGURES_DIR / MACHINE_ID
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AGGREGATION = "mean"
N_THRESHOLDS = 300


def aggregate_by_clip(errors, clip_ids, method):
    n_clips = clip_ids.max() + 1
    scores = np.zeros(n_clips)
    for c in range(n_clips):
        vals = errors[clip_ids == c]
        scores[c] = vals.mean() if method == "mean" else np.median(vals)
    return scores


def main():
    MODEL_PATH = MODEL_DIR / "baseline_autoencoder_fp32.keras"
    print(f"[INFO] Model: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)

    X_test_normal = np.load(FEATURES_DIR / "X_test_normal.npy")
    X_test_abnormal = np.load(FEATURES_DIR / "X_test_abnormal.npy")
    test_normal_clip_ids = np.load(FEATURES_DIR / "test_normal_clip_ids.npy")
    test_abnormal_clip_ids = np.load(FEATURES_DIR / "test_abnormal_clip_ids.npy")

    recon_normal = model.predict(X_test_normal, batch_size=512, verbose=0)
    recon_abnormal = model.predict(X_test_abnormal, batch_size=512, verbose=0)
    err_normal = np.mean((X_test_normal - recon_normal) ** 2, axis=1)
    err_abnormal = np.mean((X_test_abnormal - recon_abnormal) ** 2, axis=1)

    scores_normal = aggregate_by_clip(err_normal, test_normal_clip_ids, AGGREGATION)
    scores_abnormal = aggregate_by_clip(err_abnormal, test_abnormal_clip_ids, AGGREGATION)

    y_true = np.concatenate([np.zeros(len(scores_normal)), np.ones(len(scores_abnormal))])
    y_scores = np.concatenate([scores_normal, scores_abnormal])

    thresholds = np.linspace(y_scores.min(), y_scores.max(), N_THRESHOLDS)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_scores >= t).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    f1s = np.array(f1s)
    best_idx = np.argmax(f1s)
    best_threshold, best_f1 = thresholds[best_idx], f1s[best_idx]

    plateau_mask = f1s >= 0.95 * best_f1
    plateau_thresholds = thresholds[plateau_mask]
    plateau_width = plateau_thresholds.max() - plateau_thresholds.min()
    plateau_width_pct = 100 * plateau_width / (y_scores.max() - y_scores.min())

    print(f"\n[RESULT] Max F1 = {best_f1:.4f} at threshold = {best_threshold:.6f}")
    print(
        f"[RESULT] Plateau width (F1 >= 95% of max): "
        f"{plateau_width:.6f} ({plateau_width_pct:.1f}% of the score range)"
    )
    if plateau_width_pct > 10:
        print(
            "[INTERPRETATION] Wide plateau -> the model separates normal/abnormal; "
            "the limiting factor is the threshold choice, not the model."
        )
    else:
        print(
            "[INTERPRETATION] Narrow peak -> the max F1 is fragile and sensitive to the "
            "exact threshold; the model itself is likely the limiting factor."
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, f1s, label="F1-score", color="#1D9E75", linewidth=2)
    ax.plot(thresholds, precisions, label="Precision", color="#0C447C", linestyle="--", alpha=0.7)
    ax.plot(thresholds, recalls, label="Recall", color="#E24B4A", linestyle="--", alpha=0.7)
    ax.axvline(
        best_threshold, color="gray", linestyle=":", label=f"Best threshold ({best_threshold:.4f})"
    )
    ax.axhline(0.85, color="red", linestyle=":", alpha=0.5, label="Initial target (0.85)")
    ax.set_xlabel("Decision threshold (reconstruction error)")
    ax.set_ylabel("Score")
    ax.set_title(
        f"F1 / Precision / Recall vs threshold\n({MACHINE_ID}, mel=128, bottleneck=8, max F1={best_f1:.3f})"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "f1_vs_threshold.png", dpi=150)
    plt.close(fig)

    print(f"\n[OK] Figure saved: {OUTPUT_DIR / 'f1_vs_threshold.png'}")


if __name__ == "__main__":
    main()
