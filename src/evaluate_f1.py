"""
Evaluate the FP32 baseline with two decision thresholds.

- Threshold A ("realistic deployment"): a percentile of the per-clip anomaly
  scores on the validation set (normal data only). Validation errors are
  aggregated per clip *before* taking the percentile, so the threshold and the
  test scores are in the same units. Three percentiles (90, 95, 99) are
  reported to show how sensitive F1 is to this choice.
- Threshold B ("a posteriori optimum"): the best F1 over all thresholds on the
  test set. This is an upper bound, not a deployable figure.

No retraining: loads the saved model and features.

Usage: python src/evaluate_f1.py [machine_id]   (default: id_00)
"""

import sys

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from tensorflow import keras

from paths import FEATURES_DIR as FEATURES_ROOT
from paths import MODELS_DIR

MACHINE_ID = sys.argv[1] if len(sys.argv) > 1 else "id_00"

FEATURES_DIR = FEATURES_ROOT / MACHINE_ID
MODEL_DIR = MODELS_DIR / MACHINE_ID

AGGREGATION = "mean"
VAL_PERCENTILES = [90, 95, 99]


def aggregate_by_clip(errors, clip_ids, method):
    n_clips = clip_ids.max() + 1
    scores = np.zeros(n_clips)
    for c in range(n_clips):
        vals = errors[clip_ids == c]
        if method == "mean":
            scores[c] = vals.mean()
        elif method == "median":
            scores[c] = np.median(vals)
        else:
            raise ValueError(method)
    return scores


def report(y_true, y_pred, label):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    print(f"\n--- {label} ---")
    print(f"  TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"  Precision = {precision:.4f}")
    print(f"  Recall    = {recall:.4f}")
    print(f"  F1-score  = {f1:.4f}")
    return f1


def main():
    MODEL_PATH = MODEL_DIR / "baseline_autoencoder_fp32.keras"
    print(f"[INFO] Machine ID : {MACHINE_ID}")
    print(f"[INFO] Model      : {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)

    X_val = np.load(FEATURES_DIR / "X_val.npy")
    X_test_normal = np.load(FEATURES_DIR / "X_test_normal.npy")
    X_test_abnormal = np.load(FEATURES_DIR / "X_test_abnormal.npy")
    val_clip_ids = np.load(FEATURES_DIR / "val_clip_ids.npy")
    test_normal_clip_ids = np.load(FEATURES_DIR / "test_normal_clip_ids.npy")
    test_abnormal_clip_ids = np.load(FEATURES_DIR / "test_abnormal_clip_ids.npy")

    # Per-vector reconstruction errors
    recon_val = model.predict(X_val, batch_size=512, verbose=0)
    recon_normal = model.predict(X_test_normal, batch_size=512, verbose=0)
    recon_abnormal = model.predict(X_test_abnormal, batch_size=512, verbose=0)

    err_val = np.mean((X_val - recon_val) ** 2, axis=1)
    err_normal = np.mean((X_test_normal - recon_normal) ** 2, axis=1)
    err_abnormal = np.mean((X_test_abnormal - recon_abnormal) ** 2, axis=1)

    # Per-clip scores - val and test aggregated the same way,
    # so the threshold and the evaluated scores share the same units.
    scores_val = aggregate_by_clip(err_val, val_clip_ids, AGGREGATION)
    scores_normal = aggregate_by_clip(err_normal, test_normal_clip_ids, AGGREGATION)
    scores_abnormal = aggregate_by_clip(err_abnormal, test_abnormal_clip_ids, AGGREGATION)

    y_true = np.concatenate([np.zeros(len(scores_normal)), np.ones(len(scores_abnormal))])
    y_scores = np.concatenate([scores_normal, scores_abnormal])

    # Threshold A - chosen on the validation set only,
    # at several percentiles to show the sensitivity of F1.
    print("\n" + "=" * 60)
    print(f"Threshold A (validation percentile, per-clip, n={len(scores_val)})")
    print("=" * 60)

    f1_by_percentile = {}
    for p in VAL_PERCENTILES:
        threshold = np.percentile(scores_val, p)
        y_pred = (y_scores >= threshold).astype(int)
        f1 = report(y_true, y_pred, f"Percentile {p} (threshold={threshold:.6f})")
        f1_by_percentile[p] = f1

    # Threshold B - sweep the test set and keep the best F1
    # (theoretical ceiling, used as a reference)
    candidate_thresholds = np.unique(y_scores)
    best_f1, best_threshold = 0.0, None
    for t in candidate_thresholds:
        y_pred = (y_scores >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_threshold = f1, t

    y_pred_B = (y_scores >= best_threshold).astype(int)
    print(f"\n[INFO] A posteriori optimal threshold (test set) = {best_threshold:.6f}")
    f1_B = report(y_true, y_pred_B, "A posteriori optimum (theoretical ceiling)")

    print("\n" + "=" * 60)
    for p in VAL_PERCENTILES:
        print(f"F1 deployment (percentile {p:2d}) : {f1_by_percentile[p]:.4f}")
    print(f"F1 theoretical ceiling         : {f1_B:.4f}   <- upper bound, NOT a deployment figure")
    print("Initial project target         : 0.85")
    print("=" * 60)


if __name__ == "__main__":
    main()
