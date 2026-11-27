"""
Train the FP32 baseline: a symmetric dense autoencoder with an 8-unit
bottleneck (DCASE 2020 Task 2 / Purohit et al. 2019 baseline architecture).

Input : features from extract_logmel_features.py
        (X_train.npy, X_val.npy, X_test_normal.npy, X_test_abnormal.npy,
         test_normal_clip_ids.npy, test_abnormal_clip_ids.npy)
Output: trained model (.keras), loss curves, baseline AUC-ROC

Usage: python src/train_baseline_autoencoder.py [machine_id]
  e.g. python src/train_baseline_autoencoder.py id_06
  Reads features/<machine_id>/ and writes to models/<machine_id>/.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

from paths import FEATURES_DIR as FEATURES_ROOT
from paths import MODELS_DIR

MACHINE_ID = sys.argv[1] if len(sys.argv) > 1 else "id_00"

FEATURES_DIR = FEATURES_ROOT / MACHINE_ID
MODEL_DIR = MODELS_DIR / MACHINE_ID
MODEL_DIR.mkdir(parents=True, exist_ok=True)

INPUT_DIM = 640  # 128 mels x 5 frames (must match extract_logmel_features.py)
BOTTLENECK_DIM = 8
HIDDEN_DIM = 128
N_HIDDEN_LAYERS = 4  # on each side of the bottleneck

TARGET_PARAMS_EMBEDDED = 50_000  # post-compression parameter budget for the MCU target

BATCH_SIZE = 512
EPOCHS = 100
LEARNING_RATE = 1e-3
PATIENCE = 10
RANDOM_SEED = 42

AGGREGATION = "mean"  # "mean" or "max" - per-clip score aggregation


def build_autoencoder(
    input_dim: int, hidden_dim: int, bottleneck_dim: int, n_hidden_layers: int
) -> keras.Model:
    """Symmetric dense autoencoder (DCASE / Purohit baseline)."""
    inputs = keras.Input(shape=(input_dim,), name="input")
    x = inputs

    # Encoder
    for i in range(n_hidden_layers):
        x = layers.Dense(hidden_dim, name=f"enc_dense_{i}")(x)
        x = layers.BatchNormalization(name=f"enc_bn_{i}")(x)
        x = layers.ReLU(name=f"enc_relu_{i}")(x)

    # Bottleneck
    x = layers.Dense(bottleneck_dim, name="bottleneck_dense")(x)
    x = layers.BatchNormalization(name="bottleneck_bn")(x)
    bottleneck = layers.ReLU(name="bottleneck_relu")(x)

    # Decoder (symmetric)
    x = bottleneck
    for i in range(n_hidden_layers):
        x = layers.Dense(hidden_dim, name=f"dec_dense_{i}")(x)
        x = layers.BatchNormalization(name=f"dec_bn_{i}")(x)
        x = layers.ReLU(name=f"dec_relu_{i}")(x)

    outputs = layers.Dense(input_dim, activation="linear", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="baseline_autoencoder")
    return model


def aggregate_by_clip(errors: np.ndarray, clip_ids: np.ndarray, method: str) -> np.ndarray:
    """Aggregate per-vector reconstruction errors into one score per clip."""
    n_clips = clip_ids.max() + 1
    scores = np.zeros(n_clips, dtype=np.float64)
    for c in range(n_clips):
        mask = clip_ids == c
        if method == "mean":
            scores[c] = errors[mask].mean()
        elif method == "max":
            scores[c] = errors[mask].max()
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
    return scores


def main():
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # Load features (already normalized by extract_logmel_features.py)
    X_train = np.load(FEATURES_DIR / "X_train.npy")
    X_val = np.load(FEATURES_DIR / "X_val.npy")
    X_test_normal = np.load(FEATURES_DIR / "X_test_normal.npy")
    X_test_abnormal = np.load(FEATURES_DIR / "X_test_abnormal.npy")
    test_normal_clip_ids = np.load(FEATURES_DIR / "test_normal_clip_ids.npy")
    test_abnormal_clip_ids = np.load(FEATURES_DIR / "test_abnormal_clip_ids.npy")

    assert X_train.shape[1] == INPUT_DIM, (
        f"Feature dimension ({X_train.shape[1]}) != configured INPUT_DIM ({INPUT_DIM}). "
        f"Check extract_logmel_features.py (n_mels * n_frames_context)."
    )

    print(f"[INFO] Machine ID : {MACHINE_ID}")
    print(f"[INFO] X_train: {X_train.shape}, X_val: {X_val.shape}")
    print(f"[INFO] X_test_normal: {X_test_normal.shape}, X_test_abnormal: {X_test_abnormal.shape}")

    model = build_autoencoder(INPUT_DIM, HIDDEN_DIM, BOTTLENECK_DIM, N_HIDDEN_LAYERS)
    model.summary()

    n_params = model.count_params()
    print(f"\n[INFO] Total FP32 parameters: {n_params:,}")
    print(f"[INFO] Post-compression parameter budget: {TARGET_PARAMS_EMBEDDED:,}")
    ratio_needed = n_params / TARGET_PARAMS_EMBEDDED
    print(f"[INFO] Compression ratio needed to reach the budget: {ratio_needed:.1f}x\n")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "baseline_autoencoder_best.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.history["loss"], label="train loss")
    ax.plot(history.history["val_loss"], label="val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_title("Baseline autoencoder - training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    # AUC-ROC evaluation (software, on normalized features)
    recon_normal = model.predict(X_test_normal, batch_size=BATCH_SIZE, verbose=0)
    recon_abnormal = model.predict(X_test_abnormal, batch_size=BATCH_SIZE, verbose=0)

    err_normal = np.mean((X_test_normal - recon_normal) ** 2, axis=1)
    err_abnormal = np.mean((X_test_abnormal - recon_abnormal) ** 2, axis=1)

    scores_normal = aggregate_by_clip(err_normal, test_normal_clip_ids, AGGREGATION)
    scores_abnormal = aggregate_by_clip(err_abnormal, test_abnormal_clip_ids, AGGREGATION)

    y_true = np.concatenate(
        [
            np.zeros(len(scores_normal)),
            np.ones(len(scores_abnormal)),
        ]
    )
    y_scores = np.concatenate([scores_normal, scores_abnormal])

    auc = roc_auc_score(y_true, y_scores)

    print(f"\n[RESULT] FP32 baseline AUC-ROC (aggregation={AGGREGATION}): {auc:.4f}")
    print("[INFO] Reference range in the literature (DCASE 2020/2021): 0.72 - 0.91")
    if not (0.60 <= auc <= 0.95):
        print(
            "[WARNING] AUC-ROC outside the expected range - check the pipeline "
            "(normalization, clip_ids mapping, possible train/test leakage) before "
            "trusting this number."
        )

    model.save(MODEL_DIR / "baseline_autoencoder_fp32.keras")

    results = {
        "machine_id": MACHINE_ID,
        "config": "n_mels=128, bottleneck=8 (selected baseline)",
        "n_params": int(n_params),
        "target_params_embedded": TARGET_PARAMS_EMBEDDED,
        "compression_ratio_needed": float(ratio_needed),
        "aggregation_method": AGGREGATION,
        "auc_roc_fp32": float(auc),
        "n_epochs_trained": len(history.history["loss"]),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
    }
    with open(MODEL_DIR / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Model and results saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
