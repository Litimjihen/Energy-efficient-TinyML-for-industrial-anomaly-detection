"""Convert Keras models to FP32 TFLite and check that AUC is preserved."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score

from paths import ROOT


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def clip_scores(errs, n_vec):
    """Per-vector errors -> per-clip score (mean). n_vec = vectors per clip."""
    return errs.reshape(-1, n_vec).mean(axis=1)


def auc_keras(model, X, y_clip, n_vec):
    rec = model.predict(X, batch_size=1024, verbose=0)
    errs = np.mean((X - rec) ** 2, axis=1)
    return roc_auc_score(y_clip, clip_scores(errs, n_vec))


def auc_tflite(tflite_path, X, y_clip, n_vec):
    itp = tf.lite.Interpreter(model_path=str(tflite_path))
    itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    errs = np.empty(len(X), dtype=np.float64)
    for k, x in enumerate(X):
        itp.set_tensor(i["index"], x[None, :].astype(i["dtype"]))
        itp.invoke()
        r = itp.get_tensor(o["index"])[0]
        errs[k] = np.mean((x - r) ** 2)
    return roc_auc_score(y_clip, clip_scores(errs, n_vec))


def main(mid, names):
    fdir, mdir = ROOT / "features" / mid, ROOT / "models" / mid
    out = ROOT / "models" / mid / "tflite"
    out.mkdir(parents=True, exist_ok=True)

    # extract_logmel_features.py writes test_normal and test_abnormal separately,
    # each with its own clip_ids.
    X_normal = np.load(fdir / "X_test_normal.npy").astype("float32")
    X_abnormal = np.load(fdir / "X_test_abnormal.npy").astype("float32")
    normal_clip_ids = np.load(fdir / "test_normal_clip_ids.npy")
    abnormal_clip_ids = np.load(fdir / "test_abnormal_clip_ids.npy")

    normal_counts = set(np.bincount(normal_clip_ids).tolist())
    abnormal_counts = set(np.bincount(abnormal_clip_ids).tolist())
    assert len(normal_counts) == 1 and normal_counts == abnormal_counts, (
        f"Non-uniform vectors/clip (normal={normal_counts}, abnormal={abnormal_counts}) "
        f"- reshape(-1, n_vec) in clip_scores() would be invalid."
    )
    n_vec = normal_counts.pop()

    X = np.concatenate([X_normal, X_abnormal], axis=0)
    n_clips_normal = int(normal_clip_ids.max()) + 1
    n_clips_abnormal = int(abnormal_clip_ids.max()) + 1
    y_clip = np.concatenate([np.zeros(n_clips_normal), np.ones(n_clips_abnormal)])

    print(f"{len(X)} vectors, {len(y_clip)} clips, {n_vec} vectors/clip")

    for name in names:
        src = mdir / f"{name}.keras"
        if not src.exists():
            print(f"missing: {src}")
            continue
        m = tf.keras.models.load_model(src, compile=False)
        a_k = auc_keras(m, X, y_clip, n_vec)

        sm = out / f"{name}_savedmodel"
        m.export(sm)  # Keras 3 -> SavedModel
        conv = tf.lite.TFLiteConverter.from_saved_model(str(sm))
        tfl = out / f"{name}.tflite"
        tfl.write_bytes(conv.convert())
        a_t = auc_tflite(tfl, X, y_clip, n_vec)

        print(f"\n{name}")
        print(f"  params   {m.count_params():,}")
        print(f"  AUC keras  {a_k:.4f}")
        print(f"  AUC tflite {a_t:.4f}   delta {abs(a_k-a_t):.2e}")
        print(f"  tflite     {tfl.stat().st_size/1024:.1f} KB   sha {sha256(tfl)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("machine_id", nargs="?", default="id_06")
    ap.add_argument(
        "--model",
        nargs="*",
        default=["baseline_autoencoder_fp32", "baseline_autoencoder_best"],
        help="model file stem(s) under models/<machine_id>/, e.g. kd38",
    )
    args = ap.parse_args()
    main(args.machine_id, args.model)
