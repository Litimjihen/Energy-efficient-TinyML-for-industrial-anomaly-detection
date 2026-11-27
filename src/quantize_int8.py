"""Post-training INT8 quantization of the KD student (float I/O and full-INT8 I/O)."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, roc_auc_score

from paths import ROOT

SEED = 42


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def f1_best(scores, y_clip):
    cand = np.unique(scores)
    if len(cand) > 2000:
        cand = np.quantile(scores, np.linspace(0, 1, 2000))
    return max(f1_score(y_clip, (scores > t).astype(int)) for t in cand)


def run_tflite(path, X, y_clip, inv, n_clips):
    itp = tf.lite.Interpreter(model_path=str(path))
    itp.allocate_tensors()
    di, do = itp.get_input_details()[0], itp.get_output_details()[0]
    si, zi = di["quantization"]
    so, zo = do["quantization"]
    int_io = di["dtype"] == np.int8
    errs = np.empty(len(X))
    for k, x in enumerate(X):
        if int_io:
            q = np.clip(np.round(x / si + zi), -128, 127).astype(np.int8)
            itp.set_tensor(di["index"], q[None, :])
            itp.invoke()
            r = (itp.get_tensor(do["index"])[0].astype(np.float32) - zo) * so
        else:
            itp.set_tensor(di["index"], x[None, :].astype(np.float32))
            itp.invoke()
            r = itp.get_tensor(do["index"])[0]
        errs[k] = np.mean((x - r) ** 2)
    sums = np.bincount(inv, weights=errs, minlength=n_clips)
    cnts = np.bincount(inv, minlength=n_clips)
    scores = sums / cnts
    return roc_auc_score(y_clip, scores), f1_best(scores, y_clip)


def main(mid, n_calib):
    fdir = ROOT / "features" / mid
    out = ROOT / "models" / mid / "tflite"
    sm = out / "kd38_savedmodel"

    X_tr = np.load(fdir / "X_train.npy").astype("float32")
    Xn = np.load(fdir / "X_test_normal.npy").astype("float32")
    Xa = np.load(fdir / "X_test_abnormal.npy").astype("float32")
    cn = np.load(fdir / "test_normal_clip_ids.npy")
    ca = np.load(fdir / "test_abnormal_clip_ids.npy")

    X_te = np.concatenate([Xn, Xa])
    clip_key = np.concatenate(
        [np.char.add("n_", cn.astype(str)), np.char.add("a_", ca.astype(str))]
    )
    lab_vec = np.concatenate([np.zeros(len(Xn), np.int8), np.ones(len(Xa), np.int8)])
    keys, inv = np.unique(clip_key, return_inverse=True)
    y_cl = np.zeros(len(keys), np.int8)
    y_cl[inv] = lab_vec

    print(f"clips {len(keys)} ({int(y_cl.sum())} abnormal)")

    # FP32 reference, recomputed so all figures come from one code path
    fp32 = out / "baseline_autoencoder_fp32.tflite"
    a0, f0 = run_tflite(fp32, X_te, y_cl, inv, len(keys))
    print(f"\nfp32       AUC {a0:.4f}   F1-B {f0:.4f}")
    floor = 0.95 * f0
    print(f"           Pareto floor = 0.95 x {f0:.4f} = {floor:.4f}")

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_tr), size=min(n_calib, len(X_tr)), replace=False)

    def rep():
        for i in idx:
            yield [X_tr[i][None, :]]

    for tag, io_dtype in [("int8_fio", None), ("int8_full", tf.int8)]:
        c = tf.lite.TFLiteConverter.from_saved_model(str(sm))
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = rep
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if io_dtype:
            c.inference_input_type = io_dtype
            c.inference_output_type = io_dtype
        p = out / f"kd38_{tag}.tflite"
        p.write_bytes(c.convert())
        a, f = run_tflite(p, X_te, y_cl, inv, len(keys))
        ok = "PASS" if f >= floor else "FAIL"
        print(f"\n{tag:10s} AUC {a:.4f}   F1-B {f:.4f}   [{ok}]")
        print(f"           size {p.stat().st_size/1024:.1f} KB   sha {sha(p)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("machine_id", nargs="?", default="id_06")
    ap.add_argument("--calib", type=int, default=500)
    args = ap.parse_args()
    main(args.machine_id, args.calib)
