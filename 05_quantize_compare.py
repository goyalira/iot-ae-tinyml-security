"""Convert to TFLite FP32 and full-integer INT8 (post-training), then compare against Keras FP32.
Latency here = laptop TFLite interpreter, 1 thread, invoke() only. NOT microcontroller latency.
Run: python src/05_quantize_compare.py"""
import json
import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
from tensorflow import keras
from config import *
from metrics import evaluate

d = np.load(PROC / "prep.npz")
Xtr, Xva, Xte, y = d["X_train"], d["X_val"], d["X_test"], d["y_test"]
model = keras.models.load_model(MODELS / "ae_fp32.keras")

# ---------- conversion ----------
conv = tf.lite.TFLiteConverter.from_keras_model(model)
(MODELS / "ae_fp32.tflite").write_bytes(conv.convert())

rng = np.random.default_rng(SEED)
rep_idx = rng.choice(len(Xtr), 1000, replace=False)       # calibration data = benign TRAIN only
def rep():
    for i in rep_idx:
        yield [Xtr[i:i + 1]]

conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
(MODELS / "ae_int8.tflite").write_bytes(conv.convert())

# ---------- scoring ----------
def tflite_recon(path, X, int8):
    it = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    out = np.empty_like(X)
    for k in range(len(X)):
        x = X[k:k + 1]
        if int8:
            s, z = i_d["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        it.set_tensor(i_d["index"], x)
        it.invoke()
        yv = it.get_tensor(o_d["index"])
        if int8:
            s, z = o_d["quantization"]
            yv = (yv.astype(np.float32) - z) * s
        out[k] = yv[0]
    return out

mse = lambda X, R: np.mean((X - R) ** 2, axis=1)          # error vs ORIGINAL float input

def latency(path, int8, X, reps=5, n=2000, warm=300):
    it = tf.lite.Interpreter(model_path=str(path), num_threads=1)
    it.allocate_tensors()
    i_d = it.get_input_details()[0]
    x = X[:1]
    if int8:
        s, z = i_d["quantization"]
        x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
    it.set_tensor(i_d["index"], x)
    for _ in range(warm):
        it.invoke()
    med = []
    for _ in range(reps):
        ts = []
        for _ in range(n):
            t = time.perf_counter_ns(); it.invoke(); ts.append(time.perf_counter_ns() - t)
        med.append(np.median(ts) / 1e3)
    return float(np.mean(med)), float(np.std(med, ddof=1))

variants = {
    "keras_fp32": (mse(Xva, model.predict(Xva, batch_size=2048, verbose=0)),
                   mse(Xte, model.predict(Xte, batch_size=2048, verbose=0)), None, None),
    "tflite_fp32": (mse(Xva, tflite_recon(MODELS / "ae_fp32.tflite", Xva, False)),
                    mse(Xte, tflite_recon(MODELS / "ae_fp32.tflite", Xte, False)),
                    MODELS / "ae_fp32.tflite", False),
    "tflite_int8": (mse(Xva, tflite_recon(MODELS / "ae_int8.tflite", Xva, True)),
                    mse(Xte, tflite_recon(MODELS / "ae_int8.tflite", Xte, True)),
                    MODELS / "ae_int8.tflite", True),
}

rows, preds = [], {}
for name, (ev, et, path, i8) in variants.items():
    r = evaluate(ev, et, y, THRESH_PCT)       # each variant recalibrates its own threshold on benign val
    preds[name] = et > r["threshold"]
    r["variant"] = name
    r["mean_err_benign_test"] = float(et[y == 0].mean())
    r["mean_err_attack_test"] = float(et[y == 1].mean())
    if path is not None:
        r["file_bytes"] = os.path.getsize(path)
        r["lat_us_median_mean"], r["lat_us_median_sd"] = latency(path, i8, Xte)
    rows.append(r)
    np.save(RESULTS / f"err_test_{name}.npy", et)

df = pd.DataFrame(rows).set_index("variant")
agree = float(np.mean(preds["tflite_fp32"] == preds["tflite_int8"]))
rho = spearmanr(np.load(RESULTS / "err_test_tflite_fp32.npy"), np.load(RESULTS / "err_test_tflite_int8.npy"))[0]
df["params"] = model.count_params()
df.to_csv(RESULTS / "quant_comparison.csv")
print(df.T.to_string())
print(f"\nFP32-vs-INT8 decision agreement: {agree:.5f} | Spearman rho of errors: {rho:.5f}")
json.dump({"decision_agreement": agree, "spearman_rho": float(rho)}, open(RESULTS / "quant_agreement.json", "w"))
print("Analytic MACs (weights only):", 115*32 + 32*16 + 16*8 + 8*16 + 16*32 + 32*115)
