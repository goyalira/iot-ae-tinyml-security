"""Repeat train -> evaluate -> INT8 quantize -> evaluate over several seeds.
Writes ONLY to results_seeds/ (your frozen results/ and models/ are not touched).
The data split is fixed; only weight initialisation and batch order change with the seed.
Run from the project root:  python src/14_seeds.py"""
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import spearmanr
from tensorflow import keras
from tensorflow.keras import layers
from config import *
from metrics import evaluate, per_attack

SEEDS = [42, 43, 44, 45, 46]
OUT = ROOT / "results_seeds"
OUT.mkdir(exist_ok=True)

d = np.load(PROC / "prep.npz")
Xtr, Xva, Xte, y, names = d["X_train"], d["X_val"], d["X_test"], d["y_test"], d["atk_test"]
mse = lambda X, R: np.mean((X - R) ** 2, axis=1)


def build():
    inp = keras.Input(shape=(N_FEATURES,))
    x = layers.Dense(32, activation="relu")(inp)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dense(8, activation="relu")(x)
    x = layers.Dense(16, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(N_FEATURES)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return m


def int8_recon(content, X):
    it = tf.lite.Interpreter(model_content=content, num_threads=1)
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = i_d["quantization"]
    so, zo = o_d["quantization"]
    out = np.empty_like(X)
    for k in range(len(X)):
        x = np.clip(np.round(X[k:k + 1] / si + zi), -128, 127).astype(np.int8)
        it.set_tensor(i_d["index"], x)
        it.invoke()
        out[k] = (it.get_tensor(o_d["index"])[0].astype(np.float32) - zo) * so
    return out


rows, arows = [], []
for s in SEEDS:
    t0 = time.time()
    tf.keras.utils.set_random_seed(s)
    model = build()
    h = model.fit(Xtr, Xtr, validation_data=(Xva, Xva), epochs=500, batch_size=256, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
    ev = mse(Xva, model.predict(Xva, batch_size=2048, verbose=0))
    et = mse(Xte, model.predict(Xte, batch_size=2048, verbose=0))
    r32 = evaluate(ev, et, y, THRESH_PCT)

    idx = np.random.default_rng(s).choice(len(Xtr), 1000, replace=False)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([Xtr[i:i + 1]] for i in idx)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tfl = conv.convert()
    ev8, et8 = mse(Xva, int8_recon(tfl, Xva)), mse(Xte, int8_recon(tfl, Xte))
    r8 = evaluate(ev8, et8, y, THRESH_PCT)

    rows.append(dict(
        seed=s, epochs_run=len(h.history["loss"]), best_val_loss=min(h.history["val_loss"]),
        thr_fp32=r32["threshold"], f1_fp32=r32["f1"], fpr_fp32=r32["fpr"], fp_fp32=r32["fp"],
        fn_fp32=r32["fn"], roc_auc_fp32=r32["roc_auc"], pr_auc_fp32=r32["pr_auc"],
        min_attack_recall_fp32=min(per_attack(et, names, r32["threshold"]).values()),
        thr_int8=r8["threshold"], f1_int8=r8["f1"], fpr_int8=r8["fpr"], fp_int8=r8["fp"],
        fn_int8=r8["fn"], roc_auc_int8=r8["roc_auc"], int8_bytes=len(tfl),
        agreement=float(np.mean((et > r32["threshold"]) == (et8 > r8["threshold"]))),
        spearman=float(spearmanr(et, et8)[0])))
    for a in sorted(set(names) - {"benign"}):
        m = names == a
        arows.append(dict(seed=s, attack=a, recall_fp32=float(np.mean(et[m] > r32["threshold"])),
                          median_err_over_thr=float(np.median(et[m]) / r32["threshold"])))
    pd.DataFrame(rows).to_csv(OUT / "per_seed.csv", index=False)      # saved after every seed
    print(f"SEED {s} done in {time.time() - t0:.0f}s | F1 fp32 {r32['f1']:.5f} int8 {r8['f1']:.5f} | "
          f"FPR fp32 {r32['fpr']:.4%} int8 {r8['fpr']:.4%} | epochs {rows[-1]['epochs_run']}", flush=True)

df = pd.DataFrame(rows).drop(columns="seed")
summ = pd.DataFrame({"mean": df.mean(), "sd": df.std(ddof=1), "min": df.min(), "max": df.max()})
summ.to_csv(OUT / "summary.csv")
pd.set_option("display.float_format", lambda v: f"{v:.6g}")
print("\n=== Summary over", len(SEEDS), "seeds (SD uses n-1) ===")
print(summ.to_string())

# ---- per-attack diagnostics (which attack types are missed in which seed) ----
adf = pd.DataFrame(arows)
adf.to_csv(OUT / "per_seed_per_attack.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== FP32 recall per attack type (rows = attack, columns = seed) ===")
print(adf.pivot(index="attack", columns="seed", values="recall_fp32").round(4).to_string())
print("\n=== Median attack error / threshold (below 1 means most rows of that attack are missed) ===")
print(adf.pivot(index="attack", columns="seed", values="median_err_over_thr").round(2).to_string())