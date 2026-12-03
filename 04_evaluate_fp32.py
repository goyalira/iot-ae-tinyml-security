"""Reconstruction error, threshold, metrics, plots for the FP32 Keras model.
Run: python src/04_evaluate_fp32.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from tensorflow import keras
from config import *
from metrics import evaluate, per_attack

d = np.load(PROC / "prep.npz")
model = keras.models.load_model(MODELS / "ae_fp32.keras")
err = lambda X: np.mean((X - model.predict(X, batch_size=2048, verbose=0)) ** 2, axis=1)
e_val, e_test = err(d["X_val"]), err(d["X_test"])
y, names = d["y_test"], d["atk_test"]

res = evaluate(e_val, e_test, y, THRESH_PCT)
res["per_attack_detection_rate"] = per_attack(e_test, names, res["threshold"])
json.dump(res, open(RESULTS / "fp32_metrics.json", "w"), indent=2)
print(json.dumps(res, indent=2))

# threshold sensitivity: REPORTING ONLY (the primary threshold is fixed a priori)
sens = pd.DataFrame([{"pct": p, **evaluate(e_val, e_test, y, p)} for p in (95, 99, 99.9)])
sens.to_csv(RESULTS / "fp32_threshold_sensitivity.csv", index=False)
print(sens[["pct", "threshold", "precision", "recall", "f1", "fpr"]])

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
bins = np.logspace(np.log10(max(e_test.min(), 1e-6)), np.log10(e_test.max()), 80)
ax[0].hist(e_test[y == 0], bins=bins, alpha=.6, label="benign")
ax[0].hist(e_test[y == 1], bins=bins, alpha=.6, label="attack")
ax[0].axvline(res["threshold"], color="k", ls="--", label=f"thr (p{THRESH_PCT})")
ax[0].set_xscale("log"); ax[0].set_xlabel("reconstruction MSE"); ax[0].legend()
fpr, tpr, _ = roc_curve(y, e_test)
ax[1].plot(fpr, tpr); ax[1].plot([0, 1], [0, 1], "k:"); ax[1].set_title(f"ROC AUC={res['roc_auc']:.4f}")
ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")
cm = np.array([[res["tn"], res["fp"]], [res["fn"], res["tp"]]])
ConfusionMatrixDisplay(cm, display_labels=["benign", "attack"]).plot(ax=ax[2], colorbar=False)
plt.tight_layout(); plt.savefig(RESULTS / "fp32_eval.png", dpi=150)
print("saved results/fp32_metrics.json, fp32_eval.png")
