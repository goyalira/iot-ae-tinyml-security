"""Baselines on the SAME split and the SAME threshold rule as the autoencoder.
Isolation Forest, PCA reconstruction, One-Class SVM: hyperparameters fixed in advance, NOT tuned.
Threshold = 99th percentile of the model's scores on benign validation rows (never the test set).
Also evaluates on a test set deduplicated within each class. Writes ONLY to results_baselines/.
Run from the project root:  python src/15_baselines.py"""
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from tensorflow import keras
from config import *
from metrics import evaluate, per_attack

OUT = ROOT / "results_baselines"
OUT.mkdir(exist_ok=True)
d = np.load(PROC / "prep.npz")
Xtr, Xva, Xte, y, names = d["X_train"], d["X_val"], d["X_test"], d["y_test"], d["atk_test"]

# test set deduplicated within each class (same idea as the earlier duplicate check)
keep = []
for c in sorted(set(names)):
    idx = np.where(names == c)[0]
    _, first = np.unique(Xte[idx], axis=0, return_index=True)
    keep.append(idx[first])
keep = np.sort(np.concatenate(keep))
print(f"full test {len(y)} rows | deduplicated test {len(keep)} rows (attacks {int(y[keep].sum())})")


def summarize(name, ev, et, extra=""):
    full = evaluate(ev, et, y, THRESH_PCT)
    dd = evaluate(ev, et[keep], y[keep], THRESH_PCT)
    pa = per_attack(et, names, full["threshold"])
    row = dict(model=name, f1=full["f1"], fpr=full["fpr"], precision=full["precision"],
               recall=full["recall"], roc_auc=full["roc_auc"], pr_auc=full["pr_auc"],
               recall_gafgyt_tcp=pa["gafgyt.tcp"], recall_gafgyt_udp=pa["gafgyt.udp"],
               min_attack_recall=min(pa.values()), dedup_f1=dd["f1"], dedup_fpr=dd["fpr"],
               dedup_recall=dd["recall"], note=extra)
    print(f"{name:22s} F1 {row['f1']:.5f} FPR {row['fpr']:.4%} AUC {row['roc_auc']:.5f} "
          f"min-attack-recall {row['min_attack_recall']:.4f} | dedup F1 {row['dedup_f1']:.5f}", flush=True)
    return row, pa


rows, pas = [], {}

# --- reference: the frozen autoencoder (seed 42) ---
ae = keras.models.load_model(MODELS / "ae_fp32.keras")
mse = lambda X: np.mean((X - ae.predict(X, batch_size=2048, verbose=0)) ** 2, axis=1)
r, pa = summarize("Autoencoder (seed 42)", mse(Xva), mse(Xte), "frozen run")
rows.append(r); pas["Autoencoder (seed 42)"] = pa

# --- Isolation Forest (100 trees, default settings) ---
t = time.time()
iso = IsolationForest(n_estimators=100, random_state=SEED).fit(Xtr)
sc = lambda X: -iso.score_samples(X)
r, pa = summarize("Isolation Forest", sc(Xva), sc(Xte), "100 trees, defaults")
rows.append(r); pas["Isolation Forest"] = pa
print(f"  ({time.time() - t:.0f}s)")

# --- PCA reconstruction error (components explaining 95% of training variance) ---
t = time.time()
pca = PCA(n_components=0.95, svd_solver="full").fit(Xtr)
sc = lambda X: np.mean((X - pca.inverse_transform(pca.transform(X))) ** 2, axis=1)
r, pa = summarize("PCA reconstruction", sc(Xva), sc(Xte), f"{pca.n_components_} components")
rows.append(r); pas["PCA reconstruction"] = pa
print(f"  ({time.time() - t:.0f}s)")

# --- One-Class SVM (RBF, gamma='scale', nu=0.05); slowest, takes a few minutes ---
t = time.time()
ocs = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(Xtr)
sc = lambda X: -ocs.decision_function(X)
r, pa = summarize("One-Class SVM", sc(Xva), sc(Xte), "RBF, nu=0.05, gamma=scale")
rows.append(r); pas["One-Class SVM"] = pa
print(f"  ({time.time() - t:.0f}s)")

df = pd.DataFrame(rows)
df.to_csv(OUT / "baselines.csv", index=False)
pd.DataFrame(pas).to_csv(OUT / "per_attack_recall.csv")

# --- Isolation Forest is random: repeat over the same five seeds ---
res = []
for s in [42, 43, 44, 45, 46]:
    m = IsolationForest(n_estimators=100, random_state=s).fit(Xtr)
    f = lambda X: -m.score_samples(X)
    full = evaluate(f(Xva), f(Xte), y, THRESH_PCT)
    res.append(dict(seed=s, f1=full["f1"], fpr=full["fpr"],
                    min_attack_recall=min(per_attack(f(Xte), names, full["threshold"]).values())))
iso_df = pd.DataFrame(res)
iso_df.to_csv(OUT / "isolation_forest_seeds.csv", index=False)

pd.set_option("display.width", 220)
print("\n=== Baselines (same split, same 99th-percentile rule) ===")
print(df.drop(columns="note").round(5).to_string(index=False))
print("\n=== Per-attack recall at each model's own threshold ===")
print(pd.DataFrame(pas).round(4).to_string())
print("\n=== Isolation Forest over 5 seeds ===")
print(iso_df.round(5).to_string(index=False))
print("mean +/- SD (n-1): F1 %.5f +/- %.5f | FPR %.4f +/- %.4f" % (
    iso_df.f1.mean(), iso_df.f1.std(ddof=1), iso_df.fpr.mean(), iso_df.fpr.std(ddof=1)))