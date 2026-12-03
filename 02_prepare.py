"""Chronological benign split, scaler fit on TRAIN ONLY, attack sampling for test.
Run: python src/02_prepare.py"""
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from config import *
from data_utils import find_device_files, attack_label, load_csv

benign_p, attack_ps = find_device_files()
b = load_csv(benign_p).to_numpy(dtype=np.float32)
n = len(b)
i1, i2 = int(SPLIT[0] * n), int((SPLIT[0] + SPLIT[1]) * n)
tr, va, te_b = b[:i1], b[i1:i2], b[i2:]          # NO shuffling: preserves time order

scaler = StandardScaler().fit(tr)                # fitted on training benign rows only
f = lambda X: scaler.transform(X).astype(np.float32)

atk_X, atk_names = [], []
for p in attack_ps:
    df = load_csv(p)
    if len(df) > ATTACK_CAP:
        df = df.sample(ATTACK_CAP, random_state=SEED)
    atk_X.append(df.to_numpy(dtype=np.float32))
    atk_names += [attack_label(p)] * len(df)
atk_X = np.vstack(atk_X)

X_test = np.vstack([f(te_b), f(atk_X)])
y_test = np.r_[np.zeros(len(te_b)), np.ones(len(atk_X))].astype(int)
names = np.array(["benign"] * len(te_b) + atk_names)

np.savez_compressed(PROC / "prep.npz", X_train=f(tr), X_val=f(va), X_test=X_test,
                    y_test=y_test, atk_test=names)
joblib.dump(scaler, MODELS / "scaler.joblib")
print(f"train {len(tr)} | val {len(va)} | test benign {len(te_b)} | test attack {len(atk_X)}")
print("attack share of test set: %.1f%%" % (100 * y_test.mean()))
