"""Explore the chosen N-BaIoT device. Run: python src/01_explore.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import RESULTS, N_FEATURES
from data_utils import find_device_files, attack_label, load_csv

benign_p, attack_ps = find_device_files()
print("benign file:", benign_p)
b = load_csv(benign_p)
print("benign shape:", b.shape)
assert b.shape[1] == N_FEATURES, f"expected {N_FEATURES} columns, got {b.shape[1]}"
print("NaNs:", int(b.isna().sum().sum()), "| constant columns:", int((b.nunique() <= 1).sum()))
print(b.describe().T.head(10))

rows = []
for p in attack_ps:
    n = sum(1 for _ in open(p)) - 1
    rows.append((attack_label(p), n))
rows.append(("BENIGN", len(b)))
summary = pd.DataFrame(rows, columns=["class", "rows"])
print(summary)
summary.to_csv(RESULTS / "dataset_summary.csv", index=False)

# eyeball temporal drift inside the benign file (matters for the chronological split)
plt.figure(figsize=(8, 3))
b.iloc[:, 0].rolling(500).mean().plot()
plt.title("Benign: rolling mean of feature 0 (drift check)")
plt.tight_layout()
plt.savefig(RESULTS / "benign_drift.png", dpi=150)
print("saved results/dataset_summary.csv and benign_drift.png")
