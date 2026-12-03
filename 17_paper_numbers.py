"""Print every number used in the paper, recomputed from the frozen result files, in paper order.
Run from the project root:   python src/17_paper_numbers.py | tee numbers_check.txt
Compare each block with the paper table named in its header. The files win over the paper."""
import json
import numpy as np
import pandas as pd
from config import *

R, S, B, C = ROOT / "results", ROOT / "results_seeds", ROOT / "results_baselines", ROOT / "results_security_cases"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 50)


def section(title):
    def deco(fn):
        print("\n" + "=" * 6 + " " + title + " " + "=" * 6)
        try:
            fn()
        except Exception as e:
            print("  !! could not compute (file missing or format changed):", repr(e))
        return fn
    return deco


@section("Section 4.1 dataset and split")
def _():
    ds = pd.read_csv(R / "dataset_summary.csv")
    print(ds.to_string(index=False))
    att = ds[ds["class"] != "BENIGN"].rows
    print("attack files: count", len(att), "| min rows", att.min(), "| max rows", att.max())
    d = np.load(PROC / "prep.npz")
    y, names, X = d["y_test"], d["atk_test"], d["X_test"]
    print("train / val / test-benign rows:", len(d["X_train"]), len(d["X_val"]), int((y == 0).sum()))
    print("test attack rows:", int(y.sum()), "| total test rows:", len(y), "| attack share: %.1f%%" % (100 * y.mean()))
    for c in sorted(set(names)):
        m = names == c
        print(f"  unique rows in {c:15s}: {len(np.unique(X[m], axis=0))} of {int(m.sum())}")


@section("Section 4.2 model size (params, analytic MACs)")
def _():
    q = pd.read_csv(R / "quant_comparison.csv", index_col=0)
    print("parameters:", int(q["params"].iloc[0]))
    print("MACs (weights only):", 115 * 32 + 32 * 16 + 16 * 8 + 8 * 16 + 16 * 32 + 32 * 115)


@section("Table 3 detection, frozen run seed 42")
def _():
    j = json.load(open(R / "fp32_metrics.json"))
    for k in ("threshold", "precision", "recall", "f1", "accuracy", "fpr", "fp", "tn", "fn", "tp", "roc_auc", "pr_auc"):
        print(f"  {k:10s} {j[k]}")
    print("  per-attack recall:", {k: round(v, 4) for k, v in j["per_attack_detection_rate"].items()})
    print("  FP of benign rows: %d of %d" % (j["fp"], j["fp"] + j["tn"]))


@section("Table 4 threshold sensitivity")
def _():
    s = pd.read_csv(R / "fp32_threshold_sensitivity.csv")
    print(s[["pct", "threshold", "fpr", "precision", "recall", "f1"]].round(5).to_string(index=False))


@section("Table 5 FP32 vs INT8 and Section 6.2 text")
def _():
    q = pd.read_csv(R / "quant_comparison.csv", index_col=0)
    cols = ["file_bytes", "threshold", "f1", "fpr", "fp", "recall", "roc_auc", "lat_us_median_mean",
            "lat_us_median_sd", "mean_err_benign_test", "mean_err_attack_test"]
    print(q[[c for c in cols if c in q.columns]].T.to_string())
    a = json.load(open(R / "quant_agreement.json"))
    print("decision agreement:", a["decision_agreement"], "| Spearman rho:", a["spearman_rho"])
    print("INT8 size reduction vs TFLite FP32: %.1f%%" % (100 * (1 - q.loc["tflite_int8", "file_bytes"] / q.loc["tflite_fp32", "file_bytes"])))
    print("rows that differ (approx):", round((1 - a["decision_agreement"]) * 59910, 1))


@section("Table 6 five seeds and Section 6.3 text")
def _():
    p = pd.read_csv(S / "per_seed.csv")
    print(p[["seed", "epochs_run", "f1_fp32", "fpr_fp32", "fn_fp32", "f1_int8", "fpr_int8"]].round(5).to_string(index=False))
    stats = pd.DataFrame({"mean": p.drop(columns="seed").mean(), "sd": p.drop(columns="seed").std(ddof=1),
                          "min": p.drop(columns="seed").min(), "max": p.drop(columns="seed").max()})
    print(stats.loc[["epochs_run", "f1_fp32", "fpr_fp32", "fn_fp32", "f1_int8", "fpr_int8", "roc_auc_fp32",
                     "thr_fp32", "agreement", "spearman", "int8_bytes"]].round(6).to_string())


@section("Table 7 where the seed failure comes from")
def _():
    a = pd.read_csv(S / "per_seed_per_attack.csv")
    print("median attack error / threshold:")
    print(a.pivot(index="attack", columns="seed", values="median_err_over_thr").round(2).to_string())
    print("recall at threshold:")
    print(a.pivot(index="attack", columns="seed", values="recall_fp32").round(4).to_string())


@section("Section 6.3 deduplicated test set (frozen run)")
def _():
    d = np.load(PROC / "prep.npz")
    X, y, n = d["X_test"], d["y_test"], d["atk_test"]
    e = np.load(R / "err_test_keras_fp32.npy")
    thr = json.load(open(R / "fp32_metrics.json"))["threshold"]
    keep = []
    for c in sorted(set(n)):
        idx = np.where(n == c)[0]
        _, f = np.unique(X[idx], axis=0, return_index=True)
        keep.append(idx[f])
    k = np.concatenate(keep)
    yk, pk = y[k], e[k] > thr
    tp, fp = int(((yk == 1) & pk).sum()), int(((yk == 0) & pk).sum())
    fn, tn = int(((yk == 1) & ~pk).sum()), int(((yk == 0) & ~pk).sum())
    print(f"rows {len(k)} (attack {int(yk.sum())}, benign {int((yk == 0).sum())}) | TP {tp} FP {fp} FN {fn} TN {tn}")
    print(f"precision {tp / (tp + fp):.4f} recall {tp / (tp + fn):.4f} FPR {fp / (fp + tn):.4f}")


@section("Table 8 baselines and Section 6.4 text")
def _():
    b = pd.read_csv(B / "baselines.csv")
    print(b.drop(columns="note").round(5).to_string(index=False))
    print("notes (PCA components etc.):")
    print(b[["model", "note"]].to_string(index=False))
    i = pd.read_csv(B / "isolation_forest_seeds.csv")
    print(i.round(5).to_string(index=False))
    print("Isolation Forest 5 seeds: F1 mean %.5f sd %.5f min %.5f max %.5f" % (i.f1.mean(), i.f1.std(ddof=1), i.f1.min(), i.f1.max()))
    pa = pd.read_csv(B / "per_attack_recall.csv", index_col=0)
    print(pa.round(4).to_string())
    print("benign false alarms (FPR x 9910):", (b.set_index("model").fpr * 9910).round(1).to_dict())


@section("Table 9 costs and Section 7.1 text")
def _():
    c = pd.read_csv(R / "mqtt_connect_raw.csv")
    cs = c.groupby("cfg").connect_ms.agg(["mean", "std", "median", "count"]).loc[["plain", "tls", "tls_hmac"]]
    print("connection setup (ms):"); print(cs.round(3).to_string())
    print("TLS - plain connect mean: %.2f ms | tls_hmac - tls: %.2f ms" % (cs.loc["tls", "mean"] - cs.loc["plain", "mean"], cs.loc["tls_hmac", "mean"] - cs.loc["tls", "mean"]))
    print("TLS versions seen:", sorted(set(c.tls_version.dropna()) - {""}))
    m = pd.read_csv(R / "mqtt_messages_raw.csv")
    rows = []
    for cfg in ["plain", "tls", "tls_hmac"]:
        g = m[m.cfg == cfg]
        pr = g.groupby("run").e2e_ms.mean()
        rows.append(dict(cfg=cfg, delivered=len(g), ok=int(g.ok.sum()), wire_bytes=int(g.wire_bytes.iloc[0]),
                         e2e_mean=pr.mean(), e2e_sd_across_runs=pr.std(ddof=1), p99=g.e2e_ms.quantile(.99),
                         sign_us=g.sign_us.mean(), verify_us=g.verify_us.mean()))
    t = pd.DataFrame(rows).set_index("cfg")
    print("per-message (ms; sign/verify in microseconds):"); print(t.round(4).to_string())
    print("HMAC extra sign (us) vs plain / vs tls: %.2f / %.2f" % (t.sign_us["tls_hmac"] - t.sign_us["plain"], t.sign_us["tls_hmac"] - t.sign_us["tls"]))
    print("HMAC extra verify (us) vs plain / vs tls: %.2f / %.2f" % (t.verify_us["tls_hmac"] - t.verify_us["plain"], t.verify_us["tls_hmac"] - t.verify_us["tls"]))
    print("(lost = 5000 - delivered; the script sends 5 runs x 1000 messages per configuration)")
    h = pd.read_csv(R / "tls_handshake_raw.csv")
    print("raw handshake (ms): tcp mean %.3f median %.3f | tls mean %.3f median %.3f sd %.3f" % (
        h.tcp_ms.mean(), h.tcp_ms.median(), h.tls_ms.mean(), h.tls_ms.median(), h.tls_ms.std(ddof=1)))
    print(h[["version", "cipher"]].drop_duplicates().to_string(index=False))
    print("\nHMAC microbenchmark file:")
    print(open(R / "hmac_bench.txt").read())


@section("Table 10 attack tests (broker)")
def _():
    print(pd.read_csv(R / "attack_tests.csv", index_col=0).to_string())


@section("Table 11 timestamp window / restart; Table 12 keys")
def _():
    print(pd.read_csv(C / "broker_cases.csv").to_string(index=False))
    print(pd.read_csv(C / "key_cases.csv").to_string(index=False))


@section("Environment (Section 5)")
def _():
    p = ROOT / "notes" / "environment.txt"
    print(p.read_text() if p.exists() else "notes/environment.txt missing")
    fz = ROOT / "requirements-frozen.txt"
    if fz.exists():
        for line in fz.read_text().splitlines():
            if line.lower().startswith(("tensorflow==", "paho-mqtt==", "numpy==", "scikit-learn==")):
                print(line)