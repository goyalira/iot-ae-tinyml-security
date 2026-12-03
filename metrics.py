import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def evaluate(err_val, err_test, y, pct):
    """Threshold = percentile of BENIGN VALIDATION errors. Test labels are never used to pick it."""
    thr = float(np.percentile(err_val, pct))
    pred = (err_test > thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=thr, accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred),
                fpr=fp / (fp + tn), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                roc_auc=roc_auc_score(y, err_test), pr_auc=average_precision_score(y, err_test))


def per_attack(err_test, names, thr):
    out = {}
    for n in sorted(set(names)):
        if n == "benign":
            continue
        out[n] = float(np.mean(err_test[names == n] > thr))
    return out
