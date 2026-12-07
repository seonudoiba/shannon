#!/usr/bin/env python3
"""
05_compare_detectors.py
Compute threshold sweeps and AUC for Shannon, Renyi-0.5, Renyi-2,
Renyi-inf, and chi-square-normalised.
Output: analysis/detector_comparison.csv, analysis/detector_summary.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

INPUT = Path("analysis/extended_features.csv")
OUT = Path("analysis/detector_comparison.csv")
SUMMARY = Path("analysis/detector_summary.csv")

THRESHOLDS = np.arange(6.0, 8.001, 0.01)

# For each detector: (column name, direction of "encrypted")
# direction = "high" means larger value -> more likely encrypted
# direction = "low"  means smaller value -> more likely encrypted (chi_p, chi_norm)
DETECTORS = [
    ("shannon",     "high"),
    ("renyi_0_5",   "high"),
    ("renyi_2",     "high"),
    ("renyi_inf",   "high"),
    ("chi_square_norm", "high"),
    ("chi_p_value", "low"),
]


def compute_metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return dict(accuracy=accuracy, precision=precision, recall=recall,
                specificity=specificity, fpr=fpr, fnr=fnr, f1=f1,
                tp=tp, tn=tn, fp=fp, fn=fn)


def main():
    df = pd.read_csv(INPUT)
    y_true = df["label"].values

    sweep_rows = []
    summary_rows = []

    for col, direction in DETECTORS:
        if col not in df.columns:
            print(f"[skip] missing column: {col}")
            continue
        vals = df[col].values
        # Compute a "score" where larger = more likely encrypted
        score = vals if direction == "high" else -vals
        try:
            auc_val = roc_auc_score(y_true, score)
        except ValueError:
            auc_val = float("nan")

        # For threshold sweep we use the actual column values
        best_f1 = -1
        best_t = None
        best_metrics = None
        for t in THRESHOLDS:
            if direction == "high":
                y_pred = (vals >= t).astype(int)
            else:
                # For "low" detectors like chi_p, thresholds in 6-8 range
                # don't make sense; use a small p-value cutoff grid instead
                continue
            m = compute_metrics(y_true, y_pred)
            sweep_rows.append({"detector": col, "threshold": round(t, 2), **m})
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_t = round(t, 2)
                best_metrics = m

        # For chi_p we sweep small cutoffs instead
        if direction == "low":
            p_cutoffs = np.logspace(-12, -0.3, 40)
            for t in p_cutoffs:
                y_pred = (vals <= t).astype(int)
                m = compute_metrics(y_true, y_pred)
                sweep_rows.append({"detector": col, "threshold": float(t), **m})
                if m["f1"] > best_f1:
                    best_f1 = m["f1"]
                    best_t = float(t)
                    best_metrics = m

        summary_rows.append({
            "detector": col,
            "direction": direction,
            "auc": round(auc_val, 4) if not np.isnan(auc_val) else np.nan,
            "best_f1": round(best_f1, 4),
            "best_threshold": best_t,
            "best_fpr": round(best_metrics["fpr"], 4) if best_metrics else None,
            "best_fnr": round(best_metrics["fnr"], 4) if best_metrics else None,
            "best_accuracy": round(best_metrics["accuracy"], 4) if best_metrics else None,
        })

        print(f"[{col}] AUC={auc_val:.4f}  best F1={best_f1:.4f}  "
              f"@ t={best_t}  FPR={best_metrics['fpr']:.4f}")

    pd.DataFrame(sweep_rows).to_csv(OUT, index=False)
    pd.DataFrame(summary_rows).to_csv(SUMMARY, index=False)
    print(f"\n[done] wrote {OUT} and {SUMMARY}")


if __name__ == "__main__":
    main()