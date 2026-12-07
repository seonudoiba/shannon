#!/usr/bin/env python3
"""
02_threshold_analysis.py
Sweep entropy thresholds and compute accuracy, precision, recall,
specificity, FPR, FNR, F1, and AUC-like measures.
Output: threshold_metrics.csv, best_thresholds.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

INPUT = Path("analysis/entropy_features.csv")
OUTPUT_METRICS = Path("analysis/threshold_metrics.csv")
OUTPUT_BEST = Path("analysis/best_thresholds.csv")

THRESHOLDS = np.arange(6.0, 8.001, 0.01)


def compute_metrics(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return dict(accuracy=accuracy, precision=precision, recall=recall,
                specificity=specificity, fpr=fpr, fnr=fnr, f1=f1,
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def main():
    df = pd.read_csv(INPUT)
    y_true = df["label"].values

    rows = []
    for t in THRESHOLDS:
        y_pred = (df["full_entropy"].values >= t).astype(int)
        m = compute_metrics(y_true, y_pred)
        m["threshold"] = round(t, 2)
        rows.append(m)

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUTPUT_METRICS, index=False)

    # Best threshold by F1
    best_idx = metrics_df["f1"].idxmax()
    best = metrics_df.loc[best_idx]
    print(f"[best F1] threshold={best['threshold']:.2f}  F1={best['f1']:.4f}  "
          f"accuracy={best['accuracy']:.4f}  FPR={best['fpr']:.4f}  FNR={best['fnr']:.4f}")

    # Also report the "naive" threshold 7.0 and 7.5, common defaults
    for t in [7.0, 7.5]:
        row = metrics_df[metrics_df["threshold"].round(2) == t].iloc[0]
        print(f"[t={t}]  FPR={row['fpr']:.4f}  FNR={row['fnr']:.4f}  "
              f"precision={row['precision']:.4f}  recall={row['recall']:.4f}")

    best.to_frame().T.to_csv(OUTPUT_BEST, index=False)
    metrics_df.to_csv(OUTPUT_METRICS, index=False)


if __name__ == "__main__":
    main()