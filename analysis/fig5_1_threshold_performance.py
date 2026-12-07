#!/usr/bin/env python3
"""
Figure 5.1: Shannon entropy threshold performance.
FPR and FNR as a function of entropy threshold.
Reads analysis/threshold_metrics.csv (produced by 02_threshold_analysis.py).
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- publication style ----------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.figsize": (8, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
})

METRICS = Path("analysis/threshold_metrics.csv")
FIG = Path("analysis/figures")
FIG.mkdir(parents=True, exist_ok=True)

metrics = pd.read_csv(METRICS)

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    metrics["threshold"], metrics["fpr"],
    color="#C44E52", linewidth=2,
    label="False positive rate (benign flagged)",
)
ax.plot(
    metrics["threshold"], metrics["fnr"],
    color="#4C72B0", linewidth=2,
    label="False negative rate (encrypted missed)",
)

# 5% acceptable-FPR reference line
ax.axhline(0.05, color="gray", linestyle="--", linewidth=1, alpha=0.7)
ax.text(6.05, 0.055, "5% operating point", fontsize=8, color="gray")

ax.set_xlabel("Entropy threshold (bits/byte)")
ax.set_ylabel("Rate")
ax.set_title("Figure 5.1: Shannon entropy threshold performance")
ax.legend(loc="upper right")

fig.savefig(FIG / "fig5_1_threshold_performance.png", bbox_inches="tight")
fig.savefig(FIG / "fig5_1_threshold_performance.pdf", bbox_inches="tight")
plt.close(fig)
print("saved analysis/figures/fig5_1_threshold_performance.{png,pdf}")