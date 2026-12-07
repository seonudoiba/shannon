#!/usr/bin/env python3
"""
06_extended_charts.py
Generate 10 additional charts comparing Shannon, Renyi orders, and chi-square.
All saved to analysis/figures/ as PNG (300 dpi) + PDF.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, auc

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 10,
    "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})
sns.set_palette("colorblind")

DATA = Path("analysis/extended_features.csv")
COMPARISON = Path("analysis/detector_comparison.csv")
SUMMARY = Path("analysis/detector_summary.csv")
FIG = Path("analysis/figures")
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
comp = pd.read_csv(COMPARISON)
summary = pd.read_csv(SUMMARY)

CAT_ORDER = [
    "ordinary_txt", "ordinary_csv", "ordinary_html",
    "legit_jpg", "legit_mp3", "legit_pdf",
    "legit_zip", "legit_zip_high",
    "ransomware_ryuk", "ransomware_phobos",
]
present = [c for c in CAT_ORDER if c in df["category"].unique()]
PALETTE = dict(zip(present, sns.color_palette("colorblind", len(present))))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


# =====================================================================
# FIG 23: Comparison of all four entropy measures by category (boxplot grid)
# =====================================================================
fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)
measures = [("shannon", "Shannon (α=1)"),
            ("renyi_0_5", "Rényi (α=0.5)"),
            ("renyi_2", "Rényi (α=2)"),
            ("renyi_inf", "Rényi (α=∞, min-entropy)")]
for ax, (col, title) in zip(axes, measures):
    sns.boxplot(data=df, x="category", y=col, order=present,
                palette=PALETTE, ax=ax, width=0.6, fliersize=1)
    ax.axhline(7.5, color="red", linestyle="--", lw=1)
    ax.set_xticklabels([c.split("_")[0] for c in present],
                       rotation=45, ha="right", fontsize=7)
    ax.set_title(title)
    ax.set_xlabel("")
    if ax is axes[0]:
        ax.set_ylabel("Entropy (bits/byte)")
fig.suptitle("Fig 23: Four entropy measures by category — the ordering of categories is stable", y=1.02)
save(fig, "fig23_entropy_measures_comparison")


# =====================================================================
# FIG 24: ROC overlay for all detectors (single panel)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
y_true = df["label"].values
detector_specs = [
    ("shannon", "high", "#4C72B0"),
    ("renyi_0_5", "high", "#DD8452"),
    ("renyi_2", "high", "#55A868"),
    ("renyi_inf", "high", "#C44E52"),
    ("chi_square_norm", "high", "#8172B3"),
    ("chi_p_value", "low", "#937860"),
]
for col, direction, color in detector_specs:
    if col not in df.columns:
        continue
    score = df[col].values if direction == "high" else -df[col].values
    fpr, tpr, _ = roc_curve(y_true, score)
    auc_v = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=1.8, color=color,
            label=f"{col} (AUC={auc_v:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Fig 24: ROC curves — Shannon, Rényi, and chi-square detectors")
ax.legend(loc="lower right", fontsize=7)
save(fig, "fig24_roc_all_detectors")


# =====================================================================
# FIG 25: Comparison bar chart — FPR at fixed FNR = 10% for each detector
# =====================================================================
# For each detector, find the threshold where FNR is closest to 0.10
# and report the FPR at that point. This is the "fixed-FNR" operating point
# that reviewers expect.
fixed_fnr = 0.10
fig, ax = plt.subplots(figsize=(9, 5))
bar_data = []
for det in comp["detector"].unique():
    sub = comp[comp["detector"] == det].copy()
    idx = (sub["fnr"] - fixed_fnr).abs().idxmin()
    row = sub.loc[idx]
    bar_data.append({"detector": det, "fpr": row["fpr"], "fnr": row["fnr"],
                     "threshold": row["threshold"]})
bar_df = pd.DataFrame(bar_data).sort_values("fpr")
colors = sns.color_palette("colorblind", len(bar_df))
ax.barh(bar_df["detector"], bar_df["fpr"], color=colors,
        edgecolor="black", linewidth=0.5)
ax.axvline(0.05, color="gray", linestyle="--", lw=1, label="5% FPR")
ax.set_xlabel(f"False positive rate at FNR = {fixed_fnr:.0%}")
ax.set_title(f"Fig 25: FPR at fixed FNR = {fixed_fnr:.0%} — no detector meets a 5% FPR target")
ax.legend()
for i, (_, r) in enumerate(bar_df.iterrows()):
    ax.text(r["fpr"] + 0.005, i, f"t={r['threshold']:.3g}",
            va="center", fontsize=7)
save(fig, "fig25_fpr_at_fixed_fnr")


# =====================================================================
# FIG 26: Scatter — Shannon vs Rényi-0.5 (encrypted should be on diagonal)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    ax.scatter(sub["shannon"], sub["renyi_0_5"], s=18, alpha=0.5,
               label=name, color=color, edgecolor="none")
ax.plot([0, 8], [0, 8], "k--", lw=1, label="y = x")
ax.set_xlabel("Shannon entropy (α=1)")
ax.set_ylabel("Rényi entropy (α=0.5)")
ax.set_title("Fig 26: Shannon vs Rényi(α=0.5) — both measures agree on which files look random")
ax.legend()
save(fig, "fig26_shannon_vs_renyi_half")


# =====================================================================
# FIG 27: Scatter — Shannon vs Rényi-inf (min-entropy)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    ax.scatter(sub["shannon"], sub["renyi_inf"], s=18, alpha=0.5,
               label=name, color=color, edgecolor="none")
ax.plot([0, 8], [0, 8], "k--", lw=1, label="y = x")
ax.set_xlabel("Shannon entropy (α=1)")
ax.set_ylabel("Rényi entropy (α=∞, min-entropy)")
ax.set_title("Fig 27: Shannon vs min-entropy — compressed files show larger spread below the diagonal")
ax.legend()
save(fig, "fig27_shannon_vs_renyi_inf")


# =====================================================================
# FIG 28: Difference between Rényi(0.5) and Rényi(∞) by category
# =====================================================================
df["renyi_range"] = df["renyi_0_5"] - df["renyi_inf"]
fig, ax = plt.subplots(figsize=(11, 5))
sns.boxplot(data=df, x="category", y="renyi_range", order=present,
            palette=PALETTE, ax=ax, width=0.6, fliersize=2)
ax.set_xticklabels([c.replace("_", "\n") for c in present], fontsize=8)
ax.set_ylabel("Rényi(α=0.5) − Rényi(α=∞)")
ax.set_title("Fig 28: Entropy spread — compressed files have larger spread than encrypted")
save(fig, "fig28_renyi_spread_by_category")


# =====================================================================
# FIG 29: Chi-square p-value distribution (log scale) by label
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 5))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    vals = -np.log10(np.clip(sub["chi_p_value"].values, 1e-300, None))
    ax.hist(vals, bins=40, alpha=0.5, label=name, color=color,
            edgecolor="black", linewidth=0.3)
ax.set_xlabel("−log10(p-value)  [higher = more non-uniform]")
ax.set_ylabel("File count")
ax.set_title("Fig 29: Chi-square uniformity test — encrypted files have small p-values, but so do many compressed files")
ax.legend()
save(fig, "fig29_chi_square_pvalue_hist")


# =====================================================================
# FIG 30: Chi-square p-value vs file size (log-x) — sample-size effect
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    vals = -np.log10(np.clip(sub["chi_p_value"].values, 1e-300, None))
    ax.scatter(sub["file_size"], vals, s=14, alpha=0.45,
               label=name, color=color, edgecolor="none")
ax.set_xscale("log")
ax.set_xlabel("File size (bytes, log scale)")
ax.set_ylabel("−log10(p-value)")
ax.set_title("Fig 30: Chi-square p-value vs file size — larger files produce smaller p-values regardless of label")
ax.legend()
save(fig, "fig30_chi_square_vs_size")


# =====================================================================
# FIG 31: Heatmap of correlation between all detectors
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 6))
corr_cols = ["shannon", "renyi_0_5", "renyi_2", "renyi_inf",
             "chi_square_norm"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", center=0,
            square=True, ax=ax, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Fig 31: Detector correlation — all entropy measures are nearly redundant")
save(fig, "fig31_detector_correlation")


# =====================================================================
# FIG 32: Final summary — detector performance table as a heatmap
# =====================================================================
plot_df = summary[["detector", "auc", "best_f1", "best_fpr", "best_fnr"]].copy()
plot_df = plot_df.set_index("detector")
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(plot_df.astype(float), annot=True, fmt=".3f", cmap="RdYlGn_r",
            ax=ax, linewidths=0.5, cbar_kws={"label": "value"})
ax.set_title("Fig 32: Detector performance summary — no detector achieves both high F1 and low FPR")
save(fig, "fig32_detector_performance_summary")


print("\nAll extended figures generated in:", FIG.resolve())
print("Total figures now: 32")