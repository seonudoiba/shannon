#!/usr/bin/env python3
"""
03_generate_charts.py
Generate 22 research-standard matplotlib/seaborn charts.
All figures saved to analysis/figures/ as PNG (300 dpi) and PDF.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix

# ---------- global style ----------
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
sns.set_palette("colorblind")

DATA = Path("analysis/entropy_features.csv")
METRICS = Path("analysis/threshold_metrics.csv")
FIG = Path("analysis/figures")
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)
metrics = pd.read_csv(METRICS)

# Category order for consistent plots
CAT_ORDER = [
    "ordinary_txt", "ordinary_csv", "ordinary_html",
    "legit_jpg", "legit_mp3", "legit_pdf",
    "legit_zip", "legit_zip_high",
    "ransomware_ryuk", "ransomware_phobos",
]
PALETTE = dict(zip(CAT_ORDER, sns.color_palette("colorblind", len(CAT_ORDER))))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


# =====================================================================
# FIG 1: Histogram of full entropy by label (encrypted vs benign)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 5))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Ransomware-encrypted", "#C44E52")]:
    subset = df[df["label"] == label]["full_entropy"]
    ax.hist(subset, bins=40, alpha=0.55, label=f"{name} (n={len(subset)})",
            color=color, edgecolor="black", linewidth=0.4)
ax.axvline(7.5, color="gray", linestyle="--", linewidth=1.2, label="t = 7.5")
ax.set_xlabel("Full-file Shannon entropy (bits/byte)")
ax.set_ylabel("File count")
ax.set_title("Fig 1: Entropy distribution — encrypted vs benign files")
ax.legend()
save(fig, "fig01_entropy_hist_by_label")


# =====================================================================
# FIG 2: KDE overlay of entropy distributions
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 5))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Ransomware-encrypted", "#C44E52")]:
    subset = df[df["label"] == label]["full_entropy"]
    sns.kdeplot(subset, ax=ax, fill=True, alpha=0.35, label=name, color=color, linewidth=2)
ax.axvline(7.5, color="gray", linestyle="--", linewidth=1.2, label="t = 7.5")
ax.set_xlabel("Full-file Shannon entropy (bits/byte)")
ax.set_ylabel("Density")
ax.set_title("Fig 2: Kernel density of entropy — overlap reveals detection ceiling")
ax.legend()
save(fig, "fig02_entropy_kde_by_label")


# =====================================================================
# FIG 3: Boxplot by category (the single most important figure)
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 6))
present = [c for c in CAT_ORDER if c in df["category"].unique()]
sns.boxplot(data=df, x="category", y="full_entropy", order=present,
            palette=PALETTE, ax=ax, width=0.6, fliersize=2)
ax.axhline(7.5, color="red", linestyle="--", linewidth=1.2, label="t = 7.5")
ax.set_xticklabels([c.replace("_", "\n") for c in present], fontsize=8)
ax.set_xlabel("")
ax.set_ylabel("Full-file Shannon entropy (bits/byte)")
ax.set_title("Fig 3: Entropy by file category — legitimate compressed files overlap ransomware")
ax.legend(loc="lower right")
save(fig, "fig03_entropy_box_by_category")


# =====================================================================
# FIG 4: Violin + strip overlay (distribution shape + individual points)
# =====================================================================
fig, ax = plt.subplots(figsize=(11, 6))
sns.violinplot(data=df, x="category", y="full_entropy", order=present,
               palette=PALETTE, ax=ax, inner=None, alpha=0.4, cut=0)
sns.stripplot(data=df, x="category", y="full_entropy", order=present,
              ax=ax, size=2, alpha=0.5, color="black", jitter=True)
ax.axhline(7.5, color="red", linestyle="--", linewidth=1.2)
ax.set_xticklabels([c.replace("_", "\n") for c in present], fontsize=8)
ax.set_ylabel("Full-file Shannon entropy (bits/byte)")
ax.set_title("Fig 4: Violin + strip — density and individual observations")
save(fig, "fig04_entropy_violin_by_category")


# =====================================================================
# FIG 5: ROC curve (global threshold classifier)
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 6))
y_true = df["label"].values
scores = df["full_entropy"].values
fpr, tpr, _ = roc_curve(y_true, scores)
roc_auc = auc(fpr, tpr)
ax.plot(fpr, tpr, color="#C44E52", lw=2, label=f"Full entropy (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Fig 5: ROC curve — global entropy threshold classifier")
ax.legend(loc="lower right")
save(fig, "fig05_roc_full_entropy")


# =====================================================================
# FIG 6: Precision-Recall curve
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 6))
precision, recall, _ = precision_recall_curve(y_true, scores)
ax.plot(recall, precision, color="#4C72B0", lw=2, label="Full entropy")
ax.axhline(y_true.mean(), color="gray", linestyle="--", lw=1,
           label=f"Baseline (prevalence = {y_true.mean():.3f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Fig 6: Precision–Recall curve")
ax.legend()
save(fig, "fig06_precision_recall")


# =====================================================================
# FIG 7: Threshold sweep — all metrics (the paper's key diagnostic)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 6))
for col, label, color in [
    ("accuracy", "Accuracy", "#4C72B0"),
    ("precision", "Precision", "#DD8452"),
    ("recall", "Recall", "#55A868"),
    ("specificity", "Specificity", "#C44E52"),
    ("f1", "F1", "#8172B3"),
]:
    ax.plot(metrics["threshold"], metrics[col], label=label, linewidth=1.8, color=color)
ax.axvline(7.5, color="gray", linestyle=":", linewidth=1, label="t = 7.5")
ax.set_xlabel("Entropy threshold (bits/byte)")
ax.set_ylabel("Metric value")
ax.set_title("Fig 7: Threshold sweep — no single threshold satisfies all criteria")
ax.legend(loc="center right", ncol=1)
ax.set_ylim(-0.02, 1.02)
save(fig, "fig07_threshold_sweep_all_metrics")


# =====================================================================
# FIG 8: FPR and FNR trade-off (the practical decision curve)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(metrics["threshold"], metrics["fpr"], color="#C44E52",
        linewidth=2, label="False positive rate (benign flagged)")
ax.plot(metrics["threshold"], metrics["fnr"], color="#4C72B0",
        linewidth=2, label="False negative rate (encrypted missed)")
ax.axhline(0.05, color="gray", linestyle="--", linewidth=1, alpha=0.7)
ax.text(6.05, 0.055, "5% operating point", fontsize=8, color="gray")
ax.set_xlabel("Entropy threshold (bits/byte)")
ax.set_ylabel("Rate")
ax.set_title("Fig 8: FPR–FNR trade-off — raising threshold reduces FPs at cost of FNs")
ax.legend()
save(fig, "fig08_fpr_fnr_tradeoff")


# =====================================================================
# FIG 9: Confusion matrix at three thresholds
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, t in zip(axes, [7.0, 7.5, 7.8]):
    y_pred = (scores >= t).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                xticklabels=["Pred benign", "Pred encrypted"],
                yticklabels=["True benign", "True encrypted"])
    tn, fp, fn, tp = cm.ravel()
    ax.set_title(f"t = {t:.1f}\nFPR = {fp/(fp+tn):.3f}  FNR = {fn/(fn+tp):.3f}")
fig.suptitle("Fig 9: Confusion matrices at three practical thresholds", y=1.02)
save(fig, "fig09_confusion_matrices")


# =====================================================================
# FIG 10: FPR by category at the best-F1 threshold
# =====================================================================
best_t = metrics.loc[metrics["f1"].idxmax(), "threshold"]
fig, ax = plt.subplots(figsize=(10, 5))
benign = df[df["label"] == 0].copy()
benign["flagged"] = (benign["full_entropy"] >= best_t).astype(int)
fpr_by_cat = benign.groupby("category")["flagged"].mean().sort_values(ascending=False)
colors = ["#C44E52" if v > 0.3 else "#55A868" for v in fpr_by_cat.values]
ax.barh(fpr_by_cat.index, fpr_by_cat.values, color=colors, edgecolor="black", linewidth=0.5)
ax.axvline(0.05, color="gray", linestyle="--", linewidth=1, label="5% acceptable FPR")
ax.set_xlabel("False positive rate (fraction of benign files flagged)")
ax.set_title(f"Fig 10: FPR by file category at t = {best_t:.2f}")
ax.legend()
save(fig, "fig10_fpr_by_category")


# =====================================================================
# FIG 11: Header entropy vs full entropy scatter (colored by label)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    ax.scatter(sub["header_entropy"], sub["full_entropy"],
               s=18, alpha=0.55, label=name, color=color, edgecolor="none")
ax.axhline(7.5, color="gray", linestyle="--", lw=1)
ax.axvline(7.0, color="gray", linestyle=":", lw=1)
ax.set_xlabel("Header entropy (first 256 bytes)")
ax.set_ylabel("Full-file entropy")
ax.set_title("Fig 11: Header vs full entropy — encrypted files cluster top-right")
ax.legend()
save(fig, "fig11_header_vs_full_entropy")


# =====================================================================
# FIG 12: Chunk-mean vs chunk-std (encrypted files are more uniform)
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    ax.scatter(sub["chunk_mean_entropy"], sub["chunk_std_entropy"],
               s=18, alpha=0.55, label=name, color=color, edgecolor="none")
ax.set_xlabel("Mean chunk entropy (4 KB chunks)")
ax.set_ylabel("Standard deviation of chunk entropy")
ax.set_title("Fig 12: Within-file uniformity — encrypted files have low chunk variance")
ax.legend()
save(fig, "fig12_chunk_mean_vs_std")


# =====================================================================
# FIG 13: File size vs entropy (log-x) — do small files behave differently?
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 6))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    ax.scatter(sub["file_size"], sub["full_entropy"],
               s=14, alpha=0.45, label=name, color=color, edgecolor="none")
ax.set_xscale("log")
ax.axhline(7.5, color="gray", linestyle="--", lw=1)
ax.set_xlabel("File size (bytes, log scale)")
ax.set_ylabel("Full-file entropy")
ax.set_title("Fig 13: Size–entropy relationship — small files show more scatter")
ax.legend()
save(fig, "fig13_size_vs_entropy")


# =====================================================================
# FIG 14: Per-category mean entropy with 95% CI (bar + error)
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 5))
stats_df = df.groupby("category")["full_entropy"].agg(["mean", "std", "count"]).reindex(present)
ci = 1.96 * stats_df["std"] / np.sqrt(stats_df["count"])
colors_bar = ["#C44E52" if "ransomware" in c else "#4C72B0" for c in present]
ax.bar(range(len(present)), stats_df["mean"], yerr=ci, capsize=4,
       color=colors_bar, edgecolor="black", linewidth=0.5, alpha=0.85)
ax.set_xticks(range(len(present)))
ax.set_xticklabels([c.replace("_", "\n") for c in present], fontsize=8)
ax.axhline(7.5, color="red", linestyle="--", lw=1.2, label="t = 7.5")
ax.set_ylabel("Mean full-file entropy (95% CI)")
ax.set_title("Fig 14: Category means — overlapping CIs confirm separability problem")
ax.legend()
save(fig, "fig14_mean_entropy_ci")


# =====================================================================
# FIG 15: Stacked bar — composition of files above/below threshold
# =====================================================================
fig, ax = plt.subplots(figsize=(10, 5))
df["above_7_5"] = (df["full_entropy"] >= 7.5).astype(int)
comp = df.groupby(["category", "above_7_5"]).size().unstack(fill_value=0).reindex(present)
comp.columns = ["Below 7.5", "At or above 7.5"]
comp.plot(kind="barh", stacked=True, ax=ax, color=["#55A868", "#C44E52"],
          edgecolor="black", linewidth=0.4)
ax.set_xlabel("File count")
ax.set_title("Fig 15: Threshold composition — what fraction of each category exceeds 7.5?")
ax.legend(loc="lower right")
save(fig, "fig15_stacked_composition")


# =====================================================================
# FIG 16: ECDF (empirical CDF) by label
# =====================================================================
fig, ax = plt.subplots(figsize=(8, 5))
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    vals = np.sort(df[df["label"] == label]["full_entropy"].values)
    ax.plot(vals, np.arange(1, len(vals) + 1) / len(vals),
            label=f"{name} (n={len(vals)})", color=color, linewidth=2)
ax.set_xlabel("Full-file entropy")
ax.set_ylabel("Cumulative fraction of files")
ax.set_title("Fig 16: Empirical CDF — where do the distributions cross?")
ax.legend()
save(fig, "fig16_ecdf")


# =====================================================================
# FIG 17: Entropy gap (ransomware minus corresponding original) — RYUK only
# =====================================================================
# NapierOne filenames preserve original sequence numbers. We can pair
# ransomware-encrypted files with their benign originals by sequence prefix.
ryuk = df[df["category"] == "ransomware_ryuk"].copy()
ryuk["seq"] = ryuk["file_name"].str.extract(r"^(\d{4})")[0]
benign_lookup = df[df["label"] == 0].copy()
benign_lookup["seq"] = benign_lookup["file_name"].str.extract(r"^(\d{4})")[0]

matched = []
for _, r in ryuk.iterrows():
    candidates = benign_lookup[benign_lookup["seq"] == r["seq"]]
    if len(candidates) > 0:
        # pick the one with closest file size as a rough match
        idx = (candidates["file_size"] - r["file_size"]).abs().idxmin()
        orig = candidates.loc[idx]
        matched.append({
            "category": orig["category"],
            "orig_entropy": orig["full_entropy"],
            "enc_entropy": r["full_entropy"],
            "gap": r["full_entropy"] - orig["full_entropy"],
        })

if matched:
    match_df = pd.DataFrame(matched)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=match_df, x="category", y="gap", ax=ax,
                color="#8172B3", width=0.5)
    ax.axhline(0, color="black", linestyle="--", lw=1)
    ax.set_ylabel("Entropy increase (encrypted − original)")
    ax.set_xlabel("Original file category")
    ax.set_title("Fig 17: Ransomware entropy increase by source file type")
    save(fig, "fig17_entropy_gap_ryuk")

# =====================================================================
# FIG 18: Heatmap of FPR by category × threshold
# =====================================================================
benign = df[df["label"] == 0].copy()
thresholds_hm = np.arange(6.5, 8.01, 0.1)
hm_data = []
for t in thresholds_hm:
    row = {}
    for cat in [c for c in present if "ransomware" not in c]:
        sub = benign[benign["category"] == cat]
        row[cat] = (sub["full_entropy"] >= t).mean()
    hm_data.append(row)
hm_df = pd.DataFrame(hm_data, index=[f"{t:.1f}" for t in thresholds_hm])

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(hm_df.T, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax,
            cbar_kws={"label": "FPR"}, linewidths=0.5)
ax.set_xlabel("Threshold (bits/byte)")
ax.set_ylabel("Benign category")
ax.set_title("Fig 18: FPR heatmap — compressed formats fail across all thresholds")
save(fig, "fig18_fpr_heatmap")


# =====================================================================
# FIG 19: Category-wise entropy boxplot with individual points (publication variant)
# =====================================================================
fig, ax = plt.subplots(figsize=(12, 6))
positions = []
for i, cat in enumerate(present):
    sub = df[df["category"] == cat]["full_entropy"].values
    bp = ax.boxplot(sub, positions=[i], widths=0.5, patch_artist=True,
                    showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor(PALETTE[cat])
        patch.set_alpha(0.6)
    # jitter points
    x_jitter = np.random.normal(i, 0.06, len(sub))
    ax.scatter(x_jitter, sub, s=6, alpha=0.35, color="black", edgecolor="none")
ax.axhline(7.5, color="red", linestyle="--", lw=1.2)
ax.set_xticks(range(len(present)))
ax.set_xticklabels([c.replace("_", "\n") for c in present], fontsize=8)
ax.set_ylabel("Full-file entropy (bits/byte)")
ax.set_title("Fig 19: Per-category distribution with individual observations")
save(fig, "fig19_category_distribution_detailed")


# =====================================================================
# FIG 20: ROC curves stratified by benign category (one-vs-rest)
# =====================================================================
# For each benign category, compute how well entropy separates it from
# all ransomware files.
ransom = df[df["label"] == 1]["full_entropy"].values
fig, ax = plt.subplots(figsize=(8, 6))
for cat in [c for c in present if "ransomware" not in c]:
    benign_cat = df[df["category"] == cat]["full_entropy"].values
    y_true_cat = np.concatenate([np.zeros(len(benign_cat)), np.ones(len(ransom))])
    scores_cat = np.concatenate([benign_cat, ransom])
    fpr_c, tpr_c, _ = roc_curve(y_true_cat, scores_cat)
    auc_c = auc(fpr_c, tpr_c)
    ax.plot(fpr_c, tpr_c, lw=1.5, alpha=0.8, label=f"{cat} vs ransomware (AUC={auc_c:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Fig 20: One-vs-rest ROC — which benign format is hardest to separate?")
ax.legend(fontsize=7, loc="lower right")
save(fig, "fig20_roc_by_category")


# =====================================================================
# FIG 21: Correlation matrix of entropy features
# =====================================================================
fig, ax = plt.subplots(figsize=(7, 6))
corr_cols = ["full_entropy", "header_entropy", "chunk_mean_entropy",
             "chunk_std_entropy", "file_size"]
corr = df[corr_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            square=True, ax=ax, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Fig 21: Correlation between entropy features and file size")
save(fig, "fig21_feature_correlation")


# =====================================================================
# FIG 22: Paper-summary dashboard (2×3 panel composite)
# =====================================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# Panel A: boxplot by category
ax = axes[0, 0]
sns.boxplot(data=df, x="category", y="full_entropy", order=present,
            palette=PALETTE, ax=ax, width=0.5, fliersize=1)
ax.axhline(7.5, color="red", linestyle="--", lw=1)
ax.set_xticklabels([c.split("_")[0] for c in present], rotation=45, ha="right", fontsize=7)
ax.set_title("(A) Entropy by category")
ax.set_xlabel(""); ax.set_ylabel("Entropy (bits/byte)")

# Panel B: ROC
ax = axes[0, 1]
ax.plot(fpr, tpr, color="#C44E52", lw=2)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title(f"(B) ROC (AUC = {roc_auc:.3f})")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")

# Panel C: threshold sweep
ax = axes[0, 2]
ax.plot(metrics["threshold"], metrics["fpr"], label="FPR", color="#C44E52", lw=1.5)
ax.plot(metrics["threshold"], metrics["fnr"], label="FNR", color="#4C72B0", lw=1.5)
ax.set_title("(C) FPR vs FNR")
ax.set_xlabel("Threshold"); ax.legend(fontsize=7)

# Panel D: FPR by category at best t
ax = axes[1, 0]
ax.barh(fpr_by_cat.index, fpr_by_cat.values, color=colors, edgecolor="black", linewidth=0.4)
ax.axvline(0.05, color="gray", linestyle="--", lw=1)
ax.set_title(f"(D) FPR by category (t={best_t:.2f})")
ax.set_xlabel("FPR")

# Panel E: KDE
ax = axes[1, 1]
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sns.kdeplot(df[df["label"] == label]["full_entropy"], ax=ax,
                fill=True, alpha=0.3, label=name, color=color)
ax.set_title("(E) Entropy density overlap")
ax.set_xlabel("Entropy"); ax.legend(fontsize=7)

# Panel F: header vs full
ax = axes[1, 2]
for label, name, color in [(0, "Benign", "#4C72B0"), (1, "Encrypted", "#C44E52")]:
    sub = df[df["label"] == label]
    ax.scatter(sub["header_entropy"], sub["full_entropy"], s=10, alpha=0.4,
               color=color, label=name, edgecolor="none")
ax.set_title("(F) Header vs full entropy")
ax.set_xlabel("Header entropy"); ax.set_ylabel("Full entropy")

fig.suptitle("Fig 22: Summary dashboard — Shannon entropy as a standalone ransomware detector on NapierOne", y=1.02)
save(fig, "fig22_summary_dashboard")


print("\nAll figures generated in:", FIG.resolve())
print(f"Total figures: 22")