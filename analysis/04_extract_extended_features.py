#!/usr/bin/env python3
"""
04_extract_extended_features.py
Compute Rényi entropy (alpha=0.5, 2, inf) and chi-square uniformity test
for all files. Requires scipy.
Output: analysis/extended_features.csv
"""

import math
import csv
from pathlib import Path
from collections import Counter

import numpy as np
from scipy import stats

DATA_DIR = Path("napierone_data")
OUTPUT_CSV = Path("analysis/extended_features.csv")

FOLDER_MAP = {
    "RANSOMWARE-RYUK-tiny":   (1, "ransomware_ryuk"),
    "RANSOMWARE-PHOBOS-tiny": (1, "ransomware_phobos"),
    "ZIP-DEFLATE-tiny":       (0, "legit_zip"),
    "ZIP-HIGH-COMPRESSION-tiny": (0, "legit_zip_high"),
    "JPG-q075-tiny":          (0, "legit_jpg"),
    "MP3-tiny":               (0, "legit_mp3"),
    "PDF-tiny":               (0, "legit_pdf"),
    "TXT-tiny":               (0, "ordinary_txt"),
    "CSV-tiny":               (0, "ordinary_csv"),
    "HTML-tiny":              (0, "ordinary_html"),
}


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counter = Counter(data)
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counter.values())


def renyi_entropy(data: bytes, alpha: float) -> float:
    """Rényi entropy of order alpha (alpha != 1)."""
    if not data:
        return 0.0
    counter = Counter(data)
    length = len(data)
    if alpha == 1.0:
        return shannon_entropy(data)
    if alpha == float("inf"):
        # min-entropy: -log2(max p)
        p_max = max(counter.values()) / length
        return -math.log2(p_max)
    s = sum((c / length) ** alpha for c in counter.values())
    return (1.0 / (1.0 - alpha)) * math.log2(s)


def chi_square_uniformity(data: bytes):
    """
    Chi-square goodness-of-fit against a uniform distribution over 256 byte
    values. Returns (statistic, p_value, dof).
    A large statistic / small p-value indicates the distribution differs
    from uniform (i.e. NOT encrypted-like).
    """
    if not data:
        return 0.0, 1.0, 255
    counts = np.zeros(256, dtype=np.int64)
    for b, c in Counter(data).items():
        counts[b] = c
    expected = len(data) / 256.0
    stat = float(np.sum((counts - expected) ** 2 / expected))
    p = float(stats.chi2.sf(stat, df=255))
    return stat, p, 255


def main():
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for folder_name, (label, category) in FOLDER_MAP.items():
        folder = DATA_DIR / folder_name
        if not folder.exists():
            print(f"[WARN] missing folder: {folder}")
            continue

        files = [f for f in folder.rglob("*") if f.is_file()]
        print(f"[scan] {folder_name}: {len(files)} files")

        for f in files:
            try:
                data = f.read_bytes()
            except Exception as e:
                print(f"  [skip] {f.name}: {e}")
                continue
            if len(data) < 256:
                continue

            chi_stat, chi_p, dof = chi_square_uniformity(data)
            # normalise chi-square by file length for cross-size comparability
            chi_norm = chi_stat / len(data)

            rows.append({
                "file_name": f.name,
                "folder": folder_name,
                "category": category,
                "label": label,
                "file_size": len(data),
                "shannon": round(shannon_entropy(data), 6),
                "renyi_0_5": round(renyi_entropy(data, 0.5), 6),
                "renyi_2": round(renyi_entropy(data, 2.0), 6),
                "renyi_inf": round(renyi_entropy(data, float("inf")), 6),
                "chi_square": round(chi_stat, 4),
                "chi_square_norm": round(chi_norm, 6),
                "chi_p_value": float(f"{chi_p:.6e}"),
            })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[done] wrote {len(rows)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()