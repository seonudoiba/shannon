#!/usr/bin/env python3
"""
01_extract_entropy.py
Compute Shannon entropy features for all files in napierone_data/.
Output: entropy_features.csv
"""

import math
import os
import csv
from pathlib import Path
from collections import Counter

DATA_DIR = Path("napierone_data")
OUTPUT_CSV = Path("analysis/entropy_features.csv")

# Map folder name -> (label, category)
# label: 1 = encrypted/ransomware, 0 = benign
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
    """Shannon entropy in bits per byte (0-8)."""
    if not data:
        return 0.0
    counter = Counter(data)
    length = len(data)
    entropy = 0.0
    for count in counter.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def chunk_entropies(data: bytes, chunk_size: int = 4096):
    """Return list of per-chunk entropies."""
    chunks = []
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i + chunk_size]
        if len(chunk) >= 256:  # ignore tiny trailing chunks
            chunks.append(shannon_entropy(chunk))
    return chunks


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

            full_ent = shannon_entropy(data)
            header_ent = shannon_entropy(data[:256])
            chunks = chunk_entropies(data)
            chunk_mean = sum(chunks) / len(chunks) if chunks else 0.0
            chunk_std = (
                math.sqrt(sum((x - chunk_mean) ** 2 for x in chunks) / len(chunks))
                if chunks else 0.0
            )

            rows.append({
                "file_name": f.name,
                "folder": folder_name,
                "category": category,
                "label": label,
                "file_size": len(data),
                "full_entropy": round(full_ent, 6),
                "header_entropy": round(header_ent, 6),
                "chunk_mean_entropy": round(chunk_mean, 6),
                "chunk_std_entropy": round(chunk_std, 6),
                "n_chunks": len(chunks),
            })

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[done] wrote {len(rows)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()