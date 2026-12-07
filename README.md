# Shannon Entropy as a Ransomware Detector: Reproducible Experiment on NapierOne

## Overview

This repository contains the complete experimental pipeline for evaluating
whether Shannon entropy can reliably distinguish ransomware-encrypted files
from legitimate compressed and ordinary files.

The experiment uses **real data only** — no synthetic encryption, no
self-generated samples. All ransomware-encrypted files are actual outputs
produced by real ransomware strains (Ryuk, Phobos) as documented in the
NapierOne dataset paper (Davies, Macfarlane & Buchanan, 2022).

**Research question**: How accurately can Shannon entropy distinguish
ransomware-encrypted files from compressed and ordinary files, and is the
limitation specific to Shannon entropy or structural to byte-distribution
statistics in general?

**Answer (one line)**: At any threshold that achieves ≥ 87% recall, the
detector flags ≥ 26% of benign files; Rényi entropy across three orders
performs within ±0.015 AUC of Shannon, and chi-square uniformity testing
performs worse than chance — the failure is structural.

---

## Quick Start

```powershell
# 1. Download the data (~1.2 GB from public S3, no AWS account required)
py download_napierone.py

# 2. Extract Shannon entropy features from all files
py analysis\01_extract_entropy.py

# 3. Run threshold sweep for Shannon detector
py analysis\02_threshold_analysis.py

# 4. Generate the 22 base figures
py analysis\03_generate_charts.py

# 5. Extract Rényi + chi-square features
py analysis\04_extract_extended_features.py

# 6. Compare all detectors
py analysis\05_compare_detectors.py

# 7. Generate the 10 additional figures
py analysis\06_extended_charts.py