#!/usr/bin/env python3
"""
Download a curated NapierOne subset with live progress and percentage.
"""

import subprocess
import sys
import time
import zipfile
from pathlib import Path

BUCKET = "s3://napierone.com"
OUTPUT_DIR = Path("napierone_data")

FILES = [
    ("NapierOne/Data/EXTRA/RANSOMWARE-RYUK-tiny.zip",   "RANSOMWARE-RYUK-tiny.zip"),
    ("NapierOne/Data/EXTRA/RANSOMWARE-PHOBOS-tiny.zip", "RANSOMWARE-PHOBOS-tiny.zip"),
    ("NapierOne/Data/ZIP/ZIP-DEFLATE-tiny.zip",          "ZIP-DEFLATE-tiny.zip"),
    ("NapierOne/Data/ZIP/ZIP-HIGH-COMPRESSION-tiny.zip", "ZIP-HIGH-COMPRESSION-tiny.zip"),
    ("NapierOne/Data/JPG/JPG-q075-tiny.zip",             "JPG-q075-tiny.zip"),
    ("NapierOne/Data/MP3/MP3-tiny.zip",                  "MP3-tiny.zip"),
    ("NapierOne/Data/PDF/PDF-tiny.zip",                  "PDF-tiny.zip"),
    ("NapierOne/Data/TXT/TXT-tiny.zip",   "TXT-tiny.zip"),
    ("NapierOne/Data/CSV/CSV-tiny.zip",   "CSV-tiny.zip"),
    ("NapierOne/Data/HTML/HTML-tiny.zip", "HTML-tiny.zip"),
]


def get_remote_size(s3_key: str) -> int:
    """Return expected size in bytes from S3."""
    result = subprocess.run(
        ["aws", "s3", "ls", "--no-sign-request", f"{BUCKET}/{s3_key}"],
        capture_output=True, text=True, shell=True,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return 0
    # Output format: "2021-12-30 15:24:27  151629553 RANSOMWARE-RYUK-tiny.zip"
    parts = result.stdout.split()
    try:
        return int(parts[2])
    except (IndexError, ValueError):
        return 0


def bar(frac: float, width: int = 30) -> str:
    """Render a simple ASCII progress bar."""
    frac = max(0.0, min(1.0, frac))
    filled = int(width * frac)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def download_with_progress(s3_key: str, dest: Path) -> bool:
    """Download one file, showing percentage in the terminal."""
    total = get_remote_size(s3_key)
    if total == 0:
        print(f"  [warn] could not read remote size for {s3_key}")
        total = 1  # avoid division by zero

    proc = subprocess.Popen(
        ["aws", "s3", "cp", "--no-sign-request",
         f"{BUCKET}/{s3_key}", str(dest)],
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    t0 = time.time()
    while proc.poll() is None:
        done = 0
        # AWS CLI writes to a .XXXX temp file; check both names
        if dest.exists():
            done = dest.stat().st_size
        else:
            for p in dest.parent.glob(f"{dest.name}.*"):
                done = p.stat().st_size
                break
        pct = 100.0 * done / total
        speed = done / max(time.time() - t0, 1e-6) / 1e6  # MB/s
        sys.stdout.write(
            f"\r  {bar(done/total)} {pct:5.1f}%  "
            f"{done/1e6:7.1f}/{total/1e6:.1f} MB  {speed:5.2f} MB/s   "
        )
        sys.stdout.flush()
        time.sleep(0.5)

    stdout, stderr = proc.communicate()
    sys.stdout.write("\n")
    if proc.returncode != 0:
        print(f"  [error] {stderr.strip()}")
        return False

    # verify final size
    actual = dest.stat().st_size if dest.exists() else 0
    if actual != total:
        print(f"  [warn] size mismatch: local={actual} remote={total}")
    else:
        print(f"  [ok] {dest.name} ({actual/1e6:.1f} MB)")
    return True


def extract(zip_path: Path) -> None:
    extract_dir = zip_path.parent / zip_path.stem
    if extract_dir.exists():
        print(f"  [skip] already extracted: {extract_dir.name}")
        return
    print(f"  extracting {zip_path.name} -> {extract_dir.name}/")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except (zipfile.BadZipFile, OSError) as e:
        print(f"  [warn] extraction failed: {e}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Downloading {len(FILES)} files to {OUTPUT_DIR.resolve()}\n")

    for i, (s3_key, local_name) in enumerate(FILES, 1):
        dest = OUTPUT_DIR / local_name
        print(f"[{i}/{len(FILES)}] {local_name}")

        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [skip] already exists ({dest.stat().st_size/1e6:.1f} MB)")
        else:
            # remove any stale partial files
            for p in OUTPUT_DIR.glob(f"{local_name}.*"):
                try:
                    p.unlink()
                except OSError:
                    pass
            if not download_with_progress(s3_key, dest):
                print("  [fatal] download failed, stopping.")
                sys.exit(1)
        print()

    print("[extract]")
    for _, local_name in FILES:
        z = OUTPUT_DIR / local_name
        if z.exists():
            extract(z)

    print("\nDone. Data in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()