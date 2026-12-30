#!/usr/bin/env python3
"""Regenerate byte sizes and SHA-256 hashes for indexed public files."""
from __future__ import annotations

import csv
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "FILE_MANIFEST.csv"


def main():
    paths = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    rows = []
    for relative in sorted(paths):
        if relative == MANIFEST.name:
            continue
        path = ROOT / relative
        if path.suffix.lower() in {".pdf", ".pptx"}:
            raise ValueError(f"Compiled documents must not be tracked: {relative}")
        data = path.read_bytes()
        rows.append((relative.replace("\\", "/"), len(data), hashlib.sha256(data).hexdigest()))
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["path", "size_bytes", "sha256"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} integrity records to {MANIFEST.name}")


if __name__ == "__main__":
    main()
