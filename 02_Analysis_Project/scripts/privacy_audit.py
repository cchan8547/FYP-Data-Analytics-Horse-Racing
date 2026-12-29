#!/usr/bin/env python3
"""Audit public repository content for private identity and stale handover data."""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXT_SUFFIXES = {
    ".bib", ".cfg", ".csv", ".html", ".ini", ".js", ".json", ".jsonl",
    ".log", ".md", ".page", ".pptd", ".py", ".tex", ".toml", ".txt",
    ".yaml", ".yml", ".gitignore",
}
SKIP_DIRECTORIES = {".git", ".github", "__pycache__", ".pytest_cache", "node_modules"}
# Split literals keep this audit from matching its own pattern definitions.
SENSITIVE_MARKERS = {
    "personal name": "Chan Hui" + " Man",
    "compact personal name": "ChanHui" + "Man",
    "student identifier": "23087426" + "D",
    "academic reviewer identity": "Cedric" + " Yiu",
    "academic department": "Department of Applied" + " Mathematics",
    "academic system": "Final Year Project" + " System",
    "submission platform": "Black" + "board",
    "similarity service": "Turn" + "itin",
    "declaration requirement": "declaration" + " form",
    "reviewer identity": "super" + "visor",
    "presentation reviewer": "pro" + "fessor",
    "assistant handover": "next" + " assistant",
    "assistant handover instructions": "Suggested first" + " message",
    "conversation handover": "previous" + " conversation",
    "project-instruction handover": "project" + " instructions",
    "required upload filename": "Submission" + " filename",
    "submission timing": "submission-" + "deadline",
}


def iter_public_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in SKIP_DIRECTORIES for part in relative.parts):
            continue
        yield path, relative


def markers_in_text(text: str) -> set[str]:
    lowered = text.lower()
    return {label for label, marker in SENSITIVE_MARKERS.items() if marker.lower() in lowered}


def audit_repository(root: Path = REPO_ROOT) -> list[dict[str, str]]:
    """Return findings without printing the sensitive values themselves."""
    findings = []
    for path, relative in iter_public_files(root):
        path_text = str(relative).replace("\\", "/")
        for label in sorted(markers_in_text(path_text)):
            findings.append({"path": path_text, "marker": label, "location": "filename"})

        suffix = path.suffix.lower()
        contents = []
        if suffix in TEXT_SUFFIXES or path.name in TEXT_SUFFIXES:
            contents.append((path.read_text(encoding="utf-8", errors="ignore"), "content"))
        elif suffix == ".pptx":
            try:
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        if name.endswith(".xml"):
                            contents.append((archive.read(name).decode("utf-8", errors="ignore"), f"Office XML: {name}"))
            except zipfile.BadZipFile:
                findings.append({"path": path_text, "marker": "unreadable Office document", "location": "content"})
        elif suffix == ".pdf":
            # PDF text can be compressed; canonical LaTeX sources are scanned above.
            # Raw-byte matching still catches identity in common metadata fields.
            contents.append((path.read_bytes().decode("latin-1", errors="ignore"), "PDF metadata/raw bytes"))
        for text, location in contents:
            for label in sorted(markers_in_text(text)):
                findings.append({"path": path_text, "marker": label, "location": location})
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    findings = audit_repository(args.root.resolve())
    if findings:
        print("Public-content privacy audit failed:")
        for finding in findings:
            print(f"- {finding['path']} [{finding['location']}]: {finding['marker']}")
        return 1
    print("Public-content privacy audit passed: no sensitive markers found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
