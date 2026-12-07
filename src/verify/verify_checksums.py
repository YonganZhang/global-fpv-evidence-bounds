#!/usr/bin/env python3
"""Verify SHA256SUMS.txt integrity across packaged files."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: Path, root_dir: Path) -> int:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing checksum manifest: {manifest_path}")
    lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    failures: list[str] = []
    for line in lines:
        parts = line.split("  ", 1)
        if len(parts) != 2:
            failures.append(f"Malformed line: {line}")
            continue
        expected, rel = parts
        target = root_dir / rel
        if not target.is_file():
            failures.append(f"Missing file: {rel}")
        elif sha256_file(target) != expected:
            failures.append(f"Digest mismatch: {rel}")
    if failures:
        for msg in failures:
            print(f"[CHECKSUM ERROR] {msg}", file=sys.stderr)
        raise SystemExit(1)
    return len(lines)


def main() -> None:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Verify SHA256SUMS.txt file digests.")
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = (args.manifest or (root / "SHA256SUMS.txt")).resolve()
    count = verify_manifest(manifest, root)
    print(f"[SHA-256 VERIFIED] All {count} packaged files match SHA256SUMS.txt.")


if __name__ == "__main__":
    main()
