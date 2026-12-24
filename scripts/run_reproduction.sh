#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export MPLBACKEND="Agg"
export MPLCONFIGDIR="/tmp/fpv_repo_mpl"
export PYTHONDONTWRITEBYTECODE="1"

mkdir -p "${REPO_ROOT}/results"

echo "======================================================================"
echo " Global Three-Level FPV Potential — Reproducibility Suite"
echo "======================================================================"
echo "[1/3] Verifying SHA-256 checksums across packaged files..."
python3 -m src.verify.verify_checksums --root "${REPO_ROOT}"

echo "[2/3] Running offline CPU physical-economic & evaporation smoke test..."
python3 -m src.verify.numeric_smoke \
  --data-dir "${REPO_ROOT}/data" \
  --results-dir "${REPO_ROOT}/results"

echo "[3/3] Reconstructing 199,976 waterbody weights & verifying primary-network and delivery results..."
python3 -m src.verify.reproduce_manuscript_headlines \
  --data-dir "${REPO_ROOT}/data" \
  --results-dir "${REPO_ROOT}/results"

echo "======================================================================"
echo " All verification and reproduction stages passed with ZERO errors."
echo "======================================================================"
