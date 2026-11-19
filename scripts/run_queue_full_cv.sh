#!/usr/bin/env bash
# Full five-fold runs for every method (finished folds are skipped).
set -e
cd "$(dirname "$0")/.."
PY="${PY:-python}"   # set PY to your interpreter if needed
mkdir -p logs
"$PY" scripts/05_federated_cv.py --methods fedruler ordinal_shared fedavg centralized fedprox fedadagrad fedadam fedyogi >> logs/full_cv.log 2>&1
"$PY" scripts/06_summarize.py >> logs/full_cv.log 2>&1
