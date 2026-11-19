#!/usr/bin/env bash
# Week 12 GPU queue: pilot fold 1 (FedAvg, FedRuler) to check the pipeline end to end, then backbone selection.
cd "$(dirname "$0")/.."
PY="${PY:-python}"   # set PY to your interpreter if needed
"$PY" scripts/05_federated_cv.py --methods fedavg fedruler --folds 1 --results-dir results_pilot > logs/pilot_fold1.log 2>&1
"$PY" scripts/04_backbone_selection.py > logs/04_backbone_selection.log 2>&1
