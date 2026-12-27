#!/usr/bin/env bash
umask 000
set -euo pipefail
OMNITUTOR_ROOT="${OMNITUTOR_ROOT:-.}"
cd "$OMNITUTOR_ROOT"
export CUDA_VISIBLE_DEVICES=7
PY=/opt/today-live-omni/.venv/bin/python
LOG="runs_v352/_logs/sage_gpu7.log"
: > "$LOG"
read -r -a IDS <<< "$(python3 -c 'import json; print(" ".join(json.loads(l)["recording_id"] for l in open("manifests_v352/eval_inputs_delta78.jsonl") if l.strip()))')"
echo "[$(date "+%F %T")] >>> Sage-8B (${#IDS[@]} delta+R176 on GPU 7)" | tee -a "$LOG"
$PY -u runs_v352/run_duplex_39.py duplex \
  --system sage \
  --manifest manifests_v352/eval_inputs_verified352.jsonl \
  --dataset-dir dataset_v352 \
  --cache-dir cache/prepared_v352 \
  --out-dir runs_v352/sage-interaction-voice \
  --ids "${IDS[@]}" >> "$LOG" 2>&1
echo "[$(date "+%F %T")] === SAGE-8B DONE ===" | tee -a "$LOG"
