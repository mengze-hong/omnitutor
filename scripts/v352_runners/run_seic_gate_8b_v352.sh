#!/usr/bin/env bash
umask 000
set -euo pipefail
OMNITUTOR_ROOT="${OMNITUTOR_ROOT:-.}"
cd "$OMNITUTOR_ROOT"
PY=/opt/today-live-omni/.venv/bin/python
LOGDIR="runs_v352/_logs"
mkdir -p "$LOGDIR" "runs_v352/seic_gate_minicpm_8b"

run_shard() {
  local gpu=$1 sid=$2
  CUDA_VISIBLE_DEVICES=$gpu $PY -u runs_v352/run_duplex_39.py gate_minicpm \
    --preset minicpm \
    --manifest manifests_v352/eval_inputs_verified352.jsonl \
    --dataset-dir dataset_v352 \
    --cache-dir cache/prepared_v352 \
    --routing-manifest runs_v352/gate_v352/seic_gate_cv5_minicpm/oof_routing_manifest.json \
    --alpha 0.05 \
    --tutor-style socratic \
    --out-dir runs_v352/seic_gate_minicpm_8b \
    --shard-idx "$sid" --num-shards 3 --resume \
    > "$LOGDIR/seic_gate_8b_s${sid}.log" 2>&1
}

run_shard 5 0 & P0=$!
sleep 4
run_shard 5 1 & P1=$!
sleep 4
run_shard 7 2 & P2=$!
echo "[$(date "+%F %T")] Launched 3 shards: P0=$P0(gpu5) P1=$P1(gpu5) P2=$P2(gpu7)"
wait $P0 $P1 $P2
mkdir -p runs_v352/seic_gate_minicpm_8b/cases
for d in runs_v352/seic_gate_minicpm_8b/R*; do
  [ -d "$d" ] && ln -sfn "../$(basename "$d")" "runs_v352/seic_gate_minicpm_8b/cases/$(basename "$d")"
done
chmod -R a+rwX runs_v352/seic_gate_minicpm_8b
echo "[$(date "+%F %T")] === SEIC_GATE_MINICPM_8B 352/352 COMPLETE ==="
