#!/usr/bin/env bash
umask 000
set -euo pipefail
OMNITUTOR_ROOT="${OMNITUTOR_ROOT:-.}"
cd "$OMNITUTOR_ROOT"
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="${OMNITUTOR_ROOT:-.}:${OMNITUTOR_ROOT:-.}/eval"
LOG="runs_v352/_logs/moss_vl_gpu5.log"
: > "$LOG"
read -r -a IDS <<< "$(python3 -c 'import json; print(" ".join(json.loads(l)["recording_id"] for l in open("manifests_v352/eval_inputs_delta78.jsonl") if l.strip()))')"
echo "[$(date "+%F %T")] >>> MOSS-VL-Realtime (78 delta on GPU 5)" | tee -a "$LOG"
/opt/today-live-omni/.venv/bin/python -u - <<'PYEOF' "${IDS[@]}" >> "$LOG" 2>&1
import sys, types
from eval import run_moss_vl_realtime as rm
import transformers.dynamic_module_utils as dmu
dmu.check_imports = lambda filename: []
tc = types.ModuleType("torchcodec")
tcd = types.ModuleType("torchcodec.decoders")
tcd.VideoDecoder = object
tc.decoders = tcd
sys.modules["torchcodec"] = tc
sys.modules["torchcodec.decoders"] = tcd

_orig_fp = rm.AutoModelForCausalLM.from_pretrained.__func__
@classmethod
def _sdpa_fp(cls, *a, **kw):
    if kw.get("attn_implementation") == "flash_attention_2":
        kw["attn_implementation"] = "sdpa"
    return _orig_fp(cls, *a, **kw)
rm.AutoModelForCausalLM.from_pretrained = _sdpa_fp

sys.argv = [
    "run_moss_vl_realtime.py",
    "--ckpt", "${MOSS_CKPT_DIR:-checkpoints/moss-vl-realtime}",
    "--asr-url", "http://127.0.0.1:28212",
    "--manifest", "manifests_v352/eval_inputs_verified352.jsonl",
    "--cache-dir", "cache/prepared_v352",
    "--out-dir", "runs_v352/moss-vl-realtime-voxcpm2",
    "--model-id", "moss-vl-realtime-voxcpm2",
    "--resume", "--ids", *sys.argv[1:],
]
rm.main()
PYEOF
echo "[$(date "+%F %T")] === MOSS-VL DONE ===" | tee -a "$LOG"
