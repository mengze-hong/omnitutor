from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_R = _Path(__file__).resolve().parents[1]
for _rp in (str(_R), str(_R / "eval"), str(_R / "omnitutor_seic")):
    if _rp not in _sys.path:
        _sys.path.insert(0, _rp)
"""One-Pass Strictly-Causal Feature & Hidden-State Extractor for SEIC-Gate.

Runs frozen MiniCPM-o 4.5 (or Sage-Interaction) ONCE in forced listen-only streaming mode
at 1 Hz, hooking the final LLM RMSNorm layer (`duplex.model.llm.model.norm`) with ZERO
modification to model weights or modeling files.

Per recording_id, saves compact `.npz` (~150 KB/clip):
  - `hidden_f16`: [T, H] last-token frozen hidden states at each second (fp16)
  - `conf_stats`: [T, 6] [logit_listen, logit_speak, delta_sl, p_listen, p_speak, entropy]
  - `phys_feats`: [T, 6] [step_ink, cum_ink, shake_frac, settled_s/10, vad_busy, since_speech/10]
  - `media_t_s` : [T] float32 timestamps (1.0 .. T.0)

After this one-time extraction, ALL 5-fold nested CV, cross-subject LOSO, counterfactual
augmentation, and Conformal Risk Control curves iterate in minutes on CPU/single GPU with
ZERO redundant backbone forward passes!
"""


import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from run_harness_qwen import _compress_jpeg_under_limit  # noqa: E402
from run_minicpm_duplex import SYSTEM_PRESETS, build_prompt, load_model  # noqa: E402
from omnitutor_seic.seic_causal_vad import run_strict_causal_vad  # noqa: E402
from omnitutor_seic.seic_core import SparseInkTracker  # noqa: E402


class FinalNormHiddenHook:
    """Non-invasive forward hook capturing the last token hidden vector before lm_head."""

    def __init__(self, duplex: Any) -> None:
        self.latest: Optional[np.ndarray] = None
        target = self._find_norm_module(duplex)
        self._handle = target.register_forward_hook(self._hook_fn)

    @staticmethod
    def _find_norm_module(duplex: Any) -> torch.nn.Module:
        llm = duplex.model.llm
        if hasattr(llm, "model") and hasattr(llm.model, "norm"):
            return llm.model.norm
        if hasattr(llm, "norm"):
            return llm.norm
        raise RuntimeError(f"Cannot locate final RMSNorm layer on {type(llm)}")

    def _hook_fn(self, _mod: torch.nn.Module, _inp: Any, output: Any) -> None:
        hs = output[0] if isinstance(output, tuple) else output
        if isinstance(hs, torch.Tensor) and hs.dim() >= 2:
            vec = hs.detach().reshape(-1, hs.shape[-1])[-1].float().cpu().numpy()
            self.latest = vec.astype(np.float16)

    def close(self) -> None:
        self._handle.remove()


def _extract_conf_6d(
    pending_logits: Optional[torch.Tensor],
    listen_id: int,
    speak_id: int,
) -> np.ndarray:
    if pending_logits is None:
        return np.zeros(6, dtype=np.float32)
    l1 = pending_logits.detach().float().reshape(-1, pending_logits.shape[-1])[-1]
    l_listen = float(l1[listen_id].item())
    l_speak = float(l1[speak_id].item())
    delta = l_speak - l_listen
    log_p = torch.log_softmax(l1, dim=-1)
    p = torch.exp(log_p)
    p_listen = float(p[listen_id].item())
    p_speak = float(p[speak_id].item())
    entropy = float(-(p * log_p).sum().item())
    return np.asarray([l_listen, l_speak, delta, p_listen, p_speak, entropy], dtype=np.float32)


def extract_one_episode(
    duplex: Any,
    hook: FinalNormHiddenHook,
    item: Dict[str, Any],
    cache_root: Path,
    ref_audio_path: Path,
    out_npz: Path,
    seed: int,
) -> Dict[str, Any]:
    rid = item["recording_id"]
    case_cache = cache_root / rid
    meta = json.loads((case_cache / "meta.json").read_text(encoding="utf-8"))
    dur_s = float(meta["duration_s"])
    tail_grace_s = float(item.get("tail_grace_s", 5.0))
    active_secs = max(1, int(math.ceil(dur_s)))
    total_secs = active_secs + int(round(tail_grace_s))

    frames_paths = sorted((case_cache / "frames").glob("*.jpg"))
    jpegs = [_compress_jpeg_under_limit(fp) for fp in frames_paths]
    raw_pcm = (case_cache / "audio_16k.pcm").read_bytes()
    pcm_i16 = np.frombuffer(raw_pcm, dtype="<i2")

    # Strictly frame-causal VAD + sparse-ink physical tracker (zero lookahead!)
    vad = run_strict_causal_vad(pcm_i16, tail_silence_s=tail_grace_s, hangover_s=1.2)
    ink = SparseInkTracker(settle_wait_s=0.8, recheck_wait_s=1.5, heartbeat_wait_s=4.0)

    prompt = build_prompt(item, strip_history=False, tutor_style="socratic")
    torch.manual_seed(seed)
    np.random.seed(seed)

    duplex.generate_audio = False
    duplex.force_listen_count = total_secs + 16  # strictly silent observation (zero self-contamination)
    listen_id = int(duplex.listen_token_id)
    speak_id = int(duplex.speak_token_id)

    hiddens: List[np.ndarray] = []
    confs: List[np.ndarray] = []
    phys_list: List[np.ndarray] = []
    t_list: List[float] = []
    last_busy_t = -99.0

    with torch.inference_mode():
        duplex.prepare(prefix_system_prompt=prompt, prompt_wav_path=str(ref_audio_path))
        for sec in range(total_secs):
            t_s = float(sec + 1)
            f_idx = min(sec, len(frames_paths) - 1)
            img = Image.open(frames_paths[f_idx]).convert("RGB")

            if sec >= active_secs:
                wave_f32 = np.zeros(16000, dtype=np.float32)
            else:
                s0, s1 = sec * 16000, (sec + 1) * 16000
                seg = pcm_i16[s0:s1]
                wave_f32 = np.zeros(16000, dtype=np.float32)
                if len(seg) > 0:
                    wave_f32[: len(seg)] = seg.astype(np.float32) / 32768.0

            hook.latest = None
            pref = duplex.streaming_prefill(audio_waveform=wave_f32, frame_list=[img], max_slice_nums=1)
            if not pref.get("success", False):
                raise RuntimeError(f"streaming_prefill failed on {rid} sec={sec}: {pref}")

            conf_6 = _extract_conf_6d(getattr(duplex, "pending_logits", None), listen_id, speak_id)
            h_vec = hook.latest
            if h_vec is None:
                raise RuntimeError(f"Hidden hook missed forward pass on {rid} sec={sec}")

            # Advance KV-cache cleanly in forced-listen mode without speaking
            duplex.streaming_generate(
                prompt_wav_path=str(ref_audio_path),
                max_new_speak_tokens_per_chunk=4,
                decode_mode="greedy",
            )

            diff = ink.update(jpegs[f_idx], now_s=t_s)
            vad_busy = 1.0 if vad.is_floor_busy(t_s) else 0.0
            if vad_busy > 0.5:
                last_busy_t = t_s
            since_speech = min(10.0, max(0.0, t_s - last_busy_t)) if last_busy_t > 0 else 10.0
            phys_6 = np.asarray(
                [
                    float(diff.step_ink_ratio),
                    float(diff.cum_ink_ratio),
                    float(diff.step_active_patch_frac),
                    min(1.0, float(diff.settled_duration_s) / 10.0),
                    vad_busy,
                    since_speech / 10.0,
                ],
                dtype=np.float32,
            )

            hiddens.append(h_vec)
            confs.append(conf_6)
            phys_list.append(phys_6)
            t_list.append(t_s)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        hidden_f16=np.stack(hiddens, axis=0),
        conf_stats=np.stack(confs, axis=0),
        phys_feats=np.stack(phys_list, axis=0),
        media_t_s=np.asarray(t_list, dtype=np.float32),
    )
    os.replace(tmp_npz, out_npz)
    return {"recording_id": rid, "T": len(t_list), "hidden_dim": int(hiddens[0].shape[0])}


def main() -> None:
    p = argparse.ArgumentParser(description="One-pass causal hidden-state extractor for SEIC-Gate.")
    p.add_argument("--preset", choices=["minicpm", "sage"], default="minicpm")
    p.add_argument("--manifest", type=Path, default=Path("manifests_v278/eval_inputs_verified278.jsonl"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache/minicpm_prepared"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    preset_cfg = SYSTEM_PRESETS[args.preset]
    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.ids:
        want = set(args.ids)
        rows = [r for r in rows if r["recording_id"] in want]
    rows.sort(key=lambda r: r["recording_id"])
    if args.num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]

    if args.dry_run:
        ckpt_ok = Path(preset_cfg["ckpt"]).exists()
        ref_ok = Path(preset_cfg["ref_audio"]).exists()
        prep_ok = sum(1 for r in rows if (args.cache_dir / r["recording_id"] / "meta.json").exists())
        status = "PASS" if (ckpt_ok and ref_ok and len(rows) > 0 and prep_ok == len(rows)) else "FAIL"
        print(
            json.dumps(
                {
                    "preflight_status": status,
                    "preset": args.preset,
                    "ckpt_present": ckpt_ok,
                    "ref_audio_present": ref_ok,
                    "target_clips": len(rows),
                    "prepared_clips_present": prep_ok,
                    "est_vram_gb": 21.0,
                    "est_wall_min_4gpu": 6.0,
                },
                indent=2,
            )
        )
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for r in rows:
        out_f = args.out_dir / f"{r['recording_id']}.npz"
        if args.resume and out_f.exists() and out_f.stat().st_size > 128:
            continue
        pending.append(r)

    print(f"[SEIC-Gate-Extract:{args.preset}] target={len(rows)}, done={len(rows)-len(pending)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    duplex, ref_audio_loaded, seed_loaded, _gen_opts = load_model(args.preset)
    hook = FinalNormHiddenHook(duplex)
    try:
        for idx, item in enumerate(pending, 1):
            t0 = time.monotonic()
            info = extract_one_episode(
                duplex,
                hook,
                item,
                args.cache_dir,
                Path(ref_audio_loaded),
                args.out_dir / f"{item['recording_id']}.npz",
                int(seed_loaded),
            )
            print(
                f"[extract {idx}/{len(pending)}] {info['recording_id']}: T={info['T']}, H={info['hidden_dim']}, wall={time.monotonic()-t0:.1f}s",
                flush=True,
            )
    finally:
        hook.close()


if __name__ == "__main__":
    main()
