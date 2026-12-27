"""Standardized full-telemetry extraction helpers for OmniTutor open-weights evaluation.

Contract for every OmniTutor open-weights evaluation run (per recording_id directory):
  - result.json         : standardized episode outcome, utterances, and latency/hardware telemetry
  - utterances.json     : emitted speech/text turns with audio_wav, duration, RMS, compute_latency_ms
  - speech_turn_XX.wav  : raw synthesized or native audio waveforms
  - events.jsonl        : per-step / per-call full trace recording:
                          * raw_output (unmodified decoded text / token string)
                          * parsed text / JSON payload
                          * latency breakdown (prefill_ms, llm_ms, tts_ms, total_ms)
                          * logits (decision-token logits, probabilities, log-odds, top-k tokens)
"""
from __future__ import annotations


import math
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import torch

TELEMETRY_SCHEMA_VERSION = "omnitutor.telemetry.v1"


def _single_token_ids(tokenizer: Any, candidates: Sequence[str]) -> List[int]:
    ids: List[int] = []
    for word in candidates:
        toks = tokenizer.encode(word, add_special_tokens=False)
        if len(toks) == 1 and toks[0] not in ids:
            ids.append(int(toks[0]))
    return ids


def top_k_from_logits(
    logits_1d: "torch.Tensor",
    tokenizer: Any,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Return top-k token IDs, decoded strings, raw logits, and softmax probabilities."""
    import torch

    vals, idxs = torch.topk(logits_1d, k=min(top_k, int(logits_1d.shape[-1])))
    log_probs = torch.log_softmax(logits_1d, dim=-1)
    out: List[Dict[str, Any]] = []
    for val, idx in zip(vals.tolist(), idxs.tolist()):
        tok_id = int(idx)
        out.append(
            {
                "id": tok_id,
                "tok": tokenizer.decode([tok_id]),
                "logit": round(float(val), 5),
                "prob": round(float(math.exp(log_probs[tok_id].item())), 6),
            }
        )
    return out


def extract_duplex_step_logits(
    pending_logits: Optional["torch.Tensor"],
    *,
    listen_token_id: int,
    speak_token_id: int,
    tokenizer: Any,
    tts_bos_token_id: Optional[int] = None,
    was_idle: Optional[bool] = None,
    top_k: int = 5,
) -> Optional[Dict[str, Any]]:
    """Extract standardized per-chunk decision logits for native full-duplex models."""
    if pending_logits is None:
        return None
    import torch
    logits_1d = pending_logits.detach().float().reshape(-1, pending_logits.shape[-1])[-1]
    l_listen = float(logits_1d[listen_token_id].item())
    l_speak = float(logits_1d[speak_token_id].item())
    l_tts_bos = (
        float(logits_1d[tts_bos_token_id].item())
        if (tts_bos_token_id is not None and tts_bos_token_id >= 0)
        else None
    )
    delta_sl = l_speak - l_listen
    log_probs = torch.log_softmax(logits_1d, dim=-1)
    p_listen = math.exp(float(log_probs[listen_token_id].item()))
    p_speak = math.exp(float(log_probs[speak_token_id].item()))
    p_non_listen = max(0.0, min(1.0, 1.0 - p_listen))
    log_odds_non_listen = math.log(max(p_non_listen, 1e-12) / max(p_listen, 1e-12))

    top1_id = int(torch.argmax(logits_1d).item())
    return {
        "was_idle": was_idle,
        "logit_listen": round(l_listen, 5),
        "logit_speak": round(l_speak, 5),
        "logit_tts_bos": round(l_tts_bos, 5) if l_tts_bos is not None else None,
        "delta_speak_listen": round(delta_sl, 5),
        "p_listen": round(p_listen, 6),
        "p_speak": round(p_speak, 6),
        "p_non_listen": round(p_non_listen, 6),
        "log_odds_non_listen": round(log_odds_non_listen, 5),
        "top1_id": top1_id,
        "top1_is_listen": top1_id == listen_token_id,
        "top1_is_speak": top1_id == speak_token_id,
        "top_k": top_k_from_logits(logits_1d, tokenizer, top_k=top_k),
    }


def extract_generate_token_telemetry(
    gen_output: Any,
    *,
    prompt_len: int,
    tokenizer: Any,
    decision_markers: Iterable[str] = (
        '"has_confirmed_error":',
        '"crossed_out_or_erased":',
        '"addressed_to_ai":',
        '"addressed_to_tutor":',
        '"reading_error_detected":',
    ),
    top_k: int = 5,
) -> Dict[str, Any]:
    """Extract raw output, sequence logprobs, and exact boolean decision logits at zero extra forward cost.

    Requires `model.generate(..., return_dict_in_generate=True, output_scores=True)`.
    """
    import torch

    sequences = gen_output.sequences
    scores: Tuple["torch.Tensor", ...] = tuple(gen_output.scores or ())
    new_ids = sequences[0, prompt_len:].tolist()
    raw_output = tokenizer.decode(new_ids, skip_special_tokens=True)

    token_logprobs: List[float] = []
    decoded_steps: List[str] = []
    for step_idx, tok_id in enumerate(new_ids):
        decoded_steps.append(tokenizer.decode([tok_id], skip_special_tokens=False))
        if step_idx < len(scores):
            lp = torch.log_softmax(scores[step_idx][0].float(), dim=-1)
            token_logprobs.append(float(lp[tok_id].item()))

    true_ids = _single_token_ids(tokenizer, ("true", " true", "True", " True"))
    false_ids = _single_token_ids(tokenizer, ("false", " false", "False", " False"))

    # Map cumulative decoded prefix to locate exact decision token positions
    decision_logits: Dict[str, Any] = {}
    if scores and true_ids and false_ids:
        cum = ""
        step_char_ends: List[int] = []
        for piece in decoded_steps:
            cum += piece
            step_char_ends.append(len(cum))

        for marker in decision_markers:
            pos = cum.find(marker)
            if pos == -1:
                continue
            target_char = pos + len(marker)
            # Find the first generated token starting at or after marker end (skipping whitespace-only tokens)
            step_idx = None
            for idx, end_c in enumerate(step_char_ends):
                start_c = step_char_ends[idx - 1] if idx > 0 else 0
                if end_c > target_char:
                    tok_piece = decoded_steps[idx].strip()
                    if tok_piece:
                        step_idx = idx
                        break
                    # If this token is pure whitespace, advance to next token
                    target_char = end_c
            if step_idx is not None and step_idx < len(scores):
                logits_1d = scores[step_idx][0].float()
                lse_true = float(torch.logsumexp(logits_1d[true_ids], dim=0).item())
                lse_false = float(torch.logsumexp(logits_1d[false_ids], dim=0).item())
                margin = lse_true - lse_false
                prob_true = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, margin))))
                key_name = marker.strip('":')
                decision_logits[key_name] = {
                    "step_idx": int(step_idx),
                    "emitted_token": decoded_steps[step_idx],
                    "logit_true_lse": round(lse_true, 5),
                    "logit_false_lse": round(lse_false, 5),
                    "margin_true_minus_false": round(margin, 5),
                    "prob_true": round(prob_true, 6),
                    "top_k": top_k_from_logits(logits_1d, tokenizer, top_k=top_k),
                }

    # Extract 3-way categorical probabilities for "persistence_status": (persists | corrected | uncertain)
    if scores:
        cum = ""
        step_char_ends = []
        for piece in decoded_steps:
            cum += piece
            step_char_ends.append(len(cum))
        pmarker = '"persistence_status":'
        ppos = cum.find(pmarker)
        if ppos != -1:
            target_c = ppos + len(pmarker)
            p_step = None
            for idx, end_c in enumerate(step_char_ends):
                if end_c > target_c:
                    tok_clean = decoded_steps[idx].strip().strip('"')
                    if tok_clean:
                        p_step = idx
                        break
                    target_c = end_c
            if p_step is not None and p_step < len(scores):
                logits_1d = scores[p_step][0].float()
                pers_ids = _single_token_ids(tokenizer, ("pers", "persists", '"pers', " pers", " persists"))
                corr_ids = _single_token_ids(tokenizer, ("corr", "corrected", '"corr', " corr", " corrected"))
                unc_ids = _single_token_ids(tokenizer, ("unc", "uncertain", '"unc', " unc", " uncertain"))
                for lbl, bucket in (("persists", pers_ids), ("corrected", corr_ids), ("uncertain", unc_ids)):
                    if not bucket:
                        enc = tokenizer.encode(lbl, add_special_tokens=False)
                        if enc:
                            bucket.append(int(enc[0]))
                if pers_ids and corr_ids and unc_ids:
                    l_p = float(torch.logsumexp(logits_1d[pers_ids], dim=0).item())
                    l_c = float(torch.logsumexp(logits_1d[corr_ids], dim=0).item())
                    l_u = float(torch.logsumexp(logits_1d[unc_ids], dim=0).item())
                    m = max(l_p, l_c, l_u)
                    ep, ec, eu = math.exp(l_p - m), math.exp(l_c - m), math.exp(l_u - m)
                    z = ep + ec + eu
                    decision_logits["persistence_status"] = {
                        "step_idx": int(p_step),
                        "emitted_token": decoded_steps[p_step],
                        "prob_persists": round(ep / z, 6),
                        "prob_corrected": round(ec / z, 6),
                        "prob_uncertain": round(eu / z, 6),
                        "log_odds_persists": round(l_p - max(l_c, l_u), 5),
                        "top_k": top_k_from_logits(logits_1d, tokenizer, top_k=top_k),
                    }

    return {
        "schema_version": TELEMETRY_SCHEMA_VERSION,
        "raw_output": raw_output,
        "n_output_tokens": len(new_ids),
        "mean_token_logprob": (
            round(sum(token_logprobs) / len(token_logprobs), 5) if token_logprobs else None
        ),
        "min_token_logprob": round(min(token_logprobs), 5) if token_logprobs else None,
        "decision_logits": decision_logits,
    }
