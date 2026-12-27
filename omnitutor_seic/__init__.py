"""OmniTutor-SEIC: Decoupled Conformal Control for Always-On Omnimodal Tutoring."""
from .seic_causal_vad import CausalVADStream, PCM_RATE, run_strict_causal_vad
from .seic_conformal import (
    RESTRAINT_TYPES,
    calibrate_conformal_threshold,
    compute_episode_forbidden_peak,
    evaluate_conformal_resampling,
    evaluate_episode_under_threshold,
    get_forbidden_end_s,
)
from .seic_core import (
    ErrorHypothesisTracker,
    SparseInkTracker,
    SpeculativeDraft,
    SpeculativeDraftBuffer,
    StrokeDiffROI,
    content_similarity,
)
from .seic_pipeline import extract_persistence_score, run_seic_episode, write_wav_pcm16
from .telemetry import TELEMETRY_SCHEMA_VERSION, extract_generate_token_telemetry
