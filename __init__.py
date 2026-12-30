"""Apostador Infinito: probabilistic engine with convergent echo deduplication and bias discounting."""

from .engine import InfiniteBettorEngine, compute_echo_weight, log_odds_to_prob, prob_to_log_odds
from .llm_parser import (
    build_extraction_prompt,
    build_narrative_prompt,
    call_openai_compatible_llm,
    fallback_narrator,
    parse_evidence_json,
)
from .models import Evidence, PetrificationResult, ReaderProfile, StepLog
from .simulator import SimulationSummary, run_benchmark, summary_to_json

__all__ = [
    "Evidence",
    "InfiniteBettorEngine",
    "PetrificationResult",
    "ReaderProfile",
    "SimulationSummary",
    "StepLog",
    "build_extraction_prompt",
    "build_narrative_prompt",
    "call_openai_compatible_llm",
    "compute_echo_weight",
    "fallback_narrator",
    "log_odds_to_prob",
    "parse_evidence_json",
    "prob_to_log_odds",
    "run_benchmark",
    "summary_to_json",
]
