"""Data models for the Apostador Infinito probabilistic engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Evidence:
    """Represents a single incoming piece of evidence for a binary hypothesis."""

    description: str
    source: str
    cluster_id: str
    p_e_given_true: float
    p_e_given_false: float
    source_reliability: float = 0.8
    author_bias: float = 0.0

    def validate(self) -> None:
        if not (0.0 <= self.p_e_given_true <= 1.0):
            raise ValueError("p_e_given_true deve estar entre 0 e 1.")
        if not (0.0 <= self.p_e_given_false <= 1.0):
            raise ValueError("p_e_given_false deve estar entre 0 e 1.")
        if not (0.0 <= self.source_reliability <= 1.0):
            raise ValueError("source_reliability deve estar entre 0 e 1.")
        if not (-1.0 <= self.author_bias <= 1.0):
            raise ValueError("author_bias deve estar entre -1 e 1.")


@dataclass(frozen=True)
class ReaderProfile:
    """Models the context and prior inclination of the person reading the output."""

    name: str
    prior_tilt: float = 0.0
    confirmation_bias: float = 0.0

    def validate(self) -> None:
        if not (0.0 <= self.confirmation_bias <= 1.0):
            raise ValueError("confirmation_bias deve estar entre 0 e 1.")


@dataclass(frozen=True)
class StepLog:
    """Audit record for a single Bayesian update step."""

    step: int
    source: str
    cluster_id: str
    description: str
    echo_count: int
    echo_weight: float
    bias_penalty: float
    raw_lr: float
    effective_lr: float
    prob_base: float
    prob_reader: float


@dataclass(frozen=True)
class PetrificationResult:
    """Final collapsed outcome and calibration metrics when the box opens."""

    hypothesis: str
    outcome: bool
    final_prob_base: float
    final_prob_reader: float
    brier_base: float
    brier_reader: float
    total_steps: int
    unique_clusters: int
    metadata: dict = field(default_factory=dict)
    notes: Optional[str] = None
