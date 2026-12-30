"""Deterministic log-odds Bayesian engine with convergent echo deduplication and bias discounting."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import Evidence, PetrificationResult, ReaderProfile, StepLog

EPSILON = 1e-6


def clamp_prob(p: float) -> float:
    return min(max(p, EPSILON), 1.0 - EPSILON)


def prob_to_log_odds(p: float) -> float:
    p = clamp_prob(p)
    return math.log(p / (1.0 - p))


def log_odds_to_prob(log_odds: float) -> float:
    if log_odds >= 0:
        z = math.exp(-log_odds)
        return 1.0 / (1.0 + z)
    z = math.exp(log_odds)
    return z / (1.0 + z)


def compute_echo_weight(
    hits: int,
    echo_mode: str = "cap",
    max_echoes: int = 2,
    decay_base: float = 0.25,
) -> float:
    """
    Compute the weight of the n-th occurrence (1-indexed) of the same origin cluster.

    Supported convergent strategies:
      - "cap" (default): 1.0 on hit 1, decay_base on hit 2 (if max_echoes >= 2), 0.0 after max_echoes.
      - "geometric": decay_base ** (hits - 1), strictly bounded by 1 / (1 - decay_base).
      - "inverse_square": 1 / (hits ** 2), strictly bounded by pi^2 / 6 (~1.6449).
      - "none": always 1.0 (disables echo deduplication).
    """
    if hits < 1:
        raise ValueError("hits deve ser >= 1.")
    if echo_mode == "none":
        return 1.0
    if echo_mode == "cap":
        if hits == 1:
            return 1.0
        if hits <= max_echoes:
            return decay_base ** (hits - 1)
        return 0.0
    if echo_mode == "geometric":
        if not (0.0 <= decay_base < 1.0):
            raise ValueError("decay_base deve estar em [0, 1) para echo_mode='geometric'.")
        return decay_base ** (hits - 1)
    if echo_mode == "inverse_square":
        return 1.0 / (hits * hits)
    raise ValueError(f"echo_mode inválido: {echo_mode!r}")


@dataclass
class InfiniteBettorEngine:
    """
    Core probabilistic engine for Apostador Infinito.

    Tracks two parallel probability streams inside the "box":
      - base: objective Bayesian update with source reliability, author bias
        damping, and convergent origin-cluster echo deduplication.
      - reader: same evidence stream adjusted for the reader's prior tilt and
        confirmation bias factor.
    """

    hypothesis: str
    base_prior: float = 0.5
    reader: ReaderProfile = field(default_factory=lambda: ReaderProfile("Neutro"))
    use_echo_dedup: bool = True
    use_bias_discount: bool = True
    echo_mode: str = "cap"
    max_echoes: int = 2
    echo_decay_base: float = 0.25

    _cluster_hits: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _log_odds_base: float = field(init=False, repr=False)
    _log_odds_reader: float = field(init=False, repr=False)
    history: List[StepLog] = field(default_factory=list, init=False)
    petrified: bool = field(default=False, init=False)
    outcome: Optional[bool] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.base_prior < 1.0):
            raise ValueError("base_prior deve estar estritamente entre 0 e 1.")
        if self.max_echoes < 1:
            raise ValueError("max_echoes deve ser >= 1.")
        self.reader.validate()
        self._log_odds_base = prob_to_log_odds(self.base_prior)
        self._log_odds_reader = self._log_odds_base + self.reader.prior_tilt

    @property
    def current_prob_base(self) -> float:
        return log_odds_to_prob(self._log_odds_base)

    @property
    def current_prob_reader(self) -> float:
        return log_odds_to_prob(self._log_odds_reader)

    def add_evidence(self, ev: Evidence) -> StepLog:
        """Ingest one piece of evidence and update both probability tracks."""
        if self.petrified:
            raise RuntimeError("A caixa já foi aberta e petrificada.")
        ev.validate()

        hits = self._cluster_hits.get(ev.cluster_id, 0) + 1
        self._cluster_hits[ev.cluster_id] = hits
        mode = self.echo_mode if self.use_echo_dedup else "none"
        echo_weight = compute_echo_weight(
            hits=hits,
            echo_mode=mode,
            max_echoes=self.max_echoes,
            decay_base=self.echo_decay_base,
        )

        p_t = clamp_prob(ev.p_e_given_true)
        p_f = clamp_prob(ev.p_e_given_false)
        raw_lr = p_t / p_f
        raw_log_lr = math.log(raw_lr)

        if self.use_bias_discount:
            bias_aligned = (raw_log_lr * ev.author_bias) > 0.0
            bias_penalty = 1.0 - (0.5 * abs(ev.author_bias)) if bias_aligned else 1.0
            reliability = ev.source_reliability
        else:
            bias_penalty = 1.0
            reliability = 1.0

        effective_log_lr = raw_log_lr * reliability * bias_penalty * echo_weight
        self._log_odds_base += effective_log_lr

        # Reader-adjusted stream: amplifies aligned evidence and slightly dampens contrary evidence
        reader_agrees = (effective_log_lr * self._log_odds_reader) > 0.0
        if self.reader.confirmation_bias > 0.0:
            reader_mult = (
                1.0 + self.reader.confirmation_bias
                if reader_agrees
                else 1.0 - (0.3 * self.reader.confirmation_bias)
            )
        else:
            reader_mult = 1.0

        self._log_odds_reader += effective_log_lr * reader_mult

        step = StepLog(
            step=len(self.history) + 1,
            source=ev.source,
            cluster_id=ev.cluster_id,
            description=ev.description,
            echo_count=hits,
            echo_weight=round(echo_weight, 4),
            bias_penalty=round(bias_penalty, 4),
            raw_lr=round(raw_lr, 4),
            effective_lr=round(math.exp(effective_log_lr), 4),
            prob_base=round(self.current_prob_base, 4),
            prob_reader=round(self.current_prob_reader, 4),
        )
        self.history.append(step)
        return step

    def petrify(self, outcome: bool, notes: Optional[str] = None) -> PetrificationResult:
        """Open the box, collapse the scenario to 0 or 1, and compute Brier scores."""
        if self.petrified:
            raise RuntimeError("A caixa já foi petrificada.")
        self.petrified = True
        self.outcome = bool(outcome)
        y = 1.0 if self.outcome else 0.0
        p_base = self.current_prob_base
        p_reader = self.current_prob_reader
        return PetrificationResult(
            hypothesis=self.hypothesis,
            outcome=self.outcome,
            final_prob_base=round(p_base, 4),
            final_prob_reader=round(p_reader, 4),
            brier_base=round((p_base - y) ** 2, 4),
            brier_reader=round((p_reader - y) ** 2, 4),
            total_steps=len(self.history),
            unique_clusters=len(self._cluster_hits),
            notes=notes,
        )

    def context_line(self) -> str:
        """Render the full audit trail explaining how the final probabilities were reached."""
        lines = [
            f"Caixa: {self.hypothesis}",
            (
                f"Prior base: {self.base_prior:.2%} | "
                f"Echo mode: {self.echo_mode if self.use_echo_dedup else 'none'} | "
                f"Leitor: {self.reader.name} "
                f"(tilt={self.reader.prior_tilt:+.2f}, viés={self.reader.confirmation_bias:.2f})"
            ),
            "-" * 72,
        ]
        for s in self.history:
            echo_tag = f" [eco #{s.echo_count}]" if s.echo_count > 1 else ""
            lines.append(
                f"#{s.step:02d} ({s.source}){echo_tag}: {s.description}\n"
                f"    LR bruto={s.raw_lr:.3f} -> efetivo={s.effective_lr:.3f} "
                f"(peso_eco={s.echo_weight:.2f}, penalidade_viés={s.bias_penalty:.2f}) | "
                f"Base: {s.prob_base:.2%} | Leitor: {s.prob_reader:.2%}"
            )
        lines.append("-" * 72)
        lines.append(
            f"Estado atual -> Base: {self.current_prob_base:.2%} | "
            f"Leitor: {self.current_prob_reader:.2%}"
        )
        if self.petrified and self.outcome is not None:
            y = 1.0 if self.outcome else 0.0
            lines.append(
                f"CAIXA ABERTA -> Resultado real: {int(self.outcome)} | "
                f"Brier base={(self.current_prob_base - y) ** 2:.4f} | "
                f"Brier leitor={(self.current_prob_reader - y) ** 2:.4f}"
            )
        return "\n".join(lines)
