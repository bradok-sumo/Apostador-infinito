"""Synthetic Monte Carlo benchmark comparing naive vs. bias/echo-aware Bayesian updating."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Dict, List

from .engine import InfiniteBettorEngine
from .models import Evidence, ReaderProfile


@dataclass(frozen=True)
class SimulationSummary:
    num_boxes: int
    seed: int
    naive_mean_brier: float
    smart_mean_brier: float
    reader_mean_brier: float
    brier_improvement_pct: float
    calibration_buckets: List[Dict[str, float]]


def _generate_synthetic_evidence(rng: random.Random, true_outcome: bool) -> List[Evidence]:
    """Generate a mix of reliable signals, biased opinions, and repeated echoes."""
    evidences: List[Evidence] = []
    num_clusters = rng.randint(3, 6)

    for c_idx in range(num_clusters):
        cluster_id = f"cluster_{c_idx}"
        reliability = rng.uniform(0.45, 0.95)
        # True likelihood signal skewed mildly toward actual outcome
        signal_strength = rng.uniform(0.55, 0.80)
        p_t = signal_strength if true_outcome else (1.0 - signal_strength)
        # Add realistic noise
        if rng.random() < 0.28:
            p_t = 1.0 - p_t
        p_f = 1.0 - p_t

        evidences.append(
            Evidence(
                description=f"Sinal primário #{c_idx + 1}",
                source=f"Fonte_{c_idx + 1}",
                cluster_id=cluster_id,
                p_e_given_true=round(p_t, 4),
                p_e_given_false=round(p_f, 4),
                source_reliability=round(reliability, 4),
                author_bias=round(rng.uniform(-0.35, 0.35), 4),
            )
        )

        # Simulate echo chamber repeats of the same primary signal
        echoes = rng.randint(0, 3)
        for e_idx in range(echoes):
            evidences.append(
                Evidence(
                    description=f"Repercussão #{e_idx + 1} do sinal {c_idx + 1}",
                    source=f"Eco_{c_idx + 1}_{e_idx + 1}",
                    cluster_id=cluster_id,
                    p_e_given_true=round(min(max(p_t * rng.uniform(0.9, 1.1), 0.05), 0.95), 4),
                    p_e_given_false=round(min(max(p_f * rng.uniform(0.9, 1.1), 0.05), 0.95), 4),
                    source_reliability=round(rng.uniform(0.30, 0.65), 4),
                    author_bias=round(rng.uniform(-0.85, 0.85), 4),
                )
            )
    rng.shuffle(evidences)
    return evidences


def run_benchmark(num_boxes: int = 1000, seed: int = 42, bins: int = 10) -> SimulationSummary:
    """Run synthetic boxes comparing naive updates against echo-dedup + bias-discounted updates."""
    rng = random.Random(seed)
    naive_briers: List[float] = []
    smart_briers: List[float] = []
    reader_briers: List[float] = []
    bucket_preds: List[List[float]] = [[] for _ in range(bins)]
    bucket_outcomes: List[List[float]] = [[] for _ in range(bins)]

    reader = ReaderProfile(name="Perfil_Tendencioso", prior_tilt=0.45, confirmation_bias=0.40)

    for i in range(num_boxes):
        prior = rng.uniform(0.2, 0.8)
        true_outcome = rng.random() < prior
        evs = _generate_synthetic_evidence(rng, true_outcome)

        naive = InfiniteBettorEngine(
            hypothesis=f"Caixa #{i + 1}",
            base_prior=prior,
            use_echo_dedup=False,
            use_bias_discount=False,
        )
        smart = InfiniteBettorEngine(
            hypothesis=f"Caixa #{i + 1}",
            base_prior=prior,
            reader=reader,
            use_echo_dedup=True,
            use_bias_discount=True,
        )
        for ev in evs:
            naive.add_evidence(ev)
            smart.add_evidence(ev)

        r_naive = naive.petrify(true_outcome)
        r_smart = smart.petrify(true_outcome)

        naive_briers.append(r_naive.brier_base)
        smart_briers.append(r_smart.brier_base)
        reader_briers.append(r_smart.brier_reader)

        idx = min(int(r_smart.final_prob_base * bins), bins - 1)
        bucket_preds[idx].append(r_smart.final_prob_base)
        bucket_outcomes[idx].append(1.0 if true_outcome else 0.0)

    naive_mean = sum(naive_briers) / num_boxes
    smart_mean = sum(smart_briers) / num_boxes
    reader_mean = sum(reader_briers) / num_boxes
    improvement = ((naive_mean - smart_mean) / naive_mean) * 100.0 if naive_mean > 0 else 0.0

    calibration_buckets: List[Dict[str, float]] = []
    for b_idx in range(bins):
        if bucket_preds[b_idx]:
            calibration_buckets.append(
                {
                    "bin_low": round(b_idx / bins, 2),
                    "bin_high": round((b_idx + 1) / bins, 2),
                    "count": len(bucket_preds[b_idx]),
                    "mean_predicted": round(sum(bucket_preds[b_idx]) / len(bucket_preds[b_idx]), 4),
                    "mean_observed": round(sum(bucket_outcomes[b_idx]) / len(bucket_outcomes[b_idx]), 4),
                }
            )

    return SimulationSummary(
        num_boxes=num_boxes,
        seed=seed,
        naive_mean_brier=round(naive_mean, 4),
        smart_mean_brier=round(smart_mean, 4),
        reader_mean_brier=round(reader_mean, 4),
        brier_improvement_pct=round(improvement, 2),
        calibration_buckets=calibration_buckets,
    )


def summary_to_json(summary: SimulationSummary) -> str:
    return json.dumps(
        {
            "num_boxes": summary.num_boxes,
            "seed": summary.seed,
            "naive_mean_brier": summary.naive_mean_brier,
            "smart_mean_brier": summary.smart_mean_brier,
            "reader_mean_brier": summary.reader_mean_brier,
            "brier_improvement_pct": summary.brier_improvement_pct,
            "calibration_buckets": summary.calibration_buckets,
        },
        ensure_ascii=False,
        indent=2,
    )
