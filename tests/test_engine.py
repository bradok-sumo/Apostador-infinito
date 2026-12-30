"""Unit tests for Apostador Infinito."""

from __future__ import annotations

import unittest

from apostador_infinito import (
    Evidence,
    InfiniteBettorEngine,
    ReaderProfile,
    compute_echo_weight,
    fallback_narrator,
    parse_evidence_json,
    run_benchmark,
)


class TestInfiniteBettorEngine(unittest.TestCase):
    def test_echo_cap_zeros_after_max_echoes(self) -> None:
        ev = Evidence(
            description="Sinal repetido",
            source="Blog_Eco",
            cluster_id="mesma_origem",
            p_e_given_true=0.8,
            p_e_given_false=0.2,
            source_reliability=1.0,
            author_bias=0.0,
        )
        engine = InfiniteBettorEngine(
            "H", base_prior=0.5, echo_mode="cap", max_echoes=2, echo_decay_base=0.25, use_bias_discount=False
        )
        for _ in range(100):
            engine.add_evidence(ev)

        self.assertEqual(engine.history[0].echo_weight, 1.0)
        self.assertEqual(engine.history[1].echo_weight, 0.25)
        self.assertEqual(engine.history[2].echo_weight, 0.0)
        self.assertEqual(engine.history[99].echo_weight, 0.0)
        # Probability must stop moving after hit #2
        self.assertEqual(engine.history[1].prob_base, engine.history[99].prob_base)

    def test_echo_geometric_and_inverse_square_converge(self) -> None:
        geo_sum = sum(compute_echo_weight(k, echo_mode="geometric", decay_base=0.5) for k in range(1, 200))
        inv_sq_sum = sum(compute_echo_weight(k, echo_mode="inverse_square") for k in range(1, 200))
        self.assertLessEqual(geo_sum, 2.0)
        self.assertLess(inv_sq_sum, 1.65)

    def test_author_bias_damps_aligned_evidence(self) -> None:
        neutral = Evidence(
            description="Apoio",
            source="Neutro",
            cluster_id="c1",
            p_e_given_true=0.75,
            p_e_given_false=0.25,
            source_reliability=1.0,
            author_bias=0.0,
        )
        biased = Evidence(
            description="Apoio",
            source="Torcedor",
            cluster_id="c2",
            p_e_given_true=0.75,
            p_e_given_false=0.25,
            source_reliability=1.0,
            author_bias=1.0,
        )
        e1 = InfiniteBettorEngine("H")
        e2 = InfiniteBettorEngine("H")
        s1 = e1.add_evidence(neutral)
        s2 = e2.add_evidence(biased)
        self.assertLess(s2.effective_lr, s1.effective_lr)

    def test_reader_profile_diverges_from_base(self) -> None:
        reader = ReaderProfile(name="Otimista", prior_tilt=0.5, confirmation_bias=0.4)
        box = InfiniteBettorEngine("H", base_prior=0.5, reader=reader)
        box.add_evidence(
            Evidence("Sinal positivo", "S1", "c1", 0.7, 0.3, source_reliability=0.9, author_bias=0.0)
        )
        self.assertGreater(box.current_prob_reader, box.current_prob_base)

    def test_petrify_blocks_new_evidence_and_computes_brier(self) -> None:
        box = InfiniteBettorEngine("H", base_prior=0.5)
        box.add_evidence(Evidence("Sinal", "S1", "c1", 0.8, 0.2, 1.0, 0.0))
        res = box.petrify(outcome=True)
        self.assertAlmostEqual(res.brier_base, (res.final_prob_base - 1.0) ** 2, places=3)
        with self.assertRaises(RuntimeError):
            box.add_evidence(Evidence("Tarde", "S2", "c2", 0.6, 0.4))
        with self.assertRaises(RuntimeError):
            box.petrify(outcome=False)

    def test_parse_evidence_json_strips_fences(self) -> None:
        fenced = (
            "```json\n"
            '[{"description":"Teste","source":"S","cluster_id":"c","p_e_given_true":0.7,"p_e_given_false":0.3}]\n'
            "```"
        )
        items = parse_evidence_json(fenced)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].source, "S")

    def test_fallback_narrator_and_simulator(self) -> None:
        box = InfiniteBettorEngine("H")
        box.add_evidence(Evidence("Sinal", "S1", "c1", 0.7, 0.3))
        text = fallback_narrator(box)
        self.assertIn("Sinal", text)

        summary = run_benchmark(num_boxes=100, seed=7)
        self.assertEqual(summary.num_boxes, 100)
        self.assertTrue(len(summary.calibration_buckets) > 0)


if __name__ == "__main__":
    unittest.main()
