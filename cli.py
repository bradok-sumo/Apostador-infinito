"""CLI entry point for Apostador Infinito."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apostador_infinito import (
    Evidence,
    InfiniteBettorEngine,
    ReaderProfile,
    fallback_narrator,
    parse_evidence_json,
    run_benchmark,
    summary_to_json,
)


def cmd_demo(_args: argparse.Namespace) -> None:
    reader = ReaderProfile(name="Otimista", prior_tilt=0.40, confirmation_bias=0.35)
    box = InfiniteBettorEngine(
        hypothesis="Evento X acontece hoje",
        base_prior=0.50,
        reader=reader,
    )

    sample = [
        Evidence(
            description="Relatório oficial positivo",
            source="Fonte_Primaria",
            cluster_id="relatorio_01",
            p_e_given_true=0.75,
            p_e_given_false=0.30,
            source_reliability=0.90,
            author_bias=0.0,
        ),
        Evidence(
            description="Blog repetindo o mesmo relatório",
            source="Blog_Eco",
            cluster_id="relatorio_01",
            p_e_given_true=0.75,
            p_e_given_false=0.30,
            source_reliability=0.50,
            author_bias=0.80,
        ),
        Evidence(
            description="Portal replicando o mesmo release",
            source="Portal_C",
            cluster_id="relatorio_01",
            p_e_given_true=0.74,
            p_e_given_false=0.31,
            source_reliability=0.45,
            author_bias=0.60,
        ),
        Evidence(
            description="Indicador contrário independente",
            source="Analista_B",
            cluster_id="ind_02",
            p_e_given_true=0.25,
            p_e_given_false=0.65,
            source_reliability=0.75,
            author_bias=-0.20,
        ),
    ]

    for ev in sample:
        box.add_evidence(ev)

    result = box.petrify(outcome=True)
    print(box.context_line())
    print("\nResumo narrativo:")
    print(fallback_narrator(box))
    print("\nMétricas finais:")
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


def cmd_simulate(args: argparse.Namespace) -> None:
    summary = run_benchmark(num_boxes=args.boxes, seed=args.seed, bins=args.bins)
    print(summary_to_json(summary))
    if args.output:
        Path(args.output).write_text(summary_to_json(summary), encoding="utf-8")
        print(f"\nBenchmark salvo em: {args.output}")


def cmd_run(args: argparse.Namespace) -> None:
    raw = Path(args.file).read_text(encoding="utf-8")
    evidences = parse_evidence_json(raw)
    reader = ReaderProfile(
        name=args.reader_name,
        prior_tilt=args.prior_tilt,
        confirmation_bias=args.confirmation_bias,
    )
    box = InfiniteBettorEngine(
        hypothesis=args.hypothesis,
        base_prior=args.prior,
        reader=reader,
    )
    for ev in evidences:
        box.add_evidence(ev)
    if args.outcome is not None:
        box.petrify(outcome=(args.outcome == 1))
    print(box.context_line())
    print("\nResumo narrativo:")
    print(fallback_narrator(box))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apostador-infinito",
        description="Motor probabilístico Bayesiano com deduplicação de eco e ajuste de viés.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Roda uma demonstração completa da caixa.")
    p_demo.set_defaults(func=cmd_demo)

    p_sim = sub.add_parser("simulate", help="Roda benchmark sintético com N caixas.")
    p_sim.add_argument("--boxes", type=int, default=1000, help="Número de caixas simuladas.")
    p_sim.add_argument("--seed", type=int, default=42, help="Semente aleatória.")
    p_sim.add_argument("--bins", type=int, default=10, help="Número de faixas de calibração.")
    p_sim.add_argument("--output", type=str, default=None, help="Arquivo JSON opcional de saída.")
    p_sim.set_defaults(func=cmd_simulate)

    p_run = sub.add_parser("run", help="Carrega evidências de um arquivo JSON.")
    p_run.add_argument("--file", type=str, required=True, help="Caminho para o JSON de evidências.")
    p_run.add_argument("--hypothesis", type=str, default="Hipótese em avaliação")
    p_run.add_argument("--prior", type=float, default=0.5)
    p_run.add_argument("--reader-name", type=str, default="Neutro")
    p_run.add_argument("--prior-tilt", type=float, default=0.0)
    p_run.add_argument("--confirmation-bias", type=float, default=0.0)
    p_run.add_argument("--outcome", type=int, choices=[0, 1], default=None)
    p_run.set_defaults(func=cmd_run)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
