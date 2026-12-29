"""Minimal runnable demo for Apostador Infinito."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from apostador_infinito import (
    InfiniteBettorEngine,
    ReaderProfile,
    fallback_narrator,
    parse_evidence_json,
)


def main() -> None:
    raw = (ROOT / "examples" / "sample_evidence.json").read_text(encoding="utf-8")
    evidences = parse_evidence_json(raw)

    box = InfiniteBettorEngine(
        hypothesis="Meta operacional batida no trimestre",
        base_prior=0.50,
        reader=ReaderProfile(name="Otimista", prior_tilt=0.35, confirmation_bias=0.30),
    )
    for ev in evidences:
        box.add_evidence(ev)

    print(box.context_line())
    print("\nLinha narrativa:")
    print(fallback_narrator(box))
    print("\nAbrindo a caixa (resultado = True):")
    print(box.petrify(outcome=True))


if __name__ == "__main__":
    main()
