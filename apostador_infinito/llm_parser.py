"""LLM integration helpers: strict JSON schema extraction, validation, and narrative fallback."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import List, Optional

from .engine import InfiniteBettorEngine
from .models import Evidence


EVIDENCE_SCHEMA_EXAMPLE = {
    "description": "Resumo curto e objetivo do sinal binário.",
    "source": "Nome_da_Fonte",
    "cluster_id": "identificador_origem_comum",
    "p_e_given_true": 0.75,
    "p_e_given_false": 0.30,
    "source_reliability": 0.85,
    "author_bias": 0.0,
}


def build_extraction_prompt(hypothesis: str, raw_text: str) -> str:
    """Build a prompt instructing an LLM to convert unstructured text into Evidence JSON."""
    return (
        "Você é um extrator estruturado de evidências probabilísticas.\n"
        f"Hipótese binária: {hypothesis}\n\n"
        "Converta o texto abaixo em um array JSON de evidências. "
        "Não calcule a probabilidade final — apenas estruture os sinais.\n"
        "Cada item deve seguir exatamente este formato:\n"
        f"{json.dumps(EVIDENCE_SCHEMA_EXAMPLE, ensure_ascii=False, indent=2)}\n\n"
        "Regras:\n"
        "- p_e_given_true e p_e_given_false entre 0.01 e 0.99.\n"
        "- source_reliability entre 0.0 e 1.0.\n"
        "- author_bias entre -1.0 (contra a hipótese) e 1.0 (a favor).\n"
        "- Use o mesmo cluster_id quando relatos repetirem a mesma fonte primária.\n"
        "- Retorne apenas JSON válido.\n\n"
        f"Texto:\n{raw_text}"
    )


def parse_evidence_json(payload: str) -> List[Evidence]:
    """Parse and validate a JSON string containing one or more Evidence objects."""
    cleaned = payload.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    data = json.loads(cleaned)
    if isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Payload JSON deve ser um objeto ou lista de objetos.")

    evidences: List[Evidence] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Item #{idx} não é um objeto JSON.")
        ev = Evidence(
            description=str(item["description"]),
            source=str(item["source"]),
            cluster_id=str(item["cluster_id"]),
            p_e_given_true=float(item["p_e_given_true"]),
            p_e_given_false=float(item["p_e_given_false"]),
            source_reliability=float(item.get("source_reliability", 0.8)),
            author_bias=float(item.get("author_bias", 0.0)),
        )
        ev.validate()
        evidences.append(ev)
    return evidences


def build_narrative_prompt(engine: InfiniteBettorEngine) -> str:
    """Build a prompt for an LLM to narrate the deterministic calculation trace."""
    return (
        "Explique em português claro e conciso como o motor chegou às probabilidades abaixo. "
        "Não invente números novos — use exclusivamente o log fornecido.\n\n"
        f"{engine.context_line()}"
    )


def fallback_narrator(engine: InfiniteBettorEngine) -> str:
    """Deterministic Portuguese summary when no external LLM API is configured."""
    if not engine.history:
        return (
            f"A caixa '{engine.hypothesis}' ainda não recebeu evidências; "
            f"a probabilidade permanece no prior base ({engine.base_prior:.2%})."
        )

    strongest = max(engine.history, key=lambda s: abs(s.effective_lr - 1.0))
    echoes = sum(1 for s in engine.history if s.echo_count > 1)
    diff = engine.current_prob_reader - engine.current_prob_base

    summary = (
        f"Partindo de {engine.base_prior:.2%}, o motor processou {len(engine.history)} "
        f"sinais ({echoes} detectados como eco de origem já vista). "
        f"O fator de maior impacto efetivo foi '{strongest.description}' "
        f"({strongest.source}, LR efetivo {strongest.effective_lr:.3f}). "
        f"A probabilidade base terminou em {engine.current_prob_base:.2%}, "
        f"enquanto a leitura ajustada para {engine.reader.name} ficou em "
        f"{engine.current_prob_reader:.2%} ({diff:+.2%} de diferença)."
    )
    if engine.petrified and engine.outcome is not None:
        summary += f" Com a caixa aberta, o resultado real foi {int(engine.outcome)}."
    return summary


def call_openai_compatible_llm(
    prompt: str,
    model: str = "gpt-4o-mini",
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: int = 30,
) -> str:
    """Optional zero-dependency client for any OpenAI-compatible chat completions endpoint."""
    url = api_url or os.environ.get("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
    key = api_key or os.environ.get("LLM_API_KEY", "")
    if not key:
        raise RuntimeError("Defina LLM_API_KEY no ambiente para chamar a API externa.")

    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload["choices"][0]["message"]["content"]
