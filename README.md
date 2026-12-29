# Apostador Infinito

Motor probabilístico **Bayesiano em log-odds** com **deduplicação de eco**, **desconto de viés do autor**, **rastreamento paralelo do perfil do leitor** e **auditoria passo a passo ("linha de contexto")**.

A ideia nasceu de uma metáfora divertida: tratar um evento incerto como uma caixa cheia de ações binárias empilhadas. Enquanto a caixa está fechada, cada nova evidência atualiza as probabilidades; quando o evento acontece, a caixa abre e o resultado **petrifica** em `0` ou `1`, permitindo medir a calibração real com *Brier Score*.

> **Nota:** este projeto é um laboratório matemático *open-source* para simulação probabilística e explicabilidade. Não prevê o futuro nem garante resultados em apostas ou eventos reais.

## Arquitetura

```mermaid
flowchart LR
    A["Texto / Sinais externos"] --> B["llm_parser.py\nExtração JSON"]
    B --> C["engine.py\nMotor Bayesiano em log-odds"]
    C --> D["Base neutra\n(eco + viés + confiabilidade)"]
    C --> E["Perfil do leitor\n(prior_tilt + confirmation_bias)"]
    D --> F["petrify()\nBrier Score"]
    E --> F
    C --> G["context_line()\nLinha de contexto + Narrativa"]
```

## Estrutura do Repositório

```text
apostador-infinito/
├── apostador_infinito/
│   ├── __init__.py       # API pública do pacote
│   ├── models.py         # Evidence, ReaderProfile, StepLog, PetrificationResult
│   ├── engine.py         # Motor determinístico Bayesiano em log-odds
│   ├── llm_parser.py     # Prompts, validação JSON e narrador fallback
│   └── simulator.py      # Benchmark sintético com curvas de calibração
├── examples/
│   ├── demo.py           # Exemplo rápido em Python
│   └── sample_evidence.json
├── tests/
│   └── test_engine.py    # Testes unitários (unittest)
├── cli.py                # Interface de linha de comando
├── pyproject.toml        # Empacotamento Python (>=3.10, zero dependências)
├── LICENSE               # MIT
└── README.md
```

## Como Rodar Localmente

Zero dependências obrigatórias (apenas biblioteca padrão do Python 3.10+):

```bash
# Rodar demonstração completa
python3 cli.py demo

# Rodar benchmark sintético com 1.000 caixas
python3 cli.py simulate --boxes 1000 --seed 42

# Rodar com seu próprio arquivo JSON de evidências
python3 cli.py run --file examples/sample_evidence.json \
  --hypothesis "Meta batida no trimestre" \
  --prior 0.5 \
  --reader-name "Otimista" \
  --prior-tilt 0.35 \
  --confirmation-bias 0.30 \
  --outcome 1

# Executar todos os testes
python3 -m unittest discover -s tests -v
```

## Como a Matemática Funciona

Cada evidência `E` atualiza os *log-odds* da hipótese `H`:

$$\text{LR}_{\text{bruto}} = \frac{P(E \mid H)}{P(E \mid \neg H)}$$

$$\log(\text{LR}_{\text{efetivo}}) = \log(\text{LR}_{\text{bruto}}) \cdot r_{\text{fonte}} \cdot p_{\text{viés}} \cdot w_{\text{eco}}(n)$$

- **`source_reliability` ($r_{\text{fonte}}$):** confiabilidade de `0.0` (ruído) a `1.0`.
- **`author_bias` ($p_{\text{viés}}$):** se o viés do autor aponta na mesma direção da evidência, o peso sofre desconto de até 50%.
- **`cluster_id` ($w_{\text{eco}}(n)$):** deduplicação **convergente** (para evitar que cópias infinitas vençam evidências reais, como ocorre com $1/\sqrt{n}$ ou $1/n$):
  - `cap` *(padrão)*: `1.0` no 1º sinal, `decay_base` (`0.25`) no 2º e `0.0` a partir do 3º.
  - `geometric`: $r^{n-1}$, teto estrito de $1/(1-r)$.
  - `inverse_square`: $1/n^2$, teto estrito de $\pi^2/6 \approx 1.6449$.
- **`ReaderProfile`:** mantém uma trilha paralela mostrando como inclinação inicial (`prior_tilt`) e viés de confirmação (`confirmation_bias`) desviam a probabilidade da base neutra.

## Benchmark Sintético (`1.000` caixas, `seed=42`)

Saída real de `python3 cli.py simulate --boxes 1000 --seed 42`:

| Estratégia | Brier Score Médio (menor = melhor) |
| --- | --- |
| Ingênuo (sem dedup de eco e sem desconto de viés) | `0.1481` |
| **Apostador Infinito (base neutra, `echo_mode='cap'`)** | **`0.1271`** (`14.18%` melhor) |
| Perfil do leitor tendencioso | `0.1361` |

## Integração Opcional com LLM

O módulo `apostador_infinito/llm_parser.py` já traz:
- `build_extraction_prompt(hypothesis, raw_text)` para transformar texto livre em JSON no formato `Evidence`.
- `parse_evidence_json(payload)` com limpeza de blocos Markdown e validação rígida.
- `build_narrative_prompt(engine)` e `fallback_narrator(engine)`.
- `call_openai_compatible_llm(...)` usando apenas `urllib` (basta definir `LLM_API_KEY` e opcionalmente `LLM_API_URL`).

## Licença

MIT
