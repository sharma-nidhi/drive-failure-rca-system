# Versioned Prompt Registry with Schema-Validated Evaluation and Model Migration - Drive Failure RCA System

- **Course:** PCAMZG516 (Applied Generative AI)
- **Project:** Versioned Prompt Registry with Schema-Validated Evaluation and Model Migration - Drive Failure RCA System Assistant
- **Institution:** BITS Pilani - WILP
- **Student** Nidhi Sharma (2025PAML555)

A four-prompt chain that turns raw drive logs into a validated health verdict and an action plan for an
on-call storage engineer. Prompts live in a versioned registry (4 prompts × 2 semver versions, every prompt
≥ 500 tokens, default versions together > 4,000 tokens), every prompt has Pydantic input and output schemas
with business-rule validators, and the chain is evaluated against a 25-case hand-labelled golden set on three
open-weight models served by Ollama.

---

## Set up

### Prerequisites

- Python 3.11 (3.8+ is enough for most modules)
- 16 GB RAM recommended
- [Ollama](https://ollama.ai) running locally for answer generation, judging and the best embeddings

### Environment

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.\.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Ollama models

```bash
# Download Ollama from: https://ollama.ai

# Start Ollama server (in separate terminal)
ollama serve

# Pull the models now
ollama pull deepseek-coder:1.3b
ollama pull qwen2.5:0.5b
ollama pull mistral:latest
```

---

## Prompt WorkFlow

```mermaid
flowchart TB
    IN(["Raw drive-health text<br/>smartctl dump, alert or telemetry line"])
    P1["`**1. smart_extractor**
    Extraction
    text to six RAW readings`"]
    STOP(["No SMART data found<br/>chain ends"])
    P2["`**2. health_classifier**
    Classification
    readings + drive context to verdict`"]
    P3["`**3. rule_validator**
    Audit
    readings + verdict to PASS or FAIL`"]
    P4["`**4. rca_reporter**
    Generation
    verdict + drive context to action plan`"]
    OUT(["Validated RCA report<br/>action, urgency, root cause, next steps"])
    HR(["Human review<br/>no report generated"])

    IN --> P1
    P1 -- "readings" --> P2
    P1 -.-> STOP
    P2 -- "verdict" --> P3
    P3 -- "PASS" --> P4
    P3 -- "FAIL" --> HR
    P4 --> OUT

    classDef stage fill:#EAF0F8,stroke:#1F3A5F,stroke-width:2px,color:#000
    classDef io fill:#F4F4F4,stroke:#555555,stroke-width:1.5px,color:#000
    classDef exit fill:#FBEAEA,stroke:#9B2C2C,stroke-width:1.5px,stroke-dasharray:5 4,color:#000
    class P1,P2,P3,P4 stage
    class IN,OUT io
    class STOP,HR exit
```

| Stage | Input contract | Output contract | Business-rule gate on the output |
| --- | --- | --- | --- |
| `smart_extractor` | `ExtractorInput`: raw text | `ExtractorOutput`: drive id, six RAW readings, missing list, parse status | Missing list equals the null readings |
| `health_classifier` | `ClassifierInput`: readings + `DriveContext` | `ClassifierOutput`: status, category, triggered ids, confidence, rationale | `Healthy` if and only if nothing is triggered; `multiple_failures` needs two or more triggers |
| `rule_validator` | `ValidatorInput`: readings + candidate verdict | `ValidatorOutput`: `PASS` / `FAIL`, violation codes, corrected status | `PASS` if and only if the violation list is empty |
| `rca_reporter` | `ReporterInput`: readings + `DriveContext` + validated assessment | `ReporterOutput`: action, urgency, root cause, one to four next steps | `REPLACE_IMMEDIATELY` if and only if `URGENT` |

## Execution WorkFlow

### Prompt Chain Demo

Runs **one golden-set case through all four stages**, feeding each stage's real (schema-validated) output into
the next; the validator gates the report — a `FAIL` routes the case to human review instead of generating one.

```bash
# run with a particular case and model
python scripts/demo_chain.py --case GS-22 --model mistral:latest

# run with default settings
python scripts/demo_chain.py
```

The offline replay that shows the data flow without a model lives in `tests/test_chain.py`
(no CLI arguments; run it with the test suite).

| | |
| --- | --- |
| **Input** | One golden-set case (by default `GS-16`): raw alert text for stage 1; real stage outputs for stages 2–4 |
| **Output** | Per-stage JSON with how it was accepted (`first pass` / `local repair`), the final report (or the human-review route on `FAIL`), and the exit code |

CLI arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `--case` | `GS-16` | Golden-set case id (`GS-01` … `GS-25`) |
| `--model` | `qwen2.5:0.5b` | Ollama model used for every stage |
| `--version` | `default` | Prompt version for every stage (`default`, `1.0.0`, `1.1.0`) |

### Token Count Demo

Proves the registry size requirement: **every prompt version has ≥ 500 tokens of instructions** (system, rules,
interpretation notes, few-shot examples, output contract — with a minimal placeholder input, so task data can
never be what pushes a prompt over the line) and the four default versions together total **> 4,000 tokens**.
Tokens are counted with the target model's tokenizer through Ollama; the run ends in `PASS`/`FAIL`.

```bash
# counts with qwen2.5:0.5b
python scripts/demo_token_count.py

# count with model provided
python scripts/demo_token_count.py --model mistral:latest
```

| | |
| --- | --- |
| **Input** | The rendered prompts (placeholder input) and the Ollama tokenizer of the target model |
| **Output** | Per-prompt per-version token counts to stdout, the `PASS`/`FAIL` verdict, and the evidence artifact `eval/results/token_counts.csv` |

CLI arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `--model` | `qwen2.5:0.5b` | Model whose tokenizer is used for the count |

### Evaluate

The live golden-set evaluation. With no arguments it runs the full matrix: **25 cases × 4 prompts × 2
versions × 3 models** (582 calls). Each reply is checked for first-pass validity, repaired (think-tag / fence
stripping, trailing commas, error-quoted re-prompt up to `--max-retries`) and scored for task correctness,
latency and tokens; model-variant settings from the registry (system-message handling, JSON mode) are applied
per model. The offline preflight that used to be `--dry-run` now lives in `tests/test_preflight.py`.

```bash
# full matrix
python scripts/demo_evaluate.py

# fast slice
python scripts/demo_evaluate.py --model qwen2.5:0.5b --prompt health_classifier --max-cases 10
```

| | |
| --- | --- |
| **Input** | The golden set (`data/golden_set.jsonl`), the prompt registry, the 3 configured Ollama models |
| **Output** | `eval/results/per_case_results.csv` (one row per call: labels, validity, repair method, error category, latency, tokens); `summary_all.csv` and one `summary_<model>.csv` per model; one per-run `demo_evaluate_<model>_<prompt>_<timestamp>.csv` + `.json` pair with run metadata; `run_metadata.json`. A printed table with case count, first-pass validity, validity after repair, task accuracy and p50/p95 latency |

CLI arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `--model` | all 3 | One Ollama model name (omit for all configured models) |
| `--prompt` | all 4 | Prompt id or comma-separated ids (e.g. `--prompt health_classifier,rule_validator`) |
| `--prompt-version` | `all` | `1.0.0`, `1.1.0`, `default`, `latest`, or `all` |
| `--max-cases` | all 25 | Limit to the first N golden-set cases |
| `--max-retries` | `1` | Re-prompt attempts after local repair (0 disables the repair re-prompt) |

### Analyze

Cross-model analysis of the evaluation. Produces the sections behind the Analyze part of the report: validity
and task metrics (accuracy, macro-F1, p50/p95) per prompt × model × version, version comparison, error
breakdown, per-category accuracy, a best-model-per-prompt fit ranking, and the migration plan with regression
gates, GO / NO-GO decisions and rollback criteria.

```bash
python scripts/demo_analyze.py
```

| | |
| --- | --- |
| **Input** | `eval/results/per_case_results.csv` (from step 2.3) |
| **Output** | The cross-model report printed to stdout, `eval/results/analysis.json` (the report's data source) and `eval/results/analysis_summary.csv` (flat prompt × model × version rows) |

---

## Test-suites

```bash
python -m pytest tests -q
```

99 tests, fully offline (no Ollama, no network), ~3 s. Four of the files are executable demonstrations
converted from demo scripts (offline chain replay, registry walkthrough, schema-and-rule demo, evaluation
preflight); the rest pin each module of the evaluation pipeline so a regression is caught before a full live
run is wasted.

| Test file | Protects | Covers |
| --- | --- | --- |
| `test_golden_set.py` | `data/golden_set.jsonl` | 25 cases, edge-case coverage, gold outputs validate against the schemas, agreement with the reference rule engine, no vendor names (PII check) |
| `test_chain.py` | `scripts/demo_chain.py` (offline) | Full-chain replay with gold answers: all four stages hand their validated output on, the out-of-scope stop, and the validator gate that routes a FAIL to human review |
| `test_registry.py` | `registry/` | 4 prompts with distinct task types, complete metadata, semver ordering, model-variant resolution, rendered prompts (no unresolved placeholders, YAML-driven thresholds), size rules |
| `test_schema.py` | `schemas/` | Pydantic acceptance/rejection of valid/invalid objects, cross-field business rules, raw-value threshold boundaries, health verdict and reference-action policy, violation codes |
| `test_parsing.py` | `eval/parsing.py` | First-pass vs repaired validity, error taxonomy, local/domain repair ladder |
| `test_metrics.py` | `eval/metrics.py` | Accuracy, macro-F1, p50/p95, per-task scoring, first-pass vs repaired aggregation, CSV round-trip |
| `test_evaluate.py` | `eval/evaluate.py` | Full harness with a scripted fake model: repair accounting, plan size, per-model variant wiring, CSV upserts, injection/refusal/model-error paths, cost table |
| `test_preflight.py` | render + golds | The offline preflight: renders the full 25-case × 4-prompt × 2-version × 3-model matrix and validates every gold output, no model calls |
| `test_analyze.py` | `eval/analyze.py` | Fit scoring, migration gates (GO / NO-GO), partial migration, and the full `analysis.json` shape the report consumes |

---

## Project source code structure

```
drive_failure_rca_system/
├── config/smart_rules.yaml    single source of truth
├── data/
│   ├── golden_set.jsonl       25 hand-labelled cases
│   └── DATA_STATEMENT.md      golden set provenance and labelling notes
├── eval/
│   ├── evaluate.py            evaluation harness
│   ├── llm_client.py          Ollama client and response object
│   ├── parsing.py             first-pass parsing, local repair, error categories
│   ├── metrics.py             task metrics, latency percentiles, CSV helpers
│   ├── analyze.py             cross-model analysis
│   └── results/               per-case logs and summaries (generated)
├── models/config.yaml         model configs
├── registry/
│   ├── registry.py            load/get/list/render
│   └── prompts/               4 prompts x 2 semver versions
├── schemas/
│   ├── common.py              shared enums
│   ├── extractor.py           extract
│   ├── classifier.py          classify
│   ├── validator.py           validate
│   ├── reporter.py            report
│   └── rules.py               reference rule engine
├── scripts/
│   ├── demo_chain.py          whole prompt chain
│   ├── demo_token_count.py    token computation
│   ├── demo_evaluate.py       live golden-set evaluation
│   └── demo_analyze.py        analysis wrapper
├── tests/                     pytest suite (Test-suites section above)
├── README.md
├── LICENSE                    MIT license
└── requirements.txt
```

---

## Technical stack

| Component | Technology | Version |
| --- | --- | --- |
| Language | Python | 3.11+ |
| Schemas & validation | Pydantic v2 | >=2.5 |
| Templating | Jinja2 (strict undefined variables) | >=3.1 |
| Configuration | PyYAML | >=6.0 |
| LLM Integration | Ollama (local, CPU) | >=0.4 |
| Testing | pytest | >=8.0 |

Models evaluated: `qwen2.5:0.5b` (Q4_K_M), `deepseek-coder:1.3b` (Q4_0), `mistral:latest` (Q4_K_M) — all
open-weight, all from the assignment-allowed families.

---

## References & Acknowledgments

### Course

PCAM ZG516 — Applied Generative AI, BITS Pilani (WILP)

### Key Libraries & Tools

- [Pydantic v2](https://docs.pydantic.dev/) — input/output schemas and business-rule validators
- [Jinja2](https://jinja.palletsprojects.com/) — prompt templating with strict undefined
- [PyYAML](https://pyyaml.org/) — configuration, thresholds and prompt definitions in YAML
- [Ollama](https://ollama.ai) — local serving of open-weight models; also the tokenizer for token counting
- [pytest](https://pytest.org/) — the offline test suite (section 3)
- Full pinned list: `requirements.txt`

### Acknowledgment

I would like to thank the faculty and teaching staff of PCAM ZG516 for the guidance through the course, and
the teams behind the open-weight models (Qwen, DeepSeek, Mistral) and the libraries used here for making
local, reproducible evaluation on a laptop feasible.
