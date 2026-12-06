#!/usr/bin/env python3
"""Proves the registry size requirement: every prompt >= 500 tokens and the registry >= 4,000 tokens.

Tokens are counted with the tokenizer of a target model, served by Ollama (raw prompt, no chat template).

    python scripts/demo_token_count.py                        # counts with qwen2.5:0.5b
    python scripts/demo_token_count.py --model mistral:latest

Two numbers per prompt version:
    instructions  prompt text with a minimal placeholder input (system, rules, examples, output contract only)
    with input    prompt text for the first golden-set case (what the model actually receives)
The requirement is checked on `instructions`, so input data can never be what pushes a prompt over the line.
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import metrics  # noqa: E402
from eval.evaluate import (
    DEFAULT_GOLDEN,
    DEFAULT_RESULTS,
    load_golden_set,
    load_models_config,
)  # noqa: E402
from registry import PromptRegistry  # noqa: E402

MIN_PER_PROMPT = 500
MIN_TOTAL = 4000

EMPTY_READINGS = {f"smart_{i}": None for i in (5, 187, 188, 191, 197, 199)}
EMPTY_CONTEXT = {
    "deployment": "data_center",
    "power_on_hours": 0,
    "temperature_celsius": 0,
    "duty_cycle": "24x7",
}
EMPTY_ASSESSMENT = {
    "health_status": "Healthy",
    "failure_category": "none",
    "triggered_attributes": [],
}
PLACEHOLDER_INPUTS = {
    "smart_extractor": {"raw_text": "-"},
    "health_classifier": {"readings": EMPTY_READINGS, "context": EMPTY_CONTEXT},
    "rule_validator": {"readings": EMPTY_READINGS, "candidate": EMPTY_ASSESSMENT},
    "rca_reporter": {
        "readings": EMPTY_READINGS,
        "context": EMPTY_CONTEXT,
        "assessment": EMPTY_ASSESSMENT,
    },
}


def make_counter(model: str):
    import ollama

    client = ollama.Client()
    return (
        lambda text: int(
            client.generate(
                model=model,
                prompt=text,
                raw=True,
                options={"num_predict": 1, "temperature": 0},
            ).prompt_eval_count
        ),
        f"{model} tokenizer via Ollama",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:0.5b")
    args = parser.parse_args()

    registry = PromptRegistry()
    first_case = load_golden_set(DEFAULT_GOLDEN)[0]
    try:
        count, tokenizer = make_counter(args.model)
        count("warm-up")
    except Exception as exc:
        print(
            f"Cannot count with {args.model} ({exc}). Start Ollama (ollama serve) and re-run.",
            file=sys.stderr,
        )
        return 2

    rows, ok = [], True
    totals = {"instructions": 0, "with_input": 0}
    for prompt_id in registry.list():
        default_version = registry.resolve_version(prompt_id, "default")
        for version in registry.list_versions(prompt_id):
            instructions = count(
                registry.token_text(prompt_id, version, PLACEHOLDER_INPUTS[prompt_id])
            )
            sample = first_case["stages"].get(prompt_id)
            with_input = (
                count(registry.token_text(prompt_id, version, sample["input"]))
                if sample
                else instructions
            )
            is_default = version == default_version
            if is_default:
                totals["instructions"] += instructions
                totals["with_input"] += with_input
            if instructions < MIN_PER_PROMPT:
                ok = False
            spec = registry.get(prompt_id, version)
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "role": spec.task_type,
                    "version": version,
                    "default": is_default,
                    "instructions": instructions,
                    "with_input": with_input,
                }
            )

    print(f"Tokenizer: {tokenizer}\n")
    print(
        f"{'Prompt':<20}{'Role':<15}{'Version':<10}{'Default':<9}{'Instructions':>13}{'With input':>12}"
    )
    for r in rows:
        print(
            f"{r['prompt_id']:<20}{r['role']:<15}{r['version']:<10}{'yes' if r['default'] else '':<9}{r['instructions']:>13}{r['with_input']:>12}"
        )
    print(
        f"\nRegistry total (default versions): {totals['instructions']} instruction tokens, {totals['with_input']} with input"
    )
    print(
        f"Requirement: each prompt >= {MIN_PER_PROMPT} (all versions), total >= {MIN_TOTAL} (default versions)"
    )
    ok = ok and totals["instructions"] >= MIN_TOTAL
    print("PASS" if ok else "FAIL")

    csv_out = DEFAULT_RESULTS / "token_counts.csv"
    csv_out.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "prompt_id",
                "role",
                "version",
                "default",
                "instructions",
                "with_input",
                "requirement_per_prompt",
                "requirement_registry_total",
                "pass",
                "tokenizer",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "default": str(row["default"]),
                    "requirement_per_prompt": MIN_PER_PROMPT,
                    "requirement_registry_total": MIN_TOTAL,
                    "pass": str(row["instructions"] >= MIN_PER_PROMPT and ok),
                    "tokenizer": tokenizer,
                }
            )
    print(f"Saved evidence: {csv_out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
