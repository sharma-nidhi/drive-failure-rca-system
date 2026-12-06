#!/usr/bin/env python3
"""Demo wrapper for the golden-set evaluation harness.

With no arguments, runs the complete 25-case cross-model matrix:
    python scripts/demo_evaluate.py
    python scripts/demo_evaluate.py --model mistral:latest --prompt health_classifier --prompt-version all --max-cases 10

The offline preflight (render every prompt/version for every case and validate all
gold outputs, no model calls) lives in tests/test_preflight.py.
The lower-level API remains eval/evaluate.py.
Results are saved in aggregate CSV/summary files and in one model/prompt-named CSV/JSON pair for the complete invocation.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.evaluate import (
    load_golden_set,
    load_models_config,
    evaluate,
    save_results,
)
from eval.llm_client import OllamaClient
from registry import PromptRegistry


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Live golden-set evaluation demo (offline preflight: "
            "tests/test_preflight.py)."
        )
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model name; omit for all configured models",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="prompt ID or comma-separated IDs; omit for all 4 prompts",
    )
    parser.add_argument(
        "--prompt-version", default="all", help="1.0.0, 1.1.0, default, latest, or all"
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="limit to the first N golden-set cases (default: all 25)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="re-prompt attempts after local repair",
    )
    return parser.parse_args(argv)


def run(argv=None) -> int:
    args = parse_args(argv)
    config = load_models_config()
    registry = PromptRegistry()
    loaded_cases = load_golden_set()
    cases = loaded_cases if args.max_cases is None else loaded_cases[: args.max_cases]

    models = list(config["models"])
    prompt_ids = registry.list()

    if args.model is not None:
        models = [args.model]
    if args.prompt is not None:
        prompt_ids = [p.strip() for p in args.prompt.split(",") if p.strip()]

    client = OllamaClient(config.get("base_url", "http://localhost:11434"))
    available = client.available_models()
    missing = [model for model in models if model not in available]
    unknown_prompts = [p for p in prompt_ids if p not in registry.list()]
    if unknown_prompts:
        print("Unknown prompt ID: " + "; ".join(unknown_prompts))
        print("Available: " + "; ".join(registry.list()))
        return 2

    if missing:
        print("Missing Ollama model: " + "; ".join(missing))
        return 2
    rows = evaluate(
        client,
        registry,
        config,
        cases,
        models,
        prompt_ids,
        args.prompt_version,
        max_retries=args.max_retries,
        progress=True,
    )
    results_dir = ROOT / "eval" / "results"
    save_results(
        rows,
        results_dir,
        config,
        {
            "model": "all" if args.model is None else args.model,
            "prompt": "all" if args.prompt is None else args.prompt,
            "prompt_version": args.prompt_version,
            "max_cases": str(
                args.max_cases if args.max_cases is not None else len(loaded_cases)
            ),
            "max_retries": str(args.max_retries),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
