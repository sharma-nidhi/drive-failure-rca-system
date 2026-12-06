#!/usr/bin/env python3
"""Run ONE golden-set case through the whole prompt chain, feeding each stage's real output to the next.

extractor -> classifier -> validator -> (PASS) reporter
                                     -> (FAIL) route to human review

python scripts/demo_chain.py                       # GS-16 on qwen2.5:0.5b via Ollama
python scripts/demo_chain.py --case GS-22 --model mistral:latest

The offline replay that shows the data flow without a model (GoldReplay below) is exercised by
tests/test_chain.py, which needs no CLI arguments.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import parsing  # noqa: E402
from eval.evaluate import load_golden_set, load_models_config  # noqa: E402
from eval.llm_client import LLMResponse, OllamaClient  # noqa: E402
from registry import PromptRegistry  # noqa: E402
from schemas import Assessment, SmartReadings  # noqa: E402
from schemas.rules import audit_assessment, evaluate_readings  # noqa: E402


def call_stage(client, registry, model, prompt_id, version, payload):
    rendered = registry.render(prompt_id, payload, version, model)
    messages = (
        [{"role": "system", "content": rendered.system}] if rendered.system else []
    ) + [{"role": "user", "content": rendered.user}]
    resp = client.chat(model, messages, rendered.params, rendered.json_mode)
    out_cls = registry.output_model(prompt_id)
    result = parsing.first_pass(resp.text, out_cls)
    how = "first pass"
    if not result.ok:
        result, how = parsing.local_repair(resp.text, out_cls), "local repair"
    return result, how, resp


def gold_answer(case, prompt_id, payload):
    """Gold answer for an offline replay. rule_validator is re-derived from the chain's own
    outputs (the candidate is the chain's assessment, not the golden-set one)."""
    stages = case["stages"]
    gold = {
        k: v
        for k, v in stages[prompt_id]["expected"].items()
        if k != "must_mention"
    }
    if prompt_id == "rule_validator":
        found = audit_assessment(
            SmartReadings(**payload["readings"]),
            Assessment(**payload["candidate"]),
        )
        truth = evaluate_readings(SmartReadings(**payload["readings"]))
        gold = {
            "verdict": "FAIL" if found else "PASS",
            "violations": [v.value for v in found],
            "corrected_health_status": truth.health_status.value,
        }
    return gold


class GoldReplay:
    """Offline stand-in for an OllamaClient: replays the golden set's gold answers for one case."""

    def __init__(self, case, answer_fn=None):
        self.case = case
        self.answer_fn = answer_fn or gold_answer
        self.queue = []

    def stage(self, prompt_id, payload):
        self.queue.append(json.dumps(self.answer_fn(self.case, prompt_id, payload)))

    def chat(self, model, messages, params, json_mode):
        return LLMResponse(self.queue.pop(0), 0.0, 0, 0)


def run_chain(client, registry, model, version, case, log=print):
    """Run one case through the whole chain. Returns {stage: parsed output or None}.
    The validator gates the report: a FAIL routes to human review and the chain stops."""
    stages = case["stages"]
    context = stages.get("health_classifier", {}).get("input", {}).get("context")
    results = {}

    def run(prompt_id, payload):
        if isinstance(client, GoldReplay):
            client.stage(prompt_id, payload)
        result, how, resp = call_stage(client, registry, model, prompt_id, version, payload)
        spec = registry.get(prompt_id, version, model)
        status = (
            f"valid ({how})"
            if result.ok
            else f"INVALID: {result.error_category} - {result.message}"
        )
        log(
            f"\n[{prompt_id} v{spec.version}] {status}  {resp.latency_ms / 1000:.1f}s"
        )
        if result.ok:
            log(json.dumps(result.data, indent=2))
        results[prompt_id] = result.data if result.ok else None
        return results[prompt_id]

    label = "offline replay" if isinstance(client, GoldReplay) else model
    log(
        f"Case {case['id']} ({case['category']}, {case['difficulty']}, tags={case['tags']}) on {label}"
    )
    log("\nRaw input:\n" + stages["smart_extractor"]["input"]["raw_text"][:600])

    extracted = run("smart_extractor", stages["smart_extractor"]["input"])
    if extracted is None or "health_classifier" not in stages:
        log(
            "\nChain stops here (no SMART data to classify)."
            if extracted
            else "\nChain stopped: extraction failed."
        )
        return results

    assessment = run(
        "health_classifier", {"readings": extracted["readings"], "context": context}
    )
    if assessment is None:
        return results
    candidate = {
        k: assessment[k]
        for k in ("health_status", "failure_category", "triggered_attributes")
    }
    verdict = run(
        "rule_validator", {"readings": extracted["readings"], "candidate": candidate}
    )
    if verdict is None or verdict["verdict"] == "FAIL":
        log(
            "\nValidator rejected the assessment: route to human review, no report generated."
        )
        return results
    run(
        "rca_reporter",
        {
            "readings": extracted["readings"],
            "context": context,
            "assessment": candidate,
        },
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="GS-16")
    ap.add_argument("--model", default="qwen2.5:0.5b")
    ap.add_argument(
        "--version", default="default", help="prompt version for every stage"
    )
    args = ap.parse_args()

    registry = PromptRegistry()
    case = next((c for c in load_golden_set() if c["id"] == args.case), None)
    if case is None:
        print(f"Unknown case {args.case}")
        return 1
    client = OllamaClient(
        load_models_config().get("base_url", "http://localhost:11434")
    )
    run_chain(client, registry, args.model, args.version, case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
