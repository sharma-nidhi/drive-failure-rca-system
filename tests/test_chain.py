"""Offline replay of the full prompt chain (previously the ``demo_chain.py --offline`` mode,
which has been removed from the demo script).

Runs one case through all four stages using the golden set's gold answers, with no model calls
and no CLI arguments. Covers the complete data flow, the extraction stop for out-of-scope cases
and the validator gate that routes a FAIL to human review instead of generating a report:

    python -m pytest tests/test_chain.py -q
"""

from eval.evaluate import load_golden_set
from registry import PromptRegistry
from schemas.common import ViolationCode
from scripts import demo_chain

REGISTRY = PromptRegistry()
CASES = {c["id"]: c for c in load_golden_set()}
STAGES = ("smart_extractor", "health_classifier", "rule_validator", "rca_reporter")


def test_offline_chain_runs_all_four_stages():
    case = CASES["GS-16"]
    lines = []
    results = demo_chain.run_chain(
        demo_chain.GoldReplay(case),
        REGISTRY,
        "qwen2.5:0.5b",
        "default",
        case,
        log=lines.append,
    )
    for stage in STAGES:
        assert results[stage] is not None, f"chain stopped before {stage}"
    assert results["rule_validator"]["verdict"] == "PASS"
    assert results["rca_reporter"]["recommended_action"]
    assert results["rca_reporter"]["root_cause"]
    assert "offline replay" in "\n".join(lines)


def test_chain_stops_when_extractor_has_no_downstream_stage():
    case = next(c for c in CASES.values() if "health_classifier" not in c["stages"])
    results = demo_chain.run_chain(
        demo_chain.GoldReplay(case),
        REGISTRY,
        "qwen2.5:0.5b",
        "default",
        case,
        log=lambda _s: None,
    )
    assert results["smart_extractor"] is not None
    assert "health_classifier" not in results
    assert "rule_validator" not in results
    assert "rca_reporter" not in results


def test_validator_fail_routes_to_human_review():
    case = CASES["GS-16"]

    def failing_answer(case, prompt_id, payload):
        gold = demo_chain.gold_answer(case, prompt_id, payload)
        if prompt_id == "rule_validator":
            # simulate a model that passes the audit even though it should not
            gold = {
                "verdict": "FAIL",
                "violations": [ViolationCode.WRONG_HEALTH_STATUS.value],
                "corrected_health_status": gold["corrected_health_status"],
            }
        return gold

    lines = []
    results = demo_chain.run_chain(
        demo_chain.GoldReplay(case, answer_fn=failing_answer),
        REGISTRY,
        "qwen2.5:0.5b",
        "default",
        case,
        log=lines.append,
    )
    assert results["health_classifier"] is not None
    assert results["rule_validator"]["verdict"] == "FAIL"
    assert "rca_reporter" not in results
    assert any("human review" in line for line in lines)
