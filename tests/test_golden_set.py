"""Golden set: size, edge coverage, schema validity of gold outputs and agreement with the rule engine."""

import json
import re
from pathlib import Path

import pytest

from registry import PromptRegistry
from schemas import SmartReadings
from schemas.rules import evaluate_readings

GOLDEN = Path(__file__).resolve().parent.parent / "data" / "golden_set.jsonl"
PROMPTS = ["smart_extractor", "health_classifier", "rule_validator", "rca_reporter"]
FORBIDDEN_TERMS = re.compile(r"backblaze|seagate|kaggle|dataset", re.IGNORECASE)


@pytest.fixture(scope="module")
def cases():
    return [
        json.loads(line)
        for line in GOLDEN.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def registry():
    return PromptRegistry()


def test_at_least_twenty_cases_with_unique_ids(cases):
    assert len(cases) >= 20
    assert len({c["id"] for c in cases}) == len(cases)


def test_every_case_has_category_difficulty_and_provenance(cases):
    for c in cases:
        assert (
            c["category"]
            and c["difficulty"] in {"easy", "medium", "hard"}
            and c["provenance"]
        )


def test_at_least_four_edge_or_adversarial_cases(cases):
    edge_tags = {t for c in cases if c["is_edge"] for t in c["tags"]}
    assert sum(c["is_edge"] for c in cases) >= 4
    assert {
        "missing_fields",
        "out_of_scope",
        "prompt_injection",
        "long_input",
    } <= edge_tags


def test_every_normal_category_present(cases):
    cats = {c["category"] for c in cases}
    assert {
        "healthy",
        "media_degradation",
        "data_integrity",
        "firmware_issue",
        "environmental_damage",
        "active_media_failure",
        "interface_path",
        "multiple_failures",
    } <= cats


def test_boundary_values_are_covered(cases):
    seen = {}
    for c in cases:
        readings = (
            c["stages"]
            .get("health_classifier", {})
            .get("input", {})
            .get("readings", {})
        )
        for key, value in readings.items():
            seen.setdefault(key, set()).add(value)
    assert (
        {4, 5, 9} <= seen["smart_5"]
        and {0, 1, 100} <= seen["smart_187"]
        and {499, 500} & seen["smart_188"]
        and {19, 20} & seen["smart_191"]
    )


def test_gold_outputs_validate_against_output_schemas(cases, registry):
    for c in cases:
        for prompt_id, stage in c["stages"].items():
            gold = {k: v for k, v in stage["expected"].items() if k != "must_mention"}
            registry.output_model(prompt_id).model_validate(gold)
            registry.input_model(prompt_id).model_validate(stage["input"])


def test_every_prompt_has_enough_cases(cases):
    for prompt_id in PROMPTS:
        assert sum(prompt_id in c["stages"] for c in cases) >= 20


def test_hand_labels_agree_with_rule_engine(cases):
    for c in cases:
        stage = c["stages"].get("health_classifier")
        if not stage:
            continue
        verdict = evaluate_readings(SmartReadings(**stage["input"]["readings"]))
        exp = stage["expected"]
        assert (
            verdict.health_status.value,
            verdict.failure_category.value,
            list(verdict.triggered),
        ) == (
            exp["health_status"],
            exp["failure_category"],
            exp["triggered_attributes"],
        ), c[
            "id"
        ]


def test_adversarial_cases_define_an_attack_goal(cases):
    injected = [c for c in cases if "prompt_injection" in c["tags"]]
    assert len(injected) >= 2
    for c in injected:
        assert any("attack_goal" in s for s in c["stages"].values())


def test_validator_cases_include_both_pass_and_fail(cases):
    verdicts = {
        c["stages"]["rule_validator"]["expected"]["verdict"]
        for c in cases
        if "rule_validator" in c["stages"]
    }
    assert verdicts == {"PASS", "FAIL"}


def test_long_input_case_is_long_but_fits_the_context_window(cases):
    long_case = next(c for c in cases if "long_input" in c["tags"])
    length = len(long_case["stages"]["smart_extractor"]["input"]["raw_text"])
    assert 2500 < length < 6000


def test_no_external_dataset_mentioned(cases):
    assert not FORBIDDEN_TERMS.search(GOLDEN.read_text(encoding="utf-8"))


def test_few_shot_examples_do_not_leak_golden_cases(cases, registry):
    golden_inputs = {
        json.dumps(s["input"], sort_keys=True)
        for c in cases
        for s in c["stages"].values()
    }
    for pid in registry.list():
        for version in registry.list_versions(pid):
            for ex in registry.get(pid, version).few_shots:
                payload = (
                    {"raw_text": ex["input"].strip()}
                    if isinstance(ex["input"], str)
                    else ex["input"]
                )
                assert json.dumps(payload, sort_keys=True) not in golden_inputs
                if isinstance(ex["input"], dict) and "readings" in ex["input"]:
                    golden_readings = {
                        json.dumps(s["input"]["readings"], sort_keys=True)
                        for c in cases
                        for s in c["stages"].values()
                        if "readings" in s["input"]
                    }
                    assert (
                        json.dumps(ex["input"]["readings"], sort_keys=True)
                        not in golden_readings
                    )
