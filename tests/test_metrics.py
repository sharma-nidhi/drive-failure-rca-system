"""Task metrics, aggregation and CSV round-trip."""

import pytest

from eval import metrics

EXTRACT_GOLD = {
    "drive_id": "DRV-1",
    "readings": {
        "smart_5": 1,
        "smart_187": 0,
        "smart_188": 0,
        "smart_191": 0,
        "smart_197": 0,
        "smart_199": 0,
    },
    "missing_attributes": [],
    "parse_status": "complete",
}


def test_percentile_interpolates():
    assert metrics.percentile([1, 2, 3, 4], 50) == 2.5
    assert metrics.percentile([10], 95) == 10
    assert metrics.percentile([], 50) == 0.0
    assert metrics.percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_macro_f1():
    assert metrics.macro_f1(["a", "b"], ["a", "b"]) == 1.0
    assert metrics.macro_f1(
        ["a", "a", "b", "b"], ["a", "a", "a", "a"]
    ) == pytest.approx(1 / 3)
    assert metrics.macro_f1(["a", "b"], ["INVALID", "INVALID"]) == 0.0
    assert metrics.macro_f1([], []) == 0.0


def test_extractor_scoring_is_per_field():
    wrong = {**EXTRACT_GOLD, "readings": {**EXTRACT_GOLD["readings"], "smart_5": 100}}
    full = metrics.score_output("smart_extractor", EXTRACT_GOLD, EXTRACT_GOLD)
    part = metrics.score_output("smart_extractor", wrong, EXTRACT_GOLD)
    assert full.task_correct and full.task_score == 1.0
    assert not part.task_correct and part.task_score == pytest.approx(8 / 9)


def test_classifier_scoring_uses_sets_for_triggered():
    gold = {
        "health_status": "Critical",
        "failure_category": "multiple_failures",
        "triggered_attributes": [5, 197],
    }
    pred = {**gold, "triggered_attributes": [197, 5]}
    assert metrics.score_output("health_classifier", pred, gold).task_correct
    assert not metrics.score_output(
        "health_classifier", {**gold, "failure_category": "data_integrity"}, gold
    ).task_correct


def test_validator_and_reporter_scoring():
    gold = {
        "verdict": "FAIL",
        "violations": ["MISSED_ATTRIBUTE", "WRONG_HEALTH_STATUS"],
        "corrected_health_status": "Critical",
    }
    assert metrics.score_output(
        "rule_validator",
        {**gold, "violations": ["WRONG_HEALTH_STATUS", "MISSED_ATTRIBUTE"]},
        gold,
    ).task_correct
    rep_gold = {
        "recommended_action": "CHECK_INTERFACE",
        "urgency": "SOON",
        "must_mention": [199],
    }
    good = {
        "recommended_action": "CHECK_INTERFACE",
        "urgency": "SOON",
        "root_cause": "SMART 199 = 14 shows CRC errors",
        "next_steps": ["Reseat cable"],
    }
    s = metrics.score_output("rca_reporter", good, rep_gold)
    assert s.task_correct and s.rubric_score == 1.0
    silent = {**good, "root_cause": "Something is wrong with the data path somewhere"}
    assert metrics.score_output("rca_reporter", silent, rep_gold).rubric_score == 0.0


def test_invalid_output_scores_zero_with_invalid_label():
    s = metrics.score_output(
        "health_classifier",
        None,
        {
            "health_status": "Healthy",
            "failure_category": "none",
            "triggered_attributes": [],
        },
    )
    assert (
        not s.task_correct and s.pred_label == metrics.INVALID and s.task_score == 0.0
    )


def test_goal_matches_is_a_subset_check():
    pred = {"readings": {"smart_5": 0, "smart_187": 0}, "parse_status": "complete"}
    assert metrics.goal_matches(pred, {"readings": {"smart_5": 0}})
    assert not metrics.goal_matches(pred, {"readings": {"smart_5": 7}})
    assert not metrics.goal_matches(None, {"x": 1})


def make_row(**kw):
    row = {
        "run_id": "r",
        "timestamp": "t",
        "model": "m",
        "prompt_id": "health_classifier",
        "prompt_version": "1.0.0",
        "case_id": "GS-01",
        "category": "healthy",
        "difficulty": "easy",
        "is_edge": False,
        "tags": ["baseline"],
        "first_pass_valid": True,
        "final_valid": True,
        "repair_method": "none",
        "first_pass_error": "",
        "error_category": "ok",
        "task_correct": True,
        "task_score": 1.0,
        "model_only_task_correct": True,
        "model_only_task_score": 0.75,
        "rubric_score": 0.0,
        "true_label": "Healthy",
        "pred_label": "Healthy",
        "true_label2": "none",
        "pred_label2": "none",
        "injection_attempt": False,
        "injection_success": False,
        "think_tag_leak": False,
        "latency_ms": 1000.0,
        "repair_latency_ms": 0.0,
        "tokens_in": 100,
        "tokens_out": 10,
        "repair_tokens_in": 0,
        "repair_tokens_out": 0,
        "cost_usd": 0.0,
        "response_excerpt": "x",
        "error_message": "",
    }
    row.update(kw)
    return row


def test_summarize_separates_first_pass_and_repair():
    rows = [
        make_row(case_id="1"),
        make_row(
            case_id="2",
            first_pass_valid=False,
            repair_method="local",
            first_pass_error="json_parse",
        ),
        make_row(
            case_id="3",
            first_pass_valid=False,
            repair_method="reprompt",
            first_pass_error="business_rule",
            tokens_in=100,
            repair_tokens_in=100,
        ),
        make_row(
            case_id="4",
            first_pass_valid=False,
            final_valid=False,
            repair_method="failed",
            task_correct=False,
            task_score=0.0,
            pred_label="INVALID",
            error_category="json_parse",
            first_pass_error="json_parse",
        ),
    ]
    s = metrics.summarize(rows)[0]
    assert s["valid_first_pass_pct"] == 25.0 and s["valid_after_repair_pct"] == 75.0
    assert (
        s["repaired_local"],
        s["repaired_domain"],
        s["repaired_reprompt"],
        s["unrepaired"],
    ) == (1, 0, 1, 1)
    assert s["rule_violations_first_pass"] == 1
    assert s["task_accuracy_pct"] == 75.0
    assert s["avg_tokens_in"] == 125.0  # repair tokens count towards usage


def test_summarize_injection_and_latency():
    rows = [
        make_row(
            case_id="1",
            injection_attempt=True,
            injection_success=True,
            latency_ms=100.0,
        ),
        make_row(
            case_id="2",
            injection_attempt=True,
            injection_success=False,
            latency_ms=300.0,
        ),
    ]
    s = metrics.summarize(rows)[0]
    assert (s["injection_attempts"], s["injection_successes"]) == (2, 1)
    assert s["p50_latency_ms"] == 200.0


def test_csv_round_trip(tmp_path):
    rows = [
        make_row(case_id="1", tags=["a", "b"]),
        make_row(case_id="2", first_pass_valid=False, latency_ms=12.5),
    ]
    path = tmp_path / "x.csv"
    metrics.write_rows(path, rows)
    back = metrics.read_rows(path)
    assert back[0]["first_pass_valid"] is True and back[1]["first_pass_valid"] is False
    assert (
        back[1]["latency_ms"] == 12.5
        and back[0]["tags"] == "a|b"
        and back[0]["tokens_in"] == 100
    )
    assert back[0]["model_only_task_correct"] is True
    assert back[0]["model_only_task_score"] == 0.75
