"""Offline demonstration of the Pydantic I/O schemas and the SMART raw-value rule engine
(moved from scripts/demo_schema_rules.py, now part of the test suite).

Valid objects are accepted and deliberately invalid ones are rejected by Pydantic or the
reference rule engine. No LLM is called anywhere in this file.

    python -m pytest tests/test_schema.py -q
"""

from pydantic import ValidationError

from schemas import (
    Assessment,
    ClassifierInput,
    ClassifierOutput,
    ExtractorOutput,
    ReporterOutput,
    SmartReadings,
    ValidatorOutput,
)
from schemas.common import (
    Action,
    FailureCategory,
    HealthStatus,
    Urgency,
    ViolationCode,
)
from schemas.rules import (
    CRITICAL,
    OK,
    WARNING,
    attribute_level,
    audit_assessment,
    evaluate_readings,
    prompt_globals,
    reference_action,
)

NULL_READINGS = {f"smart_{id}": None for id in (5, 187, 188, 191, 197, 199)}
CONTEXT = {
    "deployment": "data_center",
    "power_on_hours": 100,
    "temperature_celsius": 30,
    "duty_cycle": "24x7",
}


def test_nested_input_and_output():
    inp = ClassifierInput(
        readings={**NULL_READINGS, "smart_5": 3},
        context=CONTEXT,
    )
    assert inp.readings.smart_5 == 3

    out = ClassifierOutput(
        health_status="At_Risk",
        failure_category="interface_path",
        triggered_attributes=[199],
        confidence=0.9,
        rationale="SMART 199 raw 9 reaches the warning threshold of 5.",
    )
    assert out.health_status == HealthStatus.AT_RISK


def test_invalid_values_are_rejected():
    try:
        ClassifierInput(
            readings={**NULL_READINGS, "smart_5": -1},
            context=CONTEXT,
        )
        raise AssertionError("negative SMART raw value was accepted")
    except ValidationError:
        pass

    try:
        ClassifierOutput(
            health_status="Healthy",
            failure_category="none",
            triggered_attributes=[199],
            confidence=0.9,
            rationale="A valid-looking explanation for this check.",
        )
        raise AssertionError("Healthy with a trigger was accepted")
    except ValidationError:
        pass


def test_extractor_validator_and_reporter_rules():
    complete = ExtractorOutput(
        drive_id="DRV-1",
        readings={f"smart_{id}": 0 for id in (5, 187, 188, 191, 197, 199)},
        missing_attributes=[],
        parse_status="complete",
    )
    assert complete.parse_status.value == "complete"

    passed = ValidatorOutput(
        verdict="PASS",
        violations=[],
        corrected_health_status="Healthy",
    )
    assert passed.verdict.value == "PASS"

    report = ReporterOutput(
        recommended_action="CHECK_INTERFACE",
        urgency="SOON",
        root_cause="SMART 199 = 14 points at the data path.",
        next_steps=["Reseat the cable."],
    )
    assert report.recommended_action == Action.CHECK_INTERFACE


def test_raw_threshold_boundaries():
    cases = (
        (5, 4, OK),
        (5, 5, WARNING),
        (5, 8, WARNING),
        (5, 9, CRITICAL),
        (187, 0, OK),
        (187, 1, WARNING),
        (187, 99, WARNING),
        (187, 100, CRITICAL),
        (188, 499, OK),
        (188, 500, WARNING),
        (191, 19, OK),
        (191, 20, WARNING),
        (197, 4, OK),
        (197, 5, WARNING),
        (199, 4, OK),
        (199, 5, WARNING),
    )
    for smart_id, raw, expected in cases:
        assert attribute_level(smart_id, raw) == expected


def test_policy_outcomes_and_actions():
    healthy = evaluate_readings(SmartReadings(smart_5=0))
    assert healthy.health_status == HealthStatus.HEALTHY

    warning = evaluate_readings(SmartReadings(smart_188=900, smart_191=45))
    assert warning.health_status == HealthStatus.CRITICAL
    assert warning.failure_category == FailureCategory.MULTIPLE_FAILURES

    crc_only = evaluate_readings(SmartReadings(smart_199=50))
    assert crc_only.health_status == HealthStatus.AT_RISK
    assert crc_only.failure_category == FailureCategory.INTERFACE_PATH

    action, urgency = reference_action(
        HealthStatus.CRITICAL,
        FailureCategory.MULTIPLE_FAILURES,
    )
    assert (action, urgency) == (
        Action.REPLACE_IMMEDIATELY,
        Urgency.URGENT,
    )


def test_audit_violation_codes():
    readings = SmartReadings(smart_5=12)
    candidate = Assessment(
        health_status="At_Risk",
        failure_category="media_degradation",
        triggered_attributes=[],
    )
    violations = audit_assessment(readings, candidate)
    assert ViolationCode.MISSED_ATTRIBUTE in violations
    assert ViolationCode.WRONG_HEALTH_STATUS in violations


def test_rules_render_from_yaml():
    text = prompt_globals()
    assert "1 | Retired Sectors" not in text["rules_table"]
    assert "SMART 187" in text["interpretation"]
    assert "REPLACE_IMMEDIATELY" in text["action_table"]
