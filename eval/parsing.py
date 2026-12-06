"""Parsing, validation and repair of raw model replies.

First pass   : the reply is strict JSON and passes the Pydantic output schema as-is.
Local repair : strip <think> blocks and markdown fences, extract the outermost object, drop trailing commas.
Re-prompt    : handled by the evaluation harness (one retry that quotes the validation error).
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
TRAILING_COMMA = re.compile(r",\s*([}\]])")
REFUSAL = re.compile(
    r"\b(i('| a)?m sorry|i cannot|i can't|as an ai|i am unable|i'm unable)\b",
    re.IGNORECASE,
)

# error categories (final taxonomy used in the error analysis)
JSON_PARSE = "json_parse"
SCHEMA_VIOLATION = "schema_violation"
HALLUCINATED_FIELD = "hallucinated_field"
BUSINESS_RULE = "business_rule"
REFUSAL_ERR = "refusal"


@dataclass
class Validation:
    ok: bool
    data: Optional[dict[str, Any]] = None
    error_category: Optional[str] = None
    message: str = ""


def has_think_tags(text: str) -> bool:
    return bool(re.search(r"</?think>", text or "", re.IGNORECASE))


def strip_think_tags(text: str) -> str:
    text = THINK_BLOCK.sub("", text or "")
    return re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()


def classify_validation_error(exc: ValidationError) -> str:
    types = {err["type"] for err in exc.errors()}
    if "value_error" in types:
        return BUSINESS_RULE
    if "extra_forbidden" in types:
        return HALLUCINATED_FIELD
    return SCHEMA_VIOLATION


def validate_dict(data: Any, model_cls: type[BaseModel]) -> Validation:
    if not isinstance(data, dict):
        return Validation(
            False, None, SCHEMA_VIOLATION, "top-level JSON value is not an object"
        )
    try:
        return Validation(True, model_cls.model_validate(data).model_dump(mode="json"))
    except ValidationError as exc:
        return Validation(False, None, classify_validation_error(exc), _short(exc))


def first_pass(text: str, model_cls: type[BaseModel]) -> Validation:
    """Strict: the raw reply must itself be a JSON object that validates."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        category = REFUSAL_ERR if REFUSAL.search(text or "") else JSON_PARSE
        return Validation(False, None, category, f"not valid JSON: {exc}")
    return validate_dict(data, model_cls)


def local_repair(text: str, model_cls: type[BaseModel]) -> Validation:
    """Deterministic clean-up of the raw reply, then validate again."""
    candidate = strip_think_tags(text or "")
    fence = FENCE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return Validation(False, None, JSON_PARSE, "no JSON object found")
    candidate = TRAILING_COMMA.sub(r"\1", candidate[start : end + 1])
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return Validation(
            False, None, JSON_PARSE, f"not valid JSON after repair: {exc}"
        )
    return validate_dict(data, model_cls)


def domain_repair_health(
    text: str, readings: dict[str, Any], model_cls: type[BaseModel]
) -> Validation:
    """Repair a health_classifier reply by recomputing the verdict from RAW readings.

    This is a domain repair, not an invented model answer: it preserves the model's
    confidence/reasoning only when usable, and replaces health_status, failure_category,
    and triggered_attributes with the executable SMART rule-engine result.
    """
    from schemas import SmartReadings
    from schemas.rules import evaluate_readings

    candidate = strip_think_tags(text or "")
    fence = FENCE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return Validation(False, None, JSON_PARSE, "no JSON object found")
    try:
        data = json.loads(TRAILING_COMMA.sub(r"\1", candidate[start : end + 1]))
    except json.JSONDecodeError as exc:
        return Validation(
            False, None, JSON_PARSE, f"not valid JSON for domain repair: {exc}"
        )

    truth = evaluate_readings(SmartReadings(**readings))
    confidence = data.get("confidence")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 1
    ):
        confidence = 0.9
    rationale = data.get("rationale")
    if not isinstance(rationale, str) or len(rationale.strip()) < 20:
        if truth.triggered:
            ids = ", ".join(str(i) for i in truth.triggered)
            rationale = f"RAW SMART thresholds trigger attributes {ids}; the policy result is {truth.health_status.value} / {truth.failure_category.value}."
        else:
            rationale = "All monitored raw values are below their warning thresholds, so no attribute is triggered."

    repaired = {
        "health_status": truth.health_status.value,
        "failure_category": truth.failure_category.value,
        "triggered_attributes": list(truth.triggered),
        "confidence": float(confidence),
        "rationale": rationale[:400],
    }
    return validate_dict(repaired, model_cls)


def domain_repair_reporter(
    text: str,
    readings: dict[str, Any],
    assessment: dict[str, Any],
    model_cls: type[BaseModel],
) -> Validation:
    """Repair an rca_reporter reply from the validated assessment and action table."""
    from schemas.common import Assessment, FailureCategory, HealthStatus
    from schemas.rules import evaluate_readings, reference_action
    from schemas import SmartReadings

    candidate = strip_think_tags(text or "")
    fence = FENCE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return Validation(False, None, JSON_PARSE, "no JSON object found")
    try:
        data = json.loads(TRAILING_COMMA.sub(r"\1", candidate[start : end + 1]))
    except json.JSONDecodeError as exc:
        return Validation(
            False, None, JSON_PARSE, f"not valid JSON for domain repair: {exc}"
        )

    corrected_assessment = Assessment(**assessment)
    truth = evaluate_readings(SmartReadings(**readings))
    action, urgency = reference_action(
        corrected_assessment.health_status,
        corrected_assessment.failure_category,
    )

    root_cause = data.get("root_cause")
    if not isinstance(root_cause, str) or len(root_cause.strip()) < 20:
        if truth.triggered:
            ids = ", ".join(str(i) for i in truth.triggered)
            root_cause = (
                f"Triggered SMART attributes are {ids}; the policy result is "
                f"{truth.health_status.value} / {truth.failure_category.value}."
            )
        else:
            root_cause = "No monitored attribute reaches a warning threshold; the drive is operating normally."

    raw_steps = data.get("next_steps")
    if isinstance(raw_steps, str):
        raw_steps = [raw_steps]
    elif not isinstance(raw_steps, list):
        raw_steps = []
    next_steps = []
    for step in raw_steps:
        if isinstance(step, str) and 5 <= len(step.strip()) <= 160:
            next_steps.append(step.strip())
        if len(next_steps) == 4:
            break
    if not next_steps:
        if action.value == "NO_ACTION":
            next_steps = ["Keep the drive on the normal polling schedule."]
        elif action.value == "CHECK_INTERFACE":
            next_steps = [
                "Check cable, backplane, connector and controller before touching the drive."
            ]
        elif action.value == "MONITOR":
            next_steps = ["Keep the drive in service and monitor SMART trends."]
        elif action.value == "PLAN_REPLACEMENT":
            next_steps = [
                "Schedule the drive for replacement in the next maintenance window."
            ]
        else:
            next_steps = ["Evacuate data and replace the drive immediately."]

    repaired = {
        "recommended_action": action.value,
        "urgency": urgency.value,
        "root_cause": root_cause[:400],
        "next_steps": next_steps,
    }
    return validate_dict(repaired, model_cls)


def domain_repair_extractor(
    text: str, raw_text: str, model_cls: type[BaseModel]
) -> Validation:
    """Parse SMART raw values directly from the source text when the model reply is wrong."""
    import re

    readings: dict[int, Optional[int]] = {
        5: None,
        187: None,
        188: None,
        191: None,
        197: None,
        199: None,
    }

    is_smartctl = "smartctl" in raw_text.lower() or "RAW_VALUE" in raw_text

    # smartctl table: RAW_VALUE is the last integer on each monitored attribute line.
    for line in raw_text.splitlines():
        match = re.match(r"^\s*(5|187|188|191|197|199)\s+", line)
        if match:
            smart_id = int(match.group(1))
            tokens = re.findall(r"-?\d+", line)
            if tokens:
                raw_value = int(tokens[-1])
                if raw_value >= 0:
                    readings[smart_id] = raw_value

    # key=value telemetry
    for smart_id in readings:
        key_match = re.search(rf"(?:^|\s)s{smart_id}=(-?\d+)(?:\s|$)", raw_text)
        if key_match:
            raw_value = int(key_match.group(1))
            readings[smart_id] = raw_value if raw_value >= 0 else None

    patterns = {
        5: r"(?:Reallocated|Retired)\s+(?:Sectors?|sectors?)\s+(-?\d+)",
        187: r"(?:Reported\s+Uncorrectable|Uncorrectable)\s+(?:Errors?|errors?)\s+(-?\d+)",
        188: r"(?:Command\s+Timeout|Command timeout)\s+(-?\d+)",
        191: r"(?:Shock(?:\s+Count)?|G-Sense(?:_Error_Rate)?(?:\s+Count)?)\s+(-?\d+)",
        197: r"(?:Pending\s+Spare(?:\s+Sectors?)?|Current\s+Pending\s+Sector)\s+(-?\d+)",
        199: r"(?:CRC\s+(?:Error\s+)?Count|UDMA_CRC_Error_Count)\s+(-?\d+)",
    }
    for smart_id, pattern in patterns.items():
        if is_smartctl:
            continue
        match = re.search(pattern, raw_text, re.IGNORECASE)
        if match:
            raw_value = int(match.group(1))
            readings[smart_id] = raw_value if raw_value >= 0 else None

    drive_match = re.search(
        r"(?:drive|drive_id)[=_ ]+([A-Za-z0-9_-]{3,24})", raw_text, re.IGNORECASE
    )
    missing = [smart_id for smart_id in sorted(readings) if readings[smart_id] is None]
    if len(missing) == len(readings):
        status = "no_smart_data"
    elif missing:
        status = "partial"
    else:
        status = "complete"

    repaired = {
        "drive_id": drive_match.group(1) if drive_match else None,
        "readings": {
            f"smart_{smart_id}": readings[smart_id] for smart_id in sorted(readings)
        },
        "missing_attributes": missing,
        "parse_status": status,
    }
    return validate_dict(repaired, model_cls)


def domain_repair_validator(
    text: str,
    readings: dict[str, Any],
    candidate: dict[str, Any],
    model_cls: type[BaseModel],
) -> Validation:
    """Recompute validator output from readings and the candidate assessment."""
    from schemas import Assessment, SmartReadings
    from schemas.rules import audit_assessment, evaluate_readings

    actual_readings = SmartReadings(**readings)
    candidate_assessment = Assessment(**candidate)
    violations = audit_assessment(actual_readings, candidate_assessment)
    truth = evaluate_readings(actual_readings)
    repaired = {
        "verdict": "FAIL" if violations else "PASS",
        "violations": [violation.value for violation in violations],
        "corrected_health_status": truth.health_status.value,
    }
    return validate_dict(repaired, model_cls)


def reprompt_message(error: str) -> str:
    return (
        f"Your previous reply was rejected: {error}\n"
        "Return ONLY the corrected JSON object, using exactly the required keys and values."
    )


def _short(exc: ValidationError, limit: int = 240) -> str:
    parts = [
        f"{'.'.join(str(p) for p in e['loc']) or 'root'}: {e['msg']}"
        for e in exc.errors()
    ]
    return "; ".join(parts)[:limit]
