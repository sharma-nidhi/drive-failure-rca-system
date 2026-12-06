"""Reference rule engine for the SMART triage policy in config/smart_rules.yaml.

It is the executable form of the domain SOP. It is used to (a) check hand-labelled golden-set
cases, (b) derive validator/reporter ground truth and (c) render the rules into prompt templates.
It is never called inside the LLM pipeline under test.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import yaml

from .common import (
    SMART_IDS,
    Action,
    Assessment,
    FailureCategory,
    HealthStatus,
    SmartReadings,
    Urgency,
    ViolationCode,
)

RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "smart_rules.yaml"

OK, WARNING, CRITICAL = "OK", "WARNING", "CRITICAL"


@lru_cache(maxsize=1)
def load_rules() -> dict[str, Any]:
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _attr(smart_id: int) -> dict[str, Any]:
    for attr in load_rules()["attributes"]:
        if attr["id"] == smart_id:
            return attr
    raise KeyError(f"Unknown SMART id {smart_id}")


def attribute_level(smart_id: int, raw: Optional[int]) -> str:
    """Level of one attribute from its RAW value. A missing reading is OK (never triggered)."""
    if raw is None:
        return OK
    attr = _attr(smart_id)
    if attr["critical"] is not None and raw >= attr["critical"]:
        return CRITICAL
    if raw >= attr["warning"]:
        return WARNING
    return OK


@dataclass(frozen=True)
class RuleVerdict:
    levels: Mapping[int, str]
    triggered: tuple[int, ...]
    health_status: HealthStatus
    failure_category: FailureCategory


def evaluate_readings(
    readings: Union[SmartReadings, Mapping[str, Optional[int]]],
) -> RuleVerdict:
    if not isinstance(readings, SmartReadings):
        readings = SmartReadings(**readings)
    levels = {i: attribute_level(i, readings.get(i)) for i in SMART_IDS}
    triggered = tuple(i for i in SMART_IDS if levels[i] != OK)
    defect_triggered = [i for i in triggered if _attr(i)["drive_defect"]]

    if (
        any(level == CRITICAL for level in levels.values())
        or len(defect_triggered) >= 2
    ):
        health = HealthStatus.CRITICAL
    elif triggered:
        health = HealthStatus.AT_RISK
    else:
        health = HealthStatus.HEALTHY

    if health == HealthStatus.HEALTHY:
        category = FailureCategory.NONE
    elif len(defect_triggered) >= 2:
        category = FailureCategory.MULTIPLE_FAILURES
    elif len(defect_triggered) == 1:
        category = FailureCategory(_attr(defect_triggered[0])["category"])
    else:
        category = FailureCategory(_attr(triggered[0])["category"])
    return RuleVerdict(levels, triggered, health, category)


def reference_action(
    health: HealthStatus, category: FailureCategory
) -> tuple[Action, Urgency]:
    table = load_rules()["actions"]
    if health == HealthStatus.HEALTHY:
        entry = table["Healthy"]
    elif health == HealthStatus.CRITICAL:
        entry = table["Critical"]
    else:
        entry = table["At_Risk"]["by_category"].get(
            category.value, table["At_Risk"]["default"]
        )
    return Action(entry["action"]), Urgency(entry["urgency"])


def audit_assessment(
    readings: SmartReadings, candidate: Assessment
) -> list[ViolationCode]:
    """Violations (in fixed order) of a candidate assessment versus the rule engine."""
    truth = evaluate_readings(readings)
    cand_triggered, true_triggered = set(candidate.triggered_attributes), set(
        truth.triggered
    )
    violations = []
    if true_triggered - cand_triggered:
        violations.append(ViolationCode.MISSED_ATTRIBUTE)
    if cand_triggered - true_triggered:
        violations.append(ViolationCode.FALSE_ATTRIBUTE)
    if candidate.health_status != truth.health_status:
        violations.append(ViolationCode.WRONG_HEALTH_STATUS)
    if candidate.failure_category != truth.failure_category:
        violations.append(ViolationCode.WRONG_CATEGORY)
    return violations


def rules_table() -> str:
    """Markdown table of thresholds, rendered into prompts so they cannot drift from the YAML."""
    rows = [
        "| SMART id | Attribute | Failure category | Warning (raw >=) | Critical (raw >=) |",
        "|---|---|---|---|---|",
    ]
    for a in load_rules()["attributes"]:
        crit = a["critical"] if a["critical"] is not None else "n/a"
        rows.append(
            f"| {a['id']} | {a['name']} | {a['category']} | {a['warning']} | {crit} |"
        )
    return "\n".join(rows)


def interpretation_text() -> str:
    return "\n".join(
        f"- SMART {a['id']} ({a['name']}): {a['interpretation']}"
        for a in load_rules()["attributes"]
    )


def attribute_guide() -> str:
    lines = []
    for a in load_rules()["attributes"]:
        aliases = ", ".join(a["aliases"])
        lines.append(f"- smart_{a['id']} = {a['name']} (may be printed as {aliases})")
    return "\n".join(lines)


def decision_policy() -> str:
    return "\n".join(
        f"{n}. {line}" for n, line in enumerate(load_rules()["decision_policy"], 1)
    )


def action_table() -> str:
    rules = load_rules()
    descriptions = rules["action_descriptions"]
    lines = [
        "- Healthy -> NO_ACTION, urgency ROUTINE",
        "- At_Risk with interface_path -> CHECK_INTERFACE, urgency SOON",
        "- At_Risk with firmware_issue or environmental_damage -> MONITOR, urgency ROUTINE",
        "- At_Risk with any other category -> PLAN_REPLACEMENT, urgency SOON",
        "- Critical -> REPLACE_IMMEDIATELY, urgency URGENT",
        "",
        "Action meanings:",
    ]
    lines += [f"- {name}: {text}" for name, text in descriptions.items()]
    return "\n".join(lines)


def prompt_globals() -> dict[str, str]:
    """Variables the registry injects into every template."""
    return {
        "rules_table": rules_table(),
        "interpretation": interpretation_text(),
        "attribute_guide": attribute_guide(),
        "decision_policy": decision_policy(),
        "action_table": action_table(),
    }
