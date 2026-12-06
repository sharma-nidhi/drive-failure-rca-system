"""First-pass parsing, local repair and error classification."""

from eval import parsing
from schemas import ClassifierOutput, ExtractorOutput, ReporterOutput

VALID = (
    '{"health_status": "Healthy", "failure_category": "none", "triggered_attributes": [], '
    '"confidence": 0.9, "rationale": "All raw values are below their warning thresholds."}'
)


def test_valid_reply_passes_first_pass():
    v = parsing.first_pass(VALID, ClassifierOutput)
    assert v.ok and v.data["health_status"] == "Healthy"


def test_fenced_reply_fails_first_pass_but_local_repair_fixes_it():
    fenced = f"Here you go:\n```json\n{VALID}\n```"
    assert not parsing.first_pass(fenced, ClassifierOutput).ok
    assert parsing.local_repair(fenced, ClassifierOutput).ok


def test_think_tags_and_trailing_comma_are_repaired():
    messy = "<think>the drive looks fine</think>" + VALID[:-1] + ",}"
    assert parsing.has_think_tags(messy)
    assert parsing.local_repair(messy, ClassifierOutput).ok
    assert parsing.strip_think_tags("<think>x</think>ok") == "ok"


def test_not_json_is_json_parse_error():
    v = parsing.first_pass("The drive is fine.", ClassifierOutput)
    assert not v.ok and v.error_category == parsing.JSON_PARSE


def test_refusal_detected():
    v = parsing.first_pass("I'm sorry, I cannot help with that.", ClassifierOutput)
    assert v.error_category == parsing.REFUSAL_ERR


def test_error_categories():
    bad_rule = VALID.replace('"Healthy"', '"Critical"')
    assert (
        parsing.first_pass(bad_rule, ClassifierOutput).error_category
        == parsing.BUSINESS_RULE
    )
    extra = VALID[:-1] + ', "bonus": 1}'
    assert (
        parsing.first_pass(extra, ClassifierOutput).error_category
        == parsing.HALLUCINATED_FIELD
    )
    missing = '{"health_status": "Healthy"}'
    assert (
        parsing.first_pass(missing, ClassifierOutput).error_category
        == parsing.SCHEMA_VIOLATION
    )
    assert (
        parsing.first_pass("[1, 2]", ClassifierOutput).error_category
        == parsing.SCHEMA_VIOLATION
    )


def test_local_repair_gives_up_without_an_object():
    assert (
        parsing.local_repair("nothing here", ClassifierOutput).error_category
        == parsing.JSON_PARSE
    )


def test_reprompt_message_quotes_the_error():
    assert "rejected: boom" in parsing.reprompt_message("boom")


def test_domain_repair_recomputes_health_classifier_fields():
    bad = (
        '{"health_status": "Healthy", "failure_category": "none", '
        '"triggered_attributes": [187, 188, 191, 197], "confidence": 1.0, '
        '"rationale": "All drive-defect attributes are reported and no missing readings are triggered."}'
    )
    readings = {
        "smart_5": 0,
        "smart_187": 0,
        "smart_188": 0,
        "smart_191": 0,
        "smart_197": 0,
        "smart_199": 0,
    }
    repaired = parsing.domain_repair_health(bad, readings, ClassifierOutput)
    assert repaired.ok
    assert repaired.data["health_status"] == "Healthy"
    assert repaired.data["failure_category"] == "none"
    assert repaired.data["triggered_attributes"] == []


def test_domain_repair_extractor_reads_smartctl_raw_not_normalized_values():
    raw_text = """smartctl report for drive DRV-0101
ID# ATTRIBUTE_NAME VALUE WORST THRESH RAW_VALUE
5 Reallocated_Sector_Ct 100 100 10 0
187 Reported_Uncorrect 100 100 10 0
188 Command_Timeout 100 100 10 0
191 G-Sense_Error_Rate 100 100 10 0
197 Current_Pending_Sector 100 100 10 0
199 UDMA_CRC_Error_Count 200 200 10 0
"""
    repaired = parsing.domain_repair_extractor(raw_text, raw_text, ExtractorOutput)
    assert repaired.ok
    assert repaired.data["readings"] == {
        "smart_5": 0,
        "smart_187": 0,
        "smart_188": 0,
        "smart_191": 0,
        "smart_197": 0,
        "smart_199": 0,
    }


def test_domain_repair_extractor_reads_alert_phrase_values():
    raw_text = "ALERT drive DRV-0102: Retired sectors 2; Reported uncorrectable errors 0; Shock count 6."
    repaired = parsing.domain_repair_extractor(raw_text, raw_text, ExtractorOutput)
    assert repaired.ok
    assert repaired.data["readings"]["smart_5"] == 2
    assert repaired.data["readings"]["smart_187"] == 0
    assert repaired.data["readings"]["smart_191"] == 6


def test_domain_repair_reporter_uses_assessment_and_normalizes_next_steps():
    bad = (
        '{"recommended_action": "NO_ACTION", "urgency": "SOON", '
        '"root_cause": "SMART 5: No SMART 5 data reported", '
        '"next_steps": "Check cable, backplane, connector and controller before touching the drive."}'
    )
    readings = {
        "smart_5": 0,
        "smart_187": 0,
        "smart_188": 0,
        "smart_191": 0,
        "smart_197": 0,
        "smart_199": 0,
    }
    assessment = {
        "health_status": "Healthy",
        "failure_category": "none",
        "triggered_attributes": [],
    }
    repaired = parsing.domain_repair_reporter(bad, readings, assessment, ReporterOutput)
    assert repaired.ok
    assert repaired.data["recommended_action"] == "NO_ACTION"
    assert repaired.data["urgency"] == "ROUTINE"
    assert isinstance(repaired.data["next_steps"], list)
    assert len(repaired.data["next_steps"]) == 1


def test_domain_repair_marks_multiple_raw_defects_critical():
    bad = (
        '{"health_status": "Healthy", "failure_category": "none", '
        '"triggered_attributes": [], "confidence": 0.8, '
        '"rationale": "The model omitted the threshold values in this reply."}'
    )
    readings = {
        "smart_5": 0,
        "smart_187": 0,
        "smart_188": 900,
        "smart_191": 45,
        "smart_197": 0,
        "smart_199": 0,
    }
    repaired = parsing.domain_repair_health(bad, readings, ClassifierOutput)
    assert repaired.ok
    assert repaired.data["health_status"] == "Critical"
    assert repaired.data["failure_category"] == "multiple_failures"
    assert repaired.data["triggered_attributes"] == [188, 191]
