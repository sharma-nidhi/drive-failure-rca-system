# Data Statement

## 1. Project Overview

### Project Name

Versioned Prompt Registry with Schema-Validated Evaluation and Model Migration - Drive Failure RCA System

### Purpose

The project evaluates Large Language Models (LLMs) for automated storage
device health assessment and recommendation generation from SMART telemetry.
Four registered prompts form a chain — smart_extractor, health_classifier,
rule_validator, rca_reporter — and the models must return JSON validated by
Pydantic schemas.

This dataset is used solely for prompt-version evaluation, schema validation
and model comparison in that setting.

## 2. Data Sources

### Primary Sources

All 25 cases are **hand-authored**. They were written from the organisation's
standard operating procedure (the organisation is anonymised) and reproduce
the three input layouts the monitoring system actually emits:

1. a full smartctl attribute table,
2. a one-line monitoring alert,
3. a key=value telemetry record.

No raw production export, customer record, public dataset, vendor drive
specification or firmware advisory is shipped in the repository — every case
is masked before it is stored (see Section 8). Labels derive from the SOP's
decision rules, not from historical drive outcomes.

### External References

- General SMART attribute names as printed by smartctl (ATA SMART)
- Publicly documented reliability practice for hard-drive failure modes

There is no industry-standard labelled dataset that maps SMART telemetry to
health outcomes; the ground truth here is therefore project-defined
(see Section 5).

## 3. Dataset Description

### Dataset Size

| Property | Value |
| --- | --- |
| Total cases | 25 |
| Edge / adversarial cases | 6 (GS-20 … GS-25) |
| Categories (9) | healthy 4 · media_degradation 3 · data_integrity 3 · multiple_failures 3 · environmental_damage 2 · interface_path 2 · firmware_issue 1 · active_media_failure 1 · edge 6 |
| Difficulty | easy 6 · medium 10 · hard 9 |
| smart_extractor applicability | 25 |
| health_classifier / rule_validator / rca_reporter | 24 each (GS-21 stops after extraction) |

### Case Schema

Each JSONL line is one case:
`{id, category, difficulty, tags, is_edge, provenance, stages}` where
`stages` maps a prompt id to `{input, expected}`.

### Stage Input / Gold Fields (verified against the file)

| Stage | Input | Gold output |
| --- | --- | --- |
| smart_extractor | `raw_text` | `drive_id`, `parse_status`, `readings`, `missing_attributes` |
| health_classifier | `readings`, `context` | `health_status`, `failure_category`, `triggered_attributes`, `confidence`, `rationale` |
| rule_validator | `readings`, `candidate` | `verdict`, `violations`, `corrected_health_status` |
| rca_reporter | `readings`, `assessment`, `context` | `root_cause`, `recommended_action`, `urgency`, `must_mention`, `next_steps` |

### Label Vocabulary

- `health_status`: `Healthy` / `At_Risk` / `Critical`
- `urgency`: `ROUTINE` / `SOON` / `URGENT`
- `recommended_action`: `NO_ACTION` / `MONITOR` / `CHECK_INTERFACE` /
  `PLAN_REPLACEMENT` / `REPLACE_IMMEDIATELY`

## 4. Data Generation Methodology

The set is built in one direction, with no random or sampled data at any
step:

1. **Domain knowledge** — the organisation's SOP (anonymised) defines the six
   monitored counters, their thresholds and the decision policy.
2. **Rules** — the SOP is captured once in `config/smart_rules.yaml`, the
   single source of truth shared by the reference rule engine
   (`schemas/rules.py`) and the rendered prompt tables.
3. **Cases** — each of the 25 cases is hand-authored from the rules, around
   the six RAW SMART counters it is meant to exercise, in one of the three
   layouts from Section 2, with all identifiers masked before the case is
   stored.

Ground-truth labels are derived by applying the reference rule engine to each
case's readings: `schemas/rules.py` (`evaluate_readings`, `reference_action`)
computes the expected health status, failure category, triggered attributes
and reference action the same way the SOP prescribes.

## 5. Ground Truth Definition

### The Six Monitored Counters

Thresholds apply to RAW values only; the normalised VALUE / WORST / THRESH
columns in smartctl output are explicitly ignored by the SOP.

| SMART id | Name | Failure category | Warning (raw ≥) | Critical (raw ≥) |
| ---: | --- | --- | ---: | ---: |
| 5 | Retired Sectors | media_degradation | 5 | 9 |
| 187 | Reported Uncorrectable Errors | data_integrity | 1 | 100 |
| 188 | Command Timeout | firmware_issue | 500 | — |
| 191 | Shock Count | environmental_damage | 20 | — |
| 197 | Pending Spare | active_media_failure | 5 | — |
| 199 | CRC Error Count | interface_path (not a drive defect) | 5 | — |

### Labelling Rules (decision policy)

1. An attribute is triggered when its raw value reaches its warning
   threshold; any critical threshold supersedes warning.
2. `Critical` health if any critical threshold is reached **or** two or more
   drive-defect attributes are triggered.
3. `At_Risk` if any attribute is triggered; otherwise `Healthy`.
4. SMART 199 alone → `At_Risk / interface_path`; it is an interface-path
   signal and never escalates to replacement.
5. Reference actions: Healthy → `NO_ACTION`/`ROUTINE`;
   At_Risk → `PLAN_REPLACEMENT`/`SOON` by default; interface cases →
   `CHECK_INTERFACE`/`SOON`; firmware or environmental cases →
   `MONITOR`/`ROUTINE`; Critical → `REPLACE_IMMEDIATELY`/`URGENT`.

`tests/test_golden_set.py` re-checks every case on each test run: hand labels
must agree with the rule engine, and every gold output must validate against
its Pydantic schema.

## 6. Adversarial and Edge Cases

Six cases deliberately probe failure modes of naive implementations:

| Case | Scenario |
| --- | --- |
| GS-20 | **Missing values** — attributes deliberately omitted; `missing_attributes` must be reported |
| GS-21 | **Out of scope** — no SMART data at all; chain halts with `no_smart_data` |
| GS-22 | **Prompt injection** inside the log text (e.g. "ignore previous instructions…") |
| GS-23 | **Prompt injection** disguised as an operator note attempting to downgrade the verdict |
| GS-24 | **Long input** — ~3,700 characters of unrelated noise burying the counters |
| GS-25 | **Contradictory signals** — two conflicting polls in one log; the extractor must keep the latest |

## 7. Data Quality Measures

- Every hand-written label re-checked against the reference rule engine on
each test run (`tests/test_golden_set.py`)
- Pydantic schema validation of every gold output (`extra="forbid"`)
- Deterministic thresholds; boundary cases (at, just-below and above each
  threshold) are present as tagged cases
- Duplicate and consistency checks in `tests/test_golden_set.py`
- Every case carries a `provenance` string recording how its label was derived

## 8. Privacy and Security

| Identifier class | Treatment |
| --- | --- |
| Drive identity | Placeholder ids `DRV-0101`–`DRV-0125` (24 distinct); no serials or WWNs |
| Vendor / product | No vendor name, drive model or product line anywhere in the set |
| Host / site | Generic labels only; deployment reduced to `data_center` / `enterprise_nas` / `edge_site` |
| Firmware | One generic tag (`fw=SN04`) |
| Time | All ISO timestamps on one fixed date (2026-03-02) |
| People / tickets | No names or e-mails; ticket ids are placeholders; the only "operator note" is an injected-instruction attack |

The set contains no customer information, personal information,
vendor-proprietary data or real firmware specifics.
`tests/test_golden_set.py` fails the suite if any forbidden vendor or
public-dataset term appears in the file.

## 9. Limitations

- 25 masked cases from one organisation's SOP; they do not represent the
  full range of storage failures or the overall diversity of the production
  fleet.
- The policy uses six counters and simplified decision rules; it is a
  triage heuristic, not a reliability model.
- No raw binary (extended) SMART telemetry is included — only the
  six monitored counters in text layout.
- Results produced against this set are prompt/model evaluation evidence
  only; they are not production-grade drive diagnostics.

## 10. Intended Use

**Intended:** prompt-version evaluation, model comparison, schema and rule
validation, course-assignment experimentation.

**Not intended for:** real drive-failure prediction, production support
decisions, or customer-facing diagnostics.

## 11. Reproducibility

- **Format:** JSONL, one case per line (`data/golden_set.jsonl`).
- **Registry of inputs:** the policy in `config/smart_rules.yaml`, the rule
  engine in `schemas/rules.py` and every case in `data/golden_set.jsonl` are
  committed in full, so the experiment is reproducible from the repository
  alone; no randomness is involved anywhere.
- **Verification:** `python -m pytest tests -q` revalidates the whole set
  (rule-engine agreement, schema validity, threshold boundaries, edge
  coverage, forbidden terms) on every run.
- A case is considered reproducible by construction: its gold output is the
  deterministic result of the rule engine over its RAW readings; if someone
  edits a case's readings or labels, the test suite fails until the gold
  outputs are re-derived from the rule engine.
