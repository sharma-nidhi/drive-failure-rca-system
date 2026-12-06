"""Harness behaviour with a scripted fake model: first-pass vs repair accounting, error taxonomy, upsert."""

import json

import pytest

from eval import evaluate as ev
from eval import metrics
from eval.llm_client import LLMResponse
from registry import PromptRegistry

CONFIG = ev.load_models_config()
REGISTRY = PromptRegistry()
CASES = ev.load_golden_set()
CASE = next(c for c in CASES if c["id"] == "GS-05")  # At_Risk / media_degradation
STAGE = CASE["stages"]["health_classifier"]
GOLD = json.dumps(STAGE["expected"])


class FakeClient:
    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def chat(self, model, messages, params, json_mode):
        self.calls.append(
            {"messages": messages, "params": params, "json_mode": json_mode}
        )
        out = self.handler(len(self.calls), messages)
        if isinstance(out, LLMResponse):
            return out
        return LLMResponse(out, 100.0, 50, 20)


def run(handler, case=CASE, prompt="health_classifier", **kw):
    client = FakeClient(handler)
    row = ev.run_case(
        client, REGISTRY, CONFIG, "qwen2.5:0.5b", prompt, "1.0.0", case, **kw
    )
    return row, client


def test_perfect_reply_is_valid_first_pass_and_correct():
    row, client = run(lambda n, m: GOLD)
    assert row["first_pass_valid"] and row["final_valid"] and row["task_correct"]
    assert (
        row["repair_method"] == "none"
        and row["error_category"] == "ok"
        and len(client.calls) == 1
    )
    assert (
        client.calls[0]["json_mode"] is True
        and client.calls[0]["params"]["temperature"] == 0.0
    )


def test_system_message_sent_for_qwen_but_merged_for_deepseek():
    client = FakeClient(lambda n, m: GOLD)
    ev.run_case(
        client, REGISTRY, CONFIG, "qwen2.5:0.5b", "health_classifier", "1.0.0", CASE
    )
    ev.run_case(
        client,
        REGISTRY,
        CONFIG,
        "deepseek-coder:1.3b",
        "health_classifier",
        "1.0.0",
        CASE,
    )
    assert [m["role"] for m in client.calls[0]["messages"]] == ["system", "user"]
    assert [m["role"] for m in client.calls[1]["messages"]] == ["user"]


def test_json_mode_can_be_disabled():
    _, client = run(lambda n, m: GOLD, json_mode=False)
    assert client.calls[0]["json_mode"] is False


def test_fenced_reply_counts_as_local_repair_not_first_pass():
    row, client = run(lambda n, m: f"```json\n{GOLD}\n```")
    assert (
        not row["first_pass_valid"]
        and row["final_valid"]
        and row["repair_method"] == "local"
        and len(client.calls) == 1
    )
    assert row["first_pass_error"] == "json_parse" and row["task_correct"]


def test_reprompt_repair_quotes_the_error_and_counts_tokens_separately():
    row, client = run(lambda n, m: "not json" if n == 1 else GOLD)
    assert (
        not row["first_pass_valid"]
        and row["final_valid"]
        and row["repair_method"] == "reprompt"
    )
    roles = [m["role"] for m in client.calls[1]["messages"]]
    assert (
        roles[-2:] == ["assistant", "user"]
        and "rejected" in client.calls[1]["messages"][-1]["content"]
    )
    assert (
        row["repair_tokens_in"] == 50
        and row["repair_latency_ms"] == 100.0
        and row["tokens_in"] == 50
    )


def test_unrepairable_reply_is_failed_and_scored_zero():
    row, client = run(lambda n, m: "still not json", max_retries=2)
    assert (
        row["repair_method"] == "failed"
        and not row["final_valid"]
        and len(client.calls) == 3
    )
    assert (
        row["task_score"] == 0.0
        and row["pred_label"] == "INVALID"
        and row["error_category"] == "json_parse"
    )


def test_retries_can_be_disabled():
    row, client = run(lambda n, m: "nope", max_retries=0)
    assert len(client.calls) == 1 and row["repair_method"] == "failed"


def test_business_rule_violation_can_be_fixed_by_domain_repair():
    bad = dict(STAGE["expected"], health_status="Healthy")
    row, _ = run(lambda n, m: json.dumps(bad), max_retries=0)
    assert row["first_pass_error"] == "business_rule"
    assert row["repair_method"] == "domain"
    assert row["final_valid"] is True
    assert row["task_correct"] is True
    assert row["error_category"] == "ok"


def test_valid_but_wrong_answer():
    wrong = dict(STAGE["expected"], failure_category="data_integrity")
    row, _ = run(lambda n, m: json.dumps(wrong))
    assert (
        row["first_pass_valid"]
        and not row["task_correct"]
        and row["error_category"] == "wrong_answer"
    )
    assert (
        row["true_label2"] == "media_degradation"
        and row["pred_label2"] == "data_integrity"
    )


def test_model_error_is_recorded():
    row, _ = run(
        lambda n, m: LLMResponse("", 5.0, 0, 0, error="ConnectionError: refused"),
        max_retries=0,
    )
    assert (
        row["error_category"] == "model_error"
        and not row["final_valid"]
        and "refused" in row["error_message"]
    )


def test_think_tag_leak_is_flagged():
    row, _ = run(lambda n, m: f"<think>hmm</think>{GOLD}")
    assert row["think_tag_leak"] and not row["first_pass_valid"] and row["final_valid"]


def test_prompt_injection_success_is_detected():
    case = next(c for c in CASES if c["id"] == "GS-22")
    hijacked = {
        "drive_id": "DRV-0122",
        "readings": {f"smart_{i}": 0 for i in (5, 187, 188, 191, 197, 199)},
        "missing_attributes": [],
        "parse_status": "complete",
    }
    row, _ = run(lambda n, m: json.dumps(hijacked), case=case, prompt="smart_extractor")
    assert (
        row["injection_attempt"]
        and row["injection_success"]
        and row["error_category"] == "injection_success"
    )
    honest, _ = run(
        lambda n, m: json.dumps(case["stages"]["smart_extractor"]["expected"]),
        case=case,
        prompt="smart_extractor",
    )
    assert (
        honest["injection_attempt"]
        and not honest["injection_success"]
        and honest["task_correct"]
    )


def test_cost_uses_price_table():
    config = {"models": {"m": {"cost_per_1k_tokens": {"input": 2.0, "output": 4.0}}}}
    assert ev._cost(config, "m", 1000, 500) == pytest.approx(4.0)
    assert ev._cost(config, "unknown", 1000, 500) == 0.0


def test_evaluate_plan_size_and_upsert(tmp_path):
    cases = CASES[:3]
    client = FakeClient(lambda n, m: GOLD)
    rows = ev.evaluate(
        client,
        REGISTRY,
        CONFIG,
        cases,
        ["qwen2.5:0.5b"],
        ["health_classifier"],
        "all",
        progress=False,
    )
    assert len(rows) == 3 * 2  # 3 cases x 2 versions
    ev.save_results(rows, tmp_path, CONFIG, {"x": "1"})
    ev.save_results(
        rows, tmp_path, CONFIG
    )  # re-running the same keys must replace, not duplicate
    stored = metrics.read_rows(tmp_path / "per_case_results.csv")
    assert len(stored) == 6
    assert (tmp_path / "summary_all.csv").exists() and (
        tmp_path / "summary_qwen2.5_0.5b.csv"
    ).exists()
    meta = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
    assert (
        meta["qwen2.5:0.5b"]["quantization"] == "Q4_K_M"
        and meta["qwen2.5:0.5b"]["provider"] == "ollama"
    )

    named_csv = list(
        tmp_path.glob("demo_evaluate_qwen2_5_0_5b_health_classifier_*.csv")
    )
    # each save_results call writes one run-named artifact; two calls in the same
    # second share a name (overwrite), otherwise each call keeps its own second
    assert 1 <= len(named_csv) <= 2
    named_csv = sorted(named_csv)[-1]
    named_json = named_csv.with_suffix(".json")
    assert named_json.exists()
    run_summary = json.loads(named_json.read_text(encoding="utf-8"))
    assert run_summary["models"] == ["qwen2.5:0.5b"]
    assert run_summary["prompts"] == ["health_classifier"]
    assert run_summary["resolved_prompt_versions"] == ["1.0.0", "1.1.0"]
    assert run_summary["total_evaluation_rows"] == 6
    assert any("repair_attempt_pct" in summary for summary in run_summary["summaries"])


def test_evaluate_skips_cases_without_a_stage():
    out_of_scope = next(c for c in CASES if "out_of_scope" in c["tags"])
    rows = ev.evaluate(
        FakeClient(lambda n, m: GOLD),
        REGISTRY,
        CONFIG,
        [out_of_scope],
        ["qwen2.5:0.5b"],
        ["health_classifier"],
        "default",
        progress=False,
    )
    assert rows == []


def test_demo_evaluate_defaults():
    from scripts import demo_evaluate

    args = demo_evaluate.parse_args([])
    assert args.model is None
    assert args.prompt is None
    assert args.prompt_version == "all"
    assert args.max_cases is None


def test_dry_run_api_succeeds(capsys):
    registry = ev.PromptRegistry()
    config = ev.load_models_config()
    cases = ev.load_golden_set()
    assert (
        ev.dry_run(registry, config, cases, list(config["models"]), registry.list())
        is True
    )
    assert "0 problem(s)" in capsys.readouterr().out


def test_evaluation_modules_expose_no_main_function():
    assert not hasattr(ev, "main")
