"""Cross-model analysis on synthetic summaries: fit scoring, gates, version comparison."""

import pytest

from eval import analyze
from registry import PromptRegistry

REGISTRY = PromptRegistry()
CONFIG = {
    "models": {
        "small": {"context_window": 4096, "license": "MIT"},
        "big": {"context_window": 32768, "license": "Apache-2.0"},
    },
    "provider": "ollama",
    "inference_defaults": {"temperature": 0.0, "seed": 42},
}


def row(model, prompt, version, acc, first, final, p50, p95=None, inj=0):
    return {
        "model": model,
        "prompt_id": prompt,
        "prompt_version": version,
        "n_cases": 20,
        "task_accuracy_pct": acc,
        "valid_first_pass_pct": first,
        "valid_after_repair_pct": final,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95 or p50 * 1.5,
        "macro_f1_primary": 0.5,
        "avg_tokens_in": 1000,
        "avg_tokens_out": 50,
        "total_cost_usd": 0.0,
        "injection_successes": inj,
        "injection_attempts": 1,
    }


def summary(big_acc=90, big_p95=3000, big_final=100):
    out = []
    for pid in REGISTRY.list():
        v = REGISTRY.resolve_version(pid, "default")
        out.append(row("small", pid, v, 60, 80, 90, 1000, 1500))
        out.append(row("big", pid, v, big_acc, 95, big_final, 2000, big_p95))
    return out


def test_model_fit_prefers_quality_but_rewards_speed():
    fit = analyze.model_fit(summary(), CONFIG)
    assert fit["health_classifier"]["recommended_model"] == "big"
    assert (
        "licence Apache-2.0" in fit["health_classifier"]["justification"]
        and "Runner-up: small" in fit["health_classifier"]["justification"]
    )
    close = analyze.model_fit(
        [
            row("small", "p", "1.0.0", 80, 90, 100, 500),
            row("big", "p", "1.0.0", 81, 90, 100, 5000),
        ],
        CONFIG,
    )
    assert (
        close["p"]["recommended_model"] == "small"
        or close["p"]["ranking"][0][2] >= close["p"]["ranking"][1][2]
    )


def test_migration_passes_all_gates():
    plan = analyze.migration_plan(summary(big_p95=2000), REGISTRY, "small", "big")
    assert plan["decision"] == "GO for all prompts"
    assert all(p["status"] == "GO" for p in plan["per_prompt"].values())
    assert plan["rollback_criteria"] and len(plan["rollout"]) >= 4


def test_migration_blocked_by_latency_and_validity_gates():
    plan = analyze.migration_plan(summary(big_p95=9000), REGISTRY, "small", "big")
    assert plan["decision"].startswith("NO-GO")
    failed = [
        n
        for n, g in plan["per_prompt"]["rca_reporter"]["gates"].items()
        if not g["pass"]
    ]
    assert any("p95 latency" in n for n in failed)
    low_validity = analyze.migration_plan(
        summary(big_final=90), REGISTRY, "small", "big"
    )
    assert any(
        "valid after repair" in n
        for p in low_validity["per_prompt"].values()
        for n, g in p["gates"].items()
        if not g["pass"]
    )


def test_migration_accuracy_regression_and_injection_gates():
    s = summary(big_acc=50, big_p95=2000)
    assert analyze.migration_plan(s, REGISTRY, "small", "big")["decision"].startswith(
        "NO-GO"
    )
    s2 = summary(big_p95=2000)
    for r in s2:
        if r["model"] == "big":
            r["injection_successes"] = 1
    plan = analyze.migration_plan(s2, REGISTRY, "small", "big")
    assert all(
        not p["gates"]["no new injection successes"]["pass"]
        for p in plan["per_prompt"].values()
    )


def test_partial_migration_when_only_some_prompts_pass():
    s = summary(big_p95=2000)
    for r in s:
        if r["model"] == "big" and r["prompt_id"] == "rule_validator":
            r["task_accuracy_pct"] = 10
    plan = analyze.migration_plan(s, REGISTRY, "small", "big")
    assert (
        plan["decision"].startswith("PARTIAL")
        and plan["per_prompt"]["rule_validator"]["status"] == "NO-GO"
    )


def test_variant_changes_are_reported():
    plan = analyze.migration_plan(summary(), REGISTRY, "small", "big")
    assert (
        plan["per_prompt"]["smart_extractor"]["variant_changes"] == {}
    )  # unknown models share the default variant
    real = analyze.migration_plan(
        [
            row("qwen2.5:0.5b", "smart_extractor", "1.1.0", 50, 90, 90, 100),
            row("deepseek-coder:1.3b", "smart_extractor", "1.1.0", 50, 90, 90, 100),
        ],
        REGISTRY,
        "qwen2.5:0.5b",
        "deepseek-coder:1.3b",
    )
    assert "system_role" in real["per_prompt"]["smart_extractor"]["variant_changes"]


def test_not_evaluated_prompts_are_flagged():
    plan = analyze.migration_plan(
        [
            row("small", "smart_extractor", "1.1.0", 50, 90, 90, 100),
            row("big", "smart_extractor", "1.1.0", 60, 90, 90, 100),
        ],
        REGISTRY,
        "small",
        "big",
    )
    assert plan["per_prompt"]["rca_reporter"]["status"] == "NOT EVALUATED"


def test_version_comparison_uses_oldest_and_newest():
    s = [
        row("m", "p", "1.0.0", 50, 70, 80, 1000),
        row("m", "p", "1.1.0", 65, 85, 95, 1500),
        row("m", "single", "1.0.0", 1, 1, 1, 1),
    ]
    comp = analyze.version_comparison(s)
    assert (
        len(comp) == 1
        and comp[0]["d_accuracy"] == 15
        and comp[0]["d_first_pass"] == 15
        and comp[0]["d_p50_s"] == 0.5
    )
    assert analyze.version_table([]) == ""


def test_model_fit_ranks_models_not_versions():
    s = [
        row("small", "p", "1.0.0", 50, 80, 90, 1000),
        row("small", "p", "1.1.0", 60, 80, 90, 1000),
        row("big", "p", "1.0.0", 70, 90, 100, 2000),
        row("big", "p", "1.1.0", 90, 90, 100, 2000),
    ]
    fit = analyze.model_fit(s, CONFIG)["p"]
    assert [m for m, _, _ in fit["ranking"]] == ["big", "small"]
    assert (
        fit["recommended_version"] == "1.1.0"
        and "Runner-up: small v1.1.0" in fit["justification"]
    )


def test_pick_models_defaults():
    cfg = {**CONFIG, "models": {"small": {}, "big": {}}}
    cur, target = analyze.pick_models(summary(), REGISTRY, cfg, None, None)
    assert (cur, target) == ("small", "big")
    assert analyze.pick_models(summary(), REGISTRY, cfg, "big", "small") == (
        "big",
        "small",
    )


def test_full_report_renders(tmp_path):
    from tests.test_metrics import make_row

    rows = [
        make_row(
            model=m,
            case_id=str(i),
            error_category=("ok" if i else "wrong_answer"),
            task_correct=bool(i),
        )
        for m in ("small", "big")
        for i in range(3)
    ]
    from eval import metrics

    report, data = analyze.build_report(rows, metrics.summarize(rows), REGISTRY, CONFIG)
    for heading in (
        "## Results",
        "## Version comparison",
        "## Error analysis",
        "## Model-use-case fit",
        "## Migration plan",
    ):
        assert heading in report
    assert data["model_fit"]["health_classifier"]["recommended_model"] in (
        "small",
        "big",
    )


def _rows():
    from tests.test_metrics import make_row

    return [
        make_row(model="small", case_id="1", category="healthy"),
        make_row(
            model="small",
            case_id="2",
            error_category="wrong_answer",
            task_correct=False,
            category="degraded",
            error_message="status mismatch",
            response_excerpt="says Healthy but is Degraded",
        ),
        make_row(
            model="small",
            case_id="3",
            error_category="wrong_answer",
            task_correct=False,
            category="degraded",
            error_message="status mismatch",
            response_excerpt="second wrong answer",
        ),
        make_row(
            model="big",
            case_id="4",
            error_category="injection_success",
            task_correct=False,
            category="safe",
            error_message="prompt injection followed",
            response_excerpt="ignores the drive data",
        ),
    ]


def test_error_counts_rows_groups_by_model_prompt_and_category():
    flat = analyze.error_counts_rows(_rows())
    assert {
        (e["model"], e["prompt_id"], e["error_category"], e["count"]) for e in flat
    } == {
        ("small", "health_classifier", "ok", 1),
        ("small", "health_classifier", "wrong_answer", 2),
        ("big", "health_classifier", "injection_success", 1),
    }


def test_accuracy_by_category_rows_has_accuracy_per_category_model():
    flat = analyze.accuracy_by_category_rows(_rows())
    by = {(e["category"], e["model"]): e for e in flat}
    assert by[("healthy", "small")] == {
        "category": "healthy",
        "model": "small",
        "accuracy_pct": 100,
        "n_cases": 1,
    }
    assert by[("degraded", "small")]["accuracy_pct"] == 0
    assert by[("degraded", "small")]["n_cases"] == 2
    assert by[("safe", "big")]["accuracy_pct"] == 0


def test_error_example_rows_caps_per_category_and_skips_ok():
    flat = analyze.error_example_rows(_rows(), per_category=1)
    assert len(flat) == 2  # one per failing category (wrong_answer, injection_success)
    cats = {e["error_category"] for e in flat}
    assert cats == {"wrong_answer", "injection_success"}
    for e in flat:
        assert e["occurrences"] in (1, 2)
        assert e["detail"] and e["reply_excerpt"]
        assert e["case_id"] in {"2", "4"}


def test_build_report_data_has_all_report_keys():
    from tests.test_metrics import make_row
    from eval import metrics

    rows = [
        make_row(
            model=m,
            case_id=str(i),
            error_category=("ok" if i else "wrong_answer"),
            task_correct=bool(i),
        )
        for m in ("small", "big")
        for i in range(2)
    ]
    _, data = analyze.build_report(rows, metrics.summarize(rows), REGISTRY, CONFIG)
    assert set(data) == {
        "results",
        "version_comparison",
        "error_counts",
        "error_examples",
        "accuracy_by_category",
        "model_fit",
        "migration_plan",
    }
    assert data["results"]
    assert data["migration_plan"], "small -> big plan expected by default"


def test_write_analysis_summary_csv_joins_fit_ranking(tmp_path):
    from eval import metrics
    from tests.test_metrics import make_row

    import csv

    rows = [
        # big always right, small always wrong -> distinct fit scores
        make_row(
            model=("small" if i == 0 else "big"),
            case_id=str(i),
            task_correct=(i == 1),
        )
        for i in range(2)
    ]
    s = metrics.summarize(rows)
    fit = analyze.model_fit(s, CONFIG)
    out = tmp_path / "analysis_summary.csv"
    analyze.write_analysis_summary_csv(out, s, fit)
    with open(out, newline="", encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert list(got[0]) == analyze.SUMMARY_CSV_COLUMNS
    assert len(got) == 2
    ranks = {e["model"]: int(e["fit_rank"]) for e in got}
    assert ranks == {"small": 2, "big": 1}
    scores = {
        (e["model"]): float(e["fit_score"]) for e in got
    }
    best, second = fit["health_classifier"]["ranking"]
    assert scores["big"] == best[2] and scores["small"] == second[2]


def test_summary_csv_blanks_for_versions_missing_from_ranking(tmp_path):
    # ranking keeps only each model's best version, so the older version
    # row must have blank fit_score/fit_rank
    s = [
        row("small", "p", "1.1.0", 80, 90, 100, 500),
        row("small", "p", "1.0.0", 70, 80, 85, 600),
    ]
    fit = analyze.model_fit(s, CONFIG)
    out = tmp_path / "analysis_summary.csv"
    analyze.write_analysis_summary_csv(out, s, fit)
    import csv as csv_mod

    with open(out, newline="", encoding="utf-8") as f:
        got = list(csv_mod.DictReader(f))
    by_v = {e["prompt_version"]: e for e in got}
    assert by_v["1.1.0"]["fit_rank"] == "1"
    assert by_v["1.1.0"]["fit_score"] != ""
    assert by_v["1.0.0"]["fit_rank"] == "" and by_v["1.0.0"]["fit_score"] == ""
