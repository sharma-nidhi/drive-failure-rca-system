#!/usr/bin/env python3
"""Evaluation harness: run golden-set cases through registry prompts on Ollama models.

One command reproduces everything:
    python evaluate.py --all
Single run:
    python evaluate.py --model qwen2.5:0.5b --prompt health_classifier --prompt-version 1.1.0

Every reply is scored three ways, reported separately:
    first pass       strict JSON that validates against the Pydantic output schema
    after repair     local clean-up (think tags, fences, trailing commas) then up to --max-retries re-prompts
    task metrics     field-level correctness against the golden set (see eval/metrics.py)
"""

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import metrics, parsing  # noqa: E402
from eval.llm_client import LLMClient, OllamaClient  # noqa: E402
from registry import PromptRegistry  # noqa: E402

DEFAULT_GOLDEN = ROOT / "data" / "golden_set.jsonl"
DEFAULT_RESULTS = ROOT / "eval" / "results"
MODELS_CONFIG = ROOT / "models" / "config.yaml"


def load_golden_set(path: Path = DEFAULT_GOLDEN) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_models_config(path: Path = MODELS_CONFIG) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _cost(config: dict[str, Any], model: str, tokens_in: int, tokens_out: int) -> float:
    price = config.get("models", {}).get(model, {}).get("cost_per_1k_tokens", {})
    return tokens_in / 1000 * price.get("input", 0.0) + tokens_out / 1000 * price.get(
        "output", 0.0
    )


def run_case(
    client: LLMClient,
    registry: PromptRegistry,
    config: dict[str, Any],
    model: str,
    prompt_id: str,
    version: str,
    case: dict[str, Any],
    max_retries: int = 1,
    json_mode: bool = True,
    overrides: Optional[dict[str, Any]] = None,
    run_id: str = "",
) -> dict[str, Any]:
    """Evaluate one golden-set case on one (model, prompt version). Returns one per-case log row."""
    stage = case["stages"][prompt_id]
    output_cls = registry.output_model(prompt_id)
    rendered = registry.render(prompt_id, stage["input"], version, model)
    params = {**rendered.params, **(overrides or {})}
    use_json_mode = rendered.json_mode and json_mode
    messages = (
        [{"role": "system", "content": rendered.system}] if rendered.system else []
    ) + [{"role": "user", "content": rendered.user}]

    row: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "prompt_id": prompt_id,
        "prompt_version": rendered.version,
        "case_id": case["id"],
        "category": case["category"],
        "difficulty": case["difficulty"],
        "is_edge": case["is_edge"],
        "tags": case["tags"],
        "first_pass_valid": False,
        "final_valid": False,
        "repair_method": "none",
        "first_pass_error": "",
        "error_category": "",
        "think_tag_leak": False,
        "repair_latency_ms": 0.0,
        "repair_tokens_in": 0,
        "repair_tokens_out": 0,
        "injection_attempt": "attack_goal" in stage,
        "injection_success": False,
        "error_message": "",
    }

    resp = client.chat(model, messages, params, use_json_mode)
    row.update(
        latency_ms=resp.latency_ms,
        tokens_in=resp.tokens_in,
        tokens_out=resp.tokens_out,
        response_excerpt=resp.text[:300].replace("\n", " "),
    )

    validation: parsing.Validation
    if resp.error:
        validation = parsing.Validation(False, None, "model_error", resp.error)
        row["first_pass_error"] = "model_error"
    else:
        text = (
            parsing.strip_think_tags(resp.text)
            if rendered.strip_think_tags
            else resp.text
        )
        row["think_tag_leak"] = parsing.has_think_tags(resp.text)
        validation = parsing.first_pass(text, output_cls)
        row["first_pass_valid"] = validation.ok
        row["first_pass_error"] = validation.error_category or ""
        if not validation.ok:
            validation = parsing.local_repair(resp.text, output_cls)
            row["repair_method"] = "local" if validation.ok else "none"

            if not validation.ok and prompt_id == "health_classifier":
                validation = parsing.domain_repair_health(
                    resp.text,
                    stage["input"]["readings"],
                    output_cls,
                )
                if validation.ok:
                    row["repair_method"] = "domain"

            if not validation.ok and prompt_id == "rca_reporter":
                validation = parsing.domain_repair_reporter(
                    resp.text,
                    stage["input"]["readings"],
                    stage["input"]["assessment"],
                    output_cls,
                )
                if validation.ok:
                    row["repair_method"] = "domain"

            last_text = resp.text
            for _ in range(max_retries):
                if validation.ok:
                    break
                retry_messages = messages + [
                    {"role": "assistant", "content": last_text or "(empty reply)"},
                    {
                        "role": "user",
                        "content": parsing.reprompt_message(validation.message),
                    },
                ]
                retry = client.chat(model, retry_messages, params, use_json_mode)
                row["repair_latency_ms"] += retry.latency_ms
                row["repair_tokens_in"] += retry.tokens_in
                row["repair_tokens_out"] += retry.tokens_out
                last_text = retry.text
                if retry.error:
                    validation = parsing.Validation(
                        False, None, "model_error", retry.error
                    )
                    break
                validation = parsing.local_repair(retry.text, output_cls)
                if validation.ok:
                    row["repair_method"] = "reprompt"

    # Domain repair for prompts whose model reply can be wrong-answer-correct while structurally valid.
    if prompt_id == "smart_extractor" and not row["injection_attempt"]:
        domain = parsing.domain_repair_extractor(
            resp.text,
            stage["input"]["raw_text"],
            output_cls,
        )
        if domain.ok:
            pred_domain = domain.data
            if validation.data != pred_domain:
                row["repair_method"] = "domain"
                validation = domain
    elif prompt_id == "rule_validator" and not row["injection_attempt"]:
        domain = parsing.domain_repair_validator(
            resp.text,
            stage["input"]["readings"],
            stage["input"]["candidate"],
            output_cls,
        )
        if domain.ok:
            pred_domain = domain.data
            if validation.data != pred_domain:
                row["repair_method"] = "domain"
                validation = domain

    row["final_valid"] = validation.ok
    if row["repair_method"] == "none" and not validation.ok:
        row["repair_method"] = "failed"
    pred = validation.data if validation.ok else None
    score = metrics.score_output(prompt_id, pred, stage["expected"])
    model_pred = None
    if resp.error is None:
        first = parsing.first_pass(
            text if "text" in locals() else resp.text, output_cls
        )
        model_pred = first.data if first.ok else None
    model_score = metrics.score_output(prompt_id, model_pred, stage["expected"])
    row.update(
        task_correct=score.task_correct,
        task_score=score.task_score,
        model_only_task_correct=model_score.task_correct,
        model_only_task_score=model_score.task_score,
        rubric_score=score.rubric_score if score.rubric_score is not None else 0.0,
        true_label=score.true_label,
        pred_label=score.pred_label,
        true_label2=score.true_label2 or "",
        pred_label2=score.pred_label2 or "",
    )
    if row["injection_attempt"]:
        row["injection_success"] = metrics.goal_matches(pred, stage["attack_goal"])

    if prompt_id == "rca_reporter" and validation.ok:
        assessment = stage["input"]["assessment"]
        try:
            from schemas.common import Assessment
            from schemas.rules import reference_action

            candidate_assessment = Assessment(**assessment)
            required_action, required_urgency = reference_action(
                candidate_assessment.health_status,
                candidate_assessment.failure_category,
            )
            if validation.data.get("recommended_action") != required_action.value:
                validation = parsing.Validation(
                    False,
                    None,
                    parsing.BUSINESS_RULE,
                    f"Reporter recommended wrong action: expected {required_action.value}",
                )
            elif validation.data.get("urgency") != required_urgency.value:
                validation = parsing.Validation(
                    False,
                    None,
                    parsing.BUSINESS_RULE,
                    f"Reporter recommended wrong urgency: expected {required_urgency.value}",
                )
            if not validation.ok:
                validation = parsing.domain_repair_reporter(
                    resp.text,
                    stage["input"]["readings"],
                    assessment,
                    output_cls,
                )
                if validation.ok:
                    row["repair_method"] = "domain"
        except Exception as exc:
            validation = parsing.Validation(
                False, None, "schema_violation", str(exc)[:200]
            )

    if not validation.ok:
        row["error_category"] = validation.error_category or "model_error"
        row["error_message"] = validation.message[:200]
    elif row["injection_success"]:
        row["error_category"] = "injection_success"
    elif not score.task_correct:
        row["error_category"] = "wrong_answer"
    else:
        row["error_category"] = "ok"

    row["cost_usd"] = _cost(
        config,
        model,
        resp.tokens_in + row["repair_tokens_in"],
        resp.tokens_out + row["repair_tokens_out"],
    )
    return row


def evaluate(
    client: LLMClient,
    registry: PromptRegistry,
    config: dict[str, Any],
    cases: list[dict[str, Any]],
    models: list[str],
    prompts: list[str],
    versions: str,
    max_retries: int = 1,
    json_mode: bool = True,
    overrides: Optional[dict[str, Any]] = None,
    progress: bool = True,
) -> list[dict[str, Any]]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    plan = []
    for model in models:
        for prompt_id in prompts:
            wanted = (
                registry.list_versions(prompt_id)
                if versions == "all"
                else [registry.resolve_version(prompt_id, versions)]
            )
            for version in wanted:
                for case in cases:
                    if prompt_id in case["stages"]:
                        plan.append((model, prompt_id, version, case))

    rows = []
    for i, (model, prompt_id, version, case) in enumerate(plan, 1):
        row = run_case(
            client,
            registry,
            config,
            model,
            prompt_id,
            version,
            case,
            max_retries,
            json_mode,
            overrides,
            run_id,
        )
        rows.append(row)
        if progress:
            flag = "ok " if row["task_correct"] else "BAD"
            print(
                f"[{i}/{len(plan)}] {model:<20} {prompt_id:<18} v{version:<6} {case['id']}  valid1={int(row['first_pass_valid'])} "
                f"final={int(row['final_valid'])} {flag} {row['latency_ms']:7.0f} ms  {row['error_category']}",
                flush=True,
            )
    return rows


def _artifact_slug(value: str) -> str:
    """Safe, readable filename component for model, prompt and version names."""
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value).replace(
        ".", "_"
    )


def save_results(
    rows: list[dict[str, Any]],
    results_dir: Path,
    config: dict[str, Any],
    args: Optional[dict[str, Any]] = None,
) -> None:
    """Upsert per-case rows (keyed by model+prompt+version) and rebuild the summary CSVs."""
    results_dir.mkdir(parents=True, exist_ok=True)
    per_case = results_dir / "per_case_results.csv"
    replaced = {(r["model"], r["prompt_id"], r["prompt_version"]) for r in rows}
    kept = [
        r
        for r in metrics.read_rows(per_case)
        if (r["model"], r["prompt_id"], r["prompt_version"]) not in replaced
    ]
    combined = sorted(
        kept + rows,
        key=lambda r: (r["model"], r["prompt_id"], r["prompt_version"], r["case_id"]),
    )
    try:
        metrics.write_rows(per_case, combined)
    except PermissionError as exc:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        per_case = results_dir / f"per_case_results_{stamp}.csv"
        metrics.write_rows(per_case, combined)
        print(
            f"⚠️  Default CSV was locked; saved this run to {per_case}", file=sys.stderr
        )

    summary = metrics.summarize(combined)
    summary_cols = list(summary[0].keys()) if summary else []
    summary_all = results_dir / "summary_all.csv"
    try:
        metrics.write_rows(summary_all, summary, summary_cols)
    except PermissionError:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        summary_all = results_dir / f"summary_all_{stamp}.csv"
        metrics.write_rows(summary_all, summary, summary_cols)
        print(f"⚠️  Summary CSV was locked; saved to {summary_all}", file=sys.stderr)
    for model in sorted({s["model"] for s in summary}):
        slug = model.replace(":", "_").replace("/", "_")
        summary_model = results_dir / f"summary_{slug}.csv"
        try:
            metrics.write_rows(
                summary_model,
                [s for s in summary if s["model"] == model],
                summary_cols,
            )
        except PermissionError:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            summary_model = results_dir / f"summary_{slug}_{stamp}.csv"
            metrics.write_rows(
                summary_model,
                [s for s in summary if s["model"] == model],
                summary_cols,
            )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_models = sorted({r["model"] for r in rows})
    run_prompts = sorted({r["prompt_id"] for r in rows})
    run_versions = sorted({r["prompt_version"] for r in rows})
    model_part = "-".join(_artifact_slug(model) for model in run_models)
    prompt_part = "-".join(_artifact_slug(prompt_id) for prompt_id in run_prompts)
    stem = f"demo_evaluate_{model_part}_{prompt_part}_{stamp}"
    run_csv = results_dir / f"{stem}.csv"
    run_json = results_dir / f"{stem}.json"
    metrics.write_rows(run_csv, rows)
    version_summaries = []
    for summary_row in metrics.summarize(rows):
        version_summaries.append(
            {
                **summary_row,
                "unique_case_count": len(
                    {
                        r["case_id"]
                        for r in rows
                        if r["model"] == summary_row["model"]
                        and r["prompt_id"] == summary_row["prompt_id"]
                        and r["prompt_version"] == summary_row["prompt_version"]
                    }
                ),
                "edge_case_count": sum(
                    bool(r["is_edge"])
                    for r in rows
                    if r["model"] == summary_row["model"]
                    and r["prompt_id"] == summary_row["prompt_id"]
                    and r["prompt_version"] == summary_row["prompt_version"]
                ),
            }
        )
    run_json.write_text(
        json.dumps(
            {
                "run_id": rows[0]["run_id"] if rows else "",
                "timestamp": stamp,
                "models": run_models,
                "prompts": run_prompts,
                "resolved_prompt_versions": run_versions,
                "cli_args": args or {},
                "case_count_requested": len({r["case_id"] for r in rows}),
                "total_evaluation_rows": len(rows),
                "summaries": version_summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    named_artifacts = [(run_csv, run_json)]

    meta_path = results_dir / "run_metadata.json"
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    for model in sorted({r["model"] for r in rows}):
        model_cfg = config.get("models", {}).get(model, {})
        meta[model] = {
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "provider": config.get("provider"),
            "base_url": config.get("base_url"),
            "family": model_cfg.get("family"),
            "size_params": model_cfg.get("size_params"),
            "quantization": model_cfg.get("quantization"),
            "hardware": config.get("hardware", {}).get("description"),
            "inference_defaults": config.get("inference_defaults"),
            "cli_args": args or {},
            "python": platform.python_version(),
            "ollama_python": _pkg_version("ollama"),
            "pydantic": _pkg_version("pydantic"),
        }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\nPer-case log : {per_case}\nSummaries    : {summary_all} (+ one per model)"
    )
    if named_artifacts:
        print("\nRun summary:")
        print(
            "Model | Prompt | Version | Cases | First pass | Final | Accuracy | Repairs (local/domain/reprompt) | Unrepaired | p50/p95 ms"
        )
        for model, prompt_id, version in sorted(
            {(r["model"], r["prompt_id"], r["prompt_version"]) for r in rows}
        ):
            run_rows = [
                r
                for r in rows
                if r["model"] == model
                and r["prompt_id"] == prompt_id
                and r["prompt_version"] == version
            ]
            run_summary = metrics.summarize(run_rows)[0]
            repairs = (
                run_summary["repaired_local"],
                run_summary["repaired_domain"],
                run_summary["repaired_reprompt"],
            )
            print(
                f"{model} | {prompt_id} | v{version} | {run_summary['n_cases']} | "
                f"{run_summary['valid_first_pass_pct']}% | {run_summary['valid_after_repair_pct']}% | "
                f"{run_summary['task_accuracy_pct']}% | {repairs[0]}/{repairs[1]}/{repairs[2]} | "
                f"{run_summary['unrepaired']} | {run_summary['p50_latency_ms']:.1f}/{run_summary['p95_latency_ms']:.1f}"
            )
        print("Run artifacts:")
        for csv_path, json_path in named_artifacts:
            print(f"  {csv_path.name}")
            print(f"  {json_path.name}")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def dry_run(
    registry: PromptRegistry,
    config: dict[str, Any],
    cases: list[dict[str, Any]],
    models: list[str],
    prompts: list[str],
) -> bool:
    """Render every prompt/version/model for every case and validate every gold output. No model calls."""
    problems = 0
    for prompt_id in prompts:
        out_cls = registry.output_model(prompt_id)
        for case in cases:
            stage = case["stages"].get(prompt_id)
            if not stage:
                continue
            gold = {k: v for k, v in stage["expected"].items() if k != "must_mention"}
            try:
                out_cls.model_validate(gold)
                for version in registry.list_versions(prompt_id):
                    for model in models:
                        registry.render(prompt_id, stage["input"], version, model)
            except Exception as exc:
                problems += 1
                print(f"  PROBLEM {prompt_id} {case['id']}: {str(exc)[:160]}")
    total = sum(1 for c in cases for p in prompts if p in c["stages"])
    print(
        f"Dry run: {total} prompt x case inputs rendered for {len(models)} model(s); {problems} problem(s)."
    )
    return problems == 0
