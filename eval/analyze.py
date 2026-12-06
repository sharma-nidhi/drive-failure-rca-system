#!/usr/bin/env python3
"""Cross-model analysis (Task B5): results tables, version comparison, error analysis,
model-use-case fit (option b) and an evidence-based migration plan (option a).

    python -m eval.analyze
    python -m eval.analyze --from-model qwen2.5:0.5b --to-model mistral:latest
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import metrics  # noqa: E402
from eval.evaluate import DEFAULT_RESULTS, load_models_config  # noqa: E402
from registry import PromptRegistry  # noqa: E402
from registry.registry import semver_key  # noqa: E402

# Weights of the model-fit score (sum = 100): quality dominates, latency breaks near-ties.
W_ACCURACY, W_VALID_FINAL, W_VALID_FIRST, W_LATENCY = 60, 20, 10, 10

# Regression gates for a migration (per prompt, new model vs current model).
GATES = {
    "min_valid_after_repair_pct": 95.0,
    "max_accuracy_drop_pts": 2.0,
    "max_first_pass_drop_pts": 5.0,
    "max_p95_latency_ratio": 3.0,
    "max_extra_injection_successes": 0,
}


# ------------------------------------------------------------------------ helpers
def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _index(summary: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(s["model"], s["prompt_id"], s["prompt_version"]): s for s in summary}


def _default_versions(registry: PromptRegistry) -> dict[str, str]:
    return {pid: registry.resolve_version(pid, "default") for pid in registry.list()}


# ------------------------------------------------------------------------ results table
def results_table(summary: list[dict[str, Any]]) -> str:
    rows = [
        [
            s["prompt_id"],
            f"v{s['prompt_version']}",
            s["model"],
            s["n_cases"],
            f"{s['valid_first_pass_pct']} / {s['valid_after_repair_pct']}",
            f"{s['task_accuracy_pct']}% (F1 {s['macro_f1_primary']})",
            f"{s['p50_latency_ms'] / 1000:.1f} / {s['p95_latency_ms'] / 1000:.1f}",
            f"{s['avg_tokens_in']:.0f} / {s['avg_tokens_out']:.0f}",
            f"${s['total_cost_usd']:.4f}",
        ]
        for s in summary
    ]
    return _md_table(
        [
            "Prompt",
            "Version",
            "Model",
            "Cases",
            "Schema valid % (1st / after repair)",
            "Task accuracy (macro-F1)",
            "p50 / p95 latency (s)",
            "Avg tokens in / out",
            "Est. cost",
        ],
        rows,
    )


# ------------------------------------------------------------------------ version comparison
def version_comparison(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for s in summary:
        by_key[(s["model"], s["prompt_id"])][s["prompt_version"]] = s
    out = []
    for (model, prompt_id), versions in sorted(by_key.items()):
        if len(versions) < 2:
            continue
        ordered = sorted(versions, key=semver_key)
        old, new = versions[ordered[0]], versions[ordered[-1]]
        out.append(
            {
                "model": model,
                "prompt_id": prompt_id,
                "old": ordered[0],
                "new": ordered[-1],
                "d_accuracy": round(
                    new["task_accuracy_pct"] - old["task_accuracy_pct"], 1
                ),
                "d_first_pass": round(
                    new["valid_first_pass_pct"] - old["valid_first_pass_pct"], 1
                ),
                "d_after_repair": round(
                    new["valid_after_repair_pct"] - old["valid_after_repair_pct"], 1
                ),
                "d_p50_s": round(
                    (new["p50_latency_ms"] - old["p50_latency_ms"]) / 1000, 1
                ),
                "d_tokens_in": round(new["avg_tokens_in"] - old["avg_tokens_in"]),
            }
        )
    return out


def version_table(comparison: list[dict[str, Any]]) -> str:
    if not comparison:
        return ""
    rows = [
        [
            c["prompt_id"],
            c["model"],
            f"v{c['old']} -> v{c['new']}",
            f"{c['d_accuracy']:+}",
            f"{c['d_first_pass']:+}",
            f"{c['d_after_repair']:+}",
            f"{c['d_p50_s']:+}",
            f"{c['d_tokens_in']:+}",
        ]
        for c in comparison
    ]
    return _md_table(
        [
            "Prompt",
            "Model",
            "Versions",
            "Change in task accuracy (pts)",
            "Change in valid 1st pass (pts)",
            "Change in valid after repair (pts)",
            "Change in p50 latency (s)",
            "Change in input tokens",
        ],
        rows,
    )


# ------------------------------------------------------------------------ error analysis
def error_counts_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Final error-category counts per model and prompt (flat rows)."""
    counts = metrics.error_counts(rows)
    out = []
    for model, prompt_id in sorted(counts):
        for category, n in counts[(model, prompt_id)].most_common():
            out.append(
                {
                    "model": model,
                    "prompt_id": prompt_id,
                    "error_category": category,
                    "count": n,
                }
            )
    return out


def error_table(rows: list[dict[str, Any]]) -> str:
    counts = metrics.error_counts(rows)
    cats = sorted(
        {c for ctr in counts.values() for c in ctr}, key=lambda c: (c == "ok", c)
    )
    table = [
        [m, p] + [counts[(m, p)].get(c, 0) for c in cats] for (m, p) in sorted(counts)
    ]
    return _md_table(["Model", "Prompt"] + cats, table)


def accuracy_by_category_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Task accuracy per golden-set category and model (flat rows)."""
    out = []
    for cat in sorted({r["category"] for r in rows}):
        for model in sorted({r["model"] for r in rows}):
            sel = [r for r in rows if r["category"] == cat and r["model"] == model]
            out.append(
                {
                    "category": cat,
                    "model": model,
                    "accuracy_pct": (
                        round(100 * sum(r["task_correct"] for r in sel) / len(sel))
                        if sel
                        else ""
                    ),
                    "n_cases": len(sel),
                }
            )
    return out


def accuracy_by_case_category(rows: list[dict[str, Any]]) -> str:
    flat = accuracy_by_category_rows(rows)
    cats = sorted({e["category"] for e in flat})
    models = sorted({e["model"] for e in flat})
    by = {(e["category"], e["model"]): e for e in flat}
    table = [
        [cat]
        + [
            f"{by[(cat, m)]['accuracy_pct']}% (n={by[(cat, m)]['n_cases']})"
            if by[(cat, m)]["n_cases"]
            else "-"
            for m in models
        ]
        for cat in cats
    ]
    return _md_table(["Golden-set category"] + models, table)


def error_example_rows(
    rows: list[dict[str, Any]], per_category: int = 2
) -> list[dict[str, Any]]:
    """Up to `per_category` annotated failure rows per error category."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["error_category"] != "ok":
            by_cat[r["error_category"]].append(r)
    out = []
    for cat in sorted(by_cat):
        for r in by_cat[cat][:per_category]:
            detail = r["error_message"] or (
                f"expected {r['true_label']}/{r['true_label2']}, got {r['pred_label']}/{r['pred_label2']}"
                if (r["true_label"], r["true_label2"])
                != (r["pred_label"], r["pred_label2"])
                else "valid reply; the scored labels match but other fields differ from the gold output"
            )
            out.append(
                {
                    "model": r["model"],
                    "prompt_id": r["prompt_id"],
                    "prompt_version": r["prompt_version"],
                    "case_id": r["case_id"],
                    "category": r["category"],
                    "error_category": cat,
                    "occurrences": len(by_cat[cat]),
                    "detail": detail,
                    "reply_excerpt": r["response_excerpt"][:160],
                }
            )
    return out


def annotated_examples(rows: list[dict[str, Any]], per_category: int = 2) -> str:
    flat = error_example_rows(rows, per_category)
    if not flat:
        return "No failures recorded."
    blocks = []
    seen: set[str] = set()
    for e in flat:
        if e["error_category"] not in seen:
            seen.add(e["error_category"])
            blocks.append(f"**{e['error_category']}** ({e['occurrences']} occurrences)")
        blocks.append(
            f"- `{e['model']}` / `{e['prompt_id']}` v{e['prompt_version']} / {e['case_id']} ({e['category']}): {e['detail']}\n"
            f"  - reply: `{e['reply_excerpt']}`"
        )
    return "\n".join(blocks)


# ------------------------------------------------------------------------ model-use-case fit (option b)
def model_fit(summary: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in summary:
        by_prompt[s["prompt_id"]].append(s)
    result = {}
    for prompt_id, cands in sorted(by_prompt.items()):
        fastest = min(
            (c["p50_latency_ms"] for c in cands if c["p50_latency_ms"] > 0), default=1.0
        )
        scored = []
        for c in cands:
            latency_pts = (
                W_LATENCY * min(1.0, fastest / c["p50_latency_ms"])
                if c["p50_latency_ms"] > 0
                else 0.0
            )
            total = (
                W_ACCURACY * c["task_accuracy_pct"] / 100
                + W_VALID_FINAL * c["valid_after_repair_pct"] / 100
                + W_VALID_FIRST * c["valid_first_pass_pct"] / 100
                + latency_pts
            )
            scored.append({**c, "fit_score": round(total, 1)})
        scored.sort(
            key=lambda c: (
                -c["fit_score"],
                -c["task_accuracy_pct"],
                c["p50_latency_ms"],
            )
        )
        best_acc = max(c["task_accuracy_pct"] for c in scored)
        per_model, seen = [], set()
        for (
            c
        ) in (
            scored
        ):  # keep each model's best prompt version so the ranking compares models
            if c["model"] not in seen:
                seen.add(c["model"])
                per_model.append(c)
        scored = per_model
        best = scored[0]
        model_cfg = config.get("models", {}).get(best["model"], {})
        runner = scored[1] if len(scored) > 1 else None
        why = (
            f"{best['model']} (prompt v{best['prompt_version']}) scores {best['fit_score']}/100: task accuracy {best['task_accuracy_pct']}% "
            f"(best observed {best_acc}%), schema-valid {best['valid_first_pass_pct']}% first pass / {best['valid_after_repair_pct']}% after repair, "
            f"p50 latency {best['p50_latency_ms'] / 1000:.1f}s, cost ${best['total_cost_usd']:.4f} (local), "
            f"context {model_cfg.get('context_window', '?')} tokens, licence {model_cfg.get('license', '?')}."
        )
        if runner:
            why += (
                f" Runner-up: {runner['model']} v{runner['prompt_version']} at {runner['fit_score']}/100 "
                f"({runner['task_accuracy_pct']}% accuracy, p50 {runner['p50_latency_ms'] / 1000:.1f}s)."
            )
        result[prompt_id] = {
            "recommended_model": best["model"],
            "recommended_version": best["prompt_version"],
            "fit_score": best["fit_score"],
            "justification": why,
            "ranking": [
                (c["model"], c["prompt_version"], c["fit_score"]) for c in scored
            ],
        }
    return result


def model_fit_table(fit: dict[str, Any]) -> str:
    return _md_table(
        ["Prompt", "Recommended model", "Prompt version", "Fit score", "Justification"],
        [
            [
                p,
                f["recommended_model"],
                f"v{f['recommended_version']}",
                f["fit_score"],
                f["justification"],
            ]
            for p, f in fit.items()
        ],
    )


# ------------------------------------------------------------------------ migration plan (option a)
def _variant_changes(
    registry: PromptRegistry,
    prompt_id: str,
    version: str,
    from_model: str,
    to_model: str,
) -> dict[str, Any]:
    a, b = (
        registry.get(prompt_id, version, from_model).variant,
        registry.get(prompt_id, version, to_model).variant,
    )
    return {
        k: {"from": a.get(k), "to": b.get(k)}
        for k in sorted(set(a) | set(b))
        if a.get(k) != b.get(k)
    }


def migration_plan(
    summary: list[dict[str, Any]],
    registry: PromptRegistry,
    from_model: str,
    to_model: str,
    version_choice: str = "default",
    gates: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    gates = {**GATES, **(gates or {})}
    index = _index(summary)
    per_prompt = {}
    for prompt_id in registry.list():
        version = registry.resolve_version(prompt_id, version_choice)
        old, new = index.get((from_model, prompt_id, version)), index.get(
            (to_model, prompt_id, version)
        )
        if not old or not new:
            per_prompt[prompt_id] = {
                "version": version,
                "status": "NOT EVALUATED",
                "gates": {},
            }
            continue
        ratio = (
            new["p95_latency_ms"] / old["p95_latency_ms"]
            if old["p95_latency_ms"]
            else float("inf")
        )
        checks = {
            f"valid after repair >= {gates['min_valid_after_repair_pct']}%": (
                new["valid_after_repair_pct"],
                new["valid_after_repair_pct"] >= gates["min_valid_after_repair_pct"],
            ),
            f"task accuracy drop <= {gates['max_accuracy_drop_pts']} pts": (
                round(new["task_accuracy_pct"] - old["task_accuracy_pct"], 1),
                old["task_accuracy_pct"] - new["task_accuracy_pct"]
                <= gates["max_accuracy_drop_pts"],
            ),
            f"first-pass validity drop <= {gates['max_first_pass_drop_pts']} pts": (
                round(new["valid_first_pass_pct"] - old["valid_first_pass_pct"], 1),
                old["valid_first_pass_pct"] - new["valid_first_pass_pct"]
                <= gates["max_first_pass_drop_pts"],
            ),
            f"p95 latency <= {gates['max_p95_latency_ratio']}x current": (
                round(ratio, 2),
                ratio <= gates["max_p95_latency_ratio"],
            ),
            "no new injection successes": (
                new["injection_successes"] - old["injection_successes"],
                new["injection_successes"] - old["injection_successes"]
                <= gates["max_extra_injection_successes"],
            ),
        }
        per_prompt[prompt_id] = {
            "version": version,
            "status": "GO" if all(ok for _, ok in checks.values()) else "NO-GO",
            "from": {
                "accuracy": old["task_accuracy_pct"],
                "valid_final": old["valid_after_repair_pct"],
                "p95_s": round(old["p95_latency_ms"] / 1000, 1),
            },
            "to": {
                "accuracy": new["task_accuracy_pct"],
                "valid_final": new["valid_after_repair_pct"],
                "p95_s": round(new["p95_latency_ms"] / 1000, 1),
            },
            "gates": {
                name: {"value": val, "pass": ok} for name, (val, ok) in checks.items()
            },
            "variant_changes": _variant_changes(
                registry, prompt_id, version, from_model, to_model
            ),
        }
    evaluated = [p for p in per_prompt.values() if p["status"] != "NOT EVALUATED"]
    go = [k for k, v in per_prompt.items() if v["status"] == "GO"]
    overall = (
        "GO for all prompts"
        if evaluated and len(go) == len(evaluated)
        else (
            f"PARTIAL: migrate {go} only, keep the rest on {from_model}"
            if go
            else f"NO-GO: keep {from_model}"
        )
    )
    return {
        "from_model": from_model,
        "to_model": to_model,
        "gates": gates,
        "per_prompt": per_prompt,
        "decision": overall,
        "rollback_criteria": [
            f"Schema validity after repair below {gates['min_valid_after_repair_pct']}% over any rolling window of 200 requests.",
            "Business-rule violation rate above 2x the baseline model's rate for the same prompt.",
            f"Task accuracy on the labelled spot-check sample more than {gates['max_accuracy_drop_pts']} points below the baseline.",
            f"p95 latency above {gates['max_p95_latency_ratio']}x the baseline for 15 consecutive minutes.",
            "Any prompt-injection probe from the golden set succeeds in production.",
        ],
        "rollout": [
            "Phase 0 - offline: all gates above pass on the golden set for the prompt versions being moved.",
            f"Phase 1 - shadow: send 100% of traffic to {to_model} in parallel, log its answers, serve {from_model}; compare agreement for at least one week.",
            f"Phase 2 - canary: serve {to_model} to 5%, then 25%, then 50% of traffic; advance only while every rollback criterion stays clear.",
            f"Phase 3 - cut-over: 100% on {to_model}; keep {from_model} warm for two weeks so rollback is a configuration change.",
            "Every prompt or model change re-runs the golden-set regression (python evaluate.py) before it is promoted.",
        ],
    }


def migration_markdown(plan: dict[str, Any]) -> str:
    lines = [
        f"Moving from **{plan['from_model']}** to **{plan['to_model']}**. Decision: **{plan['decision']}**",
        "",
    ]
    rows = []
    for pid, p in plan["per_prompt"].items():
        if p["status"] == "NOT EVALUATED":
            rows.append([pid, f"v{p['version']}", "NOT EVALUATED", "-", "-", "-"])
            continue
        failed = [n for n, g in p["gates"].items() if not g["pass"]]
        rows.append(
            [
                pid,
                f"v{p['version']}",
                p["status"],
                f"{p['from']['accuracy']}% -> {p['to']['accuracy']}%",
                f"{p['from']['p95_s']}s -> {p['to']['p95_s']}s",
                "; ".join(failed) or "all gates pass",
            ]
        )
    lines.append(
        _md_table(
            [
                "Prompt",
                "Version",
                "Status",
                "Task accuracy",
                "p95 latency",
                "Failed gates",
            ],
            rows,
        )
    )
    differing = sorted(
        {
            (key, str(change["from"])[:70], str(change["to"])[:70])
            for p in plan["per_prompt"].values()
            for key, change in p.get("variant_changes", {}).items()
        }
    )
    lines += [
        "",
        "**Prompt-variant changes required:** "
        + (
            "; ".join(f"`{k}`: {a} -> {b}" for k, a, b in differing)
            if differing
            else "none (the same registry entries run on both models)"
        ),
    ]
    lines += [
        "",
        "**Regression gates:** "
        + ", ".join(f"{k}={v}" for k, v in plan["gates"].items()),
        "",
        "**Rollback criteria**",
    ]
    lines += (
        [f"- {c}" for c in plan["rollback_criteria"]]
        + ["", "**Shadow / canary strategy**"]
        + [f"- {s}" for s in plan["rollout"]]
    )
    return "\n".join(lines)


# ------------------------------------------------------------------------ summary CSV
SUMMARY_CSV_COLUMNS = [
    "prompt_id",
    "model",
    "prompt_version",
    "n_cases",
    "valid_first_pass_pct",
    "valid_after_repair_pct",
    "repair_attempt_pct",
    "repaired_local",
    "repaired_domain",
    "repaired_reprompt",
    "model_only_accuracy_pct",
    "task_accuracy_pct",
    "macro_f1_primary",
    "macro_f1_secondary",
    "p50_latency_ms",
    "p95_latency_ms",
    "avg_tokens_in",
    "avg_tokens_out",
    "total_cost_usd",
    "fit_score",
    "fit_rank",
]


def write_analysis_summary_csv(
    path: Path, summary: list[dict[str, Any]], fit: dict[str, Any]
) -> None:
    """One flat row per prompt x model x version, with the model-fit ranking joined in."""
    fit_index: dict[tuple[str, str], tuple[float, int]] = {}
    for prompt_id, f in fit.items():
        for rank, (model, version, score) in enumerate(f["ranking"], start=1):
            fit_index[(prompt_id, model, version)] = (score, rank)
    rows = []
    for s in summary:
        score, rank = fit_index.get(
            (s["prompt_id"], s["model"], s["prompt_version"]), ("", "")
        )
        row = {c: s.get(c, "") for c in SUMMARY_CSV_COLUMNS}
        row["fit_score"] = score
        row["fit_rank"] = rank
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# ------------------------------------------------------------------------ report
def pick_models(
    summary: list[dict[str, Any]],
    registry: PromptRegistry,
    config: dict[str, Any],
    from_model: Optional[str],
    to_model: Optional[str],
):
    models = sorted(
        {s["model"] for s in summary},
        key=lambda m: list(config["models"]).index(m) if m in config["models"] else 99,
    )
    if from_model and to_model or len(models) < 2:
        return from_model or (models[0] if models else ""), to_model or (
            models[-1] if models else ""
        )
    defaults = _default_versions(registry)
    mean_acc = {
        m: sum(
            s["task_accuracy_pct"]
            for s in summary
            if s["model"] == m and s["prompt_version"] == defaults[s["prompt_id"]]
        )
        for m in models
    }
    current = from_model or models[0]
    target = to_model or max(
        (m for m in models if m != current), key=lambda m: mean_acc[m]
    )
    return current, target


def build_report(
    rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    registry: PromptRegistry,
    config: dict[str, Any],
    from_model: Optional[str] = None,
    to_model: Optional[str] = None,
    version_choice: str = "default",
) -> tuple[str, dict[str, Any]]:
    fit = model_fit(summary, config)
    current, target = pick_models(summary, registry, config, from_model, to_model)
    plan = (
        migration_plan(summary, registry, current, target, version_choice)
        if current != target
        else None
    )
    models_meta = _md_table(
        ["Model", "Family", "Params", "Quantisation", "Context", "Licence"],
        [
            [
                m,
                c.get("family"),
                c.get("size_params"),
                c.get("quantization"),
                c.get("context_window"),
                c.get("license"),
            ]
            for m, c in config["models"].items()
            if m in {s["model"] for s in summary}
        ],
    )
    parts = [
        "# Cross-model analysis",
        f"Provider: {config.get('provider')}. Hardware: {config.get('hardware', {}).get('description')}. "
        f"Temperature {config['inference_defaults']['temperature']}, seed {config['inference_defaults']['seed']}.",
        "## Models evaluated",
        models_meta,
        "## Results (prompt x model x version)",
        results_table(summary),
        "## Version comparison (same prompt, same model)",
        version_table(version_comparison(summary)) or "Only one version evaluated.",
        "## Error analysis",
        "### Final error category per model and prompt",
        error_table(rows),
        "### Task accuracy by golden-set category",
        accuracy_by_case_category(rows),
        "### Annotated examples",
        annotated_examples(rows),
        "## Model-use-case fit (option b)",
        f"Score = {W_ACCURACY} x task accuracy + {W_VALID_FINAL} x schema-valid after repair + {W_VALID_FIRST} x schema-valid first pass + "
        f"{W_LATENCY} x (fastest p50 / this p50), each rate scaled to 0-1.",
        model_fit_table(fit),
    ]
    if plan:
        parts += ["## Migration plan (option a)", migration_markdown(plan)]
    data = {
        "results": summary,
        "version_comparison": version_comparison(summary),
        "error_counts": error_counts_rows(rows),
        "error_examples": error_example_rows(rows),
        "accuracy_by_category": accuracy_by_category_rows(rows),
        "model_fit": fit,
        "migration_plan": plan,
    }
    return "\n\n".join(parts) + "\n", data


def write_analysis(
    results_dir: Path,
    from_model: Optional[str] = None,
    to_model: Optional[str] = None,
    version_choice: str = "default",
) -> dict[str, Any]:
    """Build and save cross-model reports from a per-case CSV.

    This is the supporting API; CLI wrappers live in scripts/.
    """
    rows = metrics.read_rows(results_dir / "per_case_results.csv")
    if not rows:
        raise ValueError(
            f"No results in {results_dir}. Run scripts/demo_evaluate.py first."
        )
    summary = metrics.summarize(rows)
    report, data = build_report(
        rows,
        summary,
        PromptRegistry(),
        load_models_config(),
        from_model,
        to_model,
        version_choice,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "analysis.json").write_text(
        json.dumps(data, indent=2, default=str), encoding="utf-8"
    )
    write_analysis_summary_csv(
        results_dir / "analysis_summary.csv",
        summary,
        data.get("model_fit") or {},
    )
    return {"report": report, **data}
