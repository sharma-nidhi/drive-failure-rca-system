"""Offline preflight for the golden-set evaluation harness (previously the
``demo_evaluate.py --dry-run`` mode, which has been removed from the demo script).

No CLI arguments and no model calls: renders every prompt / version / model
combination for every golden-set case and validates every gold output against its
output schema. Run with the test suite:

    python -m pytest tests/test_preflight.py -q
"""

from eval.evaluate import (
    dry_run,
    load_golden_set,
    load_models_config,
)
from registry import PromptRegistry


def test_preflight_renders_full_matrix_without_model_calls():
    registry = PromptRegistry()
    config = load_models_config()
    cases = load_golden_set()
    ok = dry_run(
        registry,
        config,
        cases,
        list(config["models"]),
        registry.list(),
    )
    assert ok


def test_preflight_matrix_size():
    registry = PromptRegistry()
    config = load_models_config()
    cases = load_golden_set()
    assert len(cases) == 25
    assert len(config["models"]) == 3
    # 25 extractor cases + 24 x 3 for the downstream prompts = 97 prompt x case inputs
    combos = sum(
        len(registry.list_versions(prompt_id))
        for case in cases
        for prompt_id in registry.list()
        if prompt_id in case["stages"]
    )
    # each case contributes one prompt x case input per applicable prompt
    applicable = sum(
        1
        for case in cases
        for prompt_id in registry.list()
        if prompt_id in case["stages"]
    )
    assert applicable == 97
    assert combos == 194  # 97 inputs x 2 versions
