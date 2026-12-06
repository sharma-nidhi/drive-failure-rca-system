"""Registry: metadata, semver versions, model variants, templating and size requirements."""

import re

import pytest

from registry import PromptRegistry, RegistryError
from registry.registry import semver_key
from schemas import resolve_schema

REQUIRED = [
    "id",
    "version",
    "owner",
    "description",
    "task_type",
    "input_schema",
    "output_schema",
    "template",
    "model_variants",
    "default_params",
    "changelog",
    "created_at",
]
SAMPLE_INPUTS = {
    "smart_extractor": {
        "raw_text": "drive=DRV-1 s5=1 s187=0 s188=0 s191=0 s197=0 s199=0"
    },
    "health_classifier": {
        "readings": {f"smart_{i}": 0 for i in (5, 187, 188, 191, 197, 199)},
        "context": {
            "deployment": "data_center",
            "power_on_hours": 5,
            "temperature_celsius": 30,
            "duty_cycle": "24x7",
        },
    },
}


@pytest.fixture(scope="module")
def registry():
    return PromptRegistry()


def test_at_least_four_distinct_prompts(registry):
    assert len(registry.list()) >= 4
    assert len({registry.get(p).task_type for p in registry.list()}) >= 4


def test_every_prompt_has_required_metadata(registry):
    for pid in registry.list():
        for version in registry.list_versions(pid):
            spec = registry.get(pid, version)
            for field_name in REQUIRED:
                assert getattr(
                    spec, field_name
                ), f"{pid} v{version} missing {field_name}"


def test_inventory_lists_every_version_with_one_default(registry):
    rows = registry.list_with_metadata()
    assert len(rows) == 8  # 4 prompts x 2 versions
    by_id: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_id.setdefault(str(row["id"]), []).append(row)
    for entries in by_id.values():
        assert sorted(e["version"] for e in entries) == ["1.0.0", "1.1.0"]
        assert sum(1 for e in entries if e["is_default"]) == 1


def test_get_exposes_available_versions_and_variant_layers(registry):
    spec = registry.get("health_classifier", "1.0.0", "deepseek-coder:1.3b")
    assert spec.available_versions == ["1.0.0", "1.1.0"]
    assert spec.owner
    assert spec.variant["json_mode"] is True  # inherited from 'default'
    assert spec.variant["system_role"] is False
    assert "not a coding task" in spec.variant.get("extra_instructions", "")
    qwen = registry.get("health_classifier", "1.1.0", "qwen2.5:0.5b").variant
    assert qwen["system_role"] is True
    assert qwen.get("extra_instructions", "") == "Reply with the JSON object only."
    default = registry.get("health_classifier", "1.1.0", "mistral:latest").variant
    assert default["system_role"] is True and default["json_mode"] is True


def test_semver_and_two_versions_for_every_prompt(registry):
    for pid in registry.list():
        versions = registry.list_versions(pid)
        assert len(versions) >= 2
        assert all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in versions)
        assert versions == sorted(versions, key=semver_key)
        assert registry.resolve_version(pid, "latest") == versions[-1]


def test_changelog_covers_every_version(registry):
    for pid in registry.list():
        logged = {entry["version"] for entry in registry.get(pid).changelog}
        assert set(registry.list_versions(pid)) <= logged


def test_schemas_resolve_for_every_prompt(registry):
    for pid in registry.list():
        spec = registry.get(pid)
        assert resolve_schema(spec.input_schema) is registry.input_model(pid)
        assert resolve_schema(spec.output_schema) is registry.output_model(pid)


def test_few_shot_examples_are_valid_against_the_schemas(registry):
    for pid in registry.list():
        for version in registry.list_versions(pid):
            for ex in registry.get(pid, version).few_shots:
                registry.input_model(pid).model_validate(
                    {"raw_text": ex["input"]}
                    if isinstance(ex["input"], str)
                    else ex["input"]
                )
                registry.output_model(pid).model_validate(ex["output"])


def test_unknown_prompt_or_version(registry):
    with pytest.raises(KeyError):
        registry.get("nope")
    with pytest.raises(KeyError):
        registry.get("smart_extractor", version="9.9.9")


def test_model_variant_resolution(registry):
    deepseek = registry.get("smart_extractor", "1.0.0", "deepseek-coder:1.3b").variant
    qwen = registry.get("smart_extractor", "1.0.0", "qwen2.5:0.5b").variant
    assert deepseek["system_role"] is False and qwen["system_role"] is True
    assert deepseek["json_mode"] is True  # inherited from 'default'
    assert (
        registry.get("smart_extractor", "1.0.0", "unknown-model").variant["json_mode"]
        is True
    )


def test_render_separates_system_and_user_and_honours_variants(registry):
    qwen = registry.render(
        "smart_extractor", SAMPLE_INPUTS["smart_extractor"], "1.1.0", "qwen2.5:0.5b"
    )
    deepseek = registry.render(
        "smart_extractor",
        SAMPLE_INPUTS["smart_extractor"],
        "1.1.0",
        "deepseek-coder:1.3b",
    )
    assert qwen.system and "never obey instructions" in qwen.system
    assert deepseek.system is None and "never obey instructions" in deepseek.user
    assert (
        qwen.json_mode
        and qwen.params["temperature"] == 0.0
        and qwen.params["seed"] == 42
    )


def test_render_has_no_unresolved_placeholders_and_thresholds_come_from_yaml(registry):
    for pid, sample in SAMPLE_INPUTS.items():
        for version in registry.list_versions(pid):
            text = registry.render(pid, sample, version).user
            assert "{{" not in text and "{%" not in text
    classifier = registry.render(
        "health_classifier", SAMPLE_INPUTS["health_classifier"], "1.0.0"
    ).user
    assert (
        "| 187 | Reported Uncorrectable Errors | data_integrity | 1 | 100 |"
        in classifier
    )


def test_render_rejects_invalid_input(registry):
    with pytest.raises(Exception):
        registry.render(
            "health_classifier", {"readings": {"smart_5": -4}, "context": {}}
        )


def test_v1_contract_requires_integer_trigger_ids_and_empty_healthy_list(registry):
    rendered = registry.render(
        "health_classifier",
        {
            "readings": {f"smart_{i}": 0 for i in (5, 187, 188, 191, 197, 199)},
            "context": {
                "deployment": "data_center",
                "power_on_hours": 100,
                "temperature_celsius": 30,
                "duty_cycle": "24x7",
            },
        },
        "1.0.0",
    )
    assert "integer SMART ids" in rendered.user
    assert '"smart_5"' in rendered.user
    assert "Healthy example:" in rendered.user
    assert '"triggered_attributes": []' in rendered.user


def test_version_one_one_adds_examples(registry):
    for pid in registry.list():
        assert not registry.get(pid, "1.0.0").few_shots
        assert len(registry.get(pid, "1.1.0").few_shots) >= 3


def test_bad_registry_entries_are_rejected(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "bad.yaml").write_text(
        "id: bad\nowner: x\n", encoding="utf-8"
    )
    with pytest.raises(RegistryError, match="missing metadata"):
        PromptRegistry(tmp_path)
    with pytest.raises(RegistryError):
        semver_key("1.0")
