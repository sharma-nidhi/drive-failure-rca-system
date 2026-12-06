"""File-based prompt registry: versioned, owned, tagged prompts retrievable by id + version + model.

registry = PromptRegistry()
registry.list()                                   # ['health_classifier', ...]
registry.list_versions("smart_extractor")         # ['1.0.0', '1.1.0']
spec = registry.get("health_classifier", version="1.0.0", model="mistral:latest")
rendered = registry.render("health_classifier", {"readings": {...}, "context": {...}}, model="qwen2.5:0.5b")
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from jinja2 import Environment, StrictUndefined

from schemas import resolve_schema
from schemas.rules import prompt_globals

SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")

TOP_LEVEL_FIELDS = (
    "id",
    "owner",
    "description",
    "task_type",
    "input_schema",
    "output_schema",
    "versions",
    "changelog",
)
VERSION_FIELDS = (
    "created_at",
    "template",
    "default_params",
    "model_variants",
    "system",
    "instruction",
    "output_contract",
)


class RegistryError(ValueError):
    pass


def semver_key(version: str) -> tuple[int, int, int]:
    match = SEMVER.match(version)
    if not match:
        raise RegistryError(
            f"'{version}' is not a semantic version (expected MAJOR.MINOR.PATCH)"
        )
    return tuple(int(p) for p in match.groups())  # type: ignore[return-value]


@dataclass(frozen=True)
class PromptSpec:
    """One prompt at one version, with model variants resolved for `model` (if given)."""

    id: str
    version: str
    owner: str
    description: str
    task_type: str
    tags: list[str]
    input_schema: str
    output_schema: str
    created_at: str
    template: str
    system: str
    instruction: str
    few_shots: list[dict[str, Any]]
    output_contract: str
    default_params: dict[str, Any]
    model_variants: dict[str, dict[str, Any]]
    changelog: list[dict[str, str]]
    available_versions: list[str]
    model: Optional[str] = None
    variant: dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> dict[str, Any]:
        return {**self.default_params, **self.variant.get("params", {})}


@dataclass(frozen=True)
class RenderedPrompt:
    prompt_id: str
    version: str
    model: Optional[str]
    system: Optional[str]
    user: str
    params: dict[str, Any]
    json_mode: bool
    strip_think_tags: bool


class PromptRegistry:
    def __init__(self, registry_dir: Optional[Path] = None):
        self.registry_dir = (
            Path(registry_dir) if registry_dir else Path(__file__).resolve().parent
        )
        self.prompts_dir = self.registry_dir / "prompts"
        self._entries: dict[str, dict[str, Any]] = {}
        self._env = Environment(
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=False,
        )
        self.load()

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        self._entries = {}
        for path in sorted(self.prompts_dir.glob("*.yaml")):
            with open(path, "r", encoding="utf-8") as f:
                entry = yaml.safe_load(f)
            self._check_entry(entry, path.name)
            self._entries[entry["id"]] = entry

    @staticmethod
    def _check_entry(entry: dict[str, Any], filename: str) -> None:
        missing = [k for k in TOP_LEVEL_FIELDS if not entry.get(k)]
        if missing:
            raise RegistryError(f"{filename}: missing metadata {missing}")
        for version, data in entry["versions"].items():
            semver_key(version)
            absent = [k for k in VERSION_FIELDS if k not in data]
            if absent:
                raise RegistryError(f"{filename} v{version}: missing fields {absent}")

    # ---------------------------------------------------------------- retrieval
    def list(self) -> list[str]:
        return sorted(self._entries)

    def list_versions(self, prompt_id: str) -> list[str]:
        return sorted(self._entry(prompt_id)["versions"], key=semver_key)

    def list_with_metadata(self) -> list[dict[str, Any]]:
        rows = []
        for pid in self.list():
            entry = self._entry(pid)
            for version in self.list_versions(pid):
                rows.append(
                    {
                        "id": pid,
                        "version": version,
                        "owner": entry["owner"],
                        "task_type": entry["task_type"],
                        "tags": entry.get("tags", []),
                        "created_at": entry["versions"][version]["created_at"],
                        "is_default": version == entry["default_version"],
                    }
                )
        return rows

    def _entry(self, prompt_id: str) -> dict[str, Any]:
        if prompt_id not in self._entries:
            raise KeyError(f"Unknown prompt '{prompt_id}'. Available: {self.list()}")
        return self._entries[prompt_id]

    def resolve_version(self, prompt_id: str, version: Optional[str] = None) -> str:
        entry = self._entry(prompt_id)
        if version in (None, "default"):
            return entry["default_version"]
        if version == "latest":
            return self.list_versions(prompt_id)[-1]
        if version not in entry["versions"]:
            raise KeyError(
                f"Prompt '{prompt_id}' has no version '{version}'. Available: {self.list_versions(prompt_id)}"
            )
        return version

    def get(
        self, prompt_id: str, version: Optional[str] = None, model: Optional[str] = None
    ) -> PromptSpec:
        entry = self._entry(prompt_id)
        version = self.resolve_version(prompt_id, version)
        data = entry["versions"][version]
        return PromptSpec(
            id=prompt_id,
            version=version,
            owner=entry["owner"],
            description=data.get("description", entry["description"]),
            task_type=entry["task_type"],
            tags=entry.get("tags", []),
            input_schema=entry["input_schema"],
            output_schema=entry["output_schema"],
            created_at=data["created_at"],
            template=data["template"],
            system=data["system"].strip(),
            instruction=data["instruction"].strip(),
            few_shots=data.get("few_shots") or [],
            output_contract=data["output_contract"].strip(),
            default_params=data["default_params"],
            model_variants=data["model_variants"],
            changelog=entry["changelog"],
            available_versions=self.list_versions(prompt_id),
            model=model,
            variant=self._resolve_variant(data["model_variants"], model),
        )

    @staticmethod
    def _resolve_variant(
        variants: dict[str, dict[str, Any]], model: Optional[str]
    ) -> dict[str, Any]:
        """default <- family (name before ':') <- exact model name."""
        merged = dict(variants.get("default", {}))
        if model:
            for key in (model.split(":")[0], model):
                if key in variants:
                    merged.update(variants[key])
        return merged

    def input_model(self, prompt_id: str):
        return resolve_schema(self._entry(prompt_id)["input_schema"])

    def output_model(self, prompt_id: str):
        return resolve_schema(self._entry(prompt_id)["output_schema"])

    # ---------------------------------------------------------------- rendering
    def render(
        self,
        prompt_id: str,
        input_data: Any,
        version: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RenderedPrompt:
        spec = self.get(prompt_id, version, model)
        validated = self.input_model(prompt_id).model_validate(
            input_data
        )  # typed variables: reject bad input early
        fields = validated.model_dump(mode="json")

        variables: dict[str, Any] = dict(prompt_globals())
        variables.update(
            instruction=spec.instruction, output_contract=spec.output_contract
        )
        for name, value in fields.items():
            variables[name if isinstance(value, str) else f"{name}_json"] = (
                value if isinstance(value, str) else _dump(value)
            )
        variables["few_shots"] = [
            {"input_text": _text(ex["input"]), "output_text": _dump(ex["output"])}
            for ex in spec.few_shots
        ]

        user = self._env.from_string(spec.template).render(**variables).strip()
        system: Optional[str] = spec.system
        variant = spec.variant
        if variant.get("extra_instructions"):
            user = f"{user}\n\n{variant['extra_instructions']}"
        if not variant.get("system_role", True):
            user, system = f"{system}\n\n{user}", None
        return RenderedPrompt(
            prompt_id=prompt_id,
            version=spec.version,
            model=model,
            system=system,
            user=user,
            params=spec.params,
            json_mode=bool(variant.get("json_mode", False)),
            strip_think_tags=bool(variant.get("strip_think_tags", False)),
        )

    def token_text(self, prompt_id: str, version: str, sample_input: Any) -> str:
        """Full text the model sees (system + user) for one sample input; used for token counting."""
        rendered = self.render(prompt_id, sample_input, version)
        return (
            f"{rendered.system}\n\n{rendered.user}"
            if rendered.system
            else rendered.user
        )

    def __repr__(self) -> str:
        return f"PromptRegistry({len(self._entries)} prompts: {self.list()})"


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else _dump(value)


_default: Optional[PromptRegistry] = None


def get_registry() -> PromptRegistry:
    global _default
    if _default is None:
        _default = PromptRegistry()
    return _default


if __name__ == "__main__":
    reg = PromptRegistry()
    print(reg)
    for row in reg.list_with_metadata():
        print(
            f"  {row['id']:<18} v{row['version']:<6} {row['task_type']:<15} owner={row['owner']} default={row['is_default']}"
        )
