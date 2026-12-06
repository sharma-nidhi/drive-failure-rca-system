"""Pydantic v2 input/output schemas for the four prompts, plus the SOP rule engine."""

from importlib import import_module

from .classifier import ClassifierInput, ClassifierOutput
from .common import (
    SMART_IDS,
    Action,
    Assessment,
    DriveContext,
    FailureCategory,
    HealthStatus,
    ParseStatus,
    SmartReadings,
    Urgency,
    Verdict,
    ViolationCode,
)
from .extractor import ExtractorInput, ExtractorOutput
from .reporter import ReporterInput, ReporterOutput
from .validator import ValidatorInput, ValidatorOutput


def resolve_schema(dotted_path: str):
    """Resolve 'schemas.extractor.ExtractorInput' (as written in a registry entry) to the class."""
    module_path, _, class_name = dotted_path.rpartition(".")
    return getattr(import_module(module_path), class_name)


__all__ = [
    "SMART_IDS",
    "Action",
    "Assessment",
    "ClassifierInput",
    "ClassifierOutput",
    "DriveContext",
    "ExtractorInput",
    "ExtractorOutput",
    "FailureCategory",
    "HealthStatus",
    "ParseStatus",
    "ReporterInput",
    "ReporterOutput",
    "SmartReadings",
    "Urgency",
    "ValidatorInput",
    "ValidatorOutput",
    "Verdict",
    "ViolationCode",
    "resolve_schema",
]
