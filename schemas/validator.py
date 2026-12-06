"""Prompt 3 - rule_validator: audit a candidate assessment against the SMART rules."""

from pydantic import BaseModel, ConfigDict, model_validator

from .common import Assessment, HealthStatus, SmartReadings, Verdict, ViolationCode


class ValidatorInput(BaseModel):
    readings: SmartReadings
    candidate: Assessment


class ValidatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    violations: list[ViolationCode]
    corrected_health_status: HealthStatus

    @model_validator(mode="after")
    def verdict_matches_violations(self):
        """Business rule: PASS if and only if there are no violations."""
        if len(set(self.violations)) != len(self.violations):
            raise ValueError("violations must not contain duplicates")
        if (self.verdict == Verdict.PASS) != (not self.violations):
            raise ValueError("verdict must be PASS exactly when violations is empty")
        return self
