"""Prompt 2 - health_classifier: structured readings + context -> health verdict."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import DriveContext, FailureCategory, HealthStatus, SmartId, SmartReadings


class ClassifierInput(BaseModel):
    readings: SmartReadings
    context: DriveContext


class ClassifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    health_status: HealthStatus
    failure_category: FailureCategory
    triggered_attributes: list[SmartId]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=20, max_length=400)

    @model_validator(mode="after")
    def verdict_fields_are_coherent(self):
        """Business rules of the triage policy."""
        triggered = self.triggered_attributes
        if len(set(triggered)) != len(triggered):
            raise ValueError("triggered_attributes must not contain duplicates")
        healthy = self.health_status == HealthStatus.HEALTHY
        if healthy and (triggered or self.failure_category != FailureCategory.NONE):
            raise ValueError(
                "Healthy requires failure_category 'none' and no triggered_attributes"
            )
        if not healthy and (
            not triggered or self.failure_category == FailureCategory.NONE
        ):
            raise ValueError(
                "At_Risk/Critical require triggered_attributes and a failure_category other than 'none'"
            )
        if (
            self.failure_category == FailureCategory.MULTIPLE_FAILURES
            and len(triggered) < 2
        ):
            raise ValueError(
                "multiple_failures requires at least two triggered_attributes"
            )
        return self
