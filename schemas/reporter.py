"""Prompt 4 - rca_reporter: validated assessment -> action plan and short RCA report."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import Action, Assessment, DriveContext, SmartReadings, Urgency


class ReporterInput(BaseModel):
    readings: SmartReadings
    context: DriveContext
    assessment: Assessment


class ReporterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommended_action: Action
    urgency: Urgency
    root_cause: str = Field(min_length=20, max_length=400)
    next_steps: list[str] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def action_matches_urgency(self):
        """Business rules: replacing now is the only URGENT action; doing nothing is always ROUTINE."""
        if (self.recommended_action == Action.REPLACE_IMMEDIATELY) != (
            self.urgency == Urgency.URGENT
        ):
            raise ValueError(
                "REPLACE_IMMEDIATELY must be paired with URGENT (and URGENT only with it)"
            )
        if (
            self.recommended_action == Action.NO_ACTION
            and self.urgency != Urgency.ROUTINE
        ):
            raise ValueError("NO_ACTION must have urgency ROUTINE")
        for step in self.next_steps:
            if not 5 <= len(step) <= 160:
                raise ValueError("each next_steps entry must be 5-160 characters")
        return self
