"""Prompt 1 - smart_extractor: free-text drive log or alert -> structured SMART readings."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import SMART_IDS, ParseStatus, SmartId, SmartReadings


class ExtractorInput(BaseModel):
    raw_text: str = Field(
        min_length=1,
        max_length=8000,
        description="Raw drive log, smartctl table or alert text",
    )


class ExtractorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drive_id: Optional[str] = Field(
        None,
        pattern=r"^[A-Za-z0-9_-]{3,24}$",
        description="Masked drive id, null if absent",
    )
    readings: SmartReadings
    missing_attributes: list[SmartId]
    parse_status: ParseStatus

    @model_validator(mode="after")
    def missing_and_status_match_readings(self):
        """Business rule: missing_attributes and parse_status must be consistent with the readings."""
        actual_missing = {i for i in SMART_IDS if self.readings.get(i) is None}
        if set(self.missing_attributes) != actual_missing or len(
            set(self.missing_attributes)
        ) != len(self.missing_attributes):
            raise ValueError(
                f"missing_attributes must list exactly the null readings {sorted(actual_missing)}"
            )
        expected = (
            ParseStatus.NO_SMART_DATA
            if len(actual_missing) == len(SMART_IDS)
            else ParseStatus.COMPLETE if not actual_missing else ParseStatus.PARTIAL
        )
        if self.parse_status != expected:
            raise ValueError(
                f"parse_status must be '{expected.value}' for these readings"
            )
        return self
