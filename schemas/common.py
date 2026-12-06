"""Shared enums and nested models used by every prompt's input/output schema."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

SmartId = Literal[5, 187, 188, 191, 197, 199]
SMART_IDS = (5, 187, 188, 191, 197, 199)


class HealthStatus(str, Enum):
    HEALTHY = "Healthy"
    AT_RISK = "At_Risk"
    CRITICAL = "Critical"


class FailureCategory(str, Enum):
    NONE = "none"
    MEDIA_DEGRADATION = "media_degradation"
    DATA_INTEGRITY = "data_integrity"
    FIRMWARE_ISSUE = "firmware_issue"
    ENVIRONMENTAL_DAMAGE = "environmental_damage"
    ACTIVE_MEDIA_FAILURE = "active_media_failure"
    INTERFACE_PATH = "interface_path"
    MULTIPLE_FAILURES = "multiple_failures"


class ParseStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    NO_SMART_DATA = "no_smart_data"


class Action(str, Enum):
    NO_ACTION = "NO_ACTION"
    MONITOR = "MONITOR"
    CHECK_INTERFACE = "CHECK_INTERFACE"
    PLAN_REPLACEMENT = "PLAN_REPLACEMENT"
    REPLACE_IMMEDIATELY = "REPLACE_IMMEDIATELY"


class Urgency(str, Enum):
    ROUTINE = "ROUTINE"
    SOON = "SOON"
    URGENT = "URGENT"


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class ViolationCode(str, Enum):
    MISSED_ATTRIBUTE = "MISSED_ATTRIBUTE"
    FALSE_ATTRIBUTE = "FALSE_ATTRIBUTE"
    WRONG_HEALTH_STATUS = "WRONG_HEALTH_STATUS"
    WRONG_CATEGORY = "WRONG_CATEGORY"


class SmartReadings(BaseModel):
    """RAW values of the six monitored SMART attributes. None means not reported."""

    model_config = ConfigDict(extra="forbid")

    smart_5: Optional[int] = Field(None, ge=0, description="Retired Sectors (raw)")
    smart_187: Optional[int] = Field(
        None, ge=0, description="Reported Uncorrectable Errors (raw)"
    )
    smart_188: Optional[int] = Field(None, ge=0, description="Command Timeout (raw)")
    smart_191: Optional[int] = Field(None, ge=0, description="Shock Count (raw)")
    smart_197: Optional[int] = Field(None, ge=0, description="Pending Spare (raw)")
    smart_199: Optional[int] = Field(None, ge=0, description="CRC Error Count (raw)")

    def get(self, smart_id: int) -> Optional[int]:
        return getattr(self, f"smart_{smart_id}")


class DriveContext(BaseModel):
    """Operating context of the drive (nested in classifier and reporter inputs)."""

    deployment: Literal["data_center", "enterprise_nas", "edge_site"]
    power_on_hours: int = Field(ge=0, le=200_000)
    temperature_celsius: int = Field(ge=0, le=80)
    duty_cycle: Literal["24x7", "8x5"]
    operator_note: Optional[str] = Field(None, max_length=500)


class Assessment(BaseModel):
    """A drive-health assessment. Input to the validator and reporter prompts."""

    health_status: HealthStatus
    failure_category: FailureCategory
    triggered_attributes: list[SmartId]
