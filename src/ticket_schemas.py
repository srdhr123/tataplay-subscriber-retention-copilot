
"""Pydantic schemas for support ticket extraction and retention briefs."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class TicketRecord(BaseModel):
    """Validated structured information extracted from a support ticket."""

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


class RetentionBrief(BaseModel):
    """Validated retention recommendation for a subscriber."""

    subscriber_id: str

    risk_band: Literal["High", "Medium", "Low"]

    recommended_action: str

    policy_source: str
