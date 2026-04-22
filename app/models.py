"""
Pydantic models for the Store Intelligence API.

Defines all request/response schemas and validation logic for
event ingestion, metrics, funnel analysis, heatmap, anomalies, and health checks.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Allowed event types
# ---------------------------------------------------------------------------
VALID_EVENT_TYPES = frozenset(
    {
        "ENTRY",
        "EXIT",
        "ZONE_ENTER",
        "ZONE_EXIT",
        "ZONE_DWELL",
        "BILLING_QUEUE_JOIN",
        "BILLING_QUEUE_ABANDON",
        "REENTRY",
    }
)


# ---------------------------------------------------------------------------
# Ingestion models
# ---------------------------------------------------------------------------
class EventMetadata(BaseModel):
    """Optional metadata attached to a detection event."""

    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = 0

    @field_validator("session_seq", mode="before")
    @classmethod
    def normalize_session_seq(cls, v: object) -> int:
        """Treat null sequence values from pipeline output as zero."""
        return 0 if v is None else v


class StoreEvent(BaseModel):
    """A single detection event produced by the store camera system."""

    event_id: str
    store_id: str
    camera_id: str
    visitor_id: str
    event_type: str
    timestamp: str
    zone_id: Optional[str] = None
    dwell_ms: int = 0
    is_staff: bool = False
    confidence: float = 1.0
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("dwell_ms", mode="before")
    @classmethod
    def normalize_dwell_ms(cls, v: object) -> int:
        """Treat null dwell values as zero so ingestion remains robust."""
        return 0 if v is None else v

    @field_validator("metadata", mode="before")
    @classmethod
    def normalize_metadata(cls, v: object) -> dict:
        """Allow null metadata payloads by mapping them to an empty object."""
        return {} if v is None else v

    @field_validator("event_type")
    @classmethod
    def validate_event_type(cls, v: str) -> str:
        """Ensure event_type is one of the allowed values."""
        v_upper = v.upper().strip()
        if v_upper not in VALID_EVENT_TYPES:
            raise ValueError(
                f"Invalid event_type '{v}'. Must be one of: {sorted(VALID_EVENT_TYPES)}"
            )
        return v_upper

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        """Ensure timestamp is a valid ISO-8601 string."""
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid ISO-8601 timestamp: '{v}'. "
                f"Expected format: YYYY-MM-DDTHH:MM:SS[.ffffff][+/-HH:MM|Z]"
            ) from exc
        return v

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        """Clamp confidence to [0.0, 1.0]."""
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {v}")
        return v


class EventBatch(BaseModel):
    """A batch of detection events submitted for ingestion."""

    events: list[StoreEvent]

    @field_validator("events")
    @classmethod
    def validate_batch_size(cls, v: list[StoreEvent]) -> list[StoreEvent]:
        """Enforce maximum batch size of 500 events."""
        if len(v) > 500:
            raise ValueError(
                f"Event batch size ({len(v)}) exceeds maximum of 500 events"
            )
        return v


class IngestResponse(BaseModel):
    """Response returned after ingesting an event batch."""

    accepted: int
    rejected: int
    errors: list[dict]


# ---------------------------------------------------------------------------
# Metrics models
# ---------------------------------------------------------------------------
class StoreMetrics(BaseModel):
    """Aggregated real-time metrics for a single store."""

    store_id: str
    timestamp: str
    unique_visitors: int
    conversion_rate: float
    avg_dwell_per_zone: dict[str, float]
    queue_depth: int
    current_queue_depth: int
    abandonment_rate: float
    total_revenue: float


# ---------------------------------------------------------------------------
# Funnel models
# ---------------------------------------------------------------------------
class FunnelStage(BaseModel):
    """A single stage in the conversion funnel."""

    stage: str
    visitors: int
    dropoff_pct: float


class FunnelResponse(BaseModel):
    """Conversion funnel response for a store."""

    store_id: str
    window_start: str
    window_end: str
    stages: list[FunnelStage]


# ---------------------------------------------------------------------------
# Heatmap models
# ---------------------------------------------------------------------------
class HeatmapZone(BaseModel):
    """Heatmap data for a single zone."""

    zone_id: str
    visit_count: int
    avg_dwell_ms: int
    intensity: float
    data_confidence: bool


class HeatmapResponse(BaseModel):
    """Heatmap response for a store."""

    store_id: str
    zones: list[HeatmapZone]


# ---------------------------------------------------------------------------
# Anomaly models
# ---------------------------------------------------------------------------
class AnomalyItem(BaseModel):
    """A single detected anomaly."""

    anomaly_type: str
    severity: str
    description: str
    detected_at: str
    suggested_action: str
    metric_value: Optional[float] = None

    @field_validator("severity")
    @classmethod
    def validate_severity(cls, v: str) -> str:
        """Ensure severity is one of the allowed levels."""
        allowed = {"INFO", "WARN", "CRITICAL"}
        v_upper = v.upper().strip()
        if v_upper not in allowed:
            raise ValueError(f"severity must be one of {allowed}, got '{v}'")
        return v_upper


class AnomaliesResponse(BaseModel):
    """Anomaly detection response for a store."""

    store_id: str
    anomalies: list[AnomalyItem]


# ---------------------------------------------------------------------------
# Health models
# ---------------------------------------------------------------------------
class HealthStoreStatus(BaseModel):
    """Per-store health status."""

    store_id: str
    last_event_ts: Optional[str] = None
    status: str


class HealthResponse(BaseModel):
    """Overall service health response."""

    status: str
    uptime_seconds: float
    stores: list[HealthStoreStatus]
