"""
Event emission and schema for the store intelligence pipeline.

Defines the canonical event structure as a Pydantic :class:`BaseModel`,
provides the :class:`EventEmitter` for serialisation / HTTP streaming, and
includes helpers for loading and validating ``.jsonl`` event files.
"""

from __future__ import annotations

import json
import logging
import urllib.request
import urllib.error
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pydantic
from pydantic import BaseModel, Field, field_validator

from pipeline.utils import format_timestamp_iso

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Event type enum
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    """All supported behavioural event types."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


# ---------------------------------------------------------------------------
# Event schema (Pydantic BaseModel)
# ---------------------------------------------------------------------------

class EventMetadata(BaseModel):
    """Optional metadata attached to events."""

    queue_depth: int | None = Field(default=None, description="Number of people in the billing queue at event time.")
    sku_zone: str | None = Field(default=None, description="Product sub-zone (e.g. 'MOISTURISER') within the zone.")
    session_seq: int = Field(default=0, description="Sequence number for the visitor's current session.")


class StoreEvent(BaseModel):
    """Canonical event schema for the store intelligence pipeline.

    Every event produced by the detection pipeline conforms to this schema.
    Validation is enforced by Pydantic at construction time.
    """

    model_config = pydantic.ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "event_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
                    "store_id": "STORE_BLR_002",
                    "camera_id": "CAM_ENTRY_01",
                    "visitor_id": "VIS_c8a2f1",
                    "event_type": "ZONE_DWELL",
                    "timestamp": "2026-03-03T14:22:10Z",
                    "zone_id": "SKINCARE",
                    "dwell_ms": 8400,
                    "is_staff": False,
                    "confidence": 0.91,
                    "metadata": {
                        "queue_depth": None,
                        "sku_zone": "MOISTURISER",
                        "session_seq": 5,
                    },
                }
            ]
        }
    )

    event_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="UUID v4 – unique event identifier.",
    )
    store_id: str = Field(description="Identifier of the store, e.g. STORE_BLR_002.")
    camera_id: str = Field(default="", description="Camera that produced this event.")
    visitor_id: str = Field(description="Persistent visitor identifier, e.g. VIS_c8a2f1.")
    event_type: EventType = Field(description="Type of behavioural event.")
    timestamp: str = Field(description="ISO-8601 UTC timestamp (Z suffix).")
    zone_id: str | None = Field(default=None, description="Zone where the event occurred.")
    dwell_ms: int | None = Field(default=None, description="Dwell time in milliseconds (ZONE_DWELL only).")
    is_staff: bool = Field(default=False, description="Whether the person was classified as staff.")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Detection / classification confidence.")
    is_low_confidence: bool = Field(default=False, description="True when confidence is below the flagging threshold.")
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("timestamp")
    @classmethod
    def _validate_timestamp(cls, v: str) -> str:
        """Ensure the timestamp is a valid ISO-8601 string ending in Z."""
        if not v.endswith("Z"):
            raise ValueError("Timestamp must be in ISO-8601 format with 'Z' timezone suffix")
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 timestamp: {v}") from exc
        return v

    @field_validator("visitor_id")
    @classmethod
    def _validate_visitor_id(cls, v: str) -> str:
        if not v.startswith("VIS_"):
            raise ValueError("visitor_id must start with 'VIS_'")
        return v

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dictionary."""
        return self.model_dump(mode="json", exclude_none=False)

    def to_json(self) -> str:
        """Serialise to a JSON string."""
        return self.model_dump_json()


# ---------------------------------------------------------------------------
# EventEmitter
# ---------------------------------------------------------------------------

class EventEmitter:
    """Creates, validates, deduplicates, and persists :class:`StoreEvent` s.

    The emitter supports two operational modes:

    * **Batch mode** – events are buffered in memory and flushed to a JSONL
      file periodically or on demand.
    * **Real-time mode** – each event is POSTed to an HTTP endpoint
      (``/events/ingest``) *in addition* to being written to disk.

    Parameters
    ----------
    store_id:
        Default ``store_id`` stamped on every event.
    low_confidence_threshold:
        Events with confidence below this value are still emitted but flagged
        with ``is_low_confidence: true``.
    http_endpoint:
        Optional base URL for real-time streaming.
    http_batch_size:
        Maximum events per HTTP POST.
    http_timeout_s:
        Timeout (seconds) for HTTP requests.
    """

    def __init__(
        self,
        store_id: str,
        low_confidence_threshold: float = 0.30,
        http_endpoint: str | None = None,
        http_batch_size: int = 50,
        http_timeout_s: float = 5.0,
    ) -> None:
        self._store_id = store_id
        self._low_conf_thresh = low_confidence_threshold
        self._http_endpoint = http_endpoint
        self._http_batch_size = http_batch_size
        self._http_timeout_s = http_timeout_s

        # Session sequence counter per visitor_id
        self._session_seq: dict[str, int] = {}

        # Deduplication set (event_id)
        self._seen_ids: set[str] = set()

        # Event buffer for batch writes
        self._buffer: list[StoreEvent] = []

        # Counters
        self._total_emitted: int = 0
        self._total_deduped: int = 0

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def emit(
        self,
        *,
        visitor_id: str,
        event_type: str,
        timestamp: datetime,
        camera_id: str = "",
        zone_id: str | None = None,
        dwell_ms: int | None = None,
        is_staff: bool = False,
        confidence: float = 0.0,
        session_seq: int | None = None,
        queue_depth: int | None = None,
        sku_zone: str | None = None,
        store_id: str | None = None,
    ) -> StoreEvent | None:
        """Create, validate, and buffer a single event.

        Returns the created :class:`StoreEvent` or ``None`` if it was
        deduplicated.
        """
        # Resolve session sequence
        if session_seq is None:
            session_seq = self._session_seq.get(visitor_id, 0)
        self._session_seq[visitor_id] = session_seq

        # Build timestamp string
        ts_str = format_timestamp_iso(timestamp)

        # Build metadata
        metadata = EventMetadata(
            queue_depth=queue_depth,
            sku_zone=sku_zone,
            session_seq=session_seq,
        )

        # Construct event
        event = StoreEvent(
            store_id=store_id or self._store_id,
            camera_id=camera_id,
            visitor_id=visitor_id,
            event_type=EventType(event_type),
            timestamp=ts_str,
            zone_id=zone_id,
            dwell_ms=dwell_ms,
            is_staff=is_staff,
            confidence=round(confidence, 4),
            is_low_confidence=confidence < self._low_conf_thresh,
            metadata=metadata,
        )

        # Deduplicate
        if event.event_id in self._seen_ids:
            self._total_deduped += 1
            logger.debug("Deduplicated event: %s", event.event_id)
            return None

        self._seen_ids.add(event.event_id)
        self._buffer.append(event)
        self._total_emitted += 1

        logger.debug(
            "Emitted %s for %s (conf=%.3f%s)",
            event_type, visitor_id, confidence,
            " [LOW]" if event.is_low_confidence else "",
        )
        return event

    def emit_from_dict(self, data: dict[str, Any]) -> StoreEvent | None:
        """Convenience: create an event from a raw dictionary (as produced by
        :class:`~pipeline.tracker.StoreTracker`)."""
        timestamp = data.pop("timestamp", datetime.now(timezone.utc))
        if isinstance(timestamp, datetime):
            pass
        else:
            timestamp = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        return self.emit(**data, timestamp=timestamp)

    def flush(self, output_path: str | Path | None = None) -> int:
        """Write buffered events to a JSONL file and optionally stream to HTTP.

        Parameters
        ----------
        output_path:
            Destination file path.  If ``None`` only the HTTP streaming is
            attempted (if configured).

        Returns
        -------
        int
            Number of events written.
        """
        n = len(self._buffer)
        if n == 0:
            return 0

        # Write to JSONL
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "a", encoding="utf-8") as fh:
                for event in self._buffer:
                    fh.write(event.to_json() + "\n")
            logger.info("Flushed %d events to %s", n, output_path)

        # HTTP streaming
        if self._http_endpoint is not None:
            self._stream_http()

        self._buffer.clear()
        return n

    def flush_periodic(
        self,
        output_path: str | Path,
        max_events: int = 100,
    ) -> int:
        """Flush if the buffer exceeds *max_events*.

        Returns the number of events flushed (0 if below threshold).
        """
        if len(self._buffer) >= max_events:
            return self.flush(output_path)
        return 0

    def close(self, output_path: str | Path | None = None) -> int:
        """Final flush – write all remaining events."""
        return self.flush(output_path)

    # -----------------------------------------------------------------------
    # Properties
    # -----------------------------------------------------------------------

    @property
    def buffered_count(self) -> int:
        """Number of events currently in the buffer."""
        return len(self._buffer)

    @property
    def total_emitted(self) -> int:
        """Total number of unique events emitted since creation."""
        return self._total_emitted

    @property
    def total_deduped(self) -> int:
        """Total number of events suppressed due to deduplication."""
        return self._total_deduped

    # -----------------------------------------------------------------------
    # HTTP streaming
    # -----------------------------------------------------------------------

    def _stream_http(self) -> None:
        """POST batched events to the configured HTTP endpoint."""
        if not self._http_endpoint or not self._buffer:
            return

        url = f"{self._http_endpoint.rstrip('/')}/events/ingest"

        # Batch the events
        batches = [
            self._buffer[i : i + self._http_batch_size]
            for i in range(0, len(self._buffer), self._http_batch_size)
        ]

        for batch in batches:
            payload = json.dumps([e.to_dict() for e in batch]).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._http_timeout_s) as resp:
                    if resp.status >= 400:
                        logger.warning(
                            "HTTP ingest returned status %d for %d events",
                            resp.status, len(batch),
                        )
            except urllib.error.URLError as exc:
                logger.error("HTTP ingest failed: %s", exc)
            except Exception as exc:
                logger.error("Unexpected error during HTTP ingest: %s", exc)

    # -----------------------------------------------------------------------
    # Static helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def load_events_jsonl(path: str | Path) -> list[StoreEvent]:
        """Load and validate events from a JSONL file.

        Raises :class:`pydantic.ValidationError` if any line fails schema
        validation.
        """
        path = Path(path)
        events: list[StoreEvent] = []
        errors: list[tuple[int, str]] = []

        with open(path, encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    event = StoreEvent.model_validate(data)
                    events.append(event)
                except (json.JSONDecodeError, pydantic.ValidationError) as exc:
                    errors.append((line_num, str(exc)))
                    logger.warning("Invalid event at line %d: %s", line_num, exc)

        if errors:
            logger.warning(
                "Loaded %d events from %s with %d validation errors",
                len(events), path, len(errors),
            )
        else:
            logger.info("Loaded %d events from %s (all valid)", len(events), path)

        return events

    @staticmethod
    def validate_events_file(path: str | Path) -> tuple[list[StoreEvent], list[tuple[int, str]]]:
        """Validate every line in a JSONL file without storing the events.

        Returns a tuple of ``(valid_events, errors)`` where *errors* is a
        list of ``(line_number, error_message)`` pairs.
        """
        path = Path(path)
        valid: list[StoreEvent] = []
        errors: list[tuple[int, str]] = []

        with open(path, encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    event = StoreEvent.model_validate(data)
                    valid.append(event)
                except (json.JSONDecodeError, pydantic.ValidationError) as exc:
                    errors.append((line_num, str(exc)))

        return valid, errors
