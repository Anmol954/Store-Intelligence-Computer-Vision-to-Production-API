"""
Event ingestion logic for the Store Intelligence API.

Handles validation, deduplication, and persistent storage of detection
events and POS transactions. All database writes use UPSERT semantics
so ingestion is safe to retry.
"""

from __future__ import annotations

import csv
import io
import logging
import time
from typing import Any

from pydantic import ValidationError

from app.database import get_connection, insert_events, insert_pos_transactions
from app.logging_config import trace_id_ctx
from app.models import IngestResponse, StoreEvent

logger = logging.getLogger(__name__)


def _event_to_dict(event: StoreEvent) -> dict[str, Any]:
    """Convert a validated StoreEvent into a flat dictionary for DB insertion."""
    return {
        "event_id": event.event_id,
        "store_id": event.store_id,
        "camera_id": event.camera_id,
        "visitor_id": event.visitor_id,
        "event_type": event.event_type,
        "timestamp": event.timestamp,
        "zone_id": event.zone_id,
        "dwell_ms": event.dwell_ms,
        "is_staff": event.is_staff,
        "confidence": event.confidence,
        "queue_depth": event.metadata.queue_depth,
        "sku_zone": event.metadata.sku_zone,
        "session_seq": event.metadata.session_seq,
    }


def ingest_events(
    db_path: str,
    events: list[StoreEvent],
) -> IngestResponse:
    """
    Validate, deduplicate, and persist a batch of detection events.

    Each event is validated against the Pydantic schema (event_type enum,
    ISO-8601 timestamp, confidence bounds). Duplicate ``event_id`` values
    within the same batch are silently dropped. Events already present in
    the database are updated via UPSERT rather than rejected.

    Args:
        db_path: Path to the SQLite database file.
        events: List of :class:`StoreEvent` objects to ingest.

    Returns:
        An :class:`IngestResponse` with accepted/rejected counts and
        per-event error details.
    """
    start_ms = time.perf_counter()
    accepted = 0
    rejected = 0
    errors: list[dict[str, Any]] = []
    unique_events: dict[str, StoreEvent] = {}

    # --- Deduplicate within the batch ---
    for event in events:
        eid = event.event_id
        if eid in unique_events:
            rejected += 1
            errors.append({
                "event_id": eid,
                "error": f"Duplicate event_id within batch: {eid}",
            })
        else:
            unique_events[eid] = event

    # --- Validate each unique event ---
    valid_rows: list[dict[str, Any]] = []
    for eid, event in unique_events.items():
        try:
            # Re-validate (ensures contract if called with raw data)
            StoreEvent.model_validate(event.model_dump())
            valid_rows.append(_event_to_dict(event))
        except ValidationError as exc:
            rejected += 1
            errors.append({
                "event_id": eid,
                "error": exc.errors(),
            })

    # --- Persist ---
    if valid_rows:
        with get_connection(db_path) as conn:
            batch_accepted, batch_rejected = insert_events(conn, valid_rows)
            accepted += batch_accepted
            rejected += batch_rejected

    latency_ms = round((time.perf_counter() - start_ms) * 1000, 2)
    store_ids = {e.store_id for e in events}

    logger.info(
        "Event ingestion completed",
        extra={
            "endpoint": "/events/ingest",
            "latency_ms": latency_ms,
            "event_count": len(events),
            "status_code": 200 if rejected == 0 else 207,
            "accepted": accepted,
            "rejected": rejected,
            "store_id": ",".join(sorted(store_ids)) if store_ids else None,
        },
    )

    return IngestResponse(accepted=accepted, rejected=rejected, errors=errors)


def ingest_pos_transactions(
    db_path: str,
    csv_content: str,
) -> int:
    """
    Parse a CSV payload of POS transactions and persist them.

    Expected CSV columns: ``store_id``, ``transaction_id``, ``timestamp``,
    ``basket_value_inr``.  Malformed rows are silently skipped.

    Args:
        db_path: Path to the SQLite database file.
        csv_content: Raw CSV string.

    Returns:
        Number of transactions successfully inserted.
    """
    start_ms = time.perf_counter()
    transactions: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(csv_content))

    required_cols = {"store_id", "transaction_id", "timestamp", "basket_value_inr"}
    if reader.fieldnames and not required_cols.issubset(set(reader.fieldnames)):
        missing = required_cols - set(reader.fieldnames)
        raise ValueError(f"POS CSV missing required columns: {missing}")

    for row_num, row in enumerate(reader, start=2):
        try:
            transactions.append({
                "store_id": row["store_id"].strip(),
                "transaction_id": row["transaction_id"].strip(),
                "timestamp": row["timestamp"].strip(),
                "basket_value_inr": float(row["basket_value_inr"]),
            })
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Skipping POS CSV row %d: %s", row_num, exc)

    inserted = 0
    if transactions:
        with get_connection(db_path) as conn:
            inserted = insert_pos_transactions(conn, transactions)

    latency_ms = round((time.perf_counter() - start_ms) * 1000, 2)

    logger.info(
        "POS ingestion completed",
        extra={
            "endpoint": "/pos/ingest",
            "latency_ms": latency_ms,
            "event_count": inserted,
            "status_code": 200,
        },
    )

    return inserted
