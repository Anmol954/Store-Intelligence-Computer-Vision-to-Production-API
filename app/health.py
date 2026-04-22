"""
Health check module for the Store Intelligence API.

Provides a service-level health endpoint that reports overall uptime,
per-store last-event timestamps, and STALE_FEED warnings when a store
has not sent events in more than 10 minutes.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database import get_connection, get_distinct_stores, get_last_event_timestamp
from app.models import HealthResponse, HealthStoreStatus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STALE_FEED_MINUTES = 10


def get_health(
    db_path: str,
    start_time: datetime,
) -> HealthResponse:
    """
    Compute the overall service health and per-store status.

    For each known store the function checks the timestamp of the most
    recent event.  If no event has been received within the last
    ``STALE_FEED_MINUTES`` minutes, the store is marked as ``STALE_FEED``;
    otherwise it is marked ``OK``.

    The overall service status is ``OK`` if all stores are OK, ``DEGRADED``
    if any store is stale, and ``ERROR`` if the database is unreachable.

    Args:
        db_path: Path to the SQLite database file.
        start_time: The datetime when the service was started (for uptime).

    Returns:
        A :class:`HealthResponse` with overall status and per-store details.
    """
    now = datetime.now(timezone.utc)
    uptime_seconds = round((now - start_time).total_seconds(), 2)

    try:
        with get_connection(db_path) as conn:
            store_ids = get_distinct_stores(conn)
    except Exception as exc:
        logger.error("Health check failed to connect to database: %s", exc)
        return HealthResponse(
            status="ERROR",
            uptime_seconds=uptime_seconds,
            stores=[],
        )

    stale_threshold = now - timedelta(minutes=STALE_FEED_MINUTES)
    has_stale = False
    store_statuses: list[HealthStoreStatus] = []

    for store_id in store_ids:
        try:
            with get_connection(db_path) as conn:
                last_ts = get_last_event_timestamp(conn, store_id)

            if last_ts:
                try:
                    last_dt = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
                    # Make timezone-aware if naive
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=timezone.utc)

                    if last_dt < stale_threshold:
                        status = "STALE_FEED"
                        has_stale = True
                    else:
                        status = "OK"
                except (ValueError, TypeError):
                    status = "OK"
            else:
                status = "NO_DATA"

            store_statuses.append(
                HealthStoreStatus(
                    store_id=store_id,
                    last_event_ts=last_ts,
                    status=status,
                )
            )
        except Exception as exc:
            logger.warning(
                "Health check failed for store %s: %s", store_id, exc
            )
            store_statuses.append(
                HealthStoreStatus(
                    store_id=store_id,
                    last_event_ts=None,
                    status="ERROR",
                )
            )
            has_stale = True

    if has_stale:
        overall_status = "DEGRADED"
    else:
        overall_status = "OK"

    return HealthResponse(
        status=overall_status,
        uptime_seconds=uptime_seconds,
        stores=store_statuses,
    )
