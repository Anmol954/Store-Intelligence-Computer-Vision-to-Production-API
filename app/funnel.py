"""
Conversion funnel analysis for the Store Intelligence API.

Computes a session-based conversion funnel:
  Entered Store → Browsed Zone → Visited Billing → Purchased

Each visitor is counted at most once per stage, regardless of how many
times they trigger qualifying events (e.g. re-entries do not inflate
funnel counts).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.database import get_connection
from app.models import FunnelResponse, FunnelStage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default time window
# ---------------------------------------------------------------------------

def _today_bounds() -> tuple[str, str]:
    """Return ISO-8601 start/end timestamps for today (UTC)."""
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = now.replace(hour=23, minute=59, second=59, microsecond=999999)
    return start.isoformat(), end.isoformat()


def compute_funnel(
    db_path: str,
    store_id: str,
    start_time: str | None = None,
    end_time: str | None = None,
) -> FunnelResponse:
    """
    Compute the session-based conversion funnel for a store.

    Stages:
    1. **Entered Store** — visitors with at least one ``ENTRY`` or ``REENTRY``
       event (non-staff).
    2. **Browsed Zone** — visitors with at least one ``ZONE_ENTER`` event
       (non-staff).
    3. **Visited Billing** — visitors who entered a zone whose ``zone_id``
       is ``BILLING`` (non-staff).
    4. **Purchased** — visitors who can be correlated with a POS transaction
       (visitor entered billing zone within 5 minutes of a POS transaction
       timestamp).

    Re-entries do NOT double-count a visitor.  Counts are based on
    ``DISTINCT visitor_id``.

    Args:
        db_path: Path to the SQLite database file.
        store_id: The store identifier.
        start_time: Optional ISO-8601 start of analysis window.
            Defaults to start of today (UTC).
        end_time: Optional ISO-8601 end of analysis window.
            Defaults to end of today (UTC).

    Returns:
        A :class:`FunnelResponse` with per-stage visitor counts and
        inter-stage drop-off percentages.
    """
    if start_time is None or end_time is None:
        start_time, end_time = _today_bounds()

    with get_connection(db_path) as conn:
        # Stage 1: Entered Store
        row1 = conn.execute(
            """
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id = ?
              AND is_staff = 0
              AND event_type IN ('ENTRY', 'REENTRY')
              AND timestamp >= ? AND timestamp <= ?
            """,
            (store_id, start_time, end_time),
        ).fetchone()
        entered = row1["cnt"] if row1 else 0

        # Stage 2: Browsed Zone
        row2 = conn.execute(
            """
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id = ?
              AND is_staff = 0
              AND event_type = 'ZONE_ENTER'
              AND timestamp >= ? AND timestamp <= ?
            """,
            (store_id, start_time, end_time),
        ).fetchone()
        browsed = row2["cnt"] if row2 else 0

        # Stage 3: Visited Billing
        row3 = conn.execute(
            """
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id = ?
              AND is_staff = 0
              AND event_type = 'ZONE_ENTER'
              AND zone_id = 'BILLING'
              AND timestamp >= ? AND timestamp <= ?
            """,
            (store_id, start_time, end_time),
        ).fetchone()
        billing = row3["cnt"] if row3 else 0

        # Stage 4: Purchased — visitors correlated with POS transactions.
        # A visitor "purchased" if they entered the billing zone within a
        # 5-minute window of any POS transaction.
        row4 = conn.execute(
            """
            SELECT COUNT(DISTINCT e.visitor_id) AS cnt
            FROM events e
            INNER JOIN pos_transactions pt
                ON pt.store_id = e.store_id
                AND ABS(
                    (julianday(pt.timestamp) - julianday(e.timestamp)) * 24 * 60
                ) <= 5
            WHERE e.store_id = ?
              AND e.is_staff = 0
              AND e.event_type = 'ZONE_ENTER'
              AND e.zone_id = 'BILLING'
              AND e.timestamp >= ? AND e.timestamp <= ?
              AND pt.timestamp >= ? AND pt.timestamp <= ?
            """,
            (store_id, start_time, end_time, start_time, end_time),
        ).fetchone()
        purchased = row4["cnt"] if row4 else 0

    # Build stages with drop-off percentages
    counts = [entered, browsed, billing, purchased]
    stage_names = [
        "Entered Store",
        "Browsed Zone",
        "Visited Billing",
        "Purchased",
    ]

    stages: list[FunnelStage] = []
    for i, (name, count) in enumerate(zip(stage_names, counts)):
        if i == 0:
            dropoff = 0.0
        elif counts[i - 1] > 0:
            dropoff = round(
                ((counts[i - 1] - count) / counts[i - 1]) * 100, 2
            )
        else:
            dropoff = 0.0
        stages.append(FunnelStage(stage=name, visitors=count, dropoff_pct=dropoff))

    return FunnelResponse(
        store_id=store_id,
        window_start=start_time,
        window_end=end_time,
        stages=stages,
    )
