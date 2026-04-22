"""
Real-time metric computation for the Store Intelligence API.

Calculates aggregated store metrics including visitor counts, conversion
rates, dwell times, queue depth, abandonment, and revenue.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database import get_connection
from app.models import StoreMetrics

logger = logging.getLogger(__name__)


def _today_bounds() -> tuple[str, str]:
    """
    Return the ISO-8601 start and end timestamps for today (UTC).

    Returns:
        Tuple of (start_of_day, end_of_day) strings.
    """
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = now.replace(hour=23, minute=59, second=59, microsecond=999999)
    return start.isoformat(), end.isoformat()



def _window_end_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _billing_conversion_count(
    conn: Any,
    store_id: str,
    start_of_day: str,
    end_of_day: str,
) -> int:
    row = conn.execute(
        """
        SELECT COUNT(DISTINCT e.visitor_id) AS cnt
        FROM events e
        WHERE e.store_id = ?
          AND e.is_staff = 0
          AND e.event_type = 'ZONE_ENTER'
          AND e.zone_id = 'BILLING'
          AND e.timestamp >= ? AND e.timestamp <= ?
          AND EXISTS (
              SELECT 1
              FROM pos_transactions pt
              WHERE pt.store_id = e.store_id
                AND pt.timestamp >= e.timestamp
                AND (julianday(pt.timestamp) - julianday(e.timestamp)) * 24 * 60 <= 5
          )
        """,
        (store_id, start_of_day, end_of_day),
    ).fetchone()
    return row["cnt"] if row else 0


def _billing_queue_abandons(
    conn: Any,
    store_id: str,
    start_of_day: str,
    end_of_day: str,
) -> int:
    row = conn.execute(
        """
        SELECT COUNT(*) AS cnt
        FROM events
        WHERE store_id = ?
          AND event_type = 'BILLING_QUEUE_ABANDON'
          AND timestamp >= ? AND timestamp <= ?
        """,
        (store_id, start_of_day, end_of_day),
    ).fetchone()
    return row["cnt"] if row else 0


def compute_store_metrics(db_path: str, store_id: str) -> StoreMetrics:
    """
    Compute real-time aggregated metrics for a single store.

    Metrics computed:
    - **unique_visitors**: Distinct non-staff visitors who entered the store
      or a zone today.
    - **conversion_rate**: Ratio of visitors who reached the billing zone
      to total unique visitors, correlated with POS transactions in a
      5-minute window.
    - **avg_dwell_per_zone**: Average dwell time (ms) per zone, excluding
      staff.
    - **current_queue_depth**: Number of people currently in the billing
      zone (ZONE_ENTER without a subsequent ZONE_EXIT in the last 10 min).
    - **abandonment_rate**: Ratio of billing queue abandonments to total
      queue interactions today.
    - **total_revenue**: Sum of POS transaction basket values today.

    Args:
        db_path: Path to the SQLite database file.
        store_id: The store identifier.

    Returns:
        A :class:`StoreMetrics` instance populated with computed values.
        Zero-traffic stores return 0s rather than nulls.
    """
    start_of_day, end_of_day = _today_bounds()
    now_iso = _window_end_iso()

    with get_connection(db_path) as conn:
        # ---- unique_visitors ----
        row = conn.execute(
            """
            SELECT COUNT(DISTINCT visitor_id) AS cnt
            FROM events
            WHERE store_id = ?
              AND is_staff = 0
              AND event_type IN ('ENTRY', 'ZONE_ENTER')
              AND timestamp >= ? AND timestamp <= ?
            """,
            (store_id, start_of_day, end_of_day),
        ).fetchone()
        unique_visitors: int = row["cnt"] if row else 0

        # ---- conversion_rate ----
        purchasers = _billing_conversion_count(conn, store_id, start_of_day, end_of_day)
        conversion_rate: float = round(purchasers / unique_visitors, 4) if unique_visitors > 0 else 0.0

        # ---- avg_dwell_per_zone ----
        dwell_rows = conn.execute(
            """
            SELECT zone_id, AVG(dwell_ms) AS avg_dwell
            FROM events
            WHERE store_id = ?
              AND is_staff = 0
              AND zone_id IS NOT NULL
              AND dwell_ms > 0
              AND timestamp >= ? AND timestamp <= ?
            GROUP BY zone_id
            """,
            (store_id, start_of_day, end_of_day),
        ).fetchall()
        avg_dwell_per_zone: dict[str, float] = {
            r["zone_id"]: round(r["avg_dwell"], 1) for r in dwell_rows if r["zone_id"]
        }

        # ---- current_queue_depth ----
        # Count people who ZONE_ENTER'd the billing zone in the last 10 minutes
        # without a corresponding ZONE_EXIT.
        ten_min_ago = (
            datetime.now(timezone.utc) - timedelta(minutes=10)
        ).isoformat()

        queue_row = conn.execute(
            """
            SELECT COUNT(DISTINCT e.visitor_id) AS cnt
            FROM events e
            WHERE e.store_id = ?
              AND e.is_staff = 0
              AND e.event_type = 'ZONE_ENTER'
              AND e.zone_id = 'BILLING'
              AND e.timestamp >= ?
              AND NOT EXISTS (
                  SELECT 1 FROM events e2
                  WHERE e2.store_id = e.store_id
                    AND e2.visitor_id = e.visitor_id
                    AND e2.event_type = 'ZONE_EXIT'
                    AND e2.zone_id = 'BILLING'
                    AND e2.timestamp > e.timestamp
                    AND e2.timestamp >= ?
              )
            """,
            (store_id, ten_min_ago, ten_min_ago),
        ).fetchone()
        current_queue_depth: int = queue_row["cnt"] if queue_row else 0

        # ---- abandonment_rate ----
        abandons = _billing_queue_abandons(conn, store_id, start_of_day, end_of_day)
        joins_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM events
            WHERE store_id = ?
              AND event_type = 'BILLING_QUEUE_JOIN'
              AND timestamp >= ? AND timestamp <= ?
            """,
            (store_id, start_of_day, end_of_day),
        ).fetchone()
        joins = joins_row["cnt"] if joins_row else 0
        total_queue_events = abandons + joins
        abandonment_rate: float = round(abandons / total_queue_events, 4) if total_queue_events > 0 else 0.0

        # ---- total_revenue ----
        rev_row = conn.execute(
            """
            SELECT COALESCE(SUM(basket_value_inr), 0) AS total
            FROM pos_transactions
            WHERE store_id = ?
              AND timestamp >= ? AND timestamp <= ?
            """,
            (store_id, start_of_day, end_of_day),
        ).fetchone()
        total_revenue: float = round(float(rev_row["total"]), 2)

    return StoreMetrics(
        store_id=store_id,
        timestamp=now_iso,
        unique_visitors=unique_visitors,
        conversion_rate=conversion_rate,
        avg_dwell_per_zone=avg_dwell_per_zone,
      queue_depth=current_queue_depth,
        current_queue_depth=current_queue_depth,
        abandonment_rate=abandonment_rate,
        total_revenue=total_revenue,
    )
