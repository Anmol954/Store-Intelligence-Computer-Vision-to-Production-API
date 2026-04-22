"""
Anomaly detection for the Store Intelligence API.

Detects the following anomaly types:

- **BILLING_QUEUE_SPIKE**: Queue depth exceeds normal thresholds.
- **CONVERSION_DROP**: Conversion rate significantly below 7-day average.
- **DEAD_ZONE**: No visits to a zone in 30 minutes during operating hours.
- **STAFF_SHORTAGE**: No staff detected in over 15 minutes.
- **UNUSUAL_DWELL**: Average dwell time more than 2× normal for a zone.

Severity levels: ``INFO``, ``WARN``, ``CRITICAL``.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from app.database import get_connection
from app.models import AnomaliesResponse, AnomalyItem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration thresholds
# ---------------------------------------------------------------------------

QUEUE_WARN_THRESHOLD = 5
QUEUE_CRITICAL_THRESHOLD = 10
CONVERSION_DROP_FACTOR = 0.5  # Flag if today's rate < 50% of 7-day avg
DEAD_ZONE_MINUTES = 30
STAFF_ABSENT_MINUTES = 15
DWELL_MULTIPLIER = 2.0
HISTORICAL_DAYS = 7


def _now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _today_bounds() -> tuple[str, str]:
    """Return ISO-8601 start/end timestamps for today (UTC)."""
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = now.replace(hour=23, minute=59, second=59, microsecond=999999)
    return start.isoformat(), end.isoformat()


def detect_anomalies(db_path: str, store_id: str) -> AnomaliesResponse:
    """
    Run all anomaly detectors for a store and return the results.

    Each anomaly type is checked independently; the function always returns
    a response even when no anomalies are found (empty list).

    Args:
        db_path: Path to the SQLite database file.
        store_id: The store identifier.

    Returns:
        An :class:`AnomaliesResponse` containing all detected anomalies.
    """
    anomalies: list[AnomalyItem] = []
    detected_at = _now_iso()

    with get_connection(db_path) as conn:
        anomalies.extend(_check_queue_spike(conn, store_id, detected_at))
        anomalies.extend(_check_conversion_drop(conn, store_id, detected_at))
        anomalies.extend(_check_dead_zones(conn, store_id, detected_at))
        anomalies.extend(_check_staff_shortage(conn, store_id, detected_at))
        anomalies.extend(_check_unusual_dwell(conn, store_id, detected_at))

    return AnomaliesResponse(store_id=store_id, anomalies=anomalies)


# ---------------------------------------------------------------------------
# Individual anomaly detectors
# ---------------------------------------------------------------------------

def _check_queue_spike(
    conn: Any, store_id: str, detected_at: str
) -> list[AnomalyItem]:
    """Detect billing queue spikes (WARN >5, CRITICAL >10)."""
    anomalies: list[AnomalyItem] = []

    ten_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()

    row = conn.execute(
        """
        SELECT COUNT(DISTINCT visitor_id) AS cnt
        FROM events
        WHERE store_id = ?
          AND is_staff = 0
          AND event_type = 'ZONE_ENTER'
          AND zone_id = 'BILLING'
          AND timestamp >= ?
          AND NOT EXISTS (
              SELECT 1 FROM events e2
              WHERE e2.store_id = ? AND e2.visitor_id = events.visitor_id
                AND e2.event_type = 'ZONE_EXIT' AND e2.zone_id = 'BILLING'
                AND e2.timestamp > events.timestamp AND e2.timestamp >= ?
          )
        """,
        (store_id, ten_min_ago, store_id, ten_min_ago),
    ).fetchone()

    depth = row["cnt"] if row else 0

    if depth >= QUEUE_CRITICAL_THRESHOLD:
        anomalies.append(
            AnomalyItem(
                anomaly_type="BILLING_QUEUE_SPIKE",
                severity="CRITICAL",
                description=(
                    f"Billing queue depth is {depth}, exceeding critical "
                    f"threshold of {QUEUE_CRITICAL_THRESHOLD}."
                ),
                detected_at=detected_at,
                suggested_action=(
                    "Open additional billing counters immediately. "
                    "Consider deploying floor staff to assist with queue management."
                ),
                metric_value=float(depth),
            )
        )
    elif depth >= QUEUE_WARN_THRESHOLD:
        anomalies.append(
            AnomalyItem(
                anomaly_type="BILLING_QUEUE_SPIKE",
                severity="WARN",
                description=(
                    f"Billing queue depth is {depth}, exceeding warning "
                    f"threshold of {QUEUE_WARN_THRESHOLD}."
                ),
                detected_at=detected_at,
                suggested_action=(
                    "Prepare to open an additional billing counter. "
                    "Monitor queue growth rate."
                ),
                metric_value=float(depth),
            )
        )

    return anomalies


def _check_conversion_drop(
    conn: Any, store_id: str, detected_at: str
) -> list[AnomalyItem]:
    """Detect conversion rate significantly below 7-day average."""
    anomalies: list[AnomalyItem] = []

    today_start, today_end = _today_bounds()
    seven_days_ago = (
        datetime.now(timezone.utc) - timedelta(days=HISTORICAL_DAYS)
    ).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    # Today's conversion
    row_today = conn.execute(
        """
        SELECT
            COUNT(DISTINCT CASE WHEN event_type IN ('ENTRY','ZONE_ENTER') THEN visitor_id END) AS visitors,
            COUNT(DISTINCT CASE WHEN event_type = 'ZONE_ENTER' AND zone_id = 'BILLING' THEN visitor_id END) AS billing
        FROM events
        WHERE store_id = ? AND is_staff = 0
          AND timestamp >= ? AND timestamp <= ?
        """,
        (store_id, today_start, today_end),
    ).fetchone()

    today_visitors = row_today["visitors"] or 0
    today_billing = row_today["billing"] or 0
    today_rate = (today_billing / today_visitors) if today_visitors > 0 else 0.0

    # 7-day average conversion
    row_hist = conn.execute(
        """
        SELECT
            COUNT(DISTINCT CASE WHEN event_type IN ('ENTRY','ZONE_ENTER') THEN visitor_id END) AS visitors,
            COUNT(DISTINCT CASE WHEN event_type = 'ZONE_ENTER' AND zone_id = 'BILLING' THEN visitor_id END) AS billing
        FROM events
        WHERE store_id = ? AND is_staff = 0
          AND timestamp >= ? AND timestamp < ?
        """,
        (store_id, seven_days_ago, today_start),
    ).fetchone()

    hist_visitors = row_hist["visitors"] or 0
    hist_billing = row_hist["billing"] or 0
    hist_rate = (hist_billing / hist_visitors) if hist_visitors > 0 else 0.0

    if hist_visitors >= 10 and today_visitors >= 5:
        if hist_rate > 0 and today_rate < hist_rate * CONVERSION_DROP_FACTOR:
            anomalies.append(
                AnomalyItem(
                    anomaly_type="CONVERSION_DROP",
                    severity="WARN",
                    description=(
                        f"Today's conversion rate ({today_rate:.1%}) is significantly "
                        f"below the 7-day average ({hist_rate:.1%})."
                    ),
                    detected_at=detected_at,
                    suggested_action=(
                        "Review product availability, pricing, and staff "
                        "customer engagement. Check if promotional displays "
                        "are correctly positioned."
                    ),
                    metric_value=round(today_rate, 4),
                )
            )

    return anomalies


def _check_dead_zones(
    conn: Any, store_id: str, detected_at: str
) -> list[AnomalyItem]:
    """Detect zones with no visits in 30 minutes during operating hours."""
    anomalies: list[AnomalyItem] = []
    threshold = (datetime.now(timezone.utc) - timedelta(minutes=DEAD_ZONE_MINUTES)).isoformat()

    rows = conn.execute(
        """
        SELECT zone_id, MAX(timestamp) AS last_visit
        FROM events
        WHERE store_id = ?
          AND is_staff = 0
          AND event_type = 'ZONE_ENTER'
          AND zone_id IS NOT NULL
          AND zone_id != 'BILLING'
          AND timestamp >= ?
        GROUP BY zone_id
        HAVING MAX(timestamp) < ?
        """,
        (store_id, threshold, threshold),
    ).fetchall()

    # Also check zones that have never been visited today
    all_zones = conn.execute(
        """
        SELECT DISTINCT zone_id
        FROM events
        WHERE store_id = ?
          AND zone_id IS NOT NULL
          AND zone_id != 'BILLING'
          AND timestamp >= ?
        """,
        (store_id, _today_bounds()[0]),
    ).fetchall()

    visited_zone_ids = {r["zone_id"] for r in conn.execute(
        """
        SELECT DISTINCT zone_id FROM events
        WHERE store_id = ? AND is_staff = 0
          AND event_type = 'ZONE_ENTER'
          AND zone_id IS NOT NULL
          AND zone_id != 'BILLING'
          AND timestamp >= ?
        """,
        (store_id, threshold),
    ).fetchall()}

    for zone in all_zones:
        zid = zone["zone_id"]
        if zid not in visited_zone_ids:
            anomalies.append(
                AnomalyItem(
                    anomaly_type="DEAD_ZONE",
                    severity="INFO",
                    description=(
                        f"Zone '{zid}' has had no visitor activity in the "
                        f"last {DEAD_ZONE_MINUTES} minutes."
                    ),
                    detected_at=detected_at,
                    suggested_action=(
                        f"Check zone '{zid}' for signage, lighting, and "
                        "product placement issues. Consider deploying staff "
                        "to the zone for customer engagement."
                    ),
                )
            )

    for row in rows:
        zid = row["zone_id"]
        anomalies.append(
            AnomalyItem(
                anomaly_type="DEAD_ZONE",
                severity="INFO",
                description=(
                    f"Zone '{zid}' has had no visitor activity since "
                    f"{row['last_visit']} (> {DEAD_ZONE_MINUTES} min)."
                ),
                detected_at=detected_at,
                suggested_action=(
                    f"Check zone '{zid}' for signage, lighting, and "
                    "product placement issues. Consider deploying staff "
                    "to the zone for customer engagement."
                ),
            )
        )

    return anomalies


def _check_staff_shortage(
    conn: Any, store_id: str, detected_at: str
) -> list[AnomalyItem]:
    """Detect stores with no staff activity in over 15 minutes."""
    anomalies: list[AnomalyItem] = []
    threshold = (
        datetime.now(timezone.utc) - timedelta(minutes=STAFF_ABSENT_MINUTES)
    ).isoformat()

    row = conn.execute(
        """
        SELECT MAX(timestamp) AS last_staff_event
        FROM events
        WHERE store_id = ? AND is_staff = 1 AND timestamp >= ?
        """,
        (store_id, threshold),
    ).fetchone()

    last_staff = row["last_staff_event"] if row else None

    # Only flag if the store has had ANY staff events before (i.e. this store
    # normally has staff) and now they've been absent.
    has_ever_had_staff = conn.execute(
        "SELECT COUNT(*) AS cnt FROM events WHERE store_id = ? AND is_staff = 1",
        (store_id,),
    ).fetchone()

    if (has_ever_had_staff["cnt"] or 0) > 0 and last_staff is None:
        anomalies.append(
            AnomalyItem(
                anomaly_type="STAFF_SHORTAGE",
                severity="INFO",
                description=(
                    f"No staff detected in store '{store_id}' for over "
                    f"{STAFF_ABSENT_MINUTES} minutes."
                ),
                detected_at=detected_at,
                suggested_action=(
                    "Verify staff scheduling. Check if there is an active "
                    "shift overlap gap or if staff badges are not being "
                    "detected by the camera system."
                ),
            )
        )

    return anomalies


def _check_unusual_dwell(
    conn: Any, store_id: str, detected_at: str
) -> list[AnomalyItem]:
    """Detect zones where average dwell time is more than 2× the historical norm."""
    anomalies: list[AnomalyItem] = []
    today_start, today_end = _today_bounds()
    seven_days_ago = (
        datetime.now(timezone.utc) - timedelta(days=HISTORICAL_DAYS)
    ).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()

    # Historical avg dwell per zone
    hist_rows = conn.execute(
        """
        SELECT zone_id, AVG(dwell_ms) AS avg_dwell
        FROM events
        WHERE store_id = ?
          AND is_staff = 0
          AND zone_id IS NOT NULL
          AND dwell_ms > 0
          AND timestamp >= ? AND timestamp < ?
        GROUP BY zone_id
        """,
        (store_id, seven_days_ago, today_start),
    ).fetchall()

    hist_dwell: dict[str, float] = {
        r["zone_id"]: r["avg_dwell"]
        for r in hist_rows
        if r["zone_id"] and r["avg_dwell"] is not None
    }

    if not hist_dwell:
        return anomalies

    # Today's avg dwell per zone
    today_rows = conn.execute(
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
        (store_id, today_start, today_end),
    ).fetchall()

    for row in today_rows:
        zid = row["zone_id"]
        today_avg = row["avg_dwell"]
        if zid in hist_dwell and hist_dwell[zid] > 0:
            ratio = today_avg / hist_dwell[zid]
            if ratio > DWELL_MULTIPLIER:
                anomalies.append(
                    AnomalyItem(
                        anomaly_type="UNUSUAL_DWELL",
                        severity="INFO",
                        description=(
                            f"Zone '{zid}' average dwell time ({today_avg:.0f}ms) "
                            f"is {ratio:.1f}× the 7-day average "
                            f"({hist_dwell[zid]:.0f}ms)."
                        ),
                        detected_at=detected_at,
                        suggested_action=(
                            f"Investigate zone '{zid}' for potential "
                            "customer confusion, attractive product displays "
                            "causing lingering, or navigation barriers."
                        ),
                        metric_value=round(today_avg, 1),
                    )
                )

    return anomalies
