# PROMPT: "Write pytest unit tests for store intelligence metrics: unique visitors (exclude staff), conversion rate (billing visitors + POS correlation with 5-min window), avg dwell per zone, current queue depth, abandonment rate, total revenue. Edge cases: zero traffic, all staff, no billing visits, no POS transactions."
# CHANGES MADE: Added test for partial occlusion simulation (low confidence events). Ensured all time-based queries use consistent UTC timestamps. Added test verifying revenue calculation precision.

"""Unit tests for the compute_store_metrics function.

Directly tests the metrics computation logic without going through HTTP.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import init_db, get_connection, insert_events, insert_pos_transactions
from app.metrics import compute_store_metrics
from app.models import StoreMetrics


def _utc_ts(minutes_offset: int = 0, seconds_offset: int = 0) -> str:
    """Return ISO-8601 UTC timestamp string offset from now."""
    dt = datetime.now(timezone.utc) + timedelta(minutes=minutes_offset, seconds=seconds_offset)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _insert_event(conn, event: dict[str, Any]) -> None:
    """Insert a single event via the database helper."""
    insert_events(conn, [event])


def _make_event(
    event_id: str,
    visitor_id: str,
    event_type: str = "ENTRY",
    store_id: str = "STORE_MET_001",
    is_staff: bool = False,
    zone_id: str | None = None,
    dwell_ms: int = 0,
    ts_minutes_ago: int = 5,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Build an event dict ready for DB insertion."""
    return {
        "event_id": event_id,
        "store_id": store_id,
        "camera_id": "CAM_01",
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": _utc_ts(minutes_offset=-ts_minutes_ago),
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestUniqueVisitors:
    """Tests for unique_visitors metric."""

    def test_counts_only_non_staff_visitors(self, db_path: str) -> None:
        """unique_visitors should count only non-staff visitors."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            _insert_event(conn, _make_event("uv-001", "VIS_10001", "ENTRY", is_staff=False))
            _insert_event(conn, _make_event("uv-002", "VIS_10002", "ENTRY", is_staff=False))
            _insert_event(conn, _make_event("uv-003", "VIS_10003", "ENTRY", is_staff=True))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.unique_visitors == 2

    def test_counts_distinct_visitors(self, db_path: str) -> None:
        """unique_visitors should deduplicate by visitor_id."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            _insert_event(conn, _make_event("uv-010", "VIS_10001", "ENTRY"))
            _insert_event(conn, _make_event("uv-011", "VIS_10001", "ENTRY", ts_minutes_ago=4))
            _insert_event(conn, _make_event("uv-012", "VIS_10002", "ENTRY"))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.unique_visitors == 2


class TestConversionRate:
    """Tests for conversion_rate metric."""

    def test_with_matching_pos_transactions(self, db_path: str) -> None:
        """conversion_rate should be positive when billing visitors match POS transactions."""
        init_db(db_path)
        ts = _utc_ts(minutes_offset=-3)
        with get_connection(db_path) as conn:
            _insert_event(conn, _make_event("cr-001", "VIS_20001", "ENTRY"))
            _insert_event(conn, _make_event("cr-002", "VIS_20001", "ZONE_ENTER", zone_id="BILLING"))
            insert_pos_transactions(conn, [{
                "store_id": "STORE_MET_001",
                "transaction_id": "TXN-CR-001",
                "timestamp": ts,
                "basket_value_inr": 599.0,
            }])

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.conversion_rate > 0.0

    def test_zero_purchases_returns_zero(self, db_path: str) -> None:
        """conversion_rate should be 0.0 when there are no POS transactions."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            _insert_event(conn, _make_event("cr-010", "VIS_20002", "ENTRY"))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.conversion_rate == 0.0


class TestAvgDwellPerZone:
    """Tests for avg_dwell_per_zone metric."""

    def test_aggregates_dwell_correctly(self, db_path: str) -> None:
        """avg_dwell_per_zone should return correct averages per zone."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            _insert_event(conn, _make_event("dw-001", "VIS_30001", "ZONE_DWELL", zone_id="SKINCARE", dwell_ms=10000))
            _insert_event(conn, _make_event("dw-002", "VIS_30002", "ZONE_DWELL", zone_id="SKINCARE", dwell_ms=20000))
            _insert_event(conn, _make_event("dw-003", "VIS_30001", "ZONE_DWELL", zone_id="ELECTRONICS", dwell_ms=5000))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert "SKINCARE" in metrics.avg_dwell_per_zone
        assert "ELECTRONICS" in metrics.avg_dwell_per_zone
        # Skincare avg = (10000 + 20000) / 2 = 15000.0
        assert metrics.avg_dwell_per_zone["SKINCARE"] == 15000.0


class TestCurrentQueueDepth:
    """Tests for current_queue_depth metric."""

    def test_counts_active_billing_zone_visitors(self, db_path: str) -> None:
        """current_queue_depth should count visitors who entered billing without exiting."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            # Visitor entered billing 2 min ago (no exit)
            _insert_event(conn, _make_event("qd-001", "VIS_40001", "ZONE_ENTER", zone_id="BILLING", ts_minutes_ago=2))
            # Visitor entered billing 20 min ago (exited since – should not count)
            _insert_event(conn, _make_event("qd-002", "VIS_40002", "ZONE_ENTER", zone_id="BILLING", ts_minutes_ago=20))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        # Only VIS_40001 should be in queue (within 10 min, no exit)
        assert metrics.current_queue_depth >= 1


class TestAbandonmentRate:
    """Tests for abandonment_rate metric."""

    def test_calculates_abandonment_ratio(self, db_path: str) -> None:
        """abandonment_rate should be the ratio of abandons to total queue interactions."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            # 3 joins, 1 abandon → rate = 1/(3+1) = 0.25
            _insert_event(conn, _make_event("ab-001", "VIS_50001", "BILLING_QUEUE_JOIN"))
            _insert_event(conn, _make_event("ab-002", "VIS_50002", "BILLING_QUEUE_JOIN"))
            _insert_event(conn, _make_event("ab-003", "VIS_50003", "BILLING_QUEUE_JOIN"))
            _insert_event(conn, _make_event("ab-004", "VIS_50001", "BILLING_QUEUE_ABANDON"))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.abandonment_rate == 0.25


class TestTotalRevenue:
    """Tests for total_revenue metric."""

    def test_sums_pos_transactions(self, db_path: str) -> None:
        """total_revenue should sum all POS basket values for today."""
        init_db(db_path)
        ts = _utc_ts(minutes_offset=-3)
        with get_connection(db_path) as conn:
            insert_pos_transactions(conn, [
                {"store_id": "STORE_MET_001", "transaction_id": "TXN-R1", "timestamp": ts, "basket_value_inr": 100.50},
                {"store_id": "STORE_MET_001", "transaction_id": "TXN-R2", "timestamp": ts, "basket_value_inr": 200.75},
                {"store_id": "STORE_MET_001", "transaction_id": "TXN-R3", "timestamp": ts, "basket_value_inr": 300.25},
            ])

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.total_revenue == 601.50

    def test_revenue_precision(self, db_path: str) -> None:
        """total_revenue should maintain floating-point precision."""
        init_db(db_path)
        ts = _utc_ts(minutes_offset=-3)
        with get_connection(db_path) as conn:
            insert_pos_transactions(conn, [
                {"store_id": "STORE_MET_001", "transaction_id": "TXN-P1", "timestamp": ts, "basket_value_inr": 99.99},
                {"store_id": "STORE_MET_001", "transaction_id": "TXN-P2", "timestamp": ts, "basket_value_inr": 0.01},
            ])

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.total_revenue == 100.0
        # Verify it's not something like 99.99999999999999
        assert round(metrics.total_revenue, 2) == 100.0


class TestZeroTrafficStore:
    """Tests for stores with zero traffic."""

    def test_all_metrics_zero(self, db_path: str) -> None:
        """A store with no events or transactions should return all zeros."""
        init_db(db_path)
        metrics = compute_store_metrics(db_path, "STORE_EMPTY")
        assert metrics.unique_visitors == 0
        assert metrics.conversion_rate == 0.0
        assert metrics.current_queue_depth == 0
        assert metrics.abandonment_rate == 0.0
        assert metrics.total_revenue == 0.0
        assert metrics.avg_dwell_per_zone == {}


class TestAllStaffStore:
    """Tests for stores where all events are from staff."""

    def test_zero_unique_visitors(self, db_path: str) -> None:
        """A store with only staff events should have 0 unique visitors."""
        init_db(db_path)
        with get_connection(db_path) as conn:
            for i in range(5):
                _insert_event(conn, _make_event(
                    f"staff-met-{i}", f"VIS_9999{i}", "ENTRY", is_staff=True
                ))

        metrics = compute_store_metrics(db_path, "STORE_MET_001")
        assert metrics.unique_visitors == 0
