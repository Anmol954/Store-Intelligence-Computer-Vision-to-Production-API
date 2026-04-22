# PROMPT: "Create pytest shared fixtures for a Store Intelligence API test suite. Fixtures needed: temp SQLite db_path, FastAPI TestClient with dependency override for DB path, sample event dict, batch of 10 varied events (ENTRY, EXIT, ZONE_ENTER, ZONE_EXIT, ZONE_DWELL, BILLING_QUEUE_JOIN, BILLING_QUEUE_ABANDON, REENTRY), sample POS CSV string, and a populated_db fixture that inserts both events and POS transactions into the temp DB."
# CHANGES MADE: Ensured all timestamps use consistent UTC ISO-8601 with Z suffix. Added is_staff variety in sample_events_batch. Used the app's own init_db and dependency override mechanism. Included metadata fields in sample events for pipeline compatibility.

"""Shared pytest fixtures for the Store Intelligence API test suite."""

from __future__ import annotations

import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Generator

import pytest
from fastapi.testclient import TestClient

# Ensure the project root is on sys.path so app and pipeline imports work
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import init_db, get_connection
from app.main import app, get_db_path
from app.ingestion import ingest_events, ingest_pos_transactions


# ---------------------------------------------------------------------------
# Helper: generate a UTC ISO-8601 timestamp offset from now
# ---------------------------------------------------------------------------

def _utc_ts(minutes_offset: int = 0, seconds_offset: int = 0) -> str:
    """Return an ISO-8601 UTC timestamp with Z suffix, offset from now."""
    dt = datetime.now(timezone.utc) + timedelta(minutes=minutes_offset, seconds=seconds_offset)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Fixture: db_path
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path) -> str:
    """Provide a fresh temporary SQLite database path for each test."""
    return str(tmp_path / "test_store_intelligence.db")


# ---------------------------------------------------------------------------
# Fixture: app_client
# ---------------------------------------------------------------------------

@pytest.fixture
def app_client(db_path: str) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the temp database."""
    # Override the dependency that supplies the DB path
    app.dependency_overrides[get_db_path] = lambda: db_path

    # Initialise the schema in the temp database
    init_db(db_path)

    with TestClient(app) as client:
        yield client

    # Clean up the override so other tests are not affected
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Fixture: sample_event
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_event() -> dict[str, Any]:
    """Return a single valid StoreEvent dict."""
    return {
        "event_id": "evt-0001-001122334455",
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_ENTRY_01",
        "visitor_id": "VIS_00001",
        "event_type": "ENTRY",
        "timestamp": _utc_ts(minutes_offset=-5),
        "zone_id": None,
        "dwell_ms": 0,
        "is_staff": False,
        "confidence": 0.95,
        "metadata": {
            "queue_depth": None,
            "sku_zone": None,
            "session_seq": 0,
        },
    }


# ---------------------------------------------------------------------------
# Fixture: sample_events_batch
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_events_batch() -> list[dict[str, Any]]:
    """Return a batch of 10 varied StoreEvent dicts."""
    store = "STORE_BLR_002"
    cam = "CAM_ENTRY_01"
    base_ts = datetime.now(timezone.utc) - timedelta(minutes=10)

    def ts(offset_s: int) -> str:
        return (base_ts + timedelta(seconds=offset_s)).strftime("%Y-%m-%dT%H:%M:%SZ")

    return [
        # 1. Regular entry – non-staff visitor
        {
            "event_id": "batch-evt-001",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00001",
            "event_type": "ENTRY",
            "timestamp": ts(0),
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.95,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 0},
        },
        # 2. Zone enter – skincare zone
        {
            "event_id": "batch-evt-002",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00001",
            "event_type": "ZONE_ENTER",
            "timestamp": ts(30),
            "zone_id": "SKINCARE",
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.92,
            "metadata": {"queue_depth": None, "sku_zone": "MOISTURISER", "session_seq": 1},
        },
        # 3. Zone dwell
        {
            "event_id": "batch-evt-003",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00001",
            "event_type": "ZONE_DWELL",
            "timestamp": ts(60),
            "zone_id": "SKINCARE",
            "dwell_ms": 8400,
            "is_staff": False,
            "confidence": 0.90,
            "metadata": {"queue_depth": None, "sku_zone": "MOISTURISER", "session_seq": 2},
        },
        # 4. Zone exit – skincare
        {
            "event_id": "batch-evt-004",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00001",
            "event_type": "ZONE_EXIT",
            "timestamp": ts(120),
            "zone_id": "SKINCARE",
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.88,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 3},
        },
        # 5. Billing queue join
        {
            "event_id": "batch-evt-005",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00001",
            "event_type": "BILLING_QUEUE_JOIN",
            "timestamp": ts(150),
            "zone_id": "BILLING",
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.93,
            "metadata": {"queue_depth": 3, "sku_zone": None, "session_seq": 4},
        },
        # 6. Exit – non-staff
        {
            "event_id": "batch-evt-006",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00001",
            "event_type": "EXIT",
            "timestamp": ts(300),
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.87,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 5},
        },
        # 7. Staff entry
        {
            "event_id": "batch-evt-007",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00002",
            "event_type": "ENTRY",
            "timestamp": ts(10),
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": True,
            "confidence": 0.98,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 0},
        },
        # 8. Second visitor – re-entry
        {
            "event_id": "batch-evt-008",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00003",
            "event_type": "REENTRY",
            "timestamp": ts(60),
            "zone_id": None,
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.91,
            "metadata": {"queue_depth": None, "sku_zone": None, "session_seq": 1},
        },
        # 9. Billing zone enter – second visitor
        {
            "event_id": "batch-evt-009",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00003",
            "event_type": "ZONE_ENTER",
            "timestamp": ts(90),
            "zone_id": "BILLING",
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.94,
            "metadata": {"queue_depth": 4, "sku_zone": None, "session_seq": 2},
        },
        # 10. Billing queue abandon
        {
            "event_id": "batch-evt-010",
            "store_id": store,
            "camera_id": cam,
            "visitor_id": "VIS_00003",
            "event_type": "BILLING_QUEUE_ABANDON",
            "timestamp": ts(200),
            "zone_id": "BILLING",
            "dwell_ms": 0,
            "is_staff": False,
            "confidence": 0.89,
            "metadata": {"queue_depth": 4, "sku_zone": None, "session_seq": 3},
        },
    ]


# ---------------------------------------------------------------------------
# Fixture: sample_pos_csv
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_pos_csv() -> str:
    """Return a valid POS CSV string with required columns."""
    base_ts = datetime.now(timezone.utc) - timedelta(minutes=5)
    ts1 = base_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts2 = (base_ts + timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts3 = (base_ts + timedelta(seconds=120)).strftime("%Y-%m-%dT%H:%M:%SZ")

    return (
        "store_id,transaction_id,timestamp,basket_value_inr\n"
        f"STORE_BLR_002,TXN-001,{ts1},599.00\n"
        f"STORE_BLR_002,TXN-002,{ts2},1299.50\n"
        f"STORE_BLR_002,TXN-003,{ts3},349.99\n"
    )


# ---------------------------------------------------------------------------
# Fixture: populated_db
# ---------------------------------------------------------------------------

@pytest.fixture
def populated_db(
    db_path: str,
    sample_events_batch: list[dict[str, Any]],
    sample_pos_csv: str,
) -> str:
    """Insert sample events and POS transactions into the temp database.

    Returns the db_path so downstream fixtures/tests can use it.
    """
    init_db(db_path)

    # Ingest events via the ingestion module (bypasses HTTP layer)
    from app.models import StoreEvent as AppStoreEvent
    pydantic_events = [AppStoreEvent.model_validate(e) for e in sample_events_batch]
    ingest_events(db_path, pydantic_events)

    # Ingest POS transactions
    ingest_pos_transactions(db_path, sample_pos_csv)

    return db_path
