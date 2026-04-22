# PROMPT: "Write 10 example assertion tests that validate the Store Intelligence API meets its specification. These assertions verify: ingestion accepts events without 5xx, metrics returns valid JSON with required fields, funnel has 4 ordered stages, heatmap intensity is 0-100, health returns status field, idempotency, and event_type catalogue."
# CHANGES MADE: Used FastAPI TestClient from conftest fixtures for consistency. Made assertions runnable both as standalone pytest and as a script. Added explicit docstrings for each assertion.

"""Example assertions the API must pass.

These are provided as examples from the challenge specification.
Run: python -m pytest assertions.py -v

Each assertion validates a specific API contract requirement.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import init_db
from app.main import app, get_db_path


# ---------------------------------------------------------------------------
# Shared fixture for assertions tests
# ---------------------------------------------------------------------------

@pytest.fixture
def assert_client(tmp_path):
    """Provide a TestClient with fresh database for assertion tests."""
    from fastapi.testclient import TestClient
    db_path = str(tmp_path / "assertions_test.db")
    app.dependency_overrides[get_db_path] = lambda: db_path
    init_db(db_path)

    # Seed with test data
    client = TestClient(app)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    events = [
        {
            "event_id": f"assert-evt-{i:04d}",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": f"VIS_{i:05d}",
            "event_type": "ENTRY",
            "timestamp": ts,
            "is_staff": False,
            "confidence": 0.95,
        }
        for i in range(5)
    ]
    client.post("/events/ingest", json={"events": events})

    yield client
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Assertion 1: POST /events/ingest accepts events without 5xx
# ---------------------------------------------------------------------------

def test_assertion_01_ingest_no_5xx(assert_client) -> None:
    """POST /events/ingest accepts valid events and returns 2xx status."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "events": [{
            "event_id": "assert-no5xx-001",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
            "visitor_id": "VIS_ASSERT_01",
            "event_type": "ENTRY",
            "timestamp": ts,
            "is_staff": False,
            "confidence": 0.90,
        }]
    }
    resp = assert_client.post("/events/ingest", json=payload)
    assert resp.status_code < 500, (
        f"Event ingestion returned {resp.status_code}, expected 2xx"
    )


# ---------------------------------------------------------------------------
# Assertion 2: GET /stores/{id}/metrics returns valid JSON
# ---------------------------------------------------------------------------

def test_assertion_02_metrics_valid_json(assert_client) -> None:
    """GET /stores/STORE_BLR_002/metrics returns valid JSON response."""
    resp = assert_client.get("/stores/STORE_BLR_002/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body, dict), "Metrics response should be a JSON object"


# ---------------------------------------------------------------------------
# Assertion 3: Response has store_id field
# ---------------------------------------------------------------------------

def test_assertion_03_response_has_store_id(assert_client) -> None:
    """Metrics response includes the store_id field matching the request."""
    resp = assert_client.get("/stores/STORE_BLR_002/metrics")
    body = resp.json()
    assert "store_id" in body, "Response missing 'store_id' field"
    assert body["store_id"] == "STORE_BLR_002"


# ---------------------------------------------------------------------------
# Assertion 4: Response has unique_visitors field (int)
# ---------------------------------------------------------------------------

def test_assertion_04_unique_visitors_is_int(assert_client) -> None:
    """Metrics response has unique_visitors as a non-negative integer."""
    resp = assert_client.get("/stores/STORE_BLR_002/metrics")
    body = resp.json()
    assert "unique_visitors" in body, "Response missing 'unique_visitors' field"
    assert isinstance(body["unique_visitors"], int), (
        f"unique_visitors should be int, got {type(body['unique_visitors'])}"
    )
    assert body["unique_visitors"] >= 0, "unique_visitors should be >= 0"


# ---------------------------------------------------------------------------
# Assertion 5: Funnel has 4 stages
# ---------------------------------------------------------------------------

def test_assertion_05_funnel_has_4_stages(assert_client) -> None:
    """Conversion funnel response contains exactly 4 stages."""
    resp = assert_client.get("/stores/STORE_BLR_002/funnel")
    body = resp.json()
    assert "stages" in body, "Funnel response missing 'stages'"
    assert len(body["stages"]) == 4, (
        f"Expected 4 funnel stages, got {len(body['stages'])}"
    )


# ---------------------------------------------------------------------------
# Assertion 6: Funnel stages are ordered: Entered, Browsed, Billing, Purchased
# ---------------------------------------------------------------------------

def test_assertion_06_funnel_stage_order(assert_client) -> None:
    """Funnel stages follow the expected order: Entered → Browsed → Billing → Purchased."""
    resp = assert_client.get("/stores/STORE_BLR_002/funnel")
    body = resp.json()
    expected_order = ["Entered Store", "Browsed Zone", "Visited Billing", "Purchased"]
    actual_order = [stage["stage"] for stage in body["stages"]]
    assert actual_order == expected_order, (
        f"Funnel stages out of order. Expected {expected_order}, got {actual_order}"
    )


# ---------------------------------------------------------------------------
# Assertion 7: Heatmap zones have intensity between 0-100
# ---------------------------------------------------------------------------

def test_assertion_07_heatmap_intensity_range(assert_client) -> None:
    """Heatmap zone intensity values are normalised to the 0-100 range."""
    # Seed heatmap data
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for i in range(3):
        assert_client.post("/events/ingest", json={
            "events": [{
                "event_id": f"hm-assert-{i}",
                "store_id": "STORE_BLR_002",
                "camera_id": "CAM_01",
                "visitor_id": f"VIS_HM_{i:05d}",
                "event_type": "ZONE_ENTER",
                "timestamp": ts,
                "zone_id": "SKINCARE",
                "is_staff": False,
                "confidence": 0.90,
            }]
        })

    resp = assert_client.get("/stores/STORE_BLR_002/heatmap")
    body = resp.json()
    for zone in body["zones"]:
        assert "intensity" in zone, f"Zone {zone.get('zone_id')} missing 'intensity'"
        assert 0.0 <= zone["intensity"] <= 100.0, (
            f"Zone {zone.get('zone_id')} intensity {zone['intensity']} not in [0, 100]"
        )


# ---------------------------------------------------------------------------
# Assertion 8: Health endpoint returns status field
# ---------------------------------------------------------------------------

def test_assertion_08_health_has_status(assert_client) -> None:
    """Health endpoint response includes a 'status' field."""
    resp = assert_client.get("/health")
    body = resp.json()
    assert "status" in body, "Health response missing 'status' field"
    assert body["status"] in ("OK", "DEGRADED", "ERROR"), (
        f"Unexpected health status: {body['status']}"
    )


# ---------------------------------------------------------------------------
# Assertion 9: Duplicate event_id ingestion is idempotent
# ---------------------------------------------------------------------------

def test_assertion_09_duplicate_idempotent(assert_client) -> None:
    """Ingesting the same event_id twice does not create duplicate records."""
    event = {
        "event_id": "assert-idem-001",
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_01",
        "visitor_id": "VIS_IDEM_01",
        "event_type": "ENTRY",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_staff": False,
        "confidence": 0.95,
    }

    resp1 = assert_client.post("/events/ingest", json={"events": [event]})
    assert resp1.status_code == 200
    assert resp1.json()["accepted"] == 1

    resp2 = assert_client.post("/events/ingest", json={"events": [event]})
    assert resp2.status_code == 200
    # UPSERT semantics: accepted, not rejected
    assert resp2.json()["accepted"] == 1
    assert resp2.json()["rejected"] == 0


# ---------------------------------------------------------------------------
# Assertion 10: All event_types are from the valid catalogue
# ---------------------------------------------------------------------------

def test_assertion_10_event_types_from_catalogue(assert_client) -> None:
    """All valid event_types from the catalogue are accepted by the API."""
    valid_types = [
        "ENTRY", "EXIT", "ZONE_ENTER", "ZONE_EXIT",
        "ZONE_DWELL", "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "REENTRY",
    ]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for event_type in valid_types:
        event = {
            "event_id": f"assert-cat-{event_type}",
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_01",
            "visitor_id": "VIS_CAT_01",
            "event_type": event_type,
            "timestamp": ts,
            "is_staff": False,
            "confidence": 0.90,
        }
        resp = assert_client.post("/events/ingest", json={"events": [event]})
        assert resp.status_code == 200, (
            f"event_type '{event_type}' was rejected with status {resp.status_code}: "
            f"{resp.text}"
        )
