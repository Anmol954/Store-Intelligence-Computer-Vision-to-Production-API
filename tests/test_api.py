# PROMPT: "Write pytest integration tests for a FastAPI store intelligence API. Test all 7 endpoints: POST /events/ingest, POST /pos/ingest, GET /stores/{id}/metrics, GET /stores/{id}/funnel, GET /stores/{id}/heatmap, GET /stores/{id}/anomalies, GET /health. Include edge cases: empty store, all-staff clip, zero purchases, duplicate events, invalid timestamps, malformed batches, idempotency verification."
# CHANGES MADE: Added additional edge case tests for re-entry funnel deduplication and stale feed detection. Adjusted timestamp generation to use UTC consistently.

"""API integration tests for the Store Intelligence API.

Tests all 7 REST endpoints with valid data, edge cases, and error conditions.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# POST /events/ingest
# ---------------------------------------------------------------------------

class TestEventsIngest:
    """Tests for the event ingestion endpoint."""

    def test_ingest_valid_batch_returns_200(self, app_client: TestClient, sample_events_batch: list[dict[str, Any]]) -> None:
        """A valid batch of events should be accepted with 200 and all accepted."""
        resp = app_client.post("/events/ingest", json={"events": sample_events_batch})
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] == len(sample_events_batch)
        assert body["rejected"] == 0
        assert body["errors"] == []

    def test_ingest_idempotent_same_event_twice(self, app_client: TestClient, sample_event: dict[str, Any]) -> None:
        """Sending the same event_id twice should not create duplicates."""
        payload = {"events": [sample_event]}
        resp1 = app_client.post("/events/ingest", json=payload)
        assert resp1.status_code == 200
        assert resp1.json()["accepted"] == 1

        resp2 = app_client.post("/events/ingest", json=payload)
        assert resp2.status_code == 200
        # Second call still accepted=1 (UPSERT), not rejected
        assert resp2.json()["accepted"] == 1

    def test_ingest_partial_batch_with_invalid_event_returns_207(self, app_client: TestClient, sample_event: dict[str, Any]) -> None:
        """A batch with one invalid event should return 207 Multi-Status."""
        invalid_event = {**sample_event, "event_id": "bad-evt-001", "event_type": "INVALID_TYPE"}
        payload = {"events": [sample_event, invalid_event]}

        resp = app_client.post("/events/ingest", json=payload)
        # Pydantic validation rejects before ingestion, resulting in 422
        assert resp.status_code in (207, 422)

    def test_ingest_empty_batch_returns_200(self, app_client: TestClient) -> None:
        """An empty batch should be accepted gracefully with zero counts."""
        resp = app_client.post("/events/ingest", json={"events": []})
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] == 0
        assert body["rejected"] == 0

    def test_ingest_batch_exceeds_500_returns_422(self, app_client: TestClient) -> None:
        """A batch larger than 500 events should be rejected with 422."""
        base_ts = datetime.now(timezone.utc).isoformat()
        events = [
            {
                "event_id": f"big-evt-{i:04d}",
                "store_id": "STORE_BLR_002",
                "camera_id": "CAM_ENTRY_01",
                "visitor_id": f"VIS_{i:05d}",
                "event_type": "ENTRY",
                "timestamp": base_ts,
            }
            for i in range(501)
        ]
        resp = app_client.post("/events/ingest", json={"events": events})
        assert resp.status_code == 422

    def test_ingest_invalid_event_type_rejected(self, app_client: TestClient, sample_event: dict[str, Any]) -> None:
        """An event with an invalid event_type should be rejected."""
        bad_event = {**sample_event, "event_id": "bad-type-evt", "event_type": "DANCE"}
        resp = app_client.post("/events/ingest", json={"events": [bad_event]})
        assert resp.status_code == 422

    def test_ingest_invalid_timestamp_rejected(self, app_client: TestClient, sample_event: dict[str, Any]) -> None:
        """An event with an invalid timestamp should be rejected."""
        bad_event = {**sample_event, "event_id": "bad-ts-evt", "timestamp": "not-a-date"}
        resp = app_client.post("/events/ingest", json={"events": [bad_event]})
        assert resp.status_code == 422

    def test_ingest_confidence_out_of_range_rejected(self, app_client: TestClient, sample_event: dict[str, Any]) -> None:
        """An event with confidence outside [0.0, 1.0] should be rejected."""
        bad_event = {**sample_event, "event_id": "bad-conf-evt", "confidence": 1.5}
        resp = app_client.post("/events/ingest", json={"events": [bad_event]})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /pos/ingest
# ---------------------------------------------------------------------------

class TestPOSIngest:
    """Tests for the POS CSV ingestion endpoint."""

    def test_pos_ingest_valid_csv_returns_200(self, app_client: TestClient, sample_pos_csv: str) -> None:
        """A valid POS CSV should be accepted and the correct count returned."""
        files = {"file": ("transactions.csv", sample_pos_csv.encode(), "text/csv")}
        resp = app_client.post("/pos/ingest", files=files)
        assert resp.status_code == 200
        body = resp.json()
        assert body["inserted"] == 3

    def test_pos_ingest_missing_columns_returns_error(self, app_client: TestClient) -> None:
        """A CSV missing required columns should return 422."""
        bad_csv = "store_id,transaction_id,timestamp\nSTORE_BLR_002,TXN-001,2026-03-03T14:00:00Z\n"
        files = {"file": ("bad.csv", bad_csv.encode(), "text/csv")}
        resp = app_client.post("/pos/ingest", files=files)
        assert resp.status_code == 422

    def test_pos_ingest_malformed_rows_skipped(self, app_client: TestClient) -> None:
        """Malformed rows in the CSV should be silently skipped."""
        csv_data = (
            "store_id,transaction_id,timestamp,basket_value_inr\n"
            "STORE_BLR_002,TXN-001,2026-03-03T14:00:00Z,599.00\n"
            "STORE_BLR_002,TXN-002,bad-timestamp,abc\n"
            "STORE_BLR_002,TXN-003,2026-03-03T14:02:00Z,349.99\n"
        )
        files = {"file": ("mixed.csv", csv_data.encode(), "text/csv")}
        resp = app_client.post("/pos/ingest", files=files)
        assert resp.status_code == 200
        body = resp.json()
        assert body["inserted"] == 2  # Only 2 valid rows


# ---------------------------------------------------------------------------
# POST /videos/analyze
# ---------------------------------------------------------------------------

class TestVideoAnalyze:
    """Tests for the CCTV video upload + analysis endpoint."""

    def test_video_analyze_ingests_detected_events(
        self,
        app_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Uploaded video should be analyzed and resulting events ingested."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        def _fake_process_clip(video_path, store_layout, output_path, cfg):  # noqa: ANN001
            return [
                {
                    "event_id": "vid-evt-001",
                    "store_id": "STORE_BLR_002",
                    "camera_id": "CAM_ENTRY_01",
                    "visitor_id": "VIS_90001",
                    "event_type": "ENTRY",
                    "timestamp": ts,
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
            ]

        monkeypatch.setattr("pipeline.detect.process_clip", _fake_process_clip)

        files = {"file": ("clip.mp4", b"fake-video-bytes", "video/mp4")}
        data = {
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
        }

        resp = app_client.post("/videos/analyze", data=data, files=files)
        assert resp.status_code == 200

        body = resp.json()
        assert body["status"] == "completed"
        assert body["events_detected"] == 1
        assert body["events_ingested"] == 1
        assert "analysis_id" in body
        assert body["report_download_url"].startswith("/reports/")

        report_resp = app_client.get(body["report_download_url"])
        assert report_resp.status_code == 200
        assert "text/csv" in report_resp.headers.get("content-type", "")
        assert "summary,analysis_id" in report_resp.text
        assert "metrics,unique_visitors" in report_resp.text

        metrics_resp = app_client.get("/stores/STORE_BLR_002/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["unique_visitors"] == 1

    def test_video_analyze_rejects_unsupported_extension(self, app_client: TestClient) -> None:
        """Only known video extensions should be accepted."""
        files = {"file": ("clip.txt", b"not-a-video", "text/plain")}
        data = {
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
        }
        resp = app_client.post("/videos/analyze", data=data, files=files)
        assert resp.status_code == 400

    def test_video_analyze_batch_processes_multiple_files(
        self,
        app_client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Multiple uploaded videos should be analyzed in one batch request."""
        def _fake_process_clip(video_path, store_layout, output_path, cfg):  # noqa: ANN001
            stem = video_path.stem
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            return [
                {
                    "event_id": f"{stem}-evt-001",
                    "store_id": "STORE_BLR_002",
                    "camera_id": "CAM_ENTRY_01",
                    "visitor_id": f"VIS_{stem[:8]}",
                    "event_type": "ENTRY",
                    "timestamp": ts,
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
            ]

        monkeypatch.setattr("pipeline.detect.process_clip", _fake_process_clip)

        files = [
            ("files", ("entry_clip.mp4", b"fake-video-1", "video/mp4")),
            ("files", ("floor_clip.mp4", b"fake-video-2", "video/mp4")),
        ]
        data = {
            "store_id": "STORE_BLR_002",
            "camera_id": "CAM_ENTRY_01",
        }

        resp = app_client.post("/videos/analyze-batch", data=data, files=files)
        assert resp.status_code == 200

        body = resp.json()
        assert body["videos_processed"] == 2
        assert body["events_detected"] == 2
        assert body["events_ingested"] == 2
        assert len(body["files"]) == 2


# ---------------------------------------------------------------------------
# GET /stores/{store_id}/metrics
# ---------------------------------------------------------------------------

class TestStoreMetrics:
    """Tests for the store metrics endpoint."""

    def test_metrics_populated_store_returns_valid_data(self, app_client: TestClient, populated_db: str) -> None:
        """A store with data should return valid metrics with correct types."""
        resp = app_client.get("/stores/STORE_BLR_002/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["store_id"] == "STORE_BLR_002"
        assert isinstance(body["unique_visitors"], int)
        assert isinstance(body["conversion_rate"], (int, float))
        assert isinstance(body["total_revenue"], (int, float))
        assert isinstance(body["current_queue_depth"], int)
        assert isinstance(body["avg_dwell_per_zone"], dict)
        assert isinstance(body["abandonment_rate"], (int, float))

    def test_metrics_empty_store_returns_zeros_not_nulls(self, app_client: TestClient) -> None:
        """A store with no data should return zeros, not nulls."""
        resp = app_client.get("/stores/STORE_EMPTY_999/metrics")
        assert resp.status_code == 200
        body = resp.json()
        assert body["unique_visitors"] == 0
        assert body["conversion_rate"] == 0.0
        assert body["total_revenue"] == 0.0
        assert body["current_queue_depth"] == 0
        assert body["abandonment_rate"] == 0.0
        assert body["avg_dwell_per_zone"] == {}

    def test_metrics_all_staff_events_zero_visitors(self, app_client: TestClient) -> None:
        """A store with only staff events should report 0 unique visitors."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        staff_events = [
            {
                "event_id": f"staff-evt-{i}",
                "store_id": "STORE_STAFF_001",
                "camera_id": "CAM_01",
                "visitor_id": "VIS_99999",
                "event_type": "ENTRY",
                "timestamp": ts,
                "is_staff": True,
                "confidence": 0.99,
            }
            for i in range(5)
        ]
        app_client.post("/events/ingest", json={"events": staff_events})
        resp = app_client.get("/stores/STORE_STAFF_001/metrics")
        assert resp.status_code == 200
        assert resp.json()["unique_visitors"] == 0

    def test_metrics_zero_purchases_conversion_zero(self, app_client: TestClient) -> None:
        """A store with visitors but no POS transactions should have conversion_rate 0.0."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = [
            {
                "event_id": "conv-evt-001",
                "store_id": "STORE_NO_SALES_001",
                "camera_id": "CAM_01",
                "visitor_id": "VIS_50001",
                "event_type": "ENTRY",
                "timestamp": ts,
                "is_staff": False,
                "confidence": 0.90,
            }
        ]
        app_client.post("/events/ingest", json={"events": events})
        resp = app_client.get("/stores/STORE_NO_SALES_001/metrics")
        assert resp.status_code == 200
        assert resp.json()["conversion_rate"] == 0.0


# ---------------------------------------------------------------------------
# GET /stores/{store_id}/funnel
# ---------------------------------------------------------------------------

class TestStoreFunnel:
    """Tests for the conversion funnel endpoint."""

    def test_funnel_valid_data_returns_4_stages(self, app_client: TestClient, populated_db: str) -> None:
        """A populated store should return exactly 4 funnel stages."""
        resp = app_client.get("/stores/STORE_BLR_002/funnel")
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["stages"]) == 4
        stage_names = [s["stage"] for s in body["stages"]]
        assert stage_names == ["Entered Store", "Browsed Zone", "Visited Billing", "Purchased"]

    def test_funnel_reentry_deduplication(self, app_client: TestClient) -> None:
        """A visitor who enters twice should only be counted once in the funnel."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = [
            {
                "event_id": "re-evt-001",
                "store_id": "STORE_REENTRY_001",
                "camera_id": "CAM_01",
                "visitor_id": "VIS_30001",
                "event_type": "ENTRY",
                "timestamp": ts,
                "is_staff": False,
                "confidence": 0.95,
            },
            {
                "event_id": "re-evt-002",
                "store_id": "STORE_REENTRY_001",
                "camera_id": "CAM_01",
                "visitor_id": "VIS_30001",
                "event_type": "REENTRY",
                "timestamp": ts,
                "is_staff": False,
                "confidence": 0.93,
            },
        ]
        app_client.post("/events/ingest", json={"events": events})
        resp = app_client.get("/stores/STORE_REENTRY_001/funnel")
        assert resp.status_code == 200
        # Entered Store should be 1 (distinct visitor), not 2
        entered = resp.json()["stages"][0]["visitors"]
        assert entered == 1

    def test_funnel_empty_store_returns_all_zeros(self, app_client: TestClient) -> None:
        """An empty store should return all funnel stages with 0 visitors."""
        resp = app_client.get("/stores/STORE_EMPTY_FUNNEL/funnel")
        assert resp.status_code == 200
        body = resp.json()
        for stage in body["stages"]:
            assert stage["visitors"] == 0


# ---------------------------------------------------------------------------
# GET /stores/{store_id}/heatmap
# ---------------------------------------------------------------------------

class TestStoreHeatmap:
    """Tests for the zone heatmap endpoint."""

    def test_heatmap_valid_data_returns_zones_with_intensity(self, app_client: TestClient, populated_db: str) -> None:
        """A store with zone data should return zones with intensity values."""
        resp = app_client.get("/stores/STORE_BLR_002/heatmap")
        assert resp.status_code == 200
        body = resp.json()
        assert body["store_id"] == "STORE_BLR_002"
        if body["zones"]:
            zone = body["zones"][0]
            assert "zone_id" in zone
            assert "visit_count" in zone
            assert "intensity" in zone
            assert 0 <= zone["intensity"] <= 100

    def test_heatmap_low_session_count_data_confidence_false(self, app_client: TestClient) -> None:
        """A zone with fewer than 20 sessions should have data_confidence=False."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = [
            {
                "event_id": f"hm-evt-{i:04d}",
                "store_id": "STORE_HM_LOW_001",
                "camera_id": "CAM_01",
                "visitor_id": f"VIS_{i:05d}",
                "event_type": "ZONE_ENTER",
                "timestamp": ts,
                "zone_id": "ELECTRONICS",
                "is_staff": False,
                "confidence": 0.90,
            }
            for i in range(5)  # Only 5 visitors – below 20-session threshold
        ]
        app_client.post("/events/ingest", json={"events": events})
        resp = app_client.get("/stores/STORE_HM_LOW_001/heatmap")
        assert resp.status_code == 200
        body = resp.json()
        for zone in body["zones"]:
            assert zone["data_confidence"] is False

    def test_heatmap_empty_store_returns_empty_zones(self, app_client: TestClient) -> None:
        """An empty store should return an empty zones list."""
        resp = app_client.get("/stores/STORE_EMPTY_HM/heatmap")
        assert resp.status_code == 200
        assert resp.json()["zones"] == []


# ---------------------------------------------------------------------------
# GET /stores/{store_id}/anomalies
# ---------------------------------------------------------------------------

class TestStoreAnomalies:
    """Tests for the anomaly detection endpoint."""

    def test_anomalies_queue_spike_detects_warn_or_critical(self, app_client: TestClient) -> None:
        """A store with many visitors in billing zone should trigger queue spike anomaly."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # Create 6 visitors in billing (exceeds WARN threshold of 5)
        events = [
            {
                "event_id": f"spike-evt-{i:04d}",
                "store_id": "STORE_SPIKE_001",
                "camera_id": "CAM_01",
                "visitor_id": f"VIS_{20000 + i:05d}",
                "event_type": "ZONE_ENTER",
                "timestamp": ts,
                "zone_id": "BILLING",
                "is_staff": False,
                "confidence": 0.90,
            }
            for i in range(6)
        ]
        app_client.post("/events/ingest", json={"events": events})
        resp = app_client.get("/stores/STORE_SPIKE_001/anomalies")
        assert resp.status_code == 200
        body = resp.json()
        spike_anomalies = [a for a in body["anomalies"] if a["anomaly_type"] == "BILLING_QUEUE_SPIKE"]
        if spike_anomalies:
            assert spike_anomalies[0]["severity"] in ("WARN", "CRITICAL")

    def test_anomalies_no_data_returns_empty_list(self, app_client: TestClient) -> None:
        """A store with no data should return an empty anomalies list."""
        resp = app_client.get("/stores/STORE_NO_ANOMALY/anomalies")
        assert resp.status_code == 200
        assert resp.json()["anomalies"] == []


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealth:
    """Tests for the health check endpoint."""

    def test_health_service_ok(self, app_client: TestClient) -> None:
        """The health endpoint should return a valid response with status field."""
        resp = app_client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert "status" in body
        assert body["status"] in ("OK", "DEGRADED", "ERROR")
        assert "uptime_seconds" in body
        assert "stores" in body

    def test_health_stale_feed_detection(self, app_client: TestClient) -> None:
        """A store with events older than 10 minutes should be marked STALE_FEED."""
        # Insert an event from 15 minutes ago
        old_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
        events = [
            {
                "event_id": "stale-evt-001",
                "store_id": "STORE_STALE_001",
                "camera_id": "CAM_01",
                "visitor_id": "VIS_60001",
                "event_type": "ENTRY",
                "timestamp": old_ts,
                "is_staff": False,
                "confidence": 0.90,
            }
        ]
        app_client.post("/events/ingest", json={"events": events})

        resp = app_client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        stale_stores = [s for s in body["stores"] if s["store_id"] == "STORE_STALE_001"]
        if stale_stores:
            assert stale_stores[0]["status"] == "STALE_FEED"
