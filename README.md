# Store Intelligence

End-to-end retail analytics pipeline: CCTV → YOLOv8 Detection → Event Stream → Intelligence API → Live Dashboard.

Built for the Apex Retail Store Intelligence engineering challenge.

---

## Quick Start (Docker)

```bash
git clone <repo-url>
cd store-intelligence

# Place your CCTV clips in the CCTV Footage/ folder
docker compose up --build

# API:       http://localhost:8000
# Dashboard: http://localhost:3000
# API Docs:  http://localhost:8000/docs
```

## Run Detection Pipeline

### Batch mode (all clips at once)

```bash
# Install pipeline dependencies
pip install -r requirements.txt

# Process all CCTV clips → structured events
# CAM 4 (storage room) is automatically excluded from customer metrics
python -m pipeline.detect batch \
  --clips-dir "CCTV Footage" \
  --layout data/store_layout.json \
  --output-dir data/output
```

### Single clip

```bash
python -m pipeline.detect clip \
  --video "CCTV Footage/CAM 1.mp4" \
  --layout data/store_layout.json \
  --output data/output/cam1_events.jsonl
```

### Ingest events into the API

```bash
# Ingest detection events (from JSONL files)
python scripts/ingest_all.py

# Or manually via curl:
curl -X POST http://localhost:8000/events/ingest \
  -H "Content-Type: application/json" \
  -d @data/output/events.jsonl

# Ingest POS transaction data
curl -X POST http://localhost:8000/pos/ingest \
  -F "file=@data/samples/pos_transactions.csv"
```

## Run Tests

```bash
pip install -r requirements.api.txt

# Run the provided assertion tests (acceptance gate)
python -m pytest assertions.py -v

# Run full test suite
python -m pytest tests/ -v --tb=short
```

## Architecture

```
CCTV Footage/*.mp4
       │
       ▼
┌──────────────────┐
│  pipeline/        │  YOLOv8n + ByteTrack
│  detect.py        │  → Person detection & tracking
│  tracker.py       │  → Cross-camera Re-ID & zone state
│  emit.py          │  → Event schema & serialization
└────────┬─────────┘
         │  data/output/*.jsonl
         ▼
┌──────────────────┐
│  app/             │  FastAPI + SQLite (WAL mode)
│  main.py          │  → REST API + video upload
│  metrics.py       │  → Real-time metric computation
│  funnel.py        │  → Session-based conversion funnel
│  anomalies.py     │  → Anomaly detection
│  ingestion.py     │  → Idempotent UPSERT ingestion
└────────┬─────────┘
         │  JSON API
         ▼
┌──────────────────┐
│  webapp/          │  Live Dashboard (2s auto-refresh)
│  index.html       │  Upload CCTV · Metrics · Analytics
└──────────────────┘
```

## Project Structure

```
├── pipeline/               # Detection pipeline
│   ├── detect.py           # YOLOv8 inference + ByteTrack (SAVE_ANNOTATED=True)
│   ├── tracker.py          # StoreTracker: zone state, Re-ID, queue tracking
│   ├── emit.py             # EventEmitter: schema validation + JSONL output
│   ├── config.py           # Pipeline configuration dataclasses
│   └── utils.py            # VideoReader, helpers
├── app/                    # FastAPI application
│   ├── main.py             # All REST endpoints + video upload
│   ├── metrics.py          # Real-time store metrics
│   ├── funnel.py           # 4-stage conversion funnel
│   ├── anomalies.py        # Anomaly detection engine
│   ├── ingestion.py        # Event + POS ingestion with dedup
│   ├── database.py         # SQLite WAL layer
│   ├── models.py           # Pydantic schemas
│   └── health.py           # Health check with STALE_FEED detection
├── webapp/                 # Static dashboard (served by nginx)
│   ├── index.html          # 3-tab UI: Upload · Dashboard · Analytics
│   ├── app.js              # API polling + rendering
│   └── style.css           # Glassmorphism dark theme
├── tests/                  # pytest suite
│   ├── test_api.py         # API endpoint tests
│   ├── test_metrics.py     # Metric computation tests
│   ├── test_ingestion.py   # Ingestion + idempotency tests
│   ├── test_anomalies.py   # Anomaly detection tests
│   └── test_pipeline.py    # Pipeline unit tests
├── docs/
│   ├── DESIGN.md           # Architecture + AI-Assisted Decisions
│   └── CHOICES.md          # 3 decisions with full reasoning
├── assertions.py           # 10 example assertions (acceptance gate)
├── data/
│   ├── store_layout.json   # Zone definitions per camera
│   └── samples/pos_transactions.csv
├── docker-compose.yml
├── Dockerfile
└── README.md
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/events/ingest` | Batch ingest up to 500 detection events (idempotent by event_id) |
| `POST` | `/pos/ingest` | Ingest POS transactions (CSV upload) |
| `POST` | `/videos/analyze` | Upload & analyze a single CCTV clip |
| `POST` | `/videos/analyze-batch` | Upload & analyze multiple CCTV clips |
| `GET` | `/stores/{id}/metrics` | Unique visitors, conversion rate, avg dwell, queue depth, abandonment |
| `GET` | `/stores/{id}/funnel` | 4-stage conversion funnel (Entry → Browse → Billing → Purchase) |
| `GET` | `/stores/{id}/heatmap` | Zone visit frequency + avg dwell, normalised 0–100 |
| `GET` | `/stores/{id}/anomalies` | Active anomalies with severity (INFO/WARN/CRITICAL) |
| `GET` | `/health` | Service status + per-store STALE_FEED detection |

All endpoints return structured JSON. Interactive docs at `/docs` (Swagger) and `/redoc`.

## Edge Cases Handled

| Edge Case | How It's Handled |
|-----------|-----------------|
| Group entry | ByteTrack assigns individual track IDs per person |
| Staff movement | HSV histogram torso classification flags `is_staff=true` |
| Re-entry | Appearance matching within 30s window emits `REENTRY` event |
| Partial occlusion | Low-confidence detections flagged, not dropped |
| Queue buildup | Zone-based queue depth tracking + abandonment detection |
| Empty store | API returns zeros, not errors or nulls |
| CAM 4 (storage room) | Automatically excluded from batch processing |

## Design Documentation

- **[DESIGN.md](docs/DESIGN.md)** — Full architecture overview, data flow, AI-Assisted Decisions section
- **[CHOICES.md](docs/CHOICES.md)** — Three key decisions: (1) YOLOv8 model selection, (2) event schema design, (3) SQLite vs PostgreSQL

## Notes

- Set `SAVE_ANNOTATED = True` in `pipeline/detect.py` to generate annotated videos with bounding boxes
- Update zone polygon coordinates in `store_layout.json` for your specific store layout
- The dashboard auto-refreshes every 2 seconds
- All test files include AI prompt blocks as required by the challenge specification
