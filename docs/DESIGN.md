# Store Intelligence — Architecture & Design Document

## Architecture Overview

Store Intelligence is a 4-stage pipeline that transforms raw CCTV footage into actionable retail analytics. Each stage is decoupled and communicates through well-defined interfaces, allowing independent scaling and replacement.

```
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Detection Layer │────▶│   Event Stream   │────▶│ Intelligence API │────▶│  Live Dashboard  │
│                  │     │                  │     │                  │     │                  │
│  YOLOv8 +        │     │  Structured JSON │     │  FastAPI +       │     │  Static HTML/JS  │
│  ByteTrack       │     │  event files     │     │  SQLite (WAL)    │     │  via nginx       │
└─────────────────┘     └──────────────────┘     └──────────────────┘     └──────────────────┘
  CCTV footage              events_*.json            REST endpoints          Browser UI
  (MP4/AVI)              + POS CSV upload           /metrics/*, /events/*
```

### Data Flow

```mermaid
graph LR
    A[CCTV Clips<br/>MP4/AVI] -->|YOLOv8 detection| B[Person BBoxes]
    B -->|ByteTrack| C[Track IDs + Positions]
    C -->|Zone Assignment| D[Zone Transitions]
    D -->|Dwell Accumulation| E[Structured Events]
    E -->|JSON file output| F[events_*.json]
    F -->|POST /events/ingest| G[SQLite Database]
    H[POS CSV] -->|POST /pos/ingest| G
    G -->|GET /metrics/*| I[Analytics API]
    I -->|HTTP| J[Dashboard / Clients]
```

### Stage Connections

1. **Detection Layer → Event Stream**: The pipeline produces JSON files (`events_STORE_ID.json`) containing timestamped events. Each event has a UUID, store ID, event type, visitor ID, and type-specific payload fields. This is a batch process — the pipeline runs on pre-recorded clips and writes complete event files.

2. **Event Stream → Intelligence API**: Events are ingested via `POST /events/ingest` as JSON arrays. POS transaction data arrives separately via `POST /pos/ingest` as CSV file uploads. Both endpoints use UPSERT semantics (based on `event_id` and `transaction_id`) for idempotent re-ingestion.

3. **Intelligence API → Live Dashboard**: The dashboard polls or subscribes to API endpoints under `/metrics/{store_id}/*`. All metric endpoints compute results in real-time from the database with no caching layer, ensuring data freshness.

---

## Detection Pipeline Design

### Object Detection — YOLOv8

We use YOLOv8 (Ultralytics) for person detection in each video frame. Key design decisions:

- **Why YOLOv8**: Provides the best tradeoff between inference speed (~30 FPS on 1080p with a T4 GPU) and detection accuracy (mAP 53.9 on COCO person class). Pre-trained weights on COCO mean immediate deployment without fine-tuning.
- **Model variant**: `yolov8n.pt` (nano) for speed-sensitive deployments, upgradable to `yolov8s.pt` or `yolov8m.pt` for higher accuracy at the cost of inference time.
- **Confidence threshold**: 0.5 for detection confidence, tunable via config.
- **Class filtering**: Only the `person` class (COCO class 0) is retained; all other detections are discarded.

### Multi-Object Tracking — ByteTrack

ByteTrack is used for maintaining consistent track IDs across frames:

- **Integration**: Built into Ultralytics' `model.track()` method — no separate tracking library required.
- **How it works**: Associates detections across frames using intersection-over-union (IoU) of bounding boxes. Low-confidence detections are used for track association but not for new track creation.
- **Track lifecycle**: A track is created on first detection and terminated after `max_lost_frames` (default: 30) of no detection. A new `visitor_id` (prefixed `VIS_`) is assigned to each completed track.

### Staff Classification

Staff vs. customer classification uses HSV color histogram analysis of the torso region:

- **Torso extraction**: The upper-middle third of the bounding box is extracted as the likely torso region.
- **Feature computation**: A 32-dimensional HSV histogram is computed over the torso crop. Hue is quantized into 16 bins, saturation into 8 bins, and value into 8 bins (then concatenated).
- **Classification logic**: If the dominant hue cluster matches the configured staff uniform color range (configurable per store), the person is classified as staff. Aspect ratio (height/width) heuristic helps filter false positives — staff in retail settings tend to have different motion patterns.
- **Tradeoff**: This approach works well for solid-colored retail uniforms (aprons, vests) but may misclassify non-uniformed staff or unusual uniform patterns.

### Cross-Camera Re-ID

For stores with multiple cameras, re-identification across camera views is handled by:

- **Appearance vector**: Each track maintains a 32-dimensional HSV histogram (same as staff classification) as an appearance descriptor.
- **Matching**: When a track ends in one camera's field of view, its appearance vector is compared against active tracks in overlapping cameras using cosine similarity.
- **Time window**: Re-ID matching is only attempted within a 30-second window from the track's last detection, limiting the search space.
- **Threshold**: A cosine similarity threshold of 0.7 is used — matches above this threshold merge the tracks under the same `visitor_id`.

### Zone Assignment

Zones are defined as polygons in `store_layout.json`:

- **Point-in-polygon**: The centroid of each detected bounding box is tested against zone polygons using a ray-casting algorithm.
- **Priority**: If a centroid falls within multiple overlapping zones, the zone with the smallest area takes precedence (most specific zone wins).
- **Events**: `ZONE_ENTER` is emitted on first entry, `ZONE_EXIT` on exit. If a person moves between zones without leaving any, a `ZONE_ENTER` is emitted for the new zone.

### Dwell Tracking

Dwell time is accumulated per zone per visitor:

- **Timer**: Each frame increments the dwell counter for the visitor's current zone.
- **Emission**: A `ZONE_DWELL` event is emitted every 30 seconds of continuous presence in a zone. A final `ZONE_EXIT` event includes the total dwell duration.
- **Usage**: Dwell data feeds the `/metrics/{store_id}/dwell` endpoint, which reports average, median, and percentile dwell times per zone.

---

## Event Schema Design

### Event ID — UUID v4

Each event is assigned a UUID v4 as its primary identifier. This provides:
- **Global uniqueness** without coordination — no central ID assignment service needed
- **Idempotency** — re-ingesting the same event file produces no duplicates
- **Portability** — events from different pipeline runs or stores never collide

### Visitor ID — Session-Scoped

The `visitor_id` follows the format `VIS_<hex>` and is assigned by ByteTrack when a track is created. This ID is:
- **Session-scoped**: A visitor entering the store on Monday and returning on Tuesday gets different IDs
- **Camera-scoped by default**: Unless cross-camera re-ID merges them
- **Used for funnel analysis**: Tracking a visitor from entry through zone visits to billing event

### 8 Event Types

| Event Type | Trigger | Key Fields |
|------------|---------|------------|
| `ENTRY` | Person crosses entry threshold — inbound direction | `visitor_id`, `is_staff`, `confidence` |
| `EXIT` | Track terminated (left FOV or missing >30 frames) | `visitor_id`, `camera_id` |
| `ZONE_ENTER` | Person enters a named zone (from `store_layout.json`) | `visitor_id`, `zone_id` |
| `ZONE_EXIT` | Person leaves a named zone | `visitor_id`, `zone_id`, `dwell_ms` |
| `ZONE_DWELL` | 30+ seconds continuous presence in a zone | `visitor_id`, `zone_id`, `dwell_ms` |
| `BILLING_QUEUE_JOIN` | Visitor enters billing zone while queue_depth > 0 | `visitor_id`, `queue_depth` |
| `BILLING_QUEUE_ABANDON` | Visitor leaves billing zone before POS transaction | `visitor_id` |
| `REENTRY` | Same `visitor_id` detected after a prior `EXIT` (within 30s window) | `visitor_id`, `session_seq` |

These 8 types cover the complete range of in-store behaviors needed for retail analytics.

### Session Sequence Tracking

Each event includes a `session_sequence` integer that monotonically increases within a visitor session. This enables:
- **Ordering**: Events can be sorted by `session_sequence` to reconstruct the visitor's journey
- **Gap detection**: Missing sequence numbers indicate dropped or lost events
- **Timing**: Combined with `timestamp`, sequence gaps reveal pipeline processing issues

---

## API Architecture

### FastAPI + SQLite (WAL Mode)

The API uses FastAPI with SQLite in WAL (Write-Ahead Logging) mode:

- **Zero dependencies**: No external database server to deploy, configure, or monitor
- **WAL mode**: Enables concurrent reads while a single writer is active — sufficient for an API that primarily serves analytics queries
- **Connection management**: A single connection with `check_same_thread=False` is used, protected by Python's GIL for write serialization
- **Startup**: On application startup, the database schema is created if it doesn't exist via `PRAGMA journal_mode=WAL`

### UPSERT Semantics for Idempotency

All ingestion endpoints use SQL `INSERT OR REPLACE` (UPSERT):

- **Events**: Upserted on `event_id` — re-ingesting the same event file updates existing records without creating duplicates
- **POS transactions**: Upserted on `transaction_id` — re-uploading a POS CSV is safe
- **Benefit**: Pipeline re-runs, network retries, and manual re-ingestion all produce consistent results

### Real-Time Computation

All metric endpoints compute results directly from the database on each request:

- **No caching**: Ensures data accuracy — every request reflects the latest ingested data
- **Tradeoff**: At very high request volumes, caching with TTL would improve response times. For the expected load (a few store managers checking dashboards), direct computation is fast enough
- **SQLite performance**: With proper indexes on `store_id`, `event_type`, and `timestamp`, queries complete in <100ms for datasets of millions of events

### Structured JSON Logging

All application logs are emitted as structured JSON with these fields:
- `timestamp` — ISO 8601 UTC
- `level` — DEBUG, INFO, WARNING, ERROR
- `message` — Human-readable log message
- `trace_id` — Correlation ID for request tracing (generated per request)
- `store_id` — When applicable, the store being queried
- `endpoint` — The API endpoint being called

This enables log aggregation tools (ELK, CloudWatch, Grafana Loki) to parse and filter logs effectively.

---

## AI-Assisted Decisions

Throughout the design process, an LLM was consulted at key decision points. Below are three significant instances where the AI's suggestion was considered but ultimately diverged from, along with the reasoning.

### 1. Staff Detection Approach

**What the AI suggested:** Use a pre-trained uniform detection model (such as a custom-trained Faster R-CNN or a dedicated uniform classifier) to distinguish staff from customers based on clothing appearance.

**What I chose:** HSV color histogram analysis of the torso region combined with aspect ratio heuristics.

**Why:**
- (a) No additional model to train, deploy, or maintain — reduces system complexity and operational burden
- (b) Retail uniforms are typically solid-colored aprons or vests, which histogram analysis handles well — the dominant color cluster approach is robust for this specific use case
- (c) Faster inference per frame — computing a 32-dimensional histogram is orders of magnitude cheaper than running a secondary classification model
- (d) Configurable per store — different stores can have different uniform color configurations without retraining

**Tradeoff:** Unusual uniforms (patterns, multi-colored), non-uniformed staff, or staff wearing civilian clothing may be misclassified. If misclassification becomes a significant issue, the histogram thresholds can be tuned per store or a lightweight classifier could be added as a refinement step.

### 2. Cross-Camera Re-ID Strategy

**What the AI suggested:** Use OSNet (or a similar re-identification model from the torchreid library) for deep appearance-based re-identification across camera views.

**What I chose:** Lightweight cosine similarity on 32-dimensional HSV histograms.

**Why:**
- (a) The 30-second cross-camera matching window drastically limits the search space — we only need to compare recent track endings against a small set of active tracks, not a gallery of thousands
- (b) A 32-dimensional feature vector is much faster to compute and compare than a 512-dimensional deep feature vector from OSNet
- (c) Retail environments typically have controlled, consistent lighting conditions — color-based matching provides sufficient discriminative power under these constraints
- (d) No GPU overhead for the re-ID step — the HSV histogram is already computed for staff classification, so it's essentially free

**When this would change:** If the system scales to 40+ stores with varying lighting conditions (outdoor areas, harsh fluorescent lighting, dimly lit back rooms), a deep re-ID model would provide more robust cross-camera matching. The histogram approach is a deliberate v1 simplification.

### 3. Anomaly Detection Thresholds

**What the AI suggested:** Use statistical process control (SPC) with dynamic baselines computed from rolling windows of historical data (e.g., X-bar control charts for footfall, CUSUM for conversion rate drift).

**What I chose:** Fixed, configurable thresholds with historical comparison as a secondary check.

**Why:**
- (a) The system needs to work from day one without any historical data — SPC requires a baseline period before it can detect deviations
- (b) Fixed thresholds are easier to explain to store managers — "Footfall below 50/day triggers an alert" is more intuitive than "Footfall is 2.3 standard deviations below the 14-day rolling mean"
- (c) Historical comparison is included as a secondary signal — when metrics deviate from fixed thresholds, the API also returns comparison to the previous period, providing context
- (d) SPC introduces sensitivity parameters (window size, control limits) that require tuning per store and metric — premature complexity for v1

**v2 enhancement path:** SPC with dynamic baselines would be a strong v2 enhancement, particularly for chains of similar stores where baseline behavior can be shared. The current architecture makes this straightforward — the anomaly detection module can be swapped without affecting other components.

---

## Data Model

### Events Table

```sql
CREATE TABLE IF NOT EXISTS events (
    event_id        TEXT PRIMARY KEY,
    store_id        TEXT    NOT NULL,
    camera_id       TEXT    NOT NULL,
    visitor_id      TEXT    NOT NULL,
    event_type      TEXT    NOT NULL,
    timestamp       TEXT    NOT NULL,
    zone_id         TEXT,
    dwell_ms        INTEGER NOT NULL DEFAULT 0,
    is_staff        INTEGER NOT NULL DEFAULT 0,
    confidence      REAL    NOT NULL DEFAULT 1.0,
    queue_depth     INTEGER,
    sku_zone        TEXT,
    session_seq     INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_events_store_id ON events(store_id);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_visitor_id ON events(visitor_id);
CREATE INDEX IF NOT EXISTS idx_events_event_type ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_is_staff ON events(is_staff);
CREATE INDEX IF NOT EXISTS idx_events_store_ts ON events(store_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_events_visitor_store ON events(visitor_id, store_id);
```

### POS Transactions Table

```sql
CREATE TABLE IF NOT EXISTS pos_transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    store_id        TEXT    NOT NULL,
    transaction_id  TEXT    NOT NULL,
    timestamp       TEXT    NOT NULL,
    basket_value_inr REAL   NOT NULL DEFAULT 0.0,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(store_id, transaction_id)
);

CREATE INDEX IF NOT EXISTS idx_pos_store_id ON pos_transactions(store_id);
CREATE INDEX IF NOT EXISTS idx_pos_timestamp ON pos_transactions(timestamp);
CREATE INDEX IF NOT EXISTS idx_pos_store_ts ON pos_transactions(store_id, timestamp);
```

### Index Strategy

- Composite index on `(store_id, event_type)` supports metric queries that filter by store and event type (e.g., counting entries per day)
- Composite index on `(store_id, timestamp)` supports time-range queries for footfall trends and peak hour analysis
- Composite index on `(store_id, visitor_id)` supports per-visitor journey reconstruction
- POS index on `(store_id, timestamp)` supports revenue trend queries

---

## Error Handling Strategy

### Partial Success on Ingestion

Event and POS ingestion endpoints return `207 Multi-Status` when a batch contains a mix of successful and failed records:

```json
{
  "status": "partial_success",
  "total": 100,
  "succeeded": 97,
  "failed": 3,
  "errors": [
    { "index": 12, "reason": "Missing required field: event_type" },
    { "index": 45, "reason": "Invalid timestamp format" },
    { "index": 89, "reason": "Duplicate event_id already exists" }
  ]
}
```

This prevents a single malformed record from blocking the ingestion of an entire batch.

### Graceful Degradation

When the system encounters missing or incomplete data, it returns sensible defaults rather than errors:

- **Empty store**: Metrics endpoints return zeros for all values rather than 404 or 500 errors
- **No POS data**: Funnel shows entry and zone metrics but conversion rate is reported as 0% with a note that no POS data is available
- **Partial data**: Each metric endpoint is independent — a failure in one does not affect others

### Idempotency via UPSERT

All write operations use `INSERT OR REPLACE`, making the system safe against:
- Duplicate pipeline runs (same event file ingested twice)
- Network retries (HTTP client re-sends the same request)
- Manual re-ingestion (user re-uploads the same data)

### Structured Error Responses

All error responses follow a consistent schema:

```json
{
  "error": {
    "code": "STORE_NOT_FOUND",
    "message": "No data found for store_id: STORE_XXX",
    "details": {}
  }
}
```

Error codes are machine-readable strings that clients can use for programmatic error handling.

---

## Scalability Considerations

### SQLite Limitations

SQLite is an excellent choice for the current scale but has known limitations:

- **Single writer**: Only one write transaction can be active at a time. WAL mode allows concurrent reads but writes are serialized.
- **No network access**: SQLite is an embedded database — it cannot be shared across multiple API instances.
- **Dataset size**: Performance degrades gracefully up to ~10GB databases. Beyond that, query planning and index maintenance become bottlenecks.

### Migration Path to PostgreSQL

When the system outgrows SQLite, the migration path is:

1. **Export** data from SQLite using `sqlite3 .dump` or Python's `sqlite3` module
2. **Replace** the `database.py` module with a PostgreSQL adapter (using `asyncpg` or `psycopg3`)
3. **Update** SQL dialect (e.g., `INSERT OR REPLACE` → `INSERT ... ON CONFLICT DO UPDATE`)
4. **Add** PostgreSQL service to `docker-compose.yml`
5. **Add** connection pooling (PgBouncer or built-in pooler)

The application code (models, endpoints, business logic) requires minimal changes because the SQL operations are already parameterized and the schema is compatible.

### Scaling to 40 Stores

At 40 stores with real-time event ingestion:

| Concern | Current Approach | Scaled Approach |
|---------|-----------------|-----------------|
| Database | SQLite (single file) | PostgreSQL with connection pooling |
| Ingestion | Synchronous POST | Message queue (RabbitMQ/Kafka) + worker pool |
| Detection | Batch processing | Real-time stream processing (one pipeline per camera) |
| API | Single instance | Horizontal scaling behind a load balancer |
| Storage | Local disk | Object storage (S3) for video clips and event archives |
| Monitoring | Structured logs | Prometheus metrics + Grafana dashboards |

### Batch vs. Streaming Tradeoffs

The current batch approach (process clips → emit events → ingest) was chosen because:
- Simpler to develop and debug — batch runs are repeatable and inspectable
- No infrastructure for stream processing required
- Latency is acceptable for daily/periodic analytics

Streaming would be necessary when:
- Real-time alerts are required (e.g., "queue exceeds 10 people, open another register")
- The dashboard needs sub-minute data freshness
- Multiple pipeline instances need coordinated write access
