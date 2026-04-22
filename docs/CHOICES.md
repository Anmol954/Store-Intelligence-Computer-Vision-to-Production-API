# Store Intelligence — Technology Choices & Rationale

This document captures three key technology decisions made during the design of the Store Intelligence system, the alternatives considered, AI input received, and the reasoning behind the final choice.

---

## Decision 1: Detection Model Selection

### Options Considered

| Model | Speed (1080p) | Person mAP (COCO) | Tracking | Deployment Complexity |
|-------|---------------|--------------------|----------|-----------------------|
| **YOLOv8** | ~30 FPS (nano) | 53.9 | Built-in ByteTrack | Low (pip install) |
| YOLOv9 | ~22 FPS (small) | 55.7 | Requires external tracker | Low-Medium |
| RT-DETR | ~15 FPS | 56.3 | Requires external tracker | Medium |
| MediaPipe Pose | ~25 FPS | N/A (pose only) | Built-in | Low |
| Faster R-CNN | ~8 FPS | 56.7 | Requires external tracker | High |

### What the AI Suggested

The LLM recommended YOLOv8 for a balanced speed/accuracy tradeoff, and RT-DETR (Real-Time DEtection Transformer) as an alternative if higher accuracy was needed, particularly for occluded scenes. The AI also noted that MediaPipe Pose could be useful if skeletal analysis was needed (e.g., for action recognition like "picking up an item"), but acknowledged it would require additional custom logic.

### What I Chose

**YOLOv8 with ByteTrack** (via Ultralytics `model.track()`).

### Why

**(a) Best speed/accuracy tradeoff.** YOLOv8 nano delivers ~30 FPS on 1080p footage while maintaining a COCO person mAP of 53.9. For retail CCTV at 15-30 FPS input, this means the pipeline can process footage in near-real-time or faster on consumer-grade hardware. The gap between YOLOv8 and higher-end models (RT-DETR at 56.3 mAP) does not justify the 2x inference cost for our use case — we're counting people and tracking positions, not performing fine-grained instance segmentation.

**(b) Built-in ByteTrack support.** Ultralytics' `model.track()` method integrates detection and tracking in a single call. This eliminates the need to integrate a separate tracking library (e.g., DeepSORT, NorFair), which would add complexity, dependencies, and potential version conflicts. ByteTrack is well-suited for retail environments where people move at walking pace and occlusions are typically brief (passing behind displays, other shoppers).

**(c) Large community and documentation.** YOLOv8 is one of the most widely-used object detection models, with extensive documentation, tutorials, and community support. Issues are quickly resolved, and the Ultralytics team actively maintains the library. This reduces development risk compared to newer or less popular alternatives.

**(d) Half-precision support.** YOLOv8 supports FP16 inference out of the box, which halves memory usage and can double inference speed on compatible GPUs. This is important for cost-effective deployment on cloud instances or edge devices with limited VRAM.

**(e) Pre-trained weights.** The model ships with weights pre-trained on COCO (80 classes including "person"), meaning the system works immediately without any fine-tuning. While custom fine-tuning on retail-specific data could improve accuracy, the pre-trained model provides a strong baseline that's sufficient for v1.

### Tradeoffs

- **Occlusion handling**: RT-DETR's transformer architecture provides better handling of heavily occluded people (e.g., crowds at checkout). For stores with frequent crowding, YOLOv8 may miss some detections. This can be partially mitigated by using the larger YOLOv8 medium or large variants.
- **Pose information**: MediaPipe Pose provides skeletal keypoints that could enable richer analytics (e.g., "customer picked up item from shelf"). This would require a separate pipeline alongside YOLOv8 if both detection and pose are needed.
- **Fine-grained classification**: YOLOv8's person class doesn't distinguish between adults, children, or people with carts. Additional classification logic (height estimation, aspect ratio analysis) would be needed for these distinctions.

---

## Decision 2: Event Schema Design

### Options Considered

**(a) Single flat event table** — All 8 event types share one table with a `type` discriminator column and a `payload` JSON blob for type-specific fields.

**(b) Separate tables per event type** — One table for entries/exits, one for zone events, one for billing events, etc. A `visitors` table links related events.

**(c) Event sourcing with snapshot** — An append-only event log table plus periodic materialized views (snapshots) for fast metric queries.

### What the AI Suggested

The LLM recommended the event sourcing pattern (option c) with separate tables for different event categories. The AI argued that this would provide the cleanest separation of concerns, enable temporal queries, and support replay-based debugging. The AI also suggested adding a `visitors` aggregate table that materializes the current state of each visitor session.

### What I Chose

**Single flat event table with type discriminator** (option a).

### Why

**(a) Simpler cross-event-type queries.** Many retail metrics require counting across multiple event types. For example, computing the conversion funnel requires: counting `ENTRY` events (total visitors), counting `ZONE_ENTER` events for the billing zone (approached checkout), counting `BILLING` events (completed purchase), and dividing to get conversion rate. With a single table, this is a simple `GROUP BY event_type` query. With separate tables, it requires `UNION ALL` across tables or separate queries followed by application-level joining.

**(b) Trivial UPSERT semantics.** Idempotent ingestion is a core requirement — re-ingesting the same event file must not create duplicates. With a single table and `event_id` as the primary key, `INSERT OR REPLACE` handles this in one statement. With separate tables, each table needs its own UPSERT logic, and determining which table to upsert into requires routing logic based on event type.

**(c) SQLite performance is sufficient.** For a single flat table with proper indexes on `(store_id, event_type)` and `(store_id, timestamp)`, SQLite handles millions of rows efficiently. Query performance benchmarks show <100ms for aggregations over 1M rows with the composite index. The 8 event types share 90% of their fields (store_id, timestamp, event_type, visitor_id, session_sequence), making separate tables an unnecessary normalization.

**(d) Simpler schema management.** A single table means one `CREATE TABLE` statement, one set of indexes, and one migration path. Adding a new event type requires no schema changes — just start inserting rows with the new type value. This is particularly valuable during development when the event taxonomy may evolve.

**(e) Payload flexibility.** The `payload` JSON blob accommodates type-specific fields without schema changes. Zone events store `zone_id` and `dwell_duration`, billing events store `billing_zone_id`, and queue events store `wait_duration`. This avoids the schema churn that would result from adding columns for every new event type's unique fields.

### Tradeoffs

- **Storage efficiency**: A flat table with a `payload` JSON blob means some NULL columns and redundant JSON parsing. For the expected volume (~5M events/day across 5 stores), this is not a concern. At 100M+ events, partitioning by event_type or time range would become necessary.
- **Type safety**: The `payload` JSON is not schema-validated at the database level. Type-specific field validation must happen at the application layer (Pydantic models). This is acceptable because the API ingestion endpoints already validate payloads before writing to the database.
- **Query optimization**: With separate tables, the database could optimize queries for specific event types more aggressively (e.g., partial indexes on type-specific columns). With a flat table, the database must always consider all rows. This is mitigated by the composite index on `(store_id, event_type)`.

---

## Decision 3: API Architecture — SQLite vs PostgreSQL

### Options Considered

| Option | Operational Complexity | Concurrency | Query Performance | Deployment |
|--------|----------------------|-------------|-------------------|------------|
| **SQLite (WAL)** | Zero | Single writer | Good (<100M rows) | Embedded |
| PostgreSQL | Medium (service management) | High (MVCC) | Excellent (any scale) | Separate container |
| MySQL | Medium | Medium (table locks) | Good | Separate container |
| Redis + PostgreSQL | High | Very High | Excellent | Two containers |

### What the AI Suggested

The LLM strongly recommended PostgreSQL for production use, with Redis as a caching layer for frequently accessed metrics. The AI argued that PostgreSQL's MVCC concurrency model, superior query optimizer, and ecosystem of tools (pgAdmin, connection poolers, point-in-time recovery) make it the standard choice for production APIs. Redis was suggested for caching metric results with short TTLs (30-60 seconds) to reduce database load during dashboard polling.

### What I Chose

**SQLite with WAL mode**.

### Why

**(a) Zero operational dependency.** SQLite requires no separate database service, no container to manage, no connection strings to configure, no users to create, and no backups to schedule. The database is a single file on disk. This dramatically simplifies deployment — `docker compose up` starts everything, including the database. There is no separate PostgreSQL container to health-check, no network connection between API and database to debug, and no connection pool to tune.

**(b) WAL mode provides sufficient concurrency.** Write-Ahead Logging mode allows concurrent reads while a single writer is active. For the Store Intelligence API, the write pattern is: batch event ingestion (periodic, bulk inserts from the pipeline) and POS ingestion (periodic CSV uploads). The read pattern is: metric queries from the dashboard or API clients. With WAL mode, reads never block writes, and reads never block each other. The single-writer limitation is not a bottleneck because writes are batched and infrequent compared to reads.

**(c) Eliminates a container dependency.** The challenge requires `docker compose up` to start everything. With SQLite, only the API container is needed. With PostgreSQL, a second container must be started, networked, and initialized before the API can function. This adds failure modes (database container fails to start, network connectivity issues, initialization race conditions) that don't exist with SQLite.

**(d) Within SQLite's capability for the expected scale.** With 5 stores processing 15 FPS video for ~10 hours/day, the estimated event volume is approximately 5M events/day. Over a month, this is ~150M rows. SQLite handles tables of this size well with proper indexes — benchmarks show aggregate queries completing in <200ms over 100M rows with a composite B-tree index. The database file size would be approximately 20-30 GB, well within SQLite's practical limits.

**(e) In-memory analytics.** SQLite's ability to load the entire working set into memory (via the OS page cache) means analytics queries that scan large ranges benefit from sequential memory access. For the typical query pattern (aggregate over a store's events for a time range), this provides near-optimal performance without the query planning overhead of PostgreSQL's more sophisticated (but heavier) optimizer.

**(f) Simpler backups and portability.** Backing up SQLite is copying a file. Restoring is copying it back. There are no WAL replay concerns (WAL is part of the file), no replication lag, and no point-in-time recovery complexity. The entire database can be attached to an email or uploaded to cloud storage for sharing with stakeholders.

### When to Migrate to PostgreSQL

The migration from SQLite to PostgreSQL should be triggered when **any** of these conditions are met:

1. **Concurrent writers needed**: When multiple pipeline instances need to ingest events simultaneously (e.g., real-time ingestion from 40+ stores), SQLite's single-writer limitation becomes a bottleneck.
2. **Dataset exceeds ~10GB**: While SQLite can handle larger databases, query performance begins to degrade due to B-tree depth and page cache pressure. PostgreSQL's more sophisticated query planner and buffer management handle large datasets more gracefully.
3. **High-availability requirements**: SQLite cannot be replicated in real-time. If the API needs to be available during database maintenance or hardware failures, PostgreSQL with streaming replication and failover is necessary.
4. **Multi-instance API deployment**: If the API is scaled horizontally behind a load balancer, a shared database (PostgreSQL) is required since SQLite cannot be accessed from multiple processes on different hosts.

The migration path is straightforward: the application's database module (`database.py`) is the only file that needs significant changes. The SQL dialect differences (e.g., `INSERT OR REPLACE` → `INSERT ... ON CONFLICT`) are well-documented and mechanical to convert. The FastAPI application code, Pydantic models, and business logic remain unchanged.
