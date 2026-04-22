"""
FastAPI application entry point for the Store Intelligence API.

Exposes REST endpoints for:
- Event ingestion (detection events + POS transactions)
- Real-time store metrics
- Conversion funnel analysis
- Zone heatmap
- Anomaly detection
- Service health checks

Run with: ``python -m uvicorn app.main:app --host 0.0.0.0 --port 8000``
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time
from io import StringIO
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Optional
from uuid import uuid4

from contextlib import asynccontextmanager
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.anomalies import detect_anomalies
from app.database import get_connection, get_events_by_store, init_db
from app.funnel import compute_funnel
from app.health import get_health
from app.ingestion import ingest_events, ingest_pos_transactions
from app.logging_config import generate_trace_id, setup_logging, trace_id_ctx
from app.metrics import compute_store_metrics
from app.models import (
    AnomaliesResponse,
    FunnelResponse,
    HeatmapResponse,
    HeatmapZone,
    IngestResponse,
    StoreEvent,
    StoreMetrics,
)

# ---------------------------------------------------------------------------
# Logging & configuration
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("STORE_INTELLIGENCE_DB", "data/store_intelligence.db")
LOG_LEVEL = os.environ.get("STORE_INTELLIGENCE_LOG_LEVEL", "INFO")
LOG_FILE = os.environ.get("STORE_INTELLIGENCE_LOG_FILE")

# Application start time (for uptime tracking)
APP_START_TIME = datetime.now(timezone.utc)
UPLOADS_DIR = Path(os.environ.get("STORE_INTELLIGENCE_UPLOADS_DIR", "data/uploads"))
PIPELINE_OUTPUT_DIR = Path(os.environ.get("STORE_INTELLIGENCE_OUTPUT_DIR", "data/output"))
REPORTS_DIR = Path(os.environ.get("STORE_INTELLIGENCE_REPORTS_DIR", "data/reports"))
STORE_LAYOUT_PATH = Path(os.environ.get("STORE_INTELLIGENCE_LAYOUT", "data/store_layout.json"))
PIPELINE_CONFIG_PATH = Path(os.environ.get("STORE_INTELLIGENCE_PIPELINE_CONFIG", "data/config.json"))

# In-memory index mapping analysis IDs to generated report files.
ANALYSIS_REPORTS: dict[str, Path] = {}


# ---------------------------------------------------------------------------
# Lifespan (startup/shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Initialise logging and database on application startup."""
    setup_logging(log_level=LOG_LEVEL, log_file=LOG_FILE)
    logger.info("Store Intelligence API starting up")
    init_db(DB_PATH)
    logger.info("Database initialised at %s", DB_PATH)
    yield
    logger.info("Store Intelligence API shutting down")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Store Intelligence API",
    description=(
        "Real-time retail store intelligence: event ingestion, metrics, "
        "funnel analysis, heatmap, anomaly detection, and health monitoring."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Middleware: structured request/response logging with trace ID
# ---------------------------------------------------------------------------

@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """
    Middleware that:
    1. Extracts or generates a trace ID from the ``X-Trace-ID`` header.
    2. Logs request start/end with structured fields.
    3. Measures and records latency.
    """
    # --- Trace ID ---
    trace_id = request.headers.get("X-Trace-ID") or generate_trace_id()
    trace_id_ctx.set(trace_id)

    start = time.perf_counter()

    logger.info(
        "Request started",
        extra={
            "endpoint": str(request.url.path),
            "method": request.method,
            "trace_id": trace_id,
        },
    )

    try:
        response = await call_next(request)
    except Exception as exc:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.error(
            "Request failed",
            extra={
                "endpoint": str(request.url.path),
                "method": request.method,
                "latency_ms": latency_ms,
                "status_code": 500,
                "trace_id": trace_id,
                "error": str(exc),
            },
            exc_info=True,
        )
        raise
    finally:
        trace_id_ctx.set("-")

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "Request completed",
        extra={
            "endpoint": str(request.url.path),
            "method": request.method,
            "latency_ms": latency_ms,
            "status_code": response.status_code,
            "trace_id": trace_id,
        },
    )

    # Inject trace ID into response header
    response.headers["X-Trace-ID"] = trace_id
    return response


# ---------------------------------------------------------------------------
# Dependency injection
# ---------------------------------------------------------------------------

def get_db_path() -> str:
    """Return the configured database path."""
    return DB_PATH


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Return structured error responses for HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "path": str(request.url.path),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch-all handler for unexpected errors."""
    logger.error(
        "Unhandled exception",
        extra={
            "endpoint": str(request.url.path),
            "error": str(exc),
        },
        exc_info=True,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "status_code": 500,
            "path": str(request.url.path),
        },
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/events/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest detection events",
    description="Accepts a batch of up to 500 detection events. "
    "Events are validated, deduplicated by event_id, and stored "
    "idempotently via UPSERT.",
)
async def post_ingest_events(
    request: Request,
    db_path: Annotated[str, Depends(get_db_path)],
) -> IngestResponse:
    """
    Ingest a batch of detection events.

    Returns accepted/rejected counts along with per-event error details
    for any rejected events.
    """
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid JSON payload: {exc}",
        ) from exc

    if isinstance(payload, dict):
        raw_events = payload.get("events", [])
    elif isinstance(payload, list):
        raw_events = payload
    else:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Request body must be a JSON object with an 'events' list or a JSON array of events",
        )

    if not isinstance(raw_events, list):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="'events' must be a list",
        )

    if len(raw_events) > 500:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Event batch size exceeds maximum of 500 events",
        )

    validated_events: list[StoreEvent] = []
    seen_ids: set[str] = set()
    errors: list[dict[str, Any]] = []

    for index, item in enumerate(raw_events):
        try:
            event = StoreEvent.model_validate(item)
        except ValidationError as exc:
            event_id = item.get("event_id") if isinstance(item, dict) else None
            errors.append({"index": index, "event_id": event_id, "error": exc.errors()})
            continue

        if event.event_id in seen_ids:
            errors.append({"index": index, "event_id": event.event_id, "error": f"Duplicate event_id within batch: {event.event_id}"})
            continue

        seen_ids.add(event.event_id)
        validated_events.append(event)

    try:
        result = ingest_events(db_path, validated_events)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database unavailable", "message": str(exc)},
        ) from exc

    if errors:
        result = IngestResponse(
            accepted=result.accepted,
            rejected=result.rejected + len(errors),
            errors=[*result.errors, *errors],
        )

    if result.rejected > 0:
        return JSONResponse(status_code=status.HTTP_207_MULTI_STATUS, content=result.model_dump())

    return result


@app.post(
    "/pos/ingest",
    summary="Ingest POS transaction CSV",
    description="Upload a CSV file of POS transactions. "
    "Expected columns: store_id, transaction_id, timestamp, basket_value_inr.",
)
async def post_ingest_pos(
    db_path: Annotated[str, Depends(get_db_path)],
    file: UploadFile = File(..., description="CSV file with POS transactions"),
) -> dict:
    """
    Ingest POS transaction data from a CSV upload.

    Returns the number of transactions successfully inserted.
    """
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .csv files are accepted",
        )

    try:
        content = (await file.read()).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode CSV file: {exc}",
        ) from exc

    try:
        inserted = ingest_pos_transactions(db_path, content)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database unavailable", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return {"inserted": inserted, "filename": file.filename}


def _safe_video_extension(filename: str) -> str:
    """Return a validated video file extension or raise HTTP 400."""
    ext = Path(filename).suffix.lower()
    allowed = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv"}
    if ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported video format '{ext}'. "
                "Allowed: .mp4, .avi, .mov, .mkv, .wmv, .flv"
            ),
        )
    return ext


def _load_store_layout(store_id: str, camera_id: str):
    """Load configured store layout or build a minimal fallback layout."""
    from pipeline.config import StoreLayout

    if STORE_LAYOUT_PATH.is_file():
        return StoreLayout.from_file(STORE_LAYOUT_PATH)

    logger.warning(
        "Store layout file not found at %s. Using fallback layout with no zones.",
        STORE_LAYOUT_PATH,
    )
    return StoreLayout.from_dict(
        {
            "store_id": store_id,
            "fps": 15.0,
            "resolution": [1920, 1080],
            "cameras": {camera_id: []},
        }
    )


def _load_pipeline_config():
    """Load optional pipeline config overrides if present."""
    from pipeline.config import PipelineConfig

    if PIPELINE_CONFIG_PATH.is_file():
        return PipelineConfig.from_file(PIPELINE_CONFIG_PATH)
    return PipelineConfig()


def _infer_camera_id(filename: str, fallback_camera_id: str) -> str:
    """Infer a camera identifier from the uploaded filename when possible."""
    name = filename.lower()
    if "entry" in name:
        return "CAM_ENTRY_01"
    if "billing" in name:
        return "CAM_BILLING_01"
    if "floor" in name or "main" in name:
        return "CAM_FLOOR_01"
    return fallback_camera_id


def _build_analysis_report_csv(
    analysis_id: str,
    store_id: str,
    camera_id: str,
    source_filename: str,
    result: dict[str, Any],
    metrics: StoreMetrics,
    funnel: FunnelResponse,
    heatmap: HeatmapResponse,
    anomalies: AnomaliesResponse,
) -> str:
    """Build a CSV analysis report for an uploaded video."""
    out = StringIO()
    out.write("section,key,value\n")

    # Analysis summary
    out.write(f"summary,analysis_id,{analysis_id}\n")
    out.write(f"summary,generated_at,{datetime.now(timezone.utc).isoformat()}\n")
    out.write(f"summary,source_filename,{source_filename}\n")
    out.write(f"summary,store_id,{store_id}\n")
    out.write(f"summary,camera_id,{camera_id}\n")
    out.write(f"summary,events_detected,{result.get('events_detected', 0)}\n")
    out.write(f"summary,events_valid,{result.get('events_valid', 0)}\n")
    out.write(f"summary,events_ingested,{result.get('events_ingested', 0)}\n")
    out.write(f"summary,events_rejected,{result.get('events_rejected', 0)}\n")

    # Key metrics
    out.write(f"metrics,unique_visitors,{metrics.unique_visitors}\n")
    out.write(f"metrics,conversion_rate,{metrics.conversion_rate}\n")
    out.write(f"metrics,current_queue_depth,{metrics.current_queue_depth}\n")
    out.write(f"metrics,abandonment_rate,{metrics.abandonment_rate}\n")
    out.write(f"metrics,total_revenue,{metrics.total_revenue}\n")

    # Funnel stages
    for stage in funnel.stages:
        safe_stage = stage.stage.replace(",", " ")
        out.write(f"funnel,{safe_stage}_visitors,{stage.visitors}\n")
        out.write(f"funnel,{safe_stage}_dropoff_pct,{stage.dropoff_pct}\n")

    # Heatmap summary
    out.write(f"heatmap,zones_count,{len(heatmap.zones)}\n")
    for z in heatmap.zones:
        zone_name = z.zone_id.replace(",", " ")
        out.write(f"heatmap,{zone_name}_visit_count,{z.visit_count}\n")
        out.write(f"heatmap,{zone_name}_avg_dwell_ms,{z.avg_dwell_ms}\n")
        out.write(f"heatmap,{zone_name}_intensity,{z.intensity}\n")

    # Anomaly summary
    out.write(f"anomalies,count,{len(anomalies.anomalies)}\n")
    for idx, anomaly in enumerate(anomalies.anomalies, start=1):
        name = anomaly.anomaly_type.replace(",", " ")
        desc = anomaly.description.replace(",", " ").replace("\n", " ")
        out.write(f"anomalies,item_{idx}_type,{name}\n")
        out.write(f"anomalies,item_{idx}_severity,{anomaly.severity}\n")
        out.write(f"anomalies,item_{idx}_description,{desc}\n")

    return out.getvalue()


@app.post(
    "/videos/analyze",
    summary="Upload and analyze a CCTV clip",
    description="Uploads a CCTV video clip, runs the detection pipeline, and ingests "
    "the emitted events into the analytics database.",
)
async def post_video_analyze(
    db_path: Annotated[str, Depends(get_db_path)],
    store_id: str = Form(..., description="Store identifier, e.g. STORE_BLR_002"),
    camera_id: str = Form("CAM_UPLOAD_01", description="Camera identifier"),
    file: UploadFile = File(..., description="CCTV clip (.mp4/.avi/.mov/.mkv/.wmv/.flv)"),
) -> dict[str, Any]:
    """Process an uploaded video and ingest detected events."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file name was provided",
        )

    ext = _safe_video_extension(file.filename)

    now = datetime.now(timezone.utc)
    ts_for_name = now.strftime("%Y-%m-%dT%H-%M-%S")
    upload_name = f"{store_id}__{camera_id}__{ts_for_name}{ext}"
    output_name = f"{store_id}__{camera_id}__{ts_for_name}_events.jsonl"

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    PIPELINE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    upload_path = UPLOADS_DIR / upload_name
    output_path = PIPELINE_OUTPUT_DIR / output_name

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    upload_path.write_bytes(file_bytes)

    try:
        from pipeline.detect import process_clip
        from fastapi.concurrency import run_in_threadpool

        layout = _load_store_layout(store_id, camera_id)
        cfg = _load_pipeline_config()
        raw_events = await run_in_threadpool(
            process_clip,
            video_path=upload_path,
            store_layout=layout,
            output_path=output_path,
            cfg=cfg,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Video analysis dependencies are missing: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Video analysis failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Video analysis failed: {exc}",
        ) from exc

    events: list[StoreEvent] = []
    validation_errors: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_events):
        try:
            events.append(StoreEvent.model_validate(raw))
        except ValidationError as exc:
            validation_errors.append(
                {
                    "index": idx,
                    "event_id": raw.get("event_id") if isinstance(raw, dict) else None,
                    "error": str(exc),
                }
            )

    ingest_result = ingest_events(db_path, events)

    response_payload = {
        "status": "completed",
        "filename": file.filename,
        "stored_as": str(upload_path),
        "store_id": store_id,
        "camera_id": camera_id,
        "events_detected": len(raw_events),
        "events_valid": len(events),
        "events_ingested": ingest_result.accepted,
        "events_rejected": ingest_result.rejected,
        "validation_errors": validation_errors,
        "ingest_errors": ingest_result.errors,
        "output_file": str(output_path),
    }

    # Build and persist an analysis report for download.
    metrics = compute_store_metrics(db_path, store_id)
    funnel = compute_funnel(db_path, store_id)
    heatmap = _compute_heatmap(db_path, store_id)
    anomalies = detect_anomalies(db_path, store_id)

    analysis_id = uuid4().hex
    report_csv = _build_analysis_report_csv(
        analysis_id=analysis_id,
        store_id=store_id,
        camera_id=camera_id,
        source_filename=file.filename,
        result=response_payload,
        metrics=metrics,
        funnel=funnel,
        heatmap=heatmap,
        anomalies=anomalies,
    )
    report_filename = f"analysis_report_{analysis_id}.csv"
    report_path = REPORTS_DIR / report_filename
    report_path.write_text(report_csv, encoding="utf-8")
    ANALYSIS_REPORTS[analysis_id] = report_path

    response_payload["analysis_id"] = analysis_id
    response_payload["report_download_url"] = f"/reports/{analysis_id}"

    return response_payload


@app.post(
    "/videos/analyze-batch",
    summary="Upload and analyze multiple CCTV clips",
    description="Uploads multiple CCTV video clips for the same store, runs the detection pipeline on each one, and returns a combined analysis.",
)
async def post_video_analyze_batch(
    db_path: Annotated[str, Depends(get_db_path)],
    store_id: str = Form(..., description="Store identifier, e.g. STORE_BLR_002"),
    camera_id: str = Form("CAM_UPLOAD_01", description="Fallback camera identifier"),
    files: list[UploadFile] = File(..., description="One or more CCTV clips"),
) -> dict[str, Any]:
    """Process multiple uploaded videos and ingest the combined detected events."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one video file must be provided",
        )

    batch_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    batch_upload_dir = UPLOADS_DIR / f"{store_id}__{batch_stamp}"
    batch_output_dir = PIPELINE_OUTPUT_DIR / f"{store_id}__{batch_stamp}"
    batch_upload_dir.mkdir(parents=True, exist_ok=True)
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from pipeline.detect import process_clip

        layout = _load_store_layout(store_id, camera_id)
        cfg = _load_pipeline_config()
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Video analysis dependencies are missing: {exc}",
        ) from exc

    per_file_results: list[dict[str, Any]] = []
    all_raw_events: list[dict[str, Any]] = []
    all_valid_events: list[StoreEvent] = []
    all_validation_errors: list[dict[str, Any]] = []
    all_ingest_errors: list[dict[str, Any]] = []
    total_detected = 0
    total_valid = 0
    total_ingested = 0
    total_rejected = 0

    for index, file in enumerate(files, start=1):
        if not file.filename:
            per_file_results.append({
                "index": index,
                "filename": None,
                "status": "skipped",
                "error": "No file name was provided",
            })
            total_rejected += 1
            continue

        ext = _safe_video_extension(file.filename)
        clip_camera_id = _infer_camera_id(file.filename, camera_id)
        safe_name = Path(file.filename).name
        upload_path = batch_upload_dir / safe_name
        output_path = batch_output_dir / f"{Path(safe_name).stem}_events.jsonl"

        file_bytes = await file.read()
        if not file_bytes:
            per_file_results.append({
                "index": index,
                "filename": file.filename,
                "status": "skipped",
                "error": "Uploaded file is empty",
            })
            total_rejected += 1
            continue

        upload_path.write_bytes(file_bytes)

        try:
            from fastapi.concurrency import run_in_threadpool
            raw_events = await run_in_threadpool(
                process_clip,
                video_path=upload_path,
                store_layout=layout,
                output_path=output_path,
                cfg=cfg,
            )
        except ValueError as exc:
            per_file_results.append({
                "index": index,
                "filename": file.filename,
                "camera_id": clip_camera_id,
                "status": "failed",
                "error": str(exc),
            })
            total_rejected += 1
            continue
        except Exception as exc:
            logger.error("Batch video analysis failed for %s: %s", file.filename, exc, exc_info=True)
            per_file_results.append({
                "index": index,
                "filename": file.filename,
                "camera_id": clip_camera_id,
                "status": "failed",
                "error": f"Video analysis failed: {exc}",
            })
            total_rejected += 1
            continue

        events: list[StoreEvent] = []
        validation_errors: list[dict[str, Any]] = []
        for raw_index, raw in enumerate(raw_events):
            try:
                events.append(StoreEvent.model_validate(raw))
            except ValidationError as exc:
                validation_errors.append(
                    {
                        "index": raw_index,
                        "event_id": raw.get("event_id") if isinstance(raw, dict) else None,
                        "error": str(exc),
                    }
                )

        ingest_result = ingest_events(db_path, events)

        per_file_results.append(
            {
                "index": index,
                "filename": file.filename,
                "camera_id": clip_camera_id,
                "status": "completed",
                "events_detected": len(raw_events),
                "events_valid": len(events),
                "events_ingested": ingest_result.accepted,
                "events_rejected": ingest_result.rejected,
                "validation_errors": validation_errors,
                "ingest_errors": ingest_result.errors,
                "stored_as": str(upload_path),
                "output_file": str(output_path),
            }
        )

        all_raw_events.extend(raw_events)
        all_valid_events.extend(events)
        all_validation_errors.extend(validation_errors)
        all_ingest_errors.extend(ingest_result.errors)
        total_detected += len(raw_events)
        total_valid += len(events)
        total_ingested += ingest_result.accepted
        total_rejected += ingest_result.rejected + len(validation_errors)

    response_payload = {
        "status": "completed",
        "store_id": store_id,
        "camera_id": camera_id,
        "videos_processed": len([item for item in per_file_results if item.get("status") == "completed"]),
        "files": per_file_results,
        "events_detected": total_detected,
        "events_valid": total_valid,
        "events_ingested": total_ingested,
        "events_rejected": total_rejected,
        "validation_errors": all_validation_errors,
        "ingest_errors": all_ingest_errors,
        "output_file": str(batch_output_dir),
    }

    metrics = compute_store_metrics(db_path, store_id)
    funnel = compute_funnel(db_path, store_id)
    heatmap = _compute_heatmap(db_path, store_id)
    anomalies = detect_anomalies(db_path, store_id)

    analysis_id = uuid4().hex
    report_csv = _build_analysis_report_csv(
        analysis_id=analysis_id,
        store_id=store_id,
        camera_id=camera_id,
        source_filename="; ".join(file.filename or "unknown" for file in files),
        result=response_payload,
        metrics=metrics,
        funnel=funnel,
        heatmap=heatmap,
        anomalies=anomalies,
    )
    report_filename = f"analysis_report_{analysis_id}.csv"
    report_path = REPORTS_DIR / report_filename
    report_path.write_text(report_csv, encoding="utf-8")
    ANALYSIS_REPORTS[analysis_id] = report_path

    response_payload["analysis_id"] = analysis_id
    response_payload["report_download_url"] = f"/reports/{analysis_id}"
    return response_payload


@app.get(
    "/reports/{analysis_id}",
    summary="Download a video analysis report",
    description="Downloads a CSV report generated after calling POST /videos/analyze.",
)
async def download_analysis_report(analysis_id: str):
    """Download a generated CSV analysis report by analysis ID."""
    report_path = ANALYSIS_REPORTS.get(analysis_id)
    if report_path is None or not report_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis report not found",
        )

    return FileResponse(
        path=str(report_path),
        media_type="text/csv",
        filename=report_path.name,
    )


@app.get(
    "/stores/{store_id}/metrics",
    response_model=StoreMetrics,
    summary="Get store metrics",
    description="Return real-time aggregated metrics for a store including "
    "visitor counts, conversion rate, dwell times, queue depth, and revenue.",
)
async def get_store_metrics(
    store_id: str,
    db_path: Annotated[str, Depends(get_db_path)],
) -> StoreMetrics:
    """Retrieve real-time metrics for the specified store."""
    try:
        return compute_store_metrics(db_path, store_id)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database unavailable", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error(
            "Failed to compute metrics for store %s: %s", store_id, exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute metrics: {exc}",
        ) from exc


@app.get(
    "/stores/{store_id}/funnel",
    response_model=FunnelResponse,
    summary="Get conversion funnel",
    description="Return the session-based conversion funnel: "
    "Entered Store → Browsed Zone → Visited Billing → Purchased.",
)
async def get_store_funnel(
    store_id: str,
    db_path: Annotated[str, Depends(get_db_path)],
    start_time: Optional[str] = Query(
        None,
        description="ISO-8601 start of analysis window (default: start of today UTC)",
    ),
    end_time: Optional[str] = Query(
        None,
        description="ISO-8601 end of analysis window (default: end of today UTC)",
    ),
) -> FunnelResponse:
    """Retrieve the conversion funnel for the specified store."""
    try:
        return compute_funnel(db_path, store_id, start_time, end_time)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database unavailable", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error(
            "Failed to compute funnel for store %s: %s", store_id, exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute funnel: {exc}",
        ) from exc


@app.get(
    "/stores/{store_id}/heatmap",
    response_model=HeatmapResponse,
    summary="Get zone heatmap",
    description="Return per-zone visit frequency, average dwell time, "
    "and normalised intensity (0-100). Includes a data_confidence flag "
    "if a zone has fewer than 20 visitor sessions.",
)
async def get_store_heatmap(
    store_id: str,
    db_path: Annotated[str, Depends(get_db_path)],
) -> HeatmapResponse:
    """
    Retrieve zone heatmap data for the specified store.

    Intensity is normalised to 0-100 across all zones. Zones with fewer
    than 20 sessions are flagged with ``data_confidence: False``.
    """
    try:
        return _compute_heatmap(db_path, store_id)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database unavailable", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error(
            "Failed to compute heatmap for store %s: %s", store_id, exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute heatmap: {exc}",
        ) from exc


def _compute_heatmap(db_path: str, store_id: str) -> HeatmapResponse:
    """
    Compute zone heatmap data.

    For each zone, aggregates visit count, average dwell time, and
    normalised intensity.  Flags low-confidence zones (fewer than 20
    sessions).
    """
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    end_of_day = now.replace(hour=23, minute=59, second=59, microsecond=999999).isoformat()

    MIN_SESSIONS_FOR_CONFIDENCE = 20

    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                zone_id,
                COUNT(DISTINCT visitor_id) AS visit_count,
                AVG(dwell_ms) AS avg_dwell_ms
            FROM events
            WHERE store_id = ?
              AND is_staff = 0
              AND event_type = 'ZONE_ENTER'
              AND zone_id IS NOT NULL
              AND timestamp >= ? AND timestamp <= ?
            GROUP BY zone_id
            ORDER BY visit_count DESC
            """,
            (store_id, start_of_day, end_of_day),
        ).fetchall()

    if not rows:
        return HeatmapResponse(store_id=store_id, zones=[])

    max_visits = max(r["visit_count"] for r in rows) or 1

    zones: list[HeatmapZone] = []
    for row in rows:
        zid = row["zone_id"]
        visit_count = row["visit_count"]
        avg_dwell = row["avg_dwell_ms"] or 0

        # Normalise intensity to 0-100
        intensity = round((visit_count / max_visits) * 100, 2)

        # Data confidence: True if enough sessions
        data_confidence = visit_count >= MIN_SESSIONS_FOR_CONFIDENCE

        zones.append(
            HeatmapZone(
                zone_id=zid,
                visit_count=visit_count,
                avg_dwell_ms=int(avg_dwell),
                intensity=intensity,
                data_confidence=data_confidence,
            )
        )

    return HeatmapResponse(store_id=store_id, zones=zones)


@app.get(
    "/stores/{store_id}/anomalies",
    response_model=AnomaliesResponse,
    summary="Get detected anomalies",
    description="Run anomaly detectors for a store and return any findings. "
    "Checks for queue spikes, conversion drops, dead zones, staff shortage, "
    "and unusual dwell times.",
)
async def get_store_anomalies(
    store_id: str,
    db_path: Annotated[str, Depends(get_db_path)],
) -> AnomaliesResponse:
    """Detect and return anomalies for the specified store."""
    try:
        return detect_anomalies(db_path, store_id)
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "Database unavailable", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.error(
            "Failed to detect anomalies for store %s: %s", store_id, exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to detect anomalies: {exc}",
        ) from exc


@app.get(
    "/health",
    summary="Service health check",
    description="Return overall service status, uptime, and per-store "
    "last-event timestamps. Stores with no events in >10 minutes are "
    "flagged as STALE_FEED.",
)
async def get_health_endpoint(
    db_path: Annotated[str, Depends(get_db_path)],
):
    """Return the service health status."""
    try:
        return get_health(db_path, APP_START_TIME)
    except Exception as exc:
        logger.error("Health check failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Health check failed: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Static file serving (webapp)
# ---------------------------------------------------------------------------

# Mount static files AFTER all API routes so they don't override endpoints.
# The html=True flag enables automatic fallback to index.html for SPA-like navigation.
_WEBAPP_DIR = Path(__file__).resolve().parent.parent / "webapp"
if _WEBAPP_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEBAPP_DIR), html=True), name="webapp")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    setup_logging(log_level=LOG_LEVEL, log_file=LOG_FILE)
    init_db(DB_PATH)
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
