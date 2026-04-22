"""
Main detection script for the store intelligence pipeline.

Orchestrates YOLOv8 person detection, ByteTrack multi-object tracking,
staff / customer classification, and structured event emission.  Designed
to process 1080p @ 15 fps CCTV clips (≈20 min each) from three camera
angles: Entry, Main Floor, and Billing.

Usage
-----
As a library::

    from pipeline.detect import process_clip, process_all_clips
    events = process_clip("clip.mp4", store_layout, "output.jsonl")

From the command line::

    python -m pipeline.detect --video clip.mp4 --layout store_layout.json --output out.jsonl
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.config import (
    EventConfig,
    PipelineConfig,
    ProcessingConfig,
    StaffDetectionConfig,
    StoreLayout,
    TrackingConfig,
)
from pipeline.emit import EventEmitter
from pipeline.tracker import StoreTracker
from pipeline.utils import (
    VideoReader,
    box_aspect_ratio,
    box_centroid,
    compute_colour_histogram,
    extract_torso_crop,
    format_timestamp_iso,
    frame_to_timestamp,
    parse_clip_filename,
    setup_logging,
)

logger = logging.getLogger(__name__)

SAVE_ANNOTATED = True  # Set to True to generate annotated videos


# ---------------------------------------------------------------------------
# Staff classification heuristic
# ---------------------------------------------------------------------------

def classify_staff(
    frame: np.ndarray,
    box: np.ndarray,
    confidence: float,
    cfg: StaffDetectionConfig,
) -> tuple[bool, float]:
    """Determine whether a detected person is a staff member.

    Uses a weighted combination of:
    1. **Colour histogram** of the torso region – uniforms / aprons tend to
       have a dominant hue within a configured range.
    2. **Aspect ratio** of the bounding box – staff wearing aprons often
       present a slightly wider silhouette.

    Parameters
    ----------
    frame:
        BGR image (full frame).
    box:
        ``[x1, y1, x2, y2]`` bounding box in pixel coordinates.
    confidence:
        Detection confidence (used to modulate the final score).
    cfg:
        Staff detection configuration.

    Returns
    -------
    tuple[bool, float]
        ``(is_staff, combined_score)`` where *combined_score* ∈ [0, 1].
    """
    if not cfg.enabled:
        return False, 0.0

    # ---- Colour score ------------------------------------------------------
    torso = extract_torso_crop(frame, box, region=cfg.torso_region_ratio)
    hist = compute_colour_histogram(
        torso,
        bins=cfg.histogram_bins,
        hue_range=cfg.uniform_colour_hue_range,
        sat_min=cfg.uniform_colour_sat_min,
    )
    colour_score = hist["uniform_fraction"]

    # ---- Aspect-ratio score -------------------------------------------------
    ar = box_aspect_ratio(box)
    ar_lo, ar_hi = cfg.staff_aspect_ratio_range
    if ar_lo <= ar <= ar_hi:
        # Normalise within range: 1.0 at centre, 0.0 at edges
        mid = (ar_lo + ar_hi) / 2.0
        half = (ar_hi - ar_lo) / 2.0
        aspect_score = max(0.0, 1.0 - abs(ar - mid) / half)
    else:
        aspect_score = 0.0

    # ---- Combined score -----------------------------------------------------
    combined = (
        cfg.staff_score_weight_color * colour_score
        + cfg.staff_score_weight_aspect * aspect_score
    )

    # Modulate by detection confidence (low-confidence detections are less
    # reliable for classification)
    combined *= min(1.0, confidence * 1.5)

    return combined >= cfg.staff_confidence_threshold, round(combined, 4)


# ---------------------------------------------------------------------------
# Appearance feature extraction (lightweight, for cross-camera Re-ID)
# ---------------------------------------------------------------------------

def extract_appearance_vector(
    frame: np.ndarray,
    box: np.ndarray,
) -> np.ndarray:
    """Extract a compact appearance descriptor for a person crop.

    Uses a resized, colour-normalised crop flattened into a feature vector.
    This is deliberately lightweight – a full re-ID model can replace this
    later without changing the tracker interface.

    Returns a 1-D ``float32`` numpy array.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box.astype(int).tolist()
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return np.zeros(768, dtype=np.float32)

    crop = frame[y1:y2, x1:x2]
    crop = cv2.resize(crop, (16, 16))
    # Convert to float and normalise
    crop_f = crop.astype(np.float32) / 255.0
    # Simple colour histogram concatenation
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    descriptor = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = np.linalg.norm(descriptor)
    if norm > 0:
        descriptor /= norm
    return descriptor


# ---------------------------------------------------------------------------
# Single-frame processing
# ---------------------------------------------------------------------------

def process_single_frame(
    frame: np.ndarray,
    model: Any,
    tracker: StoreTracker,
    emitter: EventEmitter,
    frame_number: int,
    timestamp: datetime,
    camera_id: str,
    store_id: str,
    cfg: PipelineConfig,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Run detection + tracking + classification on a single frame.

    Returns a tuple of (events, annotated_frame).
    """
    img_h, img_w = frame.shape[:2]
    all_events: list[dict[str, Any]] = []
    annotated_frame = frame

    # -- YOLOv8 inference with ByteTrack -------------------------------------
    results = model.track(
        source=frame,
        persist=True,
        tracker=cfg.tracking.tracker_type,
        conf=cfg.model.det_confidence,
        iou=cfg.model.iou_threshold,
        classes=list(cfg.model.classes_of_interest),
        imgsz=cfg.model.imgsz,
        device=cfg.model.device,
        half=cfg.model.half,
        max_det=cfg.model.max_det,
        verbose=False,
    )

    active_track_ids: set[int] = set()

    if results and results[0].boxes is not None:
        if SAVE_ANNOTATED:
            annotated_frame = results[0].plot()
        
        boxes = results[0].boxes

        if boxes.id is not None:
            for i in range(len(boxes)):
                # Skip non-person classes
                cls_id = int(boxes.cls[i])
                if cls_id not in cfg.model.classes_of_interest:
                    continue

                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i])
                track_id = int(boxes.id[i])

                bbox = np.array([x1, y1, x2, y2], dtype=np.float32)

                active_track_ids.add(track_id)

                # Staff classification
                is_staff, staff_score = classify_staff(
                    frame, bbox, conf, cfg.staff,
                )

                # Appearance vector
                app_vec = extract_appearance_vector(frame, bbox)

                # Update tracker
                events = tracker.update_track(
                    track_id=track_id,
                    box=bbox,
                    confidence=conf,
                    frame_number=frame_number,
                    timestamp=timestamp,
                    camera_id=camera_id,
                    is_staff=is_staff,
                    staff_score=staff_score,
                    appearance_vector=app_vec,
                )
                all_events.extend(events)

    # Handle missing tracks (people who left the frame)
    lost_events = tracker.mark_missing(active_track_ids, timestamp, camera_id)
    all_events.extend(lost_events)

    # Emit all events
    for ev in all_events:
        emitter.emit_from_dict({
            **ev,
            "store_id": store_id,
        })

    return all_events, annotated_frame


# ---------------------------------------------------------------------------
# Clip processing
# ---------------------------------------------------------------------------

def process_clip(
    video_path: str | Path,
    store_layout: StoreLayout,
    output_path: str | Path,
    cfg: PipelineConfig | None = None,
) -> list[dict[str, Any]]:
    """Process a single CCTV video clip end-to-end.

    Parameters
    ----------
    video_path:
        Path to the video file (.mp4, .avi, etc.).
    store_layout:
        Deserialised store layout (zone definitions, camera mapping).
    output_path:
        Destination JSONL file for emitted events.
    cfg:
        Pipeline configuration.  Uses defaults when ``None``.

    Returns
    -------
    list[dict]
        All events emitted during processing.
    """
    video_path = Path(video_path)
    cfg = cfg or PipelineConfig()
    output_path = Path(output_path)

    # --- Parse metadata from filename ---------------------------------------
    clip_info = parse_clip_filename(video_path.name)
    store_id = clip_info.get("store_id") or store_layout.store_id
    camera_id = clip_info.get("camera_id") or "CAM_UNKNOWN"
    base_time_str = clip_info.get("timestamp_str")

    if base_time_str:
        try:
            base_time = datetime.fromisoformat(base_time_str.replace("Z", "+00:00"))
        except ValueError:
            logger.warning("Could not parse base timestamp '%s', using current time", base_time_str)
            base_time = datetime.now(timezone.utc)
    else:
        base_time = datetime.now(timezone.utc)

    logger.info(
        "Processing clip: %s  store=%s  camera=%s  base_time=%s",
        video_path.name, store_id, camera_id, base_time.isoformat(),
    )

    # --- Validate clip duration ---------------------------------------------
    with VideoReader(video_path) as reader:
        if reader.duration_s > cfg.processing.max_clip_duration_s:
            raise ValueError(
                f"Clip duration ({reader.duration_s:.0f}s) exceeds maximum "
                f"({cfg.processing.max_clip_duration_s:.0f}s): {video_path}"
            )

        fps = reader.fps
        total_frames = reader.total_frames

    # --- Initialise model ---------------------------------------------------
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "ultralytics is required for YOLOv8 inference.  "
            "Install it with:  pip install ultralytics"
        ) from exc

    model = YOLO(cfg.model.model_path)
    model.fuse()
    logger.info("Model loaded: %s", cfg.model.model_path)

    # --- Initialise tracker and emitter -------------------------------------
    tracker = StoreTracker(
        store_layout=store_layout,
        tracking_cfg=cfg.tracking,
        event_cfg=cfg.events,
    )
    
    video_writer = None
    if SAVE_ANNOTATED:
        annotated_path = output_path.with_name(f"{video_path.stem}_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(str(annotated_path), fourcc, fps, (reader.width, reader.height))
        logger.info("Saving annotated video to %s", annotated_path)
    emitter = EventEmitter(
        store_id=store_id,
        low_confidence_threshold=cfg.events.low_confidence_flag_threshold,
        http_endpoint=cfg.processing.http_endpoint,
        http_batch_size=cfg.processing.http_batch_size,
        http_timeout_s=cfg.processing.http_timeout_s,
    )

    # --- Process frames -----------------------------------------------------
    all_events: list[dict[str, Any]] = []
    frame_skip = 1
    if cfg.processing.target_fps is not None and cfg.processing.target_fps < fps:
        frame_skip = max(1, int(fps / cfg.processing.target_fps))

    processed = 0
    t_start = time.perf_counter()

    with VideoReader(video_path) as reader:
        for frame_number, frame in reader:
            if frame_number % frame_skip != 0:
                continue

            timestamp = frame_to_timestamp(frame_number, fps, base_time)

            events, annotated_frame = process_single_frame(
                frame=frame,
                model=model,
                tracker=tracker,
                emitter=emitter,
                frame_number=frame_number,
                timestamp=timestamp,
                camera_id=camera_id,
                store_id=store_id,
                cfg=cfg,
            )
            all_events.extend(events)
            processed += 1

            if video_writer is not None:
                video_writer.write(annotated_frame)

            # Periodic flush
            emitter.flush_periodic(output_path, max_events=cfg.processing.output_format == "jsonl" and 100 or 1000)

            # Progress logging every 500 frames
            if processed % 500 == 0:
                elapsed = time.perf_counter() - t_start
                fps_proc = processed / max(0.001, elapsed)
                logger.info(
                    "  Frame %d/%d  (%.1f fps)  events=%d",
                    frame_number, total_frames, fps_proc, len(all_events),
                )

            # Periodic expiry of old exited tracks
            if processed % 300 == 0:
                tracker.expire_old_exits()

    # --- Final flush of tracks ----------------------------------------------
    if processed > 0:
        # Pass an empty set of active tracks to force all remaining tracks to be marked missing
        # We need a timestamp slightly after the last frame
        final_timestamp = timestamp + __import__("datetime").timedelta(seconds=1)
        final_lost_events = tracker.mark_missing(set(), final_timestamp, camera_id)
        all_events.extend(final_lost_events)
        for ev in final_lost_events:
            emitter.emit_from_dict({**ev, "store_id": store_id})

    # --- Final flush to disk ------------------------------------------------
    n_flushed = emitter.close(output_path)
    elapsed = time.perf_counter() - t_start

    if video_writer is not None:
        video_writer.release()

    logger.info(
        "Clip complete: %s  |  frames=%d  events=%d  flushed=%d  time=%.1fs",
        video_path.name, processed, len(all_events), n_flushed, elapsed,
    )

    return all_events


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def process_all_clips(
    clips_dir: str | Path,
    layout_path: str | Path,
    output_dir: str | Path,
    cfg: PipelineConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Process every video clip found in *clips_dir*.

    Parameters
    ----------
    clips_dir:
        Directory containing video files (.mp4, .avi, .mkv).
    layout_path:
        Path to ``store_layout.json``.
    output_dir:
        Directory where per-clip JSONL event files are written.
    cfg:
        Optional pipeline configuration overrides.

    Returns
    -------
    dict
        Mapping of ``clip_filename → list_of_events``.
    """
    clips_dir = Path(clips_dir)
    layout_path = Path(layout_path)
    output_dir = Path(output_dir)
    cfg = cfg or PipelineConfig()

    store_layout = StoreLayout.from_file(layout_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    extensions = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv"}
    clip_files = sorted(
        p for p in clips_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )

    # Filter out storage room (cam4) as it skews customer metrics
    filtered_clips = []
    for p in clip_files:
        name_lower = p.name.lower()
        if "cam4" in name_lower or "cam 4" in name_lower or "cam_4" in name_lower:
            logger.info("Skipping storage room camera: %s", p.name)
        else:
            filtered_clips.append(p)
    clip_files = filtered_clips


    if not clip_files:
        logger.warning("No video clips found in %s", clips_dir)
        return {}

    logger.info("Found %d clips in %s", len(clip_files), clips_dir)

    results: dict[str, list[dict[str, Any]]] = {}

    for clip_path in clip_files:
        out_path = output_dir / f"{clip_path.stem}_events.jsonl"
        try:
            events = process_clip(
                video_path=clip_path,
                store_layout=store_layout,
                output_path=out_path,
                cfg=cfg,
            )
            results[clip_path.name] = events
        except Exception:
            logger.exception("Failed to process clip: %s", clip_path.name)
            results[clip_path.name] = []

    # Summary
    total_events = sum(len(v) for v in results.values())
    successful = sum(1 for v in results.values() if v)
    logger.info(
        "Batch complete: %d/%d clips processed, %d total events",
        successful, len(clip_files), total_events,
    )
    return results


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Store Intelligence Detection Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- single clip ---------------------------------------------------------
    p_clip = sub.add_parser("clip", help="Process a single video clip")
    p_clip.add_argument("--video", required=True, help="Path to video clip")
    p_clip.add_argument("--layout", required=True, help="Path to store_layout.json")
    p_clip.add_argument("--output", required=True, help="Output JSONL path")
    p_clip.add_argument("--config", default=None, help="Pipeline config overrides (JSON)")
    p_clip.add_argument("--log-level", default="INFO", help="Logging level")
    p_clip.add_argument("--log-file", default=None, help="Optional log file")

    # -- batch ----------------------------------------------------------------
    p_batch = sub.add_parser("batch", help="Process all clips in a directory")
    p_batch.add_argument("--clips-dir", required=True, help="Directory with video clips")
    p_batch.add_argument("--layout", required=True, help="Path to store_layout.json")
    p_batch.add_argument("--output-dir", required=True, help="Output directory for JSONL files")
    p_batch.add_argument("--config", default=None, help="Pipeline config overrides (JSON)")
    p_batch.add_argument("--log-level", default="INFO", help="Logging level")
    p_batch.add_argument("--log-file", default=None, help="Optional log file")

    return parser


def main() -> None:
    """CLI entry point."""
    parser = _build_argparser()
    args = parser.parse_args()

    setup_logging(
        level=args.log_level,
        log_file=args.log_file,
    )

    cfg = PipelineConfig.from_file(args.config) if args.config else PipelineConfig()

    if args.command == "clip":
        process_clip(
            video_path=args.video,
            store_layout=StoreLayout.from_file(args.layout),
            output_path=args.output,
            cfg=cfg,
        )
    elif args.command == "batch":
        process_all_clips(
            clips_dir=args.clips_dir,
            layout_path=args.layout,
            output_dir=args.output_dir,
            cfg=cfg,
        )


if __name__ == "__main__":
    main()
