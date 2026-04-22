"""
Pipeline configuration.

Centralises every tuneable parameter for the detection pipeline so that
operators can adjust thresholds without touching model or tracking code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    """YOLOv8 model settings."""

    model_path: str = "yolov8n.pt"
    """Pre-trained or fine-tuned YOLOv8 weights (nano by default)."""

    device: str = "cpu"
    """Torch device (default CPU for broad compatibility)."""

    imgsz: int = 1280
    """Inference resolution (pixels on longest side)."""

    det_confidence: float = 0.35
    """Minimum detection confidence to keep a bounding box."""

    iou_threshold: float = 0.45
    """NMS IoU threshold for detection deduplication."""

    classes_of_interest: tuple[int, ...] = (0,)
    """COCO class IDs to keep.  ``0`` = person."""

    half: bool = False
    """Use FP16 half-precision inference when running on CUDA."""

    max_det: int = 300
    """Maximum detections per frame (prevents memory blow-up in crowds)."""


# ---------------------------------------------------------------------------
# Camera / zone configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CameraZone:
    """Mapping of a camera to a store zone."""

    camera_id: str
    zone_id: str
    polygon: list[tuple[float, float]]  # normalised [0-1] coordinates


@dataclass(frozen=True)
class StoreLayout:
    """Deserialised store_layout.json."""

    store_id: str
    fps: float
    resolution: tuple[int, int]
    cameras: dict[str, list[CameraZone]]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoreLayout:
        """Construct from a raw JSON dictionary."""
        cameras: dict[str, list[CameraZone]] = {}
        for cam_id, zones in data.get("cameras", {}).items():
            camera_zones: list[CameraZone] = []
            for z in zones:
                camera_zones.append(
                    CameraZone(
                        camera_id=cam_id,
                        zone_id=z["zone_id"],
                        polygon=[tuple(pt) for pt in z["polygon"]],
                    )
                )
            cameras[cam_id] = camera_zones
        res = data.get("resolution", [1920, 1080])
        return cls(
            store_id=data.get("store_id", "UNKNOWN"),
            fps=data.get("fps", 15.0),
            resolution=(int(res[0]), int(res[1])),
            cameras=cameras,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> StoreLayout:
        """Load and deserialise from a JSON file."""
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


# ---------------------------------------------------------------------------
# Staff detection parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StaffDetectionConfig:
    """Heuristic staff-classification settings."""

    enabled: bool = True
    """Toggle staff classification on/off."""

    torso_region_ratio: tuple[float, float, float, float] = (0.25, 0.10, 0.75, 0.50)
    """
    Normalised crop region (x1, y1, x2, y2) used to extract the torso from
    a person bounding box for colour-histogram analysis.
    """

    histogram_bins: int = 32
    """Number of bins per HSV channel when computing the colour histogram."""

    uniform_colour_hue_range: tuple[float, float] | None = (80.0, 160.0)
    """
    Hue range (degrees) that qualifies as a ``uniform colour``.  If *None*
    the hue filter is disabled and the histogram is purely saturation/value
    based.
    """

    uniform_colour_sat_min: float = 0.30
    """Minimum saturation for a pixel to count towards the uniform-colour score."""

    uniform_colour_threshold: float = 0.25
    """
    Fraction of torso pixels that must fall within the uniform hue/sat range
    for the person to be flagged as staff.
    """

    staff_aspect_ratio_range: tuple[float, float] = (0.30, 0.55)
    """
    Acceptable height-to-width ratio range for staff members.  People
    wearing aprons / uniforms tend to have slightly wider silhouettes.
    """

    staff_score_weight_color: float = 0.70
    """Weight assigned to colour histogram score in final staff decision."""

    staff_score_weight_aspect: float = 0.30
    """Weight assigned to aspect-ratio score in final staff decision."""

    staff_confidence_threshold: float = 0.60
    """Minimum combined score to classify as staff."""


# ---------------------------------------------------------------------------
# Tracking parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackingConfig:
    """ByteTrack / tracker settings."""

    tracker_type: str = "bytetrack.yaml"
    """YOLOv8 tracker config file (ByteTrack by default)."""

    track_high_thresh: float = 0.50
    """High-confidence threshold for track association."""

    track_low_thresh: float = 0.10
    """Low-confidence threshold – boxes below this are dropped entirely."""

    track_buffer: int = 30
    """Number of frames to keep a lost track alive."""

    match_thresh: float = 0.80
    """IoU threshold for track-to-detection matching."""

    reentry_time_window_s: float = 600.0
    """
    If a track ID reappears within this many seconds after an EXIT event,
    the event is classified as REENTRY instead of a new ENTRY.
    """

    cross_camera_match_window_s: float = 30.0
    """
    Time window for cross-camera deduplication.  Two appearances within this
    window on different cameras are considered the same person.
    """

    cross_camera_appearance_thresh: float = 0.70
    """
    Cosine-similarity threshold for appearance-feature matching across
    cameras.
    """


# ---------------------------------------------------------------------------
# Event / dwell / queue parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EventConfig:
    """Event emission settings."""

    dwell_time_threshold_s: float = 30.0
    """Minimum continuous presence in a zone before a ZONE_DWELL is emitted."""

    dwell_emit_interval_s: float = 30.0
    """Emit a ZONE_DWELL event every *N* seconds of continuous stay."""

    queue_zone_id: str = "BILLING"
    """Zone ID used for billing-queue tracking."""

    queue_join_delay_s: float = 10.0
    """
    A person must be in the billing zone for at least this long before a
    BILLING_QUEUE_JOIN event is emitted.
    """

    queue_abandon_distance_px: int = 150
    """
    If a queued person moves more than this many pixels away from the queue
    centroid, they are considered to have abandoned the queue.
    """

    low_confidence_flag_threshold: float = 0.30
    """
    Events with confidence below this value are still emitted but flagged
    with ``is_low_confidence: true`` in metadata.
    """


# ---------------------------------------------------------------------------
# Processing parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcessingConfig:
    """General video-processing knobs."""

    target_fps: float | None = None
    """
    Down-sample the video to this FPS.  ``None`` keeps the original rate.
    """

    batch_size: int = 1
    """Number of frames processed per model forward pass."""

    skip_empty_frames: bool = True
    """When true, frames with zero detections are still tracked (needed for
    reliable EXIT detection).  Set to *False* to skip them for speed."""

    max_clip_duration_s: float = 1500.0
    """Safety cap – refuse to process clips longer than this (default 25 min)."""

    output_format: str = "jsonl"
    """Event serialisation format – ``'jsonl'`` or ``'json'``."""

    http_endpoint: str | None = None
    """If set, stream events to ``POST <http_endpoint>/events/ingest`` in
    real-time alongside writing to disk."""

    http_batch_size: int = 50
    """Maximum events per HTTP POST request."""

    http_timeout_s: float = 5.0
    """Timeout for HTTP POST requests."""


# ---------------------------------------------------------------------------
# Top-level configuration container
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """Aggregates every sub-config into a single object."""

    model: ModelConfig = field(default_factory=ModelConfig)
    staff: StaffDetectionConfig = field(default_factory=StaffDetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    events: EventConfig = field(default_factory=EventConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)

    @classmethod
    def from_file(cls, path: str | Path) -> PipelineConfig:
        """Load configuration overrides from a JSON file.

        Missing keys fall back to dataclass defaults, so a partial config
        file is perfectly valid.
        """
        with open(path, encoding="utf-8") as fh:
            overrides: dict[str, Any] = json.load(fh)

        def _merge(dc_type: type, src: dict[str, Any]) -> Any:
            filtered = {k: v for k, v in src.items() if k in dc_type.__dataclass_fields__}
            return dc_type(**filtered)

        model = _merge(ModelConfig, overrides.get("model", {}))
        staff = _merge(StaffDetectionConfig, overrides.get("staff", {}))
        tracking = _merge(TrackingConfig, overrides.get("tracking", {}))
        events = _merge(EventConfig, overrides.get("events", {}))
        processing = _merge(ProcessingConfig, overrides.get("processing", {}))
        return cls(model=model, staff=staff, tracking=tracking, events=events, processing=processing)
