"""
Utility functions for the store intelligence pipeline.

Provides video I/O helpers, bounding-box utilities, zone polygon operations,
timestamp handling, colour-histogram extraction for staff detection, and
logging setup.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(name)-28s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int | str = logging.INFO,
    log_file: str | Path | None = None,
) -> None:
    """Configure the root pipeline logger.

    Parameters
    ----------
    level:
        Logging level (e.g. ``logging.DEBUG`` or ``"DEBUG"``).
    log_file:
        Optional file path.  When provided, logs are written both to *stdout*
        and the file.
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
    ]
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(log_file), encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        handlers=handlers,
        force=True,
    )
    logger.info("Logging initialised at level %s", logging.getLevelName(level))


# ---------------------------------------------------------------------------
# Video I/O
# ---------------------------------------------------------------------------

class VideoReader:
    """Context-manager wrapper around ``cv2.VideoCapture`` with metadata."""

    def __init__(self, video_path: str | Path) -> None:
        self._path = str(video_path)
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> VideoReader:
        self._cap = cv2.VideoCapture(self._path)
        if not self._cap.isOpened():
            raise IOError(f"Cannot open video: {self._path}")
        return self

    def __exit__(self, *_: Any) -> None:
        if self._cap is not None:
            self._cap.release()

    # -- properties ---------------------------------------------------------

    @property
    def fps(self) -> float:
        assert self._cap is not None
        return float(self._cap.get(cv2.CAP_PROP_FPS)) or 15.0

    @property
    def width(self) -> int:
        assert self._cap is not None
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        assert self._cap is not None
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def total_frames(self) -> int:
        assert self._cap is not None
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps

    # -- iteration ----------------------------------------------------------

    def read_frame(self) -> tuple[int, np.ndarray | None]:
        """Return ``(frame_number, frame_array)``.  *frame_number* is
        0-indexed.  Returns ``(-1, None)`` when the video ends."""
        assert self._cap is not None
        idx = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        ret, frame = self._cap.read()
        if not ret:
            return -1, None
        return idx, frame

    def __iter__(self) -> VideoReader:
        return self

    def __next__(self) -> tuple[int, np.ndarray]:
        idx, frame = self.read_frame()
        if frame is None:
            raise StopIteration
        return idx, frame


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------

def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute the Intersection-over-Union of two axis-aligned boxes.

    Both boxes must be in ``[x1, y1, x2, y2]`` format.

    Parameters
    ----------
    box_a, box_b:
        1-D arrays of length 4.

    Returns
    -------
    float
        IoU value in [0, 1].
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of boxes.

    Parameters
    ----------
    boxes_a:
        ``(N, 4)`` array.
    boxes_b:
        ``(M, 4)`` array.

    Returns
    -------
    np.ndarray
        ``(N, M)`` IoU matrix.
    """
    n = boxes_a.shape[0]
    m = boxes_b.shape[0]
    iou = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        for j in range(m):
            iou[i, j] = compute_iou(boxes_a[i], boxes_b[j])
    return iou


def box_centroid(box: np.ndarray) -> tuple[float, float]:
    """Return ``(cx, cy)`` for a ``[x1, y1, x2, y2]`` box."""
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def box_area(box: np.ndarray) -> float:
    """Area of an ``[x1, y1, x2, y2]`` box."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_aspect_ratio(box: np.ndarray) -> float:
    """Height / width ratio of an ``[x1, y1, x2, y2]`` box."""
    w = max(1.0, box[2] - box[0])
    h = max(1.0, box[3] - box[1])
    return h / w


def clip_box(
    box: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Clamp a box to lie within image boundaries."""
    return np.array([
        max(0.0, box[0]),
        max(0.0, box[1]),
        min(float(img_w), box[2]),
        min(float(img_h), box[3]),
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Zone polygon operations
# ---------------------------------------------------------------------------

def point_in_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> bool:
    """Ray-casting algorithm for point-in-polygon test.

    Parameters
    ----------
    point:
        ``(x, y)`` – can be in pixel or normalised coordinates as long as it
        matches the polygon's coordinate system.
    polygon:
        List of ``(x, y)`` vertices defining a closed polygon.

    Returns
    -------
    bool
    """
    x, y = point
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def polygon_centroid(polygon: list[tuple[float, float]]) -> tuple[float, float]:
    """Compute the centroid of a simple polygon."""
    n = len(polygon)
    cx = sum(p[0] for p in polygon) / n
    cy = sum(p[1] for p in polygon) / n
    return cx, cy


def normalise_point(
    point: tuple[float, float],
    img_w: int,
    img_h: int,
) -> tuple[float, float]:
    """Convert pixel coordinates to normalised [0, 1] range."""
    return point[0] / img_w, point[1] / img_h


def denormalise_point(
    point: tuple[float, float],
    img_w: int,
    img_h: int,
) -> tuple[float, float]:
    """Convert normalised [0, 1] coordinates to pixel space."""
    return point[0] * img_w, point[1] * img_h


# ---------------------------------------------------------------------------
# Timestamp handling
# ---------------------------------------------------------------------------

def frame_to_timestamp(
    frame_number: int,
    fps: float,
    base_time: datetime | None = None,
) -> datetime:
    """Convert a frame index to an absolute UTC timestamp.

    Parameters
    ----------
    frame_number:
        0-indexed frame position in the video.
    fps:
        Frames per second of the video.
    base_time:
        Wall-clock time corresponding to frame 0.  Defaults to the current
        UTC time minus the frame offset.

    Returns
    -------
    datetime
        The computed timestamp with ``tzinfo=UTC``.
    """
    offset_s = frame_number / max(1.0, fps)
    if base_time is None:
        base_time = datetime.now(timezone.utc)
    return base_time + __import__("datetime").timedelta(seconds=offset_s)


def format_timestamp_iso(dt: datetime) -> str:
    """Format a datetime as an ISO-8601 UTC string (``Z`` suffix)."""
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_clip_filename(filename: str) -> dict[str, str]:
    """Extract store_id, camera_id, and timestamp from a clip filename.

    Expected patterns::

        STORE_BLR_002__CAM_ENTRY_01__2026-03-03T14-00-00.mp4
        STORE_BLR_002_CAM_ENTRY_01_20260303_140000.mp4

    Parameters
    ----------
    filename:
        The clip filename (not the full path).

    Returns
    -------
    dict
        Keys: ``store_id``, ``camera_id``, ``timestamp_str``.
        Values are empty strings when a component cannot be parsed.
    """
    stem = Path(filename).stem

    # Try pattern: STORE_xxx__CAM_xxx__date-time
    # Store and camera IDs may contain underscores, so we use [A-Z0-9_]+
    # The double-underscore separator distinguishes the three components.
    m = re.match(
        r"(STORE_[A-Z0-9_]+)__(CAM_[A-Z0-9_]+)__(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})",
        stem,
    )
    if m:
        parts = m.group(3).split("T")
        date_part = parts[0]
        time_part = parts[1].replace("-", ":")
        ts_raw = f"{date_part}T{time_part}"
        return {
            "store_id": m.group(1),
            "camera_id": m.group(2),
            "timestamp_str": ts_raw,
        }

    # Try pattern: STORE_xxx_CAM_xxx_date_time
    # Use non-greedy quantifiers so STORE_xxx stops before _CAM_xxx.
    m = re.match(
        r"(STORE_.+?)_(CAM_.+?)_(\d{8})_(\d{6})",
        stem,
    )
    if m:
        date_part = m.group(3)
        time_part = m.group(4)
        ts_raw = (
            f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"
            f"T{time_part[:2]}:{time_part[2:4]}:{time_part[4:6]}"
        )
        return {
            "store_id": m.group(1),
            "camera_id": m.group(2),
            "timestamp_str": ts_raw,
        }

    # Try simple camera naming: CAM 1.mp4, CAM_1.mp4, Camera 1.mp4
    m = re.match(r"(?:CAM|Camera)[ _-]*(\d+)", stem, re.IGNORECASE)
    if m:
        camera_num = m.group(1)
        return {
            "store_id": "",
            "camera_id": f"CAM_{camera_num}",
            "timestamp_str": "",
        }

    logger.warning("Could not parse clip filename: %s", filename)
    return {"store_id": "", "camera_id": "", "timestamp_str": ""}


# ---------------------------------------------------------------------------
# Colour histogram extraction (for staff detection heuristic)
# ---------------------------------------------------------------------------

def extract_torso_crop(
    frame: np.ndarray,
    box: np.ndarray,
    region: tuple[float, float, float, float] = (0.25, 0.10, 0.75, 0.50),
) -> np.ndarray:
    """Extract the torso region from a person bounding box.

    Parameters
    ----------
    frame:
        BGR image.
    box:
        ``[x1, y1, x2, y2]`` in pixel coordinates.
    region:
        Normalised ``(x1, y1, x2, y2)`` crop within the bounding box.

    Returns
    -------
    np.ndarray
        Cropped torso region (may be empty if the box is degenerate).
    """
    h, w = frame.shape[:2]
    bx1, by1, bx2, by2 = box.astype(int)
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)

    rx1 = int(bx1 + region[0] * bw)
    ry1 = int(by1 + region[1] * bh)
    rx2 = int(bx1 + region[2] * bw)
    ry2 = int(by1 + region[3] * bh)

    rx1, ry1 = max(0, rx1), max(0, ry1)
    rx2, ry2 = min(w, rx2), min(h, ry2)

    if rx2 <= rx1 or ry2 <= ry1:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame[ry1:ry2, rx1:rx2]


def compute_colour_histogram(
    image: np.ndarray,
    bins: int = 32,
    hue_range: tuple[float, float] | None = None,
    sat_min: float = 0.30,
) -> dict[str, float]:
    """Compute HSV colour-histogram statistics of an image patch.

    Parameters
    ----------
    image:
        BGR image patch (torso crop).
    bins:
        Histogram bins per channel.
    hue_range:
        If given, compute the fraction of pixels whose hue falls in this
        range **and** whose saturation exceeds *sat_min*.
    sat_min:
        Minimum saturation for the hue-range filter.

    Returns
    -------
    dict
        ``'uniform_fraction'`` – fraction of pixels matching the hue/sat
        criterion (or 0 if *hue_range* is ``None``).
        ``'mean_saturation'`` – average saturation of non-black pixels.
        ``'mean_value'`` – average V-channel intensity.
    """
    if image.size == 0:
        return {"uniform_fraction": 0.0, "mean_saturation": 0.0, "mean_value": 0.0}

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    result: dict[str, float] = {}

    if hue_range is not None:
        h_min, h_max = hue_range
        h_low = int(h_min / 2.0)  # OpenCV hue is 0-180
        h_high = int(h_max / 2.0)
        if h_low < h_high:
            mask = (hsv[:, :, 0] >= h_low) & (hsv[:, :, 0] <= h_high)
        else:
            mask = (hsv[:, :, 0] >= h_low) | (hsv[:, :, 0] <= h_high)
        mask &= hsv[:, :, 1] >= int(sat_min * 255)
        result["uniform_fraction"] = float(np.count_nonzero(mask)) / max(1, mask.size)
    else:
        result["uniform_fraction"] = 0.0

    # Exclude very dark pixels for saturation/value stats
    bright = hsv[:, :, 2] > 30
    result["mean_saturation"] = float(np.mean(hsv[:, :, 1][bright])) / 255.0 if np.any(bright) else 0.0
    result["mean_value"] = float(np.mean(hsv[:, :, 2][bright])) / 255.0 if np.any(bright) else 0.0

    return result


# ---------------------------------------------------------------------------
# Miscellaneous helpers
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def generate_visitor_id(track_id: int) -> str:
    """Create a human-readable visitor ID from a track number.

    Example: ``track_id=42`` → ``"VIS_0002a"`` (hex-encoded).
    """
    return f"VIS_{track_id:05x}"
