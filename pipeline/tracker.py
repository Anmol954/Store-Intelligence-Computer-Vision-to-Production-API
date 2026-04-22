"""
Tracking and Re-ID logic for the store intelligence pipeline.

Implements :class:`StoreTracker` which wraps YOLOv8 ByteTrack output and
adds store-specific logic: re-entry detection, cross-camera deduplication,
zone assignment, dwell tracking, queue-depth counting, and session management.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

import numpy as np

from pipeline.config import StoreLayout, TrackingConfig, EventConfig
from pipeline.utils import (
    box_centroid,
    compute_iou,
    point_in_polygon,
    cosine_similarity,
    generate_visitor_id,
    polygon_centroid,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class TrackState(Enum):
    """Lifecycle state of a tracked visitor."""

    ACTIVE = "active"
    LOST = "lost"
    EXITED = "exited"
    REENTERED = "reentered"


@dataclass
class TrackRecord:
    """Bookkeeping for a single tracked entity."""

    track_id: int
    visitor_id: str
    state: TrackState = TrackState.ACTIVE

    # Bounding box & detection
    last_box: np.ndarray | None = None
    last_confidence: float = 0.0
    last_frame: int = -1
    last_seen_time: datetime | None = None

    # Staff classification
    is_staff: bool = False
    staff_score: float = 0.0

    # Appearance feature vector (for cross-camera matching)
    appearance_vector: np.ndarray | None = None

    # Zone tracking
    current_zone: str | None = None
    zone_entry_time: datetime | None = None
    zone_dwell_accumulated_s: float = 0.0
    last_dwell_emit_s: float = 0.0
    zone_history: list[dict[str, Any]] = field(default_factory=list)

    # Session management
    session_start_time: datetime | None = None
    session_seq: int = 0
    event_history: list[str] = field(default_factory=list)

    # Re-entry bookkeeping
    exit_time: datetime | None = None
    reentry_count: int = 0

    # Queue tracking
    in_queue: bool = False
    queue_join_time: datetime | None = None


@dataclass
class QueueSnapshot:
    """Snapshot of the billing queue at a point in time."""

    timestamp: datetime
    depth: int
    visitor_ids: list[str] = field(default_factory=list)
    centroid: tuple[float, float] = (0.0, 0.0)


# ---------------------------------------------------------------------------
# StoreTracker
# ---------------------------------------------------------------------------

class StoreTracker:
    """Higher-level tracker that sits on top of YOLOv8 ByteTrack output.

    Parameters
    ----------
    store_layout:
        Zone definitions and camera metadata loaded from ``store_layout.json``.
    tracking_cfg:
        ByteTrack / cross-camera settings.
    event_cfg:
        Dwell thresholds and queue detection parameters.
    """

    def __init__(
        self,
        store_layout: StoreLayout,
        tracking_cfg: TrackingConfig | None = None,
        event_cfg: EventConfig | None = None,
    ) -> None:
        self._layout = store_layout
        self._tcfg = tracking_cfg or TrackingConfig()
        self._ecfg = event_cfg or EventConfig()

        # Active track registry keyed by YOLOv8-assigned track_id
        self._tracks: dict[int, TrackRecord] = {}

        # Historical (exited) tracks kept for re-entry detection
        self._exited_tracks: dict[int, TrackRecord] = {}

        # Cross-camera appearance index: visitor_id -> list of (camera_id, appearance_vector, time)
        self._appearance_index: dict[str, list[tuple[str, np.ndarray, datetime]]] = {}

        # Queue snapshots (for depth computation)
        self._queue_snapshots: list[QueueSnapshot] = []

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def update_track(
        self,
        track_id: int,
        box: np.ndarray,
        confidence: float,
        frame_number: int,
        timestamp: datetime,
        camera_id: str,
        is_staff: bool = False,
        staff_score: float = 0.0,
        appearance_vector: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Process a single track update (one detected person in one frame).

        Returns a list of event dicts to be emitted by the
        :class:`~pipeline.emit.EventEmitter`.
        """
        events: list[dict[str, Any]] = []

        # --- New track or existing? ------------------------------------------
        if track_id in self._tracks:
            record = self._tracks[track_id]
        elif track_id in self._exited_tracks:
            # Possible re-entry
            record = self._exited_tracks.pop(track_id)
            reentry = self._check_reentry(record, timestamp)
            if reentry:
                record.state = TrackState.REENTERED
                record.reentry_count += 1
                record.session_seq += 1
                record.session_start_time = timestamp
                events.append(self._make_event_dict(
                    record, "REENTRY", timestamp, camera_id,
                ))
                logger.info(
                    "Re-entry detected: %s (reentry #%d)",
                    record.visitor_id, record.reentry_count,
                )
            else:
                # Too long ago – treat as a brand-new session
                record.track_id = track_id
                record.state = TrackState.ACTIVE
                record.session_start_time = timestamp
                record.session_seq += 1
                record.zone_history.clear()
                record.event_history.clear()
                record.in_queue = False
                record.queue_join_time = None
                events.append(self._make_event_dict(
                    record, "ENTRY", timestamp, camera_id,
                ))
            self._tracks[track_id] = record
        else:
            # Brand new track
            record = TrackRecord(
                track_id=track_id,
                visitor_id=generate_visitor_id(track_id),
                session_start_time=timestamp,
            )
            events.append(self._make_event_dict(
                record, "ENTRY", timestamp, camera_id,
            ))
            self._tracks[track_id] = record

        # --- Cross-camera deduplication check --------------------------------
        if camera_id != record.current_zone and appearance_vector is not None:
            cross_match = self._cross_camera_dedup(
                record.visitor_id,
                camera_id,
                appearance_vector,
                timestamp,
            )
            if cross_match:
                logger.debug(
                    "Cross-camera dedup: %s seen on %s matched to prior appearance",
                    record.visitor_id, camera_id,
                )

        # --- Update record fields -------------------------------------------
        record.last_box = box.copy()
        record.last_confidence = confidence
        record.last_frame = frame_number
        record.last_seen_time = timestamp
        record.is_staff = is_staff
        record.staff_score = staff_score
        if appearance_vector is not None:
            record.appearance_vector = appearance_vector.copy()
            self._update_appearance_index(
                record.visitor_id, camera_id, appearance_vector, timestamp,
            )

        # --- Zone assignment -------------------------------------------------
        zone_events = self._assign_zone(record, timestamp, camera_id)
        events.extend(zone_events)

        # --- Queue depth tracking --------------------------------------------
        self._update_queue_tracking(record, timestamp, camera_id)

        return events

    def assign_zone(
        self,
        box: np.ndarray,
        camera_id: str,
    ) -> str | None:
        """Determine which zone a bounding box falls into.

        Uses polygon overlap to handle boxes spanning zone boundaries.
        Returns the zone_id with the largest overlap, or ``None`` if the box
        is outside all defined zones for the camera.
        """
        zones = self._layout.cameras.get(camera_id, [])
        if not zones:
            return None

        cx, cy = box_centroid(box)
        # Check normalised coordinates if zones are defined in normalised space
        for cam_zone in zones:
            if point_in_polygon((cx, cy), cam_zone.polygon):
                return cam_zone.zone_id

        # Fallback: check which polygon contains the most box area
        best_zone: str | None = None
        best_overlap = 0.0
        for cam_zone in zones:
            overlap = self._box_polygon_overlap(box, cam_zone.polygon)
            if overlap > best_overlap:
                best_overlap = overlap
                best_zone = cam_zone.zone_id
        return best_zone if best_overlap > 0.1 else None

    def check_reentry(
        self,
        track_id: int,
        timestamp: datetime,
    ) -> bool:
        """Explicitly check whether a re-activated track should be a REENTRY.

        Returns ``True`` if the track previously exited within the
        re-entry time window.
        """
        if track_id in self._exited_tracks:
            record = self._exited_tracks[track_id]
            return self._check_reentry(record, timestamp)
        return False

    def compute_queue_depth(self, timestamp: datetime) -> QueueSnapshot:
        """Count the number of people currently in the billing queue zone.

        Returns a :class:`QueueSnapshot` with the current depth.
        """
        queued: list[str] = []
        centroids: list[tuple[float, float]] = []

        for record in self._tracks.values():
            if record.current_zone == self._ecfg.queue_zone_id and record.in_queue:
                queued.append(record.visitor_id)
                if record.last_box is not None:
                    centroids.append(box_centroid(record.last_box))

        cx = sum(c[0] for c in centroids) / len(centroids) if centroids else 0.0
        cy = sum(c[1] for c in centroids) / len(centroids) if centroids else 0.0

        snapshot = QueueSnapshot(
            timestamp=timestamp,
            depth=len(queued),
            visitor_ids=queued,
            centroid=(cx, cy),
        )
        self._queue_snapshots.append(snapshot)
        # Keep only recent snapshots to avoid unbounded memory growth
        if len(self._queue_snapshots) > 1000:
            self._queue_snapshots = self._queue_snapshots[-500:]
        return snapshot

    def get_active_sessions(self) -> list[dict[str, Any]]:
        """Return a summary of every currently active visitor session.

        Each dict contains: ``visitor_id``, ``current_zone``, ``dwell_s``,
        ``is_staff``, ``session_seq``, ``in_queue``.
        """
        sessions: list[dict[str, Any]] = []
        for record in self._tracks.values():
            if record.state != TrackState.ACTIVE:
                continue
            dwell = record.zone_dwell_accumulated_s
            if record.zone_entry_time and record.last_seen_time:
                dwell += (record.last_seen_time - record.zone_entry_time).total_seconds()
            sessions.append({
                "visitor_id": record.visitor_id,
                "current_zone": record.current_zone,
                "dwell_s": round(dwell, 1),
                "is_staff": record.is_staff,
                "session_seq": record.session_seq,
                "in_queue": record.in_queue,
                "last_confidence": round(record.last_confidence, 3),
            })
        return sessions

    def process_lost_tracks(self, timestamp: datetime) -> list[dict[str, Any]]:
        """Mark tracks that have not been seen recently as EXITED.

        Call this at the end of every frame to handle people leaving the frame.

        Returns a list of EXIT event dicts.
        """
        events: list[dict[str, Any]] = []
        lost_ids: list[int] = []

        for track_id, record in self._tracks.items():
            age_frames = 0 if record.last_frame < 0 else 0  # managed externally
            # We rely on the caller to only call update_track for visible tracks.
            # Here we detect tracks that were updated in a previous frame but not
            # the current one – this is done via mark_missing().
            pass

        return events

    def mark_missing(self, active_track_ids: set[int], timestamp: datetime, camera_id: str) -> list[dict[str, Any]]:
        """Mark tracks not present in *active_track_ids* as potentially lost.

        After ``track_buffer`` frames of absence the track is moved to EXITED.
        Returns a list of generated EXIT events.
        """
        events: list[dict[str, Any]] = []

        for track_id in list(self._tracks.keys()):
            if track_id in active_track_ids:
                # Track reappeared – reset missing counter
                if hasattr(self._tracks[track_id], "_missing_count"):
                    delattr(self._tracks[track_id], "_missing_count")
                if self._tracks[track_id].state == TrackState.LOST:
                    self._tracks[track_id].state = TrackState.ACTIVE
                continue

            record = self._tracks[track_id]
            # Allow both ACTIVE and LOST tracks – we keep counting missing frames
            # until the buffer is exhausted.
            if record.state not in (TrackState.ACTIVE, TrackState.LOST):
                continue

            # Increment missing counter (we use last_frame relative check)
            missing_frames = 1  # Caller should call once per frame

            # Use a simple heuristic: if the track was last seen but not
            # in the current frame, bump a counter.  We store the count
            # in a transient attribute.
            miss_count = getattr(record, "_missing_count", 0) + 1
            setattr(record, "_missing_count", miss_count)

            if miss_count >= self._tcfg.track_buffer:
                # Emit ZONE_EXIT if the person was in a zone
                if record.current_zone is not None:
                    events.append(self._make_event_dict(
                        record, "ZONE_EXIT", timestamp, camera_id=camera_id,
                        zone_id=record.current_zone,
                    ))
                    self._finalize_zone_dwell(record, timestamp)

                # Emit EXIT
                events.append(self._make_event_dict(
                    record, "EXIT", timestamp, camera_id=camera_id,
                ))

                # Handle queue abandonment
                if record.in_queue:
                    events.append(self._make_event_dict(
                        record, "BILLING_QUEUE_ABANDON", timestamp, camera_id=camera_id,
                    ))
                    record.in_queue = False

                record.state = TrackState.EXITED
                record.exit_time = timestamp
                self._exited_tracks[track_id] = record
                lost_ids = getattr(self, "_pending_lost", [])
                lost_ids.append(track_id)
                setattr(self, "_pending_lost", lost_ids)
                logger.info(
                    "Track %s (%s) exited after %d frames missing",
                    track_id, record.visitor_id, miss_count,
                )
            elif miss_count == 1:
                record.state = TrackState.LOST
                logger.debug("Track %s marked as LOST", track_id)

            # Reset missing counter if the track reappeared (belt-and-suspenders)
            # – this is handled above via the active_track_ids check.

        # Clean up tracks that have been exited
        if hasattr(self, "_pending_lost"):
            for tid in self._pending_lost:
                self._tracks.pop(tid, None)
            del self._pending_lost

        return events

    def expire_old_exits(self, now: datetime | None = None) -> None:
        """Remove exited tracks older than the re-entry window from history.

        Called periodically to bound memory usage.
        """
        if now is None:
            now = datetime.now(timezone.utc)
        cutoff = self._tcfg.reentry_time_window_s
        expired = [
            tid for tid, rec in self._exited_tracks.items()
            if rec.exit_time is not None
            and (now - rec.exit_time).total_seconds() > cutoff * 2
        ]
        for tid in expired:
            self._exited_tracks.pop(tid, None)

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _check_reentry(self, record: TrackRecord, timestamp: datetime) -> bool:
        """Return True if *record* qualifies as a re-entry."""
        if record.exit_time is None:
            return False
        elapsed = (timestamp - record.exit_time).total_seconds()
        return elapsed <= self._tcfg.reentry_time_window_s

    def _assign_zone(
        self,
        record: TrackRecord,
        timestamp: datetime,
        camera_id: str,
    ) -> list[dict[str, Any]]:
        """Assign a zone to the track and generate zone events."""
        events: list[dict[str, Any]] = []
        if record.last_box is None:
            return events

        new_zone = self.assign_zone(record.last_box, camera_id)

        # Zone change?
        if new_zone != record.current_zone:
            # Exit old zone
            if record.current_zone is not None:
                events.append(self._make_event_dict(
                    record, "ZONE_EXIT", timestamp, camera_id,
                    zone_id=record.current_zone,
                ))
                self._finalize_zone_dwell(record, timestamp)

            # Enter new zone
            if new_zone is not None:
                record.zone_entry_time = timestamp
                record.zone_dwell_accumulated_s = 0.0
                record.last_dwell_emit_s = 0.0
                events.append(self._make_event_dict(
                    record, "ZONE_ENTER", timestamp, camera_id,
                    zone_id=new_zone,
                ))

                # Check if this is the billing queue zone
                if new_zone == self._ecfg.queue_zone_id:
                    record.in_queue = False  # Will be set by queue tracker
                    record.queue_join_time = None

            record.current_zone = new_zone

        # Dwell tracking
        if new_zone is not None and record.zone_entry_time is not None:
            dwell_s = (timestamp - record.zone_entry_time).total_seconds() + record.zone_dwell_accumulated_s
            if (
                dwell_s >= self._ecfg.dwell_time_threshold_s
                and dwell_s - record.last_dwell_emit_s >= self._ecfg.dwell_emit_interval_s
            ):
                dwell_ms = int(dwell_s * 1000)
                events.append(self._make_event_dict(
                    record, "ZONE_DWELL", timestamp, camera_id,
                    zone_id=new_zone,
                    dwell_ms=dwell_ms,
                ))
                record.last_dwell_emit_s = dwell_s

            record.zone_history.append({
                "zone_id": new_zone,
                "timestamp": timestamp.isoformat(),
                "dwell_s": dwell_s,
            })

        return events

    def _finalize_zone_dwell(self, record: TrackRecord, timestamp: datetime) -> None:
        """Accumulate dwell time when exiting a zone."""
        if record.current_zone is not None and record.zone_entry_time is not None:
            elapsed = (timestamp - record.zone_entry_time).total_seconds()
            record.zone_dwell_accumulated_s += elapsed
        record.zone_entry_time = None
        record.last_dwell_emit_s = 0.0

    def _update_queue_tracking(
        self,
        record: TrackRecord,
        timestamp: datetime,
        camera_id: str,
    ) -> None:
        """Check if a track in the billing zone should be flagged as queuing."""
        if record.current_zone != self._ecfg.queue_zone_id:
            # Left the billing zone
            if record.in_queue:
                record.in_queue = False
                record.queue_join_time = None
            return

        if not record.in_queue:
            if record.queue_join_time is None:
                record.queue_join_time = timestamp
            else:
                wait = (timestamp - record.queue_join_time).total_seconds()
                if wait >= self._ecfg.queue_join_delay_s:
                    record.in_queue = True
                    logger.debug(
                        "%s joined billing queue after %.1fs",
                        record.visitor_id, wait,
                    )

    def _cross_camera_dedup(
        self,
        visitor_id: str,
        camera_id: str,
        appearance_vector: np.ndarray,
        timestamp: datetime,
    ) -> bool:
        """Check if this appearance matches a recent one on another camera.

        Returns True if a match is found (caller should dedup the entry).
        """
        window_s = self._tcfg.cross_camera_match_window_s
        threshold = self._tcfg.cross_camera_appearance_thresh

        for vid, entries in self._appearance_index.items():
            if vid == visitor_id:
                continue
            for prev_cam, prev_vec, prev_time in entries:
                if prev_cam == camera_id:
                    continue
                age = (timestamp - prev_time).total_seconds()
                if age > window_s:
                    continue
                sim = cosine_similarity(appearance_vector, prev_vec)
                if sim >= threshold:
                    logger.info(
                        "Cross-camera match: %s on %s matches %s on %s (sim=%.3f)",
                        visitor_id, camera_id, vid, prev_cam, sim,
                    )
                    return True
        return False

    def _update_appearance_index(
        self,
        visitor_id: str,
        camera_id: str,
        vector: np.ndarray,
        timestamp: datetime,
    ) -> None:
        """Store the appearance vector for future cross-camera matching."""
        if visitor_id not in self._appearance_index:
            self._appearance_index[visitor_id] = []
        entries = self._appearance_index[visitor_id]
        entries.append((camera_id, vector.copy(), timestamp))

        # Prune old entries
        cutoff = self._tcfg.cross_camera_match_window_s * 3
        self._appearance_index[visitor_id] = [
            e for e in entries
            if (timestamp - e[2]).total_seconds() < cutoff
        ]

    @staticmethod
    def _box_polygon_overlap(
        box: np.ndarray,
        polygon: list[tuple[float, float]],
    ) -> float:
        """Approximate overlap fraction between a box and a polygon.

        Samples 100 points on the box perimeter and counts how many fall
        inside the polygon.
        """
        x1, y1, x2, y2 = box
        n_samples = 100
        count = 0
        for i in range(n_samples):
            t = i / n_samples
            if t < 0.25:
                px = x1 + (x2 - x1) * (t * 4)
                py = y1
            elif t < 0.50:
                px = x2
                py = y1 + (y2 - y1) * ((t - 0.25) * 4)
            elif t < 0.75:
                px = x2 - (x2 - x1) * ((t - 0.50) * 4)
                py = y2
            else:
                px = x1
                py = y2 - (y2 - y1) * ((t - 0.75) * 4)
            if point_in_polygon((px, py), polygon):
                count += 1
        return count / n_samples

    def _make_event_dict(
        self,
        record: TrackRecord,
        event_type: str,
        timestamp: datetime,
        camera_id: str,
        *,
        zone_id: str | None = None,
        dwell_ms: int | None = None,
    ) -> dict[str, Any]:
        """Construct a raw event dict (before EventEmitter processing)."""
        queue_snapshot = self.compute_queue_depth(timestamp) if zone_id == self._ecfg.queue_zone_id else None
        return {
            "visitor_id": record.visitor_id,
            "event_type": event_type,
            "timestamp": timestamp,
            "zone_id": zone_id,
            "camera_id": camera_id,
            "is_staff": record.is_staff,
            "confidence": record.last_confidence,
            "session_seq": record.session_seq,
            "dwell_ms": dwell_ms,
            "queue_depth": queue_snapshot.depth if queue_snapshot else None,
        }
