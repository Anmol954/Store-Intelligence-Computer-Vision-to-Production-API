"""
Store Intelligence Detection Pipeline.

Processes CCTV footage to detect people, track them across frames,
classify staff vs customers, and emit structured behavioral events.
"""

from pipeline.config import PipelineConfig
from pipeline.detect import process_clip, process_all_clips
from pipeline.emit import EventEmitter, StoreEvent
from pipeline.tracker import StoreTracker

__all__ = [
    "PipelineConfig",
    "StoreEvent",
    "EventEmitter",
    "StoreTracker",
    "process_clip",
    "process_all_clips",
]
