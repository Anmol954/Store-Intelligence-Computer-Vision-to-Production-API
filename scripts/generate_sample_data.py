"""
Sample data generator for the Store Intelligence API.

Generates realistic synthetic events and POS transactions for testing
the detection pipeline and API without real CCTV footage.

Usage:
    python scripts/generate_sample_data.py --output-dir data/samples/ --stores 5 --events-per-store 200
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STORE_IDS = [
    "STORE_BLR_001", "STORE_BLR_002", "STORE_BLR_003",
    "STORE_DEL_001", "STORE_DEL_002",
    "STORE_MUM_001", "STORE_MUM_002",
    "STORE_HYD_001",
]

CAMERA_IDS = ["CAM_ENTRY_01", "CAM_FLOOR_01", "CAM_BILLING_01"]

ZONE_IDS = ["SKINCARE", "HAIRCARE", "MAKEUP", "FRAGRANCE", "BILLING", "ACCESSORIES"]

EVENT_TYPES = [
    "ENTRY", "EXIT", "ZONE_ENTER", "ZONE_EXIT", "ZONE_DWELL",
    "BILLING_QUEUE_JOIN", "BILLING_QUEUE_ABANDON", "REENTRY",
]


# ---------------------------------------------------------------------------
# Data generators
# ---------------------------------------------------------------------------

def generate_visitor_id() -> str:
    """Generate a VIS_xxxxx style visitor ID."""
    return f"VIS_{uuid.uuid4().hex[:6]}"


def generate_timestamp(base: datetime, offset_seconds: float) -> str:
    """Generate an ISO-8601 UTC timestamp."""
    ts = base + timedelta(seconds=offset_seconds)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_event(
    store_id: str,
    visitor_id: str,
    event_type: str,
    timestamp: str,
    camera_id: str,
    zone_id: str | None = None,
    is_staff: bool = False,
    confidence: float = 0.9,
    session_seq: int = 0,
    queue_depth: int | None = None,
    dwell_ms: int | None = None,
) -> dict[str, Any]:
    """Generate a single event dict matching the required schema."""
    metadata: dict[str, Any] = {
        "session_seq": session_seq,
    }
    if queue_depth is not None:
        metadata["queue_depth"] = queue_depth
    if zone_id:
        metadata["sku_zone"] = zone_id

    actual_dwell_ms = dwell_ms if dwell_ms is not None else random.choice([0, 5000, 15000, 30000, 45000, 60000])

    return {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": timestamp,
        "zone_id": zone_id,
        "dwell_ms": actual_dwell_ms,
        "is_staff": is_staff,
        "confidence": round(random.uniform(0.7, 0.99), 2) if confidence > 0 else round(random.uniform(0.3, 0.7), 2),
        "metadata": metadata,
    }


def generate_visitor_session(
    store_id: str,
    base_time: datetime,
    time_offset: float,
    visitor_id: str | None = None,
    is_staff: bool = False,
) -> list[dict[str, Any]]:
    """Generate a complete visitor session (ENTRY → browse → billing → EXIT)."""
    if visitor_id is None:
        visitor_id = generate_visitor_id()

    events: list[dict[str, Any]] = []
    seq = 0
    current_time = time_offset

    # ENTRY
    events.append(generate_event(
        store_id=store_id,
        visitor_id=visitor_id,
        event_type="ENTRY",
        timestamp=generate_timestamp(base_time, current_time),
        camera_id=CAMERA_IDS[0],
        is_staff=is_staff,
        session_seq=seq,
    ))
    seq += 1
    current_time += random.uniform(2, 10)

    # Browse 1-3 zones
    zones_visited = random.sample([z for z in ZONE_IDS if z != "BILLING"], k=random.randint(1, 3))
    for zone in zones_visited:
        # ZONE_ENTER
        events.append(generate_event(
            store_id=store_id,
            visitor_id=visitor_id,
            event_type="ZONE_ENTER",
            timestamp=generate_timestamp(base_time, current_time),
            camera_id=CAMERA_IDS[1],
            zone_id=zone,
            is_staff=is_staff,
            session_seq=seq,
        ))
        seq += 1
        current_time += random.uniform(15, 120)

        # Optional ZONE_DWELL (if stay > 30s)
        if random.random() > 0.3:
            events.append(generate_event(
                store_id=store_id,
                visitor_id=visitor_id,
                event_type="ZONE_DWELL",
                timestamp=generate_timestamp(base_time, current_time),
                camera_id=CAMERA_IDS[1],
                zone_id=zone,
                dwell_ms=30000,
                is_staff=is_staff,
                session_seq=seq,
            ))
            seq += 1

        # ZONE_EXIT
        events.append(generate_event(
            store_id=store_id,
            visitor_id=visitor_id,
            event_type="ZONE_EXIT",
            timestamp=generate_timestamp(base_time, current_time),
            camera_id=CAMERA_IDS[1],
            zone_id=zone,
            is_staff=is_staff,
            session_seq=seq,
        ))
        seq += 1
        current_time += random.uniform(2, 8)

    # Maybe visit billing
    if random.random() > 0.4 and not is_staff:
        queue_depth = random.randint(0, 7)

        # BILLING_QUEUE_JOIN if queue exists
        if queue_depth > 0:
            events.append(generate_event(
                store_id=store_id,
                visitor_id=visitor_id,
                event_type="BILLING_QUEUE_JOIN",
                timestamp=generate_timestamp(base_time, current_time),
                camera_id=CAMERA_IDS[2],
                zone_id="BILLING",
                queue_depth=queue_depth,
                session_seq=seq,
            ))
            seq += 1
            current_time += random.uniform(30, 180)

        # ZONE_ENTER billing
        events.append(generate_event(
            store_id=store_id,
            visitor_id=visitor_id,
            event_type="ZONE_ENTER",
            timestamp=generate_timestamp(base_time, current_time),
            camera_id=CAMERA_IDS[2],
            zone_id="BILLING",
            is_staff=is_staff,
            session_seq=seq,
        ))
        seq += 1
        current_time += random.uniform(10, 60)

        # ZONE_EXIT billing
        events.append(generate_event(
            store_id=store_id,
            visitor_id=visitor_id,
            event_type="ZONE_EXIT",
            timestamp=generate_timestamp(base_time, current_time),
            camera_id=CAMERA_IDS[2],
            zone_id="BILLING",
            is_staff=is_staff,
            session_seq=seq,
        ))
        seq += 1
        current_time += random.uniform(2, 5)

    # EXIT
    events.append(generate_event(
        store_id=store_id,
        visitor_id=visitor_id,
        event_type="EXIT",
        timestamp=generate_timestamp(base_time, current_time),
        camera_id=CAMERA_IDS[0],
        is_staff=is_staff,
        session_seq=seq,
    ))

    return events


def generate_reentry_event(
    store_id: str,
    visitor_id: str,
    base_time: datetime,
    time_offset: float,
) -> dict[str, Any]:
    """Generate a re-entry event for an existing visitor."""
    return generate_event(
        store_id=store_id,
        visitor_id=visitor_id,
        event_type="REENTRY",
        timestamp=generate_timestamp(base_time, time_offset),
        camera_id=CAMERA_IDS[0],
        session_seq=0,
    )


def generate_queue_abandon(
    store_id: str,
    visitor_id: str,
    base_time: datetime,
    time_offset: float,
    queue_depth: int = 3,
) -> list[dict[str, Any]]:
    """Generate a billing queue abandonment sequence."""
    events: list[dict[str, Any]] = []

    # QUEUE_JOIN
    events.append(generate_event(
        store_id=store_id,
        visitor_id=visitor_id,
        event_type="BILLING_QUEUE_JOIN",
        timestamp=generate_timestamp(base_time, time_offset),
        camera_id=CAMERA_IDS[2],
        zone_id="BILLING",
        queue_depth=queue_depth,
        session_seq=0,
    ))

    # ZONE_EXIT billing (leaving without purchase)
    events.append(generate_event(
        store_id=store_id,
        visitor_id=visitor_id,
        event_type="ZONE_EXIT",
        timestamp=generate_timestamp(base_time, time_offset + 45),
        camera_id=CAMERA_IDS[2],
        zone_id="BILLING",
        session_seq=1,
    ))

    # ABANDON
    events.append(generate_event(
        store_id=store_id,
        visitor_id=visitor_id,
        event_type="BILLING_QUEUE_ABANDON",
        timestamp=generate_timestamp(base_time, time_offset + 45),
        camera_id=CAMERA_IDS[2],
        zone_id="BILLING",
        session_seq=2,
    ))

    return events


def generate_pos_transactions(
    store_ids: list[str],
    base_time: datetime,
    count: int,
) -> list[dict[str, Any]]:
    """Generate synthetic POS transaction records."""
    transactions = []
    for i in range(count):
        store_id = random.choice(store_ids)
        offset = random.uniform(0, 3600 * 8)  # within 8 hours
        transactions.append({
            "store_id": store_id,
            "transaction_id": f"TXN_{i + 1:05d}",
            "timestamp": generate_timestamp(base_time, offset),
            "basket_value_inr": round(random.uniform(150, 5000), 2),
        })
    return transactions


def generate_store_layout() -> dict[str, Any]:
    """Generate a sample store_layout.json."""
    stores = []
    for store_id in STORE_IDS:
        cameras = []
        for cam_id in CAMERA_IDS:
            if "ENTRY" in cam_id:
                zone = "ENTRY_THRESHOLD"
                polygon = [[0, 0], [1920, 0], [1920, 300], [0, 300]]
            elif "FLOOR" in cam_id:
                zone = "MAIN_FLOOR"
                polygon = [[0, 300], [1920, 300], [1920, 1080], [0, 1080]]
            else:
                zone = "BILLING"
                polygon = [[600, 0], [1320, 0], [1320, 400], [600, 400]]

            cameras.append({
                "camera_id": cam_id,
                "zone": zone,
                "polygon": polygon,
            })

        stores.append({
            "store_id": store_id,
            "zones": [
                {"zone_id": "SKINCARE", "polygon": [[100, 300], [640, 300], [640, 690], [100, 690]]},
                {"zone_id": "HAIRCARE", "polygon": [[640, 300], [1280, 300], [1280, 690], [640, 690]]},
                {"zone_id": "MAKEUP", "polygon": [[1280, 300], [1920, 300], [1920, 690], [1280, 690]]},
                {"zone_id": "FRAGRANCE", "polygon": [[100, 690], [640, 690], [640, 1080], [100, 1080]]},
                {"zone_id": "BILLING", "polygon": [[640, 690], [1280, 690], [1280, 1080], [640, 1080]]},
                {"zone_id": "ACCESSORIES", "polygon": [[1280, 690], [1920, 690], [1920, 1080], [1280, 1080]]},
            ],
            "cameras": cameras,
            "open_hours": {"start": "09:00", "end": "21:00"},
        })

    return {"stores": stores}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample data for Store Intelligence API")
    parser.add_argument("--output-dir", type=str, default="data/samples", help="Output directory")
    parser.add_argument("--stores", type=int, default=5, help="Number of stores to generate data for")
    parser.add_argument("--visitors-per-store", type=int, default=40, help="Number of visitor sessions per store")
    parser.add_argument("--staff-per-store", type=int, default=3, help="Number of staff members per store")
    parser.add_argument("--pos-transactions", type=int, default=50, help="Number of POS transactions")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use today as base time
    base_time = datetime.now(timezone.utc).replace(hour=9, minute=0, second=0, microsecond=0)

    all_events: list[dict[str, Any]] = []
    selected_stores = STORE_IDS[:args.stores]

    # Generate visitor sessions for each store
    for store_id in selected_stores:
        store_events: list[dict[str, Any]] = []
        store_base = base_time + timedelta(hours=random.randint(0, 2))

        # Customer sessions
        for _ in range(args.visitors_per_store):
            time_offset = random.uniform(0, 3600 * 10)  # within 10 hours
            session = generate_visitor_session(
                store_id=store_id,
                base_time=store_base,
                time_offset=time_offset,
                is_staff=False,
            )
            store_events.extend(session)

        # Staff sessions (shorter, different patterns)
        for _ in range(args.staff_per_store):
            staff_visitor_id = generate_visitor_id()
            for _ in range(random.randint(2, 5)):
                time_offset = random.uniform(0, 3600 * 8)
                session = generate_visitor_session(
                    store_id=store_id,
                    base_time=store_base,
                    time_offset=time_offset,
                    visitor_id=staff_visitor_id,
                    is_staff=True,
                )
                store_events.extend(session)

        # Re-entry events (10% of visitors re-enter)
        customer_visitors = [e["visitor_id"] for e in store_events if not e["is_staff"] and e["event_type"] == "ENTRY"]
        for vid in random.sample(customer_visitors, min(len(customer_visitors) // 10, 4)):
            reentry = generate_reentry_event(
                store_id=store_id,
                visitor_id=vid,
                base_time=store_base,
                time_offset=random.uniform(3600, 3600 * 10),
            )
            store_events.append(reentry)

        # Queue abandonments (5% of visitors)
        abandon_visitors = [e["visitor_id"] for e in store_events if not e["is_staff"] and e["event_type"] == "BILLING_QUEUE_JOIN"]
        for vid in random.sample(abandon_visitors, min(len(abandon_visitors) // 5, 2)):
            abandon_events = generate_queue_abandon(
                store_id=store_id,
                visitor_id=vid,
                base_time=store_base,
                time_offset=random.uniform(3600, 3600 * 8),
            )
            store_events.extend(abandon_events)

        all_events.extend(store_events)

    # Sort all events by timestamp
    all_events.sort(key=lambda e: e["timestamp"])

    # Assign sequential session_seq within each visitor_id
    visitor_seq: dict[str, int] = {}
    for event in all_events:
        vid = event["visitor_id"]
        if vid not in visitor_seq:
            visitor_seq[vid] = 0
        event["metadata"]["session_seq"] = visitor_seq[vid]
        visitor_seq[vid] += 1

    # Write events as JSONL
    events_file = output_dir / "sample_events.jsonl"
    with open(events_file, "w") as f:
        for event in all_events:
            f.write(json.dumps(event) + "\n")
    print(f"Written {len(all_events)} events to {events_file}")

    # Write events as JSON (for API ingestion)
    events_json_file = output_dir / "sample_events.json"
    with open(events_json_file, "w") as f:
        json.dump(all_events, f, indent=2)
    print(f"Written events JSON to {events_json_file}")

    # Generate POS transactions
    pos_transactions = generate_pos_transactions(selected_stores, base_time, args.pos_transactions)
    pos_file = output_dir / "pos_transactions.csv"
    with open(pos_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["store_id", "transaction_id", "timestamp", "basket_value_inr"])
        writer.writeheader()
        writer.writerows(pos_transactions)
    print(f"Written {len(pos_transactions)} POS transactions to {pos_file}")

    # Generate store layout
    layout = generate_store_layout()
    layout_file = output_dir / "store_layout.json"
    with open(layout_file, "w") as f:
        json.dump(layout, f, indent=2)
    print(f"Written store layout to {layout_file}")

    # Generate per-store event files
    for store_id in selected_stores:
        store_events = [e for e in all_events if e["store_id"] == store_id]
        store_file = output_dir / f"events_{store_id}.json"
        with open(store_file, "w") as f:
            json.dump(store_events, f, indent=2)
        print(f"Written {len(store_events)} events for {store_id} to {store_file}")

    print(f"\nTotal: {len(all_events)} events across {args.stores} stores")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
