"""
Ingest script - loads events from JSONL/JSON files and POSTs them to the API.

Usage:
    python scripts/ingest_events.py --api-url http://localhost:8000 --input data/samples/sample_events.jsonl
    python scripts/ingest_events.py --api-url http://localhost:8000 --input-dir data/samples/ --batch-size 500
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx


def load_events(path: Path) -> list[dict[str, Any]]:
    """Load events from a JSON or JSONL file."""
    events: list[dict[str, Any]] = []

    if path.suffix == ".jsonl":
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(json.loads(line))
    elif path.suffix == ".json":
        with open(path) as f:
            data = json.load(f)
            if isinstance(data, list):
                events = data
            else:
                raise ValueError(f"Expected JSON array in {path}")
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    return events


def ingest_batch(api_url: str, events: list[dict[str, Any]], batch_size: int = 500) -> dict[str, int]:
    """Ingest events in batches to the API."""
    total_accepted = 0
    total_rejected = 0
    batch_num = 0

    for i in range(0, len(events), batch_size):
        batch = events[i : i + batch_size]
        batch_num += 1

        try:
            resp = httpx.post(
                f"{api_url}/events/ingest",
                json={"events": batch},
                timeout=30.0,
            )
            result = resp.json()

            accepted = result.get("accepted", 0)
            rejected = result.get("rejected", 0)
            total_accepted += accepted
            total_rejected += rejected

            status = "OK" if resp.status_code == 200 else f"PARTIAL ({resp.status_code})"
            print(f"  Batch {batch_num}: {len(batch)} events -> {status} (accepted={accepted}, rejected={rejected})")

            if resp.status_code >= 400:
                print(f"  Errors: {result.get('errors', [])}")
                for err in result.get("errors", [])[:5]:
                    print(f"    - {err}")

        except httpx.ConnectError:
            print(f"  Batch {batch_num}: FAILED - cannot connect to API at {api_url}")
            return {"accepted": total_accepted, "rejected": total_rejected + len(batch)}
        except httpx.TimeoutException:
            print(f"  Batch {batch_num}: FAILED - timeout")
            return {"accepted": total_accepted, "rejected": total_rejected + len(batch)}
        except Exception as exc:
            print(f"  Batch {batch_num}: FAILED - {exc}")
            return {"accepted": total_accepted, "rejected": total_rejected + len(batch)}

        time.sleep(0.1)  # Rate limiting

    return {"accepted": total_accepted, "rejected": total_rejected}


def ingest_pos(api_url: str, csv_path: Path) -> None:
    """Ingest POS transactions from a CSV file."""
    try:
        with open(csv_path, "rb") as f:
            resp = httpx.post(
                f"{api_url}/pos/ingest",
                files={"file": (csv_path.name, f, "text/csv")},
                timeout=30.0,
            )
        result = resp.json()
        print(f"POS: {result.get('inserted', 0)} transactions ingested from {csv_path.name}")
    except Exception as exc:
        print(f"POS ingestion failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest events into the Store Intelligence API")
    parser.add_argument("--api-url", type=str, default="http://localhost:8000", help="API base URL")
    parser.add_argument("--input", type=str, help="Single event file (JSON or JSONL)")
    parser.add_argument("--input-dir", type=str, help="Directory of event files to ingest")
    parser.add_argument("--pos-file", type=str, help="POS transactions CSV file")
    parser.add_argument("--batch-size", type=int, default=500, help="Events per batch")
    args = parser.parse_args()

    # Check API health
    try:
        resp = httpx.get(f"{args.api_url}/health", timeout=5.0)
        health = resp.json()
        print(f"API Status: {health.get('status', 'unknown')}")
    except Exception:
        print(f"WARNING: Cannot connect to API at {args.api_url}")
        print("Make sure the API is running: docker compose up or uvicorn app.main:app")
        sys.exit(1)

    total_events = 0
    total_accepted = 0
    total_rejected = 0

    # Ingest single file
    if args.input:
        path = Path(args.input)
        print(f"\nLoading events from {path}...")
        events = load_events(path)
        print(f"  Found {len(events)} events")
        result = ingest_batch(args.api_url, events, args.batch_size)
        total_events += len(events)
        total_accepted += result["accepted"]
        total_rejected += result["rejected"]

    # Ingest directory
    if args.input_dir:
        dir_path = Path(args.input_dir)
        event_files = sorted(dir_path.glob("events_*.json")) + sorted(dir_path.glob("*.jsonl"))
        for ef in event_files:
            if ef.name == "sample_events.json":
                continue  # Skip the combined file
            print(f"\nLoading events from {ef.name}...")
            events = load_events(ef)
            print(f"  Found {len(events)} events")
            result = ingest_batch(args.api_url, events, args.batch_size)
            total_events += len(events)
            total_accepted += result["accepted"]
            total_rejected += result["rejected"]

    # Ingest POS
    if args.pos_file:
        print(f"\nIngesting POS from {args.pos_file}...")
        ingest_pos(args.api_url, Path(args.pos_file))

    # Summary
    print(f"\n{'='*60}")
    print(f"Ingestion Summary")
    print(f"  Total events: {total_events}")
    print(f"  Accepted:     {total_accepted}")
    print(f"  Rejected:     {total_rejected}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
