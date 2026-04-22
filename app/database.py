"""
SQLite storage layer for the Store Intelligence API.

Provides connection management, table creation, and data access functions
for detection events and POS transactions. Uses WAL mode for better
concurrent read performance and UPSERT for idempotent event ingestion.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

logger = __import__("logging").getLogger(__name__)


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------

@contextmanager
def get_connection(db_path: str) -> Generator[sqlite3.Connection, None, None]:
    """
    Yield a SQLite connection with WAL mode and row factory enabled.

    The connection is automatically closed when the context exits.

    Args:
        db_path: Path to the SQLite database file.

    Yields:
        A sqlite3.Connection object.
    """
    # Ensure parent directory exists
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Schema & initialisation
# ---------------------------------------------------------------------------

_CREATE_EVENTS_TABLE = """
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
"""

_CREATE_EVENTS_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_events_store_id ON events(store_id);",
    "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_events_visitor_id ON events(visitor_id);",
    "CREATE INDEX IF NOT EXISTS idx_events_event_type ON events(event_type);",
    "CREATE INDEX IF NOT EXISTS idx_events_is_staff ON events(is_staff);",
    "CREATE INDEX IF NOT EXISTS idx_events_store_ts ON events(store_id, timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_events_visitor_store ON events(visitor_id, store_id);",
]

_CREATE_POS_TABLE = """
CREATE TABLE IF NOT EXISTS pos_transactions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    store_id        TEXT    NOT NULL,
    transaction_id  TEXT    NOT NULL,
    timestamp       TEXT    NOT NULL,
    basket_value_inr REAL   NOT NULL DEFAULT 0.0,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(store_id, transaction_id)
);
"""

_CREATE_POS_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_pos_store_id ON pos_transactions(store_id);",
    "CREATE INDEX IF NOT EXISTS idx_pos_timestamp ON pos_transactions(timestamp);",
    "CREATE INDEX IF NOT EXISTS idx_pos_store_ts ON pos_transactions(store_id, timestamp);",
]


def init_db(db_path: str) -> None:
    """
    Initialise the database schema: create tables and indexes.

    This function is idempotent — it uses ``CREATE TABLE IF NOT EXISTS`` and
    ``CREATE INDEX IF NOT EXISTS`` so it is safe to call on every startup.

    Args:
        db_path: Path to the SQLite database file.
    """
    with get_connection(db_path) as conn:
        conn.execute(_CREATE_EVENTS_TABLE)
        for idx_sql in _CREATE_EVENTS_INDEXES:
            conn.execute(idx_sql)

        conn.execute(_CREATE_POS_TABLE)
        for idx_sql in _CREATE_POS_INDEXES:
            conn.execute(idx_sql)

        conn.commit()

    logger.info("Database initialised at %s", db_path)


# ---------------------------------------------------------------------------
# UPSERT helpers
# ---------------------------------------------------------------------------

def _event_row(event: dict[str, Any]) -> tuple:
    """Convert an event dict into a tuple matching the INSERT columns."""
    return (
        event["event_id"],
        event["store_id"],
        event["camera_id"],
        event["visitor_id"],
        event["event_type"],
        event["timestamp"],
        event.get("zone_id"),
        event.get("dwell_ms", 0),
        1 if event.get("is_staff") else 0,
        event.get("confidence", 1.0),
        event.get("queue_depth"),
        event.get("sku_zone"),
        event.get("session_seq", 0),
    )

_UPSERT_EVENT_SQL = """
INSERT INTO events (
    event_id, store_id, camera_id, visitor_id, event_type, timestamp,
    zone_id, dwell_ms, is_staff, confidence, queue_depth, sku_zone, session_seq
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(event_id) DO UPDATE SET
    camera_id   = excluded.camera_id,
    confidence  = excluded.confidence,
    dwell_ms    = excluded.dwell_ms,
    queue_depth = excluded.queue_depth,
    sku_zone    = excluded.sku_zone,
    session_seq = excluded.session_seq;
"""

_UPSERT_POS_SQL = """
INSERT INTO pos_transactions (store_id, transaction_id, timestamp, basket_value_inr)
VALUES (?, ?, ?, ?)
ON CONFLICT(store_id, transaction_id) DO UPDATE SET
    timestamp = excluded.timestamp,
    basket_value_inr = excluded.basket_value_inr;
"""


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------

def insert_events(
    conn: sqlite3.Connection,
    events: list[dict[str, Any]],
) -> tuple[int, int]:
    """
    Batch-insert detection events using UPSERT (idempotent by event_id).

    Args:
        conn: An open SQLite connection.
        events: List of event dictionaries.

    Returns:
        A tuple of (accepted_count, rejected_count).
    """
    accepted = 0
    rejected = 0

    for event in events:
        try:
            conn.execute(_UPSERT_EVENT_SQL, _event_row(event))
            accepted += 1
        except Exception as exc:
            logger.warning("Failed to insert event %s: %s", event.get("event_id"), exc)
            rejected += 1

    return accepted, rejected


def insert_pos_transactions(
    conn: sqlite3.Connection,
    transactions: list[dict[str, Any]],
) -> int:
    """
    Batch-insert POS transactions using UPSERT.

    Args:
        conn: An open SQLite connection.
        transactions: List of transaction dictionaries, each containing
                      store_id, transaction_id, timestamp, basket_value_inr.

    Returns:
        Number of transactions inserted.
    """
    inserted = 0
    for txn in transactions:
        try:
            conn.execute(
                _UPSERT_POS_SQL,
                (
                    txn["store_id"],
                    txn["transaction_id"],
                    txn["timestamp"],
                    txn.get("basket_value_inr", 0.0),
                ),
            )
            inserted += 1
        except Exception as exc:
            logger.warning(
                "Failed to insert POS txn %s: %s", txn.get("transaction_id"), exc
            )
    return inserted


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------

def get_events_by_store(
    conn: sqlite3.Connection,
    store_id: str,
    start_time: str,
    end_time: str,
) -> list[dict[str, Any]]:
    """
    Retrieve all events for a store within a time range.

    Args:
        conn: An open SQLite connection.
        store_id: The store identifier.
        start_time: ISO-8601 start timestamp (inclusive).
        end_time: ISO-8601 end timestamp (inclusive).

    Returns:
        List of event dictionaries.
    """
    cursor = conn.execute(
        """
        SELECT * FROM events
        WHERE store_id = ? AND timestamp >= ? AND timestamp <= ?
        ORDER BY timestamp ASC
        """,
        (store_id, start_time, end_time),
    )
    return [dict(row) for row in cursor.fetchall()]


def get_distinct_stores(conn: sqlite3.Connection) -> list[str]:
    """
    Return a list of distinct store IDs present in the events table.

    Args:
        conn: An open SQLite connection.

    Returns:
        Sorted list of store ID strings.
    """
    cursor = conn.execute("SELECT DISTINCT store_id FROM events ORDER BY store_id")
    return [row["store_id"] for row in cursor.fetchall()]


def get_last_event_timestamp(
    conn: sqlite3.Connection,
    store_id: str,
) -> Optional[str]:
    """
    Get the timestamp of the most recent event for a store.

    Args:
        conn: An open SQLite connection.
        store_id: The store identifier.

    Returns:
        ISO-8601 timestamp string or None if no events exist.
    """
    cursor = conn.execute(
        "SELECT MAX(timestamp) AS max_ts FROM events WHERE store_id = ?",
        (store_id,),
    )
    row = cursor.fetchone()
    return row["max_ts"] if row else None
