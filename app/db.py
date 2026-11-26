"""SQLite 持久化：一晚的班次、接驳和实发记录。"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

from .rebook import RescueSpec
from .scheduler import ConnectionSpec, TripSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS trips (
    trip_id        TEXT PRIMARY KEY,
    planned_minute INTEGER NOT NULL CHECK (planned_minute >= 0),
    latest_minute  INTEGER NOT NULL CHECK (latest_minute >= planned_minute),
    position       INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS connections (
    connection_id       TEXT PRIMARY KEY,
    from_trip_id        TEXT NOT NULL REFERENCES trips(trip_id) ON DELETE CASCADE,
    to_trip_id          TEXT NOT NULL REFERENCES trips(trip_id) ON DELETE CASCADE,
    min_transfer_minutes INTEGER NOT NULL CHECK (min_transfer_minutes >= 0),
    position            INTEGER NOT NULL,
    UNIQUE (from_trip_id, to_trip_id),
    CHECK (from_trip_id <> to_trip_id)
);

CREATE TABLE IF NOT EXISTS actual_departures (
    trip_id     TEXT PRIMARY KEY REFERENCES trips(trip_id) ON DELETE CASCADE,
    minute      INTEGER NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rescues (
    rescue_id        TEXT PRIMARY KEY,
    departure_minute INTEGER NOT NULL CHECK (departure_minute >= 0),
    seats            INTEGER NOT NULL CHECK (seats > 0),
    position         INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS rebookings (
    group_id      TEXT PRIMARY KEY,
    connection_id TEXT NOT NULL,
    headcount     INTEGER NOT NULL CHECK (headcount > 0),
    fingerprint   TEXT NOT NULL,
    rescue_id     TEXT NOT NULL REFERENCES rescues(rescue_id) ON DELETE CASCADE,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS night_meta (
    id      INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class RebookingRow:
    group_id: str
    connection_id: str
    headcount: int
    fingerprint: str
    rescue_id: str
    created_at: str


@dataclass(frozen=True)
class Night:
    trips: list[TripSpec]
    connections: list[ConnectionSpec]
    actuals: dict[str, int]


def open_db(path: str | os.PathLike[str]) -> sqlite3.Connection:
    db_path = Path(path)
    if db_path.parent and not db_path.parent.exists():
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def init_db(path: str | os.PathLike[str]) -> None:
    with open_db(path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


@contextmanager
def read_snapshot(path: str | os.PathLike[str]) -> Iterator[sqlite3.Connection]:
    """单个读事务，保证一次答复只看到一份已提交的实发记录。"""
    conn = open_db(path)
    try:
        conn.execute("BEGIN")
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


@contextmanager
def write_tx(path: str | os.PathLike[str]) -> Iterator[sqlite3.Connection]:
    conn = open_db(path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _load_trips(conn: sqlite3.Connection) -> list[TripSpec]:
    rows = conn.execute(
        "SELECT trip_id, planned_minute, latest_minute FROM trips ORDER BY position"
    ).fetchall()
    return [
        TripSpec(
            trip_id=row["trip_id"],
            planned_departure=row["planned_minute"],
            latest_departure=row["latest_minute"],
        )
        for row in rows
    ]


def _load_connections(conn: sqlite3.Connection) -> list[ConnectionSpec]:
    rows = conn.execute(
        "SELECT connection_id, from_trip_id, to_trip_id, min_transfer_minutes "
        "FROM connections ORDER BY position"
    ).fetchall()
    return [
        ConnectionSpec(
            connection_id=row["connection_id"],
            from_trip_id=row["from_trip_id"],
            to_trip_id=row["to_trip_id"],
            min_transfer_minutes=row["min_transfer_minutes"],
        )
        for row in rows
    ]


def _load_actuals(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT trip_id, minute FROM actual_departures ORDER BY trip_id"
    ).fetchall()
    return {row["trip_id"]: row["minute"] for row in rows}


def load_night(conn: sqlite3.Connection) -> Night | None:
    trips = _load_trips(conn)
    if not trips:
        return None
    return Night(
        trips=trips,
        connections=_load_connections(conn),
        actuals=_load_actuals(conn),
    )


def night_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM trips LIMIT 1").fetchone() is not None


def has_actuals(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM actual_departures LIMIT 1").fetchone() is not None
    )


def replace_night(
    conn: sqlite3.Connection,
    trips: Sequence[TripSpec],
    connections: Sequence[ConnectionSpec],
    rescues: Sequence[RescueSpec] = (),
) -> None:
    """整体替换班次与接驳（调用方保证事务与“实发保护”检查）。

    重录会一并清掉救援车、改签与占座，并把当晚版本号 +1，
    使任何在途改签批次的乐观校验失败、要求重试。
    """
    conn.execute("DELETE FROM rebookings")
    conn.execute("DELETE FROM rescues")
    conn.execute("DELETE FROM actual_departures")
    conn.execute("DELETE FROM connections")
    conn.execute("DELETE FROM trips")
    conn.executemany(
        "INSERT INTO trips (trip_id, planned_minute, latest_minute, position) "
        "VALUES (?, ?, ?, ?)",
        [
            (trip.trip_id, trip.planned_departure, trip.latest_departure, i)
            for i, trip in enumerate(trips)
        ],
    )
    conn.executemany(
        "INSERT INTO connections "
        "(connection_id, from_trip_id, to_trip_id, min_transfer_minutes, position) "
        "VALUES (?, ?, ?, ?, ?)",
        [
            (
                conn_spec.connection_id,
                conn_spec.from_trip_id,
                conn_spec.to_trip_id,
                conn_spec.min_transfer_minutes,
                i,
            )
            for i, conn_spec in enumerate(connections)
        ],
    )
    conn.executemany(
        "INSERT INTO rescues (rescue_id, departure_minute, seats, position) "
        "VALUES (?, ?, ?, ?)",
        [
            (rescue.rescue_id, rescue.departure_minute, rescue.seats, i)
            for i, rescue in enumerate(rescues)
        ],
    )
    _bump_night_version(conn)


def clear_night(conn: sqlite3.Connection) -> None:
    """清空当晚，同时清掉旧改签与占座，并推进版本号。"""
    conn.execute("DELETE FROM rebookings")
    conn.execute("DELETE FROM rescues")
    conn.execute("DELETE FROM actual_departures")
    conn.execute("DELETE FROM connections")
    conn.execute("DELETE FROM trips")
    _bump_night_version(conn)


def _bump_night_version(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO night_meta (id, version) VALUES (1, 1) "
        "ON CONFLICT(id) DO UPDATE SET version = version + 1"
    )


def get_night_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT version FROM night_meta WHERE id = 1").fetchone()
    return 0 if row is None else row["version"]


def load_rescues(conn: sqlite3.Connection) -> list[RescueSpec]:
    rows = conn.execute(
        "SELECT rescue_id, departure_minute, seats FROM rescues ORDER BY position"
    ).fetchall()
    return [
        RescueSpec(
            rescue_id=row["rescue_id"],
            departure_minute=row["departure_minute"],
            seats=row["seats"],
        )
        for row in rows
    ]


def load_rebookings(conn: sqlite3.Connection) -> list[RebookingRow]:
    rows = conn.execute(
        "SELECT group_id, connection_id, headcount, fingerprint, rescue_id, created_at "
        "FROM rebookings ORDER BY group_id"
    ).fetchall()
    return [
        RebookingRow(
            group_id=row["group_id"],
            connection_id=row["connection_id"],
            headcount=row["headcount"],
            fingerprint=row["fingerprint"],
            rescue_id=row["rescue_id"],
            created_at=row["created_at"],
        )
        for row in rows
    ]


def rescue_occupancy(conn: sqlite3.Connection) -> dict[str, int]:
    """每趟救援车已占用的座位（历史改签 + 同批重放组都在这张表里）。"""
    rows = conn.execute(
        "SELECT rescue_id, COALESCE(SUM(headcount), 0) AS used "
        "FROM rebookings GROUP BY rescue_id"
    ).fetchall()
    return {row["rescue_id"]: row["used"] for row in rows}


def insert_rebookings(
    conn: sqlite3.Connection, rows: Sequence[RebookingRow]
) -> None:
    conn.executemany(
        "INSERT INTO rebookings "
        "(group_id, connection_id, headcount, fingerprint, rescue_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                row.group_id,
                row.connection_id,
                row.headcount,
                row.fingerprint,
                row.rescue_id,
                row.created_at,
            )
            for row in rows
        ],
    )


def record_actual(conn: sqlite3.Connection, trip_id: str, minute: int) -> bool:
    """首次上报写入并返回 True；已有实发则不覆盖，返回 False。"""
    recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cur = conn.execute(
        "INSERT OR IGNORE INTO actual_departures (trip_id, minute, recorded_at) "
        "VALUES (?, ?, ?)",
        (trip_id, minute, recorded_at),
    )
    return cur.rowcount == 1


def get_actual(conn: sqlite3.Connection, trip_id: str) -> int | None:
    row = conn.execute(
        "SELECT minute FROM actual_departures WHERE trip_id = ?", (trip_id,)
    ).fetchone()
    return None if row is None else row["minute"]
