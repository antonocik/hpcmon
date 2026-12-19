"""SQLite persistence for job history, metric samples and log events."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
import time
from typing import Iterable, Sequence

from .models import Job

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    user            TEXT NOT NULL,
    partition       TEXT NOT NULL,
    state           TEXT NOT NULL,
    submit_time     REAL NOT NULL,
    start_time      REAL,
    end_time        REAL,
    nodes_requested INTEGER NOT NULL,
    cpus            INTEGER NOT NULL,
    gpus            INTEGER NOT NULL,
    mem_req_mb      INTEGER NOT NULL,
    time_limit_s    INTEGER NOT NULL,
    exit_code       INTEGER,
    progress        REAL NOT NULL,
    log_format      TEXT,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_state  ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_submit ON jobs(submit_time);

CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    job_id   TEXT,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    message  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);

CREATE TABLE IF NOT EXISTS cluster_samples (
    ts       REAL PRIMARY KEY,
    running  INTEGER NOT NULL,
    pending  INTEGER NOT NULL,
    cpu_pct  REAL NOT NULL,
    mem_gb   REAL NOT NULL,
    gpu_pct  REAL NOT NULL,
    power_kw REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS job_samples (
    job_id     TEXT NOT NULL,
    ts         REAL NOT NULL,
    cpu_pct    REAL NOT NULL,
    mem_mb     REAL NOT NULL,
    gpu_pct    REAL NOT NULL,
    gpu_mem_mb REAL NOT NULL,
    progress   REAL NOT NULL,
    PRIMARY KEY (job_id, ts)
);
"""

MAX_EVENTS = 5000


class Store:
    """Thread-safe SQLite wrapper (WAL mode, single writer lock)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(SCHEMA)
            self._db.commit()

    # -- jobs -----------------------------------------------------------
    def upsert_jobs(self, jobs: Iterable[Job], now: float | None = None) -> None:
        now = now or time.time()
        rows = [
            (
                j.job_id,
                j.name,
                j.user,
                j.partition,
                j.state.value,
                j.submit_time,
                j.start_time,
                j.end_time,
                j.nodes_requested,
                j.cpus,
                j.gpus,
                j.mem_req_mb,
                j.time_limit_s,
                j.exit_code,
                j.progress,
                j.log_format,
                now,
            )
            for j in jobs
        ]
        if not rows:
            return
        with self._lock:
            self._db.executemany(
                """INSERT INTO jobs (job_id, name, user, partition, state, submit_time,
                       start_time, end_time, nodes_requested, cpus, gpus, mem_req_mb,
                       time_limit_s, exit_code, progress, log_format, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(job_id) DO UPDATE SET
                       state=excluded.state, start_time=excluded.start_time,
                       end_time=excluded.end_time, exit_code=excluded.exit_code,
                       progress=excluded.progress, log_format=excluded.log_format,
                       updated_at=excluded.updated_at""",
                rows,
            )
            self._db.commit()

    def jobs(
        self,
        states: Sequence[str] | None = None,
        search: str | None = None,
        limit: int = 200,
    ) -> list[dict]:
        query = "SELECT * FROM jobs"
        clauses: list[str] = []
        params: list[object] = []
        if states:
            clauses.append(f"state IN ({','.join('?' for _ in states)})")
            params.extend(states)
        if search:
            clauses.append("(name LIKE ? OR job_id LIKE ? OR user LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY submit_time DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            return [dict(row) for row in self._db.execute(query, params)]

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row else None

    def job_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute(
                "SELECT state, COUNT(*) AS n FROM jobs GROUP BY state"
            ).fetchall()
        return {row["state"]: row["n"] for row in rows}

    # -- events ---------------------------------------------------------
    def add_event(
        self,
        job_id: str | None,
        severity: str,
        message: str,
        category: str = "log",
        ts: float | None = None,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO events (ts, job_id, severity, category, message)"
                " VALUES (?,?,?,?,?)",
                (ts or time.time(), job_id, severity, category, message),
            )
            self._db.commit()

    def recent_events(self, limit: int = 60, since: float | None = None) -> list[dict]:
        query = "SELECT * FROM events"
        params: list[object] = []
        if since is not None:
            query += " WHERE ts > ?"
            params.append(since)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._db.execute(query, params).fetchall()
        return [dict(row) for row in reversed(rows)]

    def events_for_job(self, job_id: str, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM events WHERE job_id = ? ORDER BY id DESC LIMIT ?",
                (job_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    # -- samples --------------------------------------------------------
    def insert_cluster_sample(
        self,
        ts: float,
        running: int,
        pending: int,
        cpu_pct: float,
        mem_gb: float,
        gpu_pct: float,
        power_kw: float,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO cluster_samples"
                " (ts, running, pending, cpu_pct, mem_gb, gpu_pct, power_kw)"
                " VALUES (?,?,?,?,?,?,?)",
                (ts, running, pending, cpu_pct, mem_gb, gpu_pct, power_kw),
            )
            self._db.commit()

    def insert_job_sample(
        self,
        job_id: str,
        ts: float,
        cpu_pct: float,
        mem_mb: float,
        gpu_pct: float,
        gpu_mem_mb: float,
        progress: float,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO job_samples"
                " (job_id, ts, cpu_pct, mem_mb, gpu_pct, gpu_mem_mb, progress)"
                " VALUES (?,?,?,?,?,?,?)",
                (job_id, ts, cpu_pct, mem_mb, gpu_pct, gpu_mem_mb, progress),
            )
            self._db.commit()

    def cluster_history(self, minutes: float = 60, max_points: int = 240) -> list[dict]:
        since = time.time() - minutes * 60
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM cluster_samples WHERE ts >= ? ORDER BY ts", (since,)
            ).fetchall()
        stride = max(1, len(rows) // max_points)
        return [dict(row) for row in rows[::stride]]

    def job_history(self, job_id: str, limit: int = 300) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM job_samples WHERE job_id = ? ORDER BY ts DESC LIMIT ?",
                (job_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    # -- maintenance ----------------------------------------------------
    def prune(self, retention_hours: float = 24.0) -> None:
        cutoff = time.time() - retention_hours * 3600
        with self._lock:
            self._db.execute("DELETE FROM cluster_samples WHERE ts < ?", (cutoff,))
            self._db.execute("DELETE FROM job_samples WHERE ts < ?", (cutoff,))
            self._db.execute("DELETE FROM events WHERE ts < ?", (cutoff,))
            self._db.execute(
                "DELETE FROM events WHERE id NOT IN"
                " (SELECT id FROM events ORDER BY id DESC LIMIT ?)",
                (MAX_EVENTS,),
            )
            self._db.execute(
                "DELETE FROM jobs WHERE state NOT IN ('RUNNING','PENDING')"
                " AND end_time IS NOT NULL AND end_time < ?",
                (cutoff,),
            )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
