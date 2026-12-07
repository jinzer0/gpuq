"""SQLite (WAL) storage for the daemon (PLAN §14).

One connection shared by all daemon threads, guarded by ``Database.lock``. Writes go through
``Database.transaction()`` (``BEGIN IMMEDIATE``, re-entrant: nested use joins the outer
transaction). The DB file holds the submitted environment (secrets included) so it is created
with mode 0600; callers must never output raw env (always ``mask_env``).

Schema is versioned with ``PRAGMA user_version`` and ``MIGRATIONS``.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.contracts.models import (
    TERMINAL_STATES,
    GpuRef,
    Job,
    JobSpec,
    JobState,
    Reservation,
    RetryPolicy,
    can_transition,
)

log = logging.getLogger("gpuq.database")

MIGRATIONS: list[str] = [
    # ------------------------------------------------------------------ v1
    """
    CREATE TABLE jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        project TEXT NOT NULL,
        name TEXT,
        state TEXT NOT NULL,
        command TEXT NOT NULL,              -- JSON list
        cwd TEXT NOT NULL,
        env TEXT NOT NULL,                  -- JSON object, RAW (file mode 0600); mask on output
        gpus INTEGER NOT NULL,
        vram_mib INTEGER,                   -- declared per-GPU peak
        vram_auto INTEGER NOT NULL DEFAULT 0,
        margin REAL NOT NULL,               -- resolved margin
        host_pin TEXT,
        after_ok TEXT NOT NULL DEFAULT '[]',
        urgent INTEGER NOT NULL DEFAULT 0,
        retry_policy TEXT NOT NULL,         -- JSON {oom_retry,max_oom_retries,multiplier}
        retry_count INTEGER NOT NULL DEFAULT 0,
        idempotency_key TEXT,
        spec_hash TEXT,
        profile_key TEXT,
        git_head TEXT,
        git_dirty INTEGER,
        submitted_at REAL NOT NULL,
        pending_since REAL,
        started_at REAL,
        finished_at REAL,
        exit_code INTEGER,
        estimated_peak_mib INTEGER NOT NULL,
        reserved_mib_per_gpu INTEGER NOT NULL,
        observed_peak_vram_mib INTEGER,
        state_uncertain INTEGER NOT NULL DEFAULT 0,
        host_unreachable INTEGER NOT NULL DEFAULT 0,
        failure_reason TEXT,
        boot_id TEXT,
        attempt INTEGER NOT NULL DEFAULT 0, -- incremented at every reservation
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        launched_at REAL,
        launch_pid INTEGER,
        last_oom TEXT,                      -- JSON {at, observed_peak_mib, reserved_mib, excerpt}
        last_stderr_tail TEXT               -- JSON list of lines
    );
    CREATE INDEX idx_jobs_state ON jobs(state);
    CREATE INDEX idx_jobs_project ON jobs(project);
    CREATE UNIQUE INDEX idx_jobs_idem ON jobs(project, idempotency_key)
        WHERE idempotency_key IS NOT NULL;

    CREATE TABLE gpu_reservations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id INTEGER NOT NULL REFERENCES jobs(id),
        attempt INTEGER NOT NULL,
        host TEXT NOT NULL,
        gpu_index INTEGER NOT NULL,
        reserved_mib INTEGER NOT NULL,
        current_mib INTEGER NOT NULL DEFAULT 0,
        peak_mib INTEGER NOT NULL DEFAULT 0,
        reserved_at REAL NOT NULL,
        released_at REAL,
        release_reason TEXT
    );
    CREATE INDEX idx_resv_job ON gpu_reservations(job_id);
    CREATE INDEX idx_resv_active ON gpu_reservations(released_at);
    -- a job can hold at most one active reservation per GPU (no double reservations)
    CREATE UNIQUE INDEX idx_resv_unique_active ON gpu_reservations(job_id, host, gpu_index)
        WHERE released_at IS NULL;

    CREATE TABLE vram_profiles (
        project TEXT NOT NULL,
        profile_key TEXT NOT NULL,
        gpu_model TEXT NOT NULL,
        gpu_count INTEGER NOT NULL,
        peak_vram_mib INTEGER,              -- max peak over SUCCESSFUL runs
        average_vram_mib INTEGER,           -- mean of per-run peaks over successful runs
        oom_peak_vram_mib INTEGER,          -- lower bound from OOM runs, kept separate
        successful_runs INTEGER NOT NULL DEFAULT 0,
        oom_count INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL,
        PRIMARY KEY (project, profile_key, gpu_model, gpu_count)
    );

    CREATE TABLE job_processes (
        job_id INTEGER NOT NULL REFERENCES jobs(id),
        host TEXT NOT NULL,
        gpu_index INTEGER NOT NULL,
        pid INTEGER NOT NULL,
        start_time INTEGER,
        used_mib INTEGER NOT NULL,
        last_seen_at REAL NOT NULL,
        PRIMARY KEY (job_id, host, gpu_index, pid)
    );

    CREATE TABLE job_dependencies (
        job_id INTEGER NOT NULL REFERENCES jobs(id),
        depends_on INTEGER NOT NULL,
        PRIMARY KEY (job_id, depends_on)
    );
    CREATE INDEX idx_deps_on ON job_dependencies(depends_on);

    CREATE TABLE job_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        job_id INTEGER NOT NULL,
        at REAL NOT NULL,
        type TEXT NOT NULL,
        from_state TEXT,
        to_state TEXT,
        message TEXT
    );
    CREATE INDEX idx_events_job ON job_events(job_id);

    CREATE TABLE gpu_metrics (
        ts REAL NOT NULL,
        host TEXT NOT NULL,
        gpu_index INTEGER NOT NULL,
        ok INTEGER NOT NULL,
        total_mib INTEGER NOT NULL,
        used_mib INTEGER NOT NULL,
        managed_used_mib INTEGER NOT NULL,
        reserved_mib INTEGER NOT NULL,
        pending_reservation_mib INTEGER NOT NULL,
        effective_free_mib INTEGER NOT NULL
    );
    CREATE INDEX idx_metrics_ts ON gpu_metrics(ts);

    CREATE TABLE kv (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    """,
]

# jobs columns that callers may update through ``update_fields`` / ``transition``.
_UPDATABLE = frozenset(
    {
        "name",
        "vram_mib",
        "vram_auto",
        "margin",
        "urgent",
        "retry_count",
        "pending_since",
        "started_at",
        "finished_at",
        "exit_code",
        "estimated_peak_mib",
        "reserved_mib_per_gpu",
        "observed_peak_vram_mib",
        "state_uncertain",
        "host_unreachable",
        "failure_reason",
        "boot_id",
        "cancel_requested",
        "launched_at",
        "launch_pid",
        "last_oom",
        "last_stderr_tail",
    }
)
_JSON_FIELDS = frozenset({"last_oom", "last_stderr_tail"})
_BOOL_FIELDS = frozenset({"vram_auto", "urgent", "state_uncertain", "host_unreachable"})

_ORDERS = {
    "id_asc": "id ASC",
    "id_desc": "id DESC",
    "submitted_asc": "submitted_at ASC, id ASC",
    "finished_desc": "finished_at DESC, id DESC",
}


class Database:
    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = os.fspath(path)
        parent = os.path.dirname(self.path) or "."
        os.makedirs(parent, mode=0o700, exist_ok=True)
        if not os.path.exists(self.path):
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
            os.close(fd)
        try:
            os.chmod(self.path, 0o600)
        except OSError:  # pragma: no cover
            log.warning("cannot chmod %s", self.path)
        self.lock = threading.RLock()
        self._depth = 0
        self.conn = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None, timeout=30.0
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self._migrate()

    # ------------------------------------------------------------------ plumbing
    def _migrate(self) -> None:
        with self.lock:
            current = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if current > len(MIGRATIONS):
                raise GpuqError(
                    ErrorCode.CONFIG_ERROR,
                    f"database schema v{current} is newer than this gpuq (v{len(MIGRATIONS)})",
                    hint="upgrade gpuq or use a different storage.database path",
                )
            for version, script in enumerate(MIGRATIONS[current:], start=current + 1):
                self.conn.executescript("BEGIN IMMEDIATE;\n" + script + "\nCOMMIT;")
                self.conn.execute(f"PRAGMA user_version = {version}")

    @property
    def schema_version(self) -> int:
        with self.lock:
            return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    def close(self) -> None:
        with self.lock:
            try:
                self.conn.close()
            except sqlite3.Error:  # pragma: no cover
                pass

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            if self._depth:
                self._depth += 1
                try:
                    yield self.conn
                finally:
                    self._depth -= 1
                return
            self.conn.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")
            finally:
                self._depth = 0

    def query(self, sql: str, args: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, tuple(args)).fetchall()

    def query_one(self, sql: str, args: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self.lock:
            return self.conn.execute(sql, tuple(args)).fetchone()

    def execute(self, sql: str, args: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self.lock:
            return self.conn.execute(sql, tuple(args))

    def integrity_ok(self) -> bool:
        row = self.query_one("PRAGMA quick_check")
        return bool(row) and row[0] == "ok"

    # ------------------------------------------------------------------ kv
    def kv_get(self, key: str) -> str | None:
        row = self.query_one("SELECT value FROM kv WHERE key=?", (key,))
        return row["value"] if row else None

    def kv_set(self, key: str, value: str) -> None:
        self.execute("INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)", (key, value))

    # ------------------------------------------------------------------ jobs: read
    @staticmethod
    def _row_to_job(row: sqlite3.Row, assigned: tuple[GpuRef, ...]) -> Job:
        rp = json.loads(row["retry_policy"])
        spec = JobSpec(
            command=tuple(json.loads(row["command"])),
            cwd=row["cwd"],
            env=json.loads(row["env"]),
            project=row["project"],
            name=row["name"],
            gpus=row["gpus"],
            vram_mib=row["vram_mib"],
            vram_auto=bool(row["vram_auto"]),
            margin=row["margin"],
            host=row["host_pin"],
            after_ok=tuple(json.loads(row["after_ok"])),
            urgent=bool(row["urgent"]),
            retry=RetryPolicy(
                oom_retry=bool(rp.get("oom_retry", True)),
                max_oom_retries=int(rp.get("max_oom_retries", 1)),
                multiplier=float(rp.get("multiplier", 1.25)),
            ),
            idempotency_key=row["idempotency_key"],
            profile_key=row["profile_key"],
            git_head=row["git_head"],
            git_dirty=None if row["git_dirty"] is None else bool(row["git_dirty"]),
        )
        return Job(
            id=row["id"],
            spec=spec,
            state=JobState(row["state"]),
            submitted_at=row["submitted_at"],
            estimated_peak_mib=row["estimated_peak_mib"],
            margin=row["margin"],
            reserved_mib_per_gpu=row["reserved_mib_per_gpu"],
            pending_since=row["pending_since"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            exit_code=row["exit_code"],
            assigned=assigned,
            retry_count=row["retry_count"],
            observed_peak_mib=row["observed_peak_vram_mib"],
            urgent=bool(row["urgent"]),
            state_uncertain=bool(row["state_uncertain"]),
            host_unreachable=bool(row["host_unreachable"]),
            failure_reason=row["failure_reason"],
        )

    def _assigned_map(self, job_ids: Sequence[int]) -> dict[int, tuple[GpuRef, ...]]:
        out: dict[int, list[GpuRef]] = {}
        ids = list(job_ids)
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self.query(
                "SELECT r.job_id, r.host, r.gpu_index FROM gpu_reservations r "
                "JOIN jobs j ON j.id = r.job_id AND r.attempt = j.attempt "
                f"WHERE r.job_id IN ({marks}) ORDER BY r.host, r.gpu_index",
                chunk,
            )
            for r in rows:
                out.setdefault(r["job_id"], []).append(GpuRef(r["host"], r["gpu_index"]))
        return {k: tuple(v) for k, v in out.items()}

    def get_job(self, job_id: int) -> Job | None:
        row = self.query_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if row is None:
            return None
        return self._row_to_job(row, self._assigned_map([job_id]).get(job_id, ()))

    def get_jobs(self, job_ids: Iterable[int]) -> dict[int, Job]:
        ids = list(dict.fromkeys(job_ids))
        out: dict[int, Job] = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            rows = self.query(f"SELECT * FROM jobs WHERE id IN ({marks})", chunk)
            amap = self._assigned_map([r["id"] for r in rows])
            for r in rows:
                out[r["id"]] = self._row_to_job(r, amap.get(r["id"], ()))
        return out

    def list_jobs(
        self,
        *,
        states: Iterable[JobState] | None = None,
        project: str | None = None,
        limit: int | None = None,
        order: str = "id_asc",
        finished_after: float | None = None,
        finished_before: float | None = None,
    ) -> list[Job]:
        where: list[str] = []
        args: list[Any] = []
        if states is not None:
            sl = [s.value for s in states]
            if not sl:
                return []
            where.append(f"state IN ({','.join('?' * len(sl))})")
            args += sl
        if project is not None:
            where.append("project = ?")
            args.append(project)
        if finished_after is not None:
            where.append("finished_at >= ?")
            args.append(finished_after)
        if finished_before is not None:
            where.append("finished_at < ?")
            args.append(finished_before)
        sql = "SELECT * FROM jobs"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY " + _ORDERS[order]
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit))
        rows = self.query(sql, args)
        amap = self._assigned_map([r["id"] for r in rows])
        return [self._row_to_job(r, amap.get(r["id"], ())) for r in rows]

    def get_extra(self, job_id: int) -> dict[str, Any]:
        """Columns that are not part of the ``Job`` contract."""
        row = self.query_one(
            "SELECT attempt, cancel_requested, launched_at, boot_id, launch_pid, last_oom, "
            "last_stderr_tail, spec_hash FROM jobs WHERE id=?",
            (job_id,),
        )
        if row is None:
            return {}
        return {
            "attempt": row["attempt"],
            "cancel_requested": bool(row["cancel_requested"]),
            "launched_at": row["launched_at"],
            "boot_id": row["boot_id"],
            "launch_pid": row["launch_pid"],
            "last_oom": json.loads(row["last_oom"]) if row["last_oom"] else None,
            "last_stderr_tail": (
                json.loads(row["last_stderr_tail"]) if row["last_stderr_tail"] else []
            ),
            "spec_hash": row["spec_hash"],
        }

    def max_job_id(self) -> int:
        row = self.query_one("SELECT COALESCE(MAX(id), 0) AS m FROM jobs")
        seq = self.query_one("SELECT seq FROM sqlite_sequence WHERE name='jobs'")
        return max(int(row["m"]), int(seq["seq"]) if seq else 0)

    def find_by_idempotency(self, project: str, key: str) -> tuple[Job, str | None] | None:
        row = self.query_one(
            "SELECT * FROM jobs WHERE project=? AND idempotency_key=?", (project, key)
        )
        if row is None:
            return None
        assigned = self._assigned_map([row["id"]]).get(row["id"], ())
        return self._row_to_job(row, assigned), row["spec_hash"]

    def count_by_state(self) -> dict[str, int]:
        return {
            r["state"]: r["n"]
            for r in self.query("SELECT state, COUNT(*) AS n FROM jobs GROUP BY state")
        }

    # ------------------------------------------------------------------ jobs: write
    def insert_job(
        self,
        spec: JobSpec,
        *,
        state: JobState,
        estimated_peak_mib: int,
        margin: float,
        reserved_mib: int,
        now: float,
        spec_hash: str | None = None,
    ) -> int:
        rp = {
            "oom_retry": spec.retry.oom_retry,
            "max_oom_retries": spec.retry.max_oom_retries,
            "multiplier": spec.retry.multiplier,
        }
        with self.transaction() as c:
            cur = c.execute(
                "INSERT INTO jobs (project, name, state, command, cwd, env, gpus, vram_mib, "
                "vram_auto, margin, host_pin, after_ok, urgent, retry_policy, idempotency_key, "
                "spec_hash, profile_key, git_head, git_dirty, submitted_at, pending_since, "
                "estimated_peak_mib, reserved_mib_per_gpu) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    spec.project,
                    spec.name,
                    state.value,
                    json.dumps(list(spec.command)),
                    spec.cwd,
                    json.dumps(spec.env),
                    spec.gpus,
                    spec.vram_mib,
                    int(spec.vram_auto),
                    margin,
                    spec.host,
                    json.dumps(list(spec.after_ok)),
                    int(spec.urgent),
                    json.dumps(rp),
                    spec.idempotency_key,
                    spec_hash,
                    spec.profile_key,
                    spec.git_head,
                    None if spec.git_dirty is None else int(spec.git_dirty),
                    now,
                    now,
                    estimated_peak_mib,
                    reserved_mib,
                ),
            )
            job_id = int(cur.lastrowid)  # type: ignore[arg-type]
            for dep in spec.after_ok:
                c.execute(
                    "INSERT OR IGNORE INTO job_dependencies(job_id, depends_on) VALUES (?, ?)",
                    (job_id, dep),
                )
            self.add_event(job_id, now, "submitted", None, state.value, None)
            if spec.urgent:
                self.add_event(job_id, now, "urgent", None, None, "submitted with --urgent")
        return job_id

    def update_fields(self, job_id: int, **fields: Any) -> None:
        if not fields:
            return
        sets, args = self._field_sql(fields)
        with self.transaction() as c:
            c.execute(f"UPDATE jobs SET {sets} WHERE id=?", [*args, job_id])

    @staticmethod
    def _field_sql(fields: dict[str, Any]) -> tuple[str, list[Any]]:
        sets: list[str] = []
        args: list[Any] = []
        for k, v in fields.items():
            if k not in _UPDATABLE:
                raise ValueError(f"column {k!r} is not updatable")
            if k in _JSON_FIELDS and v is not None:
                v = json.dumps(v)
            elif k in _BOOL_FIELDS and v is not None:
                v = int(bool(v))
            sets.append(f"{k}=?")
            args.append(v)
        return ", ".join(sets), args

    def transition(
        self,
        job_id: int,
        new_state: JobState,
        now: float,
        *,
        message: str | None = None,
        event_type: str = "state",
        expect: Iterable[JobState] | None = None,
        **fields: Any,
    ) -> Job:
        """Validated state change + event (+ column updates) in one transaction."""
        with self.transaction() as c:
            row = c.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise GpuqError(ErrorCode.JOB_NOT_FOUND, f"job {job_id} not found")
            old = JobState(row["state"])
            if expect is not None and old not in set(expect):
                raise GpuqError(
                    ErrorCode.INVALID_STATE, f"job {job_id} is {old.value}, expected {expect}"
                )
            if old != new_state and not can_transition(old, new_state):
                raise GpuqError(
                    ErrorCode.INVALID_STATE,
                    f"job {job_id}: transition {old.value} -> {new_state.value} is not allowed",
                )
            sets, args = self._field_sql(fields)
            sql = "UPDATE jobs SET state=?" + (", " + sets if sets else "") + " WHERE id=?"
            c.execute(sql, [new_state.value, *args, job_id])
            self.add_event(job_id, now, event_type, old.value, new_state.value, message)
        job = self.get_job(job_id)
        assert job is not None
        return job

    # ------------------------------------------------------------------ reservations
    def _insert_reservation(
        self, job_id: int, attempt: int, gpu: GpuRef, reserved_mib: int, now: float
    ) -> None:
        self.conn.execute(
            "INSERT INTO gpu_reservations (job_id, attempt, host, gpu_index, reserved_mib, "
            "reserved_at) VALUES (?,?,?,?,?,?)",
            (job_id, attempt, gpu.host, gpu.index, reserved_mib, now),
        )

    def reserve(self, job_id: int, gpus: Sequence[GpuRef], reserved_mib: int, now: float) -> Job:
        """Atomic reservation: all GPUs' rows + PENDING->RESERVED commit together, or nothing."""
        if not gpus or len(set(gpus)) != len(gpus):
            raise ValueError("reserve needs a non-empty list of distinct GPUs")
        with self.transaction() as c:
            row = c.execute("SELECT attempt FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise GpuqError(ErrorCode.JOB_NOT_FOUND, f"job {job_id} not found")
            attempt = int(row["attempt"]) + 1
            self.transition(
                job_id,
                JobState.RESERVED,
                now,
                message="reserved "
                + ",".join(str(g) for g in gpus)
                + f" ({reserved_mib} MiB each)",
                event_type="reserved",
                expect=[JobState.PENDING],
                reserved_mib_per_gpu=reserved_mib,
            )
            c.execute("UPDATE jobs SET attempt=? WHERE id=?", (attempt, job_id))
            for g in gpus:
                self._insert_reservation(job_id, attempt, g, reserved_mib, now)
        job = self.get_job(job_id)
        assert job is not None
        return job

    def release_reservations(self, job_id: int, now: float, reason: str | None = None) -> int:
        with self.transaction() as c:
            cur = c.execute(
                "UPDATE gpu_reservations SET released_at=?, release_reason=? "
                "WHERE job_id=? AND released_at IS NULL",
                (now, reason, job_id),
            )
            return cur.rowcount

    def active_reservations(self) -> list[Reservation]:
        rows = self.query(
            "SELECT job_id, host, gpu_index, reserved_mib, current_mib, peak_mib "
            "FROM gpu_reservations WHERE released_at IS NULL ORDER BY job_id, host, gpu_index"
        )
        return [
            Reservation(
                job_id=r["job_id"],
                gpu=GpuRef(r["host"], r["gpu_index"]),
                reserved_mib=r["reserved_mib"],
                current_mib=r["current_mib"],
                peak_mib=r["peak_mib"],
            )
            for r in rows
        ]

    def job_reservations(self, job_id: int, *, active_only: bool = False) -> list[Reservation]:
        sql = (
            "SELECT r.job_id, r.host, r.gpu_index, r.reserved_mib, r.current_mib, r.peak_mib "
            "FROM gpu_reservations r JOIN jobs j ON j.id=r.job_id AND r.attempt=j.attempt "
            "WHERE r.job_id=?"
        )
        if active_only:
            sql += " AND r.released_at IS NULL"
        rows = self.query(sql + " ORDER BY r.host, r.gpu_index", (job_id,))
        return [
            Reservation(
                r["job_id"],
                GpuRef(r["host"], r["gpu_index"]),
                r["reserved_mib"],
                r["current_mib"],
                r["peak_mib"],
            )
            for r in rows
        ]

    def set_usage(self, job_id: int, gpu: GpuRef, current_mib: int, peak_mib: int) -> None:
        self.execute(
            "UPDATE gpu_reservations SET current_mib=?, peak_mib=? "
            "WHERE job_id=? AND host=? AND gpu_index=? AND released_at IS NULL",
            (current_mib, peak_mib, job_id, gpu.host, gpu.index),
        )

    def previous_hosts(self, job_id: int, before_attempt: int) -> list[str]:
        """Hosts that ran earlier attempts of a job (for cleanup before a relaunch)."""
        rows = self.query(
            "SELECT DISTINCT host FROM gpu_reservations WHERE job_id=? AND attempt<?",
            (job_id, before_attempt),
        )
        return [r["host"] for r in rows]

    def dependency_hosts(self, job_ids: Iterable[int]) -> dict[int, str]:
        amap = self._assigned_map(list(job_ids))
        return {jid: refs[0].host for jid, refs in amap.items() if refs}

    # ------------------------------------------------------------------ events / processes
    def add_event(
        self,
        job_id: int,
        at: float,
        type_: str,
        from_state: str | None,
        to_state: str | None,
        message: str | None,
    ) -> None:
        self.execute(
            "INSERT INTO job_events (job_id, at, type, from_state, to_state, message) "
            "VALUES (?,?,?,?,?,?)",
            (job_id, at, type_, from_state, to_state, message),
        )

    def events(self, job_id: int) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM job_events WHERE job_id=? ORDER BY id", (job_id,))

    def has_event(self, job_id: int, type_: str, message_like: str | None = None) -> bool:
        sql = "SELECT 1 FROM job_events WHERE job_id=? AND type=?"
        args: list[Any] = [job_id, type_]
        if message_like is not None:
            sql += " AND message LIKE ?"
            args.append(message_like)
        return self.query_one(sql + " LIMIT 1", args) is not None

    def upsert_process(
        self,
        job_id: int,
        gpu: GpuRef,
        pid: int,
        start_time: int | None,
        used_mib: int,
        now: float,
    ) -> None:
        self.execute(
            "INSERT OR REPLACE INTO job_processes (job_id, host, gpu_index, pid, start_time, "
            "used_mib, last_seen_at) VALUES (?,?,?,?,?,?,?)",
            (job_id, gpu.host, gpu.index, pid, start_time, used_mib, now),
        )

    # ------------------------------------------------------------------ profiles
    def get_profile(
        self, project: str, key: str, gpu_model: str, gpu_count: int
    ) -> dict[str, Any] | None:
        row = self.query_one(
            "SELECT * FROM vram_profiles WHERE project=? AND profile_key=? AND gpu_model=? "
            "AND gpu_count=?",
            (project, key, gpu_model, gpu_count),
        )
        return dict(row) if row else None

    def find_profiles(
        self, project: str, key: str, gpu_models: Iterable[str], gpu_count: int
    ) -> list[dict[str, Any]]:
        models = list(gpu_models)
        if not models:
            return []
        marks = ",".join("?" * len(models))
        rows = self.query(
            "SELECT * FROM vram_profiles WHERE project=? AND profile_key=? AND gpu_count=? "
            f"AND gpu_model IN ({marks})",
            [project, key, gpu_count, *models],
        )
        return [dict(r) for r in rows]

    def list_profiles(self, project: str | None = None) -> list[dict[str, Any]]:
        if project is None:
            rows = self.query(
                "SELECT * FROM vram_profiles ORDER BY project, profile_key, gpu_model, gpu_count"
            )
        else:
            rows = self.query(
                "SELECT * FROM vram_profiles WHERE project=? "
                "ORDER BY profile_key, gpu_model, gpu_count",
                (project,),
            )
        return [dict(r) for r in rows]

    def put_profile(self, project: str, key: str, gpu_model: str, gpu_count: int, **vals: Any):
        allowed = {
            "peak_vram_mib",
            "average_vram_mib",
            "oom_peak_vram_mib",
            "successful_runs",
            "oom_count",
            "updated_at",
        }
        bad = set(vals) - allowed
        if bad:
            raise ValueError(f"unknown profile columns {bad}")
        with self.transaction() as c:
            c.execute(
                "INSERT OR IGNORE INTO vram_profiles (project, profile_key, gpu_model, "
                "gpu_count, updated_at) VALUES (?,?,?,?,0)",
                (project, key, gpu_model, gpu_count),
            )
            if vals:
                sets = ", ".join(f"{k}=?" for k in vals)
                c.execute(
                    f"UPDATE vram_profiles SET {sets} WHERE project=? AND profile_key=? "
                    "AND gpu_model=? AND gpu_count=?",
                    [*vals.values(), project, key, gpu_model, gpu_count],
                )

    # ------------------------------------------------------------------ metrics
    def insert_metrics(self, rows: Sequence[tuple[Any, ...]]) -> None:
        with self.transaction() as c:
            c.executemany(
                "INSERT INTO gpu_metrics (ts, host, gpu_index, ok, total_mib, used_mib, "
                "managed_used_mib, reserved_mib, pending_reservation_mib, effective_free_mib) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                rows,
            )

    def prune_metrics(self, before_ts: float) -> int:
        with self.transaction() as c:
            return c.execute("DELETE FROM gpu_metrics WHERE ts < ?", (before_ts,)).rowcount

    # ------------------------------------------------------------------ cleanup
    def deletable_jobs(self, finished_before: float) -> list[int]:
        """Terminal jobs finished before the cutoff that no live job still depends on."""
        terminal = ",".join(f"'{s.value}'" for s in TERMINAL_STATES)
        rows = self.query(
            f"SELECT id FROM jobs WHERE state IN ({terminal}) AND finished_at IS NOT NULL "
            "AND finished_at < ? AND NOT EXISTS ("
            "  SELECT 1 FROM job_dependencies d JOIN jobs x ON x.id = d.job_id "
            f"  WHERE d.depends_on = jobs.id AND x.state NOT IN ({terminal})) "
            "ORDER BY id",
            (finished_before,),
        )
        return [r["id"] for r in rows]

    def delete_job(self, job_id: int) -> None:
        """Delete a job's rows (jobs, events, processes, reservations, dependencies).
        ``vram_profiles`` are never touched."""
        with self.transaction() as c:
            for table in ("job_events", "job_processes", "gpu_reservations", "job_dependencies"):
                c.execute(f"DELETE FROM {table} WHERE job_id=?", (job_id,))
            c.execute("DELETE FROM jobs WHERE id=?", (job_id,))
