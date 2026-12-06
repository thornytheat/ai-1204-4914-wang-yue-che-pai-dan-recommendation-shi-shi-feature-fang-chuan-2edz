"""SQLite WAL state store, deterministic fingerprinting, policy loader, and atomic JSON export."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

FEATURE_ORDER: tuple[str, ...] = (
    "surge_ratio",
    "driver_wait_sec",
    "pickup_eta_sec",
    "supply_demand_gap",
    "cruising_speed_kmh",
)


def project_root_dir() -> Path:
    """Resolve the repository root relative to this source file."""
    return Path(__file__).resolve().parents[3]


DEFAULT_POLICY_PATH: Path = project_root_dir() / "configs" / "ride_feature_policy.json"


def canonical_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over JSON-serializable payloads."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_policy(policy_path: str | Path | None = None) -> dict[str, Any]:
    """Load the runtime feature engineering policy JSON with environment fallback."""
    env_override = os.environ.get("RIDE_FEATURES_POLICY")
    target = Path(policy_path) if policy_path is not None else (
        Path(env_override) if env_override else DEFAULT_POLICY_PATH
    )
    if not target.is_file():
        raise FileNotFoundError(f"Feature policy configuration not found: {target}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Policy configuration must deserialize to a JSON object.")
    return raw


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Atomically write formatted JSON using temporary file + fsync + os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dest


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS zone_watermarks (
    zone_id TEXT PRIMARY KEY,
    watermark_ts REAL NOT NULL,
    allowed_lateness_sec REAL NOT NULL,
    last_event_id TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS quarantined_pings (
    quarantine_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    zone_id TEXT NOT NULL,
    driver_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    event_ts REAL NOT NULL,
    ingest_ts REAL NOT NULL,
    watermark_ts REAL NOT NULL,
    lateness_sec REAL NOT NULL,
    reason_code TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    recorded_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_quarantined_zone_reason
    ON quarantined_pings(zone_id, reason_code);

CREATE TABLE IF NOT EXISTS transform_versions (
    version_id TEXT PRIMARY KEY,
    family TEXT NOT NULL,
    code_version TEXT NOT NULL,
    effective_from REAL NOT NULL,
    effective_to REAL NOT NULL,
    config_fingerprint TEXT NOT NULL,
    params_json TEXT NOT NULL,
    upstream_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transform_family_window
    ON transform_versions(family, effective_from, effective_to);

CREATE TABLE IF NOT EXISTS feature_cache_meta (
    cache_key TEXT PRIMARY KEY,
    zone_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    window_start REAL NOT NULL,
    window_end REAL NOT NULL,
    valid_event_count INTEGER NOT NULL,
    stats_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS lineage_runs (
    run_id TEXT PRIMARY KEY,
    stream_id TEXT NOT NULL,
    request_cutoff_ts REAL NOT NULL,
    active_version_id TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    ingested_total INTEGER NOT NULL,
    valid_encoded INTEGER NOT NULL,
    quarantined_late INTEGER NOT NULL,
    future_blocked INTEGER NOT NULL,
    out_of_window INTEGER NOT NULL,
    conservation_ok INTEGER NOT NULL,
    manifest_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


class WatermarkWalStore:
    """Thread-safe SQLite WAL persistence layer shared by all feature subsystems."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._raw_path = str(db_path)
        self._is_memory = self._raw_path == ":memory:"
        self._lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None
        if not self._is_memory:
            Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = self._open_connection()
        self.initialize_schema()

    @property
    def db_path(self) -> str:
        return self._raw_path

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._raw_path,
            timeout=15.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 15000;")
        return conn

    @contextlib.contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._is_memory:
                assert self._memory_conn is not None
                try:
                    yield self._memory_conn
                    self._memory_conn.commit()
                except Exception:
                    self._memory_conn.rollback()
                    raise
            else:
                conn = self._open_connection()
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
                finally:
                    conn.close()

    def initialize_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def journal_mode(self) -> str:
        with self.connection() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def table_counts(self) -> dict[str, int]:
        tables = (
            "zone_watermarks",
            "quarantined_pings",
            "transform_versions",
            "feature_cache_meta",
            "lineage_runs",
        )
        counts: dict[str, int] = {}
        with self.connection() as conn:
            for table in tables:
                row = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
                counts[table] = int(row["c"]) if row else 0
        return counts

    def close(self) -> None:
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    @staticmethod
    def now_ts() -> float:
        return round(time.time(), 6)
