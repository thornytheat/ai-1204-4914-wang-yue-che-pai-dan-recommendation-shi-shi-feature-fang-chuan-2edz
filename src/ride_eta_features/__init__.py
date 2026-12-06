"""Real-time ride-hailing dispatch feature engineering with anti-leakage watermarks and prior backfill."""

from ride_eta_features.core.watermark_wal_db import (
    DEFAULT_POLICY_PATH,
    WatermarkWalStore,
    atomic_write_json,
    canonical_digest,
    load_policy,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_POLICY_PATH",
    "WatermarkWalStore",
    "atomic_write_json",
    "canonical_digest",
    "load_policy",
    "__version__",
]
