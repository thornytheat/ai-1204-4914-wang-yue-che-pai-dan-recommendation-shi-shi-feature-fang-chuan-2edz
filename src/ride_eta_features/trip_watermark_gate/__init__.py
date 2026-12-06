"""Trip trajectory event watermark gating and anti-leakage half-open window filtering."""

from ride_eta_features.trip_watermark_gate.contracts import (
    GateDecision,
    GateDisposition,
    TripTelemetryEvent,
    WatermarkGateBatchResult,
    WatermarkState,
    WindowSpec,
)
from ride_eta_features.trip_watermark_gate.service import TripWatermarkGateService

__all__ = [
    "GateDecision",
    "GateDisposition",
    "TripTelemetryEvent",
    "TripWatermarkGateService",
    "WatermarkGateBatchResult",
    "WatermarkState",
    "WindowSpec",
]
