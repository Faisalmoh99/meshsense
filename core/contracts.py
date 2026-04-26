"""Data contracts that cross every layer boundary in the project.

These Pydantic v2 models are the *only* shape in which sensor data and
evaluations flow between adapters, services, and apps. Any change to the
field names, types, or enum values here is a breaking change for the
entire codebase — they MUST stay in lock-step with the contracts described
in CLAUDE.md.

Contracts:
    - RawSensorReading   -- Contract A: hardware -> backend
    - SensorEvaluation   -- per-sensor processed value (status + trend)
    - ProcessedReading   -- Contract B: backend -> dashboard

Phase-2 production note: these models stay; only the producers/consumers
of them (adapters, services) change. Treat this file as a public API.
"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SensorStatus = Literal["normal", "high", "low", "abnormal", "anomaly"]
SystemStatus = Literal["online", "degraded", "offline"]
Trend = Literal["up", "down", "stable"]

REQUIRED_PROCESSED_KEYS: frozenset[str] = frozenset({"temperature", "vibration", "acoustic"})


class RawSensorReading(BaseModel):
    """Contract A — single raw sample from one robot observing one machine."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    node_id: str
    machine_id: str
    timestamp: datetime
    temperature: float
    vibration: float
    acoustic_level: float


class SensorEvaluation(BaseModel):
    """Per-sensor processed view: numeric value, unit, status, trend."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    value: float
    unit: str
    status: SensorStatus
    trend: Trend


class ProcessedReading(BaseModel):
    """Contract B — full backend-to-dashboard payload for one machine tick.

    The `processed` dict MUST contain exactly the keys
    {"temperature", "vibration", "acoustic"} — enforced by a validator so
    downstream code can rely on the keys without defensive checks.
    """

    model_config = ConfigDict(frozen=False, extra="forbid")

    machine_id: str
    timestamp: datetime
    raw: RawSensorReading
    processed: dict[str, SensorEvaluation]
    health_score: int = Field(ge=0, le=100)
    alerts: list[str]
    system_status: SystemStatus
    active_robots: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_processed_keys(self) -> "ProcessedReading":
        keys = frozenset(self.processed.keys())
        if keys != REQUIRED_PROCESSED_KEYS:
            missing = REQUIRED_PROCESSED_KEYS - keys
            extra = keys - REQUIRED_PROCESSED_KEYS
            raise ValueError(
                f"processed must have keys exactly {sorted(REQUIRED_PROCESSED_KEYS)}; "
                f"missing={sorted(missing)} extra={sorted(extra)}"
            )
        return self
