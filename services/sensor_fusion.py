"""Sensor fusion business logic — produces Contract B from Contract A.

Inputs:        `RawSensorReading` instances (Contract A) plus injected
               `AnomalyDetector` and `HistoryStore` interfaces.
Outputs:       `ProcessedReading` instances (Contract B) with per-sensor
               status/trend, an ML+rule-blended health score, alert strings,
               a system-status verdict, and an active-robot count.
Dependencies:  stdlib (`datetime`, `logging`, `statistics`),
               `core.contracts`, `core.interfaces`, `config`.

Layer contract:
    This module lives in `services/` and may import ONLY from `core/` and
    `config`. It MUST NOT import from `adapters/` or `apps/`. Concrete
    detector and store implementations are injected through the
    `AnomalyDetector` / `HistoryStore` interfaces — never referenced by
    name. Phase-2 swap (autoencoder + Postgres) replaces those adapters
    without touching this file.

Determinism note:
    Active-robot tracking uses the reading's own timestamp as the notion
    of "now", not wall-clock time. This makes replays and tests
    deterministic: the same JSONL produces the same Contract B every run.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from statistics import mean

from config import config
from core.contracts import (
    ProcessedReading,
    RawSensorReading,
    SensorEvaluation,
)
from core.interfaces import AnomalyDetector, HistoryStore

logger = logging.getLogger(__name__)


_RULE_SEVERITY: dict[str, float] = {
    "normal": 0.0,
    "low": 0.3,
    "high": 0.5,
    "abnormal": 0.7,
    "anomaly": 1.0,
}


class SensorFusion:
    """Combines anomaly score, threshold rules, trend, and active-robot tracking."""

    def __init__(self, detector: AnomalyDetector, store: HistoryStore) -> None:
        self._detector: AnomalyDetector = detector
        self._store: HistoryStore = store
        # node_id -> last-seen timestamp (UTC, supplied by the reading itself)
        self._recent_robots: dict[str, datetime] = {}

    def process(self, reading: RawSensorReading) -> ProcessedReading:
        """Evaluate one Contract-A reading and return the matching Contract-B record."""
        # 1. Active-robot tracking (deterministic — keyed off reading time).
        self._recent_robots[reading.node_id] = reading.timestamp

        # 2. Persist this reading for future trend computations.
        self._store.append(reading)

        # 3a. Fetch prior history for trend (exclude the just-appended current).
        prior_window = self._store.recent(
            reading.machine_id, config.history_trend_window + 1
        )
        if prior_window and prior_window[-1].timestamp == reading.timestamp:
            prior = prior_window[:-1]
        else:
            prior = prior_window

        # 3b. Per-sensor status + trend.
        temp_status = self._temperature_status(reading.temperature)
        vib_status = self._vibration_status(reading.vibration)
        ac_status = self._acoustic_status(reading.acoustic_level)

        temp_trend = self._trend(reading.temperature, [r.temperature for r in prior])
        vib_trend = self._trend(reading.vibration, [r.vibration for r in prior])
        ac_trend = self._trend(reading.acoustic_level, [r.acoustic_level for r in prior])

        processed = {
            "temperature": SensorEvaluation(
                value=reading.temperature, unit="°C",
                status=temp_status, trend=temp_trend,
            ),
            "vibration": SensorEvaluation(
                value=reading.vibration, unit="G",
                status=vib_status, trend=vib_trend,
            ),
            "acoustic": SensorEvaluation(
                value=reading.acoustic_level, unit="Hz",
                status=ac_status, trend=ac_trend,
            ),
        }

        # 4. ML score.
        ml_score = self._detector.score(
            reading.temperature, reading.vibration, reading.acoustic_level
        )

        # 5. Rule severity = worst of the three sensors.
        rule_severity = max(
            _RULE_SEVERITY[temp_status],
            _RULE_SEVERITY[vib_status],
            _RULE_SEVERITY[ac_status],
        )

        # 6. Health score, clamped to [0, 100].
        health_raw = 100.0 * (
            1.0
            - config.health_ml_weight * ml_score
            - config.health_rule_weight * rule_severity
        )
        health_score = int(max(0, min(100, round(health_raw))))

        # 7. Alerts.
        alerts: list[str] = []
        if temp_status in ("high", "anomaly"):
            alerts.append(
                f"Machine {reading.machine_id} overheating ({reading.temperature}°C)"
            )
        if vib_status in ("abnormal", "anomaly"):
            alerts.append(
                f"Machine {reading.machine_id} excessive vibration "
                f"({reading.vibration} G)"
            )
        if ac_status in ("high", "anomaly"):
            alerts.append(
                f"Machine {reading.machine_id} acoustic anomaly "
                f"({reading.acoustic_level} Hz)"
            )
        if temp_status in ("high", "anomaly") and vib_status in ("abnormal", "anomaly"):
            alerts.append(
                f"Machine {reading.machine_id}: possible bearing wear detected"
            )

        # 8. System status.
        non_normal = sum(
            1 for s in (temp_status, vib_status, ac_status) if s != "normal"
        )
        if non_normal <= 1 and health_score >= 60:
            system_status = "online"
        elif health_score < 25:
            system_status = "offline"
        else:
            system_status = "degraded"

        # 9. Active robots = unique nodes seen within the rolling window.
        window = timedelta(seconds=config.active_robot_window_seconds)
        active_robots = sum(
            1
            for ts in self._recent_robots.values()
            if reading.timestamp - ts <= window
        )

        return ProcessedReading(
            machine_id=reading.machine_id,
            timestamp=reading.timestamp,
            raw=reading,
            processed=processed,
            health_score=health_score,
            alerts=alerts,
            system_status=system_status,
            active_robots=active_robots,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _temperature_status(value: float) -> str:
        if value < 5.0:
            return "low"
        if value >= config.temp_critical:
            return "anomaly"
        if value >= config.temp_high:
            return "high"
        return "normal"

    @staticmethod
    def _vibration_status(value: float) -> str:
        if value >= config.vib_critical:
            return "anomaly"
        if value >= config.vib_abnormal:
            return "abnormal"
        return "normal"

    @staticmethod
    def _acoustic_status(value: float) -> str:
        if value >= config.acoustic_critical:
            return "anomaly"
        if value >= config.acoustic_high:
            return "high"
        return "normal"

    @staticmethod
    def _trend(current: float, prior_values: list[float]) -> str:
        # "If history has < 2 prior readings, trend is stable."
        if len(prior_values) < 2:
            return "stable"
        avg = mean(prior_values)
        if avg == 0:
            return "stable"
        if current > 1.05 * avg:
            return "up"
        if current < 0.95 * avg:
            return "down"
        return "stable"
