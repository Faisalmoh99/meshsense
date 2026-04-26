"""Centralized configuration. All thresholds, paths, and tunables live here.

Phase-2 production note: this module will be replaced with an env-var-based
or YAML-loaded config without changing any consumer code.
"""
from pathlib import Path
from pydantic import BaseModel, Field

_DATA_DIR = Path(__file__).parent / "data"


class Config(BaseModel):
    # Paths
    data_dir: Path = _DATA_DIR
    raw_stream_path: Path = _DATA_DIR / "raw_stream.jsonl"
    processed_stream_path: Path = _DATA_DIR / "processed_stream.jsonl"
    model_path: Path = _DATA_DIR / "trained_model.pkl"

    # Per-sensor thresholds
    temp_high: float = 80.0
    temp_critical: float = 90.0
    vib_abnormal: float = 2.0
    vib_critical: float = 3.0
    acoustic_high: float = 1200.0
    acoustic_critical: float = 1800.0

    # Mock hardware defaults
    mock_interval_seconds: float = 1.0
    mock_fault_probability: float = 0.15
    mock_machines: list[str] = Field(default_factory=lambda: ["M-1", "M-2", "M-3", "M-4", "M-5"])
    mock_robots: list[str] = Field(default_factory=lambda: ["robot_1", "robot_2", "robot_3"])
    mock_fault_persistence_cycles: int = 5  # how many ticks a fault lingers

    # ML
    iforest_n_estimators: int = 200
    iforest_contamination: float = 0.05
    iforest_random_state: int = 42
    iforest_score_temperature: float = 5.0

    # History store
    history_max_per_machine: int = 100
    history_trend_window: int = 5

    # Active-robot tracking (used by services/sensor_fusion.py in S3)
    active_robot_window_seconds: int = 30

    # Health score weights (must sum to 1.0)
    health_ml_weight: float = 0.6
    health_rule_weight: float = 0.4


config = Config()
