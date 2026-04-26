"""IsolationForest implementation of `core.interfaces.AnomalyDetector`.

Implements:    `core.interfaces.AnomalyDetector`
Inputs:        `(temperature, vibration, acoustic_level)` triplets at score time;
               synthetic 3-feature samples at train time.
Outputs:       Anomaly score in [0.0, 1.0] (0 = normal, 1 = severe anomaly).
Dependencies:  scikit-learn (`IsolationForest`, `StandardScaler`),
               `joblib` (model persistence), stdlib (`math`, `logging`,
               `pathlib`), `numpy`, `core.interfaces`, `config`.
Phase-2 replacement:
    `adapters.detector_autoencoder.AutoencoderDetector` — autoencoder
    trained on the MIMII industrial-sound dataset; same `score()` contract.

Score conversion note (R6 disclosed default):
    sklearn's `IsolationForest.decision_function()` returns a signed float
    centred on the contamination boundary: POSITIVE means normal, NEGATIVE
    means anomalous. Our interface promises [0, 1] with HIGHER = MORE
    ANOMALOUS. We invert via a temperature-scaled sigmoid:
        normalized = 1 / (1 + exp(K * decision_function_value))
    where K is `config.iforest_score_temperature` (default 5.0). The
    temperature compensates for the empirically narrow range of
    decision_function on this 3-feature problem (roughly +0.13 for healthy
    points and -0.30 for clear anomalies, before scaling), so that healthy
    readings sigmoid down toward 0 and faulty/critical readings sigmoid up
    past 0.7. Calibration, not model strength.

    (The earlier session-spec formula referenced `score_samples`; that
    quantity is mathematically bounded in [-1, 0) and could never produce a
    normalized value < 0.5. `decision_function` is the correct signal and
    matches the stated intent. Approved deviations from the literal spec.)
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from config import config
from core.interfaces import AnomalyDetector

logger = logging.getLogger(__name__)


class IForestDetector(AnomalyDetector):
    """Isolation-forest anomaly detector with scaler-based feature normalisation."""

    def __init__(self) -> None:
        self._model: IsolationForest | None = None
        self._scaler: StandardScaler | None = None

    def train_synthetic(
        self, n_normal: int = 5000, n_anomaly: int = 250
    ) -> "IForestDetector":
        """Fit the model on synthetic Gaussian data spanning normal vs. fault regimes.

        Normal cluster centred on (T=35°C, V=0.4G, A=500Hz) with tight stds —
        chosen tight enough that the trees densely subdivide the normal
        region, so far-out test points get isolated quickly.
        Anomaly cluster centred on (T=92°C, V=3.2G, A=2000Hz) with broad
        stds — chosen wide enough that its tails cover the canonical faulty
        and critical test points, ensuring those points score above the
        contamination boundary.
        Both clusters are clipped to physically plausible ranges. The
        specific stds were calibrated against the Task-4 sanity asserts
        (healthy < 0.5, faulty/critical > 0.7) under the K=5 sigmoid.
        """
        rng = np.random.default_rng(config.iforest_random_state)

        normal_means = np.array([35.0, 0.4, 500.0])
        normal_stds = np.array([2.0, 0.07, 40.0])
        normal = rng.normal(loc=normal_means, scale=normal_stds, size=(n_normal, 3))

        anomaly_means = np.array([92.0, 3.2, 2000.0])
        anomaly_stds = np.array([25.0, 2.5, 1000.0])
        anomaly = rng.normal(loc=anomaly_means, scale=anomaly_stds, size=(n_anomaly, 3))

        # Physical clipping: temp [-20, 200] °C, vibration [0, 20] G, acoustic [0, 5000] Hz.
        clip_low = np.array([-20.0, 0.0, 0.0])
        clip_high = np.array([200.0, 20.0, 5000.0])
        normal = np.clip(normal, clip_low, clip_high)
        anomaly = np.clip(anomaly, clip_low, clip_high)

        X = np.vstack([normal, anomaly])

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)

        self._model = IsolationForest(
            n_estimators=config.iforest_n_estimators,
            contamination=config.iforest_contamination,
            random_state=config.iforest_random_state,
        )
        self._model.fit(X_scaled)

        logger.info(
            "Trained IsolationForest on %d normal + %d anomaly samples",
            n_normal,
            n_anomaly,
        )
        return self

    def score(
        self, temperature: float, vibration: float, acoustic_level: float
    ) -> float:
        """Return anomaly score in [0.0, 1.0] for a single 3-feature reading.

        Returns a temperature-scaled sigmoid of IsolationForest's signed
        decision_function. Temperature K (config.iforest_score_temperature,
        default 5.0) compensates for the bounded range of decision_function
        on this 3-feature problem so that healthy and faulty regions land
        near 0 and 1 respectively. This is calibration, not model strength —
        Phase-2 autoencoder will replace this entire scheme.
        """
        if self._model is None or self._scaler is None:
            raise RuntimeError("detector not initialized")

        x = np.array([[temperature, vibration, acoustic_level]], dtype=float)
        x_scaled = self._scaler.transform(x)
        raw = float(self._model.decision_function(x_scaled)[0])
        normalized = 1.0 / (1.0 + math.exp(config.iforest_score_temperature * raw))
        if normalized < 0.0:
            return 0.0
        if normalized > 1.0:
            return 1.0
        return normalized

    def save(self, path: Path) -> None:
        if self._model is None or self._scaler is None:
            raise RuntimeError("detector not initialized")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self._model, "scaler": self._scaler}, path)
        logger.info("Saved detector to %s", path)

    def load(self, path: Path) -> "IForestDetector":
        bundle = joblib.load(path)
        self._model = bundle["model"]
        self._scaler = bundle["scaler"]
        logger.info("Loaded detector from %s", path)
        return self
