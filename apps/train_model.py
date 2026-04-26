"""One-shot entry point: train the IsolationForest detector and persist it.

Steps:
    1. Train `IForestDetector` on synthetic Gaussian data.
    2. Save the trained model + scaler to `config.model_path`.
    3. Reload it via `IForestDetector().load(...)` to prove the load
       convention works for downstream apps.
    4. Score four canonical reading triplets and assert that the healthy
       case scores < 0.5 and the faulty case scores > 0.7. If asserts fail,
       tune the synthetic distribution in `train_synthetic` — do NOT loosen
       the asserts. (R6 disclosure: thresholds 0.5/0.7 are the contract
       this app enforces against the rest of the system.)

This file lives in `apps/` so it may import from adapters and config.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow `python apps/train_model.py` from the project root by ensuring the
# project root is on sys.path (otherwise only `apps/` is, and the imports
# below would fail). `python -m apps.train_model` works either way.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from adapters.detector_iforest import IForestDetector  # noqa: E402
from config import config  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    trainer = IForestDetector().train_synthetic()
    trainer.save(config.model_path)

    detector = IForestDetector().load(config.model_path)

    cases = {
        "healthy":     (30.0, 0.4,  500.0),
        "warm_but_ok": (55.0, 0.7,  700.0),
        "faulty":      (85.0, 2.5, 1500.0),
        "critical":    (95.0, 4.0, 2200.0),
    }

    scores: dict[str, float] = {}
    for name, (t, v, a) in cases.items():
        s = detector.score(t, v, a)
        scores[name] = s
        print(f"score[{name:11s}] T={t:5.1f} V={v:4.2f} A={a:6.1f} -> {s:.4f}")

    assert scores["healthy"] < 0.5, (
        f"healthy score {scores['healthy']:.4f} not < 0.5 — tighten normal-cluster std"
    )
    assert scores["faulty"] > 0.7, (
        f"faulty score {scores['faulty']:.4f} not > 0.7 — push anomaly-cluster means further out"
    )
    assert scores["critical"] > 0.7, (
        f"critical score {scores['critical']:.4f} not > 0.7 — push anomaly-cluster means further out"
    )

    print("All asserts passed.")


if __name__ == "__main__":
    main()
