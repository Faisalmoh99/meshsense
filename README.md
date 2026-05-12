# MeshSense

**Industrial predictive maintenance via a swarm of mobile sensor agents.**

A fleet of robots patrols a factory floor, streaming acoustic, vibration, and thermal data from every machine they pass. When one robot detects an anomaly, neighbouring robots verify via multi-agent consensus before an alert is raised — eliminating single-sensor false positives without a centralised poller.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?logo=scikit-learn&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## What it does

Each robot in the swarm independently scores a machine reading using an **IsolationForest** anomaly detector trained on normal operating data. The score is blended with threshold rules across three sensor modalities (temperature, vibration, acoustic) to produce a single **health score (0–100)** and a set of human-readable alerts. A Streamlit dashboard visualises the live stream in real time.

The architecture is designed so that swapping the mock file stream for a real **Kafka/WebSocket** ingress, or upgrading from IsolationForest to an **Autoencoder (MIMII dataset)**, or moving the in-memory store to **Postgres/TimescaleDB** is a one-class change — the business logic in `services/` never changes.

---

## Architecture

```
                    ┌──────────────┐
                    │    apps/     │  ← thin wiring + entry points only
                    └──────┬───────┘
                           │ injects concrete adapters
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌──────────┐               ┌──────────┐
        │ services │ ────uses────▶ │   core   │ ◀──── adapters
        └──────────┘               └──────────┘
     business logic             interfaces + contracts
```

| Layer | May import | Never imports |
|---|---|---|
| `core/` | stdlib, `pydantic` | anything else |
| `services/` | `core/`, `config` | `adapters/`, `apps/` |
| `adapters/` | `core/`, `config` | `services/`, other adapters |
| `apps/` | everything | — |

**Layer rules are AST-enforced.** `apps/verify_pipeline.py` walks the AST of every module and fails the build if any import violates the dependency graph. This runs automatically as part of the end-to-end smoke test.

---

## Swarm consensus

Each `RawSensorReading` (Contract A) carries a `node_id` (robot) and a `machine_id` (machine being observed). `SensorFusion` tracks which robot nodes have reported within a configurable rolling window (`active_robot_window_seconds`). The `active_robots` field in Contract B reflects how many independent observers contributed to the current health verdict — giving the dashboard and downstream alert logic a built-in confidence signal.

---

## ML pipeline

| Stage | Detail |
|---|---|
| **Detector** | `sklearn.ensemble.IsolationForest` — unsupervised, trained on normal-operation data |
| **Score calibration** | Raw IF scores converted to `[0, 1]` via sigmoid with a tunable temperature (`iforest_score_temperature` in `config.py`) |
| **Score blending** | `health = 100 × (1 − α·ml_score − β·rule_severity)` — configurable weights |
| **Rule layer** | Threshold checks on temperature (°C), vibration (G), acoustic level (Hz) independently classify each sensor as `normal / high / low / abnormal / anomaly` |
| **Trend** | Rolling mean of the prior N readings per machine; classified as `up / down / stable` |
| **Phase-2 drop-in** | Replace `IForestDetector` with `AutoencoderDetector` (same `AnomalyDetector` ABC) — zero changes to `services/` |

---

## Data contracts

Two Pydantic v2 models define every layer boundary. Their shape is a public API — adapters and services must never share data outside these contracts.

**Contract A — hardware → backend**
```json
{
  "node_id": "robot_1",
  "machine_id": "M-3",
  "timestamp": "2026-05-09T12:00:00Z",
  "temperature": 85.2,
  "vibration": 2.4,
  "acoustic_level": 1500
}
```

**Contract B — backend → dashboard**
```json
{
  "machine_id": "M-3",
  "timestamp": "2026-05-09T12:00:00Z",
  "processed": {
    "temperature": { "value": 85.2, "unit": "°C", "status": "high",     "trend": "up"     },
    "vibration":   { "value": 2.4,  "unit": "G",  "status": "abnormal", "trend": "up"     },
    "acoustic":    { "value": 1500, "unit": "Hz", "status": "anomaly",  "trend": "stable" }
  },
  "health_score": 35,
  "alerts": [
    "Machine M-3 overheating (85.2°C)",
    "Machine M-3: possible bearing wear detected"
  ],
  "system_status": "degraded",
  "active_robots": 5
}
```

---

## Quickstart

```bash
git clone https://github.com/Faisalmoh99/meshsense.git
cd meshsense
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# One-time: train the IsolationForest and write data/trained_model.pkl
python apps/train_model.py

# Terminal 1 — emit simulated Contract-A sensor readings
python apps/mock_hardware.py --reset

# Terminal 2 — live Streamlit dashboard
streamlit run apps/dashboard.py
```

### Verify everything (end-to-end + AST layer check)

```bash
python apps/verify_pipeline.py
```

Trains the model, runs the mock for ~5 s at elevated fault rate, feeds every reading through `SensorFusion`, validates every Contract-B field, and AST-checks every module for layer discipline. Prints `ALL CHECKS PASSED` on success; exits non-zero on any failure.

---

## File map

```
config.py                       Single source of truth — all thresholds, paths, ML params
core/contracts.py               Pydantic v2 models: RawSensorReading (A) + ProcessedReading (B)
core/interfaces.py              ABCs: StreamSource, StreamSink, AnomalyDetector, HistoryStore
adapters/stream_file.py         JSONL file source + sink (FileStreamSource / FileStreamSink)
adapters/detector_iforest.py    IsolationForest AnomalyDetector with calibrated sigmoid score
adapters/store_memory.py        In-memory deque per machine (MemoryHistoryStore)
services/sensor_fusion.py       Core business logic: Contract A → Contract B
apps/mock_hardware.py           Emits realistic Contract-A readings at ~1 Hz
apps/train_model.py             One-time IsolationForest training; writes trained_model.pkl
apps/dashboard.py               Streamlit UI: health gauge, alerts, raw vs processed feed
apps/verify_pipeline.py         End-to-end smoke test + AST layer-discipline enforcement
```

---

## Production migration paths

Because services depend only on interfaces, every migration is an adapter swap:

**Real-time ingestion (WebSocket / MQTT / Kafka)**
Add `adapters/stream_websocket.py` implementing `StreamSource`. In `apps/dashboard.py`, replace the one line constructing `FileStreamSource()` with `WebSocketStreamSource(url=...)`. Nothing in `services/` or `core/` changes.

**Autoencoder detector (MIMII dataset)**
Add `adapters/detector_autoencoder.py` implementing `AnomalyDetector.score()`. Point `apps/train_model.py` at it. `SensorFusion.process()` is untouched — it calls the interface, not the class.

**Time-series database (Postgres / TimescaleDB)**
Add `adapters/store_postgres.py` implementing `HistoryStore.append()` and `HistoryStore.recent()` over a hypertable. Trend computation in `SensorFusion` is unchanged because it only calls the interface methods.

---

## Built at

**Agenticthon 2026** — a 3-day hackathon focused on agentic AI systems.
Scope: Python backend, Streamlit dashboard, mock hardware emitter, and swarm consensus simulation.
