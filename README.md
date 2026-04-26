# MeshSense

Industrial predictive maintenance via a swarm of mobile sensor agents. Robots
patrol a factory streaming acoustic, vibration, and thermal data; an anomaly
on one robot is verified by neighbours via consensus before an alert is raised.
This repository contains the Python backend, the Streamlit dashboard, and the
mock hardware emitter used during development.

## Architecture

```
                    ┌──────────────┐
                    │     apps/    │  ← thin wiring + entry points
                    └──────┬───────┘
                           │ injects
              ┌────────────┴────────────┐
              ▼                         ▼
        ┌──────────┐               ┌──────────┐
        │ services │ ────uses────▶ │   core   │ ◀──── adapters
        └──────────┘               └──────────┘
                                    interfaces
                                    + contracts
```

Layer rules (AST-enforced by `apps/verify_pipeline.py`):

- `core/` may import only stdlib + `pydantic`.
- `services/` may import only `core/` + `config`.
- `adapters/` may import only `core/` + `config` (never another adapter).
- `apps/` is the only layer allowed to import everything — it does the wiring.

## Quickstart

```bash
pip install -r requirements.txt
python apps/train_model.py                # one-time: writes data/trained_model.pkl
python apps/mock_hardware.py --reset      # terminal 1: emit Contract-A readings
streamlit run apps/dashboard.py           # terminal 2: live Contract-B view
```

## File map

```
config.py                       Single source of truth for paths, thresholds, ML params.
core/contracts.py               Pydantic v2 models for Contract A and Contract B.
core/interfaces.py              ABCs: StreamSource, StreamSink, AnomalyDetector, HistoryStore.
adapters/stream_file.py         JSONL file source + sink implementing StreamSource / StreamSink.
adapters/detector_iforest.py    IsolationForest implementing AnomalyDetector (with calibrated score).
adapters/store_memory.py        In-memory deque-per-machine implementing HistoryStore.
services/sensor_fusion.py       Combines detector + threshold rules + trend → Contract B.
apps/mock_hardware.py           Emits realistic Contract-A readings to data/raw_stream.jsonl.
apps/train_model.py             One-time training entry point; writes data/trained_model.pkl.
apps/dashboard.py               Streamlit UI: live health gauge, alerts, raw vs processed view.
apps/verify_pipeline.py         End-to-end smoke test + AST-based layer-discipline check.
```

## How to verify the system is healthy

```bash
python apps/verify_pipeline.py
```

This trains the model fresh, runs the mock for ~5s with elevated fault rate,
processes every line through `SensorFusion`, validates every Contract-B field,
and walks the AST of every module to confirm the layering rules. Exits non-zero
on any failure; prints `ALL CHECKS PASSED` on success.

## Production migration paths

The whole point of the layering is that going to production is a *swap*, not
a rewrite. `services/sensor_fusion.py` does not change in any of these.

### Swap mock hardware for real WebSocket ingestion

Add `adapters/stream_websocket.py` that implements `StreamSource` from
`core/interfaces.py`, parsing each frame into a `RawSensorReading`. In
`apps/dashboard.py`, change the one line that constructs `FileStreamSource()`
to construct `WebSocketStreamSource(url=...)` instead. Nothing in `services/`
or `core/` is touched. The same approach works for MQTT, Kafka, or HTTP SSE —
each is its own adapter behind the same interface.

### Swap IsolationForest for an Autoencoder

Add `adapters/detector_autoencoder.py` that implements `AnomalyDetector` —
specifically the `score(temperature, vibration, acoustic) -> float` method
returning a [0, 1] anomaly score. Update `_detector()` in `apps/dashboard.py`
to return the new class, and point `apps/train_model.py` at it for training.
`services/sensor_fusion.py` keeps blending the score into health exactly as
before because the interface is unchanged.

### Swap the in-memory history store for Postgres / TimescaleDB

Add `adapters/store_postgres.py` that implements `HistoryStore` (`append`,
`recent`) backed by a hypertable. Update `_store()` in `apps/dashboard.py`
to construct it. Trend computation in `services/sensor_fusion.py` is
unchanged because it only calls the interface methods. The only operational
addition is a connection string in `config.py`.

## Troubleshooting

**`ImportError: No module named 'streamlit_autorefresh'`** — dependencies
weren't installed. Run `pip install -r requirements.txt` in the active venv.

**Healthy readings score above 0.5, or faulty readings score below 0.7** —
the model artifact is stale or missing. Retrain with
`python apps/train_model.py`; this rewrites `data/trained_model.pkl` with
the calibrated sigmoid temperature from `config.iforest_score_temperature`.

**Dashboard shows nothing** — `mock_hardware.py` isn't running, or
`data/raw_stream.jsonl` was deleted. Start the mock first
(`python apps/mock_hardware.py --reset`), then start the dashboard.
