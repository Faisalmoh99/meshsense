# PROJECT_GUIDE.md — MeshSense, end to end

> Faisal — read this once cold, then again the night before the demo. The
> README is for someone trying to *run* the project. This guide is for
> someone trying to *defend* it. Cmd-F is your friend; the section
> headings match the table of contents below.

**Table of contents**

1. The 60-Second Pitch
2. What Was Actually Built (per-file)
3. The Layered Architecture in Plain English
4. The AI Layer — How Anomaly Detection Actually Works
5. Walking Through the Dashboard, Element by Element
6. End-to-End: How One Reading Becomes a Dashboard Update
7. When Is a Machine "Faulty"? Answering With Specifics
8. How to Test Every Piece Yourself
9. Migrating From Mock Hardware to Real ESP32 — The Concrete Steps
10. What Phase 2 Looks Like (After the Hackathon)
11. Demo Script for Judges (90 seconds)
12. Known Limitations & Honest Caveats

---

## 1. The 60-Second Pitch

MeshSense is a predictive-maintenance backend for a swarm of mobile sensor
robots that patrol a factory floor. Each robot streams three signals from
the machines it observes — temperature, vibration, and acoustic level —
and the backend decides, in roughly a second, whether the machine sounds
healthy, looks suspicious, or has crossed into clear-fault territory. The
operator sees a live dashboard with a per-machine health score, sensor
trends, and the alerts that are firing right now. If a robot raises an
anomaly, neighbouring robots are designed to verify it via consensus
before the alert escalates (الإجماع المتعدد للوكلاء — the multi-agent
consensus) — that's the differentiator the project name encodes.

The problem this solves is real. Traditional condition-monitoring
deployments are stuck on fixed-position sensors that you have to wire,
power, and re-cable every time the factory layout changes. Mobile robots
turn that on its head: one robot can monitor a hundred machines on a
patrol loop, and a swarm scales by adding robots, not by re-wiring the
plant. The backend has to be fast, robust to a single bad reading, and
honest about its uncertainty — that's what the AI + rules fusion layer
provides.

The reason the architecture matters is what happens *after* the hackathon.
Today the backend reads readings from a JSONL file written by a mock
emitter, scores them with an IsolationForest trained on synthetic data,
and stores history in an in-memory deque. Tomorrow it will read from a
WebSocket fed by ESP32 firmware, score with an autoencoder trained on the
MIMII industrial-sound dataset, and persist into TimescaleDB. None of
that requires rewriting the business logic — every changeable piece sits
behind a small interface in `core/interfaces.py`. The MVP and the Phase-2
production system literally share the same `services/sensor_fusion.py`
file.

---

## 2. What Was Actually Built (per-file)

This section is the source-of-truth map. For each of the eleven source
files, the public surface is quoted exactly from the code, not
paraphrased. When a judge says "show me the class that does X" — search
this section first.

### `config.py`

**Purpose.** Single source of truth for every tunable in the project — paths,
thresholds, ML hyperparameters, mock-hardware behaviour, fusion weights.

**Public API:**
```python
class Config(BaseModel):
    data_dir: Path
    raw_stream_path: Path
    processed_stream_path: Path
    model_path: Path
    temp_high: float = 80.0
    temp_critical: float = 90.0
    vib_abnormal: float = 2.0
    vib_critical: float = 3.0
    acoustic_high: float = 1200.0
    acoustic_critical: float = 1800.0
    mock_interval_seconds: float = 1.0
    mock_fault_probability: float = 0.15
    mock_machines: list[str]
    mock_robots: list[str]
    mock_fault_persistence_cycles: int = 5
    iforest_n_estimators: int = 200
    iforest_contamination: float = 0.05
    iforest_random_state: int = 42
    iforest_score_temperature: float = 5.0
    history_max_per_machine: int = 100
    history_trend_window: int = 5
    active_robot_window_seconds: int = 30
    health_ml_weight: float = 0.6
    health_rule_weight: float = 0.4

config = Config()
```

**How it's used.** Every other module imports the singleton: `from config
import config`, then references `config.temp_high`, etc. There are no
magic numbers anywhere else in the codebase — by design.

**Phase-2 successor.** Same shape, loaded from environment variables or a
YAML file. The consumers don't change.

### `core/contracts.py`

**Purpose.** Pydantic v2 models that define the *only* two shapes data
ever takes inside the system: Contract A (hardware → backend) and
Contract B (backend → dashboard). Treat as a public API; changing a
field name here breaks everything.

**Public API:**
```python
SensorStatus = Literal["normal", "high", "low", "abnormal", "anomaly"]
SystemStatus = Literal["online", "degraded", "offline"]
Trend        = Literal["up", "down", "stable"]

class RawSensorReading(BaseModel):
    node_id: str
    machine_id: str
    timestamp: datetime
    temperature: float
    vibration: float
    acoustic_level: float

class SensorEvaluation(BaseModel):
    value: float
    unit: str
    status: SensorStatus
    trend: Trend

class ProcessedReading(BaseModel):
    machine_id: str
    timestamp: datetime
    raw: RawSensorReading
    processed: dict[str, SensorEvaluation]   # keys: temperature, vibration, acoustic
    health_score: int = Field(ge=0, le=100)
    alerts: list[str]
    system_status: SystemStatus
    active_robots: int = Field(ge=0)
```

A `model_validator` enforces that `processed` has exactly the three keys
`{"temperature","vibration","acoustic"}` — so the dashboard never has to
defensively check for a missing sensor.

**How it's used.** Every adapter constructs and validates against these
models. The dashboard reads `latest.processed["temperature"].value` and
trusts it to be there because the model validator guarantees it.

**Phase-2 successor.** None — the contracts persist unchanged. This file
is the spine of the architecture.

### `core/interfaces.py`

**Purpose.** Four abstract base classes that define every swappable seam
in the system.

**Public API:**
```python
class StreamSource(ABC):
    @abstractmethod
    def read(self, limit: int | None = None) -> Iterator[RawSensorReading]: ...

class StreamSink(ABC):
    @abstractmethod
    def write_raw(self, reading: RawSensorReading) -> None: ...
    @abstractmethod
    def write_processed(self, reading: ProcessedReading) -> None: ...

class AnomalyDetector(ABC):
    @abstractmethod
    def score(self, temperature: float, vibration: float, acoustic_level: float) -> float: ...
    @abstractmethod
    def save(self, path: Path) -> None: ...
    @abstractmethod
    def load(self, path: Path) -> "AnomalyDetector": ...   # mutates self, returns self

class HistoryStore(ABC):
    @abstractmethod
    def append(self, reading: RawSensorReading) -> None: ...
    @abstractmethod
    def recent(self, machine_id: str, n: int) -> list[RawSensorReading]: ...
```

**How it's used.** `services/sensor_fusion.py` is constructed with
`SensorFusion(detector=..., store=...)` — typed as the *interface*, not
the concrete class. That's what makes Phase-2 a swap.

**Phase-2 successor.** None — these are the contracts. Their
implementations change; the interfaces don't.

### `adapters/store_memory.py`

**Purpose.** In-memory, per-machine, fixed-size ring buffer. The MVP
implementation of `HistoryStore`.

**Public API:**
```python
class MemoryHistoryStore(HistoryStore):
    def __init__(self) -> None: ...
    def append(self, reading: RawSensorReading) -> None: ...
    def recent(self, machine_id: str, n: int) -> list[RawSensorReading]: ...
```

**How it's used.** The dashboard creates one (cached as
`@st.cache_resource`) and injects it into `SensorFusion`. Each call to
`process()` first calls `store.append(reading)`, then `store.recent(...)`
to compute trends.

Internally it's a `dict[str, deque[RawSensorReading]]` with `maxlen =
config.history_max_per_machine` (100). New machines lazily create their
deque on first append.

**Phase-2 successor.** `adapters/store_postgres.PostgresHistoryStore` —
same `append`/`recent` methods, backed by a TimescaleDB hypertable.

### `adapters/detector_iforest.py`

**Purpose.** IsolationForest implementation of `AnomalyDetector`, with a
calibrated 0–1 score.

**Public API:**
```python
class IForestDetector(AnomalyDetector):
    def __init__(self) -> None: ...
    def train_synthetic(self, n_normal: int = 5000, n_anomaly: int = 250) -> "IForestDetector":
    def score(self, temperature: float, vibration: float, acoustic_level: float) -> float:
    def save(self, path: Path) -> None:
    def load(self, path: Path) -> "IForestDetector":
```

**How it's used.** Trained once via `apps/train_model.py`, persisted as
`data/trained_model.pkl`, then loaded at dashboard start with
`IForestDetector().load(config.model_path)`.

**Phase-2 successor.** `adapters/detector_autoencoder.AutoencoderDetector`,
trained on the MIMII dataset of real industrial-machine recordings. The
`score(...)` method keeps the same signature, so `services/` is
untouched.

### `adapters/stream_file.py`

**Purpose.** JSONL-file-backed `StreamSource` and `StreamSink`. The MVP
"transport".

**Public API:**
```python
class FileStreamSource(StreamSource):
    def __init__(self, path: Path = config.raw_stream_path) -> None: ...
    def read(self, limit: int | None = None) -> Iterator[RawSensorReading]: ...

class FileStreamSink(StreamSink):
    def __init__(self,
                 raw_path: Path = config.raw_stream_path,
                 processed_path: Path = config.processed_stream_path) -> None: ...
    def write_raw(self, reading: RawSensorReading) -> None: ...
    def write_processed(self, reading: ProcessedReading) -> None: ...
```

**How it's used.** `mock_hardware.py` writes via `FileStreamSink.write_raw`;
the dashboard reads via `FileStreamSource(...).read()` on every refresh.
Note that `read()` is a one-shot snapshot — it opens the file, yields
every line, closes. It is *not* a tail. The dashboard polls.

Malformed lines are logged and skipped (not crashed on) — important when
the writer is mid-flush.

**Phase-2 successor.** `adapters/stream_kafka.KafkaStreamSource` and
`KafkaStreamSink`, or `adapters/stream_websocket.py` for the real ESP32
ingestion described in §9.

### `services/sensor_fusion.py`

**Purpose.** The business logic. Combines an `AnomalyDetector` score, a
threshold-based rule severity, a per-sensor trend, an active-robot
count, and the active alerts into a single `ProcessedReading`.

**Public API:**
```python
class SensorFusion:
    def __init__(self, detector: AnomalyDetector, store: HistoryStore) -> None: ...
    def process(self, reading: RawSensorReading) -> ProcessedReading:
```

**How it's used.** Constructed once at dashboard start (cached via
`@st.cache_resource`); `process()` is called once per new raw reading.
This file is the *only* place where a Contract A becomes a Contract B,
and it imports nothing from `adapters/` or `apps/` — only from `core/`
and `config`.

**Phase-2 successor.** None. This file is the asset that survives every
migration. It's the reason the architecture exists.

### `apps/mock_hardware.py`

**Purpose.** A stand-in for the ESP32 fleet. Picks a random
(machine, robot) every cycle, draws healthy Gaussian readings, and
occasionally injects a multi-cycle fault.

**Public API:**
```python
def main(argv: list[str] | None = None) -> int:
```

CLI flags: `--reset` (truncate JSONL first), `--fault-prob` (per-cycle
chance of starting a new fault, default `config.mock_fault_probability =
0.15`), `--interval` (default `config.mock_interval_seconds = 1.0`),
`--duration` (optional cap in seconds; default = run until Ctrl+C).

**How it's used.** `python apps/mock_hardware.py --reset` is the producer
side of the demo. The dashboard is the consumer.

**Phase-2 successor.** `apps/ingest_server.py` listening to ESP32
WebSocket frames. See §9 for the skeleton.

### `apps/train_model.py`

**Purpose.** One-shot. Trains the IsolationForest on synthetic Gaussian
data, persists it, reloads it, scores four canonical inputs, asserts
calibration.

**Public API:**
```python
def main() -> None:
```

The asserts (lines 54–62 of `apps/train_model.py`) are the contract this
script holds against the rest of the system: healthy must score < 0.5,
faulty and critical must score > 0.7. If those drift, the rest of the
pipeline misbehaves silently — so we fail loudly here instead.

**How it's used.** Run once before the first dashboard launch:
`python apps/train_model.py`. It also runs again at the start of
`verify_pipeline.py` to guarantee a fresh artifact.

**Phase-2 successor.** Replaced by an autoencoder training script that
loads MIMII WAV files and trains a small reconstruction-error model.

### `apps/dashboard.py`

**Purpose.** The Streamlit UI. Tails the JSONL stream, runs each new
reading through `SensorFusion`, renders the result.

**Public API:** none — this file is executed by `streamlit run
apps/dashboard.py` and has no importable surface.

**How it's used.** `streamlit run apps/dashboard.py`. Auto-refreshes
every 1500 ms via `streamlit_autorefresh`. Section 5 walks through every
visible element.

**Phase-2 successor.** A Flutter mobile/desktop client consuming the same
`ProcessedReading` JSON over a WebSocket. The Streamlit version stays as
the engineering control panel.

### `apps/verify_pipeline.py`

**Purpose.** The smoke test. Trains the model, generates ~5 s of mock
data, processes every line through fusion, validates every Contract-B
field, then walks the AST of every project module to enforce layer
discipline.

**Public API:**
```python
def main() -> int:
```

Exit code 0 on success (and prints `ALL CHECKS PASSED`), non-zero
otherwise. This is the gate. If `verify_pipeline.py` is green, the
project is safe to demo.

**Phase-2 successor.** Stays as-is. It tests the architecture, not the
implementation, so it survives every adapter swap.

---

## 3. The Layered Architecture in Plain English

```
        apps/         ← may import from anywhere (the wiring layer)
          │
          ▼
       services/      ← imports core/ + config ONLY (NEVER adapters/)
          │
          ▼
        core/         ← imports stdlib + pydantic ONLY (no project imports)
          ▲
          │
       adapters/      ← imports core/ + config ONLY (NEVER services/, NEVER other adapters)
```

**`core/` is the spine.** It depends on nothing inside the project —
only the standard library and Pydantic. It defines the data contracts
(the *shape* of every message that crosses a layer boundary) and the
abstract interfaces (the *capability* of every swappable component).
This layer is the most stable thing in the codebase. If `core/` changes,
everything downstream needs to be re-validated — so we keep it small and
treat it like a public API. Mixing implementation details into `core/`
would mean every adapter is forced to depend on a particular version of
sklearn or psycopg2; we deliberately avoid that.

**`adapters/` is the boundary.** Each adapter is a concrete
implementation of one interface from `core/` — `MemoryHistoryStore`
implements `HistoryStore`, `IForestDetector` implements
`AnomalyDetector`, `FileStreamSource` implements `StreamSource`. Adapters
may import `core/` (so they know the data shape) and `config` (for
their own tunables) but nothing else — not other adapters, not
services, not apps. Why: keeping adapters peer-isolated means swapping
the detector tomorrow doesn't risk a hidden cross-import that ties it
to the file streamer.

**`services/` is the brain.** Right now we have exactly one service —
`SensorFusion`. It takes interface-typed dependencies in its constructor
and never names a concrete adapter. That's the rule that lets us
literally not change this file when we swap to Postgres or Kafka in
Phase 2. If `services/` ever depended on a concrete adapter, the
substitution would not be a swap; it would be a rewrite.

**`apps/` is the wiring.** This is the only layer permitted to import
from anywhere. It picks the concrete adapter, hands it to the service,
runs the loop. `dashboard.py` decides "use the file stream + IForest +
memory store" today; tomorrow's `dashboard.py` decides "use the
WebSocket stream + autoencoder + Postgres". One layer changes; three
don't.

The discipline is enforced. `apps/verify_pipeline.py` walks the AST of
every Python file in `core/`, `adapters/`, and `services/`, lists their
imports, and asserts none of the forbidden ones are present. A bad
import fails CI before merge.

**Concrete walk-through — what files a single reading touches.**
Suppose `mock_hardware.py` emits one reading at 12:00:00.

1. `apps/mock_hardware.py` constructs a `RawSensorReading` (model from
   `core/contracts.py`) and calls `FileStreamSink.write_raw(...)` from
   `adapters/stream_file.py`.
2. The sink appends a JSON line to `data/raw_stream.jsonl`.
3. ~1.5 s later, `apps/dashboard.py` re-runs (auto-refresh).
4. The dashboard calls `FileStreamSource.read()` from
   `adapters/stream_file.py`, which reads every line and yields freshly
   validated `RawSensorReading` objects.
5. New readings are fed one-at-a-time into `SensorFusion.process()` from
   `services/sensor_fusion.py`. Inside `process()`:
   a. The injected `MemoryHistoryStore` (`adapters/store_memory.py`) is
      told to append the reading.
   b. The injected `IForestDetector` (`adapters/detector_iforest.py`) is
      asked to score it.
   c. Threshold rules + trend + active-robot count + alerts are
      assembled.
   d. A `ProcessedReading` (model from `core/contracts.py`) is returned.
6. The dashboard appends the `ProcessedReading` to its session log and
   re-renders the UI.

Every box on that walk has a Phase-2 successor that requires no change
in `services/sensor_fusion.py`.

**What changes if we replace any one layer:**

- Replace `FileStreamSource` with `KafkaStreamSource` → only
  `dashboard.py` (or `ingest_server.py`) changes — one constructor line.
- Replace `IForestDetector` with `AutoencoderDetector` → only the
  `_detector()` cached factory in `dashboard.py` changes, plus
  `train_model.py` is repurposed.
- Replace `MemoryHistoryStore` with `PostgresHistoryStore` → only the
  `_store()` factory in `dashboard.py` changes; new connection-string
  field appears in `config.py`.
- Replace `SensorFusion` with a more sophisticated service → because
  `apps/` is the wiring layer, the dashboard adapts to the new
  service's API. But this is the change we plan *least* often, because
  it's the asset we built deliberately.
- Replace `ProcessedReading` shape → breaking change, every layer must
  re-acknowledge the new contract. We don't do this casually.

That last point is exactly why `core/` is allowed to depend on nothing.
The cheapest change is the one that touches the least code.

---

## 4. The AI Layer — How Anomaly Detection Actually Works

Faisal asked specifically about training and accuracy (تدريب البيانات ونسبة الدقة). Here is the honest answer.

### The model — Isolation Forest in plain terms

Think of the data as a 3-D cloud — temperature on one axis, vibration
on another, acoustic on the third. Most readings cluster in one tight
region (the "healthy" cloud near 35 °C, 0.4 G, 500 Hz). A few are off in
empty space (high temp + high vibration + high acoustic).

Isolation Forest grows a bunch of small random trees. Each tree picks a
random feature and a random split value, then a random feature again,
and a random split, recursively. In a dense cluster, you have to keep
splitting many times before any one point is alone in its own leaf.
Out in the empty corners of the space, a single random cut tends to put
the lonely point in its own leaf almost immediately. **Outliers get
isolated faster than crowded normal points.** The model averages
"isolation depth" across many trees and turns it into a score.

That's the entire intuition: dense = healthy, sparse = suspicious. We
use it because it trains in seconds, scores in microseconds, needs no
labels, and works well when "normal" is a tight blob and "abnormal" is
"basically anywhere else".

### What we trained on

Synthetic Gaussian data — explicitly. From `train_synthetic` in
`adapters/detector_iforest.py`:

- 5,000 normal samples drawn from a Gaussian centred at temperature
  35 °C, vibration 0.4 G, acoustic 500 Hz, with tight standard
  deviations (`[2.0, 0.07, 40.0]`).
- 250 anomaly samples drawn from a wide Gaussian centred at
  temperature 92 °C, vibration 3.2 G, acoustic 2000 Hz, with large
  standard deviations (`[25.0, 2.5, 1000.0]`) so its tails cover
  realistic faulty + critical readings.
- Both clusters are physically clipped: temperature `[-20, 200] °C`,
  vibration `[0, 20] G`, acoustic `[0, 5000] Hz`.
- Random seed 42 (`config.iforest_random_state`), 200 trees
  (`config.iforest_n_estimators`), contamination 0.05.

Honest caveat: this means the model has learned the *shape* of normal vs.
abnormal in synthetic space. **It has never seen a real bearing failure,
a real motor fault, or a real factory recording.** Performance on actual
hardware is a Phase-2 question; the answer there is to retrain on MIMII
(a real industrial-sound dataset) without changing the score interface.

### The temperature-scaled sigmoid (calibration)

The interface promises a 0–1 score where higher = more anomalous.
sklearn's `IsolationForest` doesn't natively give us that — it gives us
`decision_function(...)`, a signed float that's *positive* when normal
and *negative* when anomalous, centred on the contamination boundary.
On this 3-feature problem the empirical range is narrow: roughly +0.13
for healthy points and −0.30 for clear anomalies.

We invert and calibrate with one line of math:

```python
normalized = 1.0 / (1.0 + math.exp(K * decision_function_value))
```

with `K = config.iforest_score_temperature = 5.0`. This is just a
sigmoid scaled by `K`. The sign flip (multiplying inside the `exp` by
the raw value, not negating) means a *positive* raw (healthy) pushes
the sigmoid toward 0, and a *negative* raw (anomalous) pushes it toward
1. The temperature `K` is what stretches that narrow ±0.3 range into a
useful 0.4-vs-0.74 separation on the canonical test points.

You'll see in `adapters/detector_iforest.py` a docstring note that the
earlier session spec referenced `score_samples`. We deliberately
deviated, because `score_samples` is mathematically bounded in
`[-1, 0)` and could never produce a normalized value < 0.5 — the spec
target. `decision_function` is the correct signal. **This is calibration,
not model strength.** Phase-2's autoencoder will replace this entire
scheme with reconstruction-error scoring, which is naturally [0, ∞).

### What "accuracy" means here — the honest answer

We do not have a labelled industrial test set, so we cannot quote
precision/recall in the strict ML sense. What we *can* quote is the
calibration test that `apps/train_model.py` runs every time the model is
trained. From the most recent run in your environment:

```
score[healthy    ] T= 30.0 V=0.40 A= 500.0 -> 0.4148
score[warm_but_ok] T= 55.0 V=0.70 A= 700.0 -> 0.6457
score[faulty     ] T= 85.0 V=2.50 A=1500.0 -> 0.7394
score[critical   ] T= 95.0 V=4.00 A=2200.0 -> 0.7405
```

The asserts in `train_model.py` enforce: healthy < 0.5, faulty > 0.7,
critical > 0.7. They pass. That is a *calibration* claim, not a
generalization claim. If a judge asks "what's your accuracy on real
data?" the right answer is: "We haven't measured it because we trained
on synthetic data — the right next step is to retrain on MIMII and
evaluate; the score interface is unchanged so nothing else has to move."

The reason the project still works convincingly without that real-data
number is the next subsection.

### Why we don't trust the ML score alone — rules complement ML

ML models can be wrong, especially ones trained on synthetic data. Hard
threshold rules can miss subtle drift but never miss the obvious. We
blend both.

In `services/sensor_fusion.py`:

```python
health_raw = 100.0 * (
    1.0
    - config.health_ml_weight   * ml_score        # 0.6
    - config.health_rule_weight * rule_severity   # 0.4
)
```

The `rule_severity` is the worst-of-three from a hand-tuned table:

```python
_RULE_SEVERITY = {"normal": 0.0, "low": 0.3, "high": 0.5, "abnormal": 0.7, "anomaly": 1.0}
```

Per-sensor thresholds (all in `config.py`):

| Threshold | Value | What it gates |
| --- | --- | --- |
| `temp_high` | 80.0 °C | temperature `≥80` → status `"high"` |
| `temp_critical` | 90.0 °C | temperature `≥90` → status `"anomaly"` |
| `vib_abnormal` | 2.0 G | vibration `≥2.0` → status `"abnormal"` |
| `vib_critical` | 3.0 G | vibration `≥3.0` → status `"anomaly"` |
| `acoustic_high` | 1200.0 Hz | acoustic `≥1200` → status `"high"` |
| `acoustic_critical` | 1800.0 Hz | acoustic `≥1800` → status `"anomaly"` |

A judge asking "what fires an alert?" gets a literal answer from this
table — no statistics required.

### The bearing-wear combo rule

In `services/sensor_fusion.py`:

```python
if temp_status in ("high", "anomaly") and vib_status in ("abnormal", "anomaly"):
    alerts.append(f"Machine {reading.machine_id}: possible bearing wear detected")
```

The reasoning is domain-physical: a bearing that's failing tends to
both *vibrate more* and *run hotter*. Either symptom alone has many
possible causes (hot day; loose mount). Both together is a much
narrower diagnosis. The combo rule fires a specific alert string that
neither single-channel rule would, so the operator sees an actionable
hypothesis instead of two separate complaints.

This is the simplest version of "knowledge-engineered features over a
generic ML score" — exactly the kind of thing a real
condition-monitoring system layers on top of the model.

---

## 5. Walking Through the Dashboard, Element by Element

Faisal asked for this section explicitly: *يشرح البيانات اللي تظهر في الداشبورد اني مني فاهمه* — explain every element on the screen. Open `apps/dashboard.py` alongside this section.

### Header strip (top of page)

Three Streamlit `st.metric` cards rendered in a 3-column row.

- **System status.** Bound to `latest.system_status`. Renders the
  string (`"online"`, `"degraded"`, or `"offline"`) prefixed by an
  emoji from `_SYSTEM_EMOJI`: 🟢 online, 🟡 degraded, 🔴 offline. With
  no readings yet, this card defaults to "🔴 offline".
- **Active robots.** Bound to `latest.active_robots`. Computed inside
  `SensorFusion`: count of unique `node_id`s whose last-seen timestamp
  is within `config.active_robot_window_seconds = 30` seconds of the
  current reading's timestamp. So if robot_1, robot_2, robot_3 all
  emitted in the last 30 s, this reads 3.
- **Readings processed.** `len(log)` — the count of `ProcessedReading`s
  in `st.session_state["processed_log"]`. Capped at `_MAX_LOG_LEN =
  500` for memory hygiene.

### Health gauge (top-left, ~35% width)

A Plotly `Indicator` gauge bound to `latest.health_score`. Three coloured
zones, visible on the dial:

- 0–40: red (#e74c3c)
- 40–70: yellow (#f1c40f)
- 70–100: green (#2ecc71)

The number under the needle has a "/100" suffix. The score is computed
in `SensorFusion` from the formula in §4: `health = 100·(1 − 0.6·ml − 0.4·rule)`,
clamped to [0, 100], rounded to int.

When the gauge sits at 28 (red zone), what you're saying out loud to
the judge: "rule severity is 0.7 — at least one sensor is in
'abnormal' or 'anomaly'; the ML model agrees the reading is far from
normal at ~0.74, so the blended score lands at 28."

### Three sensor cards (top-right, ~65% width)

Three columns, one per sensor. Each shows:

- **Bold label** ("Temperature" / "Vibration" / "Acoustic").
- **Big number + unit** — `latest.processed[key].value` and `.unit`
  (units are hard-coded inside `SensorFusion`: °C, G, Hz).
- **Status badge** — colored circle from `_STATUS_EMOJI` (🟢 normal,
  🟡 high, 🔵 low, 🟠 abnormal, 🔴 anomaly) followed by the literal
  status string in a code box.
- **Trend arrow** — ↑ up, ↓ down, → stable, plus the literal trend
  string.

Worked example: when the temperature card reads `85.2 °C 🟡 high ↑
up`, it means temperature is currently in `"high"` status (≥ 80 but <
90 — i.e. above `config.temp_high` and below `config.temp_critical`)
and the latest reading is more than 5 % above the average of the
previous (up to 5) readings for this machine. The trend reads `"up"`
when `current > 1.05 * mean(prior)`, `"down"` when `current < 0.95 *
mean(prior)`, otherwise `"stable"`. With fewer than 2 prior readings,
trend defaults to `"stable"`.

### Trend chart (middle row, 70% width)

Plotly `make_subplots(rows=3, cols=1, shared_xaxes=True)` with three
stacked time-series:

- **Top subplot:** Temperature (°C). Two horizontal dashed lines:
  orange at `config.temp_high = 80`, red at `config.temp_critical = 90`.
- **Middle subplot:** Vibration (G). Orange dash at
  `config.vib_abnormal = 2.0`, red dash at `config.vib_critical = 3.0`.
- **Bottom subplot:** Acoustic (Hz). Orange dash at
  `config.acoustic_high = 1200`, red dash at `config.acoustic_critical
  = 1800`.

Each line is one machine. With "All" selected in the sidebar, every
machine that has been observed gets its own colour and a legend entry
(once, on the top subplot — the other subplots reuse the same
`legendgroup` so the line stays visible while the legend entry doesn't
duplicate). With a specific machine selected, only its three lines are
drawn and the legend is hidden.

The horizontal lines are how a judge can see *at a glance* "this
reading is past the warning line / past the critical line".

### Alerts panel (middle row, 30% width)

Iterates `log` in reverse (newest first), flattens each
`ProcessedReading.alerts` (a `list[str]`) into the panel, capped at
`_MAX_ALERTS = 20`. Each alert is rendered with `st.error` showing the
HH:MM:SS timestamp, the machine_id, and the alert text. If the log is
empty, an info box says "No alerts yet."; if the log has readings but
no alerts, a green success box says "All sensors nominal."

What triggers an alert (from `services/sensor_fusion.py`):

- Temperature `"high"` or `"anomaly"` → `"Machine X overheating (T°C)"`.
- Vibration `"abnormal"` or `"anomaly"` → `"Machine X excessive vibration (V G)"`.
- Acoustic `"high"` or `"anomaly"` → `"Machine X acoustic anomaly (A Hz)"`.
- Temperature high/anomaly **and** vibration abnormal/anomaly → `"Machine X: possible bearing wear detected"` (in addition to the two single-sensor alerts).

A `"normal"` reading produces no alerts.

### Bottom expander — Raw vs Processed JSON

`st.expander("Raw vs processed (latest reading)")`, collapsed by
default. When opened, two columns side by side:

- **Left:** `latest.raw.model_dump_json(indent=2)` — the exact Contract A
  bytes that came in (well, the validated Pydantic representation of
  them). Includes `node_id`, `machine_id`, `timestamp`, and the three
  numeric fields.
- **Right:** `latest.model_dump_json(indent=2)` — the full Contract B,
  including the per-sensor evaluations (status + trend), the health
  score, the alerts, the system status, the active-robot count.

Why this expander matters for the demo: it is the *proof* that the AI
layer is doing real work, not just rendering a number. A judge can
see the raw triple `{ temperature: 85.2, vibration: 2.4, acoustic: 1500 }`
on the left and the rich, statused, alerted `ProcessedReading` on the
right, and understand that everything between those two JSONs is
`SensorFusion` making decisions.

### Sidebar

- **Title:** "MeshSense Controls".
- **Machine selector:** `st.selectbox("Machine", ["All"] + sorted(unique
  machine_ids))`. Driven by what's currently in the log. Selecting a
  specific machine filters the trend chart.
- **Reset session button.** Clears `st.session_state["processed_log"]`
  and `st.session_state["last_processed_idx"]`, then `st.rerun()`. **Caveat:**
  the cached `MemoryHistoryStore` and `SensorFusion` survive the rerun (they
  live in `@st.cache_resource`), so after pressing Reset every line in the
  raw stream gets re-processed and re-appended to the same store. Cosmetic
  — the deque is bounded — but worth knowing if you press it mid-demo.
  Listed in §12.

That's the entire UI. Every pixel is bound to a specific field of
`ProcessedReading`.

---

## 6. End-to-End: How One Reading Becomes a Dashboard Update

This is the longest section deliberately. We trace one single reading
all the way through the system. Worked example:

> robot_2 scans M-3 at 12:00:00 UTC. Sensors read **temperature =
> 85.2 °C, vibration = 2.4 G, acoustic = 1500 Hz**.

### Step 1 — `apps/mock_hardware.py` constructs a `RawSensorReading`

Inside `mock_hardware.py`'s main loop:

```python
reading = RawSensorReading(
    node_id="robot_2",
    machine_id="M-3",
    timestamp=datetime.now(timezone.utc),
    temperature=85.2,
    vibration=2.4,
    acoustic_level=1500.0,
)
```

The Pydantic model validates — wrong types, missing fields, or extra
fields would raise here (because `model_config = ConfigDict(extra="forbid")`).
A line in stdout reads `[FAULT] M-3 (robot_2) t=85.2 v=2.4 a=1500.0`.

### Step 2 — `FileStreamSink` writes the JSONL line

```python
sink.write_raw(reading)
```

This is implemented in `adapters/stream_file.py` as:

```python
def write_raw(self, reading: RawSensorReading) -> None:
    with self._raw_path.open("a", encoding="utf-8") as fh:
        fh.write(reading.model_dump_json() + "\n")
```

Open-append-close per write: the dashboard sees the new line on its
next poll because the OS has flushed and closed the file handle.

The file `data/raw_stream.jsonl` now ends with a line like:

```json
{"node_id":"robot_2","machine_id":"M-3","timestamp":"2026-04-25T12:00:00Z","temperature":85.2,"vibration":2.4,"acoustic_level":1500.0}
```

### Step 3 — Dashboard auto-refresh fires (~1.5 s later)

`st_autorefresh(interval=1500, key="ms_refresh")` is a Streamlit
component that re-runs the script at a fixed cadence. So roughly 1.5 s
after the line was appended, `apps/dashboard.py` re-executes top-to-bottom.

### Step 4 — `FileStreamSource` reads the file and yields the new reading

```python
source = FileStreamSource(config.raw_stream_path)
all_readings = list(source.read())
new_readings = all_readings[st.session_state["last_processed_idx"]:]
```

`source.read()` opens the file, iterates lines, JSON-parses each,
validates each as a `RawSensorReading`. Malformed lines log a warning
and skip. Then the dashboard takes the slice of *new* readings — the
ones beyond what we processed last time.

### Step 5 — `SensorFusion.process()` runs

```python
fusion = _fusion()
for raw in new_readings:
    processed = fusion.process(raw)
    log.append(processed)
```

Inside `SensorFusion.process(reading)`:

**5a. Active-robot tracking.**
```python
self._recent_robots["robot_2"] = reading.timestamp  # 12:00:00
```

**5b. History append.**
```python
self._store.append(reading)
```
The `MemoryHistoryStore`'s deque for `"M-3"` gains this reading at the
right end.

**5c. Fetch prior history (excluding current).**
```python
prior_window = self._store.recent("M-3", config.history_trend_window + 1)  # 5 + 1 = 6
# strip last if it equals current timestamp (it does)
prior = prior_window[:-1]   # the previous up-to-5 readings for M-3
```

For this worked example, suppose the previous 5 M-3 readings on file
had temperatures `[34, 35, 33, 36, 35]`, vibrations `[0.4, 0.4, 0.4, 0.4, 0.5]`,
acoustics `[500, 510, 490, 520, 510]`. (These are healthy values — the
fault at 12:00:00 is a sudden spike.)

**5d. Per-sensor status.**
- `_temperature_status(85.2)`: 85.2 ≥ `temp_high (80)` and < `temp_critical (90)` → `"high"`
- `_vibration_status(2.4)`: 2.4 ≥ `vib_abnormal (2.0)` and < `vib_critical (3.0)` → `"abnormal"`
- `_acoustic_status(1500.0)`: 1500 ≥ `acoustic_high (1200)` and < `acoustic_critical (1800)` → `"high"`

**5e. Per-sensor trend.** Each compares current to mean(prior):
- temperature: mean([34, 35, 33, 36, 35]) = 34.6. 85.2 > 1.05 × 34.6 = 36.33 → `"up"`.
- vibration: mean([0.4, 0.4, 0.4, 0.4, 0.5]) = 0.42. 2.4 > 1.05 × 0.42 = 0.441 → `"up"`.
- acoustic: mean([500, 510, 490, 520, 510]) = 506. 1500 > 1.05 × 506 = 531.3 → `"up"`.

**5f. ML score.**
```python
ml_score = self._detector.score(85.2, 2.4, 1500.0)   # ≈ 0.72 (synthetic-trained, near the canonical "faulty" point of 0.7394)
```

This number wobbles a few percent across retrainings of the synthetic
model, but it lands comfortably above the 0.7 calibration target.

**5g. Rule severity.**
```python
rule_severity = max(0.5,    # high temp
                    0.7,    # abnormal vib
                    0.5)    # high acoustic
              = 0.7
```

**5h. Health score.**
```python
health_raw = 100.0 * (1.0 - 0.6*0.72 - 0.4*0.7)
           = 100.0 * (1.0 - 0.432 - 0.28)
           = 100.0 * 0.288
           = 28.8
health_score = 29
```

(Approximate, because `ml_score` is approximate. With the
canonical 0.7394 from the calibration test the health score lands at
~28.) Either way: deep red zone on the gauge.

**5i. Alerts.** All three single-sensor rules fire, plus the
combo:

```
[
  "Machine M-3 overheating (85.2°C)",
  "Machine M-3 excessive vibration (2.4 G)",
  "Machine M-3 acoustic anomaly (1500 Hz)",
  "Machine M-3: possible bearing wear detected"
]
```

**5j. System status.** `non_normal = 3` (all three sensors); `health =
29`. The `online` branch wants `non_normal ≤ 1` AND `health ≥ 60`:
both fail. The `offline` branch wants `health < 25`: 29 ≥ 25, so no. So
we land in `"degraded"`.

**5k. Active robots.** Suppose robot_1 emitted at 11:59:55 and robot_3
emitted at 11:59:48. Window is 30 s, current timestamp is 12:00:00. So
robot_2 (now), robot_1 (5 s ago, in window), robot_3 (12 s ago, in
window) are all active. `active_robots = 3`.

### Step 6 — `ProcessedReading` is appended to the session log

```python
log.append(processed)
if len(log) > _MAX_LOG_LEN:    # 500
    del log[: len(log) - _MAX_LOG_LEN]
```

### Step 7 — Dashboard renders

In the same script execution, the rest of `dashboard.py` runs and:

- **Header strip**: shows "🟡 degraded", "Active robots: 3", "Readings processed: <count+1>".
- **Health gauge**: needle drops to 29; sits in the red 0–40 zone.
- **Sensor cards**:
  - Temperature: `85.2 °C 🟡 high ↑ up`
  - Vibration: `2.4 G 🟠 abnormal ↑ up`
  - Acoustic: `1500.0 Hz 🟡 high ↑ up`
- **Trend chart**: the M-3 lines spike: temperature crosses both
  threshold lines visibly, vibration crosses the orange `vib_abnormal`
  line, acoustic crosses the orange `acoustic_high` line.
- **Alerts panel**: gains four red entries — overheating, excessive
  vibration, acoustic anomaly, possible bearing wear.
- **Raw vs processed expander**: opens to show on the left the bare
  `{node_id, machine_id, timestamp, temperature, vibration, acoustic_level}`
  and on the right the full `ProcessedReading` with statuses, trends,
  health 29, four alerts, system_status `"degraded"`, active_robots 3.

End-to-end latency: file write → file read → fusion → render is bounded
by the 1.5 s autorefresh interval. The actual compute inside
`SensorFusion` for one reading is ~ms — sub-millisecond for the rule
work, low milliseconds for the IsolationForest score.

---

## 7. When Is a Machine "Faulty"? Answering With Specifics

This section is the threshold reference card. Every number is quoted
straight from `config.py` and `services/sensor_fusion.py`.

### Per-sensor status thresholds

| Sensor | "normal" | "high" | "abnormal" | "anomaly" |
| --- | --- | --- | --- | --- |
| Temperature (°C) | `5 ≤ T < 80` | `80 ≤ T < 90` (`temp_high`) | — | `T ≥ 90` (`temp_critical`) |
| Vibration (G) | `V < 2.0` | — | `2.0 ≤ V < 3.0` (`vib_abnormal`) | `V ≥ 3.0` (`vib_critical`) |
| Acoustic (Hz) | `A < 1200` | `A ≥ 1200` (`acoustic_high`) | — | `A ≥ 1800` (`acoustic_critical`) |

Plus the unusual one: temperature `< 5 °C` is tagged `"low"` (a sensor
disconnect / icing edge case). No other sensor uses `"low"`. Empty cells
in the table are statuses that simply don't exist for that sensor —
vibration never gets a `"high"` rung, acoustic and temperature never
get an `"abnormal"` rung. This is intentional and matches the rule
functions in `services/sensor_fusion.py`.

### Rule-severity table

```python
{"normal": 0.0, "low": 0.3, "high": 0.5, "abnormal": 0.7, "anomaly": 1.0}
```

Per reading, `rule_severity = max(severity(t_status), severity(v_status), severity(a_status))`.

### Health-score formula

```python
health = round(100 * (1 - 0.6 * ml_score - 0.4 * rule_severity))   # clamped to [0, 100]
```

The weights are `config.health_ml_weight = 0.6` and
`config.health_rule_weight = 0.4`. They sum to 1.0 (deliberately) so the
formula degenerates correctly: a perfectly normal reading gives `health
= 100`; a worst-case reading (`ml = 1.0`, `rule = 1.0`) gives `health = 0`.

### System-status logic

In prose:

- **`"online"`** if **both** of these are true: at most one of the
  three sensors is non-normal, **and** health score is ≥ 60.
- **`"offline"`** if health score is below 25 (regardless of how many
  sensors are non-normal). This represents a machine in a clearly
  unsafe state.
- **`"degraded"`** otherwise — anything in between. This is the
  catch-all "we're seeing problems but it's not catastrophic" state.

A consequence of this logic: a machine can show `"degraded"` with two
mildly-high sensors and a health of 70, just because `non_normal = 2 >
1`. That's intentional. The system is honest about being uncertain.

### When does an alert reach the operator?

Path:

1. Robot writes a `RawSensorReading` to `data/raw_stream.jsonl`.
2. Within ~1.5 s (the autorefresh interval), the dashboard re-runs.
3. `SensorFusion.process()` evaluates the reading and produces a
   `ProcessedReading` with its `alerts: list[str]`.
4. The alerts panel renders the new alerts at the top, capped at the
   most recent 20.

There is **no email, no SMS, no push notification, no escalation
hierarchy** in the MVP. The operator sees alerts on the dashboard. In
Phase 2 we add a `NotificationSink` adapter — exactly the same
"implements an interface, plugged in by `apps/`" pattern as everything
else.

---

## 8. How to Test Every Piece Yourself

Concrete commands. Run from the project root with the venv active.

### 8.1 The full pipeline

```bash
python apps/verify_pipeline.py
```

What it tests: trains the model fresh, runs `mock_hardware.py` for ~5
seconds at fault probability 0.5, processes every line through
`SensorFusion`, validates every Contract-B field, then walks the AST of
every project module to enforce layer discipline.

Expected output (last few lines):

```
[verify] Generated <N> raw readings
[verify] Running sensor fusion on every reading...
[verify] <X> normal, <Y> with alerts
[verify] Checking layer discipline...
[verify] Layer discipline maintained

[verify] ✓ ALL CHECKS PASSED — pipeline healthy + architecture sound
```

If it fails: read the assertion message — every assert in the file has
a human-readable error string. The most common failure mode is the
training assert (`healthy score not < 0.5`), which means the model
artifact is stale or the calibration drifted; the fix is to re-run
`python apps/train_model.py` and inspect the printed scores.

### 8.2 The detector alone

A 5-line script:

```python
from adapters.detector_iforest import IForestDetector
from config import config

d = IForestDetector().load(config.model_path)
for name, args in [
    ("healthy", (30.0, 0.4,  500.0)),
    ("faulty",  (85.0, 2.5, 1500.0)),
]:
    print(f"{name}: {d.score(*args):.4f}")
```

Expected (approximately):

```
healthy: 0.4148
faulty: 0.7394
```

Failure interpretation: if `healthy ≥ 0.5` or `faulty ≤ 0.7`, the model
is broken — re-run `python apps/train_model.py` to regenerate.

### 8.3 The fusion alone

```python
from datetime import datetime, timezone
from adapters.detector_iforest import IForestDetector
from adapters.store_memory import MemoryHistoryStore
from services.sensor_fusion import SensorFusion
from core.contracts import RawSensorReading
from config import config

fusion = SensorFusion(IForestDetector().load(config.model_path), MemoryHistoryStore())

ts = datetime.now(timezone.utc)
def rd(t, v, a, m="M-3"):
    return RawSensorReading(node_id="robot_1", machine_id=m, timestamp=ts,
                            temperature=t, vibration=v, acoustic_level=a)

for label, raw in [
    ("normal", rd(30, 0.4, 500)),
    ("warm",   rd(55, 0.7, 700)),
    ("faulty", rd(85, 2.5, 1500)),
]:
    p = fusion.process(raw)
    print(f"{label:6s}: health={p.health_score:3d}  status={p.system_status}  alerts={len(p.alerts)}")
    assert p.processed["temperature"].status in ("normal","high","anomaly")
```

Expected (approximately):

```
normal: health= 90  status=online    alerts=0
warm:   health= 65  status=online    alerts=0       (or degraded if non_normal>1)
faulty: health= 28  status=degraded  alerts=4
```

### 8.4 The mock hardware alone

```bash
python apps/mock_hardware.py --reset --duration 5 --fault-prob 0.3
wc -l data/raw_stream.jsonl
head -1 data/raw_stream.jsonl
```

Expected:

```
[OK] M-3 (robot_2) t=33.5 v=0.41 a=510.0
...
mock_hardware stopped
       5 data/raw_stream.jsonl    (+/- 1)
{"node_id":"robot_...","machine_id":"M-...","timestamp":"...","temperature":...,"vibration":...,"acoustic_level":...}
```

Failure interpretation: if zero lines are written, the `--reset` ran
but the script exited before the first emission — check that
`config.raw_stream_path` is writable.

### 8.5 The dashboard alone (headless)

```bash
streamlit run apps/dashboard.py --server.headless true
```

Expected: a "You can now view your Streamlit app in your browser" line
plus a local URL. Open it. With no `mock_hardware.py` running, you
should see "🔴 offline", "Active robots: 0", "Readings processed: 0",
and an info box "Waiting for sensor data — start
`apps/mock_hardware.py` to begin streaming."

### 8.6 The full demo

Two terminals:

```bash
# Terminal 1
python apps/mock_hardware.py --reset --fault-prob 0.3

# Terminal 2
streamlit run apps/dashboard.py
```

Within ~3 s of starting the mock, the dashboard moves from "offline"
to populated. Within ~10 s you should see a few alerts. Increase
`--fault-prob` to push more alerts faster.

---

## 9. Migrating From Mock Hardware to Real ESP32 — The Concrete Steps

Faisal asked: *كيف راح نخليه ياخد من الهاردوير وكيف يدخلها*. Here is
the specific plan.

### The integration boundary

The hardware team's ESP32 firmware will emit JSON over WebSocket at
something like `ws://<robot-ip>:81/`. **Our backend's job** is to
consume those frames and turn each one into a `RawSensorReading`
exactly matching Contract A — the same JSON shape `mock_hardware.py`
writes today.

From the dashboard's perspective, **nothing changes**. From
`SensorFusion`'s perspective, **nothing changes**. From `core/`'s
perspective, **nothing changes**. We are adding one adapter and one
small entry point.

### Contract A — what the hardware team must emit

```json
{
  "node_id": "robot_1",
  "machine_id": "M-3",
  "timestamp": "2026-04-25T12:00:00Z",
  "temperature": 85.2,
  "vibration": 2.4,
  "acoustic_level": 1500
}
```

The exact field names, types, and units (°C, G, Hz). `timestamp` must
be ISO 8601 with timezone (UTC `Z` or explicit offset). Extra fields
are forbidden — Pydantic rejects them under `extra="forbid"`.

This is the only thing the hardware team has to agree to. Everything
else is on us.

### Option A — recommended for the hackathon

The robots open WebSocket connections to a central ingest server we
run; that server normalises each frame to Contract A and appends it to
`data/raw_stream.jsonl`. The dashboard already reads from that file
unchanged.

Two new files (do **not** create them in this MVP — the skeleton below
is for the integration sprint):

- `adapters/stream_websocket.py` — implements `StreamSource` for
  inbound WebSocket frames (or wraps a callback).
- `apps/ingest_server.py` — runs the WebSocket server, validates each
  frame as Contract A, writes via `FileStreamSink`.

**Skeleton — not yet implemented in this MVP:**

```python
# apps/ingest_server.py — INTEGRATION SPRINT, not in MVP
"""WebSocket ingest: ESP32 -> RawSensorReading -> FileStreamSink."""
import asyncio
import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import websockets  # pip install websockets

from adapters.stream_file import FileStreamSink
from core.contracts import RawSensorReading

logger = logging.getLogger(__name__)
sink = FileStreamSink()

async def handler(ws):
    async for message in ws:
        try:
            payload = json.loads(message)
            reading = RawSensorReading.model_validate(payload)
            sink.write_raw(reading)
            logger.info("ingested %s/%s @ %s",
                        reading.machine_id, reading.node_id, reading.timestamp)
        except Exception as exc:
            logger.warning("dropped malformed frame: %s", exc)

async def main(host: str = "0.0.0.0", port: int = 8765) -> None:
    async with websockets.serve(handler, host, port):
        logger.info("ingest_server listening on ws://%s:%d", host, port)
        await asyncio.Future()  # run forever

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
```

That's it. Run `python apps/ingest_server.py` in place of
`mock_hardware.py`, and the rest of the system is unchanged.

### Option B — Phase-2 cleaner

Replace the JSONL file with a real broker (Kafka or Redis Streams).
This requires:

- A new `adapters/stream_kafka.py` implementing both `StreamSource` and
  `StreamSink`.
- One line change in `apps/dashboard.py`: replace
  `FileStreamSource(config.raw_stream_path)` with
  `KafkaStreamSource(topic=..., group_id=...)`.
- Operational addition: a Kafka broker URL in `config.py`.

That's it for the dashboard. The mock and the WebSocket adapter from
Option A also write to the broker instead of the file. `services/`,
`core/`, and the rule logic all remain untouched.

### The one precondition

Hand the hardware team this paragraph:

> Each ESP32 frame must be a JSON object with exactly these fields:
> `node_id` (string, the robot identifier), `machine_id` (string, the
> machine being scanned), `timestamp` (ISO 8601 with timezone),
> `temperature` (number, °C), `vibration` (number, G), `acoustic_level`
> (number, Hz). No additional fields. Send one frame per reading. We
> validate strictly — extra or missing fields will be rejected at the
> ingest server.

If they meet that contract, the integration is mostly a configuration
problem on our side: WebSocket URL, port, auth token if any.

---

## 10. What Phase 2 Looks Like (After the Hackathon)

Five concrete steps, each scoped to "one new file + one line change".

### 10.1 WebSocket / Kafka ingestion (the hardware leap)

- **New file:** `adapters/stream_websocket.py` (Option A) or
  `adapters/stream_kafka.py` (Option B), each implementing
  `StreamSource`. Both return `Iterator[RawSensorReading]` — the
  websocket adapter wraps an async queue, the Kafka adapter wraps a
  consumer iterator.
- **One-line change:** the `FileStreamSource(...)` instantiation in
  `apps/dashboard.py` (and `apps/ingest_server.py` for Option A).
- **Untouched:** `services/`, `core/`, all other adapters, `config.py`
  (modulo a new field for the Kafka URL).

The hardware team writes the firmware that emits Contract A; we own
the adapter that consumes it. Their code never imports our code; our
code never assumes anything about their stack.

### 10.2 MIMII-trained autoencoder (the AI leap)

- **New file:** `adapters/detector_autoencoder.py` implementing
  `AnomalyDetector`. The `score(...)` method returns reconstruction
  error normalised through a sigmoid — same 0–1 contract as today.
  Training reads MIMII `.wav` clips, extracts mel-spectrogram windows,
  trains a small encoder/decoder, and writes a `.pkl` (or `.pt`).
- **One-line change:** the `_detector()` factory in
  `apps/dashboard.py`. Plus `apps/train_model.py` is rewritten to
  drive the new training pipeline.
- **Untouched:** `services/sensor_fusion.py` — it still does
  `score = self._detector.score(t, v, a)` and blends it with the rule
  layer. The fusion does not know what model it's talking to.

The benefit beyond accuracy: we get a real precision/recall number on a
real test set and can publish it confidently.

### 10.3 TimescaleDB / Postgres history (the persistence leap)

- **New file:** `adapters/store_postgres.py` implementing
  `HistoryStore`. `append(reading)` does an `INSERT`; `recent(machine_id,
  n)` does a `SELECT ... ORDER BY ts DESC LIMIT n` (then reverses to
  oldest-first to match the in-memory contract).
- **One-line change:** the `_store()` factory in `apps/dashboard.py`.
  Plus a connection string in `config.py`.
- **Untouched:** `services/sensor_fusion.py` calls only `append()` and
  `recent()` on the interface, neither of which knows about SQL.

Operational benefit: history survives dashboard restarts; trends
persist across sessions; you can query historical incidents.

### 10.4 Flutter native dashboard (the UX leap)

- **New project:** a Flutter app that consumes `ProcessedReading` JSON
  from a small WebSocket relay. The relay reads from
  `processed_stream.jsonl` (or a Kafka `processed` topic) and forwards.
- **No backend code changes** — the relay is a few dozen lines, the
  contract is unchanged.
- **Streamlit dashboard stays** as the engineering control panel —
  it's the right tool for showing raw vs. processed JSON side by side
  during debugging.

### 10.5 Multi-agent swarm consensus (the differentiator)

This is the project's namesake and is currently a Session-4 stretch
goal — not implemented in the MVP. The intended design:

- A new service `services/consensus.py` that, on receiving an anomaly
  from one robot, polls neighbouring robots' recent readings on the
  same `machine_id` within a short time window. If ≥ N of them agree
  on the anomaly, the alert fires. Otherwise the reading is logged but
  suppressed.
- This service would sit *between* the per-reading fusion and the
  alert sink. It does not replace `SensorFusion` — it filters its
  alerts.
- **What changes:** new file in `services/`, new wiring in `apps/`.
  `core/`, `adapters/`, and `SensorFusion` are unchanged. The
  consensus service consumes `ProcessedReading`s and emits a filtered
  stream of confirmed alerts.

If a judge asks "where's the swarm?" the honest answer is: "the
architecture is consensus-ready — the service that does the voting is
the one stretch goal we deferred. The reason we could defer it is
because it doesn't change anything below it. Adding it is purely
additive."

---

## 11. Demo Script for Judges (90 seconds)

Run the dashboard before the demo starts. Have `mock_hardware.py`
**not** running yet. Have a terminal open ready to start it.

> "MeshSense is a predictive-maintenance backend for a swarm of mobile
> sensor robots. Each robot streams temperature, vibration, and
> acoustic data; the backend decides in about a second whether each
> machine is healthy, suspect, or in fault."

[Click on the dashboard tab. Show the empty state.]

> "Right now the dashboard is idle — no robot has emitted yet. System
> status is offline, zero readings processed."

[Switch to the terminal. Run `python apps/mock_hardware.py --reset
--fault-prob 0.3`.]

> "I'm starting the mock hardware emitter. In production this will be
> the ESP32 fleet — same JSON shape, same code path. Watch the
> dashboard."

[Wait ~3 seconds. The dashboard updates: header now shows "online" or
"degraded", active robots populates, sensor cards fill.]

> "Each tile is a sensor — temperature, vibration, acoustic. Status
> badge plus trend arrow. The gauge is the blended health score: 60 %
> ML model, 40 % rule severity."

[Wait until a fault triggers — usually within 10 seconds. Health drops
into the red zone, alerts panel fills.]

> "There's the fault. Health dropped to the red zone, four alerts —
> overheating, vibration, acoustic, and the bearing-wear combo rule.
> Notice the trend chart: M-X spikes through the threshold lines
> we read straight from `config.py`."

[Open the bottom expander.]

> "This is the part I want judges to see. On the left is exactly what
> the hardware sent — the raw Contract-A JSON. On the right is what
> the backend made of it — the processed Contract-B JSON, with
> per-sensor statuses, trends, the health score, and the alerts. The
> distance between those two JSONs is the AI layer doing real work."

[Close the expander.]

> "And to the architecture point: this isn't just a dashboard — it's
> an architecture that lets us swap in real ESP32 hardware, real
> industrial ML, and real persistence without rewriting the business
> logic. The fusion service in the middle stays exactly as you see it
> today."

[Stop. ~90 seconds total.]

---

## 12. Known Limitations & Honest Caveats

- **Synthetic training data, not real machinery.** The IsolationForest
  is trained on Gaussian samples that *imitate* normal vs. faulty
  readings. It has never seen a real bearing failure or a real motor
  fault. Phase-2 plan: retrain on MIMII (industrial-sound dataset);
  the score interface is unchanged.
- **No real hardware integration yet.** The mock emitter is the only
  data source. The integration plan in §9 is concrete but unbuilt.
- **No persistence across restarts.** The history store is in-memory
  (`MemoryHistoryStore`) and the JSONL file gets truncated whenever
  `mock_hardware.py --reset` runs or the dashboard's "Reset session"
  is pressed. Phase-2 plan: `PostgresHistoryStore` + Kafka topic.
- **Dashboard "Reset session" doesn't fully reset.** It clears the
  session log and the read cursor, but the cached `MemoryHistoryStore`
  and `SensorFusion` persist (they live in `@st.cache_resource`). After
  reset, every line in the JSONL gets reprocessed and the in-memory
  history sees duplicates for the first ~100 readings (until the
  bounded deque wraps). Cosmetic, but worth knowing — don't press
  Reset mid-demo.
- **No swarm consensus implemented.** It's the project's namesake; the
  architecture supports it cleanly (see §10.5) but the service file
  doesn't exist yet. Stretch.
- **No barcode scanner implemented.** Originally on the Session-4
  list; deferred. Stretch.
- **Health-score formula is a sensible default, not validated against
  real outcomes.** The 0.6/0.4 ML/rule weights and the rule-severity
  table were chosen by hand to feel right against the demo cases. A
  proper calibration would weigh ML higher once it's trained on real
  data; until then 60/40 keeps the human-readable rules in charge.
- **No authentication, no multi-user, no production logging.** The
  dashboard is single-user, the JSONL file is world-readable, log
  output is `print()` and `logging.getLogger`. All fine for the
  hackathon, all in scope for a real deployment.
- **`active_robots` is timestamp-based, not heartbeat-based.** A robot
  that goes silent for 30 seconds disappears from the count even if it
  is healthy and just not currently emitting on a machine we're
  observing. This is correct under the current contract (the robot's
  "last seen" is its last emission) but a real fleet-status view would
  separate "in radio range" from "currently scanning a machine".
- **One service, one fusion strategy.** All readings get the same
  60/40 blend, the same threshold table, the same combo rule. A real
  deployment would tune these per-machine-class. The architecture
  supports that — `SensorFusion` could be parameterised by
  `machine_id` — but the MVP does not.

The principle behind this section: a judge who senses dishonesty will
dig into your weak spots. A judge who senses calibrated honesty will
trust the rest of the demo. List the gaps before they have to find
them.

---

*End of PROJECT_GUIDE.md*
