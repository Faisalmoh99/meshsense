# MeshSense — Project Memory for Claude Code

> This file is loaded automatically by Claude Code at the start of every session.
> It contains the stable, never-changes context. Per-session task lists live in
> separate session prompts pasted as the first user message.

---

## Project identity

**Name:** MeshSense — Industrial predictive maintenance via mobile sensor agents
**Hackathon:** Agenticthon (3 days, May 7–9, 2026)
**Owner:** Faisal Adel — AI & Data Systems Lead

A swarm of mobile robots patrols a factory listening to machines via acoustic +
vibration + thermal sensors. When one robot detects an anomaly, nearby robots
verify via multi-agent consensus before raising an alert. Owner's scope is the
**backend, dashboard, mock hardware, and barcode reader** — not firmware, not
robot navigation.

---

## What you (Claude Code) build vs. don't build

**You build:**
- Python backend that ingests sensor data and outputs anomaly decisions
- Streamlit dashboard showing raw + processed data live
- Mock hardware emitter so dev work doesn't block on the hardware team
- Barcode reader (OpenCV + pyzbar) — opt-in, Session 4
- Swarm consensus simulation — opt-in, Session 4

**You don't touch:**
- ESP32 firmware (other team)
- Robot navigation / motors (out of scope entirely)
- Pitch deck / industrial domain content (other team)

---

## Architecture — the layered design (NEVER violate)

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

**Why this matters:** Phase-2 production migration (Kafka, Postgres,
autoencoder, Flutter) becomes a *swap* of adapters, not a rewrite. The
business logic in `services/` is written once and survives unchanged.

**Hard rules:**
- `core/*.py` → stdlib + `pydantic` only. No other project imports.
- `services/*.py` → from `core/` and `config` only. NEVER `adapters/` or `apps/`.
- `adapters/*.py` → from `core/` and `config` only. NEVER `services/`, `apps/`, or other adapters.
- `apps/*.py` → may import from anywhere. This is the only wiring layer.
- All `__init__.py` are empty — no re-exports.
- `apps/verify_pipeline.py` runs an AST-based check enforcing this. Any
  PR that breaks layering fails verification.

---

## Final file layout (across all 4 sessions)

```
meshsense/
├── data/                          # runtime: stream files + model artifacts
│   └── .gitkeep
├── core/
│   ├── __init__.py                # empty
│   ├── interfaces.py              # ABCs: StreamSource, StreamSink, AnomalyDetector, HistoryStore
│   └── contracts.py               # Pydantic v2 models for Contracts A and B
├── adapters/
│   ├── __init__.py                # empty
│   ├── stream_file.py             # FileStreamSource + FileStreamSink (JSONL)
│   ├── detector_iforest.py        # IsolationForest implementation
│   └── store_memory.py            # in-memory deque per machine
├── services/
│   ├── __init__.py                # empty
│   └── sensor_fusion.py           # combines detector + rules → Contract B
├── apps/
│   ├── __init__.py                # empty
│   ├── mock_hardware.py           # emits Contract A every ~1s
│   ├── train_model.py             # one-time training entry point
│   ├── dashboard.py               # Streamlit UI
│   └── verify_pipeline.py         # end-to-end + AST layer check
├── config.py                      # single source of truth for all tunables
├── requirements.txt
├── .gitignore
├── CLAUDE.md                      # this file
└── README.md
```

---

## Data contracts (FIXED — never change shape or field names)

**Contract A — hardware → backend:**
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

**Contract B — backend → dashboard:**
```json
{
  "machine_id": "M-3",
  "timestamp": "2026-04-25T12:00:00Z",
  "raw": { "temperature": 85.2, "vibration": 2.4, "acoustic_level": 1500 },
  "processed": {
    "temperature": { "value": 85.2, "unit": "°C", "status": "high",     "trend": "up" },
    "vibration":   { "value": 2.4,  "unit": "G",  "status": "abnormal", "trend": "up" },
    "acoustic":    { "value": 1500, "unit": "Hz", "status": "anomaly",  "trend": "stable" }
  },
  "health_score": 35,
  "alerts": ["Machine M-3 overheating", "Possible bearing wear detected"],
  "system_status": "online",
  "active_robots": 5
}
```

**Status enums (use exactly these strings via `typing.Literal`):**
- per-sensor `status`: `"normal" | "high" | "low" | "abnormal" | "anomaly"`
- `system_status`: `"online" | "degraded" | "offline"`
- `trend`: `"up" | "down" | "stable"`
- `health_score`: integer 0–100

---

## Engineering standards

- Python 3.11+
- Pydantic v2 API: `model_dump()`, `model_validate()` — never `dict()` or `parse_obj()`
- All paths via `pathlib.Path`, never string concatenation
- All datetimes timezone-aware UTC: `datetime.now(timezone.utc)`
- Type hints on every function signature
- Docstrings on every module and public function
- No silent `except:` — catch specific exceptions
- `logging.getLogger(__name__)` in modules; `print()` allowed only in `apps/`
- All thresholds, paths, tunables come from `config.py` — no magic numbers in code

---

## Anti-hallucination protocol (apply to every task)

1. **Verify before invent.** Never guess an API. Run `python -c "help(X)"`,
   read docs, or write a 3-line standalone test before using a library function.
2. **Run every script you write.** Import or execute it after writing.
3. **Pin assumptions.** Top-of-file docstring states inputs, outputs,
   dependencies, and (for adapters) which interface and which Phase-2
   replacement.
4. **When stuck, say so.** If 2 attempts fail, stop and ask. No `# TODO: fix later`.
   No silent placeholders.
5. **Self-review checklist** (run after every task — see communication
   protocol in each session prompt).
6. **No invented metrics or facts.** Pick a sensible default and disclose it.
7. **Layer discipline.** Before every `import`, ask: does this respect the
   dependency rules? If not, stop and ask.

---

## Communication protocol (apply to every task in every session)

After each task, respond with:

```
## Task N — <name>

### What I built
### Files created/modified
### Verification I ran
### Self-review checklist
□ Code executes without ImportError: <YES/NO>
□ Code executes without errors on main path: <YES/NO>
□ Used only library functions I verified exist: <YES/NO>
□ File paths exist or are created at runtime: <YES/NO>
□ Data contracts respected: <YES/NO>
□ Layer discipline respected: <YES/NO>
□ All magic numbers/paths read from config: <YES/NO>
□ I actually ran what I claim to have run: <YES/NO>
### Status
### Questions or concerns
```

Do not proceed to task N+1 until task N's verification passed. Do not
batch multiple tasks into one report.

---

## Session map

The build is split across 4 focused Claude Code sessions. The full task
list for each session is provided as the first user message in that
session — this file is just the persistent context.

- **Session 1 — Foundation:** requirements, config, core/contracts, core/interfaces
- **Session 2 — Adapters + training:** store_memory, detector_iforest, stream_file, train_model
- **Session 3 — Runtime:** sensor_fusion, mock_hardware, dashboard
- **Session 4 — Verification + docs:** verify_pipeline, README, opt-in stretch features

Each session ends with a handoff block stating which artifacts exist and
what the next session can rely on. Each session starts with a preflight
check that aborts if the previous session's outputs are missing.
