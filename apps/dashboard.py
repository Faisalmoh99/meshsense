"""MeshSense Streamlit dashboard — live Contract-B view of the sensor fleet.

This is the wiring layer that proves the AI pipeline end-to-end. It tails
the raw stream produced by `apps/mock_hardware.py` (or the real hardware in
Phase 2), feeds each new reading through `services.sensor_fusion.SensorFusion`
with a real `IForestDetector` and `MemoryHistoryStore` injected, and renders
the resulting `ProcessedReading` objects in real time.

Inputs:        `config.raw_stream_path` (JSONL of Contract A) + the trained
               detector at `config.model_path`.
Outputs:       Renders a Streamlit page; nothing is written to disk.
Dependencies:  `streamlit`, `streamlit_autorefresh`, `plotly`, `pandas`,
               `core.contracts`, `services.sensor_fusion`,
               `adapters.{stream_file, detector_iforest, store_memory}`,
               `config`.

Run:    streamlit run apps/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run apps/dashboard.py` to find project-root packages.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from streamlit_autorefresh import st_autorefresh  # noqa: E402

from adapters.detector_iforest import IForestDetector  # noqa: E402
from adapters.store_memory import MemoryHistoryStore  # noqa: E402
from adapters.stream_file import FileStreamSource  # noqa: E402
from config import config  # noqa: E402
from core.contracts import ProcessedReading  # noqa: E402
from services.sensor_fusion import SensorFusion  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants                                                                   #
# --------------------------------------------------------------------------- #

_MAX_LOG_LEN = 500
_MAX_ALERTS = 20

_STATUS_EMOJI = {
    "normal": "🟢",
    "high": "🟡",
    "low": "🔵",
    "abnormal": "🟠",
    "anomaly": "🔴",
}
_TREND_ARROW = {"up": "↑", "down": "↓", "stable": "→"}
_SYSTEM_EMOJI = {"online": "🟢", "degraded": "🟡", "offline": "🔴"}

# --------------------------------------------------------------------------- #
# Page setup + auto-refresh                                                   #
# --------------------------------------------------------------------------- #

st.set_page_config(page_title="MeshSense", layout="wide", page_icon="🔧")
st_autorefresh(interval=1500, key="ms_refresh")

# --------------------------------------------------------------------------- #
# Cached resources — these hold state across Streamlit reruns.                #
# DO NOT "fix" the @st.cache_resource decorators by switching to             #
# @st.cache_data: SensorFusion's _recent_robots dict and the history store   #
# need to persist across reruns, which only @st.cache_resource provides.     #
# --------------------------------------------------------------------------- #


@st.cache_resource
def _detector() -> IForestDetector:
    return IForestDetector().load(config.model_path)


@st.cache_resource
def _store() -> MemoryHistoryStore:
    return MemoryHistoryStore()


@st.cache_resource
def _fusion() -> SensorFusion:
    return SensorFusion(detector=_detector(), store=_store())


# --------------------------------------------------------------------------- #
# Session-state init                                                          #
# --------------------------------------------------------------------------- #

if "processed_log" not in st.session_state:
    st.session_state["processed_log"] = []  # list[ProcessedReading]
if "last_processed_idx" not in st.session_state:
    st.session_state["last_processed_idx"] = 0


# --------------------------------------------------------------------------- #
# Read raw stream + process new readings                                      #
# --------------------------------------------------------------------------- #

source = FileStreamSource(config.raw_stream_path)
all_readings = list(source.read())
new_readings = all_readings[st.session_state["last_processed_idx"]:]

fusion = _fusion()
log: list[ProcessedReading] = st.session_state["processed_log"]
for raw in new_readings:
    processed = fusion.process(raw)
    log.append(processed)
    if len(log) > _MAX_LOG_LEN:
        del log[: len(log) - _MAX_LOG_LEN]
st.session_state["last_processed_idx"] = len(all_readings)

# --------------------------------------------------------------------------- #
# Sidebar                                                                     #
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("MeshSense Controls")
    machine_options = ["All"] + sorted({p.machine_id for p in log})
    selected_machine = st.selectbox("Machine", machine_options, index=0)
    if st.button("Reset session"):
        st.session_state["processed_log"] = []
        st.session_state["last_processed_idx"] = 0
        st.rerun()

# Apply the selector to every downstream UI element (gauge, cards, alerts).
# The trend chart filters internally on the same `selected_machine`.
if selected_machine == "All":
    filtered_log = log
else:
    filtered_log = [p for p in log if p.machine_id == selected_machine]

# --------------------------------------------------------------------------- #
# Header strip                                                                #
# --------------------------------------------------------------------------- #

st.title("🔧 MeshSense — Live Fleet Telemetry")

if selected_machine != "All" and log and not filtered_log:
    st.info(f"No readings for {selected_machine} yet.")

latest: ProcessedReading | None = filtered_log[-1] if filtered_log else None

h1, h2, h3 = st.columns(3)
if latest is not None:
    sys_emoji = _SYSTEM_EMOJI.get(latest.system_status, "⚪")
    h1.metric("System status", f"{sys_emoji} {latest.system_status}")
    h2.metric("Active robots", latest.active_robots)
else:
    h1.metric("System status", "🔴 offline")
    h2.metric("Active robots", 0)
h3.metric("Readings processed", len(log))

st.divider()

# --------------------------------------------------------------------------- #
# Top row — gauge (35%) + sensor cards (65%)                                  #
# --------------------------------------------------------------------------- #

gauge_col, cards_col = st.columns([35, 65])

with gauge_col:
    health_value = latest.health_score if latest is not None else 0
    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=health_value,
            number={"suffix": " /100"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1f77b4"},
                "steps": [
                    {"range": [0, 40], "color": "#e74c3c"},
                    {"range": [40, 70], "color": "#f1c40f"},
                    {"range": [70, 100], "color": "#2ecc71"},
                ],
            },
            title={"text": "Health Score"},
        )
    )
    gauge_fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(gauge_fig, use_container_width=True)

with cards_col:
    st.subheader("Latest sensor evaluation")
    c1, c2, c3 = st.columns(3)
    if latest is None:
        c1.info("No data yet")
        c2.info("No data yet")
        c3.info("No data yet")
    else:
        for col, key, label in (
            (c1, "temperature", "Temperature"),
            (c2, "vibration", "Vibration"),
            (c3, "acoustic", "Acoustic"),
        ):
            ev = latest.processed[key]
            badge = _STATUS_EMOJI.get(ev.status, "⚪")
            arrow = _TREND_ARROW.get(ev.trend, "→")
            col.markdown(
                f"**{label}**\n\n"
                f"## {ev.value} {ev.unit}\n\n"
                f"{badge} `{ev.status}`  {arrow} `{ev.trend}`"
            )

st.divider()

# --------------------------------------------------------------------------- #
# Middle row — trend chart (left 70%) + alerts panel (right 30%)              #
# --------------------------------------------------------------------------- #

trend_col, alerts_col = st.columns([7, 3])

with trend_col:
    st.subheader("Sensor trends")
    if not log:
        st.info("Waiting for sensor data — start `apps/mock_hardware.py` to begin streaming.")
    else:
        rows = [
            {
                "timestamp": p.timestamp,
                "machine_id": p.machine_id,
                "temperature": p.raw.temperature,
                "vibration": p.raw.vibration,
                "acoustic": p.raw.acoustic_level,
            }
            for p in log
        ]
        df = pd.DataFrame(rows)
        if selected_machine != "All":
            df = df[df["machine_id"] == selected_machine]

        trend_fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=["Temperature (°C)", "Vibration (G)", "Acoustic (Hz)"],
        )

        machines_to_plot = (
            sorted(df["machine_id"].unique())
            if selected_machine == "All"
            else [selected_machine]
        )
        show_legend = selected_machine == "All"

        for machine in machines_to_plot:
            sub = df[df["machine_id"] == machine].sort_values("timestamp")
            if sub.empty:
                continue
            trend_fig.add_trace(
                go.Scatter(
                    x=sub["timestamp"], y=sub["temperature"], mode="lines+markers",
                    name=machine, legendgroup=machine, showlegend=show_legend,
                ),
                row=1, col=1,
            )
            trend_fig.add_trace(
                go.Scatter(
                    x=sub["timestamp"], y=sub["vibration"], mode="lines+markers",
                    name=machine, legendgroup=machine, showlegend=False,
                ),
                row=2, col=1,
            )
            trend_fig.add_trace(
                go.Scatter(
                    x=sub["timestamp"], y=sub["acoustic"], mode="lines+markers",
                    name=machine, legendgroup=machine, showlegend=False,
                ),
                row=3, col=1,
            )

        # Threshold reference lines from config.
        trend_fig.add_hline(y=config.temp_high, line_dash="dash", line_color="orange", row=1, col=1)
        trend_fig.add_hline(y=config.temp_critical, line_dash="dash", line_color="red", row=1, col=1)
        trend_fig.add_hline(y=config.vib_abnormal, line_dash="dash", line_color="orange", row=2, col=1)
        trend_fig.add_hline(y=config.vib_critical, line_dash="dash", line_color="red", row=2, col=1)
        trend_fig.add_hline(y=config.acoustic_high, line_dash="dash", line_color="orange", row=3, col=1)
        trend_fig.add_hline(y=config.acoustic_critical, line_dash="dash", line_color="red", row=3, col=1)

        trend_fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(trend_fig, use_container_width=True)

with alerts_col:
    st.subheader("Alerts")
    if not filtered_log:
        st.info("No alerts yet.")
    else:
        recent_alerts: list[tuple] = []  # (timestamp, machine_id, text)
        for p in reversed(filtered_log):
            for text in p.alerts:
                recent_alerts.append((p.timestamp, p.machine_id, text))
                if len(recent_alerts) >= _MAX_ALERTS:
                    break
            if len(recent_alerts) >= _MAX_ALERTS:
                break

        if not recent_alerts:
            st.success("All sensors nominal.")
        else:
            for ts, mid, text in recent_alerts:
                st.error(f"**{ts.strftime('%H:%M:%S')}** · {mid}  \n{text}")

st.divider()

# --------------------------------------------------------------------------- #
# Bottom expander — raw vs processed JSON                                     #
# --------------------------------------------------------------------------- #

with st.expander("Raw vs processed (latest reading)", expanded=False):
    if latest is None:
        st.info("No reading processed yet.")
    else:
        rj, pj = st.columns(2)
        with rj:
            st.markdown("**Raw (Contract A)**")
            st.code(latest.raw.model_dump_json(indent=2), language="json")
        with pj:
            st.markdown("**Processed (Contract B)**")
            st.code(latest.model_dump_json(indent=2), language="json")
