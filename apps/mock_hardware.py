"""Mock hardware emitter — produces realistic Contract A readings.

This is an `apps/` script: it wires concrete adapters together. It picks a
random (machine, robot) pair each cycle, draws Gaussian healthy values with
the occasional persistent multi-cycle fault, and writes each reading to the
raw JSONL stream via `FileStreamSink`. The dashboard reads from that same
file independently.

Inputs:        CLI flags (`--reset`, `--fault-prob`, `--interval`, `--duration`)
               with defaults from `config`.
Outputs:       Appends `RawSensorReading` JSONL lines to
               `config.raw_stream_path` and prints one tagged status line per
               emission to stdout.
Dependencies:  stdlib (`argparse`, `random`, `time`, `datetime`, `logging`),
               `core.contracts`, `adapters.stream_file`, `config`.

Phase-2 note:
    The real ESP32 firmware will produce identical Contract-A JSON over MQTT
    or HTTP. Replacing this script with a Kafka producer leaves the rest of
    the pipeline untouched.

Fault model:
    A `dict[str, dict]` per-machine fault state holds {"countdown", "channels"}.
    When the chosen machine has countdown==0, we roll `--fault-prob`; on a
    hit we pick 1–3 of {temperature, vibration, acoustic} and start a
    persistence window of `config.mock_fault_persistence_cycles`. While
    countdown>0 those channels keep emitting faulty values; the countdown
    decrements each time that machine is emitted.
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow `python apps/mock_hardware.py` to find project-root packages.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import config  # noqa: E402
from adapters.stream_file import FileStreamSink  # noqa: E402
from core.contracts import RawSensorReading  # noqa: E402

logger = logging.getLogger(__name__)

_CHANNELS: tuple[str, ...] = ("temperature", "vibration", "acoustic")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emit synthetic Contract-A sensor readings to the raw stream."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Truncate the raw stream file before starting.",
    )
    parser.add_argument(
        "--fault-prob",
        type=float,
        default=config.mock_fault_probability,
        help="Per-cycle probability of starting a new fault on a healthy machine.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=config.mock_interval_seconds,
        help="Seconds to sleep between emissions.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional max runtime in seconds (default: run until Ctrl+C).",
    )
    return parser.parse_args(argv)


def _healthy_values() -> tuple[float, float, float]:
    """Draw healthy readings with realistic Gaussian noise, clipped to plausible ranges."""
    temperature = max(25.0, min(50.0, random.gauss(35.0, 3.0)))
    vibration = max(0.1, min(0.7, random.gauss(0.4, 0.1)))
    acoustic = max(200.0, min(700.0, random.gauss(500.0, 80.0)))
    return temperature, vibration, acoustic


def _apply_fault(
    healthy: tuple[float, float, float], faulty_channels: set[str]
) -> tuple[float, float, float]:
    """Override the affected channels with uniform-draw faulty values."""
    temperature, vibration, acoustic = healthy
    if "temperature" in faulty_channels:
        temperature = random.uniform(78.0, 95.0)
    if "vibration" in faulty_channels:
        vibration = random.uniform(2.0, 4.0)
    if "acoustic" in faulty_channels:
        acoustic = random.uniform(1300.0, 2200.0)
    return temperature, vibration, acoustic


def _start_fault() -> set[str]:
    """Pick 1–3 channels at random to corrupt for the persistence window."""
    k = random.randint(1, 3)
    return set(random.sample(_CHANNELS, k))


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.reset and config.raw_stream_path.exists():
        config.raw_stream_path.unlink()

    sink = FileStreamSink()
    fault_state: dict[str, dict] = {}  # machine_id -> {"countdown": int, "channels": set[str]}

    started = time.perf_counter()
    cycle = 0
    try:
        while True:
            machine_id = random.choice(config.mock_machines)
            node_id = random.choice(config.mock_robots)

            state = fault_state.get(machine_id)
            if state is None or state["countdown"] <= 0:
                if random.random() < args.fault_prob:
                    state = {
                        "countdown": config.mock_fault_persistence_cycles,
                        "channels": _start_fault(),
                    }
                    fault_state[machine_id] = state
                else:
                    state = None

            healthy = _healthy_values()
            if state is not None:
                temperature, vibration, acoustic = _apply_fault(healthy, state["channels"])
                tag = "[FAULT]"
                state["countdown"] -= 1
                if state["countdown"] <= 0:
                    fault_state.pop(machine_id, None)
            else:
                temperature, vibration, acoustic = healthy
                tag = "[OK]"

            reading = RawSensorReading(
                node_id=node_id,
                machine_id=machine_id,
                timestamp=datetime.now(timezone.utc),
                temperature=round(temperature, 2),
                vibration=round(vibration, 3),
                acoustic_level=round(acoustic, 1),
            )
            sink.write_raw(reading)

            print(
                f"{tag} {machine_id} ({node_id}) "
                f"t={reading.temperature} v={reading.vibration} a={reading.acoustic_level}",
                flush=True,
            )

            cycle += 1
            if args.duration is not None and (time.perf_counter() - started) >= args.duration:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("mock_hardware stopped", flush=True)
        return 0

    print("mock_hardware stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
