"""In-memory implementation of `core.interfaces.HistoryStore`.

Implements:    `core.interfaces.HistoryStore`
Inputs:        `RawSensorReading` instances appended one at a time
Outputs:       Lists of recent `RawSensorReading` per machine, oldest-first
Dependencies:  stdlib (`collections.deque`, `logging`),
               `core.contracts`, `core.interfaces`, `config`
Phase-2 replacement:
    `adapters.store_postgres.PostgresHistoryStore` — persists readings to
    TimescaleDB and answers `recent()` via SQL window queries.
"""
from collections import deque
from typing import Deque
import logging

from config import config
from core.contracts import RawSensorReading
from core.interfaces import HistoryStore

logger = logging.getLogger(__name__)


class MemoryHistoryStore(HistoryStore):
    """Bounded per-machine ring buffers of recent raw readings."""

    def __init__(self) -> None:
        self._buffers: dict[str, Deque[RawSensorReading]] = {}
        self._maxlen: int = config.history_max_per_machine

    def append(self, reading: RawSensorReading) -> None:
        buf = self._buffers.get(reading.machine_id)
        if buf is None:
            buf = deque(maxlen=self._maxlen)
            self._buffers[reading.machine_id] = buf
        buf.append(reading)

    def recent(self, machine_id: str, n: int) -> list[RawSensorReading]:
        buf = self._buffers.get(machine_id)
        if buf is None or n <= 0:
            return []
        if n >= len(buf):
            return list(buf)
        return list(buf)[-n:]
