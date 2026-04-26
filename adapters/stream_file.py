"""JSONL-backed implementations of `core.interfaces.StreamSource` and `StreamSink`.

Implements:    `core.interfaces.StreamSource`, `core.interfaces.StreamSink`
Inputs:        On the source side — a JSONL file whose lines parse as
               `RawSensorReading`. On the sink side — `RawSensorReading`
               and `ProcessedReading` instances written one per line.
Outputs:       Source yields `RawSensorReading` objects; sinks append
               JSONL records and return `None`.
Dependencies:  stdlib (`json`, `logging`, `pathlib`),
               `core.contracts`, `core.interfaces`, `config`.
Phase-2 replacement:
    `adapters.stream_kafka.KafkaStreamSource` /
    `adapters.stream_kafka.KafkaStreamSink` — same interfaces, backed by a
    Kafka consumer/producer.

Design notes:
    - `FileStreamSource.read()` is a one-shot snapshot of the file's current
      contents (NOT a tail). The dashboard polls on its own cadence, so tail
      semantics are unnecessary and would add complexity.
    - Sinks open-append-close per write so external readers (the dashboard,
      the verifier) immediately see new lines.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from config import config
from core.contracts import ProcessedReading, RawSensorReading
from core.interfaces import StreamSink, StreamSource

logger = logging.getLogger(__name__)


class FileStreamSource(StreamSource):
    """Reads `RawSensorReading` records from a JSONL file."""

    def __init__(self, path: Path = config.raw_stream_path) -> None:
        self._path: Path = path

    def read(self, limit: int | None = None) -> Iterator[RawSensorReading]:
        if not self._path.exists():
            return
        yielded = 0
        with self._path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    payload = json.loads(stripped)
                    reading = RawSensorReading.model_validate(payload)
                except (json.JSONDecodeError, ValidationError) as exc:
                    logger.warning(
                        "Skipping malformed line %d in %s: %s",
                        line_no,
                        self._path,
                        exc,
                    )
                    continue
                yield reading
                yielded += 1
                if limit is not None and yielded >= limit:
                    return


class FileStreamSink(StreamSink):
    """Appends `RawSensorReading` and `ProcessedReading` records as JSONL."""

    def __init__(
        self,
        raw_path: Path = config.raw_stream_path,
        processed_path: Path = config.processed_stream_path,
    ) -> None:
        self._raw_path: Path = raw_path
        self._processed_path: Path = processed_path
        self._raw_path.parent.mkdir(parents=True, exist_ok=True)
        self._processed_path.parent.mkdir(parents=True, exist_ok=True)

    def write_raw(self, reading: RawSensorReading) -> None:
        with self._raw_path.open("a", encoding="utf-8") as fh:
            fh.write(reading.model_dump_json() + "\n")

    def write_processed(self, reading: ProcessedReading) -> None:
        with self._processed_path.open("a", encoding="utf-8") as fh:
            fh.write(reading.model_dump_json() + "\n")
