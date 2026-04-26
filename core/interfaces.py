"""Abstract interfaces for the swappable layers.

Phase-2 production migration replaces the MVP adapters with production
implementations behind these same interfaces. Services and apps depend on
these abstractions — never on concrete adapter classes.
"""
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from core.contracts import RawSensorReading, ProcessedReading


class StreamSource(ABC):
    """Yields raw sensor readings from some source.

    MVP impl: `adapters.stream_file.FileStreamSource` (tails a JSONL file).
    Phase-2 impl: `adapters.stream_kafka.KafkaStreamSource` (Kafka consumer).
    """

    @abstractmethod
    def read(self, limit: int | None = None) -> Iterator[RawSensorReading]:
        """Yield up to `limit` readings (or all available if None)."""


class StreamSink(ABC):
    """Accepts raw or processed readings to some destination.

    MVP impl: `adapters.stream_file.FileStreamSink` (appends JSONL).
    Phase-2 impl: `adapters.stream_kafka.KafkaStreamSink` (Kafka producer).
    """

    @abstractmethod
    def write_raw(self, reading: RawSensorReading) -> None: ...

    @abstractmethod
    def write_processed(self, reading: ProcessedReading) -> None: ...


class AnomalyDetector(ABC):
    """Returns a continuous anomaly score in [0, 1] for one sensor reading.

    Convention: 0.0 = perfectly normal, 1.0 = severe anomaly.

    MVP impl: `adapters.detector_iforest.IForestDetector` (IsolationForest).
    Phase-2 impl: `adapters.detector_autoencoder.AutoencoderDetector` (MIMII).
    """

    @abstractmethod
    def score(self, temperature: float, vibration: float, acoustic_level: float) -> float:
        """Return anomaly score in [0.0, 1.0]."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the trained model to disk."""

    @abstractmethod
    def load(self, path: Path) -> "AnomalyDetector":
        """Load model state from disk IN-PLACE and return self for chaining.

        Usage convention (apps and verify scripts rely on this):
            detector = IForestDetector().load(config.model_path)
        Implementations MUST mutate self and return self.
        """


class HistoryStore(ABC):
    """Stores recent readings per machine for trend computation.

    MVP impl: `adapters.store_memory.MemoryHistoryStore` (deque per machine).
    Phase-2 impl: `adapters.store_postgres.PostgresHistoryStore` (TimescaleDB).
    """

    @abstractmethod
    def append(self, reading: RawSensorReading) -> None: ...

    @abstractmethod
    def recent(self, machine_id: str, n: int) -> list[RawSensorReading]:
        """Return up to n most recent readings for a machine, oldest-first."""
