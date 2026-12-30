"""Abstract SignalAdapter interface for PulseGate multimodal signal ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from pulsegate.schema import AdapterStats, Modality, RawSignal, UnifiedEvent


class SignalAdapter(ABC):
    """Decoupled signal adapter performing zero-token L1 preprocessing.

    Implementations may wrap offline deterministic replay streams or optional
    live capture drivers (disabled by default to avoid OS permission prompts).
    """

    name: str
    modality: Modality

    def __init__(self, name: str, modality: Modality) -> None:
        self.name = name
        self.modality = modality
        self._received = 0
        self._dropped = 0
        self._emitted = 0

    def ingest(self, signal: RawSignal) -> UnifiedEvent | None:
        """Process a raw signal at L1; return UnifiedEvent or None if filtered out."""
        self._received += 1
        event = self._process(signal)
        if event is None:
            self._dropped += 1
            return None
        self._emitted += 1
        return event

    def process_stream(self, signals: Iterable[RawSignal]) -> list[UnifiedEvent]:
        """Batch-process an iterable of raw signals."""
        events: list[UnifiedEvent] = []
        for sig in signals:
            ev = self.ingest(sig)
            if ev is not None:
                events.append(ev)
        return events

    def reset_stats(self) -> None:
        self._received = 0
        self._dropped = 0
        self._emitted = 0

    def stats(self) -> AdapterStats:
        return AdapterStats(
            adapter_name=self.name,
            modality=self.modality,
            received=self._received,
            dropped_l1=self._dropped,
            emitted=self._emitted,
        )

    @abstractmethod
    def _process(self, signal: RawSignal) -> UnifiedEvent | None:
        """Subclass hook returning a UnifiedEvent or None when dropped at L1."""
