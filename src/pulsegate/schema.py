"""Unified LLM-friendly event schema and shared data models for PulseGate."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Modality(str, Enum):
    """Supported multimodal signal modalities."""

    AUDIO = "audio"
    DEVICE_METRIC = "device_metric"
    SCREEN = "screen"
    CHAT = "chat"
    EMAIL = "email"
    CALENDAR = "calendar"


class PriorityHint(str, Enum):
    """Normalized priority hints assigned by adapters or routing rules."""

    P0 = "P0"  # Critical / urgent: immediate attention
    P1 = "P1"  # High: timely attention or escalation
    P2 = "P2"  # Normal: batch digest
    P3 = "P3"  # Low: log-only or noise candidate


PRIORITY_ORDER: dict[PriorityHint, int] = {
    PriorityHint.P0: 0,
    PriorityHint.P1: 1,
    PriorityHint.P2: 2,
    PriorityHint.P3: 3,
}


class UnifiedEvent(BaseModel):
    """LLM-friendly normalized event format produced by SignalAdapters.

    Raw high-frequency payloads are kept out of main chat history; only compact
    structured summaries and payload references pass downstream.
    """

    event_id: str = Field(..., description="Globally unique deterministic event identifier")
    ts: float = Field(..., description="Timestamp in seconds (epoch or replay offset)")
    source: str = Field(..., description="Logical signal source, e.g. mic.desk, im.casual_group")
    modality: Modality = Field(..., description="Normalized signal modality")
    dedup_key: str = Field(..., description="Deterministic fingerprint for L1/L2 deduplication")
    priority_hint: PriorityHint = Field(
        default=PriorityHint.P2, description="Initial priority hint before rule/model triage"
    )
    summary: str = Field(..., description="Compact human/LLM-readable event summary")
    payload_ref: str = Field(
        default="", description="Relative or logical reference to raw payload (never local abs path)"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured adapter attributes (channel, metric_name, metric_value, wall_hour, etc.)",
    )

    def to_compact_dict(self) -> dict[str, Any]:
        """Minimal JSON representation suitable for low-token LLM prompts."""
        return {
            "id": self.event_id,
            "ts": round(self.ts, 2),
            "src": self.source,
            "mod": self.modality.value,
            "pri": self.priority_hint.value,
            "summary": self.summary,
        }


class RawSignal(BaseModel):
    """Raw multimodal signal emitted by sensors, OS telemetry, or replay streams."""

    signal_id: str
    ts: float
    source: str
    modality: Modality
    payload: dict[str, Any] = Field(default_factory=dict)
    wall_hour: int = Field(default=14, ge=0, le=23, description="Local wall-clock hour for time rules")
    scenario: str = Field(default="general", description="Benchmark scenario tag")


class UserChatTurn(BaseModel):
    """Interactive user chat request scheduled on Lane 0."""

    chat_id: str
    ts: float
    message: str
    wall_hour: int = Field(default=14, ge=0, le=23)


class ProactiveAlert(BaseModel):
    """Active user-facing notification emitted by L3/L4."""

    alert_id: str
    event_id: str
    ts: float
    source: str
    modality: Modality
    priority: PriorityHint
    title: str
    message: str
    rule_id: str | None = None
    latency_ms: float = 0.0


class DigestEntry(BaseModel):
    """Compressed entry stored in the L4 incremental Event Digest workbench."""

    digest_id: str
    ts_start: float
    ts_end: float
    source: str
    modality: Modality
    event_count: int
    summary: str
    sample_event_ids: list[str] = Field(default_factory=list)


class AdapterStats(BaseModel):
    """Zero-token L1 filtering metrics per adapter."""

    adapter_name: str
    modality: Modality
    received: int = 0
    dropped_l1: int = 0
    emitted: int = 0

    @property
    def drop_rate(self) -> float:
        return self.dropped_l1 / self.received if self.received > 0 else 0.0
