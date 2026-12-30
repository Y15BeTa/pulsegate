"""Office text modality: Group chat bursts, batch emails, and calendar reminders.

Performs lightweight zero-token normalization, noise-filler filtering (e.g. "+1",
emoji-only chatter), and deterministic conversation/content fingerprinting.
"""

from __future__ import annotations

import hashlib
import re

from pulsegate.adapters.base import SignalAdapter
from pulsegate.schema import Modality, PriorityHint, RawSignal, UnifiedEvent

LOW_SIGNAL_FILLER = {
    "+1",
    "1",
    "ok",
    "okay",
    "收到",
    "好的",
    "哈哈",
    "哈哈哈",
    "哈哈哈哈",
    "666",
    "👍",
    "👏",
    "😂",
    "thanks",
    "thx",
    "lol",
}

URGENT_TEXT_KEYWORDS = (
    "p0",
    "故障",
    "宕机",
    "线上事故",
    "上线失败",
    "紧急",
    "立刻",
    "马上",
    "outage",
    "sev0",
    "sev1",
    "incident",
    "production down",
    "starts in 5 min",
    "5分钟后开始",
)


def normalize_text_for_fingerprint(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    cleaned = re.sub(r"[^\w\u4e00-\u9fff ]+", "", cleaned)
    return cleaned


class OfficeTextAdapter(SignalAdapter):
    """Unified adapter for office chat, email, and calendar signals."""

    def __init__(
        self,
        name: str = "office_text",
        modality: Modality = Modality.CHAT,
        drop_trivial_fillers: bool = True,
        duplicate_window_sec: float = 30.0,
    ) -> None:
        super().__init__(name=name, modality=modality)
        self.drop_trivial_fillers = drop_trivial_fillers
        self.duplicate_window_sec = duplicate_window_sec
        self._recent_fingerprints: dict[str, float] = {}

    def reset_state(self) -> None:
        self._recent_fingerprints.clear()

    def _process(self, signal: RawSignal) -> UnifiedEvent | None:
        payload = signal.payload
        text = str(payload.get("text") or payload.get("subject") or "").strip()
        body = str(payload.get("body", "")).strip()
        sender = str(payload.get("sender", "unknown"))
        channel = str(payload.get("channel", signal.source))

        # L1 zero-token drop for pure filler bursts in group chat
        norm_text = text.strip().lower()
        if (
            self.drop_trivial_fillers
            and signal.modality == Modality.CHAT
            and norm_text in LOW_SIGNAL_FILLER
        ):
            return None

        # Exact/near-duplicate content suppression within short L1 window
        fp_basis = normalize_text_for_fingerprint(f"{channel}:{text}")
        fp_hash = hashlib.sha1(fp_basis.encode()).hexdigest()[:12]
        dedup_key = f"{signal.modality.value}:{channel}:{fp_hash}"

        last_ts = self._recent_fingerprints.get(dedup_key)
        if last_ts is not None and (signal.ts - last_ts) <= self.duplicate_window_sec:
            return None
        self._recent_fingerprints[dedup_key] = signal.ts

        # Determine initial priority hint
        combined = f"{text} {body}".lower()
        is_urgent = any(kw in combined for kw in URGENT_TEXT_KEYWORDS)
        minutes_until = payload.get("minutes_until")
        if signal.modality == Modality.CALENDAR and minutes_until is not None:
            if float(minutes_until) <= 10.0:
                is_urgent = True

        if is_urgent:
            priority = PriorityHint.P0
        elif signal.modality == Modality.CALENDAR:
            priority = PriorityHint.P1
        elif bool(payload.get("is_marketing", False)) or "newsletter" in combined or "推广" in combined:
            priority = PriorityHint.P3
        else:
            priority = PriorityHint.P2

        prefix = {
            Modality.CHAT: f"Chat/{channel}/{sender}",
            Modality.EMAIL: f"Email/{sender}",
            Modality.CALENDAR: f"Calendar/{channel}",
        }.get(signal.modality, signal.source)

        snippet = text if not body else f"{text} — {body[:80]}"
        return UnifiedEvent(
            event_id=signal.signal_id,
            ts=signal.ts,
            source=signal.source,
            modality=signal.modality,
            dedup_key=dedup_key,
            priority_hint=priority,
            summary=f"[{prefix}] {snippet}",
            payload_ref=f"{signal.modality.value}://{channel}/{signal.signal_id}",
            metadata={
                "sender": sender,
                "channel": channel,
                "text": text,
                "body": body,
                "is_marketing": bool(payload.get("is_marketing", False)),
                "minutes_until": minutes_until,
                "wall_hour": signal.wall_hour,
                "scenario": signal.scenario,
            },
        )
