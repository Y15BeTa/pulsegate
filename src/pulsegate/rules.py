"""Versioned JSON Rule DSL, hot-reload/rollback engine, and Chat NL rule compiler.

Rules execute at zero-token L2 (and propagate metric threshold overrides to L1).
"""

from __future__ import annotations

import copy
import json
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from pulsegate.schema import Modality, PriorityHint, UnifiedEvent


class RuleAction(str, Enum):
    NOTIFY_NOW = "notify_now"
    DIGEST_LATER = "digest_later"
    LOG_ONLY = "log_only"
    IGNORE = "ignore"


class TimeWindow(BaseModel):
    start_hour: int = Field(default=0, ge=0, le=23)
    end_hour: int = Field(default=23, ge=0, le=23)

    def matches(self, wall_hour: int) -> bool:
        if self.start_hour <= self.end_hour:
            return self.start_hour <= wall_hour <= self.end_hour
        return wall_hour >= self.start_hour or wall_hour <= self.end_hour


class RuleCondition(BaseModel):
    sources: list[str] = Field(default_factory=list, description="Exact or substring match on event.source")
    modalities: list[Modality] = Field(default_factory=list)
    keywords_any: list[str] = Field(default_factory=list)
    min_priority: PriorityHint | None = None
    metric_name: str | None = None
    metric_gte: float | None = None
    metric_lte: float | None = None
    time_window: TimeWindow | None = None
    is_marketing: bool | None = None

    def matches(self, event: UnifiedEvent) -> bool:
        if self.modalities and event.modality not in self.modalities:
            return False
        if self.sources:
            src_lower = event.source.lower()
            chan_lower = str(event.metadata.get("channel", "")).lower()
            if not any(
                s.lower() in src_lower or s.lower() in chan_lower
                for s in self.sources
            ):
                return False
        if self.time_window is not None:
            wall_hour = int(event.metadata.get("wall_hour", 14))
            if not self.time_window.matches(wall_hour):
                return False
        if self.is_marketing is not None:
            if bool(event.metadata.get("is_marketing", False)) != self.is_marketing:
                return False
        if self.min_priority is not None:
            order = {PriorityHint.P0: 0, PriorityHint.P1: 1, PriorityHint.P2: 2, PriorityHint.P3: 3}
            if order[event.priority_hint] > order[self.min_priority]:
                return False
        if self.metric_name is not None:
            if event.metadata.get("metric_name") != self.metric_name:
                return False
            val = event.metadata.get("metric_value")
            if val is None:
                return False
            val_f = float(val)
            if self.metric_gte is not None and val_f < self.metric_gte:
                return False
            if self.metric_lte is not None and val_f > self.metric_lte:
                return False
        if self.keywords_any:
            haystack = f"{event.summary} {event.metadata.get('text', '')} {event.metadata.get('transcript', '')}".lower()
            if not any(kw.lower() in haystack for kw in self.keywords_any):
                return False
        return True


class RoutingRule(BaseModel):
    rule_id: str
    description: str
    priority: int = Field(default=50, description="Lower number = evaluated first")
    enabled: bool = True
    condition: RuleCondition = Field(default_factory=RuleCondition)
    action: RuleAction


class RuleSet(BaseModel):
    version: int = 1
    note: str = "default rules"
    rules: list[RoutingRule] = Field(default_factory=list)
    metric_thresholds: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {
            "cpu_pct": {"warn": 85.0, "critical": 95.0},
            "mem_pct": {"warn": 82.0, "critical": 94.0},
            "battery_pct": {"warn": 15.0, "critical": 8.0},
            "disk_pct": {"warn": 90.0, "critical": 96.0},
        }
    )


def build_default_ruleset() -> RuleSet:
    """Sensible out-of-the-box zero-token L2 rules."""
    return RuleSet(
        version=1,
        note="Default PulseGate L2 routing policy",
        rules=[
            RoutingRule(
                rule_id="r-p0-urgent",
                description="Immediately triage and notify all P0 urgent events",
                priority=10,
                condition=RuleCondition(min_priority=PriorityHint.P0),
                action=RuleAction.NOTIFY_NOW,
            ),
            RoutingRule(
                rule_id="r-marketing-ignore",
                description="Drop promotional & marketing emails at zero token cost",
                priority=20,
                condition=RuleCondition(modalities=[Modality.EMAIL], is_marketing=True),
                action=RuleAction.IGNORE,
            ),
            RoutingRule(
                rule_id="r-ops-bot-log",
                description="Archive routine ops bot status messages without interrupting",
                priority=30,
                condition=RuleCondition(sources=["ops_bot"]),
                action=RuleAction.LOG_ONLY,
            ),
            RoutingRule(
                rule_id="r-casual-digest",
                description="Batch casual group chat messages into periodic digests",
                priority=40,
                condition=RuleCondition(sources=["casual_group"], modalities=[Modality.CHAT]),
                action=RuleAction.DIGEST_LATER,
            ),
            RoutingRule(
                rule_id="r-system-warn-digest",
                description="Batch non-critical system warnings into digest",
                priority=50,
                condition=RuleCondition(modalities=[Modality.DEVICE_METRIC], min_priority=PriorityHint.P1),
                action=RuleAction.DIGEST_LATER,
            ),
            RoutingRule(
                rule_id="r-default-digest",
                description="Default fallback: batch remaining signals into periodic digest",
                priority=100,
                condition=RuleCondition(),
                action=RuleAction.DIGEST_LATER,
            ),
        ],
    )


class RuleDecision(BaseModel):
    action: RuleAction
    rule_id: str
    description: str


class RuleUpdateResult(BaseModel):
    matched: bool
    old_version: int
    new_version: int
    summary: str
    applied_changes: list[str] = Field(default_factory=list)


class RuleManager:
    """Versioned hot-reloadable rule engine with instant rollback and L1 threshold sync."""

    def __init__(self, initial: RuleSet | None = None) -> None:
        self._current: RuleSet = copy.deepcopy(initial or build_default_ruleset())
        self._history: list[RuleSet] = [copy.deepcopy(self._current)]
        self._threshold_listeners: list[Any] = []

    @property
    def current(self) -> RuleSet:
        return self._current

    @property
    def history(self) -> list[RuleSet]:
        return list(self._history)

    def register_threshold_listener(self, listener: Any) -> None:
        """Register an L1 adapter (e.g. SystemMetricAdapter) to receive live threshold updates."""
        self._threshold_listeners.append(listener)
        self._sync_thresholds()

    def _sync_thresholds(self) -> None:
        for listener in self._threshold_listeners:
            if hasattr(listener, "set_threshold"):
                for metric, cfg in self._current.metric_thresholds.items():
                    listener.set_threshold(metric, warn=cfg["warn"], critical=cfg.get("critical"))

    def evaluate(self, event: UnifiedEvent) -> RuleDecision:
        ordered = sorted(
            (r for r in self._current.rules if r.enabled),
            key=lambda r: r.priority,
        )
        for rule in ordered:
            if rule.condition.matches(event):
                return RuleDecision(
                    action=rule.action,
                    rule_id=rule.rule_id,
                    description=rule.description,
                )
        return RuleDecision(
            action=RuleAction.DIGEST_LATER,
            rule_id="r-implicit-fallback",
            description="Implicit fallback digest",
        )

    def apply_ruleset(self, new_ruleset: RuleSet) -> RuleSet:
        updated = copy.deepcopy(new_ruleset)
        updated.version = self._current.version + 1
        self._current = updated
        self._history.append(copy.deepcopy(updated))
        self._sync_thresholds()
        return self._current

    def upsert_rule(self, rule: RoutingRule, *, note: str = "rule update") -> RuleSet:
        nxt = copy.deepcopy(self._current)
        nxt.rules = [r for r in nxt.rules if r.rule_id != rule.rule_id]
        nxt.rules.append(rule)
        nxt.note = note
        return self.apply_ruleset(nxt)

    def update_metric_threshold(
        self,
        metric: str,
        *,
        warn: float,
        critical: float | None = None,
        note: str = "threshold update",
    ) -> RuleSet:
        nxt = copy.deepcopy(self._current)
        existing = nxt.metric_thresholds.get(metric, {"warn": warn, "critical": max(warn + 6.0, 95.0)})
        crit_val = critical if critical is not None else max(float(existing.get("critical", 95.0)), warn + 4.0)
        nxt.metric_thresholds[metric] = {"warn": float(warn), "critical": min(99.0, float(crit_val))}
        nxt.note = note
        return self.apply_ruleset(nxt)

    def rollback(self) -> RuleSet | None:
        if len(self._history) <= 1:
            return None
        self._history.pop()
        self._current = copy.deepcopy(self._history[-1])
        self._sync_thresholds()
        return self._current

    def reset_defaults(self) -> RuleSet:
        default = build_default_ruleset()
        default.note = "Reset to default policy"
        return self.apply_ruleset(default)

    def export_json(self) -> str:
        return json.dumps(self._current.model_dump(mode="json"), ensure_ascii=False, indent=2)

    def load_json(self, payload: str) -> RuleSet:
        parsed = RuleSet.model_validate_json(payload)
        return self.apply_ruleset(parsed)


class NaturalLanguageRuleCompiler:
    """Compiles natural-language Chat instructions (ZH/EN) into hot-reloaded Rule DSL patches.

    Runs at zero tokens offline for structured commands, and can also parse structured JSON
    tool output when invoked alongside a live LLM backend.
    """

    RULE_INTENT_HINTS = (
        "屏蔽",
        "静音",
        "忽略",
        "提醒",
        "阈值",
        "恢复默认",
        "回滚",
        "规则",
        "mute",
        "ignore",
        "silence",
        "alert",
        "notify",
        "threshold",
        "reset rule",
        "rollback",
        "default rule",
    )

    @classmethod
    def looks_like_rule_command(cls, text: str) -> bool:
        lower = text.lower()
        return any(hint in lower for hint in cls.RULE_INTENT_HINTS)

    @classmethod
    def compile_and_apply(cls, text: str, manager: RuleManager) -> RuleUpdateResult:
        """Parse a natural-language instruction and atomically hot-update RuleManager."""
        old_v = manager.current.version
        lower = text.lower().strip()

        # 1. Reset / Rollback commands
        if any(k in lower for k in ("恢复默认", "重置规则", "reset rule", "default rule")):
            new_rs = manager.reset_defaults()
            return RuleUpdateResult(
                matched=True,
                old_version=old_v,
                new_version=new_rs.version,
                summary=f"已恢复默认路由规则（v{old_v} → v{new_rs.version}）",
                applied_changes=["reset_defaults"],
            )
        if any(k in lower for k in ("回滚", "撤销规则", "rollback")):
            prev = manager.rollback()
            if prev is None:
                return RuleUpdateResult(
                    matched=True,
                    old_version=old_v,
                    new_version=old_v,
                    summary="当前已是初始规则版本，无需回滚。",
                    applied_changes=[],
                )
            return RuleUpdateResult(
                matched=True,
                old_version=old_v,
                new_version=prev.version,
                summary=f"已回滚规则至 v{prev.version}（{prev.note}）",
                applied_changes=[f"rollback_to_v{prev.version}"],
            )

        nxt = copy.deepcopy(manager.current)
        changes: list[str] = []

        # Extract optional time window (e.g. 下午 / 上午 / 晚上 / 2-5点 / 14-17点)
        time_window = cls._extract_time_window(text)

        # 2. Extract keyword urgent override ("提到上线或故障立刻提醒" / "alert immediately on outage or deploy")
        urgent_keywords = cls._extract_urgent_keywords(text)
        if urgent_keywords:
            rule = RoutingRule(
                rule_id="r-user-urgent-keywords",
                description=f"User override: notify immediately on keywords {urgent_keywords}",
                priority=5,  # Evaluates BEFORE mute/ignore rules!
                condition=RuleCondition(keywords_any=urgent_keywords),
                action=RuleAction.NOTIFY_NOW,
            )
            nxt.rules = [r for r in nxt.rules if r.rule_id != rule.rule_id]
            nxt.rules.append(rule)
            changes.append(f"notify_now(keywords={urgent_keywords})")

        # 3. Extract mute / ignore target ("屏蔽闲聊群" / "屏蔽营销邮件" / "mute casual chat")
        if any(k in lower for k in ("屏蔽", "静音", "忽略", "mute", "ignore", "silence")):
            if any(k in lower for k in ("闲聊", "水群", "casual")):
                rule = RoutingRule(
                    rule_id="r-user-mute-casual",
                    description="User override: ignore casual_group chat",
                    priority=15,
                    condition=RuleCondition(
                        sources=["casual_group"],
                        modalities=[Modality.CHAT],
                        time_window=time_window,
                    ),
                    action=RuleAction.IGNORE,
                )
                nxt.rules = [r for r in nxt.rules if r.rule_id != rule.rule_id]
                nxt.rules.append(rule)
                tw_str = f" {time_window.start_hour}:00-{time_window.end_hour}:00" if time_window else ""
                changes.append(f"ignore(source=casual_group{tw_str})")
            if any(k in lower for k in ("邮件", "推广", "营销", "email", "marketing", "newsletter")):
                rule = RoutingRule(
                    rule_id="r-user-mute-email",
                    description="User override: ignore non-urgent emails",
                    priority=16,
                    condition=RuleCondition(modalities=[Modality.EMAIL], time_window=time_window),
                    action=RuleAction.IGNORE,
                )
                nxt.rules = [r for r in nxt.rules if r.rule_id != rule.rule_id]
                nxt.rules.append(rule)
                changes.append("ignore(modality=email)")
            if any(k in lower for k in ("截屏", "屏幕", "screen")):
                rule = RoutingRule(
                    rule_id="r-user-mute-screen",
                    description="User override: log_only screen events",
                    priority=17,
                    condition=RuleCondition(modalities=[Modality.SCREEN], time_window=time_window),
                    action=RuleAction.LOG_ONLY,
                )
                nxt.rules = [r for r in nxt.rules if r.rule_id != rule.rule_id]
                nxt.rules.append(rule)
                changes.append("log_only(modality=screen)")

        # 4. Extract system metric thresholds ("把内存告警阈值调到 90%" / "cpu threshold 80%")
        threshold_updates = cls._extract_metric_thresholds(text)
        for metric, val in threshold_updates.items():
            existing = nxt.metric_thresholds.get(metric, {"warn": val, "critical": 95.0})
            crit = max(float(existing.get("critical", 95.0)), val + 4.0) if metric != "battery_pct" else max(1.0, val - 5.0)
            nxt.metric_thresholds[metric] = {"warn": float(val), "critical": min(99.0, float(crit))}
            changes.append(f"threshold({metric}.warn={val:.0f}%)")

        if not changes:
            return RuleUpdateResult(
                matched=False,
                old_version=old_v,
                new_version=old_v,
                summary="未检测到可编译的规则变更指令。",
                applied_changes=[],
            )

        nxt.note = f"Chat NL update: {text[:60]}"
        applied = manager.apply_ruleset(nxt)
        return RuleUpdateResult(
            matched=True,
            old_version=old_v,
            new_version=applied.version,
            summary=f"规则热更新生效（v{old_v} → v{applied.version}）：{'; '.join(changes)}",
            applied_changes=changes,
        )

    @classmethod
    async def compile_with_llm_async(
        cls,
        text: str,
        manager: RuleManager,
        backend: Any,
    ) -> tuple[RuleUpdateResult, dict[str, Any]]:
        """Use an LLMBackend to compile a natural-language rule request into JSON DSL,
        validating strictly with Pydantic and falling back cleanly to the deterministic compiler."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You compile user notification preferences into compact JSON rule patches for PulseGate. "
                    "Known source names: casual_group (闲聊群), eng_team (研发群), ops_bot (运维机器人), "
                    "mail.inbox (邮件), cal.primary (日历), mic.desk (麦克风), screen.main (屏幕), sys.monitor (系统指标). "
                    "Known modalities: chat, email, calendar, audio, screen, device_metric. "
                    "Give notify_now keyword override rules priority=5 and ignore/mute rules priority=15. "
                    'Return ONLY JSON: {"rules":[{"rule_id":"...","description":"...","priority":5..50,'
                    '"action":"notify_now|digest_later|log_only|ignore",'
                    '"condition":{"sources":[],"modalities":[],"keywords_any":[],'
                    '"time_window":{"start_hour":12,"end_hour":18}|null}}],'
                    '"metric_thresholds":{"mem_pct":90}|{}, "reset":false, "rollback":false}'
                ),
            },
            {"role": "user", "content": f"User instruction: {text}"},
        ]
        res = await backend.complete(messages, max_tokens=220, temperature=0.0, tag="rule_compile")
        llm_meta = {
            "model": res.model,
            "tokens": res.usage.total_tokens,
            "cost_cny": res.usage.cost_cny,
            "raw_reply": res.text[:280],
            "used_llm_json": False,
        }
        old_v = manager.current.version
        try:
            raw = res.text.strip()
            if "```" in raw:
                for part in raw.split("```"):
                    cleaned = part.strip().removeprefix("json").strip()
                    if cleaned.startswith("{"):
                        raw = cleaned
                        break
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                data = json.loads(raw[start : end + 1])
                if data.get("reset"):
                    rs = manager.reset_defaults()
                    llm_meta["used_llm_json"] = True
                    return (
                        RuleUpdateResult(
                            matched=True,
                            old_version=old_v,
                            new_version=rs.version,
                            summary=f"LLM 编译并恢复默认规则（v{old_v} → v{rs.version}）",
                            applied_changes=["reset_defaults"],
                        ),
                        llm_meta,
                    )
                if data.get("rollback"):
                    prev = manager.rollback()
                    llm_meta["used_llm_json"] = True
                    return (
                        RuleUpdateResult(
                            matched=True,
                            old_version=old_v,
                            new_version=prev.version if prev else old_v,
                            summary=f"LLM 编译并回滚规则至 v{prev.version if prev else old_v}",
                            applied_changes=["rollback"],
                        ),
                        llm_meta,
                    )

                nxt = copy.deepcopy(manager.current)
                changes: list[str] = []
                for idx, r_dict in enumerate(data.get("rules") or []):
                    cond_dict = r_dict.get("condition") or {}
                    # Filter valid modalities only
                    valid_mods = []
                    for m_val in cond_dict.get("modalities") or []:
                        try:
                            valid_mods.append(Modality(str(m_val)))
                        except ValueError:
                            pass
                    cond_dict["modalities"] = valid_mods
                    rule = RoutingRule(
                        rule_id=str(r_dict.get("rule_id") or f"r-llm-{old_v + 1}-{idx}"),
                        description=str(r_dict.get("description") or "LLM-compiled user rule"),
                        priority=int(r_dict.get("priority", 12)),
                        condition=RuleCondition.model_validate(cond_dict),
                        action=RuleAction(str(r_dict.get("action", "digest_later"))),
                    )
                    nxt.rules = [r for r in nxt.rules if r.rule_id != rule.rule_id]
                    nxt.rules.append(rule)
                    changes.append(f"{rule.action.value}({rule.rule_id})")

                for metric, val in (data.get("metric_thresholds") or {}).items():
                    val_f = float(val)
                    if 1.0 <= val_f <= 100.0:
                        existing = nxt.metric_thresholds.get(metric, {"warn": val_f, "critical": 95.0})
                        crit = max(float(existing.get("critical", 95.0)), val_f + 4.0)
                        nxt.metric_thresholds[metric] = {"warn": val_f, "critical": min(99.0, crit)}
                        changes.append(f"threshold({metric}.warn={val_f:.0f}%)")

                if changes:
                    nxt.note = f"LLM NL rule update: {text[:60]}"
                    applied = manager.apply_ruleset(nxt)
                    llm_meta["used_llm_json"] = True
                    return (
                        RuleUpdateResult(
                            matched=True,
                            old_version=old_v,
                            new_version=applied.version,
                            summary=f"LLM 编译并热更新规则（v{old_v} → v{applied.version}）：{'; '.join(changes)}",
                            applied_changes=changes,
                        ),
                        llm_meta,
                    )
        except Exception:  # noqa: BLE001
            pass

        # Deterministic safe fallback if LLM JSON did not match schema
        fallback = cls.compile_and_apply(text, manager)
        return fallback, llm_meta

    @staticmethod
    def _extract_time_window(text: str) -> TimeWindow | None:
        # Explicit hour range like "14-17点" or "下午2-5点"
        m = re.search(r"(下午|上午|晚上)?\s*(\d{1,2})\s*[-–到至]\s*(\d{1,2})\s*[点时]?", text)
        if m:
            period, h1_s, h2_s = m.group(1), m.group(2), m.group(3)
            h1, h2 = int(h1_s), int(h2_s)
            if period == "下午" and h1 < 12:
                h1 += 12
            if period == "下午" and h2 < 12:
                h2 += 12
            if 0 <= h1 <= 23 and 0 <= h2 <= 23:
                return TimeWindow(start_hour=h1, end_hour=h2)
        lower = text.lower()
        if "下午" in text or "afternoon" in lower:
            return TimeWindow(start_hour=12, end_hour=18)
        if "上午" in text or "morning" in lower:
            return TimeWindow(start_hour=8, end_hour=12)
        if "晚上" in text or "evening" in lower or "night" in lower:
            return TimeWindow(start_hour=18, end_hour=23)
        return None

    @staticmethod
    def _extract_urgent_keywords(text: str) -> list[str]:
        lower = text.lower()
        if not any(k in lower for k in ("立刻提醒", "马上提醒", "立即提醒", "立刻通知", "notify", "alert")):
            return []
        keywords: list[str] = []
        # Chinese pattern: 提到/包含 X 或 Y 立刻提醒
        m = re.search(r"(?:提到|包含|出现|涉及)([^，。,；;]+?)(?:立刻|马上|立即|就|时)", text)
        if m:
            raw = m.group(1)
            for token in re.split(r"[、,，/或和\s'\"“”‘’]+", raw):
                tok = token.strip()
                if tok and tok not in ("如果", "只要", "有", "的"):
                    keywords.append(tok)
        # English pattern: alert/notify ... on X or Y
        m_en = re.search(r"(?:on|about|for|mentioning)\s+([a-z0-9_ ,/-]+?)(?:[.;]|$)", lower)
        if m_en and not keywords:
            raw = m_en.group(1)
            for token in re.split(r"(?:\bor\b|\band\b|,|/)+", raw):
                tok = token.strip()
                if tok and len(tok) >= 2:
                    keywords.append(tok)
        # Well-known fallback keywords if explicitly mentioned near notify intent
        if not keywords:
            for cand in ("上线", "故障", "宕机", "回滚", "outage", "deploy", "incident", "p0"):
                if cand in lower:
                    keywords.append(cand)
        return list(dict.fromkeys(keywords))

    @staticmethod
    def _extract_metric_thresholds(text: str) -> dict[str, float]:
        updates: dict[str, float] = {}
        patterns = [
            ("mem_pct", r"(?:内存|memory|mem)[^0-9]{0,16}(\d{1,3})\s*%?"),
            ("cpu_pct", r"(?:cpu|处理器)[^0-9]{0,16}(\d{1,3})\s*%?"),
            ("battery_pct", r"(?:电量|电池|battery)[^0-9]{0,16}(\d{1,3})\s*%?"),
            ("disk_pct", r"(?:磁盘|硬盘|disk)[^0-9]{0,16}(\d{1,3})\s*%?"),
        ]
        for metric, pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                val = float(m.group(1))
                if 1.0 <= val <= 100.0:
                    updates[metric] = val
        return updates
