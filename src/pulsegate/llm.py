"""Model-agnostic LLM backends, budget guard, and JSONL checkpointing.

Supports:
- DeterministicMockBackend: 0 CNY offline backend for pytest, CI, and zero-key evaluation.
- OpenAICompatibleBackend: Works with local servers (Ollama, llama.cpp, PolyStrata) and
  cloud OpenAI-compatible endpoints (deepseek-flash, hy4-flash, qwen4-max) with strict
  hard budget guards (--max-calls, --max-cost-cny) and JSONL resume checkpointing.

Security: API keys are read strictly from environment / local gitignored .env and are
NEVER written to logs, checkpoints, exceptions, or reports.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field


class BudgetExceededError(RuntimeError):
    """Raised immediately when --max-calls or --max-cost-cny would be exceeded."""


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_cny: float = 0.0
    latency_ms: float = 0.0


class LLMResult(BaseModel):
    text: str
    model: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    from_checkpoint: bool = False
    request_key: str = ""


@dataclass(frozen=True)
class ModelProfile:
    """Pricing and request configuration for an OpenAI-compatible model profile."""

    name: str
    model_id: str
    api_key_env: str
    base_url_env: str
    default_base_url: str
    price_hit_per_m_cny: float
    price_miss_per_m_cny: float
    price_out_per_m_cny: float
    min_max_tokens: int = 64
    extra_body: dict[str, Any] = field(default_factory=dict)

    def compute_cost_cny(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
    ) -> float:
        hit = max(0, min(cached_tokens, prompt_tokens))
        miss = max(0, prompt_tokens - hit)
        cost = (
            (hit / 1_000_000.0) * self.price_hit_per_m_cny
            + (miss / 1_000_000.0) * self.price_miss_per_m_cny
            + (max(0, completion_tokens) / 1_000_000.0) * self.price_out_per_m_cny
        )
        return round(cost, 8)


MODEL_PROFILES: dict[str, ModelProfile] = {
    "deepseek-flash": ModelProfile(
        name="deepseek-flash",
        model_id="deepseek-flash",
        api_key_env="DEEPSEEK_API_KEY",
        base_url_env="DEEPSEEK_BASE_URL",
        default_base_url="https://api.deepseek.com",
        price_hit_per_m_cny=0.04,
        price_miss_per_m_cny=2.0,
        price_out_per_m_cny=8.0,
        min_max_tokens=64,
        extra_body={"thinking": {"type": "disabled"}},
    ),
    "hy4-flash": ModelProfile(
        name="hy4-flash",
        model_id="hy4-flash",
        api_key_env="HUNYUAN_API_KEY",
        base_url_env="HUNYUAN_BASE_URL",
        default_base_url="https://tokenhub.tencentmaas.com/v1",
        price_hit_per_m_cny=0.02,
        price_miss_per_m_cny=0.5,
        price_out_per_m_cny=2.0,
        min_max_tokens=256,
        extra_body={},
    ),
    "qwen4-max": ModelProfile(
        name="qwen4-max",
        model_id="qwen4-max",
        api_key_env="QWEN_API_KEY",
        base_url_env="QWEN_BASE_URL",
        default_base_url="https://maas.qianwenaiapi.com/compatible-mode/v1",
        price_hit_per_m_cny=10.0,
        price_miss_per_m_cny=10.0,
        price_out_per_m_cny=30.0,
        min_max_tokens=128,
        extra_body={},
    ),
    "local": ModelProfile(
        name="local",
        model_id=os.environ.get("LOCAL_LLM_MODEL", "qwen2.5:7b"),
        api_key_env="LOCAL_LLM_API_KEY",
        base_url_env="LOCAL_LLM_BASE_URL",
        default_base_url="http://127.0.0.1:11434/v1",
        price_hit_per_m_cny=0.0,
        price_miss_per_m_cny=0.0,
        price_out_per_m_cny=0.0,
        min_max_tokens=64,
        extra_body={},
    ),
}


def load_dotenv_file(dotenv_path: Path | str = ".env") -> dict[str, str]:
    """Read key=value pairs from a local .env file into a dict (without logging values)."""
    path = Path(dotenv_path)
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
    return loaded


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator approximating mixed English/Chinese BPE."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.15 + other / 3.8))


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    total = 6
    for msg in messages:
        total += 4 + estimate_tokens(msg.get("role", "")) + estimate_tokens(msg.get("content", ""))
    return total


def make_request_key(
    profile_name: str,
    model_id: str,
    messages: list[dict[str, str]],
    tag: str = "",
) -> str:
    payload = json.dumps(
        {"profile": profile_name, "model": model_id, "tag": tag, "messages": messages},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class BudgetGuard:
    """Hard call-count and CNY cost guard with JSONL resume checkpointing."""

    def __init__(
        self,
        *,
        max_calls: int = 80,
        max_cost_cny: float = 2.0,
        checkpoint_path: Path | str | None = None,
    ) -> None:
        self.max_calls = int(max_calls)
        self.max_cost_cny = float(max_cost_cny)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.calls_made: int = 0
        self.calls_attempted: int = 0
        self.spent_cny: float = 0.0
        self.total_tokens: int = 0
        self._cache: dict[str, LLMResult] = {}
        self._lock = asyncio.Lock()
        self.request_lock = asyncio.Lock()

        if self.checkpoint_path and self.checkpoint_path.is_file():
            self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        assert self.checkpoint_path is not None
        for line in self.checkpoint_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            req_key = rec.get("request_key", "")
            usage = LLMUsage(**rec.get("usage", {}))
            self.calls_made += 1
            self.calls_attempted += 1
            self.spent_cny = round(self.spent_cny + usage.cost_cny, 8)
            self.total_tokens += usage.total_tokens
            if req_key:
                self._cache[req_key] = LLMResult(
                    text=str(rec.get("response_text", "")),
                    model=str(rec.get("model", "")),
                    usage=usage,
                    from_checkpoint=True,
                    request_key=req_key,
                )

    def lookup(self, request_key: str) -> LLMResult | None:
        return self._cache.get(request_key)

    async def check_before_call(self, estimated_cost_cny: float = 0.0, *, reserve: bool = False) -> None:
        async with self._lock:
            if self.calls_attempted + 1 > self.max_calls:
                raise BudgetExceededError(
                    f"Call budget exceeded: {self.calls_made}/{self.max_calls} calls already used."
                )
            if self.spent_cny + estimated_cost_cny > self.max_cost_cny:
                raise BudgetExceededError(
                    f"Cost budget exceeded: {self.spent_cny:.4f} CNY + est {estimated_cost_cny:.4f} CNY "
                    f"> limit {self.max_cost_cny:.2f} CNY."
                )
            if reserve:
                self.calls_attempted += 1

    async def record(self, result: LLMResult, *, profile_name: str, tag: str = "") -> None:
        async with self._lock:
            self.calls_made += 1
            self.spent_cny = round(self.spent_cny + result.usage.cost_cny, 8)
            self.total_tokens += result.usage.total_tokens
            if result.request_key:
                self._cache[result.request_key] = result.model_copy(update={"from_checkpoint": True})

            if self.checkpoint_path is not None:
                self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                sanitized_record = {
                    "ts": round(time.time(), 3),
                    "profile": profile_name,
                    "model": result.model,
                    "tag": tag,
                    "request_key": result.request_key,
                    "usage": result.usage.model_dump(),
                    "response_text": result.text,
                }
                with self.checkpoint_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(sanitized_record, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        return {
            "calls_made": self.calls_made,
            "calls_attempted": self.calls_attempted,
            "max_calls": self.max_calls,
            "spent_cny": round(self.spent_cny, 6),
            "max_cost_cny": self.max_cost_cny,
            "total_tokens": self.total_tokens,
            "cached_entries": len(self._cache),
        }


class LLMBackend(ABC):
    """Model-agnostic async LLM backend interface."""

    name: str

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
        tag: str = "",
    ) -> LLMResult:
        """Execute a single chat completion call."""


class DeterministicMockBackend(LLMBackend):
    """Zero-cost deterministic offline backend simulating a low-concurrency local model.

    Latency scales realistically with prompt + completion tokens so concurrency=1 vs 2
    queuing and Lane 0 preemption can be measured faithfully offline.
    """

    def __init__(
        self,
        name: str = "mock-local-7b",
        base_latency_ms: float = 16.0,
        ms_per_token: float = 0.018,
        latency_scale: float = 1.0,
    ) -> None:
        self.name = name
        self.base_latency_ms = base_latency_ms
        self.ms_per_token = ms_per_token
        self.latency_scale = latency_scale
        self.calls: int = 0
        self.total_tokens: int = 0

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
        tag: str = "",
    ) -> LLMResult:
        prompt_tokens = estimate_messages_tokens(messages)
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "")
                break

        reply = self._generate_reply(last_user, tag=tag)
        completion_tokens = min(max_tokens, max(12, estimate_tokens(reply)))
        total_tokens = prompt_tokens + completion_tokens

        sim_ms = (self.base_latency_ms + self.ms_per_token * total_tokens) * self.latency_scale
        t0 = time.perf_counter()
        if sim_ms > 0:
            await asyncio.sleep(sim_ms / 1000.0)
        actual_ms = (time.perf_counter() - t0) * 1000.0

        self.calls += 1
        self.total_tokens += total_tokens
        return LLMResult(
            text=reply,
            model=self.name,
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                cached_tokens=0,
                completion_tokens=completion_tokens,
                reasoning_tokens=0,
                total_tokens=total_tokens,
                cost_cny=0.0,
                latency_ms=round(actual_ms, 2),
            ),
            from_checkpoint=False,
            request_key=make_request_key(self.name, self.name, messages, tag=tag),
        )

    def _generate_reply(self, user_content: str, *, tag: str) -> str:
        lower = user_content.lower()
        if tag == "direct_push":
            # Classify only the latest event and use the SAME policy as triage.
            # Mock quality is a software check, not evidence of semantic accuracy.
            user_content = user_content.rsplit("\nLatest: ", 1)[-1]
            lower = user_content.lower()
        if tag == "direct_push" or tag == "triage" or "triage" in tag:
            urgent_markers = (
                "p0",
                "故障",
                "宕机",
                "紧急",
                "fatal",
                "sev0",
                "outage",
                "critical",
                "5分钟后开始",
                "starts in 5",
                "上线失败",
                "回滚",
            )
            is_urgent = any(m in lower for m in urgent_markers)
            decision = "NOTIFY_NOW" if is_urgent else "LOG_ONLY"
            reason = "Detected critical time-sensitive incident." if is_urgent else "Routine non-urgent signal."
            return json.dumps(
                {"action": decision, "title": "Urgent Alert" if is_urgent else "Routine Event", "reason": reason},
                ensure_ascii=False,
            )
        if tag == "digest":
            return "已汇总近期低优先级多模态信号：无新增未处理的 P0 紧急事件，普通群聊与系统波动已归档。"
        # Interactive Lane 0 user chat reply
        return f"已收到您的请求（{user_content[:40]}）。主对话处于最高优先级车道，已结合最新增量摘要给出响应。"


class OpenAICompatibleBackend(LLMBackend):
    """OpenAI-compatible HTTP backend with profile support, budget guard, and checkpointing."""

    def __init__(
        self,
        profile_name: str = "deepseek-flash",
        *,
        budget_guard: BudgetGuard | None = None,
        dotenv_path: Path | str = ".env",
        timeout_sec: float = 45.0,
        http_client: httpx.AsyncClient | None = None,
        replay_cached_latency_scale: float = 0.0,
        use_cache: bool = True,
    ) -> None:
        if profile_name not in MODEL_PROFILES:
            raise ValueError(f"Unknown model profile '{profile_name}'. Choose from: {sorted(MODEL_PROFILES)}")
        self.profile = MODEL_PROFILES[profile_name]
        self.name = self.profile.name
        self.budget_guard = budget_guard or BudgetGuard(max_calls=80, max_cost_cny=2.0)
        self.timeout_sec = timeout_sec
        self._external_client = http_client
        self.replay_cached_latency_scale = replay_cached_latency_scale
        self.use_cache = use_cache

        env_file = load_dotenv_file(dotenv_path)
        if profile_name == "local":
            self.profile = replace(self.profile, model_id=os.environ.get("LOCAL_LLM_MODEL") or env_file.get("LOCAL_LLM_MODEL") or self.profile.model_id)
        self._api_key = os.environ.get(self.profile.api_key_env) or env_file.get(self.profile.api_key_env, "")
        self.base_url = (
            os.environ.get(self.profile.base_url_env)
            or env_file.get(self.profile.base_url_env)
            or self.profile.default_base_url
        ).rstrip("/")

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def build_request_payload(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        effective_max_tokens = max(int(max_tokens), self.profile.min_max_tokens)
        payload: dict[str, Any] = {
            "model": self.profile.model_id,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
        }
        if self.profile.extra_body:
            payload.update(self.profile.extra_body)
        return payload

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 160,
        temperature: float = 0.0,
        tag: str = "",
    ) -> LLMResult:
        # Serialize guard admission through accounting, including shared guards.
        if self.profile.name == "local":
            return await self._complete(messages, max_tokens=max_tokens, temperature=temperature, tag=tag)
        async with self.budget_guard.request_lock:
            return await self._complete(messages, max_tokens=max_tokens, temperature=temperature, tag=tag)

    async def _complete(self, messages, *, max_tokens=160, temperature=0.0, tag="") -> LLMResult:
        key_tag = f"{tag}|max_tokens={max_tokens}|temperature={temperature}"
        req_key = make_request_key(self.profile.name, self.profile.model_id, messages, tag=key_tag)
        cached = self.budget_guard.lookup(req_key) if self.use_cache else None
        if cached is not None:
            if self.replay_cached_latency_scale > 0 and cached.usage.latency_ms > 0:
                await asyncio.sleep((cached.usage.latency_ms * self.replay_cached_latency_scale) / 1000.0)
            return cached

        if not self._api_key and self.profile.name != "local":
            raise RuntimeError(
                f"Missing API key environment variable '{self.profile.api_key_env}' for profile '{self.profile.name}'."
            )

        est_prompt = estimate_messages_tokens(messages)
        est_out = max(max_tokens, self.profile.min_max_tokens)
        est_cost = self.profile.compute_cost_cny(
            prompt_tokens=est_prompt, cached_tokens=0, completion_tokens=est_out
        )
        await self.budget_guard.check_before_call(estimated_cost_cny=est_cost, reserve=True)

        payload = self.build_request_payload(messages, max_tokens=max_tokens, temperature=temperature)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key or 'local'}",
        }

        t0 = time.perf_counter()
        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    self._endpoint_url(), json=payload, headers=headers, timeout=self.timeout_sec
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                    resp = await client.post(self._endpoint_url(), json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            # Never echo Authorization header or API key in exceptions
            raise RuntimeError(
                f"LLM HTTP error {exc.response.status_code} for profile '{self.profile.name}'"
            ) from None
        except httpx.RequestError as exc:
            raise RuntimeError(
                f"LLM network error ({type(exc).__name__}) for profile '{self.profile.name}'"
            ) from None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text and message.get("reasoning_content"):
            text = str(message.get("reasoning_content")).strip()

        raw_usage = data.get("usage") or {}
        prompt_tokens = int(raw_usage.get("prompt_tokens") or est_prompt)
        completion_tokens = int(raw_usage.get("completion_tokens") or estimate_tokens(text))
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        cached_tokens = int(
            raw_usage.get("prompt_cache_hit_tokens")
            or (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        reasoning_tokens = int(
            (raw_usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        )
        cost_cny = self.profile.compute_cost_cny(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )

        result = LLMResult(
            text=text,
            model=str(data.get("model") or self.profile.model_id),
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=total_tokens,
                cost_cny=cost_cny,
                latency_ms=round(latency_ms, 2),
            ),
            from_checkpoint=False,
            request_key=req_key,
        )
        await self.budget_guard.record(result, profile_name=self.profile.name, tag=tag)
        return result
