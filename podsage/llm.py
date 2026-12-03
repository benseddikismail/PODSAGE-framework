"""Model-agnostic LLM client.

Every agent call goes through :meth:`LLM.json`, which asks a local Ollama model
for output constrained to a Pydantic schema. Each call also supplies a
deterministic ``fallback`` builder. The fallback is used when the model is
unavailable, returns invalid JSON twice, or when the backend is ``mock``. This
keeps the whole agent graph runnable (and testable) without a model.
"""
from __future__ import annotations

import contextvars
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import Settings
from .textutils import deep_clean

log = logging.getLogger("podsage.llm")
T = TypeVar("T", bound=BaseModel)


@dataclass
class CallRecord:
    role: str
    model: str
    seconds: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    fallback: bool = False
    retries: int = 0


@dataclass
class CallStats:
    calls: list[CallRecord] = field(default_factory=list)

    def summary(self) -> dict:
        by_role: dict[str, dict] = {}
        for c in self.calls:
            r = by_role.setdefault(c.role, {"calls": 0, "seconds": 0.0, "output_tokens": 0, "fallbacks": 0})
            r["calls"] += 1
            r["seconds"] = round(r["seconds"] + c.seconds, 2)
            r["output_tokens"] += c.output_tokens
            r["fallbacks"] += int(c.fallback)
        return {
            "llm_calls": len(self.calls),
            "llm_seconds": round(sum(c.seconds for c in self.calls), 2),
            "prompt_tokens": sum(c.prompt_tokens for c in self.calls),
            "output_tokens": sum(c.output_tokens for c in self.calls),
            "fallbacks": sum(int(c.fallback) for c in self.calls),
            "retries": sum(c.retries for c in self.calls),
            "by_role": by_role,
        }


_stats: contextvars.ContextVar[CallStats | None] = contextvars.ContextVar("podsage_llm_stats", default=None)


def track_stats() -> CallStats:
    """Start collecting call statistics for the current task (and its children)."""
    s = CallStats()
    _stats.set(s)
    return s


def _record(rec: CallRecord) -> None:
    s = _stats.get()
    if s is not None:
        s.calls.append(rec)


class LLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.backend = settings.llm_backend
        self.think_supported: dict[str, bool] = {}
        self._client: httpx.AsyncClient | None = None
        self.status = "unchecked"

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.settings.ollama_url, timeout=self.settings.llm_timeout_s)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def probe(self) -> dict:
        """Resolve the 'auto' backend and record model capabilities."""
        if self.backend == "mock":
            self.status = "mock backend (rule-based fallbacks)"
            return {"backend": "mock"}
        try:
            r = await self.client.get("/api/tags", timeout=5)
            names = {m["name"] for m in r.json().get("models", [])}
        except Exception as e:  # Ollama not running
            if self.backend == "auto":
                self.backend = "mock"
                self.status = f"Ollama unreachable ({type(e).__name__}); using mock backend"
                return {"backend": "mock", "reason": self.status}
            raise
        model = self.settings.default_model
        if model not in names and f"{model}:latest" not in names:
            if self.backend == "auto":
                self.backend = "mock"
                self.status = f"model {model} not pulled; using mock backend (run: ollama pull {model})"
                return {"backend": "mock", "reason": self.status, "available": sorted(names)}
        self.backend = "ollama"
        for m in {model} | {self.settings.model_for(r) for r in ROLES}:
            await self._capabilities(m)
        self.status = f"ollama:{model}"
        return {"backend": "ollama", "model": model, "available": sorted(names)}

    async def _capabilities(self, model: str) -> None:
        if model in self.think_supported:
            return
        try:
            r = await self.client.post("/api/show", json={"model": model}, timeout=10)
            caps = r.json().get("capabilities", []) or []
            self.think_supported[model] = "thinking" in caps
        except Exception:
            self.think_supported[model] = False

    async def warmup(self) -> None:
        if self.backend != "ollama":
            return
        try:
            await self.client.post(
                "/api/generate",
                json={"model": self.settings.default_model, "prompt": "", "keep_alive": "30m"},
                timeout=120,
            )
        except Exception as e:
            log.warning("warmup failed: %s", e)

    async def json(
        self,
        role: str,
        system: str,
        user: str,
        schema: type[T],
        fallback: Callable[[], T],
        *,
        max_tokens: int = 400,
        temperature: float = 0.3,
        seed: int | None = None,
    ) -> T:
        t0 = time.perf_counter()
        model = self.settings.model_for(role)
        if self.backend != "ollama":
            out = fallback()
            _record(CallRecord(role, "mock", time.perf_counter() - t0, fallback=True))
            return out

        payload: dict = {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "format": schema.model_json_schema(),
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
                "num_ctx": self.settings.num_ctx,
                "seed": self.settings.seed if seed is None else seed,
            },
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.think_supported.get(model):
            payload["think"] = False

        prompt_tokens = output_tokens = 0
        for attempt in range(2):
            try:
                r = await self.client.post("/api/chat", json=payload)
                r.raise_for_status()
                d = r.json()
                prompt_tokens += d.get("prompt_eval_count", 0) or 0
                output_tokens += d.get("eval_count", 0) or 0
                out = schema.model_validate_json(d["message"]["content"])
                out = schema.model_validate(deep_clean(out.model_dump()))
                _record(CallRecord(role, model, time.perf_counter() - t0, prompt_tokens, output_tokens, retries=attempt))
                return out
            except (ValidationError, ValueError, KeyError) as e:
                log.warning("[%s] invalid structured output (attempt %d): %s", role, attempt + 1, str(e)[:200])
                payload["options"]["temperature"] = min(1.0, temperature + 0.3)
                payload["options"]["num_predict"] = int(max_tokens * 1.5)
                payload["options"]["seed"] = payload["options"]["seed"] + 1
            except httpx.HTTPError as e:
                log.warning("[%s] LLM transport error: %s", role, e)
                break
        out = fallback()
        _record(CallRecord(role, model, time.perf_counter() - t0, prompt_tokens, output_tokens, fallback=True, retries=1))
        return out


ROLES = [
    "grounding",
    "domain_expert",
    "pedagogy",
    "cognitive",
    "narrative",
    "podcast",
    "judge",
    "adversarial",
    "council_chair",
    "story",
    "podcast_writer",
    "assessment",
    "studio",
]
