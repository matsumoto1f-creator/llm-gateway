"""Upstream providers.

The fixture is the important one. Both claims this project makes are about behaviour
during degradation, so the fixture has to be able to degrade in the specific ways real
providers do — and be deterministic while doing it, or a demonstration is just a
weather report.

What it models, because each of these changes the gateway's correct behaviour:

  requests per minute      the limit everyone models
  tokens per minute        the limit that actually binds under LLM traffic, and the
                           one you cannot check at admission because output length is
                           not known yet
  max concurrent           the limit that turns a slow provider into a queue
  latency                  including a long tail, because averages hide the tail that
                           fills the concurrency slots
  hard outage windows      so fallback and circuit breakers have something to react to

A 429 carries `retry_after_s`, because a gateway that retries before the window
resets is not retrying, it is attacking.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Protocol

from llm_gateway.clock import Clock
from llm_gateway.models import ModelSpec, ProviderSpec, Usage


class UpstreamError(RuntimeError):
    """A call that failed. `retryable` decides whether the gateway may try again —
    a 429 or a 503 may be retried, a 400 or an auth failure never should be, and
    conflating them is how a broken request becomes a load test."""

    def __init__(self, message: str, *, retryable: bool, status: int = 500,
                 retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after_s = retry_after_s


@dataclass
class UpstreamResponse:
    text: str
    usage: Usage
    latency_s: float


class Upstream(Protocol):
    name: str
    def call(self, model: ModelSpec, prompt: str, max_tokens: int) -> UpstreamResponse: ...


def _draw(*parts: str) -> float:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


@dataclass
class _Window:
    """A fixed one-minute counter, which is what upstream providers actually enforce —
    not the smooth token bucket a gateway uses internally."""

    started: float = 0.0
    requests: int = 0
    tokens: int = 0

    def roll(self, now: float) -> None:
        if now - self.started >= 60.0:
            self.started = now
            self.requests = 0
            self.tokens = 0


@dataclass
class FixtureUpstream:
    """Deterministic provider with controllable capacity and outages."""

    spec: ProviderSpec
    clock: Clock
    base_latency_s: float = 0.6
    tail_latency_s: float = 6.0
    # (start_s, end_s) windows during which every call fails with a retryable error.
    outages: list[tuple[float, float]] = field(default_factory=list)
    # Fraction of calls that fail for unrelated reasons, even when healthy.
    error_rate: float = 0.0
    _window: _Window = field(default_factory=_Window)
    _inflight: int = 0
    calls: int = 0
    rejections: int = 0

    @property
    def name(self) -> str:
        return self.spec.name

    def _in_outage(self, now: float) -> bool:
        return any(start <= now < end for start, end in self.outages)

    def call(self, model: ModelSpec, prompt: str, max_tokens: int) -> UpstreamResponse:
        now = self.clock.now()
        self._window.roll(now)
        self.calls += 1

        if self._in_outage(now):
            self.rejections += 1
            raise UpstreamError(f"{self.name} unavailable", retryable=True, status=503)

        if self._inflight >= self.spec.max_concurrent:
            self.rejections += 1
            raise UpstreamError(
                f"{self.name} at concurrency limit", retryable=True, status=429,
                retry_after_s=1.0,
            )

        if self._window.requests >= self.spec.requests_per_minute:
            self.rejections += 1
            raise UpstreamError(
                f"{self.name} request-per-minute limit", retryable=True, status=429,
                retry_after_s=60.0 - (now - self._window.started),
            )

        if self._window.tokens >= self.spec.tokens_per_minute:
            self.rejections += 1
            raise UpstreamError(
                f"{self.name} token-per-minute limit", retryable=True, status=429,
                retry_after_s=60.0 - (now - self._window.started),
            )

        seed = f"{self.name}:{self.calls}"
        if self.error_rate and _draw("err", seed) < self.error_rate:
            self.rejections += 1
            raise UpstreamError(f"{self.name} internal error", retryable=True, status=500)

        input_tokens = max(1, len(prompt) // 4)
        # Output length is drawn, not chosen. This is the entire problem: the gateway
        # has to decide whether to admit this request before this number exists.
        output_tokens = max(1, int(max_tokens * (0.15 + 0.85 * _draw("out", seed) ** 2)))

        self._window.requests += 1
        self._window.tokens += input_tokens + output_tokens

        jitter = _draw("lat", seed)
        latency = self.base_latency_s + (self.tail_latency_s - self.base_latency_s) * jitter ** 4

        return UpstreamResponse(
            text=f"[{self.name}/{model.name}] response",
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=model.pricing.cost(input_tokens, output_tokens),
            ),
            latency_s=latency,
        )

    # Concurrency is tracked by the caller around the call, since the gateway is what
    # holds a slot for the duration of a request.
    def acquire(self) -> None:
        self._inflight += 1

    def release(self) -> None:
        self._inflight = max(0, self._inflight - 1)
