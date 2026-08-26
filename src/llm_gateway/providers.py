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
                 retry_after_s: float | None = None, usage: "Usage | None" = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status
        self.retry_after_s = retry_after_s
        # What the provider billed for the attempt that failed. Without this the
        # gateway's ledger records every failure as free, which is wrong in the
        # safe-looking direction and precisely when it matters most.
        self.usage = usage or Usage()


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
    # How a failed call is billed. These are MODELLED SEMANTICS for the fixture, not
    # a claim about any vendor's policy — the point is that the gateway's ledger must
    # be correct under any of them, not that one of them is real.
    #   refused    nothing generated, nothing billed
    #   prefilled  input billed, no output
    #   orphaned   fully generated and billed, response lost in transit
    failure_billing: str = "prefilled"
    # Multiplier on the gateway's own input estimate. The gateway estimates
    # len(prompt)//4; real tokenisers disagree with that by a lot on non-ASCII text.
    # Without this the fixture and the estimator share one expression and estimation
    # error is zero by construction — the instrument cannot see the thing it measures.
    token_skew: float = 1.0
    _window: _Window = field(default_factory=_Window)
    _inflight: int = 0
    calls: int = 0
    rejections: int = 0

    @property
    def name(self) -> str:
        return self.spec.name

    def _in_outage(self, now: float) -> bool:
        return any(start <= now < end for start, end in self.outages)

    def _billed_on_failure(self, model: ModelSpec, prompt: str, max_tokens: int) -> Usage:
        """What a failed attempt cost. See `failure_billing`."""
        if self.failure_billing == "refused":
            return Usage()
        input_tokens = max(1, int(len(prompt) // 4 * self.token_skew))
        if self.failure_billing == "prefilled":
            return Usage(input_tokens=input_tokens,
                         cost_usd=model.pricing.cost(input_tokens, 0))
        output_tokens = max(1, max_tokens // 3)
        return Usage(input_tokens=input_tokens, output_tokens=output_tokens,
                     cost_usd=model.pricing.cost(input_tokens, output_tokens))

    def call(self, model: ModelSpec, prompt: str, max_tokens: int) -> UpstreamResponse:
        now = self.clock.now()
        self._window.roll(now)
        self.calls += 1

        if self._in_outage(now):
            self.rejections += 1
            raise UpstreamError(f"{self.name} unavailable", retryable=True, status=503,
                                usage=self._billed_on_failure(model, prompt, max_tokens))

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
            raise UpstreamError(f"{self.name} internal error", retryable=True, status=500,
                                usage=self._billed_on_failure(model, prompt, max_tokens))

        input_tokens = max(1, int(len(prompt) // 4 * self.token_skew))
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
