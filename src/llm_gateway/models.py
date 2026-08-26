"""Typed contracts for the gateway.

The shapes here are deliberately provider-neutral. A team sends one request format and
the gateway translates; the caller never learns which upstream served it — except for
one thing it always learns, which is whether it got the model it asked for. See
`Served.substituted`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Health = Literal["healthy", "degraded", "down"]
Outcome = Literal["ok", "rate_limited", "budget_exceeded", "upstream_error", "no_capacity", "rejected"]
Priority = Literal["interactive", "batch"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ModelPricing(BaseModel):
    """Per-1M-token rates. Snapshotted, and therefore stale by construction — every
    cost figure the gateway reports inherits this table's age."""

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None

    def cost(self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
        billed_input = max(0, input_tokens - cached_input_tokens)
        cached_rate = self.cached_input_per_mtok
        if cached_rate is None:
            cached_rate = self.input_per_mtok
        return (
            billed_input / 1e6 * self.input_per_mtok
            + cached_input_tokens / 1e6 * cached_rate
            + output_tokens / 1e6 * self.output_per_mtok
        )


class ModelSpec(BaseModel):
    name: str
    provider: str
    tier: str = "standard"
    pricing: ModelPricing
    max_output_tokens: int = 4096


class ProviderSpec(BaseModel):
    name: str
    # Provider limits are enforced upstream in more than one dimension at once, and
    # exceeding any of them returns 429. A gateway that models only requests-per-minute
    # is blind to the two that actually bind under LLM traffic.
    requests_per_minute: int = 600
    tokens_per_minute: int = 200_000
    max_concurrent: int = 32


class TeamLimits(BaseModel):
    requests_per_minute: int = 60
    tokens_per_minute: int = 50_000
    max_concurrent: int = 8
    daily_budget_usd: float = 50.0
    # Warn before blocking: a team that discovers its cap by being cut off mid-day
    # routes around the gateway next quarter.
    warn_at_fraction: float = 0.8

    @field_validator("warn_at_fraction")
    @classmethod
    def _fraction(cls, v: float) -> float:
        if not 0 < v <= 1:
            raise ValueError("warn_at_fraction must lie in (0, 1]")
        return v


class Team(BaseModel):
    id: str
    name: str = ""
    api_key: str
    limits: TeamLimits = Field(default_factory=TeamLimits)
    allowed_models: list[str] = Field(default_factory=list)   # empty means all
    # Fallback is a policy, not a default. A team doing structured extraction may
    # prefer a hard failure to a different model's output shape.
    allow_fallback: bool = True


class Request(BaseModel):
    team_id: str
    model: str
    prompt: str
    max_tokens: int = 1024
    priority: Priority = "interactive"
    request_id: str = ""
    # NOTE: streaming is deliberately NOT modelled. It was a declared field that
    # nothing consumed, which is a claim of capability the code does not have.
    # Doing it properly means settling from the stream's END rather than its start —
    # a unary call's return is first-token time — and treating a 200 that dies
    # mid-stream as the failure it is. See README, "Known gaps".


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class Served(BaseModel):
    """What the caller gets back."""

    text: str = ""
    outcome: Outcome = "ok"
    model_requested: str = ""
    model_served: str = ""
    provider_served: str = ""
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    attempts: int = 1
    retry_after_s: float | None = None
    error: str = ""
    at: datetime = Field(default_factory=_now)

    @property
    def substituted(self) -> bool:
        """True when a fallback served a different model than the one asked for.

        Surfaced to the caller on purpose. A fallback keeps the service up by quietly
        changing what the service does — different model, different behaviour, no
        deploy, no signal. A gateway that hides that has converted an outage into an
        unattributable quality regression.
        """
        return bool(self.model_served) and self.model_served != self.model_requested
