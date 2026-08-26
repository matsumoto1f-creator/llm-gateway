"""Retries, fallback and circuit breaking — the parts that amplify an outage.

A gateway sits between many callers and a provider that is already struggling. Every
mechanism here exists to absorb a failure, and every one of them can make it worse.

**Retries are budgeted in COST, not in count.** The standard retry budget caps retries
as a fraction of successful requests. That is the right shape and the wrong unit for
LLM traffic, where one request can cost a thousand times another: three retries of a
120,000-token prompt is not three units of load, it is more spend than a thousand
small requests. Budgeting by count lets the most expensive traffic retry hardest,
which is exactly backwards — the expensive requests are the ones straining the
provider's token limits in the first place.

**A 429 is not a failure.** It is the provider correctly telling you its limit, and
tripping a circuit breaker on it is how a rate limit becomes an outage: the breaker
opens, traffic shifts to a fallback, the fallback rate-limits too, and now two
providers are down because one said "slow down". Breakers here trip on server errors
and timeouts. A 429 shapes admission instead — the honest response to a rate limit is
to send less, not to declare the provider dead.

**Fallback spends the retry budget only when it is amplification.** A fallback is a
second call for one client request, so exempting it wholesale lets load relabel itself
and walk around the cap. But charging it wholesale is worse, and this took a
demonstration to see: when the primary is in a hard outage, *every* request needs a
fallback, and there is no successful traffic to earn budget from — so the budget
starves and the gateway refuses to route around an outage it could trivially survive.
In one run, 142 of 150 requests failed while a healthy provider sat idle.

The distinction the budget actually cares about is **where the load lands**. Piling
onto a provider that is already struggling is amplification. Moving load to a
different provider whose circuit is closed is routing — it adds no load to the
failing system at all. So a fallback is charged when it targets the same provider, or
one that is itself degraded; a fallback onto a healthy alternative is free.

**Half-open admits one probe, under a lease.** The naive half-open state lets every
queued request through the moment a single probe succeeds, which re-floods a provider
that has just come back. One permit, held until the probe resolves or its lease
expires — because a probe that hangs must not hold the circuit shut forever.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from llm_gateway.clock import Clock

State = Literal["closed", "open", "half_open"]


@dataclass
class RetryBudget:
    """Cost-weighted retry admission.

    `ratio` is the share of successful traffic's cost that may be spent on retries —
    0.1 means retries may cost at most a tenth of what successful work costs. The
    floor exists for cold start: with no successful traffic yet, a strict ratio would
    forbid the first retry forever, and a gateway that cannot retry at startup fails
    its first transient blip.
    """

    ratio: float = 0.1
    window_s: float = 60.0
    floor_usd: float = 0.05
    _success: deque[tuple[float, float]] = field(default_factory=deque)
    _retries: deque[tuple[float, float]] = field(default_factory=deque)
    denied: int = 0

    def _trim(self, now: float) -> None:
        for series in (self._success, self._retries):
            while series and now - series[0][0] > self.window_s:
                series.popleft()

    def record_success(self, now: float, cost_usd: float) -> None:
        self._trim(now)
        self._success.append((now, cost_usd))

    def allow(self, now: float, cost_usd: float) -> bool:
        """May we spend `cost_usd` on a retry or fallback attempt right now?"""
        self._trim(now)
        earned = sum(c for _, c in self._success) * self.ratio + self.floor_usd
        spent = sum(c for _, c in self._retries)
        if spent + cost_usd > earned:
            self.denied += 1
            return False
        self._retries.append((now, cost_usd))
        return True

    def spent_usd(self, now: float) -> float:
        self._trim(now)
        return sum(c for _, c in self._retries)

    def earned_usd(self, now: float) -> float:
        self._trim(now)
        return sum(c for _, c in self._success) * self.ratio + self.floor_usd


@dataclass
class CircuitBreaker:
    """Per-provider breaker.

    Counts only errors that mean the provider is BROKEN. A 429 means it is working and
    busy, and treating the two the same converts a rate limit into an outage.
    """

    clock: Clock
    failure_threshold: int = 5
    window_s: float = 30.0
    cooldown_s: float = 20.0
    probe_lease_s: float = 15.0

    _failures: deque[float] = field(default_factory=deque)
    _state: State = "closed"
    _opened_at: float = 0.0
    _probe_issued_at: float | None = None
    transitions: list[tuple[float, State, str]] = field(default_factory=list)

    @property
    def state(self) -> State:
        self._settle()
        return self._state

    def _settle(self) -> None:
        now = self.clock.now()
        if self._state == "open" and now - self._opened_at >= self.cooldown_s:
            self._transition("half_open", "cooldown elapsed")
        if (self._state == "half_open" and self._probe_issued_at is not None
                and now - self._probe_issued_at > self.probe_lease_s):
            # A probe that never resolved must not hold the circuit shut forever.
            self._probe_issued_at = None

    def _transition(self, state: State, why: str) -> None:
        self._state = state
        self.transitions.append((self.clock.now(), state, why))
        if state == "open":
            self._opened_at = self.clock.now()
            self._probe_issued_at = None
        if state == "closed":
            self._failures.clear()
            self._probe_issued_at = None

    def allow(self) -> tuple[bool, str]:
        state = self.state
        if state == "closed":
            return True, "closed"
        if state == "open":
            return False, f"circuit open, {self.cooldown_s - (self.clock.now() - self._opened_at):.0f}s of cooldown left"
        if self._probe_issued_at is not None:
            # One probe at a time. Letting the queue through on a single success is
            # how a provider that just recovered is immediately re-flooded.
            return False, "half-open: a probe is already in flight"
        self._probe_issued_at = self.clock.now()
        return True, "half-open: probe permit issued"

    def record_success(self) -> None:
        if self._state == "half_open":
            self._transition("closed", "probe succeeded")
        self._failures.clear()

    def record_failure(self, *, is_rate_limit: bool = False) -> None:
        """A 429 is deliberately NOT a failure. See the module docstring."""
        if is_rate_limit:
            self._probe_issued_at = None
            return
        now = self.clock.now()
        if self._state == "half_open":
            self._transition("open", "probe failed")
            return
        self._failures.append(now)
        while self._failures and now - self._failures[0] > self.window_s:
            self._failures.popleft()
        if len(self._failures) >= self.failure_threshold:
            self._transition("open", f"{len(self._failures)} failures in {self.window_s:g}s")


@dataclass
class Attempt:
    model: str
    provider: str
    allowed: bool
    reason: str
    is_retry: bool = False
    is_fallback: bool = False


class ResiliencePolicy:
    """Decides which attempts a request may make, and in what order."""

    def __init__(self, clock: Clock, retry_budget: RetryBudget | None = None,
                 max_attempts_per_model: int = 2, max_total_attempts: int = 4) -> None:
        self.clock = clock
        self.retry_budget = retry_budget or RetryBudget()
        # Two caps, not one. A single global cap gets consumed entirely by retries on
        # the first model, so the fallback chain never runs — the request dies at the
        # provider that was already failing, which is the opposite of what a fallback
        # is for.
        self.max_attempts_per_model = max_attempts_per_model
        self.max_total_attempts = max_total_attempts
        self._breakers: dict[str, CircuitBreaker] = {}

    def breaker(self, provider: str) -> CircuitBreaker:
        if provider not in self._breakers:
            self._breakers[provider] = CircuitBreaker(clock=self.clock)
        return self._breakers[provider]

    def may_attempt(self, provider: str, *, estimated_cost_usd: float,
                    is_retry: bool, is_fallback: bool,
                    from_provider: str | None = None) -> tuple[bool, str]:
        breaker = self.breaker(provider)
        allowed, why = breaker.allow()
        if not allowed:
            return False, why

        # Charge the budget only when this attempt ADDS load to a struggling system.
        # A fallback onto a different, healthy provider is routing, not amplification —
        # see the module docstring.
        charge = is_retry
        if is_fallback:
            same_provider = from_provider is not None and from_provider == provider
            charge = same_provider or breaker.state != "closed"

        if charge:
            kind = "fallback" if is_fallback else "retry"
            if not self.retry_budget.allow(self.clock.now(), estimated_cost_usd):
                return False, (
                    f"{kind} refused: retry budget spent "
                    f"(${self.retry_budget.spent_usd(self.clock.now()):.3f} of "
                    f"${self.retry_budget.earned_usd(self.clock.now()):.3f} earned). "
                    "Shedding load is the control that ends an outage; retrying harder extends it.")
        return True, "allowed"

    def record(self, provider: str, *, success: bool, cost_usd: float,
               is_rate_limit: bool = False) -> None:
        breaker = self.breaker(provider)
        if success:
            breaker.record_success()
            self.retry_budget.record_success(self.clock.now(), cost_usd)
        else:
            breaker.record_failure(is_rate_limit=is_rate_limit)
