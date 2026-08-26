"""The request path.

One client request becomes a sequence of attempts across models and providers. This is
where admission, resilience and the upstreams meet, and where the two things the
caller must always learn are decided: what they actually got, and what it cost.

Order of checks per attempt, and why:

  1. circuit breaker   a dead provider should not also drain the retry budget
  2. retry budget      only for retries and fallbacks, never a first attempt
  3. admission         what max_tokens this team can afford right now
  4. upstream call
  5. settle            always, on every path, including failure

Step 5 is the one that gets forgotten. Every early return between admission and
settlement leaks a reservation, so settlement lives in a `finally`.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from llm_gateway.admission import AdmissionController
from llm_gateway.clock import Clock
from llm_gateway.config import GatewayConfig
from llm_gateway.metrics import Metrics
from llm_gateway.models import Request, Served, Usage
from llm_gateway.providers import Upstream, UpstreamError
from llm_gateway.resilience import ResiliencePolicy


@dataclass
class AttemptRecord:
    model: str
    provider: str
    ok: bool
    reason: str
    cost_usd: float = 0.0
    clamped_from: int | None = None


@dataclass
class RouteResult:
    served: Served
    attempts: list[AttemptRecord] = field(default_factory=list)

    @property
    def wasted_usd(self) -> float:
        """Money spent on attempts that did not produce the answer. Invisible to a
        gateway that only bills the successful call."""
        return sum(a.cost_usd for a in self.attempts if not a.ok)


class Router:
    def __init__(self, config: GatewayConfig, upstreams: dict[str, Upstream],
                 admission: AdmissionController, resilience: ResiliencePolicy,
                 clock: Clock, metrics: Metrics | None = None) -> None:
        self.config = config
        self.upstreams = upstreams
        self.admission = admission
        self.resilience = resilience
        self.clock = clock
        self.metrics = metrics or Metrics()

    def handle(self, api_key: str, request: Request) -> RouteResult:
        team = self.config.team_for_key(api_key)
        if team is None:
            return RouteResult(Served(outcome="rejected", error="unknown api key"))

        if team.allowed_models and request.model not in team.allowed_models:
            return RouteResult(Served(
                outcome="rejected", model_requested=request.model,
                error=f"team {team.id!r} is not permitted to use {request.model!r}"))

        chain = self.config.chain_for(request.model)
        if not chain:
            return RouteResult(Served(outcome="rejected", model_requested=request.model,
                                      error=f"unknown model {request.model!r}"))
        if not team.allow_fallback:
            # Structured-output callers would rather fail than receive a different
            # model's shape. Substitution is a policy, not a default.
            chain = chain[:1]

        attempts: list[AttemptRecord] = []
        total_wasted = 0.0
        started = self.clock.now()

        for index, model_name in enumerate(chain):
            model = self.config.models[model_name]
            provider = model.provider
            is_fallback = index > 0

            if len(attempts) >= self.resilience.max_total_attempts:
                break

            for attempt_no in range(self.resilience.max_attempts_per_model):
                is_retry = attempt_no > 0
                if len(attempts) >= self.resilience.max_total_attempts:
                    break

                estimated = model.pricing.cost(
                    len(request.prompt) // 4, min(request.max_tokens, model.max_output_tokens))

                allowed, why = self.resilience.may_attempt(
                    provider, estimated_cost_usd=estimated,
                    is_retry=is_retry, is_fallback=is_fallback,
                    from_provider=self.config.models[request.model].provider)
                if not allowed:
                    attempts.append(AttemptRecord(model_name, provider, False, why))
                    self.metrics.inc("gateway_attempts_total", outcome="blocked",
                                     provider=provider, model=model_name)
                    break

                admitted = self.admission.admit(
                    team.id, model_name,
                    min(request.max_tokens, model.max_output_tokens),
                    model.pricing.output_per_mtok,
                    estimated_input_tokens=len(request.prompt) // 4,
                    price_per_input_mtok=model.pricing.input_per_mtok)

                if not admitted.admitted:
                    attempts.append(AttemptRecord(model_name, provider, False, admitted.reason))
                    self.metrics.inc("gateway_attempts_total", outcome=admitted.decision,
                                     provider=provider, model=model_name)
                    # A budget or capacity refusal is about the TEAM, not the provider.
                    # Falling back to another provider would not help and would spend
                    # the same team's budget again.
                    return RouteResult(Served(
                        outcome="budget_exceeded" if admitted.decision == "reject" else "rate_limited",
                        model_requested=request.model, retry_after_s=admitted.retry_after_s,
                        error=admitted.reason, attempts=len(attempts),
                        latency_ms=(self.clock.now() - started) * 1000), attempts)

                upstream = self.upstreams[provider]
                reservation = admitted.reservation
                actual_cost = 0.0
                actual_output = 0
                failed = True
                try:
                    upstream.acquire()
                    response = upstream.call(model, request.prompt, admitted.max_tokens)
                    actual_cost = response.usage.cost_usd
                    actual_output = response.usage.output_tokens
                    failed = False
                except UpstreamError as exc:
                    # A failed attempt is not free. The provider may have prefilled the
                    # input or generated a response that was lost in transit, and a
                    # ledger that records every failure as $0 under-counts precisely
                    # during an incident — always in the safe-looking direction.
                    actual_cost = exc.usage.cost_usd
                    actual_output = exc.usage.output_tokens
                    attempts.append(AttemptRecord(model_name, provider, False, str(exc),
                                                  actual_cost))
                    self.resilience.record(provider, success=False, cost_usd=actual_cost,
                                           is_rate_limit=exc.status == 429)
                    self.metrics.inc("gateway_attempts_total", outcome="error",
                                     provider=provider, model=model_name)
                    if not exc.retryable:
                        return RouteResult(Served(
                            outcome="upstream_error", model_requested=request.model,
                            error=str(exc), attempts=len(attempts),
                            latency_ms=(self.clock.now() - started) * 1000), attempts)
                    if exc.status != 429:
                        # A provider that just answered "unavailable" will answer the
                        # same way in fifty milliseconds. Retrying it is the
                        # amplification this gateway exists to avoid; move down the
                        # chain instead. A 429 is different — it carries a
                        # retry-after and the provider is alive.
                        break
                    continue
                finally:
                    upstream.release()
                    # Settlement on EVERY path. Any early return between admission and
                    # here would leak the reservation until its lease expired.
                    if reservation is not None:
                        self.admission.settle(reservation.id, actual_output, actual_cost,
                                              failed=failed)

                attempts.append(AttemptRecord(model_name, provider, True, "ok", actual_cost,
                                              clamped_from=admitted.clamped_from))
                self.resilience.record(provider, success=True, cost_usd=actual_cost)
                self.metrics.inc("gateway_attempts_total", outcome="ok",
                                 provider=provider, model=model_name)
                self.metrics.observe("gateway_request_duration_seconds",
                                     response.latency_s, team=team.id)
                self.metrics.inc("gateway_cost_usd_total", actual_cost,
                                 team=team.id, model=model_name)
                # Substitution gets its own counter keyed on BOTH models. A single
                # `model` label cannot express a swap, and without this the fallback's
                # cost and quality are attributed to the model nobody actually ran.
                if model_name != request.model:
                    self.metrics.inc("gateway_substitutions_total",
                                     requested=request.model, served=model_name)

                return RouteResult(Served(
                    text=response.text, outcome="ok",
                    model_requested=request.model, model_served=model_name,
                    provider_served=provider, usage=response.usage,
                    latency_ms=(self.clock.now() - started) * 1000 + response.latency_s * 1000,
                    attempts=len(attempts)), attempts)

            total_wasted += sum(a.cost_usd for a in attempts if not a.ok)

        return RouteResult(Served(
            outcome="no_capacity", model_requested=request.model,
            error="every model in the chain was unavailable",
            attempts=len(attempts),
            latency_ms=(self.clock.now() - started) * 1000), attempts)


def new_request(team_id: str, model: str, prompt: str, max_tokens: int = 1024) -> Request:
    return Request(team_id=team_id, model=model, prompt=prompt,
                   max_tokens=max_tokens, request_id=uuid.uuid4().hex[:12])
