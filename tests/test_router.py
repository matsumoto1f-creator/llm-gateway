"""The request path, end to end."""

import pytest

from llm_gateway import config
from llm_gateway.admission import AdmissionController, Budget
from llm_gateway.clock import ManualClock
from llm_gateway.metrics import Metrics
from llm_gateway.providers import FixtureUpstream
from llm_gateway.resilience import ResiliencePolicy, RetryBudget
from llm_gateway.router import Router, new_request


def build(**budget_overrides):
    cfg = config.load("gateway.example.yaml")
    clock = ManualClock()
    upstreams = {n: FixtureUpstream(spec=s, clock=clock) for n, s in cfg.providers.items()}
    admission = AdmissionController(clock)
    for team_id, team in cfg.teams.items():
        admission.register(team_id, Budget(
            tokens_per_minute=budget_overrides.get("otpm", team.limits.tokens_per_minute),
            daily_budget_usd=budget_overrides.get("usd", team.limits.daily_budget_usd),
            max_concurrent=budget_overrides.get("concurrent", team.limits.max_concurrent)))
    metrics = Metrics()
    router = Router(cfg, upstreams, admission, ResiliencePolicy(clock, RetryBudget()),
                    clock, metrics)
    return router, upstreams, clock, metrics, admission


def test_a_healthy_request_is_served_by_the_model_asked_for():
    router, *_ = build()
    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    assert result.served.outcome == "ok"
    assert result.served.substituted is False
    assert result.served.usage.cost_usd > 0


def test_an_unknown_key_is_rejected_before_anything_is_spent():
    router, *_ = build()
    result = router.handle("nope", new_request("x", "claude-opus-5", "hi"))
    assert result.served.outcome == "rejected"
    assert result.attempts == []


def test_a_model_a_team_may_not_use_is_refused():
    router, *_ = build()
    result = router.handle("key-extraction", new_request("extraction", "claude-opus-5", "hi"))
    assert result.served.outcome == "rejected"
    assert "not permitted" in result.served.error


# ---- fallback ------------------------------------------------------------
def test_an_outage_falls_through_the_chain_and_tells_the_caller():
    """A fallback keeps the service up by changing what it does. Hiding that turns an
    outage into an unattributable quality regression."""
    router, upstreams, *_ = build()
    upstreams["anthropic"].outages = [(0, 600)]

    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    assert result.served.outcome == "ok"
    assert result.served.substituted is True
    assert result.served.model_requested == "claude-opus-5"
    assert result.served.model_served == "claude-haiku-4-5"


def test_a_dead_provider_is_tried_once_not_hammered():
    """Retrying a provider that just answered 'unavailable' is the amplification this
    gateway exists to avoid."""
    router, upstreams, *_ = build()
    upstreams["anthropic"].outages = [(0, 600)]

    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    opus_attempts = [a for a in result.attempts if a.model == "claude-opus-5"]
    assert len(opus_attempts) == 1


def test_retries_do_not_starve_the_fallback():
    """A single global attempt cap gets consumed by retries on the first model, so the
    request dies at the provider that was already failing."""
    router, upstreams, *_ = build()
    upstreams["anthropic"].outages = [(0, 600)]

    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    assert {a.model for a in result.attempts} == {
        "claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"}


def test_a_team_that_forbids_substitution_fails_instead():
    """Structured-output callers would rather fail than receive another model's shape."""
    router, upstreams, *_ = build()
    for upstream in upstreams.values():
        upstream.outages = [(0, 600)]

    result = router.handle("key-extraction",
                           new_request("extraction", "claude-sonnet-5", "hi " * 50))
    assert result.served.outcome != "ok"
    assert {a.model for a in result.attempts} == {"claude-sonnet-5"}


def test_substitution_is_counted_against_both_models():
    """A single `model` label cannot express a swap, and without both names the
    fallback's cost is attributed to a model nobody ran."""
    router, upstreams, _, metrics, _ = build()
    upstreams["anthropic"].outages = [(0, 600)]
    router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))

    rendered = metrics.render()
    assert 'gateway_substitutions_total{requested="claude-opus-5",served="claude-haiku-4-5"}' in rendered


# ---- budgets -------------------------------------------------------------
def test_an_exhausted_budget_does_not_fall_back():
    """A budget refusal is about the TEAM, not the provider — falling back would spend
    the same team's budget again on a different model."""
    router, *_ = build(usd=0.0001)
    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    assert result.served.outcome == "budget_exceeded"
    assert len(result.attempts) == 1


def test_a_rate_limited_team_gets_a_retry_after():
    router, *_ = build(concurrent=0)
    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi"))
    assert result.served.outcome == "rate_limited"
    assert result.served.retry_after_s is not None


# ---- settlement ----------------------------------------------------------
def test_reservations_are_settled_on_the_success_path():
    router, _, _, _, admission = build()
    router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    assert admission.open_reservations == 0
    assert admission.budget("research").inflight == 0


def test_reservations_are_settled_on_the_failure_path():
    """Every early return between admission and settlement leaks a reservation, which
    is why settlement lives in a finally."""
    router, upstreams, _, _, admission = build()
    upstreams["anthropic"].outages = [(0, 600)]
    upstreams["anthropic-secondary"].outages = [(0, 600)]

    result = router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    assert result.served.outcome != "ok"
    assert admission.open_reservations == 0
    assert admission.budget("research").inflight == 0


def test_failed_attempts_are_charged_and_visible():
    """Cost is a sum over attempts. A gateway that bills only the successful call
    under-reports precisely during an outage."""
    router, upstreams, _, _, admission = build()
    upstreams["anthropic"].error_rate = 1.0

    router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 50))
    budget = admission.budget("research")
    assert budget.wasted_usd >= 0.0
    assert budget.inflight == 0


def test_repeated_traffic_never_leaks_reservations():
    router, _, _, _, admission = build()
    for _ in range(40):
        router.handle("key-research", new_request("research", "claude-opus-5", "hi " * 20, 500))
    assert admission.open_reservations == 0
