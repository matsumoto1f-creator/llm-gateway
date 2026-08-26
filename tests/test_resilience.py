"""Retries, fallback and circuit breaking — the parts that amplify an outage."""

import pytest

from llm_gateway.clock import ManualClock
from llm_gateway.resilience import CircuitBreaker, ResiliencePolicy, RetryBudget


def breaker(**kw) -> CircuitBreaker:
    return CircuitBreaker(clock=ManualClock(), **kw)


# ---- 429 is not a failure -----------------------------------------------
def test_rate_limits_never_trip_the_breaker():
    """The single most consequential rule here. A 429 means the provider is working
    and busy; opening on it shifts traffic to a fallback that then rate-limits too,
    and one provider saying 'slow down' becomes two providers down."""
    cb = breaker(failure_threshold=3)
    for _ in range(50):
        cb.record_failure(is_rate_limit=True)
    assert cb.state == "closed"


def test_server_errors_do_trip_the_breaker():
    cb = breaker(failure_threshold=3)
    for _ in range(3):
        cb.record_failure()
    assert cb.state == "open"


def test_failures_age_out_of_the_window():
    """Three failures spread over an hour are not an outage."""
    cb = breaker(failure_threshold=3, window_s=30)
    cb.record_failure()
    cb.clock.advance(31)
    cb.record_failure()
    cb.clock.advance(31)
    cb.record_failure()
    assert cb.state == "closed"


# ---- half-open ----------------------------------------------------------
def test_half_open_admits_exactly_one_probe():
    """Letting the queue through on a single success re-floods a provider that has
    only just come back."""
    cb = breaker(failure_threshold=1, cooldown_s=10)
    cb.record_failure()
    cb.clock.advance(11)
    assert cb.state == "half_open"

    assert cb.allow()[0] is True
    assert cb.allow()[0] is False


def test_a_successful_probe_closes_the_circuit():
    cb = breaker(failure_threshold=1, cooldown_s=10)
    cb.record_failure()
    cb.clock.advance(11)
    cb.allow()
    cb.record_success()
    assert cb.state == "closed"


def test_a_failed_probe_reopens_immediately():
    cb = breaker(failure_threshold=5, cooldown_s=10)
    cb.record_failure()
    cb._transition("open", "test")
    cb.clock.advance(11)
    cb.allow()
    cb.record_failure()
    assert cb.state == "open"


def test_a_hung_probe_does_not_hold_the_circuit_shut_forever():
    """A probe that never resolves would otherwise strand the provider permanently."""
    cb = breaker(failure_threshold=1, cooldown_s=5, probe_lease_s=15)
    cb.record_failure()
    cb.clock.advance(6)
    assert cb.allow()[0] is True
    assert cb.allow()[0] is False

    cb.clock.advance(20)
    assert cb.allow()[0] is True


def test_an_open_circuit_reports_remaining_cooldown():
    cb = breaker(failure_threshold=1, cooldown_s=20)
    cb.record_failure()
    allowed, why = cb.allow()
    assert allowed is False and "cooldown" in why


# ---- cost-weighted retry budget -----------------------------------------
def test_the_budget_is_weighted_by_cost_not_count():
    """The standard retry budget caps retries as a fraction of successful REQUESTS.
    In LLM traffic one request can cost a thousand times another, so a count-based cap
    lets the most expensive traffic retry hardest — exactly the traffic already
    straining the provider."""
    def allowed(cost: float) -> int:
        clock = ManualClock()
        policy = ResiliencePolicy(clock, RetryBudget(ratio=0.1, floor_usd=0.05))
        for _ in range(20):
            policy.record("p", success=True, cost_usd=0.05)   # $1.00 of good traffic
        return sum(1 for _ in range(50)
                   if policy.may_attempt("p", estimated_cost_usd=cost,
                                         is_retry=True, is_fallback=False)[0])

    assert allowed(0.002) > 40
    assert allowed(0.60) == 0


def test_the_budget_grows_with_successful_traffic():
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.1, floor_usd=0.0))
    assert policy.retry_budget.earned_usd(clock.now()) == 0.0
    for _ in range(10):
        policy.record("p", success=True, cost_usd=1.0)
    assert policy.retry_budget.earned_usd(clock.now()) == pytest.approx(1.0)


def test_a_cold_start_can_still_retry_once():
    """A strict ratio with no successful traffic yet would forbid the first retry
    forever, and a gateway that cannot retry at startup fails its first blip."""
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.1, floor_usd=0.05))
    assert policy.may_attempt("p", estimated_cost_usd=0.01, is_retry=True, is_fallback=False)[0]


def test_budget_recovers_as_the_window_slides():
    clock = ManualClock()
    budget = RetryBudget(ratio=0.1, window_s=60, floor_usd=0.05)
    budget.record_success(clock.now(), 1.0)
    assert budget.allow(clock.now(), 0.15) is True
    assert budget.allow(clock.now(), 0.15) is False

    clock.advance(61)
    budget.record_success(clock.now(), 1.0)
    assert budget.allow(clock.now(), 0.15) is True


# ---- fallback cannot launder around the budget --------------------------
def test_a_fallback_onto_the_same_provider_is_charged_to_the_budget():
    """Exempting fallbacks wholesale would let load relabel itself and walk around
    the cap — a second call to the same struggling provider is amplification whatever
    it is named."""
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.1, floor_usd=0.0))
    policy.record("p", success=True, cost_usd=1.0)      # $0.10 of budget

    assert policy.may_attempt("p", estimated_cost_usd=0.06, is_retry=True,
                              is_fallback=False)[0]
    allowed, why = policy.may_attempt("p", estimated_cost_usd=0.06, is_retry=False,
                                      is_fallback=True, from_provider="p")
    assert allowed is False
    assert "retry budget spent" in why


def test_a_fallback_onto_a_healthy_DIFFERENT_provider_is_free():
    """The distinction the budget actually cares about is where the load lands.

    Charging this was a real bug, found by running an outage: when the primary is
    fully down every request needs a fallback, there is no successful traffic to earn
    budget from, and the gateway refuses to route around an outage it could trivially
    survive. 142 of 150 requests failed while a healthy provider sat idle.
    """
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.0, floor_usd=0.0))
    for _ in range(50):
        allowed, _ = policy.may_attempt("secondary", estimated_cost_usd=9.99,
                                        is_retry=False, is_fallback=True,
                                        from_provider="primary")
        assert allowed is True


def test_a_fallback_onto_a_DEGRADED_provider_is_charged():
    """Routing onto something that is itself failing is amplification again."""
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.0, floor_usd=0.0))
    for _ in range(10):
        policy.record("secondary", success=False, cost_usd=0.0)   # opens its breaker

    allowed, why = policy.may_attempt("secondary", estimated_cost_usd=0.01,
                                      is_retry=False, is_fallback=True,
                                      from_provider="primary")
    assert allowed is False
    assert "circuit open" in why


def test_a_first_attempt_is_never_charged_to_the_retry_budget():
    """Otherwise the gateway throttles ordinary traffic during a quiet period."""
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.0, floor_usd=0.0))
    for _ in range(100):
        assert policy.may_attempt("p", estimated_cost_usd=99.0,
                                  is_retry=False, is_fallback=False)[0]


def test_the_refusal_says_why_shedding_is_the_control():
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=0.0, floor_usd=0.0))
    _, why = policy.may_attempt("p", estimated_cost_usd=1.0, is_retry=True, is_fallback=False)
    assert "Shedding load" in why


def test_an_open_breaker_blocks_before_the_budget_is_consulted():
    """Order matters: a dead provider should not also drain the retry budget."""
    clock = ManualClock()
    policy = ResiliencePolicy(clock, RetryBudget(ratio=1.0, floor_usd=100.0))
    for _ in range(10):
        policy.record("p", success=False, cost_usd=0.0)

    allowed, why = policy.may_attempt("p", estimated_cost_usd=0.01,
                                      is_retry=True, is_fallback=False)
    assert allowed is False and "circuit open" in why
    assert policy.retry_budget.spent_usd(clock.now()) == 0.0


def test_breakers_are_per_provider():
    clock = ManualClock()
    policy = ResiliencePolicy(clock)
    for _ in range(10):
        policy.record("primary", success=False, cost_usd=0.0)
    assert policy.breaker("primary").state == "open"
    assert policy.breaker("secondary").state == "closed"


def test_transitions_are_recorded_with_a_reason():
    """'Circuit opened' with no reason is a timestamp, not an audit trail."""
    cb = breaker(failure_threshold=2, cooldown_s=5)
    cb.record_failure()
    cb.record_failure()
    cb.clock.advance(6)
    _ = cb.state

    kinds = [state for _, state, _ in cb.transitions]
    assert kinds == ["open", "half_open"]
    assert all(why for _, _, why in cb.transitions)
