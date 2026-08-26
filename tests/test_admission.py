"""Admission control.

The claims here are the project's central ones, so they are asserted rather than
described — including the arithmetic that motivates the whole design.
"""

import pytest

from llm_gateway.admission import (
    MIN_USEFUL_OUTPUT_TOKENS,
    AdmissionController,
    Budget,
)
from llm_gateway.clock import ManualClock

PRICE_OUT = 25.0   # $/Mtok


def controller(otpm: int = 400_000, usd: float = 50.0, concurrent: int = 64,
               lease_s: float = 180.0) -> AdmissionController:
    clock = ManualClock()
    ac = AdmissionController(clock, lease_s=lease_s)
    ac.register("t", Budget(tokens_per_minute=otpm, daily_budget_usd=usd,
                            max_concurrent=concurrent))
    return ac


# ---- the motivating arithmetic ------------------------------------------
def test_effective_concurrency_is_otpm_over_max_tokens():
    """The finding the project is built on. Nothing about traffic shape is assumed:
    reserving max_tokens per request means capacity divides by it.

    400,000 OTPM at the common streaming default of 64,000 max_tokens is six
    concurrent requests — on a model whose requests-per-minute limit is nowhere near
    reached.
    """
    for max_tokens, expected in ((64_000, 6), (16_000, 25), (4_000, 100)):
        ac = controller(otpm=400_000, usd=10_000.0, concurrent=1000)
        admitted = 0
        while True:
            a = ac.admit("t", "m", max_tokens, PRICE_OUT)
            if a.decision != "admit":
                break
            admitted += 1
        assert admitted == expected, f"{max_tokens=} gave {admitted}, expected {expected}"


def test_lowering_max_tokens_raises_concurrency_with_no_other_change():
    big = controller(otpm=100_000, usd=10_000.0, concurrent=1000)
    small = controller(otpm=100_000, usd=10_000.0, concurrent=1000)

    def capacity(ac, max_tokens):
        n = 0
        while ac.admit("t", "m", max_tokens, PRICE_OUT).decision == "admit":
            n += 1
        return n

    assert capacity(small, 5_000) > capacity(big, 50_000) * 5


# ---- clamping instead of refusing ---------------------------------------
def test_a_tight_budget_clamps_rather_than_rejects():
    """Admission is not one bit. max_tokens is a continuous lever already being sent
    upstream, so the right move under pressure is usually a smaller ceiling."""
    ac = controller(otpm=70_000, usd=10_000.0)
    assert ac.admit("t", "m", 64_000, PRICE_OUT).decision == "admit"

    second = ac.admit("t", "m", 64_000, PRICE_OUT)
    assert second.decision == "clamp"
    assert second.admitted is True
    assert second.max_tokens == 6_000
    assert second.clamped_from == 64_000


def test_a_clamp_names_which_dimension_bound_it():
    """A caller told only 'clamped' cannot tell whether to wait a minute or ask
    finance for more budget."""
    tokens_bound = controller(otpm=70_000, usd=10_000.0)
    tokens_bound.admit("t", "m", 64_000, PRICE_OUT)
    assert "token-per-minute" in tokens_bound.admit("t", "m", 64_000, PRICE_OUT).reason

    dollars_bound = controller(otpm=10_000_000, usd=0.50)
    assert "daily budget" in dollars_bound.admit("t", "m", 64_000, PRICE_OUT).reason


def test_a_clamp_is_never_smaller_than_useful():
    """Below a floor a clamp produces an answer not worth serving, and admitting it
    would be worse than saying wait."""
    ac = controller(otpm=64_000 + MIN_USEFUL_OUTPUT_TOKENS - 1, usd=10_000.0)
    ac.admit("t", "m", 64_000, PRICE_OUT)
    result = ac.admit("t", "m", 64_000, PRICE_OUT)
    assert result.decision == "defer"
    assert result.admitted is False
    assert result.retry_after_s is not None


def test_concurrency_limit_defers_rather_than_rejects():
    ac = controller(otpm=10_000_000, usd=10_000.0, concurrent=2)
    ac.admit("t", "m", 1_000, PRICE_OUT)
    ac.admit("t", "m", 1_000, PRICE_OUT)
    third = ac.admit("t", "m", 1_000, PRICE_OUT)
    assert third.decision == "defer" and third.retry_after_s is not None


def test_an_exhausted_daily_budget_rejects_outright():
    """A dollar budget is a depletable cap, not a refillable bucket — deferring would
    promise capacity that is not coming back this period."""
    ac = controller(otpm=10_000_000, usd=0.001)
    result = ac.admit("t", "m", 64_000, PRICE_OUT)
    assert result.decision == "reject"
    assert result.retry_after_s is None, "a retry-after on a depleted daily cap is a lie"
    assert "exhausted" in result.reason and "retrying will not help" in result.reason


def test_a_token_window_shortfall_defers_because_waiting_actually_helps():
    """The mirror of the case above. Token-per-minute capacity refills inside the
    window, so a retry-after here is a promise the gateway can keep."""
    ac = controller(otpm=64_100, usd=10_000.0)
    ac.admit("t", "m", 64_000, PRICE_OUT)
    result = ac.admit("t", "m", 64_000, PRICE_OUT)
    assert result.decision == "defer"
    assert result.retry_after_s is not None
    assert "token-per-minute" in result.reason


# ---- settlement ----------------------------------------------------------
def test_settlement_returns_the_unused_reservation():
    ac = controller()
    admitted = ac.admit("t", "m", 64_000, PRICE_OUT)
    assert ac.budget("t").tokens_reserved == 64_000

    ac.settle(admitted.reservation.id, actual_output_tokens=800, actual_cost_usd=0.02)
    budget = ac.budget("t")
    assert budget.tokens_reserved == 0
    assert budget.tokens_settled == 800
    assert budget.spend_usd == pytest.approx(0.02)
    assert budget.inflight == 0


def test_the_refund_is_signed():
    """Actual usage above the reservation is a NEGATIVE refund. Clamping it at zero
    would mint capacity every time an estimate came in low."""
    ac = controller()
    admitted = ac.admit("t", "m", 1_000, PRICE_OUT)
    ac.settle(admitted.reservation.id, actual_output_tokens=5_000, actual_cost_usd=0.125)

    budget = ac.budget("t")
    assert budget.tokens_settled == 5_000
    assert budget.spend_usd == pytest.approx(0.125)


def test_a_failed_attempt_still_costs_money():
    """Cost is a sum over attempts. A budget that counts only successes under-counts
    precisely when things are going wrong."""
    ac = controller(usd=1.0)
    admitted = ac.admit("t", "m", 10_000, PRICE_OUT)
    ac.settle(admitted.reservation.id, 3_000, 0.075, failed=True)

    budget = ac.budget("t")
    assert budget.wasted_usd == pytest.approx(0.075)
    assert budget.dollars_available() == pytest.approx(0.925)
    assert budget.spend_usd == pytest.approx(0.0)


def test_settling_twice_is_a_no_op():
    ac = controller()
    admitted = ac.admit("t", "m", 10_000, PRICE_OUT)
    ac.settle(admitted.reservation.id, 500, 0.0125)
    ac.settle(admitted.reservation.id, 500, 0.0125)
    assert ac.budget("t").tokens_settled == 500


def test_settling_an_unknown_reservation_is_harmless():
    ac = controller()
    ac.settle("does-not-exist", 500, 0.01)
    assert ac.budget("t").tokens_settled == 0


# ---- the leak ------------------------------------------------------------
def test_unsettled_reservations_leak_capacity_until_reaped():
    """Settlement is best-effort: a client disconnect or a crashed worker means it
    never runs. Without a lease the gateway throttles itself and only a restart fixes
    it — a failure that looks like a memory leak and is not one.
    """
    ac = controller(otpm=100_000, usd=10_000.0, lease_s=120)
    for _ in range(5):
        ac.admit("t", "m", 20_000, PRICE_OUT)      # admitted, never settled

    assert ac.budget("t").tokens_available() == 0
    assert ac.admit("t", "m", 20_000, PRICE_OUT).admitted is False

    ac._clock.advance(200)
    assert ac.reap() == 5
    assert ac.budget("t").tokens_available() == 100_000
    assert ac.budget("t").reaped == 5


def test_an_abandoned_reservation_is_charged_not_credited():
    """The defect: reap() released the reservation AND refunded its spend, with no
    offsetting charge — so an abandoned $1.00 reservation settled to spend 0.00 and
    wasted 0.00. A client disconnect is the case where the provider most likely DID
    generate and bill, and the gateway credited the team for it."""
    ac = controller(otpm=1_000_000, usd=1000.0, lease_s=60)
    ac.admit("t", "m", 40_000, PRICE_OUT)          # a $1.00 reservation
    ac._clock.advance(200)
    ac.reap()

    budget = ac.budget("t")
    assert budget.reaped == 1
    assert budget.wasted_usd > 0.0, "an abandoned reservation must not be free"
    assert budget.dollars_available() < budget.daily_budget_usd


def test_the_daily_budget_actually_rolls():
    """The defect: Budget.roll() cleared only tokens_settled, so spend_usd never
    reset. `daily_budget_usd` was a LIFETIME cap that happened to zero on restart —
    invisible in every test and permanently stranding a team in production."""
    ac = controller(otpm=1_000_000, usd=100.0)
    admitted = ac.admit("t", "m", 10_000, PRICE_OUT)
    ac.settle(admitted.reservation.id, 10_000, 0.25)
    assert ac.budget("t").spend_usd == pytest.approx(0.25)

    ac._clock.advance(86_401)
    ac.budget("t").roll(ac._clock.now())
    assert ac.budget("t").spend_usd == 0.0
    assert ac.budget("t").wasted_usd == 0.0


def test_the_minute_window_does_not_reset_the_daily_cap():
    """The two periods are different. Rolling the dollar cap every minute would make
    the budget meaningless."""
    ac = controller(otpm=1_000_000, usd=100.0)
    admitted = ac.admit("t", "m", 10_000, PRICE_OUT)
    ac.settle(admitted.reservation.id, 10_000, 0.25)

    ac._clock.advance(61)
    ac.budget("t").roll(ac._clock.now())
    assert ac.budget("t").spend_usd == pytest.approx(0.25)


def test_reaping_does_not_touch_a_live_reservation():
    ac = controller(lease_s=120)
    ac.admit("t", "m", 10_000, PRICE_OUT)
    ac._clock.advance(60)
    assert ac.reap() == 0
    assert ac.open_reservations == 1


def test_admission_reaps_before_deciding():
    """A request arriving after a leak should not be refused capacity that is only
    held by dead reservations."""
    ac = controller(otpm=100_000, usd=10_000.0, lease_s=60)
    for _ in range(5):
        ac.admit("t", "m", 20_000, PRICE_OUT)
    ac._clock.advance(90)
    assert ac.admit("t", "m", 20_000, PRICE_OUT).decision == "admit"


# ---- windows -------------------------------------------------------------
def test_settled_tokens_clear_with_the_window_but_reservations_do_not():
    """Outstanding reservations belong to requests still running; clearing them on a
    window roll would double-count their capacity."""
    ac = controller(otpm=100_000, usd=10_000.0, lease_s=10_000)
    done = ac.admit("t", "m", 10_000, PRICE_OUT)
    ac.settle(done.reservation.id, 10_000, 0.25)
    ac.admit("t", "m", 30_000, PRICE_OUT)          # still in flight

    ac._clock.advance(61)
    ac.budget("t").roll(ac._clock.now())
    budget = ac.budget("t")
    assert budget.tokens_settled == 0
    assert budget.tokens_reserved == 30_000
