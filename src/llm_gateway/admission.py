"""Admission control — the core of this gateway, and the part most gateways get wrong.

**The finding this is built around.**

Providers do not bill or limit you on the tokens you use. They reserve against
`max_tokens` — the ceiling you send them — and reconcile against actual usage after
the response completes. So the scarce resource is *reserved* output tokens, not used
ones, and the number that decides your effective concurrency is one you chose:

    concurrent requests ≈ output-tokens-per-minute ÷ max_tokens

That is arithmetic, not a traffic model. On a 400,000 OTPM workspace, the common
streaming default of `max_tokens: 64000` yields **six concurrent requests** — on a
model whose requests-per-minute limit you never come close to. Teams spend weeks
tuning RPM and concurrency pools while the thing actually throttling them is a
constant in their client code.

**So admission is not one bit.** Almost every gateway models this as admit-or-reject.
But `max_tokens` is a continuous lever the gateway is already sending upstream, which
means when capacity is tight the correct move is usually not to refuse the request —
it is to **admit it with a smaller ceiling and say so**. A caller who asked for 64,000
tokens and needed 800 does not care; a caller who is truncated at 800 needs to know,
and can ask again. Refusing serves neither.

Reserving the true pessimum is the other half of the trap. Against a realistic
right-skewed output distribution, reserving `max_tokens` on every request runs at
about a quarter of the utilisation of reserving the mean — you buy safety by throwing
away three-quarters of your capacity. The reservation therefore has to be an estimate
with a *settlement*, and the estimate has to be defensible rather than paranoid.

**Reserve, then settle — and the settlement is the hard part.** Authorise a
pessimistic-but-not-absurd amount up front, then reconcile to the truth when the
response lands. Everything difficult lives in the reconciliation:

- Settlement is a best-effort code path. A client disconnect, a crashed worker or an
  abandoned stream means it never runs, so reservations must carry a **lease** and be
  reaped, or capacity leaks until restart.
- Refunds are signed. An actual usage above the reservation is a *negative* refund,
  and treating that as unsigned quietly mints capacity.
- A failed attempt still costs money. Cost is a sum over attempts, not the cost of the
  one that succeeded, and a budget that counts only successes under-counts precisely
  when things are going wrong.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal

from llm_gateway.clock import Clock

Decision = Literal["admit", "clamp", "defer", "reject"]

# How long a reservation may sit unsettled before the reaper reclaims it. Long enough
# to cover a slow streaming response, short enough that a crashed worker does not
# strand capacity for the rest of the window.
DEFAULT_LEASE_S = 180.0

# A reservation floor: below this a clamp produces answers too truncated to be worth
# serving, so refusing is more honest than admitting something useless.
MIN_USEFUL_OUTPUT_TOKENS = 256


@dataclass
class Reservation:
    id: str
    team_id: str
    model: str
    tokens: int
    cost_usd: float
    opened_at: float
    lease_s: float = DEFAULT_LEASE_S
    settled: bool = False

    def expired(self, now: float) -> bool:
        return not self.settled and (now - self.opened_at) > self.lease_s


@dataclass
class Admission:
    decision: Decision
    reason: str
    max_tokens: int = 0
    model: str = ""
    reservation: Reservation | None = None
    retry_after_s: float | None = None
    # Set whenever the granted ceiling is below what was asked for. The caller is told,
    # because a silently shortened answer is indistinguishable from a worse model.
    clamped_from: int | None = None

    @property
    def admitted(self) -> bool:
        return self.decision in ("admit", "clamp")


@dataclass
class Budget:
    """One team's capacity in the dimensions that actually bind.

    A dollar budget is a *depletable cap*, not a refillable bucket — it does not come
    back until the period rolls. Token-per-minute capacity is the opposite. Modelling
    them the same way is how the last day of the month becomes an outage.
    """

    tokens_per_minute: int
    daily_budget_usd: float
    max_concurrent: int

    window_started: float = 0.0
    day_started: float = 0.0
    tokens_reserved: int = 0
    tokens_settled: int = 0
    spend_usd: float = 0.0
    inflight: int = 0
    # Money spent on attempts that failed. Real, and invisible to a budget that only
    # counts successes.
    wasted_usd: float = 0.0
    reaped: int = 0

    def roll(self, now: float) -> None:
        if now - self.window_started >= 60.0:
            self.window_started = now
            # Only the settled portion clears with the window. Outstanding
            # reservations belong to requests that are still running.
            self.tokens_settled = 0
        # The DAILY cap has its own period. Without this it never resets and
        # `daily_budget_usd` is a lifetime cap that happens to zero on restart —
        # which looks fine in every test and strands a team permanently in
        # production.
        if now - self.day_started >= 86_400.0:
            self.day_started = now
            self.spend_usd = 0.0
            self.wasted_usd = 0.0

    @property
    def tokens_committed(self) -> int:
        return self.tokens_reserved + self.tokens_settled

    def tokens_available(self) -> int:
        return max(0, self.tokens_per_minute - self.tokens_committed)

    def dollars_available(self) -> float:
        return max(0.0, self.daily_budget_usd - self.spend_usd - self.wasted_usd)


class AdmissionController:
    """Decides how much of a request to admit."""

    def __init__(self, clock: Clock, lease_s: float = DEFAULT_LEASE_S,
                 min_useful_tokens: int = MIN_USEFUL_OUTPUT_TOKENS,
                 orphan_charge: float = 0.5) -> None:
        self._clock = clock
        self._lease_s = lease_s
        # Fraction of an abandoned reservation charged as waste. Not 1.0, because the
        # request may have been refused before generation; not 0.0, because it may
        # have been fully generated. A stated, tunable assumption beats a silent zero.
        self._orphan_charge = orphan_charge
        self._min_useful = min_useful_tokens
        self._budgets: dict[str, Budget] = {}
        self._open: dict[str, Reservation] = {}

    def register(self, team_id: str, budget: Budget) -> None:
        budget.window_started = self._clock.now()
        budget.day_started = self._clock.now()
        self._budgets[team_id] = budget

    def budget(self, team_id: str) -> Budget:
        return self._budgets[team_id]

    # ---- the decision ----------------------------------------------------
    def admit(self, team_id: str, model: str, requested_max_tokens: int,
              price_per_output_mtok: float, estimated_input_tokens: int = 0,
              price_per_input_mtok: float = 0.0) -> Admission:
        now = self._clock.now()
        self.reap(now)

        budget = self._budgets[team_id]
        budget.roll(now)

        if budget.inflight >= budget.max_concurrent:
            return Admission("defer", retry_after_s=1.0,
                             reason=f"team at concurrency limit ({budget.max_concurrent} in flight)")

        # What the two dimensions can each afford, expressed in output tokens so they
        # can be compared rather than checked in sequence.
        input_cost = estimated_input_tokens / 1e6 * price_per_input_mtok
        dollars_left = budget.dollars_available() - input_cost
        if dollars_left <= 0:
            return Admission("reject", reason=(
                f"daily budget exhausted (${budget.spend_usd:.2f} spent, "
                f"${budget.wasted_usd:.2f} on failed attempts, of ${budget.daily_budget_usd:.2f})"))

        affordable_by_dollars = int(dollars_left / max(price_per_output_mtok, 1e-9) * 1e6)
        affordable_by_tokens = budget.tokens_available()
        affordable = min(affordable_by_dollars, affordable_by_tokens)

        if affordable >= requested_max_tokens:
            reservation = self._open_reservation(
                team_id, model, requested_max_tokens, price_per_output_mtok, input_cost, now)
            budget.inflight += 1
            return Admission("admit", reason="within budget", max_tokens=requested_max_tokens,
                             model=model, reservation=reservation)

        if affordable >= self._min_useful:
            # The whole point: a smaller ceiling instead of a refusal.
            binding = "token-per-minute capacity" if affordable_by_tokens < affordable_by_dollars else "daily budget"
            reservation = self._open_reservation(
                team_id, model, affordable, price_per_output_mtok, input_cost, now)
            budget.inflight += 1
            return Admission(
                "clamp", max_tokens=affordable, model=model, reservation=reservation,
                clamped_from=requested_max_tokens,
                reason=(f"max_tokens clamped {requested_max_tokens} -> {affordable}, "
                        f"limited by {binding}. The answer may be truncated; ask again "
                        f"for the remainder rather than assuming it was complete."))

        # Below the useful floor. WHICH dimension is binding decides whether waiting
        # would help at all: token-per-minute capacity refills within the window, a
        # daily dollar cap does not come back until the period rolls. Handing back a
        # 60-second retry-after on an exhausted budget is a lie the caller will act on,
        # and it turns the last hours of a period into a retry storm against a wall.
        if affordable_by_dollars <= affordable_by_tokens:
            return Admission("reject", reason=(
                f"daily budget effectively exhausted: only {affordable_by_dollars} output "
                f"tokens affordable from ${dollars_left:.4f} remaining, below the "
                f"{self._min_useful} floor. This does not refill until the period rolls — "
                f"retrying will not help."))

        wait = max(0.0, 60.0 - (now - budget.window_started))
        return Admission("defer", retry_after_s=wait, reason=(
            f"only {affordable} output tokens affordable from token-per-minute capacity, "
            f"below the {self._min_useful} floor. Capacity refills in {wait:.0f}s."))

    # ---- reservations ----------------------------------------------------
    def _open_reservation(self, team_id: str, model: str, tokens: int,
                          price_per_output_mtok: float, input_cost: float,
                          now: float) -> Reservation:
        reservation = Reservation(
            id=uuid.uuid4().hex[:12], team_id=team_id, model=model, tokens=tokens,
            cost_usd=tokens / 1e6 * price_per_output_mtok + input_cost,
            opened_at=now, lease_s=self._lease_s,
        )
        budget = self._budgets[team_id]
        budget.tokens_reserved += tokens
        budget.spend_usd += reservation.cost_usd
        self._open[reservation.id] = reservation
        return reservation

    def settle(self, reservation_id: str, actual_output_tokens: int,
               actual_cost_usd: float, *, failed: bool = False) -> None:
        """Reconcile a reservation against what actually happened.

        The refund is SIGNED. Actual usage above the reservation is a negative refund,
        and clamping it at zero would quietly mint capacity every time an estimate
        came in low.
        """
        reservation = self._open.pop(reservation_id, None)
        if reservation is None or reservation.settled:
            return
        reservation.settled = True

        budget = self._budgets[reservation.team_id]
        budget.tokens_reserved -= reservation.tokens
        budget.tokens_settled += actual_output_tokens
        budget.spend_usd -= reservation.cost_usd
        budget.inflight = max(0, budget.inflight - 1)

        if failed:
            # A failed attempt still burned tokens and money upstream. Charging it to
            # a separate line keeps it visible instead of hiding it in spend.
            budget.wasted_usd += actual_cost_usd
        else:
            budget.spend_usd += actual_cost_usd

    def reap(self, now: float | None = None) -> int:
        """Reclaim reservations whose lease expired.

        Without this, every client disconnect and every crashed worker permanently
        removes capacity — the gateway slowly throttles itself and the only fix is a
        restart, which is exactly the failure mode that looks like a memory leak and
        is not one.
        """
        now = self._clock.now() if now is None else now
        expired = [r for r in self._open.values() if r.expired(now)]
        for reservation in expired:
            budget = self._budgets[reservation.team_id]
            budget.tokens_reserved -= reservation.tokens
            budget.spend_usd -= reservation.cost_usd
            # An abandoned reservation is NOT free. A client disconnect or a crashed
            # worker is exactly the case where the provider most likely did generate
            # and bill, so releasing it silently credits the team for work that
            # happened. Charge it, conservatively, and keep it visible.
            budget.wasted_usd += reservation.cost_usd * self._orphan_charge
            budget.inflight = max(0, budget.inflight - 1)
            budget.reaped += 1
            reservation.settled = True
            self._open.pop(reservation.id, None)
        return len(expired)

    @property
    def open_reservations(self) -> int:
        return len(self._open)
