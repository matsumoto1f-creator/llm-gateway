"""Time, injected.

Everything in this package that depends on time takes a Clock. Rate limit windows,
circuit-breaker cooldowns, health-check intervals, reservation expiry and retry
backoff are all clock-driven, and a test that has to sleep for them is a test nobody
runs.

It also makes the simulations honest. The claims this project makes are about
behaviour over minutes of degraded traffic; demonstrating them against wall time would
mean either waiting or faking, and faking inside the system under test is how a demo
proves something the code does not do.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


class Clock:
    """Real time."""

    def now(self) -> float:
        return time.monotonic()

    def wall(self) -> float:
        return time.time()


@dataclass
class ManualClock(Clock):
    """Test and simulation clock. Advances only when told to."""

    _now: float = 0.0
    _wall: float = field(default=1_756_000_000.0)

    def now(self) -> float:
        return self._now

    def wall(self) -> float:
        return self._wall

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("time does not go backwards; a negative advance is a bug in the caller")
        self._now += seconds
        self._wall += seconds
        return self._now
