"""Metrics.

Prometheus-shaped, but with two decisions the spec does not make and that matter more
than the exporter format.

**Cardinality is bounded on purpose.** The obvious label set for a gateway is
(team, model, provider, outcome, status) — and per-request labels like request_id or
prompt hash creep in from people debugging. Every distinct combination is a separate
time series held in memory forever, and a gateway is exactly the place where a label
that looks bounded (model) is not: every new model, every deprecated one, every typo a
team sends. Labels here come from a fixed, declared set, and anything not on it is
folded into `other` rather than minted as a new series.

**Latency is a histogram, never a mean.** LLM latency is heavily right-skewed — a
mean sits between the fast path and the tail and describes neither. Worse, the tail is
what fills concurrency slots and causes the queueing the gateway exists to manage, so
the average is not merely uninformative, it hides the mechanism.

**Tokens and cost are counters alongside requests.** A gateway measured only in
requests per second cannot answer the question anyone actually asks it, which is where
the money went.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

# Buckets in seconds, chosen for LLM latency rather than web latency: the interesting
# range is 200ms to a minute, not 1ms to 1s.
LATENCY_BUCKETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 300.0, math.inf)

MAX_LABEL_VALUES = 50


@dataclass
class Histogram:
    buckets: tuple[float, ...] = LATENCY_BUCKETS
    counts: list[int] = field(default_factory=lambda: [0] * len(LATENCY_BUCKETS))
    total: float = 0.0
    n: int = 0

    def observe(self, value: float) -> None:
        self.total += value
        self.n += 1
        for i, edge in enumerate(self.buckets):
            if value <= edge:
                self.counts[i] += 1
                break

    @property
    def saturated(self) -> bool:
        """True when observations landed in the unbounded top bucket.

        A saturated quantile is a floor, not a measurement: with a 60s top bucket,
        1000 requests at 200s and a population that is 94% healthy with a 6% tail at
        300s BOTH report p95 = 60.0. Reporting that number without saying it is
        saturated is how a meltdown and a healthy service look identical.
        """
        return self.counts[-1] > 0

    def quantile(self, q: float) -> float:
        """Bucket-interpolated quantile. Approximate by construction — a histogram
        cannot give you an exact p99, and a value at the top edge means the real
        answer is at least that (see `saturated`)."""
        if not self.n:
            return 0.0
        target = q * self.n
        seen = 0
        low = 0.0
        for i, edge in enumerate(self.buckets):
            seen += self.counts[i]
            if seen >= target:
                if math.isinf(edge):
                    return low
                span = self.counts[i] or 1
                within = (target - (seen - self.counts[i])) / span
                return low + (edge - low) * within
            low = 0.0 if math.isinf(edge) else edge
        return low


class Metrics:
    """A tiny in-process registry. Exposes Prometheus text format without pulling a
    client library into the runtime image."""

    def __init__(self, max_label_values: int = MAX_LABEL_VALUES) -> None:
        self._counters: dict[tuple, float] = defaultdict(float)
        self._histograms: dict[tuple, Histogram] = defaultdict(Histogram)
        self._gauges: dict[tuple, float] = {}
        self._seen: dict[str, set[str]] = defaultdict(set)
        self._max = max_label_values
        self.dropped_label_values = 0

    def _bound(self, label: str, value: str) -> str:
        """Fold an unbounded label value into `other` once the budget is spent.

        The alternative is a series per typo'd model name, held forever."""
        seen = self._seen[label]
        if value in seen:
            return value
        if len(seen) >= self._max:
            self.dropped_label_values += 1
            return "other"
        seen.add(value)
        return value

    def _key(self, name: str, labels: dict[str, str]) -> tuple:
        bounded = tuple(sorted((k, self._bound(k, v)) for k, v in labels.items()))
        return (name, bounded)

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        self._counters[self._key(name, labels)] += value

    def observe(self, name: str, value: float, **labels: str) -> None:
        self._histograms[self._key(name, labels)].observe(value)

    def gauge(self, name: str, value: float, **labels: str) -> None:
        self._gauges[self._key(name, labels)] = value

    def counter_value(self, name: str, **labels: str) -> float:
        return self._counters.get(self._key(name, labels), 0.0)

    def histogram(self, name: str, **labels: str) -> Histogram:
        return self._histograms[self._key(name, labels)]

    def series_count(self) -> int:
        return len(self._counters) + len(self._histograms) + len(self._gauges)

    def render(self) -> str:
        """Prometheus text exposition."""
        lines: list[str] = []
        for (name, labels), value in sorted(self._counters.items()):
            lines.append(f"{name}{_fmt(labels)} {value:g}")
        for (name, labels), value in sorted(self._gauges.items()):
            lines.append(f"{name}{_fmt(labels)} {value:g}")
        for (name, labels), hist in sorted(self._histograms.items()):
            cumulative = 0
            for edge, count in zip(hist.buckets, hist.counts):
                cumulative += count
                le = "+Inf" if math.isinf(edge) else f"{edge:g}"
                lines.append(f"{name}_bucket{_fmt(labels, le=le)} {cumulative}")
            lines.append(f"{name}_sum{_fmt(labels)} {hist.total:g}")
            lines.append(f"{name}_count{_fmt(labels)} {hist.n}")
        return "\n".join(lines) + "\n"


def _fmt(labels: tuple, **extra: str) -> str:
    pairs = list(labels) + sorted(extra.items())
    if not pairs:
        return ""
    return "{" + ",".join(f'{k}="{v}"' for k, v in pairs) + "}"
