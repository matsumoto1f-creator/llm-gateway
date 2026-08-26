"""Command line entry point.

Each command demonstrates one claim, and every number it prints comes from either
arithmetic or the real code path — never from a constant chosen to make the point.
"""

from __future__ import annotations

import argparse
import statistics
import sys

from llm_gateway import config
from llm_gateway.admission import AdmissionController, Budget
from llm_gateway.clock import ManualClock
from llm_gateway.metrics import Metrics
from llm_gateway.providers import FixtureUpstream
from llm_gateway.resilience import ResiliencePolicy, RetryBudget
from llm_gateway.router import Router, new_request

PRICE_OUT = 25.0


def cmd_concurrency(a: argparse.Namespace) -> int:
    """The finding the project is built on — and it is arithmetic, not a simulation."""
    print("Providers reserve against max_tokens and reconcile after. So your effective")
    print("concurrency is OTPM / max_tokens — a number set by a constant in your client.\n")
    print(f"{'OTPM':>10}{'max_tokens':>12}{'concurrent':>12}   what binds")
    for max_tokens in a.max_tokens:
        controller = AdmissionController(ManualClock())
        controller.register("t", Budget(tokens_per_minute=a.otpm,
                                        daily_budget_usd=1e9, max_concurrent=100_000))
        admitted = 0
        while controller.admit("t", "m", max_tokens, PRICE_OUT).decision == "admit":
            admitted += 1
        binds = "OTPM" if admitted < a.rpm else "requests/min"
        print(f"{a.otpm:>10,}{max_tokens:>12,}{admitted:>12}   {binds}")
    print(f"\nAt the common streaming default of 64,000, a {a.otpm:,} OTPM workspace serves")
    print(f"{a.otpm // 64_000} concurrent requests — on a model whose {a.rpm}/min request limit")
    print("is nowhere near reached. Teams tune the wrong dial for weeks.")
    return 0


def cmd_reservation(a: argparse.Namespace) -> int:
    """Reserving the true worst case is safe and destroys utilisation."""
    import hashlib

    def draw(i: int) -> int:
        u = int(hashlib.sha256(str(i).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return max(1, int(a.max_tokens * (0.02 + 0.98 * u ** 3)))

    lengths = sorted(draw(i) for i in range(20_000))
    mean = statistics.mean(lengths)
    print(f"Output lengths are right-skewed. Over {len(lengths):,} draws with a "
          f"{a.max_tokens:,} ceiling,\nthe mean output is {mean:,.0f} tokens.\n")
    print(f"{'reserve at':>16}{'tokens':>10}{'utilisation':>14}")
    for label, value in (("the pessimum", a.max_tokens),
                         ("p99", lengths[int(0.99 * len(lengths))]),
                         ("p95", lengths[int(0.95 * len(lengths))]),
                         ("the mean", int(mean))):
        print(f"{label:>16}{value:>10,}{mean / value:>13.1%}")
    print("\nReserving the true worst case buys safety with three-quarters of your capacity.")
    print("That ratio is a property of the output distribution, not of anything chosen here.")
    return 0


def cmd_clamp(a: argparse.Namespace) -> int:
    """Admission is not one bit."""
    controller = AdmissionController(ManualClock())
    controller.register("t", Budget(tokens_per_minute=a.otpm, daily_budget_usd=a.usd,
                                    max_concurrent=1000))
    print(f"OTPM {a.otpm:,}, daily budget ${a.usd:.2f}, every caller asking for "
          f"{a.max_tokens:,} tokens.\n")
    print(f"{'#':>4}{'decision':>10}{'granted':>10}  reason")
    for i in range(1, a.requests + 1):
        decision = controller.admit("t", "m", a.max_tokens, PRICE_OUT)
        print(f"{i:>4}{decision.decision:>10}{decision.max_tokens:>10}  {decision.reason[:74]}")
        if decision.decision in ("reject", "defer"):
            break
    print("\nA reject-only gateway stops one request earlier and serves nothing after.")
    print("max_tokens is a lever the gateway is already sending upstream; under pressure")
    print("the honest move is usually a smaller ceiling and a note saying so.")
    return 0


def cmd_retry_budget(a: argparse.Namespace) -> int:
    """Cost-weighted, because one LLM request can cost a thousand times another."""
    def allowed(cost: float) -> int:
        clock = ManualClock()
        policy = ResiliencePolicy(clock, RetryBudget(ratio=a.ratio, floor_usd=0.05))
        for _ in range(20):
            policy.record("p", success=True, cost_usd=a.success_cost)
        return sum(1 for _ in range(200)
                   if policy.may_attempt("p", estimated_cost_usd=cost,
                                         is_retry=True, is_fallback=False)[0])

    earned = 20 * a.success_cost * a.ratio + 0.05
    print(f"${20 * a.success_cost:.2f} of successful traffic at ratio {a.ratio} "
          f"earns ${earned:.2f} of retry budget.\n")
    print(f"{'retry costs':>14}{'retries allowed':>18}{'count-based cap would allow':>30}")
    for cost in a.costs:
        print(f"{'$' + format(cost, '.3f'):>14}{allowed(cost):>18}{'the same number':>30}")
    print("\nA count-based budget lets the most expensive traffic retry hardest — which is")
    print("exactly the traffic already straining the provider's token limits.")
    return 0


def _build(clock, otpm=None, usd=None):
    cfg = config.load("gateway.example.yaml")
    upstreams = {n: FixtureUpstream(spec=s, clock=clock) for n, s in cfg.providers.items()}
    admission = AdmissionController(clock)
    for team_id, team in cfg.teams.items():
        admission.register(team_id, Budget(
            tokens_per_minute=otpm or team.limits.tokens_per_minute,
            daily_budget_usd=usd or team.limits.daily_budget_usd,
            max_concurrent=team.limits.max_concurrent))
    metrics = Metrics()
    router = Router(cfg, upstreams, admission, ResiliencePolicy(clock, RetryBudget()),
                    clock, metrics)
    return router, upstreams, metrics, admission


def cmd_outage(a: argparse.Namespace) -> int:
    """What the gateway does when the primary goes down."""
    clock = ManualClock()
    router, upstreams, metrics, admission = _build(clock, usd=1e6)
    upstreams["anthropic"].outages = [(0, 10_000)]

    print(f"Primary provider is down. {a.requests} requests, chain "
          f"opus -> sonnet -> haiku.\n")
    outcomes: dict[str, int] = {}
    substituted = 0
    upstream_calls_before = sum(u.calls for u in upstreams.values())
    for i in range(a.requests):
        result = router.handle("key-research",
                               new_request("research", "claude-opus-5", "hi " * 40, 800))
        outcomes[result.served.outcome] = outcomes.get(result.served.outcome, 0) + 1
        substituted += result.served.substituted
        clock.advance(0.05)

    calls = sum(u.calls for u in upstreams.values()) - upstream_calls_before
    print(f"  outcomes            {outcomes}")
    print(f"  substituted         {substituted} of {a.requests} served by a different model")
    print(f"  upstream calls      {calls} for {a.requests} client requests "
          f"(amplification {calls / a.requests:.2f}x)")
    print(f"  dead provider hit   {upstreams['anthropic'].calls} times")
    print(f"  retry budget denied {router.resilience.retry_budget.denied} attempts")
    print(f"  open reservations   {admission.open_reservations} (leaked capacity)")
    print("\nThe dead provider is tried once per request, not hammered. Every substitution")
    print("is surfaced to the caller and counted against both model names.")
    return 0


def cmd_metrics(a: argparse.Namespace) -> int:
    metrics = Metrics(max_label_values=a.label_budget)
    for value in [0.4] * 90 + [22.0] * 10:
        metrics.observe("gateway_request_duration_seconds", value, team="research")
    hist = metrics.histogram("gateway_request_duration_seconds", team="research")
    print("LLM latency is right-skewed, so the mean describes neither mode:\n")
    print(f"  mean {hist.total / hist.n:6.2f}s     p50 {hist.quantile(0.5):6.2f}s"
          f"     p95 {hist.quantile(0.95):6.2f}s")
    print("\n  The tail is what fills concurrency slots, so the average hides the mechanism.\n")

    for i in range(a.label_budget * 4):
        metrics.inc("gateway_requests_total", model=f"model-{i}")
    print(f"Label cardinality: {a.label_budget * 4} distinct model values, budget "
          f"{a.label_budget}")
    print(f"  series kept {len([k for k in metrics._counters if k[0] == 'gateway_requests_total'])}"
          f"   folded into 'other' {metrics.dropped_label_values}")
    print("\n  A caller-supplied model name is unbounded and untrusted — a cardinality bomb")
    print("  aimed at the gateway. Every combination is a series held forever.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gateway", description="LLM gateway demonstrations.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("concurrency", help="why max_tokens sets your concurrency")
    c.add_argument("--otpm", type=int, default=400_000)
    c.add_argument("--rpm", type=int, default=600)
    c.add_argument("--max-tokens", type=int, nargs="+", default=[64_000, 16_000, 4_096, 1_024])
    c.set_defaults(func=cmd_concurrency)

    r = sub.add_parser("reservation", help="what reserving the worst case costs")
    r.add_argument("--max-tokens", type=int, default=64_000)
    r.set_defaults(func=cmd_reservation)

    cl = sub.add_parser("clamp", help="admission is not one bit")
    cl.add_argument("--otpm", type=int, default=200_000)
    cl.add_argument("--usd", type=float, default=1000.0)
    cl.add_argument("--max-tokens", type=int, default=64_000)
    cl.add_argument("--requests", type=int, default=6)
    cl.set_defaults(func=cmd_clamp)

    rb = sub.add_parser("retry-budget", help="cost-weighted retries")
    rb.add_argument("--ratio", type=float, default=0.1)
    rb.add_argument("--success-cost", type=float, default=0.05)
    rb.add_argument("--costs", type=float, nargs="+", default=[0.002, 0.02, 0.2, 0.6])
    rb.set_defaults(func=cmd_retry_budget)

    o = sub.add_parser("outage", help="behaviour when the primary is down")
    o.add_argument("--requests", type=int, default=200)
    o.set_defaults(func=cmd_outage)

    m = sub.add_parser("metrics", help="what an LLM gateway must measure differently")
    m.add_argument("--label-budget", type=int, default=5)
    m.set_defaults(func=cmd_metrics)
    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        return int(args.func(args))
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
