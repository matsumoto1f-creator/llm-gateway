# llm-gateway — working notes

Read README.md first.

## Ground rules

- Everything time-dependent takes a `Clock`. No test may sleep.
- Settlement lives in a `finally`. Any early return between admission and settlement
  leaks a reservation until its lease expires.
- The offline path (fixture upstream, in-memory limiter, ManualClock) must keep working.
- Never log the value of `ANTHROPIC_API_KEY`.

## Lab notes (what not to try)

- **Your fixture must be able to PRODUCE the error before its absence is evidence.**
  The fixture computed `input_tokens = len(prompt)//4` — the router's exact estimator —
  so estimation error was zero by construction and 70 green tests proved nothing about
  the ledger. `token_skew` and `failure_billing` exist so the harness can generate the
  divergence it claims to measure.
- **A ledger defect always drifts in the safe-looking direction.** Abandoned
  reservations refunded to zero, failures cost zero, the daily cap never rolled. Every
  one made the gateway look more correct than it was. When auditing this code, ask
  what would happen if the number were wrong — not whether the test passes.
- **Do not measure something your own fixture parameterises.** The original thesis had
  two headline numbers that were both free parameters of the simulation — a demo that
  reports your own choices back at you. Measure what arithmetic or theory fixes
  independently: `OTPM / max_tokens` is division; utilisation loss under pessimistic
  reservation is a property of the output distribution.
- **A 429 must not trip a circuit breaker.** It means the provider is alive and busy.
  Opening on it shifts load to a fallback that then rate-limits too.
- **Do not retry a provider that returned 503.** Move down the chain. Retrying it is
  the amplification the project is about.
- **Two attempt caps, not one.** A single global cap is consumed by retries on the
  first model and the fallback never runs.
- **Charge the retry budget only for amplification.** Charging every fallback starved
  the budget during a total outage — 142 of 150 requests failed while a healthy
  provider sat idle. Same provider or a degraded one: charge. Healthy alternative: free.
- **Refunds are signed.** Actual above reserved is a negative refund; clamping at zero
  mints capacity.
- **Defer vs reject depends on WHICH limit bound.** Token capacity refills within the
  window; a daily dollar cap does not. A retry-after on a depleted budget is a lie.

## Verify a change

```bash
pytest -q
gateway concurrency          # 400k OTPM / 64k max_tokens must be 6
gateway outage --requests 300  # amplification must stay near 1x, reservations 0
```
