# llm-gateway

An API gateway for LLM traffic. **Admission is a continuous lever, not a bit — and a
refusal is only as honest as the ledger behind it.**

The cost of a request *is* knowable at admission: `max_tokens` plus input tokens
bounds it exactly, before a byte is generated. The bound is known and **loose**, and
admission's whole job is choosing where on that looseness to sit.

Runs entirely offline — deterministic fixtures, an injected clock, no Redis, no Docker,
no API key.

---

## Start here

```bash
pip install -e ".[dev]"
gateway concurrency
```

```
      OTPM  max_tokens  concurrent   what binds
   400,000      64,000           6   OTPM
   400,000      16,000          25   OTPM
   400,000       4,096          97   OTPM
   400,000       1,024         390   OTPM
```

**That is arithmetic, not a benchmark.** Providers reserve against `max_tokens` — the
ceiling you send them — and reconcile against actual usage after the response
completes. So the scarce resource is *reserved* output tokens, and your effective
concurrency is `OTPM ÷ max_tokens`.

At the common streaming default of `max_tokens: 64000`, a 400,000 OTPM workspace
serves **six concurrent requests** — on a model whose 600-per-minute request limit is
nowhere near reached. Teams spend weeks tuning RPM and connection pools while the
thing throttling them is a constant in their client code.

```bash
gateway reservation      # what reserving the worst case costs you
gateway clamp            # admission is not one bit
gateway retry-budget     # why retries should be budgeted in dollars
gateway outage --requests 300   # 300 requests through a total primary outage
gateway metrics          # what an LLM gateway must measure differently
```

---

## Admission is not one bit

Almost every gateway models admission as admit-or-reject. But `max_tokens` is a
**continuous lever the gateway is already sending upstream**, which means when capacity
is tight the correct move is usually not to refuse the request — it is to admit it with
a smaller ceiling and say so.

```
   #  decision   granted  reason
   1     admit     64000  within budget
   2     admit     64000  within budget
   3     clamp     12000  max_tokens clamped 64000 -> 12000, limited by token-per-minute
                          capacity. The answer may be truncated; ask again for the
                          remainder rather than assuming it was complete.
```

A caller who asked for 64,000 tokens and needed 800 does not care. A caller truncated
at 12,000 needs to know, and can ask again. Refusing serves neither, and a reject-only
gateway stops one request earlier and serves nothing after.

The clamp always names **which** dimension bound it, because a caller told only
"clamped" cannot tell whether to wait a minute or ask finance for more budget.

**Reserving the true pessimum is the other half of the trap.** Against a realistic
right-skewed output distribution, reserving `max_tokens` on every request runs at about
a quarter of the utilisation of reserving the mean — you buy safety by throwing away
three-quarters of your capacity. So the reservation is an estimate with a settlement,
and everything difficult lives in the reconciliation:

- **Settlement is best-effort.** A client disconnect, a crashed worker or an abandoned
  stream means it never runs, so reservations carry a **lease** and are reaped.
  Without that, every disconnect permanently removes capacity — a failure that looks
  like a memory leak and is not one.
- **Refunds are signed.** Actual usage above the reservation is a *negative* refund;
  clamping it at zero mints capacity every time an estimate comes in low.
- **A failed attempt still costs money.** Cost is a sum over attempts, and a budget
  counting only successes under-reports precisely when things are going wrong.

**A dollar budget is a depletable cap, not a refillable bucket.** When token capacity
is short the gateway defers with a retry-after it can keep. When the *daily budget* is
short it rejects — handing back a 60-second retry-after on a cap that will not refill
until the period rolls is a lie the caller will act on, and it turns the last hours of
a period into a retry storm against a wall.

---

## Refusing to amplify

```
Primary provider is down. 300 requests, chain opus -> sonnet -> haiku.

  outcomes            {'ok': 158, 'rate_limited': 142}
  upstream calls      163 for 300 client requests (amplification 0.54x)
  dead provider hit   5 times
  open reservations   0
```

**A 429 is not a failure.** It is the provider correctly telling you its limit.
Tripping a circuit breaker on it is how a rate limit becomes an outage: the breaker
opens, traffic shifts to a fallback, the fallback rate-limits too, and now two
providers are down because one said "slow down". Breakers here trip on server errors
and timeouts only.

**A provider that just answered "unavailable" is not retried.** It will answer the
same way in fifty milliseconds. The request moves down the chain instead — which also
means retries cannot starve the fallback, a bug this had until an outage demo exposed
it: a single global attempt cap was consumed entirely by retries on the first model, so
the request died at the provider that was already failing.

**Retries are budgeted in cost, not count.** The standard retry budget caps retries as
a fraction of successful *requests*. Right shape, wrong unit: in LLM traffic one
request can cost a thousand times another, so a count-based cap lets the most expensive
traffic retry hardest — exactly the traffic already straining the provider's token
limits. Here, $1.00 of successful traffic earns $0.15 of budget, which buys seventy-five
retries at $0.002 or **zero** at $0.60.

**But the budget is charged only when the attempt is amplification.** This one took a
demonstration to see. Charging every fallback meant that when the primary was fully
down — when *every* request needs a fallback and there is no successful traffic to earn
budget from — the budget starved and **142 of 150 requests failed while a healthy
provider sat idle**. The distinction the budget actually cares about is where the load
lands: piling onto a struggling provider is amplification, moving load to a different
provider whose circuit is closed is routing, and routing adds nothing to the failing
system. Same provider or a degraded one: charged. Healthy alternative: free.

**Half-open admits one probe, under a lease.** Letting the queue through on a single
success re-floods a provider that has only just come back; a probe that hangs must not
hold the circuit shut forever.

---

## A fallback is an unannounced model swap

`Served.substituted` tells the caller they did not get the model they asked for, and
the metric is keyed on **both** names:

```
gateway_substitutions_total{requested="claude-opus-5",served="claude-haiku-4-5"} 1
```

A single `model` label cannot express a swap. Without both names the fallback's cost
and quality are attributed to a model nobody ran — which converts an outage into an
unattributable quality regression weeks later. Substitution is also a *policy*: a team
doing structured extraction sets `allow_fallback: false`, because a different model
returns a different shape and a hard failure is preferable.

---

## Measuring it

**Latency is a histogram, never a mean.** LLM latency is heavily right-skewed: a mean
of 2.56s sits between a p50 of 0.39s and a p95 of 22.5s and describes neither. Worse,
the tail is what fills concurrency slots and causes the queueing the gateway exists to
manage — so the average is not merely uninformative, it hides the mechanism.

**Cardinality is bounded on purpose.** A caller-supplied `model` name is unbounded and
untrusted — a cardinality bomb aimed at the gateway, since every distinct label
combination is a time series held forever. Values beyond a declared budget fold into
`other` rather than minting new series.

---

## How the design got here, and what a review of the shipped code found

**Before any code**, the design was stress-tested by five adversarial reviews, and the
original thesis was largely demolished. Concurrent budget overshoot is bounded by
*concurrency × max-cost-per-request* — roughly 0.4% of a monthly cap, rounding error.
"Reserve then settle" is authorization-and-capture: the credit card, not an invention.
And most damagingly, **both planned measurements were free parameters of the fixture** —
a simulation where you choose the traffic and the limits reports your own choices back.

That produced the constraint the demonstrations are built on: *measure only what theory
or arithmetic determines independently of the simulation*. `OTPM ÷ max_tokens` is
division. Utilisation loss under pessimistic reservation is a property of the output
distribution.

**Then the same review was pointed at the shipped code, and found six defects that
seventy green tests did not.** All were confirmed by running it, and all are fixed:

| defect | why it mattered |
|---|---|
| `reap()` refunded an abandoned reservation and charged nothing | A client disconnect — the case where the provider most likely *did* generate and bill — credited the team. Now charged at a stated `orphan_charge`. |
| `UpstreamError` carried no usage; every raise site raised before token accounting | `wasted_usd` was **identically zero**. The docstring claimed failures cost money; the code could not produce it. Errors now carry billed usage. |
| `assert wasted_usd >= 0.0` | A **tautology**, on a path where the value was always 0.0. Replaced by a parametrised test across three billing modes — including a `refused` arm, because inflating every failure into money is the opposite error. |
| `Budget.roll()` never reset `spend_usd` | `daily_budget_usd` was a **lifetime** cap that happened to zero on restart. Invisible in every test; permanently strands a team in production. |
| the histogram's top bucket was 60s | 1000 requests at 200s and a 94%-healthy-with-6%-tail-at-300s population **both reported p95 = 60.0**. A meltdown and a healthy service were indistinguishable. Buckets extended and saturation is now reported. |
| `Request.stream` declared, consumed nowhere | A claim of capability the code did not have. Removed rather than faked. |

And the finding about the project rather than about gateways: the fixture computed
`input_tokens = len(prompt) // 4` — **the exact expression the router uses as its
estimator**. Estimation error was zero by construction, failures cost zero by
construction, so the ledger reconciled perfectly in every scenario the harness could
generate. The green suite proved nothing about the claim.

That earns the first lesson its complement:

> Do not measure what your fixture parameterises —
> **and your fixture must be able to produce the error before its absence is evidence.**

The fixture now has a `token_skew` (ASCII 1.0, templated 1.35, CJK 1.9) so the
estimator can be wrong about input at all, and a `failure_billing` mode so a failed
attempt can cost something. Both are declared as *modelled semantics of the fixture*,
never as a claim about any vendor's policy.

---

## Layout

```
src/llm_gateway/
  admission.py    reserve, clamp, settle, reap — the core
  resilience.py   cost-weighted retry budget, breakers that ignore 429s
  router.py       the request path; settlement lives in a finally
  config.py       YAML with referential integrity and safe hot reload
  metrics.py      bounded cardinality, LLM-shaped histograms
  providers.py    fixture upstream with RPM, TPM, concurrency and outages
  clock.py        injected time, so a test never sleeps
  models.py       typed contracts
  cli.py          the demonstrations
```

## Known gaps

- Single-process. The in-memory limiter is correct for one worker and **wrong** for
  more than one: two workers each admit against their own view and the cap is
  effectively doubled. A Redis backend is the fix and the interface is shaped for it,
  but shipping it untested would be worse than naming it.
- No streaming, and the field that pretended otherwise has been removed. Streaming
  makes HTTP status a lie — a response that returns 200 and dies mid-stream reads as a
  success, so error rates read near zero during exactly the incident you care about.
  It also moves settlement: a unary call's return is *first-token* time, not
  completion. This is the most valuable thing missing.
- Prompt caching is priced but not modelled as a feedback loop. Cache hit rates depend
  on the gateway's own scheduling, so cost is partly a function of its admission
  decisions — genuinely interesting and not attempted here.
- No OpenTelemetry spans. Metrics only. Trace sampling would drop exactly the rare
  events this project is about, and getting that right needs tail sampling.
