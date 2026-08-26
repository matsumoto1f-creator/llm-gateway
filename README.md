# llm-gateway

An API gateway for LLM traffic that admits requests against a cost it cannot know
yet, and refuses to amplify the outages it exists to absorb.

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
gateway outage           # 300 requests through a total primary outage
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
limits. Here, $1.00 of successful traffic earns $0.15 of budget, which buys fifty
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

## How the design got here

The first version of this project was built around two different claims: that
concurrent requests blow a shared budget (TOCTOU), and that retry-plus-fallback
amplifies outages by a measurable multiplier. Both were stress-tested by five
adversarial reviews before a line of the gateway was written, and both were largely
demolished:

- Concurrent budget overshoot is bounded by *concurrency × max-cost-per-request* —
  roughly 0.4% of a monthly cap. Rounding error, not a finding.
- "Reserve then settle" is authorization-and-capture. That is the credit card, not an
  invention.
- Most damagingly: **both planned measurements were free parameters of the fixture.**
  A simulation where you choose the traffic and the limits reports your own choices
  back at you.

What survived is what this project is now built on, and the constraint that came out
of it is the reason the demonstrations look the way they do: *measure only what theory
or arithmetic determines independently of the simulation*. `OTPM ÷ max_tokens` is
division. The utilisation loss from pessimistic reservation is a property of the output
distribution. Neither is a number chosen to make a point.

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
- No streaming. Streaming makes HTTP status a lie — a response that returns 200 and
  dies mid-stream reads as a success, so error rates read near zero during exactly the
  incident you care about. Handling it properly means settling from the stream's end
  rather than its start, and that is the most valuable thing missing.
- Prompt caching is priced but not modelled as a feedback loop. Cache hit rates depend
  on the gateway's own scheduling, so cost is partly a function of its admission
  decisions — genuinely interesting and not attempted here.
- No OpenTelemetry spans. Metrics only. Trace sampling would drop exactly the rare
  events this project is about, and getting that right needs tail sampling.
