"""Clock, config and metrics — the parts every other component depends on."""

import math

import pytest

from llm_gateway import config
from llm_gateway.clock import ManualClock
from llm_gateway.metrics import Metrics
from llm_gateway.models import ModelPricing, Served


# ---- clock ---------------------------------------------------------------
def test_the_clock_only_moves_when_told():
    clock = ManualClock()
    assert clock.now() == 0.0
    clock.advance(30)
    assert clock.now() == 30.0


def test_time_cannot_run_backwards():
    """A negative advance is a bug in the caller, and silently accepting it would
    make every window and cooldown calculation quietly wrong."""
    with pytest.raises(ValueError):
        ManualClock().advance(-1)


# ---- pricing -------------------------------------------------------------
def test_cached_input_is_billed_at_its_own_rate():
    """Ignoring cache rates overstates cost by ~10x on a cache-heavy workload, which
    is most agent traffic."""
    pricing = ModelPricing(input_per_mtok=5.0, output_per_mtok=25.0, cached_input_per_mtok=0.5)
    full = pricing.cost(100_000, 10_000)
    cached = pricing.cost(100_000, 10_000, cached_input_tokens=80_000)
    assert cached < full
    assert cached == pytest.approx(0.39, abs=1e-6)


def test_pricing_without_a_cache_rate_bills_cached_tokens_at_full_price():
    pricing = ModelPricing(input_per_mtok=5.0, output_per_mtok=25.0)
    assert pricing.cost(100_000, 0, cached_input_tokens=50_000) == pytest.approx(0.5)


# ---- substitution --------------------------------------------------------
def test_a_fallback_substitution_is_visible_to_the_caller():
    """A fallback keeps the service up by quietly changing what it does. Hiding that
    converts an outage into an unattributable quality regression."""
    assert Served(model_requested="a", model_served="b").substituted is True
    assert Served(model_requested="a", model_served="a").substituted is False
    assert Served(model_requested="a").substituted is False


# ---- config --------------------------------------------------------------
def test_the_example_config_loads():
    cfg = config.load("gateway.example.yaml")
    assert cfg.teams and cfg.models and cfg.providers
    assert cfg.team_for_key("key-research").id == "research"
    assert cfg.team_for_key("nope") is None


def test_a_chain_starts_with_the_requested_model_and_never_repeats_it():
    cfg = config.load("gateway.example.yaml")
    chain = cfg.chain_for("claude-sonnet-5")
    assert chain[0] == "claude-sonnet-5"
    assert chain.count("claude-sonnet-5") == 1


def test_dangling_references_are_caught_at_load(tmp_path):
    """A fallback chain naming a retired model is silent until the exact moment the
    primary fails — which is the only moment the fallback mattered."""
    bad = tmp_path / "c.yaml"
    bad.write_text(
        "providers: {p: {}}\n"
        "models: {m: {provider: p, tier: t, pricing: {input_per_mtok: 1, output_per_mtok: 1}}}\n"
        "fallback: {t: [m, retired-model]}\n"
    )
    with pytest.raises(Exception, match="dangling references"):
        config.load(bad)


def test_a_bad_reload_keeps_serving_the_old_config(tmp_path):
    """A gateway must not go down because someone saved a broken YAML."""
    path = tmp_path / "c.yaml"
    path.write_text(
        'version: "1"\nproviders: {p: {}}\n'
        "models: {m: {provider: p, tier: t, pricing: {input_per_mtok: 1, output_per_mtok: 1}}}\n"
    )
    store = config.ConfigStore(path)
    assert store.current.version == "1"

    path.write_text("providers: {p: {}}\nmodels: {ghost: {provider: MISSING, pricing: {input_per_mtok: 1, output_per_mtok: 1}}}\n")
    import os, time
    os.utime(path, (time.time() + 5, time.time() + 5))

    reloaded, message = store.reload_if_changed()
    assert reloaded is False
    assert "REJECTED" in message
    assert store.current.version == "1"


def test_an_unreadable_config_does_not_raise(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text('version: "1"\n')
    store = config.ConfigStore(path)
    path.unlink()
    reloaded, message = store.reload_if_changed()
    assert reloaded is False and "unreadable" in message


# ---- metrics -------------------------------------------------------------
def test_latency_quantiles_beat_the_mean_on_skewed_data():
    """The mean sits between the fast path and the tail and describes neither — and
    the tail is the part that fills concurrency slots."""
    metrics = Metrics()
    for value in [0.4] * 90 + [22.0] * 10:
        metrics.observe("d", value)
    hist = metrics.histogram("d")

    mean = hist.total / hist.n
    assert hist.quantile(0.50) < mean < hist.quantile(0.95)
    assert hist.quantile(0.95) > 8.0


def test_label_cardinality_is_bounded():
    """Every distinct label combination is a time series held forever. Model names
    look bounded and are not: new models, retired models, and typos."""
    metrics = Metrics(max_label_values=3)
    for i in range(20):
        metrics.inc("requests", model=f"model-{i}")
    kept = {k[1] for k in metrics._counters}
    assert len(kept) == 4          # three real values plus "other"
    assert metrics.dropped_label_values == 17


def test_known_labels_are_never_folded():
    metrics = Metrics(max_label_values=2)
    for _ in range(50):
        metrics.inc("requests", team="research")
    assert metrics.counter_value("requests", team="research") == 50


def test_a_meltdown_is_distinguishable_from_a_healthy_tail():
    """The defect: the top bucket was 60s, so 1000 requests at 200s and a population
    that is 94% healthy with a 6% tail at 300s BOTH reported p95 = 60.0. A meltdown
    and a healthy service looked identical."""
    def p95(values):
        m = Metrics()
        for v in values:
            m.observe("d", v)
        return m.histogram("d").quantile(0.95)

    meltdown = p95([200.5] * 1000)
    healthy_with_tail = p95([1.0] * 940 + [300.0] * 60)
    ordinary = p95([40.5] * 1000)

    assert len({round(meltdown), round(healthy_with_tail), round(ordinary)}) == 3


def test_saturation_is_reported_so_a_floor_is_not_read_as_a_measurement():
    m = Metrics()
    for _ in range(100):
        m.observe("d", 5_000.0)          # beyond every finite bucket
    assert m.histogram("d").saturated is True

    clean = Metrics()
    for _ in range(100):
        clean.observe("d", 1.0)
    assert clean.histogram("d").saturated is False


def test_quantiles_on_an_empty_histogram_are_zero_not_an_error():
    assert Metrics().histogram("nothing").quantile(0.99) == 0.0


def test_prometheus_output_is_well_formed():
    metrics = Metrics()
    metrics.inc("gateway_requests_total", team="research", outcome="ok")
    metrics.observe("gateway_duration_seconds", 1.5, team="research")
    rendered = metrics.render()

    assert 'gateway_requests_total{outcome="ok",team="research"} 1' in rendered
    assert "gateway_duration_seconds_bucket" in rendered
    assert 'le="+Inf"' in rendered
    assert rendered.endswith("\n")


def test_histogram_buckets_are_cumulative():
    metrics = Metrics()
    for value in (0.3, 0.6, 5.0):
        metrics.observe("d", value)
    lines = [l for l in metrics.render().splitlines() if "_bucket" in l]
    counts = [int(l.rsplit(" ", 1)[1]) for l in lines]
    assert counts == sorted(counts)
    assert counts[-1] == 3


# ---- fixture upstream ----------------------------------------------------
def test_output_length_is_not_knowable_before_the_call():
    """The premise of the whole admission problem: two identical requests return
    different output token counts, so no admission check can use the real number."""
    from llm_gateway.models import ModelSpec, ProviderSpec
    from llm_gateway.providers import FixtureUpstream

    upstream = FixtureUpstream(spec=ProviderSpec(name="p", requests_per_minute=100),
                               clock=ManualClock())
    model = ModelSpec(name="m", provider="p",
                      pricing=ModelPricing(input_per_mtok=1, output_per_mtok=5))
    lengths = {upstream.call(model, "same prompt", 1000).usage.output_tokens for _ in range(8)}
    assert len(lengths) > 1


def test_a_429_carries_a_retry_after():
    """Retrying before the window resets is not retrying, it is attacking."""
    from llm_gateway.models import ModelSpec, ProviderSpec
    from llm_gateway.providers import FixtureUpstream, UpstreamError

    upstream = FixtureUpstream(spec=ProviderSpec(name="p", requests_per_minute=2),
                               clock=ManualClock())
    model = ModelSpec(name="m", provider="p",
                      pricing=ModelPricing(input_per_mtok=1, output_per_mtok=5))
    upstream.call(model, "x", 100)
    upstream.call(model, "x", 100)
    with pytest.raises(UpstreamError) as excinfo:
        upstream.call(model, "x", 100)
    assert excinfo.value.status == 429
    assert excinfo.value.retryable is True
    assert excinfo.value.retry_after_s > 0


def test_a_non_retryable_error_is_marked_as_such():
    from llm_gateway.providers import UpstreamError

    err = UpstreamError("bad request", retryable=False, status=400)
    assert err.retryable is False
