"""Telemetry snapshot from collector rows (gitm.agents.telemetry_snapshot, ENG-248).

Rows in the collector's shape (collector/src/aggregator.cpp), under the keys it stores for both
engines (collector/data/signal_names.json): gauges every tick, one series per DP rank; counters
and histograms as one delta per window; bucket rows carry ``le``, the sum row carries
``sample_count``.
"""

from __future__ import annotations

import pytest

from gitm.agents.telemetry_snapshot import snapshot

T0 = 1_793_000_000.0
BUCKETS = {"0.1": 10, "0.5": 60, "1.0": 90, "+Inf": 100}  # cumulative, 100 observations
REASON = "gen_ai.response.finish_reasons"
TX = {"network.io.direction": "transmit"}
RX = {"network.io.direction": "receive"}


class Store:
    def __init__(self, engine="vllm", seconds=10.0):
        self.engine, self.rows = engine, []
        self.windows = [{"window_id": "w1", "host_name": "h1", "engine_name": engine,
                         "window_start": T0, "window_end": T0 + seconds}]

    def row(self, key, value, ts=T0 + 10, window="w1", **extra):
        self.rows.append({"window_id": window, "host_name": "h1", "sample_ts": ts, "key": key,
                          "value": value, **extra})

    def gauge(self, key, per_tick, ranks=1):
        for t, v in enumerate(per_tick):
            for rank in range(ranks):
                self.row(key, v / ranks, ts=T0 + t,
                         attributes={"gen_ai.server.dp_rank": str(rank)})

    def hist(self, key, buckets=BUCKETS, total=None, count=100):
        for le, n in buckets.items():
            self.row(key, n, attributes={"le": le})
        if total is not None:
            self.row(key, total, sample_count=count)

    def snap(self, **kw):
        return snapshot(self.rows, self.windows, **kw)


def vllm_store():
    s = Store()
    s.gauge("gen_ai.server.requests.running", [10, 20, 30, 40], ranks=2)
    s.gauge("gen_ai.server.requests.waiting", [0, 0, 4, 8], ranks=2)
    s.gauge("gen_ai.server.kv_cache.usage", [0.5, 0.6, 1.8, 1.9], ranks=2)
    s.row("gen_ai.server.preemptions", 5)
    s.row("gen_ai.server.request.count", 40, attributes={REASON: "stop"})
    s.row("gen_ai.server.request.count", 10, attributes={REASON: "length"})
    s.row("gen_ai.server.request.count", 7, attributes={REASON: "abort"})
    s.hist("gen_ai.server.time_to_first_token", total=40.0)
    s.hist("gen_ai.server.inter_token_latency")
    s.hist("gen_ai.server.time_per_output_token", {"0.025": 10, "0.05": 40, "+Inf": 50},
           total=2.0, count=50)
    s.hist("gen_ai.server.request.prompt_tokens",
           {"128": 10, "1024": 60, "4096": 100, "+Inf": 100}, total=200_000)
    s.hist("gen_ai.server.request.generation_tokens",
           {"64": 20, "256": 80, "1024": 100, "+Inf": 100}, total=20_000)
    s.row("gen_ai.server.prefix_cache.queries", 1000)
    s.row("gen_ai.server.prefix_cache.hits", 250)
    return s


def test_vllm_window_gives_every_field_the_store_can_show():
    snap = vllm_store().snap(ttft_slo_s=0.5, tpot_slo_s=0.3, offered_rate=6.0)
    f = snap.fields
    # Gauges: DP ranks summed per tick, then percentiles over ticks.
    assert f["running_p90"] == pytest.approx(37.0)
    assert f["kv_p90"] == pytest.approx(1.87)
    assert f["waiting_growth"] == pytest.approx(6.0)
    # Counters over the window's 10 s; aborts aren't served.
    assert f["preempt_per_s"] == pytest.approx(0.5)
    assert f["served_rate"] == pytest.approx(5.0)
    assert f["served_frac"] == pytest.approx(5.0 / 6.0)
    # Buckets, interpolated: rank 50 sits 40/50 of the way through (0.1, 0.5].
    assert f["ttft_p50"] == pytest.approx(0.42)
    assert f["miss_ttft"] == pytest.approx(0.40)
    assert f["miss_tpot"] == pytest.approx(0.65)  # ITL steps over 0.3 s
    assert f["tpot_mean"] == pytest.approx(0.04)
    assert f["tpot_p50"] == pytest.approx(0.0375)  # rank 25 halfway through (0.025, 0.05]
    assert f["in_out_ratio"] == pytest.approx(10.0)
    assert f["prefix_hit"] == pytest.approx(0.25)
    # Everything but what the store can't show, and the GPU fields (no DCGM rows here).
    assert {k for k in snap.missing if not k.startswith("gpu")} == {"stall_rate"}


def test_a_quantile_past_the_last_finite_bound_reports_that_bound():
    s = Store()
    s.hist("gen_ai.server.time_to_first_token", {"0.1": 10, "1.0": 50, "+Inf": 100})
    assert s.snap().fields["ttft_p99"] == 1.0


def test_sglang_without_kv_retraction_or_tpot_rows_names_each_key():
    s = Store("sglang")
    s.gauge("gen_ai.server.requests.running", [8, 8])
    s.gauge("gen_ai.server.prefix_cache.hit_rate", [0.2, 0.4])
    s.row("gen_ai.server.request.count", 30)
    snap = s.snap(offered_rate=3.0)
    assert snap.fields["served_frac"] == pytest.approx(1.0)
    assert snap.fields["prefix_hit"] == pytest.approx(0.3)
    assert "no gen_ai.server.kv_cache.usage rows" in snap.missing["kv_p90"]
    assert "no gen_ai.server.time_per_output_token rows" in snap.missing["tpot_mean"]
    assert "no gen_ai.server.request.preemptions rows" in snap.missing["preempt_per_s"]
    assert "request log" in snap.missing["preempt_per_s"]
    assert "no gen_ai.server.time_to_first_token rows" in snap.missing["ttft_p50"]


def test_sglang_window_has_kv_retractions_and_tpot():
    """SGLang's retractions are a histogram of retractions per finished request (its log)."""
    s = Store("sglang")
    s.gauge("gen_ai.server.kv_cache.usage", [0.25, 0.5, 0.75, 1.0])
    s.hist("gen_ai.server.request.preemptions", {"1.0": 30, "5.0": 39, "+Inf": 40},
           total=127, count=401)
    s.row("gen_ai.server.time_per_output_token", 43.4, sample_count=401)
    f = s.snap().fields
    assert f["kv_p90"] == pytest.approx(0.925)
    assert f["preempt_per_s"] == pytest.approx(12.7)  # the sum, 127 over 10 s; not the buckets
    assert f["tpot_mean"] == pytest.approx(43.4 / 401)


def test_missing_inputs_are_named_never_zero():
    snap = vllm_store().snap()
    for name in ("miss_ttft", "miss_tpot"):
        assert name not in snap.fields and snap.missing[name] == "no SLO target given"
    assert "offered rate" in snap.missing["served_frac"]
    empty = Store().snap()
    assert empty.fields == {}
    assert "no gen_ai.server.kv_cache.usage rows" in empty.missing["kv_p90"]


def test_rows_outside_the_windows_are_ignored():
    s = vllm_store()
    s.row("gen_ai.server.preemptions", 1000, window="other")
    assert s.snap().fields["preempt_per_s"] == pytest.approx(0.5)


def test_bad_rows_are_reported_and_dropped():
    s = Store()
    s.row("gen_ai.server.preemptions", float("nan"))
    s.row("gen_ai.server.time_to_first_token", 3, attributes={"le": "soon"})
    snap = s.snap()
    assert len(snap.problems) == 2 and "preempt_per_s" in snap.missing


def test_two_engines_are_refused():
    s = Store()
    s.windows.append({**s.windows[0], "window_id": "w2", "engine_name": "sglang"})
    with pytest.raises(ValueError, match="one engine"):
        s.snap()


def test_zero_observations_are_named_as_such():
    s = Store()
    s.hist("gen_ai.server.time_to_first_token", {"0.1": 0, "+Inf": 0})
    s.row("gen_ai.server.prefix_cache.queries", 0)
    s.row("gen_ai.server.prefix_cache.hits", 0)
    snap = s.snap(ttft_slo_s=1.0)
    assert snap.missing["ttft_p50"] == "no ttft observations in these windows"
    assert snap.missing["miss_ttft"] == "no ttft observations in these windows"
    assert snap.missing["prefix_hit"] == "no prefix-cache queries in these windows"


def test_a_window_without_deltas_is_left_out_of_the_rates():
    # w2 was swept closed with gauges only: counting its 10 s would halve served_rate.
    s = vllm_store()
    s.windows.append({**s.windows[0], "window_id": "w2", "window_start": T0 + 10,
                      "window_end": T0 + 20})
    s.row("gen_ai.server.requests.running", 50, ts=T0 + 12, window="w2")
    snap = s.snap(offered_rate=5.0)
    assert snap.fields["served_rate"] == pytest.approx(5.0)
    assert snap.seconds == pytest.approx(10.0)
    assert any("window w2" in p for p in snap.problems)


def test_errored_requests_are_not_served():
    s = Store()
    s.row("gen_ai.server.request.count", 40, attributes={REASON: "stop"})
    s.row("gen_ai.server.request.count", 10, attributes={REASON: "error"})
    assert s.snap().fields["served_rate"] == pytest.approx(4.0)


def test_attributes_as_json_text_are_read():
    s = Store()
    for le, n in BUCKETS.items():
        s.row("gen_ai.server.time_to_first_token", n, attributes=f'{{"le": "{le}"}}')
    assert s.snap().fields["ttft_p50"] == pytest.approx(0.42)


def test_prefix_hit_without_hit_rows_is_missing_not_zero():
    s = Store()
    s.row("gen_ai.server.prefix_cache.queries", 1000)
    snap = s.snap()
    assert "prefix_hit" not in snap.fields
    assert "gen_ai.server.prefix_cache.hits" in snap.missing["prefix_hit"]


@pytest.mark.parametrize("change", [{"engine_name": "tgi"}, {"window_end": "not a time"}])
def test_bad_windows_raise(change):
    s = Store()
    s.windows[0].update(change)
    with pytest.raises(ValueError):
        s.snap()


def test_dcgm_rows_give_gpu_means_and_the_spread_across_gpus():
    # Two GPUs, two ticks: GPU 0 busier than GPU 1 (an uneven MoE layer looks like this).
    s = vllm_store()
    for t, (a, b) in enumerate([(0.9, 0.5), (0.7, 0.3)]):
        s.row("hw.gpu.sm.active", a, ts=T0 + t, device_id=0)
        s.row("hw.gpu.sm.active", b, ts=T0 + t, device_id=1)
        s.row("hw.gpu.graphics_engine.active", 0.4, ts=T0 + t, device_id=0)
        s.row("hw.gpu.graphics_engine.active", 0.6, ts=T0 + t, device_id=1)
        s.row("hw.gpu.nvlink.throughput", 2e9, attributes=TX, ts=T0 + t, device_id=0)
        s.row("hw.gpu.nvlink.throughput", 4e9, attributes=TX, ts=T0 + t, device_id=1)
        s.row("hw.gpu.nvlink.throughput", 9e9, attributes=RX, ts=T0 + t, device_id=0)
    f = s.snap(ttft_slo_s=0.5, tpot_slo_s=0.3, gpu_count=2).fields
    assert f["gpus"] == 2
    assert f["gpu_sm_active_mean"] == pytest.approx(0.6)
    assert f["gpu_sm_active_spread"] == pytest.approx(0.4)  # 0.8 vs 0.4
    assert f["gpu_gr_active_mean"] == pytest.approx(0.5)
    assert f["gpu_nvlink_tx_gbs_mean"] == pytest.approx(3.0)


def test_no_dcgm_rows_names_the_missing_gpu_source():
    snap = vllm_store().snap(ttft_slo_s=0.5, tpot_slo_s=0.3)
    assert "gpu_sm_active_spread" not in snap.fields
    assert "--gpu-source dcgm" in snap.missing["gpu_sm_active_spread"]


def test_a_gpu_row_without_a_device_is_a_problem_not_a_reading():
    s = vllm_store()
    s.row("hw.gpu.sm.active", 0.5)
    snap = s.snap(ttft_slo_s=0.5, tpot_slo_s=0.3)
    assert "gpu_sm_active_mean" not in snap.fields
    assert any("no device_id" in p for p in snap.problems)


def test_gpus_counts_devices_from_any_gpu_reading():
    # No usable SM-active rows, but two devices report GR-engine activity.
    s = vllm_store()
    s.row("hw.gpu.graphics_engine.active", 0.4, device_id=0)
    s.row("hw.gpu.graphics_engine.active", 0.6, device_id=1)
    snap = s.snap(ttft_slo_s=0.5, tpot_slo_s=0.3, gpu_count=2)
    assert snap.fields["gpus"] == 2
    assert "gpu_sm_active_mean" in snap.missing


def eight_gpus_one_busy():
    # A model on 1 of the host's 8 GPUs: the collector reports all 8.
    s = vllm_store()
    s.row("hw.gpu.sm.active", 0.8, device_id=3)
    for dev in (0, 1, 2, 4, 5, 6, 7):
        s.row("hw.gpu.sm.active", 0.0, device_id=dev)
    return s


def test_gpu_fields_are_over_the_busiest_gpu_count_gpus():
    snap = eight_gpus_one_busy().snap(ttft_slo_s=0.5, tpot_slo_s=0.3, gpu_count=1)
    assert snap.fields["gpus"] == 1
    assert snap.fields["gpu_sm_active_mean"] == pytest.approx(0.8)
    assert snap.fields["gpu_sm_active_spread"] == 0
    assert any("busiest (3), not 0, 1, 2, 4, 5, 6, 7" in p for p in snap.problems)


def test_device_ids_sort_as_numbers():
    s = vllm_store()
    for dev in range(12):
        s.row("hw.gpu.sm.active", 0.5 if dev in (2, 10) else 0.0, device_id=dev)
    snap = s.snap(ttft_slo_s=0.5, tpot_slo_s=0.3, gpu_count=2)
    assert any("busiest (2, 10), not 0, 1, 3, 4, 5, 6, 7, 8, 9, 11" in p for p in snap.problems)


def test_gpus_without_activity_readings_cant_be_ranked():
    # NVLink rows only: nothing says which GPU is the model's.
    s = vllm_store()
    s.row("hw.gpu.nvlink.throughput", 0.0, attributes=TX, device_id=0)
    s.row("hw.gpu.nvlink.throughput", 4e9, attributes=TX, device_id=1)
    snap = s.snap(ttft_slo_s=0.5, tpot_slo_s=0.3, gpu_count=1)
    assert "gpu_nvlink_tx_gbs_mean" not in snap.fields
    assert "0, 1 have no activity readings" in snap.missing["gpu_nvlink_tx_gbs_mean"]


def test_more_than_one_gpu_without_gpu_count_leaves_the_gpu_fields_missing():
    snap = eight_gpus_one_busy().snap(ttft_slo_s=0.5, tpot_slo_s=0.3)
    for name in ("gpus", "gpu_sm_active_mean", "gpu_sm_active_spread"):
        assert name not in snap.fields
        assert "no gpu_count" in snap.missing[name]


def test_fewer_gpus_than_gpu_count_leaves_the_gpu_fields_missing():
    snap = eight_gpus_one_busy().snap(ttft_slo_s=0.5, tpot_slo_s=0.3, gpu_count=16)
    assert "gpus" not in snap.fields
    assert "fewer than gpu_count 16" in snap.missing["gpu_sm_active_mean"]


def test_one_gpu_needs_no_gpu_count():
    s = vllm_store()
    s.row("hw.gpu.sm.active", 0.5, device_id=0)
    f = s.snap(ttft_slo_s=0.5, tpot_slo_s=0.3).fields
    assert f["gpus"] == 1 and f["gpu_sm_active_mean"] == pytest.approx(0.5)


def test_a_gpu_count_below_one_raises():
    with pytest.raises(ValueError, match="gpu_count"):
        vllm_store().snap(gpu_count=0)


def test_busy_frac_is_the_share_of_ticks_with_a_request_running():
    s = Store()
    s.gauge("gen_ai.server.requests.running", [0, 0, 0, 4, 8], ranks=2)
    assert s.snap().fields["busy_frac"] == pytest.approx(0.4)
    assert "busy_frac" in Store().snap().missing
