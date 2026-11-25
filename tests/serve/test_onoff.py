"""ENG-183: the on/off runner's decision loop, with a fake engine and fake traffic."""

from __future__ import annotations

import json

import pytest

from gitm.serve import onoff
from gitm.serve.onoff import INCONCLUSIVE, KEPT, REVERTED, OnOffConfig, Rules, Window, decide
from gitm.traffic.shift import N_BINS, TrafficProfile

BASE = {"max_num_batched_tokens": 8192}


def _profile(requests: int = 400, span_s: float = 200.0) -> TrafficProfile:
    hist = [0] * N_BINS
    hist[20] = requests
    return TrafficProfile(requests=requests, span_s=span_s, input_hist=tuple(hist),
                          output_hist=tuple(hist))


class Engine:
    """Scores 1.0 on the baseline and ``on_score`` with the lever, with a little wobble."""

    def __init__(self, on_score: float, profiles=None, timeouts=(), noise=None, on_window=None):
        self.on_score = on_score
        self.noise = iter(noise or [])
        self.levers: dict[str, int] = {}
        self.applied: list[dict[str, int]] = []
        self.arms: list[str] = []
        self.flipped: list[bool] = []
        self.profiles = iter(profiles or [])
        self.timeouts = set(timeouts)
        self.on_window = on_window or {}
        self.n = 0

    def apply(self, levers):
        self.n += 1
        if self.n in self.timeouts:
            self.levers = dict(BASE)
            raise TimeoutError("idle")
        self.levers = dict(levers)
        self.applied.append(dict(levers))

    def run_window(self, flipped: bool = False) -> Window:
        on = self.levers != BASE
        self.arms.append("on" if on else "off")
        self.flipped.append(flipped)
        wobble = next(self.noise, 0.002 * (-1) ** len(self.arms)) if on else 0.0
        score = (self.on_score if on else 1.0) + wobble
        return Window(next(self.profiles, _profile()), score, **(self.on_window if on else {}))


#: Short checks, so a test needs 3 or 5 pairs, not 10 to 20.
FAST = OnOffConfig(checks=(3, 5))


def _decide(engine, config=FAST):
    return decide("max_num_batched_tokens", 32768, BASE, apply=engine.apply,
                  run_window=engine.run_window, config=config)


def test_the_defaults_are_the_eng_177_table():
    c = OnOffConfig()
    assert (c.checks, c.z, c.min_gain, c.max_dropped, c.flip_budget, c.cutoff) == (
        (10, 15, 20), 2.5, 0.02, 5, 26, 0.25)
    assert (c.revert_tok_s_ratio, c.revert_ttft_p99_ratio, c.revert_tpot_p99_ratio,
            c.revert_extra_failures) == (0.70, 2.5, 5.0, 2)


def test_a_clear_gain_is_kept_and_left_on():
    e = Engine(on_score=1.2)
    r = _decide(e)
    assert r["verdict"] == KEPT
    assert r["pairs_counted"] == 3
    assert e.levers == {"max_num_batched_tokens": 32768}
    assert r["effect"] == pytest.approx(0.2, abs=0.01)


def test_the_order_is_off_on_then_on_off_so_a_pair_costs_one_flip():
    e = Engine(on_score=1.2)
    r = _decide(e)
    assert e.arms == ["off", "on", "on", "off", "off", "on"]
    # Each window is told whether the lever moved just before it, so it can settle.
    assert e.flipped == [True, True, False, True, False, True]
    # Three flips and no flip back: it ended on. The opening baseline request is not a flip.
    assert r["flips"] == 3 and len(e.applied) == 4


def test_with_the_real_numbers_the_first_look_is_at_ten_pairs():
    r = _decide(Engine(on_score=1.2), OnOffConfig())
    assert r["verdict"] == KEPT and r["pairs_counted"] == 10


def test_a_clear_loss_is_reverted_to_the_baseline():
    e = Engine(on_score=0.8)
    assert _decide(e)["verdict"] == REVERTED
    assert e.levers == BASE


def test_no_change_is_inconclusive_after_the_last_check_and_reverts():
    e = Engine(on_score=1.0)
    r = _decide(e)
    assert r["verdict"] == INCONCLUSIVE and "5 pairs" in r["reason"]
    assert r["pairs_counted"] == 5
    assert e.levers == BASE


def test_a_gain_under_two_percent_is_not_kept():
    r = _decide(Engine(on_score=1.01))
    assert r["verdict"] == INCONCLUSIVE


def test_a_noisy_gain_is_not_kept():
    # Mean +10%, but one pair says -15%: not clear of 2.5 standard errors.
    e = Engine(on_score=1.0, noise=[0.25, 0.2, -0.15])
    r = _decide(e, OnOffConfig(checks=(3,)))
    assert r["verdict"] == INCONCLUSIVE and e.levers == BASE


@pytest.mark.parametrize(("on_window", "why"), [
    ({"tok_s": 69.0}, "throughput"),
    ({"ttft_p99_s": 2.6}, "TTFT"),
    ({"tpot_p99_s": 0.26}, "TPOT"),
    ({"failed": 2}, "failed"),
])
def test_the_revert_guard_fires_on_the_first_bad_window(on_window, why):
    good = {"tok_s": 100.0, "ttft_p99_s": 1.0, "tpot_p99_s": 0.05, "failed": 0}
    profile = _profile()
    r = Rules()
    stop = r.add(Window(profile, 1.0, **good), Window(profile, 1.2, **{**good, **on_window}))
    assert stop and stop[0] == REVERTED and why in stop[1]
    assert r.counted == 0


def test_the_revert_guard_also_fires_when_the_traffic_was_not_similar():
    # ENG-177: the guard is on every on window. A traffic shift must not hide a collapse.
    r = Rules()
    stop = r.add(Window(_profile(400), 1.0, tok_s=100.0), Window(_profile(4000), 1.0, tok_s=10.0))
    assert stop and stop[0] == REVERTED and "throughput" in stop[1]
    assert r.dropped == 0


def test_the_revert_guard_also_fires_when_the_on_window_had_no_requests():
    empty = TrafficProfile(requests=0, span_s=200.0, input_hist=(0,) * N_BINS,
                           output_hist=(0,) * N_BINS)
    r = Rules()
    stop = r.add(Window(_profile(), 1.0, tok_s=100.0), Window(empty, 0.0, tok_s=0.0))
    assert stop and stop[0] == REVERTED and "throughput" in stop[1]
    assert "void" in r.pairs[0] and r.dropped == 0


def test_a_goodput_gain_that_costs_throughput_is_not_kept():
    profile = _profile()
    r = Rules(OnOffConfig(checks=(3,)))
    for wobble in (0.0, 0.002, -0.002):
        stop = r.add(Window(profile, 1.0, tok_s=100.0),
                     Window(profile, 1.2 + wobble, tok_s=95.0 + 100 * wobble))
    assert stop == (INCONCLUSIVE, "no clear change after 3 pairs")
    # The same gain with throughput inside the floor is kept.
    r = Rules(OnOffConfig(checks=(3,)))
    for wobble in (0.0, 0.002, -0.002):
        stop = r.add(Window(profile, 1.0, tok_s=100.0),
                     Window(profile, 1.2 + wobble, tok_s=99.9 + 100 * wobble))
    assert stop and stop[0] == KEPT


def test_the_throughput_bar_is_the_larger_of_the_floor_and_the_noise():
    profile = _profile()

    def verdict(on_tok_s):
        r = Rules(OnOffConfig(checks=(3,)))
        for wobble, tok in zip((0.0, 0.002, -0.002), on_tok_s, strict=True):
            stop = r.add(Window(profile, 1.0, tok_s=100.0), Window(profile, 1.2 + wobble, tok_s=tok))
        return stop[0]

    assert verdict((99.0, 99.0, 99.0)) == INCONCLUSIVE  # steady 1% drop: past the 0.25% floor
    assert verdict((99.0, 109.0, 89.0)) == KEPT  # same mean drop, inside 2.5 x SE


def test_a_keep_needs_throughput_from_every_counted_pair_once_any_reports_it():
    profile = _profile()
    for on_tok_s in (80.0, 100.0):  # a loss, and no loss: neither is enough from one pair
        r = Rules(OnOffConfig(checks=(3,)))
        r.add(Window(profile, 1.0), Window(profile, 1.2))
        r.add(Window(profile, 1.0), Window(profile, 1.202))
        stop = r.add(Window(profile, 1.0, tok_s=100.0), Window(profile, 1.198, tok_s=on_tok_s))
        assert stop[0] == INCONCLUSIVE


def test_a_p99_inside_its_slo_does_not_trip_the_guard():
    profile = _profile()
    off, on = Window(profile, 1.0, ttft_p99_s=0.2), Window(profile, 1.0, ttft_p99_s=0.9)
    assert Rules().add(off, on) and Rules(OnOffConfig(ttft_slo_s=1.878)).add(off, on) is None


def test_the_guard_reverts_the_engine_at_once():
    e = Engine(on_score=1.2, on_window={"tok_s": 10.0})
    r = decide("max_num_batched_tokens", 32768, BASE, apply=e.apply, config=FAST,
               run_window=lambda flipped: _with_tok_s(e.run_window()))
    assert r["verdict"] == REVERTED and r["reason"].startswith("revert guard")
    assert r["flips"] == 2 and e.levers == BASE  # on, and the revert


def _with_tok_s(w: Window) -> Window:
    return w if w.tok_s is not None else Window(w.profile, w.score, tok_s=100.0)


def test_pairs_with_different_traffic_are_dropped_and_too_many_is_inconclusive():
    # Every "on" window sees ten times the traffic of its "off" window.
    e = Engine(on_score=1.2)
    r = decide("max_num_batched_tokens", 32768, BASE, apply=e.apply, config=FAST,
               run_window=lambda flipped: _busier_when_on(e))
    assert r["verdict"] == INCONCLUSIVE and r["reason"].startswith("traffic moved")
    assert r["pairs_counted"] == 0 and r["pairs_dropped"] == 6
    assert all(p["traffic_verdict"] == "not_similar" for p in r["pairs"])
    assert e.levers == BASE


def _busier_when_on(e: Engine) -> Window:
    w = e.run_window()
    return Window(_profile(4000), w.score) if e.levers != BASE else w


def test_the_flip_budget_stops_the_run_and_keeps_one_flip_for_the_way_back():
    e = Engine(on_score=1.0)
    r = _decide(e, OnOffConfig(checks=(20,), flip_budget=6))
    assert r["verdict"] == INCONCLUSIVE and r["reason"] == "ran out of flips"
    assert r["flips"] == 6 and r["pairs_counted"] == 5 and e.levers == BASE


def test_the_budget_of_26_reaches_the_20th_pair_after_5_dropped_pairs():
    e = Engine(on_score=1.0)
    n = iter(range(100))
    r = decide("max_num_batched_tokens", 32768, BASE, apply=e.apply, config=OnOffConfig(),
               run_window=lambda flipped: _busier_when_on(e) if next(n) < 10 else e.run_window())
    assert (r["pairs_dropped"], r["pairs_counted"], r["flips"]) == (5, 20, 26)
    assert "20 pairs" in r["reason"]


def test_a_timeout_voids_the_pair_and_uses_up_a_flip():
    e = Engine(on_score=1.2, timeouts={2})
    r = _decide(e)
    assert r["verdict"] == KEPT
    assert r["timeouts"] == 1 and r["pairs_counted"] == 3
    assert r["flips"] == e.n - 1  # every request but the opening one


def test_only_live_levers_are_accepted():
    with pytest.raises(ValueError, match="cannot move live"):
        decide("kv_cache_dtype", 1, {}, apply=lambda _: None, run_window=lambda _: None)


def test_a_value_the_baseline_already_has_is_refused():
    with pytest.raises(ValueError, match="already"):
        decide("max_num_batched_tokens", 8192, BASE, apply=lambda _: None,
               run_window=lambda _: None)


def test_live_apply_passes_the_baseline_as_fallback(monkeypatch):
    seen = {}
    monkeypatch.setattr(onoff, "request_levers", lambda path, levers, **kw: seen.update(kw))
    onoff.live_apply("/tmp/x", BASE, timeout_s=3.0)({"max_num_batched_tokens": 32768})
    assert seen == {"dp_size": 1, "timeout_s": 3.0, "fallback": BASE}


def test_verdict_json_gets_one_ledger_block_and_keeps_the_rest(tmp_path):
    path = tmp_path / "verdict.json"
    path.write_text(json.dumps({"harness": "kept as is"}))
    r = _decide(Engine(on_score=1.2))
    onoff.write_verdict(path, r, gpu_sku="NVIDIA H200",
                        traffic={"trace_id": "abc", "duration_s": 600})
    data = json.loads(path.read_text())
    assert data["harness"] == "kept as is"
    block = data["ledger"]
    assert set(block) == {"lever", "knob_values", "baseline_config", "gpu_sku", "traffic",
                          "metric", "effect", "noise_floor", "flips", "verdict", "pairs"}
    assert block["verdict"] == KEPT and block["gpu_sku"] == "NVIDIA H200"
    assert block["knob_values"] == {"max_num_batched_tokens": 32768}
    assert block["metric"] == {"name": "goodput", "direction": "higher_is_better"}
    assert block["flips"] == r["flips"]


def test_no_counted_pairs_writes_null_effect(tmp_path):
    e = Engine(on_score=1.2)
    r = decide("max_num_batched_tokens", 32768, BASE, apply=e.apply, config=FAST,
               run_window=lambda flipped: _busier_when_on(e))
    onoff.write_verdict(tmp_path / "verdict.json", r, gpu_sku="x", traffic={})
    block = json.loads((tmp_path / "verdict.json").read_text())["ledger"]
    assert block["effect"] is None and block["noise_floor"] is None


def test_an_error_mid_run_puts_the_engine_back_on_the_baseline():
    e = Engine(on_score=1.2)
    calls = iter([e.run_window, lambda: (_ for _ in ()).throw(OSError("scrape failed"))])
    with pytest.raises(OSError):
        decide("max_num_batched_tokens", 32768, BASE, apply=e.apply,
               run_window=lambda flipped: next(calls)())
    assert e.levers == BASE


def test_a_window_with_no_requests_drops_the_pair():
    empty = TrafficProfile(requests=0, span_s=200.0, input_hist=(0,) * N_BINS,
                           output_hist=(0,) * N_BINS)
    e = Engine(on_score=1.2, profiles=[_profile(), empty])
    r = _decide(e)
    assert "void" in r["pairs"][0] and r["pairs_dropped"] == 1 and r["verdict"] == KEPT


def test_a_failed_final_revert_is_recorded_not_raised():
    # Three pairs end on an "on" window, so the run needs a flip back: request 5.
    e = Engine(on_score=1.0, timeouts={5})
    r = _decide(e, OnOffConfig(checks=(3,)))
    assert r["verdict"] == INCONCLUSIVE
    # The fake engine fell back to the baseline, but the runner can't know that.
    assert r["final_apply_error"] and r["levers_now"] is None and e.levers == BASE


def test_a_gain_whose_last_flip_to_on_times_out_is_not_recorded_as_kept(tmp_path):
    # Two pairs end on an "off" window, so keeping the lever needs one more flip: request 4.
    e = Engine(on_score=1.2, timeouts={4})
    r = _decide(e, OnOffConfig(checks=(2,)))
    assert r["verdict"] == INCONCLUSIVE and "could not be left on" in r["reason"]
    assert r["effect"] == pytest.approx(0.2, abs=0.01)
    assert r["levers_now"] is None and e.levers == BASE
    onoff.write_verdict(tmp_path / "verdict.json", r, gpu_sku="x", traffic={})
    assert json.loads((tmp_path / "verdict.json").read_text())["ledger"]["verdict"] == INCONCLUSIVE


def test_a_refused_final_request_asks_for_the_baseline():
    class RefusesTheWayBack(Engine):
        def apply(self, levers):
            self.n += 1
            if self.n == 5:
                raise ValueError("live levers refused")
            self.levers = dict(levers)
            self.applied.append(dict(levers))

    e = RefusesTheWayBack(on_score=1.0)
    r = _decide(e, OnOffConfig(checks=(3,)))
    assert r["final_apply_error"] and e.levers == BASE and r["levers_now"] == BASE


def test_a_timeout_that_wrote_nothing_still_restores_at_the_end():
    # A lock timeout leaves the lever on; the final revert must still be sent.
    class LockTimeout(Engine):
        def apply(self, levers):
            self.n += 1
            if self.n == 3:  # the off flip after the on windows
                raise TimeoutError("another live levers request is still waiting")
            self.levers = dict(levers)
            self.applied.append(dict(levers))

    e = LockTimeout(on_score=1.0)
    r = _decide(e, OnOffConfig(checks=(2,), flip_budget=4))
    assert r["verdict"] == INCONCLUSIVE
    assert e.levers == BASE and r["levers_now"] == BASE


def test_any_other_error_on_the_last_request_still_asks_for_the_baseline():
    class FileBreaksOnTheKeep(Engine):
        def apply(self, levers):
            self.n += 1
            if self.n == 4:  # the request that would leave the lever on
                self.levers = dict(levers)
                raise OSError("disk full")
            self.levers = dict(levers)

    e = FileBreaksOnTheKeep(on_score=1.2)
    with pytest.raises(OSError):
        _decide(e, OnOffConfig(checks=(2,)))
    assert e.levers == BASE
