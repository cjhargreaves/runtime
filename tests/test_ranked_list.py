"""The ranked list the fast loop consumes (gitm.agents.ranked_list, ENG-97).

Class, restart cost and expected delta are read off each candidate's own spec, so the levers
here are the real library's (ENG-79, #232), copied with other values where a test needs them.
Synthetic rankings only: nothing here reads live telemetry.
"""

from __future__ import annotations

import json

import pytest

from gitm.agents.policy import RankedCandidate
from gitm.agents.ranked_list import RESTART_SECONDS, rank_for_loop
from gitm.kernels.library import load_library


@pytest.fixture(scope="module")
def library():
    return load_library()


@pytest.fixture(scope="module")
def specs(library):
    return {s.name: s for s in library}


def _with(spec, **update):
    return spec.model_copy(update=update)


def _rc(spec, delta, **kw):
    return RankedCandidate(spec=spec, predicted_delta=delta, **kw)


def _three(specs, classes=(1, 1, 1), costs=("none", "restart", "rebuild")):
    base = list(specs.values())[:3]
    out = [_with(s, lever_class=c, restart_cost=r)
           for s, c, r in zip(base, classes, costs, strict=True)]
    return out, [_rc(s, d) for s, d in zip(out, (0.10, 0.08, 0.05), strict=True)]


def test_every_lever_in_the_real_library_has_a_class_and_restart_cost(library):
    assert library
    assert all(s.lever_class in (1, 2, 3) and s.restart_cost in RESTART_SECONDS for s in library)


def test_strict_on_the_real_library_keeps_class_one_and_names_why_the_rest_are_out(library):
    out = rank_for_loop([_rc(s, 0.05) for s in library])
    class_one = {s.name for s in library if s.lever_class == 1}
    assert class_one, "the real library has no class-1 lever"
    assert set(out.top) == class_one
    assert dict(out.excluded) == {
        s.name: f"class_{s.lever_class}_outside_mvp" for s in library if s.lever_class != 1}


def test_strict_leaves_out_levers_with_no_class_and_says_so(specs):
    bare = [_with(s, lever_class=None, restart_cost=None) for s in list(specs.values())[:3]]
    out = rank_for_loop([_rc(s, 0.05) for s in bare])
    assert out.entries == []
    assert {r for _, r in out.excluded} == {"class_missing,restart_cost_missing"}
    half = _with(bare[0], lever_class=1)
    assert rank_for_loop([_rc(half, 0.05)]).excluded == [(half.name, "restart_cost_missing")]


def test_not_strict_keeps_them_marked_unknown(specs):
    bare = [_with(s, lever_class=None, restart_cost=None) for s in list(specs.values())[:3]]
    out = rank_for_loop([_rc(s, 0.05) for s in bare], strict=False)
    assert len(out.entries) == 3
    assert all(e.lever_class is None and e.restart_cost is None and e.try_cost_s is None
               for e in out.entries)


def test_order_is_the_rankings_unless_cost_weighted(specs):
    three, ranked = _three(specs)
    out = rank_for_loop(ranked)
    assert out.top == [s.name for s in three]
    assert [e.rank for e in out.entries] == [1, 2, 3]
    assert [e.try_cost_s for e in out.entries] == [1.0, 60.0, 600.0]


def test_cost_weighted_prefers_cheap_tries_and_demoted_goes_last(specs):
    (a, b, c), _ = _three(specs, costs=("rebuild", "none", "none"))
    ranked = [_rc(a, 0.10), _rc(b, 0.08), _rc(c, 0.20, demoted=True)]
    assert rank_for_loop(ranked, cost_weighted=True).top == [b.name, a.name, c.name]


def test_cost_weighted_keeps_every_candidate_that_helps_ahead_of_known_losers(specs):
    """A negative predicted delta used to clamp to a score of 0 and, not being flagged demoted,
    sort ahead of a demoted winner and ahead of a zero-delta prior."""
    a, b, c, d = _three(specs, costs=("none", "none", "rebuild"))[0] + [
        _with(list(specs.values())[3], lever_class=1, restart_cost="none")]
    loser, demoted_winner, zero, slow_winner = (
        _rc(a, -0.10), _rc(b, 0.20, demoted=True), _rc(d, 0.0), _rc(c, 0.01))
    out = rank_for_loop([loser, demoted_winner, zero, slow_winner], cost_weighted=True)
    assert out.top == [c.name, d.name, b.name, a.name]  # helps, zero prior, demoted, loser
    assert out.top[-1] == a.name and out.top.index(b.name) < out.top.index(a.name)


def test_cost_weighted_orders_losers_smallest_loss_first_and_leaves_out_non_finite(specs):
    a, b, c = _three(specs)[0]
    win = _rc(_with(list(specs.values())[3], lever_class=1, restart_cost="none"), 0.01)
    out = rank_for_loop([_rc(a, -0.30), _rc(c, float("nan")), _rc(b, -0.05), win],
                        cost_weighted=True)
    assert out.top == [win.spec.name, b.name, a.name]
    assert out.excluded == [(c.name, "non_finite_delta")]
    json.loads(out.to_json())  # a NaN prediction must not break the export
    inf = rank_for_loop([_rc(a, float("inf"))])
    assert inf.entries == [] and inf.excluded == [(a.name, "non_finite_delta")]


def test_class_two_is_out_of_the_mvp(specs):
    three, ranked = _three(specs, classes=(1, 2, 3))
    a, b, c = (s.name for s in three)
    out = rank_for_loop(ranked)
    assert out.top == [a]
    assert out.excluded == [(b, "class_2_outside_mvp"), (c, "class_3_outside_mvp")]
    assert rank_for_loop(ranked, mvp_classes=(1, 2)).top == [a, b]


def test_rejected_and_noop_levers_are_left_out_with_their_reason(specs):
    a, b, c = _three(specs)[0]
    ranked = [_rc(a, 0.1), _rc(b, 0.1, rejected_reason="oom_history"),
              _rc(c, 0.1, baseline_noop="already set")]
    out = rank_for_loop(ranked)
    assert out.top == [a.name]
    assert dict(out.excluded) == {b.name: "rejected:oom_history", c.name: "baseline_noop:already set"}


def test_each_entry_says_what_put_it_there(specs):
    a = _three(specs)[0][0]
    cand = _rc(a, 0.12, delta_source="measured", motivated_by="kv_cache_preemption",
               targets=(("attn_score_value", 0.42),))
    e = rank_for_loop([cand]).entries[0]
    why = " | ".join(e.why)
    assert "measured" in why and "kv_cache_preemption" in why and "attn_score_value" in why
    assert e.expected_delta_range == (a.expected_delta_lo, a.expected_delta_hi)
    assert "library range" in why


def test_the_cause_note_with_the_counters_is_added_when_causes_are_given(specs):
    class Cause:
        signal, note = "admission_backlog", "peak queue depth 30"

    a = _three(specs)[0][0]
    cand = _rc(a, 0.1, motivated_by="admission_backlog")
    assert not any("counters" in w for w in rank_for_loop([cand]).entries[0].why)
    assert "counters: peak queue depth 30" in rank_for_loop([cand], causes=[Cause()]).entries[0].why


def test_top_n_truncates_the_list(specs):
    three, ranked = _three(specs)
    assert rank_for_loop(ranked, top_n=2).top == [s.name for s in three[:2]]


def test_top_n_zero_gives_an_empty_list_and_a_negative_one_is_refused(specs):
    _, ranked = _three(specs)
    assert rank_for_loop(ranked, top_n=0).entries == []
    assert len(rank_for_loop(ranked, top_n=None).entries) == 3
    with pytest.raises(ValueError, match="top_n"):
        rank_for_loop(ranked, top_n=-1)


def test_a_non_finite_library_range_is_dropped_and_the_list_still_exports(specs):
    a, b = _three(specs)[0][:2]
    a = _with(a, expected_delta_lo=float("nan"))
    b = _with(b, expected_delta_hi=float("inf"))
    out = rank_for_loop([_rc(a, 0.1), _rc(b, 0.1)])
    assert [e.expected_delta_range for e in out.entries] == [None, None]
    json.loads(out.to_json())  # allow_nan=False would raise if a NaN had got through


def test_sweep_points_carry_their_levers_class_and_restart_cost(library):
    """The scheduler renames each grid point <lever>_x<m>; it is a copy of the lever's spec,
    so the class and restart cost are on it and need no lookup by name."""
    from gitm.optimizer.vllm_knobs import expand_relative_candidates

    class _Sched:
        max_num_batched_tokens = 4096
        max_num_seqs = 256

    class _Engine:
        scheduler_config = _Sched()

    pairs = [(s, p) for s in library if s.value_multiplier_grid
             for p in expand_relative_candidates(s, _Engine()) if p.name != s.name]
    assert pairs, "no library lever expanded into sweep points"
    assert all(p.lever_class == s.lever_class and p.restart_cost == s.restart_cost
               for s, p in pairs)
    out = rank_for_loop([_rc(p, 0.05) for _, p in pairs], mvp_classes=(1, 2, 3))
    assert out.excluded == [] and len(out.entries) == len(pairs)
    assert {e.lever_class for e in out.entries} == {s.lever_class for s, _ in pairs}


def test_the_output_is_json_and_versioned(specs):
    three, ranked = _three(specs)
    d = json.loads(rank_for_loop(ranked).to_json())
    assert d["schema_version"] == 1
    assert [e["name"] for e in d["entries"]] == [s.name for s in three]
    assert set(RESTART_SECONDS) == {"none", "restart", "rebuild"}
