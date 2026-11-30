"""ENG-238: gap analysis from a run record, collector rows and a planner ceiling manifest."""

from __future__ import annotations

import json

import pytest

from gitm.telemetry.calibration import Ceiling, ceilings_from_manifest, config_hash
from gitm.telemetry.gap import Span, analyze, calibration_rows, main, render_page, snapshot_sql

W1, W2 = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
T1, T2 = "2026-11-18T10:00:00+00:00", "2026-11-18T10:01:40+00:00"
CONFIG = {"model": "Qwen/Qwen3-8B", "engine": "vllm", "engine_version": "0.31.0",
          "engine_kwargs": {"tensor_parallel_size": 1, "max_num_seqs": 64}}


def record(**over):
    return {"run_id": "run-q", "state": "baseline", "baseline_config": CONFIG,
            "window_ids": [W1, W2], "driver_version": "595.91.07", "cuda_version": "13.2",
            "gitm.gpu": {"name": "NVIDIA H200", "count": 1}} | over


def window(wid, start, **over):
    return {"window_id": wid, "host_name": "gitmachine-1", "model_name": "Qwen/Qwen3-8B",
            "engine_name": "vllm", "engine_version": "0.31.0", "window_start": start,
            "seconds": 100.0, "ticks_expected": 100, "ticks_taken": 99, "scrape_failures": 0} | over


def metric(wid, key, value, device=None, n=1, **attrs):
    return {"window_id": wid, "key": key, "device_id": device, "attributes": attrs,
            "value": value, "sample_count": None, "n": n}


def snapshot(devices=(0,), busy=(100, 100), **over):
    rows = []
    for wid in (W1, W2):
        rows += [metric(wid, "gen_ai.client.token.usage", 60_000.0, token_type="prompt"),
                 metric(wid, "gen_ai.client.token.usage", 30_000.0, token_type="generation"),
                 metric(wid, "vllm.prefix_cache_hits", 10_000.0),
                 metric(wid, "gen_ai.server.request.count", 120.0)]
        for d in devices:
            active = 0.5 if d == 0 else 0.0
            rows += [metric(wid, "nvidia.dram_active", active * 100, device=d, n=100),
                     metric(wid, "nvidia.tensor_pipe_active", active * 40, device=d, n=100),
                     metric(wid, "hw.gpu.power", 600.0 * 100, device=d, n=100)]
    return {"run_id": "run-q", "windows": [window(W2, "2026-11-18T10:01:40+00:00"),
                                           window(W1, "2026-11-18T10:00:00+00:00")],
            "metrics": rows,
            "busy": [{"window_id": wid, "n": 100, "busy_n": b}
                     for wid, b in zip((W1, W2), busy, strict=False)]} | over


def manifest(config=CONFIG, chip="NVIDIA H200", gpu_count=1, **phase_over):
    phases = [{"phase": "prefill", "compute_tok_s": 2000.0, "hbm_tok_s": 8000.0},
              {"phase": "decode", "compute_tok_s": 9000.0, "hbm_tok_s": 600.0}]
    for p in phases:
        p.update(phase_over.get(p["phase"], {}))
    return {"chip": chip, "gpu_count": gpu_count, "ceiling_method": "planner test", "config": config,
            "runs": [{"run_id": "planner", "phases": phases}]}


def ceilings(**kw):
    return ceilings_from_manifest(manifest(**kw))


def test_the_gap():
    a = analyze(record(), snapshot(), ceilings())
    pre, dec = a.phases
    # 2 windows x 100 s; prefill computes 120k - 20k cached prompt tokens, decode makes 60k.
    assert pre.measured_tok_s == pytest.approx(500.0) and dec.measured_tok_s == pytest.approx(300.0)
    assert (pre.binding, dec.binding) == ("compute", "hbm")
    assert (pre.share, dec.share) == (pytest.approx(0.25), pytest.approx(0.5))
    assert a.ceiling_time == pytest.approx(0.75) and a.gap == pytest.approx(0.25)
    assert a.headroom == pytest.approx(4 / 3) and a.dominant is dec
    # Fully overlapped, HBM carries both phases: 500/8000 + 300/600.
    assert a.overlapped_time == pytest.approx(0.5625) and not a.ceiling_exceeded
    assert a.measured.coverage == pytest.approx(0.99)
    assert a.measured.mean("nvidia.dram_active") == pytest.approx(0.5)


def test_idle_time_is_not_gap():
    a = analyze(record(), snapshot(busy=(100, 50)), ceilings())
    assert a.measured.busy_fraction == pytest.approx(0.75)
    pre = a.phases[0]
    assert pre.measured_tok_s == pytest.approx(100_000 / 150) and pre.wall_tok_s == pytest.approx(500.0)
    assert a.ceiling_time == pytest.approx(0.75 / 0.75)


def test_no_running_gauge_falls_back_to_wall_time():
    snap = snapshot(busy=[])  # the collector saw no running-requests gauge at all
    a = analyze(record(), snap, ceilings())
    assert a.measured.busy_fraction == 1.0
    assert any("idle time counts as gap" in n for n in a.notes)


def test_nothing_running_refused():
    with pytest.raises(ValueError, match="no request was running"):
        analyze(record(), snapshot(busy=(0, 0)), ceilings())


def test_prompt_tokens_by_source_wins_over_cache_hits():
    snap = snapshot()
    for wid in (W1, W2):
        snap["metrics"] += [metric(wid, "vllm.prompt_tokens_by_source", 40_000.0, source="local_compute"),
                            metric(wid, "vllm.prompt_tokens_by_source", 20_000.0, source="local_cache_hit")]
    assert analyze(record(), snap, ceilings()).phases[0].measured_tok_s == pytest.approx(400.0)


def test_no_prefix_cache_counter_counts_every_prompt_token():
    snap = snapshot()
    snap["metrics"] = [r for r in snap["metrics"] if r["key"] != "vllm.prefix_cache_hits"]
    a = analyze(record(), snap, ceilings())
    assert a.phases[0].measured_tok_s == pytest.approx(600.0)
    assert any("No prefix-cache counter" in n for n in a.notes)


@pytest.mark.parametrize("kw", [{"chip": "AMD Instinct MI355X"}, {"gpu_count": 8},
                                {"config": CONFIG | {"engine_kwargs": {"max_num_seqs": 256}}}])
def test_no_matching_ceiling_fails_loudly(kw):
    with pytest.raises(LookupError, match="no prefill ceiling for config"):
        analyze(record(), snapshot(), ceilings(**kw))


def test_a_ceiling_for_one_phase_only_is_not_enough():
    only_prefill = [c for c in ceilings() if c.phase == "prefill"]
    with pytest.raises(LookupError, match="no decode ceiling"):
        analyze(record(), snapshot(), only_prefill)


def test_interconnect_binds_when_the_planner_gives_it():
    a = analyze(record(**{"gitm.gpu": {"name": "NVIDIA H200", "count": 8}}),
                snapshot(devices=range(8)),
                ceilings(gpu_count=8, decode={"interconnect_tok_s": 400.0}))
    assert a.phases[1].binding == "interconnect" and a.phases[1].ceiling_tok_s == 400.0
    assert any("ENG-206" in n for n in a.notes)  # prefill still has none


def test_extra_host_gpus_are_left_out():
    a = analyze(record(), snapshot(devices=range(8)), ceilings())
    assert list(a.measured.devices) == [0]
    assert any("8 GPUs on the host" in n for n in a.notes)


def test_fewer_gpus_than_the_record_refused():
    with pytest.raises(ValueError, match="DCGM saw 1"):
        analyze(record(**{"gitm.gpu": {"name": "NVIDIA H200", "count": 2}}), snapshot(),
                ceilings(gpu_count=2))


@pytest.mark.parametrize(("snap", "match"), [
    (snapshot(windows=[]), "no closed windows"),
    (snapshot(windows=[window(W1, "t", ticks_expected=None)]), "no closed windows"),
    (snapshot(metrics=[]), "no token counters"),
    (snapshot(windows=[window(W1, T1), window(W2, T2, host_name="other")]), "mix host_names"),
    (snapshot(run_id="someone-else"), "telemetry is for"),
])
def test_unreadable_telemetry_refused(snap, match):
    with pytest.raises(ValueError, match=match):
        analyze(record(), snap, ceilings())


def test_measured_above_the_ceiling_is_flagged():
    a = analyze(record(), snapshot(), ceilings(decode={"hbm_tok_s": 200.0}))
    assert a.ceiling_exceeded
    assert "no gap to report" in render_page(a)
    assert any("ceiling is wrong" in n for n in a.notes)


def test_beating_only_the_additive_bound_is_not_a_wrong_ceiling():
    # Prefill compute-bound and decode HBM-bound can share a step under chunked prefill.
    a = analyze(record(), snapshot(), ceilings(prefill={"compute_tok_s": 600.0},
                                               decode={"hbm_tok_s": 1500.0}))
    assert a.ceiling_time > 1 and not a.ceiling_exceeded
    assert a.overlapped_time == pytest.approx(500 / 600 + 300 / 9000)
    assert "gap is at most 13%" in render_page(a)
    assert not any("ceiling is wrong" in n for n in a.notes)


def test_page():
    page = render_page(analyze(record(), snapshot(), ceilings()))
    assert page.startswith("# Gap analysis: Qwen/Qwen3-8B on 1x NVIDIA H200")
    assert "The gap is 25%: up to 1.3x the throughput for this token mix (44% if" in page
    assert "Decode takes most of the ceiling time, and HBM binds it." in page
    assert "| prefill | 500 | 2,000 | 2,000 | 8,000 | n/a (1 GPU) | compute | 25% | 500 |" in page
    assert "| decode | 300 | 600 | 9,000 | 600 | n/a (1 GPU) | HBM | 50% | 300 |" in page
    assert "busy 100% of it" in page
    # 200 s busy over 240 finished requests, scraped once a second.
    assert "Busy time is sampled, so it is an estimate." in page
    assert "(one every 1.0 s)" in page and "(here 0.83 s of busy time per finished request)" in page
    assert "| 20% | 50% | 600 |" in page  # tensor pipe, DRAM, power
    assert "planner test" in page and config_hash(CONFIG)[:12] in page


def test_a_ceiling_summed_by_step_is_read_as_derived():
    # ENG-105: the larger floor of each step, summed, sits below both parts and binds on neither.
    a = analyze(record(), snapshot(), ceilings(decode={"ceiling_tok_s": 500.0, "binding": "mixed"}))
    dec = a.phases[1]
    assert (dec.ceiling_tok_s, dec.binding) == (500.0, "mixed")
    assert dec.share == pytest.approx(300 / 500)
    # Named by the resource that fills most of the step time: 500/600 of it is HBM time.
    assert dec.mostly == ("hbm", pytest.approx(500 / 600)) and a.phases[0].mostly is None
    page = render_page(a)
    assert "and mixed, mostly HBM (83% of the step time) binds it" in page
    assert "| mixed, mostly HBM (83% of the step time) | 60% |" in page
    assert calibration_rows(a)[1].residual == pytest.approx(300 / 500 - 1)


def test_calibration_rows():
    rows = calibration_rows(analyze(record(), snapshot(), ceilings()))
    assert [(r.phase, r.measured_basis) for r in rows] == [("prefill", "collector_busy"),
                                                          ("decode", "collector_busy")]
    assert rows[1].residual == pytest.approx(300 / 600 - 1)


def test_snapshot_sql_uses_the_window_ids_or_the_run():
    assert f"ARRAY['{W1}', '{W2}']::uuid[]" in snapshot_sql("r", [W1, W2])
    assert "WHERE run_id = 'it''s'" in snapshot_sql("it's")
    with pytest.raises(ValueError, match="not a uuid"):
        snapshot_sql("r", ["1'; drop table metrics; --"])


def test_cli(tmp_path, capsys):
    (tmp_path / "record.json").write_text(json.dumps(record()), encoding="utf-8")
    (tmp_path / "ceilings.json").write_text(json.dumps(manifest()), encoding="utf-8")
    (tmp_path / "telemetry.json").write_text(json.dumps(snapshot()), encoding="utf-8")
    base = [str(tmp_path / "record.json"), "--ceilings", str(tmp_path / "ceilings.json")]
    assert main([*base, "--telemetry", str(tmp_path / "telemetry.json"), "-o", str(tmp_path / "gap.md"),
                 "--json", str(tmp_path / "gap.json")]) == 0
    assert "The gap is 25%" in (tmp_path / "gap.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "gap.json").read_text(encoding="utf-8"))["gap"] == pytest.approx(0.25)
    assert main([*base, "--telemetry", str(tmp_path / "telemetry.json"), "--rows"]) == 0
    assert capsys.readouterr().out.count("'collector_busy'") == 2

    (tmp_path / "ceilings.json").write_text(json.dumps(manifest(gpu_count=8)), encoding="utf-8")
    assert main([*base, "--telemetry", str(tmp_path / "telemetry.json")]) == 2
    assert "no prefill ceiling" in capsys.readouterr().err


def test_a_planner_manifest_needs_no_measured_runs():
    assert {c.phase for c in ceilings()} == {"prefill", "decode"}
    assert all(isinstance(c, Ceiling) and c.interconnect_tok_s is None for c in ceilings())


def test_a_record_without_window_ids_joins_by_time():
    span = Span.from_inputs({"node": "gitmachine-1", "started_at": "2026-11-18T10:00:00Z",
                             "finished_at": "2026-11-18T11:00:00+00:00"})
    sql = snapshot_sql("r", [], span)
    assert "split_part(host_name, '.', 1) = 'gitmachine-1'" in sql
    assert "window_start >= '2026-11-18T10:00:00+00:00'" in sql
    assert "window_end <= '2026-11-18T11:00:00+00:00'" in sql
    assert "'selected_by', 'time'" in sql
    assert "'selected_by', 'window_ids'" in snapshot_sql("r", [W1], span)  # ids win
    assert Span.from_inputs({"node": "gm1", "started_at": "2026-11-18T10:00:00Z"}) is None  # still running


@pytest.mark.parametrize(("inputs", "match"), [
    ({"node": "gm1; drop", "started_at": "2026-11-18T10:00:00Z", "finished_at": "2026-11-18T11:00:00Z"},
     "host name"),
    ({"node": "gm1", "started_at": "2026-11-18T11:00:00Z", "finished_at": "2026-11-18T10:00:00Z"},
     "before it started"),
    ({"node": "gm1", "started_at": "2026-11-18T10:00:00", "finished_at": "2026-11-18T11:00:00"},
     "time zone"),
])
def test_bad_spans_refused(inputs, match):
    with pytest.raises(ValueError, match=match):
        Span.from_inputs(inputs)


def test_cli_reads_the_span_from_inputs(tmp_path, capsys):
    rec = record(window_ids=[])
    (tmp_path / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    (tmp_path / "ceilings.json").write_text(json.dumps(manifest()), encoding="utf-8")
    (tmp_path / "inputs.json").write_text(json.dumps(
        {"node": "gitmachine-1", "started_at": "2026-11-18T10:00:00Z",
         "finished_at": "2026-11-18T11:00:00Z"}), encoding="utf-8")
    assert main([str(tmp_path / "record.json"), "--ceilings", str(tmp_path / "ceilings.json"), "--sql"]) == 0
    assert "'selected_by', 'time'" in capsys.readouterr().out
    a = analyze(rec, snapshot(selected_by="time"), ceilings())
    assert any("no window ids" in n for n in a.notes)


def test_a_snapshot_without_the_busy_count_is_refused():
    # Busy time is per scrape across engines; per-series gauges can't give it.
    snap = snapshot()
    del snap["busy"]
    with pytest.raises(ValueError, match="no per-window busy count"):
        analyze(record(), snap, ceilings())


def test_snapshot_sql_counts_busy_scrapes_once():
    sql = snapshot_sql("r", [W1])
    assert "count(DISTINCT m.sample_ts) FILTER (WHERE m.value > 0) AS busy_n" in sql
    assert "'busy', (SELECT" in sql


@pytest.mark.parametrize(("over", "match"), [
    ({"model_name": "Qwen/Qwen3-32B"}, "model 'Qwen/Qwen3-32B'"),
    ({"engine_name": "sglang"}, "engine 'sglang'"),
    ({"engine_version": "0.30.0"}, "engine version '0.30.0'"),
])
def test_windows_from_another_endpoint_refused(over, match):
    snap = snapshot(windows=[window(W1, T1, **over), window(W2, T2, **over)])
    with pytest.raises(ValueError, match=f"different endpoint: {match}"):
        analyze(record(), snap, ceilings())


def test_windows_without_an_identity_are_noted():
    snap = snapshot(windows=[window(W1, T1, engine_version=None), window(W2, T2, engine_version=None)])
    a = analyze(record(), snap, ceilings())
    assert any("carry no engine version" in n for n in a.notes)


SEQUENTIAL = CONFIG | {"engine_kwargs": {"tensor_parallel_size": 1, "max_num_seqs": 1}}


def test_a_sequential_run_above_the_additive_ceiling_is_a_wrong_ceiling():
    # One request at a time: the phases never share a step, so there is no overlap to claim.
    a = analyze(record(baseline_config=SEQUENTIAL), snapshot(),
                ceilings(config=SEQUENTIAL, prefill={"compute_tok_s": 600.0}, decode={"hbm_tok_s": 1500.0}))
    assert a.sequential and a.ceiling_time > 1 > a.overlapped_time and a.ceiling_exceeded
    page = render_page(a)
    assert "never share a step" in page and "no gap to report" in page
    assert "gap is at most" not in page and not any("shared steps" in n for n in a.notes)


def test_a_sequential_page_claims_no_overlap():
    page = render_page(analyze(record(baseline_config=SEQUENTIAL), snapshot(), ceilings(config=SEQUENTIAL)))
    assert "The gap is 25%: up to 1.3x the throughput for this token mix. Decode" in page
    assert "hid fully under decode" not in page and "with one request at a time they never do" in page


def test_no_calibration_rows_on_wall_time(tmp_path, capsys):
    snap = snapshot()
    snap["busy"] = [b for b in snap["busy"] if b["window_id"] != W2]
    assert calibration_rows(analyze(record(), snap, ceilings())) == []
    (tmp_path / "record.json").write_text(json.dumps(record()), encoding="utf-8")
    (tmp_path / "ceilings.json").write_text(json.dumps(manifest()), encoding="utf-8")
    (tmp_path / "telemetry.json").write_text(json.dumps(snap), encoding="utf-8")
    assert main([str(tmp_path / "record.json"), "--ceilings", str(tmp_path / "ceilings.json"),
                 "--telemetry", str(tmp_path / "telemetry.json"), "--rows"]) == 0
    out = capsys.readouterr()
    assert "INSERT" not in out.out and "1 window(s) have no running-requests gauge" in out.err


def test_the_host_gpu_ranking_does_not_touch_busy_time():
    """Eight GPUs on the host, one for the endpoint: every window has its gauge."""
    a = analyze(record(), snapshot(devices=range(8)), ceilings())
    assert a.measured.windows_without_busy == 0
    assert calibration_rows(a)


def test_a_window_without_token_counters_is_left_out():
    snap = snapshot()
    snap["metrics"] = [r for r in snap["metrics"]
                       if not (r["key"] == "gen_ai.client.token.usage" and r["window_id"] == W2)]
    a = analyze(record(), snap, ceilings())
    assert a.measured.windows == 1 and a.measured.seconds == 100.0
    assert a.measured.generation_tokens == 30_000.0
    assert any("no token counters" in n and "10:01:40" in n for n in a.notes)


def test_a_qualified_node_is_compared_whole():
    span = Span.from_inputs({"node": "gitmachine-1.lab.example", "started_at": "2026-11-18T10:00:00Z",
                             "finished_at": "2026-11-18T11:00:00Z"})
    sql = snapshot_sql("r", [], span)
    assert "host_name = 'gitmachine-1.lab.example'" in sql and "split_part" not in sql


def test_an_invalid_run_is_refused():
    rec = record(state="invalid", invalid_reasons=["3 of 90 responses had the wrong token counts"])
    with pytest.raises(ValueError, match="marked this run invalid: 3 of 90"):
        analyze(rec, snapshot(), ceilings())


def test_a_psql_failure_does_not_print_the_url(tmp_path, capsys, monkeypatch):
    import subprocess

    url = "postgresql://gitm:s3cret@db.example:5432/gitm"

    def fail(argv, **kw):
        raise subprocess.CalledProcessError(2, argv, stderr=f"psql: error: could not connect via {url}")

    monkeypatch.setattr(subprocess, "run", fail)
    (tmp_path / "record.json").write_text(json.dumps(record()), encoding="utf-8")
    (tmp_path / "ceilings.json").write_text(json.dumps(manifest()), encoding="utf-8")
    assert main([str(tmp_path / "record.json"), "--ceilings", str(tmp_path / "ceilings.json"),
                 "--db", url]) == 2
    out = capsys.readouterr()
    assert "s3cret" not in out.err + out.out and "psql failed (exit 2)" in out.err


def test_overlapping_windows_are_refused():
    # Two collectors on the host, both on this endpoint: W2 opens 50 s into W1's 100 s.
    snap = snapshot(windows=[window(W1, "2026-11-18T10:00:00+00:00"),
                             window(W2, "2026-11-18T10:00:50+00:00")])
    with pytest.raises(ValueError, match="overlap"):
        analyze(record(), snap, ceilings())
    # Back to back is not an overlap, with or without window_end.
    snap = snapshot(windows=[window(W1, "2026-11-18T10:00:00+00:00",
                                    window_end="2026-11-18T10:01:40+00:00"),
                             window(W2, "2026-11-18T10:01:40+00:00")])
    assert analyze(record(), snap, ceilings()).phases


def test_a_link_ceiling_on_one_phase_still_counts_when_overlapped():
    # Only decode has an interconnect ceiling, and decode alone already runs past it
    # (300 tok/s against 250). Overlap can't explain that: the ceiling is wrong.
    a = analyze(record(), snapshot(), ceilings(decode={"interconnect_tok_s": 250.0}))
    assert a.overlapped_time == pytest.approx(300 / 250)
    assert a.ceiling_exceeded


@pytest.mark.parametrize("link", [0.0, -1.0, float("inf"), float("nan")])
def test_a_link_rate_must_be_positive_and_finite(link):
    with pytest.raises(ValueError, match="omit it when no link rate is available"):
        ceilings(decode={"interconnect_tok_s": link})
