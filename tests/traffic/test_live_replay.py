"""live_replay: per-request rows on the wall clock, failed ones kept, windows trustworthy."""

import json
import sys
import time

import pytest

from gitm.traffic import live_replay as lr
from gitm.traffic import runner
from gitm.traffic.varying import slice_trace, varying_trace


@pytest.fixture(scope="module")
def trace():
    t = varying_trace()
    return slice_trace(t, 0.0, 6.0)


def detailed(trace, *, offset=1000.0, fail=(), drop_output_lens=False):
    n = len(trace.requests)
    starts = [offset + r.arrival_s for r in trace.requests]
    ttfts = [0.0 if i in fail else 0.2 for i in range(n)]
    latencies = [0.0 if i in fail else 0.29 for i in range(n)]
    errors = ["boom" if i in fail else "" for i in range(n)]
    out = {"start_times": starts, "ttfts": ttfts, "latencies": latencies, "errors": errors,
           "input_lens": [r.input_tokens for r in trace.requests],
           "output_lens": [0 if i in fail else 10 for i in range(n)]}
    if drop_output_lens:
        out["output_lens"] = [10] * (n - len(fail))
    return out


def test_rows_are_one_per_request_in_order_on_the_wall_clock(trace):
    anchor = time.time()
    recs, notes = lr.records_from_detailed(detailed(trace), trace, anchor)
    assert len(recs) == len(trace.requests)
    for r, req in zip(recs, trace.requests, strict=True):
        assert r.arrival_wall_s - anchor == pytest.approx(req.arrival_s, abs=1e-6)
        assert r.ttft_s == pytest.approx(0.2)
        assert r.finished_wall_s == pytest.approx(r.first_token_wall_s + 0.09)
        assert r.n_output_tokens == 10
    assert not notes


def test_rows_from_a_window_that_starts_after_zero_are_not_early():
    # bench sends request 0 at the anchor plus its own arrival time, not at the anchor.
    window = slice_trace(varying_trace(), 3.0, 9.0)
    assert window.requests[0].arrival_s > 0
    anchor = time.time()
    recs, _ = lr.records_from_detailed(detailed(window), window, anchor)
    for r, req in zip(recs, window.requests, strict=True):
        assert r.arrival_wall_s - anchor == pytest.approx(req.arrival_s, abs=1e-6)


def test_a_failed_request_stays_a_row_with_no_first_token(trace):
    recs, notes = lr.records_from_detailed(detailed(trace, fail={1, 3}), trace, 5.0)
    assert len(recs) == len(trace.requests)
    for i in (1, 3):
        assert recs[i].first_token_wall_s is None and recs[i].n_output_tokens == 0
        assert recs[i].arrival_wall_s is not None
        assert not recs[i].meets_slo(1.0, 0.05)
    assert recs[0].first_token_wall_s is not None
    assert any("2 of" in n and "failed" in n for n in notes)


def test_output_lens_that_list_only_the_successes_are_matched_in_order(trace):
    recs, notes = lr.records_from_detailed(
        detailed(trace, fail={2}, drop_output_lens=True), trace, 0.0)
    assert recs[2].n_output_tokens == 0 and recs[3].n_output_tokens == 10
    assert any("only the successful" in n for n in notes)


@pytest.mark.parametrize("break_it, text", [
    (lambda d: d.pop("start_times"), "save-detailed"),
    (lambda d: d["ttfts"].pop(), "do not match the trace"),
    (lambda d: d["start_times"].reverse(), "not in trace order"),
    (lambda d: d["input_lens"].__setitem__(0, 7), "input lengths differ"),
    (lambda d: d.pop("output_lens"), "output_lens missing or unmatched"),
    (lambda d: d["output_lens"].pop(), "output_lens missing or unmatched"),
])
def test_a_result_that_does_not_line_up_gives_no_rows_and_says_why(trace, break_it, text):
    d = detailed(trace)
    break_it(d)
    recs, notes = lr.records_from_detailed(d, trace, 0.0)
    assert recs == [] and any(text in n for n in notes)


def test_the_launcher_stamps_the_wall_time_of_the_main_run_line():
    anchor: dict = {}
    code = ("import time;print('warming up',flush=True);time.sleep(0.4);"
            "print('Starting main benchmark run...',flush=True);time.sleep(0.4)")
    t0 = time.time()
    rc, out, _ = lr._streaming_launcher(anchor)([sys.executable, "-c", code], 30.0)
    assert rc == 0 and "Starting main" in out
    assert 0.3 < anchor["t"] - t0 < 0.9, "stamped when the line printed, not at launch or exit"


def test_the_launcher_calls_back_when_the_main_run_line_prints():
    anchor: dict = {}
    got: list[float] = []
    code = ("import time;print('warming up',flush=True);time.sleep(0.4);"
            "print('Starting main benchmark run...',flush=True);time.sleep(0.6)")
    t0 = time.time()
    seen_at: list[float] = []

    def cb(t):
        got.append(t)
        seen_at.append(time.time())

    rc, _, _ = lr._streaming_launcher(anchor, cb)([sys.executable, "-c", code], 30.0)
    assert rc == 0 and got == [anchor["t"]]
    assert seen_at[0] - t0 < 1.0, "called while bench was still running, not after it exited"


def test_a_callback_that_raises_does_not_stop_the_replay():
    def boom(_t):
        raise RuntimeError("runner bug")

    anchor: dict = {}
    code = "print('Starting main benchmark run...',flush=True);print('rest',flush=True)"
    rc, out, _ = lr._streaming_launcher(anchor, boom)([sys.executable, "-c", code], 30.0)
    assert rc == 0 and "rest" in out and "t" in anchor


def test_the_launcher_kills_a_run_that_overstays():
    rc, _, err = lr._streaming_launcher({})([sys.executable, "-c", "import time;time.sleep(30)"], 0.5)
    assert rc == 124 and "timed out" in err


def _stub_vllm(monkeypatch, fake_bench):
    monkeypatch.setattr(runner, "check_vllm", lambda: "0.28.0")
    monkeypatch.setattr(runner, "vllm_executable", lambda: "vllm")
    import gitm.serve.vllm as sv
    monkeypatch.setattr(sv, "served_model_name", lambda url, m: m)
    monkeypatch.setattr(lr, "_streaming_launcher", fake_bench)


def test_replay_end_to_end_with_a_stubbed_bench(trace, tmp_path, monkeypatch):
    seen = {}

    def fake(anchor, on_anchor=None):
        def launch(argv, timeout_s):
            seen["argv"] = argv
            anchor["t"] = 2000.0
            path = argv[argv.index("--result-filename") + 1]
            json.dump(detailed(trace, offset=77.0, fail={0}), open(path, "w"))
            return 0, "", ""
        return launch

    _stub_vllm(monkeypatch, fake)
    r = lr.replay(trace, "http://x:8000", model="m", out_dir=tmp_path)
    assert "--save-detailed" in seen["argv"] and "--max-concurrency" not in seen["argv"]
    assert r.ok and len(r.records) == len(trace.requests)
    assert r.trace_sha256 == trace.meta.sha256
    assert r.records[1].arrival_wall_s == pytest.approx(2000.0 + trace.requests[1].arrival_s)
    assert r.records[0].first_token_wall_s is None


def test_replay_without_the_marker_says_the_windows_cannot_be_trusted(trace, tmp_path, monkeypatch):
    def fake(anchor, on_anchor=None):
        def launch(argv, timeout_s):
            path = argv[argv.index("--result-filename") + 1]
            json.dump(detailed(trace), open(path, "w"))
            return 0, "", ""
        return launch

    _stub_vllm(monkeypatch, fake)
    r = lr.replay(trace, "http://x:8000", model="m", out_dir=tmp_path)
    assert any("NOT trustworthy" in n for n in r.notes)


def test_a_bench_that_dies_returns_the_exit_code_and_no_rows(trace, tmp_path, monkeypatch):
    def fake(anchor, on_anchor=None):
        return lambda argv, timeout_s: (1, "", "Traceback: boom")

    _stub_vllm(monkeypatch, fake)
    r = lr.replay(trace, "http://x:8000", model="m", out_dir=tmp_path)
    assert not r.ok and r.returncode == 1 and r.records == []
    assert any("boom" in n for n in r.notes)


def test_replay_refuses_before_firing_when_vllm_is_too_old(trace, tmp_path, monkeypatch):
    def too_old():
        raise RuntimeError("vllm 0.20 has no timed_trace")

    monkeypatch.setattr(runner, "check_vllm", too_old)
    fired = []
    monkeypatch.setattr(lr, "_streaming_launcher", lambda a, cb=None: lambda *x: fired.append(x))
    with pytest.raises(RuntimeError):
        lr.replay(trace, "http://x:8000", model="m", out_dir=tmp_path)
    assert not fired


# --------------------------------------------------------------------------- #
# real bench output                                                           #
# --------------------------------------------------------------------------- #
def test_a_real_bench_result_lines_up_with_its_trace():
    """The first 12 requests of a real vllm 0.31.0 run (Qwen3-8B, one H200, job 583).

    Checks the column names and shapes that the hand-built results above assume. The file has
    no failed request, so the failed-row path is still covered only by the built results."""
    import pathlib

    fixture = pathlib.Path(__file__).parents[1] / "fixtures" / "traffic" / "bench_detailed_vllm_0_31_0.json"
    doc = json.loads(fixture.read_text())
    full = varying_trace(seed=0)
    first12 = slice_trace(full, 0.0, full.requests[12].arrival_s)
    assert len(first12.requests) == 12
    recs, notes = lr.records_from_detailed(doc, first12, anchor_wall_s=1000.0)
    assert len(recs) == 12 and not notes
    for i, (r, req) in enumerate(zip(recs, first12.requests, strict=True)):
        assert r.arrival_wall_s == pytest.approx(1000.0 + req.arrival_s, abs=0.05), i
        assert r.ttft_s == pytest.approx(doc["ttfts"][i])
        assert r.finished_wall_s == pytest.approx(r.arrival_wall_s + doc["latencies"][i])
        assert r.n_output_tokens == doc["output_lens"][i]
