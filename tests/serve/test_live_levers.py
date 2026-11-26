"""ENG-94: scheduler levers moved on a running engine, without a restart.

The fake scheduler carries only the fields LiveLevers reads and writes; the
real vLLM 0.31+ scheduler reads the same three every step.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

from gitm.serve.live_levers import LiveLevers, _write_json, ack_path, request_levers


def _scheduler(*, chunked=True, admission_cap=True):
    s = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=chunked, long_prefill_token_threshold=0),
        max_model_len=8192,
        max_num_running_reqs=256,
        max_num_scheduled_tokens=8192,
    )
    if admission_cap:
        s.max_num_active_reqs = 256
    return s


def _ask(path, seq, levers):
    # seq is a time_ns stamp; tests number requests 1, 2, ... for reading.
    _write_json(path, {"seq": SEQ0 + seq, "levers": levers})


SEQ0 = time.time_ns() + 10**12


def _answer(path, rank=0):
    return json.loads(ack_path(path, rank).read_text())


def test_applies_and_reverts_all_three(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64, "max_num_batched_tokens": 2048,
                   "long_prefill_token_threshold": 512})
    live.poll()
    assert (s.max_num_active_reqs, s.max_num_scheduled_tokens,
            s.scheduler_config.long_prefill_token_threshold) == (64, 2048, 512)
    assert s.max_num_running_reqs == 256  # runner slots never move
    assert _answer(path)["seq"] == SEQ0 + 1 and _answer(path)["error"] is None

    _ask(path, 2, {})
    live.poll()
    assert (s.max_num_active_reqs, s.max_num_scheduled_tokens,
            s.scheduler_config.long_prefill_token_threshold) == (256, 8192, 0)
    assert _answer(path)["applied"] == _answer(path)["launch"]


def test_a_lever_left_out_goes_back_to_launch(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64, "max_num_batched_tokens": 2048})
    live.poll()
    _ask(path, 2, {"max_num_seqs": 32})
    live.poll()
    assert (s.max_num_active_reqs, s.max_num_scheduled_tokens) == (32, 8192)


@pytest.mark.parametrize("levers", [
    {"max_num_seqs": 257},                      # above the runner's slots
    {"max_num_batched_tokens": 8193},           # above the launch budget
    {"max_num_seqs": 0},
    {"long_prefill_token_threshold": 8193},     # above max_model_len
    {"max_num_seqs": "64"},
    {"max_num_seqs": True},
    {"scheduling_policy": "priority"},          # not live on vLLM
    {"max_num_seqs": 64, "block_size": 32},     # one bad lever refuses all
    {"max_num_batched_tokens": 100},            # below max_num_seqs (256)
    {"max_num_seqs": 64, "max_num_batched_tokens": 63},
])
def test_refuses_and_changes_nothing(tmp_path, levers):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, levers)
    live.poll()
    assert live.current() == live.launch
    got = _answer(path)
    assert got["seq"] == SEQ0 + 1 and got["error"] == "refused" and got["refused"]


def test_a_request_from_before_the_engine_started_is_ignored(tmp_path):
    path = tmp_path / "levers.json"
    _write_json(path, {"seq": time.time_ns() - 1, "levers": {"max_num_seqs": 64}})
    s = _scheduler()
    LiveLevers(s, path).poll()
    assert s.max_num_active_reqs == 256
    assert not ack_path(path).exists()


def test_token_levers_refused_with_whole_mm_items(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    s.scheduler_config.disable_chunked_mm_input = True
    live = LiveLevers(s, path)
    _ask(path, 1, {"long_prefill_token_threshold": 512})
    live.poll()
    assert s.scheduler_config.long_prefill_token_threshold == 0
    assert "long_prefill_token_threshold" in _answer(path)["refused"]


def test_budget_leaves_room_for_a_spec_decode_step(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    s.num_spec_tokens = 3
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 1, "max_num_batched_tokens": 3})
    live.poll()
    assert "max_num_batched_tokens" in _answer(path)["refused"]
    _ask(path, 2, {"max_num_seqs": 1, "max_num_batched_tokens": 4})
    live.poll()
    assert s.max_num_scheduled_tokens == 4


def test_token_levers_need_chunked_prefill(tmp_path):
    s, path = _scheduler(chunked=False), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_batched_tokens": 2048})
    live.poll()
    assert s.max_num_scheduled_tokens == 8192
    assert "max_num_batched_tokens" in _answer(path)["refused"]


def test_max_num_seqs_needs_the_admission_cap(tmp_path):
    s, path = _scheduler(admission_cap=False), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    assert s.max_num_running_reqs == 256
    assert "0.31" in _answer(path)["refused"]["max_num_seqs"]


def test_a_broken_file_never_raises(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    live.poll()  # no file yet
    for text in ("{not json", '{"levers": {}}', "[]", '{"seq": true, "levers": {}}'):
        tmp = tmp_path / "tmp"
        tmp.write_text(text)
        tmp.replace(path)
        live.poll()
        assert live.current() == live.launch
        assert _answer(path)["error"]


def test_bad_bytes_are_answered_not_raised(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    path.write_bytes(b'{"seq": 1, "levers": {"max_num_seqs": 64}}\xff\xfe')
    live.poll()
    assert live.current() == live.launch
    assert _answer(path)["error"]


def test_an_unchanged_file_is_read_once(tmp_path, monkeypatch):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    monkeypatch.setattr(live, "_apply", lambda _: pytest.fail("re-read"))
    live.poll()


def test_request_levers_waits_for_every_rank(tmp_path):
    path = tmp_path / "levers.json"
    cores = [LiveLevers(_scheduler(), path, dp_rank=r) for r in range(2)]
    stop = threading.Event()

    def step():
        while not stop.is_set():
            for c in cores:
                c.poll()

    t = threading.Thread(target=step)
    t.start()
    try:
        answers = request_levers(path, {"max_num_seqs": 64}, dp_size=2, timeout_s=5)
        assert [a["applied"]["max_num_seqs"] for a in answers] == [64, 64]
        with pytest.raises(ValueError, match="refused"):
            request_levers(path, {"max_num_seqs": 999}, dp_size=2, timeout_s=5)
        answers = request_levers(path, {}, dp_size=2, timeout_s=5)
        assert [a["applied"]["max_num_seqs"] for a in answers] == [256, 256]
    finally:
        stop.set()
        t.join()


def test_request_levers_times_out_with_no_engine(tmp_path):
    with pytest.raises(TimeoutError, match=r"\[0\]"):
        request_levers(tmp_path / "levers.json", {"max_num_seqs": 64}, timeout_s=0.05)


def test_an_expired_request_is_not_applied(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _write_json(path, {"seq": SEQ0 + 1, "expires": time.time_ns() - 1,
                       "levers": {"max_num_seqs": 64}})
    live.poll()
    assert s.max_num_active_reqs == 256
    assert _answer(path)["error"] == "expired"


def test_a_timed_out_request_is_superseded_on_disk(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)  # up, but idle: does not poll while we wait
    with pytest.raises(TimeoutError, match="reset"):
        request_levers(path, {"max_num_seqs": 64}, timeout_s=0.05,
                       fallback={"max_num_seqs": 128})
    live.poll()  # the next request arrives
    assert s.max_num_active_reqs == 128


def test_a_core_that_applied_a_timed_out_request_is_brought_back(tmp_path):
    path = tmp_path / "levers.json"
    quick, idle = (LiveLevers(_scheduler(), path, dp_rank=r) for r in range(2))
    stop = threading.Event()
    t = threading.Thread(target=lambda: [quick.poll() for _ in iter(stop.is_set, True)])
    t.start()
    try:
        with pytest.raises(TimeoutError, match=r"\[1\]"):
            request_levers(path, {"max_num_seqs": 64}, dp_size=2, timeout_s=0.2)
    finally:
        stop.set()
        t.join()
    quick.poll()
    idle.poll()
    assert quick.current() == idle.current() == quick.launch


def test_an_answer_just_past_the_expiry_still_counts(tmp_path):
    core = LiveLevers(_scheduler(), tmp_path / "levers.json")
    answer = core._answer

    def slow_answer(*a, **k):  # read in time, answered after the expiry
        time.sleep(0.2)
        answer(*a, **k)

    core._answer = slow_answer

    def step():  # one poll that finds the request, then stop
        while not core.path.exists():
            time.sleep(0.005)
        core.poll()

    t = threading.Thread(target=step)
    t.start()
    try:
        got = request_levers(core.path, {"max_num_seqs": 64}, timeout_s=0.1)
    finally:
        t.join()
    assert got[0]["applied"]["max_num_seqs"] == 64


def test_a_refused_request_brings_a_core_back_to_the_fallback(tmp_path):
    # ENG-203: this core applied a request that timed out, and the file that
    # superseded it was overwritten by the next request before it was read.
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    _write_json(path, {"seq": SEQ0 + 2, "levers": {"max_num_seqs": 999},
                       "fallback": {"max_num_seqs": 128}})
    live.poll()
    assert s.max_num_active_reqs == 128
    assert _answer(path)["error"] == "refused"
    assert _answer(path)["applied"]["max_num_seqs"] == 128


def test_an_expired_request_brings_a_core_back_to_the_fallback(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    _write_json(path, {"seq": SEQ0 + 2, "expires": time.time_ns() - 1,
                       "levers": {"max_num_seqs": 32}, "fallback": {}})
    live.poll()
    assert s.max_num_active_reqs == 256
    assert _answer(path)["error"] == "expired"


def test_a_refused_request_with_no_fallback_changes_nothing(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    _ask(path, 2, {"max_num_seqs": 999})
    live.poll()
    assert s.max_num_active_reqs == 64


def test_a_bad_fallback_is_not_applied(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    _write_json(path, {"seq": SEQ0 + 2, "levers": {"max_num_seqs": 999},
                       "fallback": {"max_num_seqs": 128, "max_num_batched_tokens": 0}})
    live.poll()
    assert s.max_num_active_reqs == 64
    assert s.max_num_scheduled_tokens == 8192
    assert _answer(path)["refused"]["fallback.max_num_batched_tokens"]


def test_a_fallback_may_repeat_launch_values_of_a_fixed_lever(tmp_path):
    s, path = _scheduler(chunked=False), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    confirmed = _answer(path)["applied"]  # includes the launch token values
    _write_json(path, {"seq": SEQ0 + 2, "levers": {"max_num_seqs": 999},
                       "fallback": {**confirmed, "max_num_seqs": 96}})
    live.poll()
    assert s.max_num_active_reqs == 96
    assert not any(k.startswith("fallback.") for k in _answer(path)["refused"])


def test_the_write_after_a_timeout_may_repeat_launch_values_too(tmp_path):
    # After a timeout the fallback is written as plain "levers". A core without
    # chunked prefill that applied the timed-out request must still come back.
    s, path = _scheduler(chunked=False), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _ask(path, 1, {"max_num_seqs": 64})
    live.poll()
    confirmed = _answer(path)["applied"]  # the whole answer, launch 8192 and 0 included
    _ask(path, 2, {"max_num_seqs": 8})
    live.poll()
    _ask(path, 3, confirmed)
    live.poll()
    assert s.max_num_active_reqs == 64 and _answer(path)["error"] is None


def test_a_fallback_launch_value_must_still_be_an_int(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _write_json(path, {"seq": SEQ0 + 1, "levers": {"max_num_seqs": 999},
                       "fallback": {"max_num_batched_tokens": 8192.0}})
    live.poll()
    assert type(s.max_num_scheduled_tokens) is int
    assert _answer(path)["refused"]["fallback.max_num_batched_tokens"]


def test_request_levers_sends_its_fallback_with_the_request(tmp_path):
    s, path = _scheduler(), tmp_path / "levers.json"
    live = LiveLevers(s, path)
    _write_json(path, {"seq": time.time_ns(), "levers": {"max_num_seqs": 64}})
    live.poll()  # left on 64 by a request the writer gave up on
    stop = threading.Event()
    t = threading.Thread(target=lambda: [live.poll() for _ in iter(stop.is_set, True)])
    t.start()
    try:
        with pytest.raises(ValueError, match="refused"):
            request_levers(path, {"max_num_seqs": 999}, timeout_s=5,
                           fallback={"max_num_seqs": 128})
    finally:
        stop.set()
        t.join()
    assert s.max_num_active_reqs == 128


@pytest.mark.parametrize("dp_size", [0, -1])
def test_request_levers_refuses_no_ranks(tmp_path, dp_size):
    path = tmp_path / "levers.json"
    with pytest.raises(ValueError, match="dp_size"):
        request_levers(path, {"max_num_seqs": 64}, dp_size=dp_size)
    assert not path.exists()


def test_a_second_request_waits_for_the_first(tmp_path):
    import fcntl

    path = tmp_path / "levers.json"
    with open(f"{path}.lock", "a") as held:  # a request still waiting on its answers
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match="another"):
            request_levers(path, {"max_num_seqs": 64}, timeout_s=0.05)
    assert not path.exists()  # it never overwrote the pending request


def test_a_request_queued_behind_a_timeout_still_runs(tmp_path):
    import fcntl

    path = tmp_path / "levers.json"
    core = LiveLevers(_scheduler(), path)
    stop = threading.Event()
    ahead = threading.Event()

    def hold():  # a request ahead, waiting out its timeout and grace
        with open(f"{path}.lock", "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            ahead.set()
            time.sleep(0.4)

    def step():
        while not stop.is_set():
            core.poll()
            time.sleep(0.005)

    threads = [threading.Thread(target=hold), threading.Thread(target=step)]
    for t in threads:
        t.start()
    try:
        ahead.wait()
        got = request_levers(path, {"max_num_seqs": 64}, timeout_s=0.1)
    finally:
        stop.set()
        for t in threads:
            t.join()
    assert got[0]["applied"]["max_num_seqs"] == 64


def test_overlapping_requests_both_get_answers(tmp_path):
    path = tmp_path / "levers.json"
    core = LiveLevers(_scheduler(), path)
    stop = threading.Event()

    def step():
        while not stop.is_set():
            core.poll()
            time.sleep(0.005)

    results = {}

    def ask(name, levers):
        try:
            results[name] = request_levers(path, levers, timeout_s=5)[0]["applied"]
        except Exception as e:  # noqa: BLE001
            results[name] = e

    t = threading.Thread(target=step)
    t.start()
    askers = [threading.Thread(target=ask, args=(n, {"max_num_seqs": v}))
              for n, v in (("a", 64), ("b", 32))]
    try:
        for a in askers:
            a.start()
        for a in askers:
            a.join()
    finally:
        stop.set()
        t.join()
    assert results["a"]["max_num_seqs"] == 64
    assert results["b"]["max_num_seqs"] == 32


def test_scheduler_class_polls_before_each_step(tmp_path, monkeypatch):
    # Stand-in vllm modules: CI has no vLLM. Only the mixin is under test.
    class Scheduler:
        def __init__(self):
            self.vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_index=0))
            self.__dict__.update(vars(_scheduler()))
            self.seen = []

        def schedule(self, throttle_prefills=False):
            self.seen.append(self.max_num_active_reqs)

    for name, attr, cls in [("vllm.v1.core.sched.scheduler", "Scheduler", Scheduler),
                            ("vllm.v1.core.sched.async_scheduler", "AsyncScheduler",
                             type("AsyncScheduler", (Scheduler,), {}))]:
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**{attr: cls}))
    monkeypatch.delitem(sys.modules, "gitm.serve.live_scheduler", raising=False)
    path = tmp_path / "levers.json"
    monkeypatch.setenv("GITM_LIVE_LEVERS", str(path))
    from gitm.serve import live_scheduler

    s = live_scheduler.LiveAsyncScheduler()
    s.schedule()
    _ask(path, 1, {"max_num_seqs": 8})
    s.schedule(throttle_prefills=True)
    assert s.seen == [256, 8]

    monkeypatch.delenv("GITM_LIVE_LEVERS")
    plain = live_scheduler.LiveScheduler()
    assert plain._gitm_levers is None
    plain.schedule()
    assert plain.seen == [256]


def test_cli_sets_and_reverts(tmp_path, capsys):
    from gitm.serve.live_levers import main

    path = tmp_path / "levers.json"
    core = LiveLevers(_scheduler(), path)
    stop = threading.Event()
    t = threading.Thread(target=lambda: [core.poll() for _ in iter(stop.is_set, True)])
    t.start()
    try:
        assert main(["--file", str(path), "max_num_seqs=64"]) == 0
        assert json.loads(capsys.readouterr().out)["applied"]["max_num_seqs"] == 64
        assert main(["--file", str(path)]) == 0
        assert json.loads(capsys.readouterr().out)["applied"]["max_num_seqs"] == 256
    finally:
        stop.set()
        t.join()
