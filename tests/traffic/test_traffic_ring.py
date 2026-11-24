"""The request-shape ring (gitm.traffic.ring, ENG-189)."""

from __future__ import annotations

import threading

import pytest

from gitm.traffic import read_timed_trace, write_timed_trace
from gitm.traffic.ring import BYTES_PER_SLOT, RequestRing, RingOverrun, main, prefix_hash
from gitm.traffic.shift import TrafficProfile


def test_it_keeps_the_most_recent_capacity_requests_oldest_first():
    ring = RequestRing(4)
    for i in range(10):
        ring.record(float(i), 100 + i, 10 + i, i)
    assert len(ring) == 4
    assert [r[0] for r in ring.snapshot()] == [6.0, 7.0, 8.0, 9.0]
    assert ring.snapshot()[0] == (6.0, 106, 16, 6)


def test_memory_is_fixed_at_construction():
    assert RequestRing(1000).nbytes == 1000 * BYTES_PER_SLOT == 24_000


def test_a_slice_is_a_canonical_trace_rebased_to_the_window():
    ring = RequestRing(100)
    for i in range(20):
        ring.record(10.0 + i, 200, 50, 7)
    t = ring.slice(15.0, 25.0)
    assert len(t) == 10 and t.requests[0].arrival_s == 0.0
    assert t.meta.span_s == 10.0 and t.meta.source == "traffic-monitor"
    assert t.requests[0].prefix_blocks == (7,) and t.meta.has_prefix_identity
    with pytest.raises(ValueError):
        ring.slice(5.0, 5.0)


def test_a_request_with_no_recorded_output_has_no_output_length():
    ring = RequestRing(10)
    ring.record(0.0, 300)
    assert ring.slice(0.0, 1.0).requests[0].output_tokens is None


def test_a_request_with_no_input_length_is_skipped_and_counted_not_made_up():
    ring = RequestRing(10)
    ring.record(0.0, 300, 20, 5)
    ring.record(1.0, 0, 20, 0)  # nothing to prefill: cannot be replayed
    ring.record(2.0, 400, 20, 5)
    t = ring.slice(0.0, 3.0)
    assert [r.input_tokens for r in t.requests] == [300, 400]
    assert t.meta.rows_read == 3 and t.meta.rows_emitted == 2
    assert t.meta.drops == {"zero_input_tokens": 1} and t.meta.dropped == 1
    assert any("1 request(s) with no recorded input length were skipped" in n for n in t.meta.notes)


def test_a_skipped_request_does_not_give_the_slice_a_prefix_identity():
    ring = RequestRing(10)
    ring.record(0.0, 300, 20, 0)
    ring.record(1.0, 0, 20, 9)  # the only recorded hash is on a request that is skipped
    t = ring.slice(0.0, 2.0)
    assert len(t) == 1 and not t.meta.has_prefix_identity and t.meta.prefix_block_tokens is None


def test_a_slice_with_no_skipped_requests_reports_no_drops():
    ring = RequestRing(10)
    ring.record(0.0, 300, 20, 0)
    t = ring.slice(0.0, 1.0)
    assert t.meta.drops == {} and t.meta.rows_read == t.meta.rows_emitted == 1


def test_a_slice_feeds_the_traffic_shift_profile():
    ring = RequestRing(5000)
    for i in range(1000):
        ring.record(i * 0.1, 500 + i % 50, 100 + i % 20, 0)
    p = TrafficProfile.from_trace(ring.slice(0.0, 100.0))
    assert p.requests == 1000 and p.span_s == 100.0


def test_concurrent_recording_loses_nothing():
    ring = RequestRing(100_000)

    def work():
        for j in range(5000):
            ring.record(float(j), 10, 10, 1)

    ts = [threading.Thread(target=work) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(ring) == 40_000


def test_prefix_hash_depends_only_on_the_leading_block():
    a = list(range(1000, 1600))
    assert prefix_hash(a) == prefix_hash(a[:512] + [5, 6, 7])  # same first 512, different tail
    assert prefix_hash(a) != prefix_hash([1] + a[1:])  # differs inside the first block


def test_bad_capacity_is_refused_and_the_benchmark_runs(capsys):
    with pytest.raises(ValueError):
        RequestRing(0)
    assert main(["--n", "2000"]) == 0
    out = capsys.readouterr().out
    assert "record():" in out and "prefix_hash():" in out and "ring memory" in out
    assert "snapshot()" in out and "holding the lock" in out


@pytest.mark.parametrize("n", ["1", "0", "15", "-4"])
def test_a_benchmark_size_too_small_to_divide_is_refused(n, capsys):
    with pytest.raises(SystemExit):
        main(["--n", n])
    assert "--n must be at least" in capsys.readouterr().err


def test_main_runs_at_the_smallest_allowed_size(capsys):
    assert main(["--n", "16"]) == 0


def test_a_slice_with_hashes_and_outputs_writes_as_a_replay(tmp_path):
    """The writer needs the block size, and enough blocks for every prompt's length."""
    ring = RequestRing(100)
    for i in range(30):
        ring.record(float(i), 100 if i % 3 == 0 else 1300 + i, 50, 7 + i % 2)
    t = ring.slice(0.0, 30.0)
    assert t.meta.prefix_block_tokens == 512 and t.meta.has_prefix_identity
    plan = write_timed_trace(t, tmp_path / "ring.jsonl")
    back = read_timed_trace(tmp_path / "ring.jsonl")
    assert plan.requests == len(back) == 30
    # long prompts have more than the one recorded block; the shared first block is kept
    assert len(t.requests[1].prefix_blocks) == 3 and len(t.requests[0].prefix_blocks) == 1
    assert t.requests[1].prefix_blocks[0] == t.requests[5].prefix_blocks[0] == 8
    # the unrecorded tail is private: no two requests share it
    tails = [b for r in t.requests for b in r.prefix_blocks[1:]]
    assert len(tails) == len(set(tails))


def test_a_slice_with_no_recorded_hashes_still_writes_as_a_replay(tmp_path):
    ring = RequestRing(10)
    for i in range(5):
        ring.record(float(i), 700, 20, 0)
    t = ring.slice(0.0, 5.0)
    assert not t.meta.has_prefix_identity and all(not r.prefix_blocks for r in t.requests)
    write_timed_trace(t, tmp_path / "r.jsonl")


def test_a_window_the_ring_has_overwritten_is_refused_not_read_as_a_quiet_one():
    ring = RequestRing(1000)
    for i in range(2000):  # 10 requests per second for 200 s; only the last 100 s are held
        ring.record(i * 0.1, 500, 100, 0)
    with pytest.raises(RingOverrun, match="overwritten"):
        ring.slice(0.0, 200.0)
    assert ring.overwritten == 1000
    # a window the ring fully holds is fine, and reads the true rate
    p = TrafficProfile.from_trace(ring.slice(150.0, 200.0))
    assert abs(p.requests / p.span_s - 10.0) < 0.5


def test_allow_partial_clips_the_window_and_says_so():
    ring = RequestRing(1000)
    for i in range(2000):
        ring.record(i * 0.1, 500, 100, 0)
    t = ring.slice(0.0, 200.0, allow_partial=True)
    assert abs(t.meta.span_s - 100.0) < 0.2  # only what is held
    assert abs(len(t) / t.meta.span_s - 10.0) < 0.5
    assert any(n.startswith("partial:") for n in t.meta.notes)
    with pytest.raises(RingOverrun):
        ring.slice(0.0, 50.0, allow_partial=True)  # entirely older than what is held


def test_arrivals_recorded_out_of_order_do_not_hide_a_lost_request():
    """The oldest arrival still held is not the oldest lost: a late-logged early arrival (threads
    race, a request is recorded when it finishes) can sit in the ring while a later one fell off."""
    ring = RequestRing(3)
    for a in (10.0, 11.0, 12.0):
        ring.record(a, 500, 100, 0)
    ring.record(5.0, 500, 100, 0)  # pushes the request that arrived at 10 s out
    assert min(r[0] for r in ring.snapshot()) == 5.0  # the oldest held is earlier than the loss
    with pytest.raises(RingOverrun):
        ring.slice(8.0, 13.0)  # 10 s is inside this window and gone
    assert len(ring.slice(0.0, 9.0)) == 1  # the window before the loss is complete: only 5 s
    assert len(ring.slice(10.5, 13.0)) == 2  # and the one after it
    t = ring.slice(8.0, 13.0, allow_partial=True)
    assert [round(r.arrival_s, 3) for r in t.requests] == [1.0, 2.0]  # 11 s and 12 s, after the loss
    assert t.meta.span_s == pytest.approx(13.0 - 10.0, abs=1e-6)  # the window now starts at 10 s
    assert any(n.startswith("partial:") for n in t.meta.notes)


def test_a_loss_after_the_window_does_not_make_it_incomplete():
    ring = RequestRing(100)
    for i in range(150):
        ring.record(float(i), 500, 100, 0)  # arrivals 0..49 were pushed out
    ring.slice(60.0, 90.0)  # no error: nothing lost arrived there
    with pytest.raises(RingOverrun):
        ring.slice(40.0, 60.0)


def test_a_ring_that_has_not_wrapped_has_lost_nothing():
    ring = RequestRing(100)
    for i in range(10):
        ring.record(100.0 + i, 500, 100, 0)
    assert ring.overwritten == 0
    assert len(ring.slice(0.0, 200.0)) == 10  # a window starting before the first request is fine


def test_snapshot_does_not_hold_the_lock_while_building_rows():
    ring = RequestRing(50_000)
    for i in range(50_000):
        ring.record(i * 1e-3, 512, 128, 7)
    held = []
    real = ring._lock

    class Spy:
        def __enter__(self):
            self.t = __import__("time").perf_counter()
            return real.__enter__()

        def __exit__(self, *a):
            held.append(__import__("time").perf_counter() - self.t)
            return real.__exit__(*a)

    ring._lock = Spy()
    t0 = __import__("time").perf_counter()
    ring.snapshot()
    total = __import__("time").perf_counter() - t0
    assert held and max(held) < total / 3, (max(held), total)


@pytest.mark.parametrize("args", [
    (float("nan"), 1, 1, 0), (float("inf"), 1, 1, 0), (1.0, -1, 1, 0), (1.0, 1, -1, 0),
    (1.0, 2**32, 1, 0), (1.0, 1, 2**32, 0), (1.0, 1, 1, -1), (1.0, 1, 1, 2**64),
])
def test_a_value_the_slot_cannot_hold_is_refused_before_anything_is_written(args):
    ring = RequestRing(2)
    ring.record(1.0, 10, 5, 3)
    ring.record(2.0, 20, 6, 4)
    before = ring.snapshot()
    with pytest.raises(ValueError):
        ring.record(*args)
    assert ring.snapshot() == before and ring.overwritten == 0  # nothing changed, nothing lost
