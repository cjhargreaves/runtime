"""A fixed-size ring of request shapes, and what it costs to record one (ENG-189).

The traffic monitor keeps a rolling buffer of request *shapes* (prompt and output lengths, arrival
time, a hash of the prompt's leading block), never prompts or traces, and saves the slice around
an event so offline can replay it. This is the buffer, and a benchmark of what recording one
request costs. It does not hook a serving engine: where the hook sits is still open (ENG-189), and
vLLM's ``/metrics`` has no per-request data, so the numbers below are the cost of the *data path*
on the request thread, not of the hook itself.

Memory is fixed at construction: 24 bytes per slot (an 8-byte arrival time, two 4-byte lengths, an
8-byte prefix hash) in preallocated arrays, so the ring never grows. ``record()`` is not
allocation-free: it still makes a few small Python integers per call (the slot index, the running
count), which is part of the cost the benchmark measures.

``snapshot()`` holds the lock only for the array copy (about 2 ms for an hour at 60 requests per
second here), but building the rows afterwards is Python work in the same process: a thread that
records meanwhile can wait out the interpreter's switch interval (5 ms by default). The benchmark
prints that worst case. Taking snapshots from a separate process, or at event time only, avoids it.

The ring forgets the oldest request when it is full. ``slice()`` refuses a window that overlaps the
arrival times of the requests it has dropped, because the requests that fell off would read as silence
and a rate computed from the slice would come out too low (``allow_partial=True`` clips instead).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import threading
import time
from array import array

from gitm.traffic.schema import CanonicalRequest, DropReason, Trace, TraceMeta

__all__ = ["RequestRing", "RingOverrun", "prefix_hash", "BYTES_PER_SLOT", "BLOCK_TOKENS", "main"]

BYTES_PER_SLOT = 8 + 4 + 4 + 8
#: Tokens one prefix hash stands for (the first block of the prompt).
BLOCK_TOKENS = 512
_U32 = (1 << 32) - 1
_U64 = (1 << 64) - 1
#: Block ids of a replayed slice: a shared first block keeps its hash with the top bit cleared,
#: and the unknown rest of the prompt gets private ids at or above this, so the two never meet.
_PRIVATE_BASE = 1 << 63


class RingOverrun(ValueError):
    """The requested window starts before the oldest request the ring still holds."""


def prefix_hash(token_ids: list[int], block_tokens: int = BLOCK_TOKENS) -> int:
    """A 64-bit hash of the first ``block_tokens`` tokens: requests that share a leading block
    share the hash. Only the first block is read, so the cost does not grow with prompt length."""
    head = array("I", token_ids[:block_tokens])
    return int.from_bytes(hashlib.blake2b(head.tobytes(), digest_size=8).digest(), "little")


class RequestRing:
    """Preallocated ring of the most recent ``capacity`` requests, safe to record from many threads."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._arrival = array("d", bytes(8 * capacity))
        self._inp = array("I", bytes(4 * capacity))
        self._out = array("I", bytes(4 * capacity))
        self._pfx = array("Q", bytes(8 * capacity))
        self._next = 0  # total ever recorded; slot is _next % capacity
        # The earliest and latest arrival among requests pushed out of the ring, so a window can
        # be checked against what was actually lost. Arrivals need not be recorded in time order
        # (threads race, a request is logged when it finishes), so the oldest arrival still held
        # says nothing reliable about what fell off.
        self._lost_lo = math.inf
        self._lost_hi = -math.inf
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return min(self._next, self.capacity)

    @property
    def nbytes(self) -> int:
        return self.capacity * BYTES_PER_SLOT

    @property
    def overwritten(self) -> int:
        """How many requests have been pushed out by newer ones."""
        return max(0, self._next - self.capacity)

    def record(self, arrival_s: float, input_tokens: int, output_tokens: int = 0,
               prefix: int = 0) -> None:
        """Record one request. Raises ``ValueError`` for a value the slot cannot hold, before
        anything is written, so a bad call never leaves a half-written slot behind."""
        if not math.isfinite(arrival_s):
            raise ValueError(f"arrival_s must be finite, got {arrival_s}")
        if not (0 <= input_tokens <= _U32 and 0 <= output_tokens <= _U32):
            raise ValueError(f"token counts must fit 0..{_U32}: {input_tokens}, {output_tokens}")
        if not 0 <= prefix <= _U64:
            raise ValueError(f"prefix hash must fit 64 bits, got {prefix}")
        with self._lock:
            i = self._next % self.capacity
            if self._next >= self.capacity:  # this write pushes the slot's old request out
                old = self._arrival[i]
                if old < self._lost_lo:
                    self._lost_lo = old
                if old > self._lost_hi:
                    self._lost_hi = old
            self._arrival[i] = arrival_s
            self._inp[i] = input_tokens
            self._out[i] = output_tokens
            self._pfx[i] = prefix
            self._next += 1

    def _copy(self) -> tuple[array, array, array, array, int, int, float, float]:
        """Copy the packed arrays, position and lost range under the lock; nothing else happens
        there."""
        with self._lock:
            return (self._arrival[:], self._inp[:], self._out[:], self._pfx[:],
                    self._next, self.capacity, self._lost_lo, self._lost_hi)

    def snapshot(self) -> list[tuple[float, int, int, int]]:
        """The retained requests, oldest first, as ``(arrival_s, input, output, prefix_hash)``.

        Recording is paused only while four arrays are copied (a memcpy); the Python rows are
        built afterwards, outside the lock.
        """
        return self._rows(*self._copy()[:6])

    @staticmethod
    def _rows(arr, inp, out, pfx, nxt, cap) -> list[tuple[float, int, int, int]]:
        n = min(nxt, cap)
        start = nxt % cap if nxt > cap else 0  # the oldest retained slot
        order = [*range(start, n), *range(0, start)] if start else range(n)
        rows = [(arr[i], inp[i], out[i], pfx[i]) for i in order]
        rows.sort(key=lambda r: r[0])
        return rows

    def slice(self, start_s: float, end_s: float, *, allow_partial: bool = False) -> Trace:
        """The requests that arrived in ``[start_s, end_s)`` as a canonical trace, re-based to 0.

        Raises :class:`RingOverrun` when the window overlaps the arrival times of requests the
        ring has overwritten: the slice would be missing requests that did arrive.
        ``allow_partial=True`` clips the window to start after the newest lost arrival instead,
        and the returned span and notes say so; a profile built from it is then a profile of the
        shorter window.

        A request recorded with no output length (0) has ``output_tokens=None``. Its prefix
        chain is ``ceil(input / BLOCK_TOKENS)`` blocks: the first is the recorded hash, so
        requests that shared it still share it on replay, and the rest were never recorded, so
        each gets an id of its own. ``prefix_block_tokens`` is set, so ``write_timed_trace``
        accepts the slice.

        A request recorded with no input length (0) has nothing to prefill and cannot be
        replayed, and the trace schema never defaults an input length: it is dropped, counted
        under ``zero_input_tokens`` in the trace's ``drops``, and a note says how many. It did
        arrive, so the slice's request rate is that many requests low.
        """
        if end_s <= start_s:
            raise ValueError("end_s must be after start_s")
        arr, inp, out, pfx, nxt, cap, lost_lo, lost_hi = self._copy()  # one consistent copy
        rows = self._rows(arr, inp, out, pfx, nxt, cap)
        lost = max(0, nxt - cap)
        notes = ["recorded request shapes only; prompts were never stored"]
        # A lost request fell in the window if the window overlaps the span of lost arrivals.
        # That is conservative (the span can have gaps) but it never calls an incomplete window
        # complete, which the oldest retained arrival could when arrivals are recorded out of order.
        if lost and lost_lo < end_s and lost_hi >= start_s:
            if not allow_partial:
                raise RingOverrun(
                    f"{lost} requests were overwritten, with arrivals between {lost_lo:.3f}s and "
                    f"{lost_hi:.3f}s; the window {start_s:.3f}s-{end_s:.3f}s overlaps them")
            clipped = math.nextafter(lost_hi, math.inf)
            notes.append(f"partial: window clipped from {start_s:.3f}s to {clipped:.3f}s "
                         f"because {lost} older requests were overwritten")
            start_s = clipped
            if end_s <= start_s:
                raise RingOverrun("the whole window is older than the newest request lost")
        rows = [r for r in rows if start_s <= r[0] < end_s]
        usable = [r for r in rows if r[1] >= 1]
        skipped = len(rows) - len(usable)
        if skipped:
            notes.append(f"{skipped} request(s) with no recorded input length were skipped: "
                         f"they arrived in the window but cannot be replayed, so the request "
                         f"rate of this slice is low by that many")
        shared = any(p for _, _, _, p in usable)
        private = _PRIVATE_BASE
        reqs = []
        for a, i, o, p in usable:
            if not shared:  # no hashes recorded: no prefix identity to carry
                reqs.append(CanonicalRequest(
                    arrival_s=round(a - start_s, 6), input_tokens=i, output_tokens=o or None))
                continue
            n_blocks = -(-i // BLOCK_TOKENS)
            if p:
                first = [p & (_PRIVATE_BASE - 1)]
            else:
                first = [private]
                private += 1
            rest = list(range(private, private + n_blocks - 1))
            private += n_blocks - 1
            reqs.append(CanonicalRequest(
                arrival_s=round(a - start_s, 6), input_tokens=i, output_tokens=o or None,
                prefix_blocks=tuple(first + rest)))
        meta = TraceMeta(
            source="traffic-monitor", path=f"ring:{start_s:.0f}-{end_s:.0f}s",
            sha256=hashlib.sha256(repr(rows).encode()).hexdigest(),
            rows_read=len(rows), rows_emitted=len(reqs), span_s=end_s - start_s,
            drops={DropReason.ZERO_INPUT_TOKENS.value: skipped} if skipped else {},
            has_prefix_identity=shared, prefix_block_tokens=BLOCK_TOKENS if shared else None,
            notes=notes)
        return Trace(meta=meta, requests=reqs)


def _per_call_ns(fn, n: int) -> float:
    fn()  # warm
    t0 = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - t0) / n


def _contended_ns(ring: RequestRing, threads: int, n: int) -> float:
    """Mean ns per record when ``threads`` threads record at once."""
    barrier = threading.Barrier(threads)
    totals = [0.0] * threads

    def work(k: int) -> None:
        barrier.wait()
        t0 = time.perf_counter_ns()
        for j in range(n):
            ring.record(j * 1e-3, 512, 128, 7)
        totals[k] = (time.perf_counter_ns() - t0) / n

    ts = [threading.Thread(target=work, args=(k,)) for k in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return sum(totals) / threads


def _snapshot_costs(capacity: int, n: int) -> tuple[float, float, float]:
    """For a full ring: ms to copy under the lock, ms for a whole snapshot(), and the slowest
    single record() in ns while another thread snapshots in a loop."""
    ring = RequestRing(capacity)
    for k in range(capacity):
        ring.record(k * 1e-3, 512, 128, 7)
    t0 = time.perf_counter_ns()
    ring._copy()
    copy_ms = (time.perf_counter_ns() - t0) / 1e6
    t0 = time.perf_counter_ns()
    ring.snapshot()
    full_ms = (time.perf_counter_ns() - t0) / 1e6
    stop = threading.Event()

    def snap() -> None:
        while not stop.is_set():
            ring.snapshot()

    th = threading.Thread(target=snap)
    th.start()
    worst = 0
    try:
        for j in range(n):
            t0 = time.perf_counter_ns()
            ring.record(j * 1e-3, 512, 128, 7)
            worst = max(worst, time.perf_counter_ns() - t0)
    finally:
        stop.set()
        th.join()
    return copy_ms, full_ms, float(worst)


MIN_N = 16


def main(argv: list[str] | None = None) -> int:
    """Print what recording one request costs, and what a ring of a given size occupies."""
    ap = argparse.ArgumentParser(prog="python -m gitm.traffic.ring")
    ap.add_argument("--n", type=int, default=200_000, help="calls per measurement")
    a = ap.parse_args(argv)
    if a.n < MIN_N:  # the 16-thread and hash measurements divide it down
        ap.error(f"--n must be at least {MIN_N}")
    ring = RequestRing(1 << 20)
    rec = _per_call_ns(lambda: ring.record(1.0, 512, 128, 7), a.n)
    print(f"record(): {rec:,.0f} ns per request, single thread (lock taken, {BYTES_PER_SLOT} B/slot)")
    for threads in (4, 16):
        print(f"record(): {_contended_ns(ring, threads, a.n // threads):,.0f} ns per request "
              f"with {threads} threads recording at once")
    for toks in (512, 4096, 32768):
        ids = list(range(1000, 1000 + toks))
        print(f"prefix_hash(): {_per_call_ns(lambda ids=ids: prefix_hash(ids), a.n // 10):,.0f} ns "
              f"for a {toks}-token prompt (first 512 tokens hashed)")
    cap = 216_000  # one hour at 60 requests per second
    copy_ms, full_ms, worst_ns = _snapshot_costs(cap, max(a.n // 10, MIN_N))
    print(f"snapshot() of {cap:,} requests: {copy_ms:,.1f} ms holding the lock, {full_ms:,.0f} ms "
          f"in all; slowest record() meanwhile {worst_ns / 1e3:,.0f} us")
    print("\nring memory (24 B per request):")
    print(f"{'rate':>8} {'window':>8} {'requests':>10} {'memory':>10}")
    for rps in (10, 60, 500):
        for label, secs in (("10 min", 600), ("1 hour", 3600)):
            n = rps * secs
            print(f"{rps:>6}/s {label:>8} {n:>10,} {n * BYTES_PER_SLOT / 1e6:>8.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
