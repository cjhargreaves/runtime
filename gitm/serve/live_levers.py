"""Scheduler levers a running vLLM server can change without a restart (ENG-94).

vLLM reads ``max_num_seqs`` and ``max_num_batched_tokens`` once, when the
scheduler is built, and has no HTTP route that changes them. Since 0.31 the
scheduler keeps two separate copies, though: what the model runner was sized
for (``max_num_running_reqs``, ``scheduler_config.max_num_batched_tokens``),
and the admission cap and token budget it checks every step
(``max_num_active_reqs``, ``max_num_scheduled_tokens``). Lowering the second
pair while serving is safe, because the buffers and CUDA graphs stay sized for
the first. ``long_prefill_token_threshold`` is read from the config every step.

So a lever here may move anywhere at or below its launch value, never above.

The engine side is :class:`LiveLevers`, which
:mod:`gitm.serve.live_scheduler` calls before each scheduler step. GitM talks to
it through one JSON file (``GITM_LIVE_LEVERS``)::

    {"seq": 3, "expires": 4, "levers": {"max_num_seqs": 64}}

A lever left out of ``levers`` goes back to its launch value, so ``{}`` reverts
everything. Each engine core answers in ``<file>.dp<rank>.applied`` with the
same ``seq`` and the values now in force. A request is applied whole or not at
all. ``seq`` is the writer's ``time.time_ns()``; a request older than the engine
is left over from an earlier run and ignored. A request read after ``expires``
(also ``time.time_ns()``, optional) is not applied either: the writer has
stopped waiting for it. A request may carry ``fallback``, the levers the writer
last had confirmed. A core that refuses the request, or reads it expired, goes
to those instead.

The file is read before each scheduler step, and vLLM only steps while it has
requests. An idle engine sees a request when the next one arrives, which is why
:func:`request_levers` gives up at ``expires`` and supersedes the file.

The writer and the engine are assumed to be on one host, with the file on a
local disk: ``seq`` and ``expires`` compare wall clocks, and writers take turns
through a file lock.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

ENV = "GITM_LIVE_LEVERS"

#: The levers this path can move.
LIVE_LEVERS = ("max_num_seqs", "max_num_batched_tokens", "long_prefill_token_threshold")


def ack_path(path: str | Path, dp_rank: int = 0) -> Path:
    return Path(f"{path}.dp{dp_rank}.applied")


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    # Write then rename, so a reader never sees half a file.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


class LiveLevers:
    """Engine side: reads the control file and moves the scheduler's fields.

    Never raises into the scheduler. A bad request is refused and the refusal
    written to the ack file; serving carries on with the values it had.
    """

    def __init__(self, scheduler: Any, path: str | Path, *, dp_rank: int = 0,
                 logger: logging.Logger | None = None):
        self.scheduler = scheduler
        self.path = Path(path)
        self.ack = ack_path(path, dp_rank)
        self.log = logger or logging.getLogger(__name__)
        self._stat: tuple[int, int, int] | None = None
        self._seq: int | None = None
        self._started_ns = time.time_ns()
        cfg = scheduler.scheduler_config
        self.chunked_prefill = bool(cfg.enable_chunked_prefill)
        # With this set, vLLM will not split a multimodal item across steps, so
        # a budget below the largest item stalls that request.
        self.whole_mm_items = bool(getattr(cfg, "disable_chunked_mm_input", False))
        self.max_model_len = int(scheduler.max_model_len)
        # vLLM < 0.31 has no admission cap separate from the runner's slots.
        self.has_admission_cap = hasattr(scheduler, "max_num_active_reqs")
        self.num_spec_tokens = int(getattr(scheduler, "num_spec_tokens", 0) or 0)
        self.launch = self.current()

    def current(self) -> dict[str, int]:
        s = self.scheduler
        values = {
            "max_num_batched_tokens": int(s.max_num_scheduled_tokens),
            "long_prefill_token_threshold": int(
                s.scheduler_config.long_prefill_token_threshold),
        }
        if self.has_admission_cap:
            values["max_num_seqs"] = int(s.max_num_active_reqs)
        return values

    def _refusal(self, knob: str, value: Any, asked: Mapping[str, Any]) -> str | None:
        if knob not in LIVE_LEVERS:
            return "not a live lever"
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{value!r} is not an int"
        if knob == "max_num_seqs":
            if not self.has_admission_cap:
                return "this vLLM has no max_num_active_reqs (needs 0.31+)"
            if not 1 <= value <= self.launch[knob]:
                return f"must be 1..{self.launch[knob]} (launch value)"
        if knob in ("max_num_batched_tokens", "long_prefill_token_threshold"):
            if not self.chunked_prefill:
                return "needs chunked prefill, or a long prompt may never fit"
            if self.whole_mm_items:
                return "refused with disable_chunked_mm_input"
        if knob == "max_num_batched_tokens":
            # One token for every request the cap lets run, and room for one
            # spec-decode step (vLLM will not admit a request it can't pad).
            seqs = asked.get("max_num_seqs", self.launch.get("max_num_seqs", 1))
            seqs = seqs if isinstance(seqs, int) and not isinstance(seqs, bool) else 1
            floor = max(seqs, 1 + self.num_spec_tokens)
            if not floor <= value <= self.launch[knob]:
                return f"must be {floor}..{self.launch[knob]}"
        if knob == "long_prefill_token_threshold":
            if not 0 <= value <= self.max_model_len:
                return f"must be 0..{self.max_model_len} (max_model_len)"
        return None

    def _set(self, values: Mapping[str, int]) -> None:
        s = self.scheduler
        if "max_num_seqs" in values:
            s.max_num_active_reqs = values["max_num_seqs"]
        s.max_num_scheduled_tokens = values["max_num_batched_tokens"]
        s.scheduler_config.long_prefill_token_threshold = values[
            "long_prefill_token_threshold"]

    def poll(self) -> None:
        """Apply the control file if it changed since the last call."""
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return
        except OSError as e:
            self.log.warning("gitm live levers: cannot stat %s: %s", self.path, e)
            return
        key = (st.st_ino, st.st_mtime_ns, st.st_size)
        if key == self._stat:
            return
        try:
            raw = self.path.read_bytes()
        except OSError as e:  # try again next step
            self.log.warning("gitm live levers: cannot read %s: %s", self.path, e)
            return
        self._stat = key
        try:
            self._apply(json.loads(raw))  # bad UTF-8 lands here too
        except Exception as e:  # never take the engine down over the file
            self.log.warning("gitm live levers: ignored %s: %s", self.path, e)
            self._answer(None, error=str(e))

    def _apply(self, request: Any) -> None:
        seq = request.get("seq") if isinstance(request, dict) else None
        if (not isinstance(seq, int) or isinstance(seq, bool)
                or not isinstance(request.get("levers"), dict)):
            raise ValueError('expected {"seq": int, "levers": {...}}')
        expires = request.get("expires")
        if expires is not None and (isinstance(expires, bool)
                                    or not isinstance(expires, int)):
            raise ValueError('"expires" must be an int (time_ns)')
        fallback = request.get("fallback")
        if fallback is not None and not isinstance(fallback, dict):
            raise ValueError('"fallback" must be an object')
        if seq == self._seq:
            return
        if seq < self._started_ns:
            self.log.info("gitm live levers: seq %s predates this engine, ignored", seq)
            return
        if expires is not None and time.time_ns() > expires:
            # The writer gave up and has superseded the file, or is about to.
            self.log.info("gitm live levers: seq %s expired before this step, ignored", seq)
            self._answer(seq, error="expired", refused=self._fall_back(seq, fallback))
            return
        asked = request["levers"]
        refused = self._refused(asked)
        if refused:
            self.log.warning("gitm live levers: seq %s refused: %s", seq, refused)
            refused.update(self._fall_back(seq, fallback))
            self._answer(seq, error="refused", refused=refused)
            return
        start = time.monotonic()
        self._set({**self.launch, **asked})
        self._seq = seq
        took_ms = (time.monotonic() - start) * 1e3
        self.log.info("gitm live levers: seq %s applied %s in %.3f ms, no restart",
                      seq, self.current(), took_ms)
        self._answer(seq)

    def _refused(self, levers: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
        # A launch value is always safe to go to, even for a lever this engine
        # can't change live, so a caller can pass a core's whole answer.
        return {f"{prefix}{k}": r for k, v in levers.items()
                if not (type(v) is int and v == self.launch.get(k))
                and (r := self._refusal(k, v, levers))}

    def _fall_back(self, seq: int, fallback: Mapping[str, Any] | None) -> dict[str, str]:
        """Go to the writer's fallback; returns what was wrong with it, if anything."""
        # This core may still hold a request the writer gave up on, if the file
        # that superseded it was overwritten before this core read it.
        if fallback is None:
            return {}
        refused = self._refused(fallback, "fallback.")
        if refused:
            self.log.warning("gitm live levers: seq %s fallback refused: %s", seq, refused)
            return refused
        self._set({**self.launch, **fallback})
        self.log.info("gitm live levers: seq %s not applied, on fallback %s",
                      seq, self.current())
        return {}

    def _answer(self, seq: Any, *, error: str | None = None,
                refused: Mapping[str, str] | None = None) -> None:
        try:
            _write_json(self.ack, {
                "seq": seq, "applied": self.current(), "launch": self.launch,
                "error": error, "refused": dict(refused or {}), "at": time.time(),
            })
        except OSError as e:
            self.log.warning("gitm live levers: cannot write %s: %s", self.ack, e)


#: How long request_levers keeps reading acks after its request expired: a
#: core that read the file just before the expiry writes its ack just after.
ACK_GRACE_S = 0.5


@contextmanager
def _one_writer(path: Path, deadline: float) -> Iterator[None]:
    # Two requests in flight would overwrite each other's file, and the first
    # would time out on a healthy engine. Hold a lock until the answers are in.
    with open(f"{path}.lock", "a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"another live levers request on {path} "
                                       "is still waiting for its answers") from None
                time.sleep(0.01)
        yield


def request_levers(path: str | Path, levers: Mapping[str, int], *, dp_size: int = 1,
                   timeout_s: float = 10.0,
                   fallback: Mapping[str, int] | None = None) -> list[dict[str, Any]]:
    """GitM side: ask every engine core for ``levers`` and wait for the answers.

    ``{}`` reverts to the launch values. Raises ``ValueError`` when a core
    refused, and ``TimeoutError`` when a core has not answered in time: it may
    not be running, or be idle. The request expires at ``timeout_s``, so no
    core applies it later, and the file is rewritten with ``fallback`` (default
    ``{}``, the launch values) to bring back any core that did apply it. Pass
    the last acknowledged levers as ``fallback`` to keep them: the request then
    carries them too, and a core that refuses it or reads it expired goes to
    them, so a core left on an earlier timed-out request cannot stay there.
    ``fallback`` must be what every core last confirmed, nothing else. Without
    it a refused request changes nothing, on any core.
    Requests on the same file wait their turn.
    """
    if dp_size < 1:
        raise ValueError(f"dp_size must be at least 1, got {dp_size}")
    path = Path(path)
    # The request ahead may hold the lock for its full wait, grace and fallback.
    with _one_writer(path, time.monotonic() + 2 * (timeout_s + ACK_GRACE_S)):
        return _request(path, levers, dp_size, timeout_s, fallback)


def _request(path: Path, levers: Mapping[str, int], dp_size: int, timeout_s: float,
             fallback: Mapping[str, int] | None) -> list[dict[str, Any]]:
    acks = [ack_path(path, r) for r in range(dp_size)]
    seq = time.time_ns()
    expires = seq + int(timeout_s * 1e9)
    request: dict[str, Any] = {"seq": seq, "expires": expires, "levers": dict(levers)}
    if fallback is not None:
        request["fallback"] = dict(fallback)
    _write_json(path, request)
    deadline = expires + int(ACK_GRACE_S * 1e9)
    answers: dict[int, dict[str, Any]] = {}
    expired = False
    while True:
        for rank, ack in enumerate(acks):
            if rank in answers:
                continue
            try:
                got = json.loads(ack.read_text())
            except (FileNotFoundError, ValueError):
                continue
            if not isinstance(got, dict) or got.get("seq") != seq:
                continue
            if got.get("error") == "expired":
                expired = True  # that core read it too late; others may have applied
            else:
                answers[rank] = got
        if len(answers) == dp_size or expired or time.time_ns() > deadline:
            break
        time.sleep(0.01)
    if len(answers) < dp_size:
        # Supersede the request on disk: a core that applied it goes back to
        # fallback, one that never saw it never will. No expiry on this write;
        # restoring a known state late is fine.
        fallback = dict(fallback or {})
        _write_json(path, {"seq": time.time_ns(), "levers": fallback})
        missing = sorted(set(range(dp_size)) - set(answers))
        raise TimeoutError(f"no answer from dp ranks {missing} in {timeout_s}s "
                           f"(engine down, or idle); file reset to {fallback}")
    refused = {r: a for r, a in answers.items() if a.get("error")}
    if refused:
        raise ValueError(f"live levers refused: {refused}")
    return [answers[r] for r in range(dp_size)]


def main(argv: list[str] | None = None) -> int:
    """``python -m gitm.serve.live_levers [knob=value ...]``; no knobs reverts."""
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("levers", nargs="*", metavar="knob=value")
    ap.add_argument("--file", default=os.environ.get(ENV), help=f"default ${ENV}")
    ap.add_argument("--dp-size", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=10.0,
                    help="seconds to wait; a request not applied by then is void")
    args = ap.parse_args(argv)
    if not args.file:
        ap.error(f"no control file: pass --file or set {ENV}")
    if args.dp_size < 1:
        ap.error("--dp-size must be at least 1")
    levers = {}
    for a in args.levers:
        knob, eq, value = a.partition("=")
        if not eq or not value.lstrip("-").isdigit():
            ap.error(f"expected knob=int, got {a!r}")
        levers[knob] = int(value)
    for answer in request_levers(args.file, levers, dp_size=args.dp_size,
                                 timeout_s=args.timeout):
        print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
