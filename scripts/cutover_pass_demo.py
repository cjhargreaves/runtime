#!/usr/bin/env python3
"""End-to-end cutover pass harness (promote + rollback → run record).

Default mode spins two stub upstreams + the real cutover proxy, writes an
ENG-81 healthy window stub, and runs promote/rollback while holding a real
request across each swap. Use ``--stable-url`` / ``--canary-url`` to point at
live serving endpoints with ``/health`` and OpenAI-compatible completions.
Provide ``--health-window`` from ``gitm-node-health summarize`` in live mode.

AF_UNIX admin sockets must be short (macOS limit); this script puts them under
``$TMPDIR``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _stub_pair():
    release = {"stable": threading.Event(), "canary": threading.Event()}
    started = {"stable": threading.Event(), "canary": threading.Event()}
    release["stable"].set()
    release["canary"].set()

    class Handler(BaseHTTPRequestHandler):
        role = "stable"

        def log_message(self, *_a):  # noqa: N802
            return

        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("content-length", 0))
            self.rfile.read(n)
            started[self.role].set()
            release[self.role].wait(timeout=30)
            body = json.dumps({
                "id": "stub", "object": "text_completion",
                "choices": [{"text": self.role, "index": 0, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Stable(Handler):
        role = "stable"

    class Canary(Handler):
        role = "canary"

    s = ThreadingHTTPServer(("127.0.0.1", 0), Stable)
    c = ThreadingHTTPServer(("127.0.0.1", 0), Canary)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    threading.Thread(target=c.serve_forever, daemon=True).start()
    return (
        f"http://127.0.0.1:{s.server_address[1]}",
        f"http://127.0.0.1:{c.server_address[1]}",
        (s, c),
        release,
        started,
    )


def _completion_request(proxy: str, **payload) -> urllib.request.Request:
    return urllib.request.Request(
        proxy.rstrip("/") + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )


def _post_completion(proxy: str, *, timeout: float = 60.0) -> dict:
    req = _completion_request(proxy, prompt="hi", max_tokens=1)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _hold_then_swap(
    *,
    proxy: str,
    release: dict[str, threading.Event],
    started: dict[str, threading.Event],
    hold_role: str,
    expected_hold_text: str,
    expected_new_text: str,
    swap_fn,
) -> dict:
    """Hold one request on ``hold_role`` across the drain, then check routing."""
    release[hold_role].clear()
    started[hold_role].clear()
    held: dict[str, object] = {}
    swapped: dict[str, object] = {}

    def run_held():
        try:
            held["body"] = _post_completion(proxy, timeout=60.0)
        except Exception as exc:  # noqa: BLE001 — surfaced below
            held["error"] = exc

    def run_swap():
        try:
            swapped["result"] = swap_fn()
        except Exception as exc:  # noqa: BLE001
            swapped["error"] = exc

    t_held = threading.Thread(target=run_held, daemon=True)
    t_held.start()
    if not started[hold_role].wait(timeout=10):
        release[hold_role].set()
        raise RuntimeError(f"held request never reached {hold_role}")

    t_swap = threading.Thread(target=run_swap, daemon=True)
    t_swap.start()
    # Give the admin swap time to flip upstream and block on drain.
    time.sleep(0.3)
    release[hold_role].set()
    t_swap.join(timeout=60)
    t_held.join(timeout=30)
    if t_swap.is_alive():
        raise RuntimeError("swap did not finish after releasing held request")
    if "error" in swapped:
        raise RuntimeError(f"swap failed: {swapped['error']}")
    if t_held.is_alive():
        raise RuntimeError("held request did not finish after swap")
    if "error" in held:
        raise RuntimeError(f"held request failed: {held['error']}")
    text = held["body"]["choices"][0]["text"]  # type: ignore[index]
    if text != expected_hold_text:
        raise RuntimeError(
            f"held request finished on {text!r}, expected {expected_hold_text!r}"
        )
    fresh = _post_completion(proxy, timeout=10.0)
    new_text = fresh["choices"][0]["text"]
    if new_text != expected_new_text:
        raise RuntimeError(
            f"post-swap request hit {new_text!r}, expected {expected_new_text!r}"
        )
    return swapped["result"]  # type: ignore[return-value]


def _live_swap_check(*, proxy: str, admin_socket: Path, destination_url: str, swap_fn) -> dict:
    """Verify a completion stays in flight across the flip and finishes cleanly."""
    from gitm.cutover.switch import admin_call

    previous = admin_call(admin_socket, "GET", "/admin/state", timeout=5)["upstream"]
    destination = destination_url.rstrip("/")
    if previous == destination:
        raise RuntimeError(f"live swap needs a different upstream from {previous}")

    request = _completion_request(
        proxy, prompt="Write a detailed description of a forest.",
        stream=True, max_tokens=256, ignore_eos=True,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        with urllib.request.urlopen(request, timeout=120.0) as response:
            swap = None
            done = False
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line.removeprefix(b"data:").strip()
                if data == b"[DONE]":
                    done = True
                    continue
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(f"streaming completion failed: {chunk['error']}")
                if swap is not None or not any(c.get("text") for c in chunk.get("choices", [])):
                    continue

                swap = pool.submit(swap_fn)
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline:
                    state = admin_call(admin_socket, "GET", "/admin/state", timeout=5)
                    if state["upstream"] == destination and state["inflight"].get(previous, 0):
                        break
                    if swap.done():
                        swap.result()  # Surface a switch error before reporting missing overlap.
                        raise RuntimeError("streaming request did not overlap the upstream swap")
                    time.sleep(0.01)
                else:
                    raise RuntimeError("timed out waiting for the swap with a request in flight")

            if swap is None or not done:
                raise RuntimeError("streaming completion ended without text or [DONE]")
        result = swap.result()

    try:
        body = _post_completion(proxy, timeout=120.0)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"post-swap completion failed: {exc}") from exc
    if "choices" not in body:
        raise RuntimeError(f"post-swap completion missing choices: {body!r}")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stable-url", default=None, help="Live stable serving endpoint base URL")
    ap.add_argument("--canary-url", default=None, help="Live canary serving endpoint base URL")
    ap.add_argument("--health-window", type=Path, default=None,
                    help="ENG-81 node_health_window.json (required for live mode)")
    ap.add_argument("--out", type=Path, default=Path("cutover_run_record.json"))
    ap.add_argument("--proxy-port", type=int, default=0)
    ap.add_argument("--drain-timeout", type=float, default=30.0)
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)

    from gitm.cutover.switch import promote, rollback, write_healthy_window_stub

    servers = ()
    release = started = None
    if a.stable_url and a.canary_url:
        if a.health_window is None:
            ap.error("live mode requires --health-window")
        stable, canary = a.stable_url, a.canary_url
        mode = "live"
    elif a.stable_url or a.canary_url:
        print("cutover pass: pass both --stable-url and --canary-url", file=sys.stderr)
        return 2
    else:
        stable, canary, servers, release, started = _stub_pair()
        mode = "stub"

    work = Path(tempfile.mkdtemp(prefix="gitm-cutover-"))
    sock = Path(tempfile.gettempdir()) / f"gitm-co-{os.getpid()}.sock"
    if sock.exists():
        sock.unlink()
    health = a.health_window or write_healthy_window_stub(work / "node_health_window.json")

    port = a.proxy_port
    if port <= 0:
        probe = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        port = probe.server_address[1]
        probe.server_close()

    proxy_url = f"http://127.0.0.1:{port}"
    proxy_cmd = [
        sys.executable, "-m", "gitm.cutover", "proxy",
        "--host", "127.0.0.1", "--port", str(port),
        "--upstream", stable, "--admin-socket", str(sock),
    ]
    proc = subprocess.Popen(proxy_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.time() + 15
        while time.time() < deadline and not sock.exists():
            if proc.poll() is not None:
                err = (proc.stderr.read() or b"").decode()
                print(f"cutover pass: proxy exited early:\n{err}", file=sys.stderr)
                return 1
            time.sleep(0.05)
        if not sock.exists():
            print("cutover pass: admin socket did not appear", file=sys.stderr)
            return 1

        run_id = a.run_id or f"cutover-pass-{mode}"
        common = dict(
            admin_socket=sock,
            node_health_window=health,
            run_record_path=a.out,
            drain_timeout_s=a.drain_timeout,
            run_id=run_id,
        )

        if mode == "stub":
            assert release is not None and started is not None
            promote_result = _hold_then_swap(
                proxy=proxy_url,
                release=release,
                started=started,
                hold_role="stable",
                expected_hold_text="stable",
                expected_new_text="canary",
                swap_fn=lambda: promote(
                    canary_url=canary,
                    cause="demo promote",
                    baseline_config={"url": stable},
                    candidate_config={"url": canary},
                    **common,
                ),
            )
            rollback_result = _hold_then_swap(
                proxy=proxy_url,
                release=release,
                started=started,
                hold_role="canary",
                expected_hold_text="canary",
                expected_new_text="stable",
                swap_fn=lambda: rollback(
                    stable_url=stable,
                    reason="failed_verdict:demo",
                    cause="failed_verdict",
                    **common,
                ),
            )
        else:
            promote_result = _live_swap_check(
                proxy=proxy_url,
                admin_socket=sock,
                destination_url=canary,
                swap_fn=lambda: promote(
                    canary_url=canary,
                    cause="demo promote",
                    baseline_config={"url": stable},
                    candidate_config={"url": canary},
                    **common,
                ),
            )
            rollback_result = _live_swap_check(
                proxy=proxy_url,
                admin_socket=sock,
                destination_url=stable,
                swap_fn=lambda: rollback(
                    stable_url=stable,
                    reason="failed_verdict:demo",
                    cause="failed_verdict",
                    **common,
                ),
            )

        record = rollback_result["record"]
        summary = {
            "mode": mode,
            "proxy": proxy_url,
            "stable": stable,
            "canary": canary,
            "health_window": str(health),
            "out": str(a.out),
            "promote_drained": promote_result["swap"]["drained"],
            "rollback_drained": rollback_result["swap"]["drained"],
            "state": record["state"],
            "events": [
                {"state": e["state"], "drained": e["drained"],
                 "node_healthy_for_window": e["node_healthy_for_window"]}
                for e in record["cutover_events"]
            ],
            "held_request_drain": True,
        }
        print(json.dumps(summary, indent=2))
        assert summary["promote_drained"] and summary["rollback_drained"]
        assert summary["state"] == "rolled_back"
        assert [e["state"] for e in summary["events"]] == ["promoted", "rolled_back"]
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if sock.exists():
            sock.unlink()
        for s in servers:
            s.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
