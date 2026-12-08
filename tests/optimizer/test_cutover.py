"""CPU tests for cutover: ENG-81 gate, drain/swap promote+rollback, run record."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gitm.cutover.record import (
    append_cutover_event,
    load_record,
    mutate_record,
    new_run_record,
    save_record,
)
from gitm.cutover.switch import (
    CutoverError,
    promote,
    rollback,
    run_demo,
    write_healthy_window_stub,
)
from gitm.optimizer.qualify_run import node_health_window_ok


@pytest.fixture
def skip_destination_health(monkeypatch: pytest.MonkeyPatch):
    """Unit tests mock admin; destination /health is covered separately."""
    monkeypatch.setattr("gitm.cutover.switch.wait_url_healthy", lambda *_a, **_k: None)


def test_eng81_healthy_bool(tmp_path: Path):
    ok = write_healthy_window_stub(tmp_path / "ok.json", healthy=True)
    bad = write_healthy_window_stub(tmp_path / "bad.json", healthy=False)
    assert node_health_window_ok(ok) is True
    assert node_health_window_ok(bad) is False
    missing = tmp_path / "missing.json"
    missing.write_text("{}\n", encoding="utf-8")
    assert node_health_window_ok(missing) is False


def test_run_record_append_both_states(tmp_path: Path):
    rec = new_run_record(run_id="r1")
    rec = append_cutover_event(
        rec, state="promoted", node_healthy_for_window=True, drained=True,
        from_url="http://a", to_url="http://b", cause="test",
        health_before=True,
    )
    rec = append_cutover_event(
        rec, state="rolled_back", node_healthy_for_window=True, drained=True,
        from_url="http://b", to_url="http://a", cause="failed_verdict",
        reason="failed_verdict:test", health_before=True,
    )
    path = tmp_path / "record.json"
    save_record(path, rec)
    loaded = load_record(path)
    assert loaded["state"] == "rolled_back"
    assert loaded["node_healthy_for_window"] is True
    assert [e["state"] for e in loaded["cutover_events"]] == ["promoted", "rolled_back"]
    assert all(e["drained"] for e in loaded["cutover_events"])


def test_record_mutate_serializes_overlapping_writers(tmp_path: Path):
    path = tmp_path / "record.json"
    save_record(path, new_run_record(run_id="race"))
    entered = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def slow(existing):
        entered.set()
        assert release.wait(timeout=5)
        return append_cutover_event(
            existing, state="promoted", node_healthy_for_window=True, drained=True,
            from_url="http://a", to_url="http://b", cause="race",
        )

    def fast(existing):
        return append_cutover_event(
            existing, state="rolled_back", node_healthy_for_window=True, drained=True,
            from_url="http://b", to_url="http://a", cause="race",
        )

    def run(fn):
        try:
            mutate_record(path, fn)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=run, args=(slow,))
    t1.start()
    assert entered.wait(timeout=5)
    t2 = threading.Thread(target=run, args=(fast,))
    t2.start()
    time.sleep(0.1)  # t2 should block on the record lock
    release.set()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not errors
    loaded = load_record(path)
    assert len(loaded["cutover_events"]) == 2
    assert {e["state"] for e in loaded["cutover_events"]} == {"promoted", "rolled_back"}


def test_promote_refused_when_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_destination_health,
):
    window = write_healthy_window_stub(tmp_path / "health.json", healthy=False)
    out = tmp_path / "record.json"

    def boom(*_a, **_k):
        raise AssertionError("admin must not be called when unhealthy")

    monkeypatch.setattr("gitm.cutover.switch.admin_call", boom)
    with pytest.raises(CutoverError, match="not healthy"):
        promote(
            admin_socket=tmp_path / "sock",
            canary_url="http://canary",
            node_health_window=window,
            run_record_path=out,
        )
    assert not out.exists()


@pytest.mark.parametrize(("switch", "options"), [
    (promote, {"canary_url": "http://down"}),
    (rollback, {"stable_url": "http://down", "reason": "failed_verdict:test"}),
])
def test_switch_refused_when_destination_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch, options,
):
    window = write_healthy_window_stub(tmp_path / "health.json", healthy=True)
    called = {"admin": False}

    def boom(*_a, **_k):
        called["admin"] = True
        raise AssertionError("admin must not run when destination is down")

    monkeypatch.setattr("gitm.cutover.switch.admin_call", boom)
    monkeypatch.setattr(
        "gitm.cutover.switch.wait_url_healthy",
        lambda url, timeout_s=60.0: (_ for _ in ()).throw(
            CutoverError(f"upstream not healthy within {timeout_s:.0f}s: {url}")
        ),
    )
    with pytest.raises(CutoverError, match="upstream not healthy"):
        switch(
            admin_socket=tmp_path / "sock",
            node_health_window=window,
            run_record_path=tmp_path / "r.json",
            **options,
        )
    assert called["admin"] is False


def test_promote_and_rollback_via_admin_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_destination_health,
):
    window = write_healthy_window_stub(tmp_path / "health.json", healthy=True)
    out = tmp_path / "record.json"
    calls: list[dict] = []

    def fake_admin(_sock, method, path, body=None, **_kw):
        assert method == "POST" and path == "/admin/upstream"
        calls.append(dict(body or {}))
        url = str(body["url"]).rstrip("/")
        prev = "http://stable" if len(calls) == 1 else "http://canary"
        return {"from": prev, "to": url, "drained": True, "still_inflight": 0}

    monkeypatch.setattr("gitm.cutover.switch.admin_call", fake_admin)

    p = promote(
        admin_socket=tmp_path / "sock",
        canary_url="http://canary",
        node_health_window=window,
        run_record_path=out,
        cause="unit promote",
        run_id="unit-1",
    )
    assert p["swap"]["drained"] is True
    assert p["record"]["state"] == "promoted"

    r = rollback(
        admin_socket=tmp_path / "sock",
        stable_url="http://stable",
        node_health_window=window,
        run_record_path=out,
        reason="failed_verdict:unit",
    )
    assert r["swap"]["drained"] is True
    assert r["record"]["state"] == "rolled_back"
    assert [e["state"] for e in r["record"]["cutover_events"]] == ["promoted", "rolled_back"]
    assert calls[0]["url"] == "http://canary"
    assert calls[1]["url"] == "http://stable"


def test_rollback_waits_for_promotion_to_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_destination_health,
):
    window = write_healthy_window_stub(tmp_path / "health.json")
    out = tmp_path / "record.json"
    stable = "http://stable"
    canary = "http://canary"
    upstream = stable
    promotion_saving = threading.Event()
    release_promotion = threading.Event()
    rollback_started = threading.Event()
    rollback_swapped = threading.Event()

    def fake_admin(_sock, method, path, body, **_kw):
        nonlocal upstream
        old, upstream = upstream, body["url"]
        if upstream == stable:
            rollback_swapped.set()
        return {"from": old, "to": upstream, "drained": True, "still_inflight": 0}

    def pause_promotion_save(path, mutator):
        if upstream == canary:
            promotion_saving.set()
            assert release_promotion.wait(timeout=5)
        return mutate_record(path, mutator)

    monkeypatch.setattr("gitm.cutover.switch.admin_call", fake_admin)
    monkeypatch.setattr("gitm.cutover.switch.mutate_record", pause_promotion_save)
    options = {
        "admin_socket": tmp_path / "sock",
        "node_health_window": window,
        "run_record_path": out,
    }

    def run_rollback():
        rollback_started.set()
        return rollback(stable_url=stable, reason="failed_verdict:test", **options)

    with ThreadPoolExecutor(max_workers=2) as pool:
        promotion = pool.submit(promote, canary_url=canary, **options)
        try:
            assert promotion_saving.wait(timeout=5)
            reversal = pool.submit(run_rollback)
            assert rollback_started.wait(timeout=5)
            assert not rollback_swapped.wait(timeout=0.2)
        finally:
            release_promotion.set()
        assert promotion.result(timeout=5)["record"]["state"] == "promoted"
        assert reversal.result(timeout=5)["record"]["state"] == "rolled_back"

    record = load_record(out)
    assert record["state"] == "rolled_back"
    assert [event["state"] for event in record["cutover_events"]] == ["promoted", "rolled_back"]
    assert record["cutover_events"][-1]["to_url"] == upstream == stable


def test_promote_fails_when_not_drained_still_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_destination_health,
):
    window = write_healthy_window_stub(tmp_path / "health.json", healthy=True)
    out = tmp_path / "r.json"

    def fake_admin(*_a, **_k):
        return {"from": "http://a", "to": "http://b", "drained": False, "still_inflight": 2}

    monkeypatch.setattr("gitm.cutover.switch.admin_call", fake_admin)
    with pytest.raises(CutoverError, match="drain failed"):
        promote(
            admin_socket=tmp_path / "sock",
            canary_url="http://b",
            node_health_window=window,
            run_record_path=out,
            run_id="drain-fail",
        )
    loaded = load_record(out)
    assert loaded["state"] == "promoted"
    assert loaded["cutover_events"][0]["drained"] is False
    assert loaded["cutover_events"][0]["still_inflight"] == 2


def test_rollback_swaps_when_node_window_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_destination_health,
):
    window = write_healthy_window_stub(tmp_path / "health.json", healthy=False)
    out = tmp_path / "record.json"
    stable, canary = "http://stable", "http://canary"
    admin = MagicMock(return_value={
        "from": canary, "to": stable, "drained": True, "still_inflight": 0,
    })
    monkeypatch.setattr("gitm.cutover.switch.admin_call", admin)

    result = rollback(
        admin_socket=tmp_path / "sock",
        stable_url=stable,
        node_health_window=window,
        run_record_path=out,
        reason="failed_verdict:test",
    )

    admin.assert_called_once_with(
        tmp_path / "sock", "POST", "/admin/upstream",
        {"url": stable, "drain_timeout_s": 120.0}, timeout=150.0,
    )
    assert result["swap"]["drained"] is True
    record = load_record(out)
    assert record["state"] == "rolled_back"
    assert record["node_healthy_for_window"] is False
    event, = record["cutover_events"]
    assert event["health_before"] is False
    assert event["node_healthy_for_window"] is False
    assert "health_after" not in event


def test_demo_writes_both_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_destination_health,
):
    window = write_healthy_window_stub(tmp_path / "health.json", healthy=True)
    out = tmp_path / "record.json"
    n = {"i": 0}

    def fake_admin(_sock, method, path, body=None, **_kw):
        n["i"] += 1
        url = str(body["url"]).rstrip("/")
        prev = "http://stable" if n["i"] == 1 else "http://canary"
        return {"from": prev, "to": url, "drained": True, "still_inflight": 0}

    monkeypatch.setattr("gitm.cutover.switch.admin_call", fake_admin)
    result = run_demo(
        admin_socket=tmp_path / "sock",
        canary_url="http://canary",
        stable_url="http://stable",
        node_health_window=window,
        run_record_path=out,
        run_id="demo-1",
    )
    assert result["record"]["state"] == "rolled_back"
    events = result["record"]["cutover_events"]
    assert [e["state"] for e in events] == ["promoted", "rolled_back"]
    assert all(e["drained"] for e in events)
    assert load_record(out)["run_id"] == "demo-1"


@pytest.fixture
def stub_upstreams():
    """Two tiny HTTP upstreams that hold a connection until released."""
    release = {"stable": threading.Event(), "canary": threading.Event()}
    release["stable"].set()
    release["canary"].set()

    class Handler(BaseHTTPRequestHandler):
        role: str = "stable"

        def log_message(self, *_a):  # noqa: N802
            return

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("content-length", 0))
            request = json.loads(self.rfile.read(length))
            if request.get("stream"):
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                chunk = json.dumps({"choices": [{"text": self.role}]})
                self.wfile.write(f"data: {chunk}\n\n".encode())
                self.wfile.flush()
                if release[self.role].wait(timeout=10):
                    self.wfile.write(b"data: [DONE]\n\n")
                return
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

    s_srv = ThreadingHTTPServer(("127.0.0.1", 0), Stable)
    c_srv = ThreadingHTTPServer(("127.0.0.1", 0), Canary)
    threading.Thread(target=s_srv.serve_forever, daemon=True).start()
    threading.Thread(target=c_srv.serve_forever, daemon=True).start()
    stable = f"http://127.0.0.1:{s_srv.server_address[1]}"
    canary = f"http://127.0.0.1:{c_srv.server_address[1]}"
    yield {"stable": stable, "canary": canary, "release": release,
           "servers": (s_srv, c_srv)}
    s_srv.shutdown()
    c_srv.shutdown()


def test_asgi_proxy_waits_for_inflight_drain(stub_upstreams):
    """Admin upstream swap blocks until in-flight on the old upstream hits zero."""
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")

    import asyncio

    from gitm.cutover.proxy import ProxyState, build_apps

    stable = stub_upstreams["stable"].rstrip("/")
    canary = stub_upstreams["canary"].rstrip("/")
    state = ProxyState(stable)
    _public, admin, http = build_apps(state)

    async def scenario():
        transport = httpx.ASGITransport(app=admin)
        async with httpx.AsyncClient(transport=transport, base_url="http://admin") as adm:
            assert state.acquire() == stable
            assert state.inflight_on(stable) == 1

            swap_task = asyncio.create_task(adm.post(
                "/admin/upstream",
                json={"url": canary, "drain_timeout_s": 5.0},
            ))
            await asyncio.sleep(0.15)
            assert state.upstream == canary
            assert not swap_task.done(), "swap must wait for drain"
            state.release(stable)
            swap = (await swap_task).json()
            assert swap == {
                "from": stable, "to": canary, "drained": True, "still_inflight": 0,
            }
            assert state.inflight_on(stable) == 0
        await http.aclose()

    asyncio.run(scenario())


def test_asgi_forward_and_health(stub_upstreams):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")

    import asyncio

    from gitm.cutover.proxy import ProxyState, build_apps

    state = ProxyState(stub_upstreams["stable"])
    public, _admin, http = build_apps(state)

    async def scenario():
        transport = httpx.ASGITransport(app=public)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
            h = await client.get("/health")
            assert h.status_code == 200
            r = await client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 1})
            assert r.status_code == 200
            assert r.json()["choices"][0]["text"] == "stable"
            assert state.inflight_on(stub_upstreams["stable"].rstrip("/")) == 0
        await http.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("stream", [False, True], ids=["json", "sse"])
def test_asgi_forward_decodes_compressed_responses(stream):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")

    import asyncio
    import gzip

    from gitm.cutover.proxy import ProxyState, build_apps

    completion = b'{"choices":[{"text":"hello"}]}'
    body = b"data: " + completion + b"\n\ndata: [DONE]\n\n" if stream else completion
    content_type = "text/event-stream" if stream else "application/json"

    def upstream(request):
        encodings = request.headers["accept-encoding"].split(", ")
        assert "gzip" in encodings
        assert "x-client-only" not in encodings
        return httpx.Response(
            200,
            headers={"Content-Encoding": "gzip", "Content-Type": content_type},
            stream=httpx.ByteStream(gzip.compress(body)),
        )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as upstream_client:
            public, _admin, _http = build_apps(ProxyState("http://upstream"), client=upstream_client)
            transport = httpx.ASGITransport(app=public)
            async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
                response = await client.post(
                    "/v1/completions",
                    json={"prompt": "hi", "stream": stream},
                    headers={"Accept-Encoding": "gzip, x-client-only"},
                )
                assert response.status_code == 200
                assert "content-encoding" not in response.headers
                assert response.headers["content-type"] == content_type
                assert response.content == body

    asyncio.run(scenario())


def test_asgi_forward_releases_inflight_when_aread_fails(stub_upstreams):
    httpx = pytest.importorskip("httpx")
    pytest.importorskip("fastapi")

    import asyncio

    from gitm.cutover.proxy import ProxyState, build_apps

    stable = stub_upstreams["stable"].rstrip("/")
    state = ProxyState(stable)

    class BoomResponse:
        status_code = 200
        headers = {}

        async def aread(self):
            raise RuntimeError("connection reset")

        async def aclose(self):
            return None

        async def aiter_lines(self):
            if False:
                yield ""

    class BoomClient:
        def build_request(self, *args, **kwargs):
            return MagicMock()

        async def send(self, _req, stream=True):
            return BoomResponse()

        async def get(self, *_a, **_k):
            return MagicMock(status_code=200)

        async def aclose(self):
            return None

    public, _admin, http = build_apps(state, client=BoomClient())

    async def scenario():
        transport = httpx.ASGITransport(app=public)
        async with httpx.AsyncClient(transport=transport, base_url="http://proxy") as client:
            try:
                await client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 1})
            except Exception:
                pass
            assert state.inflight_on(stable) == 0
        await http.aclose()

    asyncio.run(scenario())


def test_wait_url_healthy_against_stub(stub_upstreams):
    from gitm.cutover.switch import wait_url_healthy

    wait_url_healthy(stub_upstreams["stable"], timeout_s=5.0)
    with pytest.raises(CutoverError, match="upstream not healthy"):
        wait_url_healthy("http://127.0.0.1:1", timeout_s=0.5)


def test_admin_socket_rejects_shared_parent(tmp_path: Path):
    import asyncio

    pytest.importorskip("uvicorn")
    from gitm.cutover.proxy import serve

    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o755)
    socket_path = shared / "admin.sock"
    with pytest.raises(ValueError, match="admin socket directory must be owned"):
        asyncio.run(serve(host="127.0.0.1", port=0, upstream="http://stable",
                          admin_socket=socket_path))
    assert not socket_path.exists()
    assert shared.stat().st_mode & 0o777 == 0o755


def test_pass_demo_held_request_drain(tmp_path: Path):
    """Stub pass harness holds a request across promote and rollback."""
    import os
    import subprocess
    import sys

    # Proxy subprocess needs the cutover extra (CI may only install .[dev]).
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")

    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "record.json"
    env = {**os.environ, "PYTHONPATH": str(root)}
    proc = subprocess.run(
        [sys.executable, "scripts/cutover_pass_demo.py", "--out", str(out)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    summary = json.loads(proc.stdout)
    assert summary["held_request_drain"] is True
    assert summary["promote_drained"] and summary["rollback_drained"]
    loaded = load_record(out)
    assert [e["state"] for e in loaded["cutover_events"]] == ["promoted", "rolled_back"]


def test_pass_demo_live_requires_health_window(capsys):
    from scripts.cutover_pass_demo import main

    with pytest.raises(SystemExit) as exc:
        main(["--stable-url", "http://stable", "--canary-url", "http://canary"])
    assert exc.value.code == 2
    assert "live mode requires --health-window" in capsys.readouterr().err


def test_pass_demo_live_streams_across_both_swaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, stub_upstreams,
):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    pytest.importorskip("httpx")

    from gitm.cutover.switch import admin_call
    from scripts.cutover_pass_demo import main

    release = stub_upstreams["release"]
    for event in release.values():
        event.clear()
    overlaps = []

    def observe_switch(sock, method, path, *args, **kwargs):
        result = admin_call(sock, method, path, *args, **kwargs)
        if path == "/admin/state":
            for role, event in release.items():
                upstream = stub_upstreams[role]
                if result["upstream"] != upstream and result["inflight"].get(upstream):
                    overlaps.append(role)
                    event.set()
        return result

    monkeypatch.setattr("gitm.cutover.switch.admin_call", observe_switch)
    out = tmp_path / "record.json"
    window = write_healthy_window_stub(tmp_path / "health.json")
    assert main([
        "--stable-url", stub_upstreams["stable"], "--canary-url", stub_upstreams["canary"],
        "--health-window", str(window), "--out", str(out),
    ]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["mode"] == "live"
    assert summary["held_request_drain"] is True
    assert summary["promote_drained"] and summary["rollback_drained"]
    assert overlaps == ["stable", "canary"]
