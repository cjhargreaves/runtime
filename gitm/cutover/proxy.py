"""Slim cutover proxy: forward + atomic upstream swap with drain.

Lifted from the pre-removal ``gitm.server.proxy`` drain/swap contract. Recording,
token hashing, and the chat page are omitted — this process only routes and
drains so a promote/rollback drops no in-flight requests.

Public app (TCP): OpenAI ``/v1/*`` + ``/health``.
Admin app (unix socket): ``GET /admin/state``, ``POST /admin/upstream``.

Note: no ``from __future__ import annotations`` — FastAPI must see a real
``Request`` type on the forward handler (stringified annotations become query
fields and 422).
"""

import argparse
import asyncio
import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

#: Hop-by-hop and length headers the proxy must not copy across.
_DROP_HEADERS = {
    "host", "content-length", "connection", "keep-alive", "transfer-encoding",
    "te", "trailer", "upgrade", "proxy-authorization", "proxy-authenticate",
}

STATS_RING = 20_000
_STREAM_ENDPOINTS = ("/v1/chat/completions", "/v1/completions")


@dataclass
class RequestStat:
    t_end: float
    upstream: str
    endpoint: str
    ok: bool
    status: int
    ttft_s: float | None
    latency_s: float


class ProxyState:
    """Routing, in-flight accounting, and a short stats ring."""

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream.rstrip("/")
        self.inflight: dict[str, int] = {}
        self.stats: deque[RequestStat] = deque(maxlen=STATS_RING)
        self.started = time.time()
        self.swaps: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def acquire(self) -> str:
        with self._lock:
            up = self.upstream
            self.inflight[up] = self.inflight.get(up, 0) + 1
            return up

    def release(self, up: str) -> None:
        with self._lock:
            self.inflight[up] = max(0, self.inflight.get(up, 0) - 1)

    def inflight_on(self, up: str) -> int:
        with self._lock:
            return self.inflight.get(up, 0)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            inflight = dict(self.inflight)
        return {
            "upstream": self.upstream,
            "inflight": inflight,
            "uptime_s": round(time.time() - self.started, 1),
            "requests_seen": len(self.stats),
            "swaps": self.swaps[-10:],
        }


def _forward_headers(headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _DROP_HEADERS}


def _inspect_event(lines: list[str], strip_usage: bool) -> tuple[bool, bool, dict | None]:
    """(forward this SSE event?, does it carry a token?, its usage if any)."""
    data = "".join(ln[5:].strip() for ln in lines if ln.startswith("data:"))
    if not data or data == "[DONE]":
        return True, False, None
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        return True, False, None
    choices = chunk.get("choices") or []
    usage = chunk.get("usage")
    token = any(
        (c.get("delta") or {}).get("content")
        or (c.get("delta") or {}).get("reasoning_content")
        or c.get("text")
        for c in choices
    )
    if usage and not choices and strip_usage:
        return False, False, usage
    return True, token, usage


def build_apps(state: ProxyState, client=None):
    """Public app (clients) and admin app (cutover controller)."""
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse

    http = client or httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10.0))
    public = FastAPI(title="gitm cutover proxy", docs_url=None, redoc_url=None, openapi_url=None)
    admin = FastAPI(title="gitm cutover admin", docs_url=None, redoc_url=None, openapi_url=None)

    def finish(up: str, endpoint: str, arrival: float, status: int,
               ttft: float | None) -> None:
        state.release(up)
        state.stats.append(RequestStat(
            time.time(), up, endpoint, 200 <= status < 300, status, ttft,
            time.time() - arrival,
        ))

    @public.api_route("/v1/{rest:path}", methods=["GET", "POST"])
    async def forward(rest: str, request: Request):
        endpoint = "/v1/" + rest
        raw = await request.body()
        payload: dict = {}
        if request.method == "POST" and raw:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                return JSONResponse({"error": "request body is not JSON"}, status_code=400)
        stream = bool(payload.get("stream")) and endpoint in _STREAM_ENDPOINTS
        strip_usage = False
        body_out: bytes | None = raw or None
        if stream:
            opts = payload.get("stream_options") or {}
            if not opts.get("include_usage"):
                payload["stream_options"] = {**opts, "include_usage": True}
                strip_usage = True
            body_out = json.dumps(payload).encode()
        elif payload:
            body_out = json.dumps(payload).encode()

        up = state.acquire()
        arrival = time.time()
        try:
            request_headers = _forward_headers(request.headers)
            # Let HTTPX advertise the encodings it can decode for forwarding.
            request_headers.pop("accept-encoding", None)
            req = http.build_request(
                request.method, up + endpoint, headers=request_headers,
                params=request.query_params, content=body_out,
            )
            resp = await http.send(req, stream=True)
        except Exception as exc:
            finish(up, endpoint, arrival, 502, None)
            return JSONResponse({"error": f"upstream unavailable: {exc}"}, status_code=502)

        headers = _forward_headers(resp.headers)
        # HTTPX decodes the upstream body in both aread() and aiter_lines().
        headers.pop("content-encoding", None)
        status = resp.status_code
        if not stream:
            body = b""
            # finish() must run even when aread/aclose fail — otherwise the
            # acquire() count sticks and later drains time out falsely.
            try:
                try:
                    body = await resp.aread()
                finally:
                    await resp.aclose()
                return Response(body, status_code=status, headers=headers)
            finally:
                finish(up, endpoint, arrival, status, time.time() - arrival)

        async def events():
            ttft = None
            event: list[str] = []
            try:
                try:
                    async for line in resp.aiter_lines():
                        if line:
                            event.append(line)
                            continue
                        if not event:
                            continue
                        keep, first_token, _usage = _inspect_event(event, strip_usage)
                        if first_token and ttft is None:
                            ttft = time.time() - arrival
                        if keep:
                            yield ("\n".join(event) + "\n\n").encode()
                        event = []
                    if event:
                        yield ("\n".join(event) + "\n\n").encode()
                finally:
                    await resp.aclose()
            finally:
                finish(up, endpoint, arrival, status, ttft)

        return StreamingResponse(events(), status_code=status, headers=headers)

    @public.get("/health")
    async def health():
        try:
            r = await http.get(state.upstream + "/health", timeout=5.0)
            return Response(status_code=r.status_code)
        except Exception:
            return Response(status_code=503)

    @admin.get("/admin/state")
    async def admin_state():
        return state.summary()

    @admin.get("/admin/stats")
    async def admin_stats(since: float = 0.0):
        return [asdict(s) for s in state.stats if s.t_end > since]

    @admin.post("/admin/upstream")
    async def admin_upstream(body: dict):
        new = str(body["url"]).rstrip("/")
        timeout = float(body.get("drain_timeout_s", 120.0))
        with state._lock:
            old = state.upstream
            state.upstream = new
        deadline = time.time() + timeout
        while state.inflight_on(old) and time.time() < deadline:
            await asyncio.sleep(0.05)
        drained = state.inflight_on(old) == 0
        state.swaps.append({"t": time.time(), "from": old, "to": new, "drained": drained})
        return {
            "from": old, "to": new, "drained": drained,
            "still_inflight": state.inflight_on(old),
        }

    return public, admin, http


async def serve(*, host: str, port: int, upstream: str, admin_socket: Path) -> None:
    import uvicorn

    parent = admin_socket.parent.resolve()
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = parent.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError(f"admin socket directory must be owned by the current user and private: {parent}")
    admin_socket = parent / admin_socket.name
    if admin_socket.is_symlink() or (admin_socket.exists() and not admin_socket.is_socket()):
        raise ValueError(f"admin socket path is not a socket: {admin_socket}")
    if admin_socket.is_socket():
        admin_socket.unlink()
    state = ProxyState(upstream)
    public, admin, http = build_apps(state)
    try:
        public_srv = uvicorn.Server(uvicorn.Config(
            public, host=host, port=port, log_level="warning",
        ))
        admin_srv = uvicorn.Server(uvicorn.Config(
            admin, uds=str(admin_socket), log_level="warning",
        ))
        await asyncio.gather(public_srv.serve(), admin_srv.serve())
    finally:
        await http.aclose()
        if admin_socket.exists():
            admin_socket.unlink()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="gitm cutover proxy (drain/swap front door)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--upstream", required=True, help="Initial stable engine base URL.")
    ap.add_argument("--admin-socket", type=Path, required=True,
                    help="Unix admin socket inside an owner-only directory.")
    a = ap.parse_args(argv)
    asyncio.run(serve(host=a.host, port=a.port, upstream=a.upstream,
                      admin_socket=a.admin_socket))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
