"""The redesigned console on its own port, without touching the live one.

    .venv/bin/python scripts/ui_v2.py            # http://localhost:8766  (needs the app on :8765)

Serves web-v2/ (the new frontend) and passes everything else (/api, /auth, /unlock, the /ws call socket, recordings,
CSV exports) straight through to the existing backend on :8765. One backend, one database: calls, agents and sign-in
are shared, and if the new UI breaks, http://localhost:8765 is exactly as it was.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import httpx
import uvicorn
import websockets
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, Response, StreamingResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web-v2"
UPSTREAM = os.getenv("UI_V2_UPSTREAM", "http://127.0.0.1:8765")
PORT = int(os.getenv("UI_V2_PORT", "8766"))
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding",
       "upgrade", "host", "content-length", "content-encoding"}
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=httpx.Timeout(60, connect=5), follow_redirects=False)


NO_CACHE = {"Cache-Control": "no-cache"}       # revalidate on every load, so a change to web-v2/ shows up on refresh


async def index(_: Request):
    return FileResponse(WEB / "index.html", headers=NO_CACHE)


async def record(_: Request):
    return FileResponse(WEB / "record.html", headers=NO_CACHE)


class FreshStatic(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


async def proxy(request: Request):
    """Any other path: forward to the backend as-is (method, headers incl. cookies, body), stream the answer back."""
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    _forwarded(headers, request.headers, request.url.scheme)
    req = client.build_request(request.method, request.url.path, params=request.query_params, headers=headers,
                               content=await request.body())
    try:
        up = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        return Response(f"backend on {UPSTREAM} is not answering: {type(e).__name__}", status_code=502)
    resp = StreamingResponse(_closing(up), status_code=up.status_code)
    # keep every header the backend sent (Set-Cookie can repeat), minus hop-by-hop ones
    resp.raw_headers = [(k.lower().encode(), v.encode()) for k, v in up.headers.multi_items() if k.lower() not in HOP]
    return resp


def _forwarded(out: dict, inbound, scheme: str) -> None:
    """Tell the backend the address the visitor used (a tunnel), so links it builds (phone calls, invites) are public."""
    host = inbound.get("x-forwarded-host") or inbound.get("host")
    if host:
        out["x-forwarded-host"] = host
        out["x-forwarded-proto"] = inbound.get("x-forwarded-proto") or scheme


async def _closing(up: httpx.Response):
    try:
        async for chunk in up.aiter_raw():
            yield chunk
    finally:
        await up.aclose()


async def ws_proxy(ws: WebSocket):
    """The live call socket: bytes and text both ways, cookies passed on so the backend knows who is calling."""
    await ws.accept()
    url = UPSTREAM.replace("http", "ws", 1) + ws.url.path + (("?" + ws.url.query) if ws.url.query else "")
    extra = {"cookie": ws.headers["cookie"]} if ws.headers.get("cookie") else {}
    _forwarded(extra, ws.headers, "https" if ws.url.scheme == "wss" else "http")
    try:
        async with websockets.connect(url, max_size=None, additional_headers=extra or None) as up:
            async def down():                       # browser -> backend
                while True:
                    m = await ws.receive()
                    if m["type"] == "websocket.disconnect":
                        await up.close()
                        return
                    if m.get("bytes") is not None:
                        await up.send(m["bytes"])
                    elif m.get("text") is not None:
                        await up.send(m["text"])

            async def upward():                     # backend -> browser
                async for m in up:
                    if isinstance(m, bytes):
                        await ws.send_bytes(m)
                    else:
                        await ws.send_text(m)
                await ws.close()

            tasks = [asyncio.create_task(down()), asyncio.create_task(upward())]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
    except (WebSocketDisconnect, websockets.ConnectionClosed, OSError):
        pass
    finally:
        try:
            await ws.close()
        except Exception:
            pass


app = Starlette(routes=[
    Route("/", index),
    Route("/record", record),
    Mount("/static", FreshStatic(directory=WEB), name="static"),
    WebSocketRoute("/ws", ws_proxy),
    Route("/{path:path}", proxy, methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]),
])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
