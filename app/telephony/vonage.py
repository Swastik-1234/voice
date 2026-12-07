"""Vonage Voice API transport: a real phone call drives the same CallSession as the browser.

How a call gets here
  outbound ("Call my phone"): POST /api/phone/call -> Vonage "create call" (POST /v1/calls, application JWT) with an
      inline NCCO: connect -> websocket wss://<public host>/vonage/ws, audio/l16;rate=16000, our signed token as a header
  inbound (VONAGE_INBOUND=on): the application's answer URL /vonage/answer returns the same NCCO

WebSocket protocol (developer.vonage.com, "WebSockets"):
  in : text {"event":"websocket:connected","content-type":..., <our headers>} | binary 16-bit LE PCM, ~20 ms frames |
       text websocket:notify {payload} (a notify we sent has been reached in playback) | websocket:dtmf | websocket:cleared
  out: binary PCM frames at the same rate | text {"action":"notify","payload":{...}} | {"action":"clear"}
  Closing the socket (1000) ends the connect action; with no NCCO after it, the call hangs up.

The line runs at 16 kHz, the session's own rate: caller audio needs no resampling at all (better STT than 8 kHz).
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid

from app.telephony.twilio import PacedLineBridge, TwilioError

API = "https://api.nexmo.com/v1/calls"
FRAME = 640                    # 20 ms of 16-bit PCM at 16 kHz


def _key_pem(private_key: str) -> str:
    """VONAGE_PRIVATE_KEY may be the PEM itself (with literal \\n) or a path to the private.key file."""
    k = private_key.strip()
    if "BEGIN" in k:
        return k.replace("\\n", "\n")
    with open(k) as f:
        return f.read().strip()


def secret(private_key: str) -> str:
    """Key for our stream tokens: derived from the application's private key, which only this server holds."""
    return hashlib.sha256(("vonage-stream|" + _key_pem(private_key)).encode()).hexdigest() if private_key else ""


def app_jwt(application_id: str, private_key: str, ttl_s: int = 300, now: float | None = None) -> str:
    import jwt
    t = int(now or time.time())
    return jwt.encode({"application_id": application_id, "iat": t, "exp": t + ttl_s, "jti": str(uuid.uuid4())},
                      _key_pem(private_key), algorithm="RS256")


def stream_ncco(ws_url: str, headers: dict, event_url: str | None = None) -> list:
    ep = {"type": "websocket", "uri": ws_url, "content-type": "audio/l16;rate=16000",
          "headers": {k: str(v) for k, v in headers.items() if v is not None}}
    act = {"action": "connect", "endpoint": [ep]}
    if event_url:
        act["eventUrl"] = [event_url]
    return [act]


async def create_call(application_id: str, private_key: str, from_: str, to: str, ncco: list,
                      event_url: str | None = None, client=None) -> dict:
    """Vonage REST: ring `to`; once answered the NCCO runs (connect to our WebSocket). Returns {uuid, status, ...}."""
    import httpx
    body = {"to": [{"type": "phone", "number": to.lstrip("+")}], "from": {"type": "phone", "number": from_.lstrip("+")},
            "ncco": ncco}
    if event_url:
        body["event_url"] = [event_url]
    own = client is None
    client = client or httpx.AsyncClient(timeout=15)
    try:
        r = await client.post(API, json=body, headers={"Authorization": f"Bearer {app_jwt(application_id, private_key)}"})
    finally:
        if own:
            await client.aclose()
    try:
        data = r.json()
    except ValueError:
        data = {"title": r.text}
    if r.status_code >= 300:
        msg = data.get("detail") or data.get("title") or data.get("error_title") or str(data)
        if data.get("invalid_parameters"):
            msg += f" ({data['invalid_parameters']})"
        raise TwilioError(r.status_code, f"Vonage: {msg}", data.get("type"))
    return data


class VonageBridge(PacedLineBridge):
    """Vonage WebSocket: binary 16 kHz PCM both ways (sent as 20 ms frames), notify -> websocket:notify echoes."""
    line_rate = 16000

    async def _send_media(self, pcm: bytes):
        try:
            for i in range(0, len(pcm), FRAME):
                await self.ws.send_bytes(pcm[i:i + FRAME].ljust(FRAME, b"\x00"))
        except Exception:
            self.closed = True

    async def _send_mark(self, name: str):
        await self._send({"action": "notify", "payload": {"mark": name}})

    async def _send_clear(self):
        await self._send({"action": "clear"})

    def decode_audio(self, data: bytes) -> bytes:
        return self.inbound(data)

    async def on_event(self, ev: dict):
        if ev.get("event") == "websocket:notify":
            await self.on_played((ev.get("payload") or {}).get("mark", ""))


def parse_text(text: str) -> dict:
    try:
        return json.loads(text)
    except ValueError:
        return {}
