"""Twilio Media Streams transport: a real phone call drives the same CallSession as the browser.

How a call gets here
  outbound ("Call my phone"): POST /api/twilio/call -> Twilio REST "create call" with inline TwiML
      <Connect><Stream url="wss://<public host>/twilio/ws"> + <Parameter>s (agent, signed token)
  inbound (someone dials the Twilio number): Twilio POSTs /twilio/voice -> the same TwiML, agent from the number

Protocol (Twilio "Media Streams", bidirectional via <Connect><Stream>): JSON text frames.
  in : connected | start {streamSid, start.callSid, start.customParameters, start.mediaFormat} |
       media {media.payload: base64 8 kHz mu-law} | mark {mark.name} | dtmf | stop
  out: media {streamSid, media.payload} | mark {streamSid, mark.name} | clear {streamSid}

Twilio strips query strings from the stream URL, so the agent and the auth token travel as <Parameter>s and are
checked on "start". Twilio has no "who may connect" setting for the socket: the token (HMAC with the account's
auth token, short expiry) is what keeps strangers from opening calls on our credit.

Playout truth: after every chunk we send a mark; Twilio echoes it when that audio has been played to the line.
Those echoes become the same playout reports the browser sends (seg, played_ms, audible_in_ms), so barge-in keeps
exactly what the caller heard and latency is measured where the audio leaves Twilio.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import time
from collections import deque
from urllib.parse import urlencode
from xml.sax.saxutils import quoteattr

import numpy as np

from app.telephony.line import CHUNK_S, LEAD_S, PacedLineBridge, Resampler  # noqa: F401 (re-exported)

RATE = 8000
TOKEN_TTL_S = 15 * 60          # a ringing phone + a long call start; the token is only checked when the stream opens


# ------------------------------------------------------------------ G.711 mu-law
_BIAS, _CLIP = 0x84, 32635


def ulaw_encode(pcm: bytes) -> bytes:
    x = np.frombuffer(pcm, np.int16).astype(np.int32)
    sign = np.where(x < 0, 0x80, 0)
    m = np.minimum(np.abs(x), _CLIP) + _BIAS
    exp = np.clip(np.floor(np.log2(m)).astype(np.int32) - 7, 0, 7)
    mant = (m >> (exp + 3)) & 0x0F
    return (~(sign | (exp << 4) | mant) & 0xFF).astype(np.uint8).tobytes()


_DECODE = None


def ulaw_decode(data: bytes) -> bytes:
    global _DECODE
    if _DECODE is None:
        u = ~np.arange(256, dtype=np.int32) & 0xFF
        sign, exp, mant = u & 0x80, (u >> 4) & 0x07, u & 0x0F
        mag = (((mant << 3) + _BIAS) << exp) - _BIAS
        _DECODE = np.where(sign != 0, -mag, mag).astype(np.int16)
    return _DECODE[np.frombuffer(data, np.uint8)].tobytes()


# ------------------------------------------------------------------ auth
def make_token(secret: str, agent_id: str, now: float | None = None) -> str:
    exp = int((now or time.time()) + TOKEN_TTL_S)
    sig = hmac.new(secret.encode(), f"{exp}|{agent_id}".encode(), hashlib.sha256).hexdigest()[:32]
    return f"{exp}.{sig}"


def check_token(secret: str, agent_id: str, token: str, now: float | None = None) -> bool:
    if not secret or not token or "." not in token:
        return False
    exp, sig = token.split(".", 1)
    if not exp.isdigit() or int(exp) < (now or time.time()):
        return False
    want = hmac.new(secret.encode(), f"{exp}|{agent_id}".encode(), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(sig, want)


def valid_signature(auth_token: str, url: str, params: dict, signature: str) -> bool:
    """X-Twilio-Signature on webhooks: base64(HMAC-SHA1(auth token, full URL + every POST param name+value, sorted))."""
    if not auth_token or not signature:
        return False
    s = url + "".join(k + str(params[k]) for k in sorted(params))
    want = base64.b64encode(hmac.new(auth_token.encode(), s.encode(), hashlib.sha1).digest()).decode()
    return hmac.compare_digest(want, signature)


def stream_twiml(ws_url: str, params: dict) -> str:
    ps = "".join(f"<Parameter name={quoteattr(k)} value={quoteattr(str(v))}/>" for k, v in params.items() if v is not None)
    return f'<?xml version="1.0" encoding="UTF-8"?><Response><Connect><Stream url={quoteattr(ws_url)}>{ps}</Stream></Connect></Response>'


async def create_call(account_sid: str, auth_token: str, from_: str, to: str, twiml: str | None = None,
                      url: str | None = None, client=None, api_base: str = "https://api.twilio.com/2010-04-01") -> dict:
    """Twilio REST: place an outbound call that, once answered, runs `twiml` (inline) or the TwiML Twilio fetches
    from `url`. Trial accounts refuse inline TwiML ("limited parameter access"), so the console uses `url`."""
    import httpx
    api = f"{api_base}/Accounts/{account_sid}/Calls.json"      # SignalWire: https://<space>/api/laml/2010-04-01
    own = client is None
    client = client or httpx.AsyncClient(timeout=15)
    try:
        r = await client.post(api, auth=(account_sid, auth_token), content=urlencode({"To": to, "From": from_, **({"Url": url} if url else {"Twiml": twiml})}),
                              headers={"Content-Type": "application/x-www-form-urlencoded"})
    finally:
        if own:
            await client.aclose()
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"message": r.text}
    if r.status_code >= 300:
        raise TwilioError(r.status_code, body.get("message") or str(body), body.get("code"))
    return body


class TwilioError(Exception):
    def __init__(self, status: int, message: str, code=None):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


# ------------------------------------------------------------------ the stream
class TwilioBridge(PacedLineBridge):
    """Twilio Media Streams: JSON frames, base64 mu-law at 8 kHz, "mark" echoes, "clear"."""

    async def _send_media(self, pcm: bytes):
        await self._send({"event": "media", "streamSid": self.sid,
                          "media": {"payload": base64.b64encode(ulaw_encode(pcm)).decode()}})

    async def _send_mark(self, name: str):
        await self._send({"event": "mark", "streamSid": self.sid, "mark": {"name": name}})

    async def _send_clear(self):
        await self._send({"event": "clear", "streamSid": self.sid})

    def decode_media(self, msg: dict) -> bytes:
        return self.inbound(ulaw_decode(base64.b64decode(msg["media"]["payload"])))

    async def on_mark(self, msg: dict):
        await self.on_played((msg.get("mark") or {}).get("name", ""))
