"""Plain-Sarvam baseline: the same practice call built the way a "wrapper" would build it, for comparison.

Only Sarvam's public APIs, default settings, no project code:
  mic -> Sarvam Saaras streaming STT (its own VAD decides when you finished) -> sarvam-105b (one system prompt)
      -> Bulbul v3 REST TTS (whole reply as one WAV) -> browser plays it.
No custom turn-taking, no barge-in, no guards, no fine-tuning, no fallbacks. Replies are processed in order.
The same persona briefs and plan facts as the main app (brief.json) so only the engineering differs.

Each call is saved to baseline/calls/<id>.json (transcript + per-turn latency) and <id>.wav (stereo, L = you,
R = agent) so scripts/benchmark_call_audio.py can compare it with the main app's recordings.
usage: .venv/bin/uvicorn baseline.server:app --port 8770    then open http://localhost:8770
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import wave
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from websockets.asyncio.client import connect

load_dotenv()
KEY = os.environ["SARVAM_API_KEY"]
H = {"api-subscription-key": KEY}
HERE = Path(__file__).parent
BRIEF = json.loads((HERE / "brief.json").read_text())
SR = 16000
STT_URL = ("wss://api.sarvam.ai/speech-to-text/ws?model=saaras:v3&language-code=hi-IN&vad_signals=true"
           f"&sample_rate={SR}&input_audio_codec=pcm_s16le")
SPEAKER = {"ramesh_busy": "ratan", "gurpreet_price": "kabir", "sunil_angry": "amit", "meena_confused": "pooja",
           "neha_curious": "kavya"}

app = FastAPI()
http = httpx.AsyncClient(timeout=60)


def system_prompt(p: dict) -> str:
    h = p["hidden"]
    return (f"You are {p['name']}, a supplier in India. {p['public']} Personality: {p['personality']}\n"
            f"Situation: {h['situation']} Hidden objection: {h['hidden_objection']} Real need: {h['real_need']}\n"
            f"You agree to a meeting only if: {h['agrees_if']} You end the call if: {h['ends_if']}\n"
            f"A sales rep from IndiaMART is calling to pitch this plan: {BRIEF['plan']}\n"
            "Stay in character. Reply in short spoken Hinglish written in Devanagari, like a real phone call.")


async def chat(messages: list[dict], max_tokens: int = 300) -> str:
    r = await http.post("https://api.sarvam.ai/v1/chat/completions", headers=H,
                        json={"model": "sarvam-105b", "messages": messages, "max_tokens": max_tokens,
                              "reasoning_effort": None})   # default thinking returns empty replies
    r.raise_for_status()
    return (r.json()["choices"][0]["message"]["content"] or "").strip()


async def tts(text: str, speaker: str) -> bytes:
    r = await http.post("https://api.sarvam.ai/text-to-speech", headers=H,
                        json={"text": text, "target_language_code": "hi-IN", "speaker": speaker, "model": "bulbul:v3",
                              "speech_sample_rate": SR})
    r.raise_for_status()
    return base64.b64decode(r.json()["audios"][0])


def wav_pcm(wav: bytes) -> np.ndarray:
    import io
    with wave.open(io.BytesIO(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


@app.get("/")
async def index():
    return FileResponse(HERE / "index.html")


@app.get("/personas")
async def personas():
    return [{"id": p["id"], "name": p["name"], "label": p["label"], "public": p["public"]} for p in BRIEF["personas"]]


@app.websocket("/ws")
async def call(ws: WebSocket):
    await ws.accept()
    pid = ws.query_params.get("persona", "sunil_angry")
    p = next(x for x in BRIEF["personas"] if x["id"] == pid)
    speaker = SPEAKER[pid]
    cid = time.strftime("%Y%m%d-%H%M%S")
    t0 = time.monotonic()
    history = [{"role": "system", "content": system_prompt(p)}]
    turns: list[dict] = []
    caller = bytearray()                     # your audio, in arrival order
    agent = np.zeros(0, np.int16)            # agent audio placed at the time it was sent
    agent_free = 0.0                         # when the browser finishes playing what we sent (estimate)
    queue: asyncio.Queue = asyncio.Queue()
    last_end_speech = [None]

    async def say(text: str, turn: dict):
        nonlocal agent, agent_free
        wav = await tts(text, speaker)
        turn["tts_done_s"] = round(time.monotonic() - t0, 3)
        await ws.send_json({"type": "agent", "text": text})
        await ws.send_bytes(wav)
        pcm = wav_pcm(wav)
        start = max(time.monotonic() - t0, agent_free)
        agent_free = start + len(pcm) / SR
        i = int(start * SR)
        if len(agent) < i + len(pcm):
            agent = np.concatenate([agent, np.zeros(i + len(pcm) - len(agent), np.int16)])
        agent[i:i + len(pcm)] = pcm

    async def worker():
        turn = {"user": None, "t_user_s": 0.0}
        reply = await chat(history + [{"role": "user", "content": "(फ़ोन की घंटी बजती है, आप उठाते हैं)"}])
        history.append({"role": "assistant", "content": reply})
        turn.update(agent=reply, llm_done_s=round(time.monotonic() - t0, 3))
        await say(reply, turn)
        turns.append(turn)
        while True:
            text, t_end, t_txt = await queue.get()
            turn = {"user": text, "end_speech_s": t_end, "transcript_s": t_txt}
            history.append({"role": "user", "content": text})
            reply = await chat(history)
            history.append({"role": "assistant", "content": reply})
            turn.update(agent=reply, llm_done_s=round(time.monotonic() - t0, 3))
            await say(reply, turn)
            if t_end is not None:
                turn["reply_latency_s"] = round(turn["tts_done_s"] - t_end, 3)   # you stop -> agent audio sent
            turns.append(turn)

    async def stt_reader(stt):
        async for raw in stt:
            m = json.loads(raw)
            now = round(time.monotonic() - t0, 3)
            if m.get("type") == "events":
                sig = m["data"].get("signal_type")
                if sig == "END_SPEECH":
                    last_end_speech[0] = now
                await ws.send_json({"type": "vad", "signal": sig})
            elif m.get("type") == "data":
                text = (m["data"].get("transcript") or "").strip()
                if text:
                    await ws.send_json({"type": "user", "text": text})
                    await queue.put((text, last_end_speech[0], now))
            elif m.get("type") == "error":
                await ws.send_json({"type": "error", "text": str(m.get("data"))[:200]})

    stt = await connect(STT_URL, additional_headers={"Api-Subscription-Key": KEY}, max_size=None)
    async def guarded(coro):
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception as e:
            await ws.send_json({"type": "error", "text": f"{type(e).__name__}: {e}"[:300]})

    tasks = [asyncio.create_task(guarded(worker())), asyncio.create_task(guarded(stt_reader(stt)))]
    try:
        while True:
            msg = await ws.receive()
            if msg.get("bytes"):
                caller.extend(msg["bytes"])
                await stt.send(json.dumps({"audio": {"data": base64.b64encode(msg["bytes"]).decode(),
                                                     "sample_rate": str(SR), "encoding": "audio/wav"}}))
            elif msg.get("text") == "end":
                break
            elif msg["type"] == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()
        await stt.close()
    # save the call, then score it with one plain prompt
    you = np.frombuffer(bytes(caller[: len(caller) // 2 * 2]), np.int16)
    n = max(len(you), len(agent))
    stereo = np.zeros((n, 2), np.int16)
    stereo[: len(you), 0] = you
    stereo[: len(agent), 1] = agent
    with wave.open(str(HERE / "calls" / f"{cid}.wav"), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(stereo.tobytes())
    convo = "\n".join(f"{'TRAINEE' if m['role'] == 'user' else 'SUPPLIER'}: {m['content']}" for m in history[1:])
    feedback = ""
    try:
        feedback = await chat([{"role": "user", "content":
            "You are a sales trainer at IndiaMART. Below is a practice call where a TRAINEE pitched the Basic Monthly plan "
            "to a SUPPLIER to get a meeting. Give a score out of 100 and specific feedback: what went well, what to "
            f"improve, with quotes from the call. Answer in English.\n\n{convo}"}], max_tokens=1500)
    except Exception as e:
        feedback = f"(feedback failed: {e})"
    lat = [t["reply_latency_s"] for t in turns if t.get("reply_latency_s") is not None]
    rec = {"id": cid, "persona": pid, "turns": turns, "feedback": feedback,
           "reply_latency_p50_s": float(np.median(lat)) if lat else None}
    (HERE / "calls" / f"{cid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    try:
        await ws.send_json({"type": "feedback", "text": feedback, "p50": rec["reply_latency_p50_s"], "id": cid})
        await ws.close()
    except Exception:
        pass
