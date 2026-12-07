"""Provider health: every live failure is classified, shown in the control tower and raised as an alert once per
change, so running out of credit is an alert and a switch to the backup voice, not a silent call.

  report(provider, error)   called by the providers where a request fails (TTS, LLM, STT)
  report_ok(provider)       called when a provider works again (clears its state)
  monitor_loop()            every MONITOR_S: the on-device backup voice must be up (started if it is not, on a
                            local URL), and a cloud TTS marked out of credit is retried after RETRY_CREDIT_S
                            (a recharge must not need a restart)
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import time

from app.config import ROOT, settings

log = logging.getLogger("health")
MONITOR_S = 60
RETRY_CREDIT_S = 600
STATE: dict[str, dict] = {}            # provider -> {"state", "detail", "since"}
_last_alert: dict[tuple[str, str], float] = {}
_spawned: subprocess.Popen | None = None


def classify(err: str) -> str:
    e = str(err).lower()
    if "402" in e or "credit" in e or "insufficient" in e or "quota" in e or "balance" in e or "payment" in e:
        return "out_of_credit"
    if "401" in e or "403" in e or "unauthori" in e or "forbidden" in e or "invalid api key" in e:
        return "auth"
    if "429" in e or "rate limit" in e or "too many" in e:
        return "rate_limited"
    return "failing"


SEVERITY = {"out_of_credit": "crit", "auth": "crit", "rate_limited": "warn", "failing": "warn", "down": "crit"}


def _status_text(state: str) -> str:
    return {"out_of_credit": "out of credit", "auth": "bad key", "rate_limited": "rate limited",
            "failing": "errors", "down": "down"}.get(state, state)


def _publish(provider: str, state: str, detail: str):
    from app.console_api import PROVIDER_STATUS
    PROVIDER_STATUS[provider] = _status_text(state) if state != "ok" else "ok"
    prev = STATE.get(provider, {}).get("state")
    STATE[provider] = {"state": state, "detail": detail[:300], "since": time.time() if prev != state else STATE[provider]["since"]}
    if state == "ok" or prev == state:
        return
    if os.getenv("HEALTH_ALERTS", "1") == "0":
        return                       # batch jobs (gym, comparisons) share the database: their 429s are not incidents
    key = (provider, state)
    if time.time() - _last_alert.get(key, 0) < 600:          # one alert per provider and state per 10 min
        return
    _last_alert[key] = time.time()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    from app.platform.consumers import _alert
    loop.create_task(_alert(f"provider_{state}", SEVERITY.get(state, "warn"), "", f"{provider}: {detail[:400]}"))


def report(provider: str, error: str) -> str:
    """A request to `provider` failed with `error`. Returns the class (out_of_credit | auth | rate_limited | failing)."""
    state = classify(error)
    if state == "out_of_credit" and "sarvam" in provider and "tts" in provider:
        from app.providers.tts_sarvam import SarvamTTS
        SarvamTTS.out_of_credit = True                       # later calls go straight to the backup voice
        SarvamTTS.credit_failed_at = time.time()
    _publish(provider, state, str(error))
    return state


def report_ok(provider: str):
    if STATE.get(provider, {}).get("state") not in (None, "ok"):
        log.info("provider recovered: %s", provider)
        _publish(provider, "ok", "")


# ------------------------------------------------------------------ backup voice
def _local_url() -> bool:
    return any(h in settings.local_tts_url for h in ("localhost", "127.0.0.1"))


async def backup_voice_up(client=None) -> bool:
    import httpx
    try:
        async with (client or httpx.AsyncClient(timeout=3)) as c:
            r = await c.get(settings.local_tts_url.rstrip("/") + "/health")
        return r.status_code == 200
    except Exception:
        return False


def start_backup_voice() -> bool:
    """Start the on-device voice service (Kokoro) next to this process, if it is meant to run here."""
    global _spawned
    if not _local_url() or os.getenv("LOCAL_TTS_AUTOSTART", "1") == "0":
        return False
    if _spawned is not None and _spawned.poll() is None:
        return True                                           # already starting
    port = settings.local_tts_url.rstrip("/").rsplit(":", 1)[-1]
    logf = open(ROOT / "data" / "tts_server.log", "ab")
    _spawned = subprocess.Popen([sys.executable, "-m", "app.local_tts_server", "--port", port], cwd=ROOT,
                                stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    log.warning("backup voice was down: started app.local_tts_server on :%s (pid %d)", port, _spawned.pid)
    return True


async def check_once() -> dict:
    up = await backup_voice_up()
    if up:
        report_ok("kokoro (backup voice)")
    else:
        started = start_backup_voice()
        _publish("kokoro (backup voice)", "down", "on-device voice service not reachable at " + settings.local_tts_url
                 + ("; starting it" if started else ""))
    from app.providers.tts_sarvam import SarvamTTS
    failed_at = getattr(SarvamTTS, "credit_failed_at", 0)
    if SarvamTTS.out_of_credit and failed_at and time.time() - failed_at > RETRY_CREDIT_S:
        SarvamTTS.out_of_credit = False                       # try the cloud voice again (recharged?)
        SarvamTTS.credit_failed_at = 0
        log.info("retrying sarvam tts after an out-of-credit pause")
    return {"backup_voice": up}


async def monitor_loop():
    while True:
        try:
            await check_once()
        except Exception as e:
            log.warning("health check failed: %s", e)
        await asyncio.sleep(MONITOR_S)
