import numpy as np

from app.pipeline.turn import silence_budget_ms
from app.providers.tts_sarvam import shorten_pauses, trim_lead

SR = 24000


def test_budgets():
    assert silence_budget_ms("मुझे 500", "कितने मीटर चाहिए आपको?") == 1100       # number without unit: wait
    assert silence_budget_ms("बीस मीटर", "कितने मीटर चाहिए आपको?") == 200        # clear answer: fast path
    assert silence_budget_ms("Sir hamara plan bahut accha hai.", "हाँ, बोलो?", human_is_pitching=True) == 500


def tone(ms):
    t = np.arange(int(SR * ms / 1000)) / SR
    return (np.sin(2 * np.pi * 220 * t) * 8000).astype(np.int16)


def test_pause_shortening():
    x = np.concatenate([tone(300), np.zeros(int(SR * 0.4), np.int16), tone(300)])
    y = np.frombuffer(shorten_pauses(x.tobytes(), SR), np.int16)
    assert len(x) - len(y) >= int(SR * 0.18)                                        # 400 ms gap -> ~200 ms


def test_trim_lead():
    x = np.concatenate([np.zeros(int(SR * 0.25), np.int16), tone(200)])
    y = np.frombuffer(trim_lead(x.tobytes(), SR), np.int16)
    assert len(x) - len(y) >= int(SR * 0.2)
