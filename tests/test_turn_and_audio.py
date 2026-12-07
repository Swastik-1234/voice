import numpy as np

from app.pipeline.turn import silence_budget_ms
from app.providers.tts_sarvam import shorten_pauses, trim_lead

SR = 24000


def test_budgets():
    from app.config import settings
    assert silence_budget_ms("मुझे 500", "कितने मीटर चाहिए आपको?") == settings.endpoint_silence_incomplete_ms   # no unit yet: wait
    assert silence_budget_ms("बीस मीटर", "कितने मीटर चाहिए आपको?") == settings.endpoint_silence_confident_ms  # clear answer
    assert silence_budget_ms("Sir hamara plan bahut accha hai.", "हाँ, बोलो?", human_is_pitching=True) == settings.endpoint_silence_pitch_ms
    assert settings.endpoint_silence_confident_ms < settings.endpoint_silence_ms < settings.endpoint_silence_uncertain_ms \
        < settings.endpoint_silence_incomplete_ms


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


def test_practice_call_question_hands_over_faster():
    from app.config import settings
    from app.pipeline.turn import silence_budget_ms
    q = silence_budget_ms("सर, आपका बिज़नेस कैसा चल रहा है?", "हाँ बोलो", human_is_pitching=True)
    st = silence_budget_ms("हमारे बेसिक प्लान में तीस बायलीड्स मिलती हैं", "हाँ बोलो", human_is_pitching=True)
    assert st == settings.endpoint_silence_pitch_ms
    assert q == settings.endpoint_silence_question_ms                     # detector: p(done) 1.0 on this question
