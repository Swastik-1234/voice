"""CallSession end to end with fake providers: commit a turn, reply, cap, hang-up, and grounding guard."""
import asyncio

from app.agent.playbooks import make_playbook
from app.pipeline.session import MAX_REPLY_CHARS, CallSession
from app.providers.base import TranscriptEvent
from tests.fakes import FakeLLM, FakeSTT, FakeTTS


def make(mode, scenario, llm):
    sent = []

    async def send_json(d):
        sent.append(d)

    async def send_audio(b): ...
    s = CallSession(make_playbook(mode, scenario), lambda cb, keyterms=None: FakeSTT(cb), FakeTTS(), llm,
                    send_json, send_audio, state_llm=None)
    return s, sent


async def say(s, text):
    await s._on_transcript(TranscriptEvent(text=text, is_final=True, confidence=0.95))
    s.last_voice = s.now() - 2.0                                  # the caller has been quiet for 2 s
    s.last_text_change = s.now() - 2.0
    await s._tick()
    if s.reply_task:
        await asyncio.wait_for(s.reply_task, 5)


def spoken(sent):
    return [d["text"] for d in sent if d.get("type") == "agent_text"]


def test_turn_reply_and_length_cap():
    async def run():
        long = "ठीक है। " + "हमारे पास बहुत सारे फायदे हैं और ये प्लान आपके लिए बहुत अच्छा रहेगा। " * 6
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM(long))
        s.state = "listening"
        await say(s, "हां मुझे पीवीसी पाइप चाहिए")
        out = spoken(sent)[-1]
        assert out and len(out) <= MAX_REPLY_CHARS + 80        # stopped after the sentence crossing the cap
    asyncio.run(run())


def test_agent_asks_one_question_and_never_answers_for_the_caller():
    async def run():
        mono = "ठीक है। कितने मीटर चाहिए?500 मीटर?Theek hai, 500 meter, sahi?Delivery city kaunsa hai?"
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM(mono))
        s.state = "listening"
        await say(s, "हां मुझे पीवीसी पाइप चाहिए")
        out = spoken(sent)[-1]
        assert out.strip().endswith("कितने मीटर चाहिए?") and "500" not in out, out
    asyncio.run(run())


def test_caller_hangup_gets_one_goodbye():
    async def run():
        llm = FakeLLM("ये संदेश कभी नहीं बोला जाना चाहिए।")
        s, sent = make("seller_pitch", "Ramesh ji", llm)
        s.state = "listening"
        await say(s, "अभी call cut कीजिए")
        assert "धन्यवाद" in spoken(sent)[-1] or "थैंक" in spoken(sent)[-1]
        assert llm.calls == []                                   # no LLM call for a hang-up
        assert s.pending_tags == ["END_CALL"]
    asyncio.run(run())


def test_ungrounded_quantity_is_not_spoken():
    async def run():
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("ठीक है, 100 मीटर नोट कर लिया।"))
        s.state = "listening"
        await say(s, "Dehai haza meter")
        assert "100 मीटर" not in spoken(sent)[-1]
    asyncio.run(run())


def test_wrap_up_hint_near_time_limit():
    s, _ = make("seller_pitch", "Ramesh ji", FakeLLM())
    s.t0 -= 560                                                  # 9 min 20 s into the call
    assert "WRAP UP" in s._turn_hints("ठीक है", 0.9, 0, [], [])


def test_per_playbook_plan_overrides():
    s, _ = make("trainer", "sunil_angry", FakeLLM())
    b, _ = make("buyer_qualification", "PVC Pipe", FakeLLM())
    assert s.tt.soft_pause_min_speech_ms == 350 and s.silence_timeout_s == 14 and s.max_call_s == 900
    assert b.tt.soft_pause_min_speech_ms == 300 and b.silence_timeout_s == 9
    assert s.config_variant != b.config_variant


def test_repeated_reply_is_regenerated():
    async def run():
        replies = iter(["फिर से इंडियामार्ट? क्या बात है?", "अच्छा, जल्दी बोलो, क्या फायदा है मेरा?"])
        s, sent = make("trainer", "sunil_angry", FakeLLM(fn=lambda m: next(replies)))
        s.state = "listening"
        s.history.append({"role": "assistant", "content": "फिर से इंडियामार्ट? क्या बात है?"})
        await say(s, "हां sir")
        assert "जल्दी बोलो" in spoken(sent)[-1]
    asyncio.run(run())


def test_tag_only_reply_ends_the_call():
    from app.agent.playbooks import call_ending_tags
    assert call_ending_tags("", ["END_CALL"]) == ["END_CALL"]


def test_persona_guard_regenerates_character_break():
    async def run():
        def reply(msgs):                       # first draft breaks character; the retry (with the fix hint) doesn't
            fixed = any("Stay in character" in m["content"] for m in msgs)
            return "देखिए, मैं तो सप्लायर हूँ, फिर से इंडियामार्ट?" if fixed else \
                "मैं एक AI असिस्टेंट हूँ, आप अच्छा कर रहे हैं।"
        llm = FakeLLM(fn=reply)
        s, sent = make("trainer", "sunil_angry", llm)
        s.state = "listening"
        await say(s, "नमस्ते सर, मैं इंडियामार्ट से बोल रहा हूँ")
        out = " ".join(spoken(sent))
        assert "AI" not in out and "असिस्टेंट" not in out
        assert "सप्लायर" in out and len(llm.calls) == 2
    asyncio.run(run())


def test_persona_guard_never_leaves_silence():
    async def run():
        s, sent = make("trainer", "sunil_angry", FakeLLM("मैं एक AI हूँ।"))   # breaks character every time
        s.state = "listening"
        await say(s, "नमस्ते सर")
        assert spoken(sent)[-1] == "अच्छा, बोलिए।"
    asyncio.run(run())


def test_ab_experiment_assigns_an_arm(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "ab_experiment", "barge:soft_pause_min_speech_ms=300|450")
    arms = set()
    for _ in range(40):
        s, _ = make("buyer_qualification", "PVC Pipe", FakeLLM())
        arms.add(s.experiment["arm"])
        assert s.tt.soft_pause_min_speech_ms == {"A": 300, "B": 450}[s.experiment["arm"]]
    assert arms == {"A", "B"}
    monkeypatch.setattr(settings, "ab_experiment", "x:not_a_setting=1|2")
    assert make("buyer_qualification", "PVC Pipe", FakeLLM())[0].experiment is None


def test_mood_changes_voice_pace():
    from app.pipeline.session import mood_pace
    calm = mood_pace(1.2, "angry", {"patience": 70, "interest": 25})
    fed_up = mood_pace(1.2, "angry", {"patience": 20, "interest": 10})
    assert fed_up > calm > 1.2                               # angry talks a bit faster, faster still when fed up
    assert mood_pace(1.2, "confused", {"patience": 70, "interest": 30}) < 1.2
    assert mood_pace(1.45, "busy", {"patience": 10}) == 1.5   # clamped


def test_reply_uses_warm_voice_stream():
    async def run():
        s, sent = make("trainer", "sunil_angry", FakeLLM("हाँ बोलो, क्या है?"))
        s.state = "listening"
        s._open_warm_voice()                                  # the trainee started talking
        await asyncio.sleep(0)
        await say(s, "नमस्ते सर, आपका बिज़नेस कैसा चल रहा है?")
        assert s.metrics[-1].warm_voice
    asyncio.run(run())


def test_ab_experiment_can_switch_drafts(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "ab_experiment", "drafts:speculate=0|1")
    seen = {}
    for _ in range(30):
        s, _ = make("trainer", "sunil_angry", FakeLLM())
        seen[s.experiment["arm"]] = s.speculate
    assert seen == {"A": False, "B": True}


def test_caller_emotion_cues():
    from app.pipeline.session import caller_emotion
    assert caller_emotion("यार कितनी बार कॉल करोगे, फालतू में परेशान मत करो") == "annoyed"
    assert caller_emotion("मुझे समझ नहीं आया, BuyLead का मतलब क्या है?") == "confused"
    assert caller_emotion("जल्दी बोलिए, मेरे पास टाइम नहीं है") == "rushed"
    assert caller_emotion("अरे वाह, ये तो बढ़िया है, बताइए और") == "warm"
    assert caller_emotion("हम पीवीसी पाइप बनाते हैं, इंदौर में") is None
    assert caller_emotion("ठीक है", tracker_sentiment="angry") == "annoyed"      # tracker as backup


def test_pitch_agent_adapts_to_annoyed_caller():
    async def run():
        llm = FakeLLM("माफ़ कीजिए, आपका समय लिया। बस एक मिनट?")
        s, sent = make("seller_pitch", "Ramesh ji", llm)
        s.tts.pace = 1.3                                        # a cloud voice with a pace setting
        s.state = "listening"
        await say(s, "यार कितनी बार कॉल करोगे, फालतू परेशान मत करो")
        assert any("CALLER MOOD: annoyed" in m["content"] for m in llm.calls[-1])
        spoke = [t for t in s.tts.streams if t.texts and not t.cancelled]      # the stream the reply was said on
        assert spoke[-1].pace == 1.2                                 # calmer, slower voice
        ev = [d for d in sent if d.get("type") == "event" and d.get("kind") == "caller_emotion"]
        assert ev and "annoyed" in ev[-1]["detail"]
        await asyncio.sleep(0.9)                                # a new turn, not a continuation (gap 0.8 s)
        s.state = "listening"
        await say(s, "अच्छा ठीक है, बताइए बढ़िया क्या है आपके प्लान में")
        spoke = [t for t in s.tts.streams if t.texts and not t.cancelled]
        assert s.caller_emotion == "warm" and spoke[-1].pace == 1.34
    asyncio.run(run())


def test_hurry_is_a_mood_not_a_speed_request():
    from app.pipeline.session import FASTER, caller_emotion
    assert not FASTER.search("जल्दी बोलिए मेरे पास time नहीं है")
    assert caller_emotion("जल्दी बोलिए मेरे पास time नहीं है") == "rushed"
    assert FASTER.search("थोड़ा तेज़ बोलिए") and FASTER.search("speed increase कीजिए")


def test_repeat_guard_sees_past_a_short_ack():
    async def run():
        same = "जी, तो 30 मीटर पीवीसी पाइप, यह कन्फर्म है ना?"
        def reply(msgs):
            return "जी, डिलीवरी किस शहर में करानी है?" if any("about to repeat" in m["content"] for m in msgs) else same
        llm = FakeLLM(fn=reply)
        s, sent = make("buyer_qualification", "PVC Pipe", llm)
        s.history.append({"role": "assistant", "content": same})
        s.state = "listening"
        await say(s, "हां")
        out = spoken(sent)[-1]
        assert "डिलीवरी" in out and "कन्फर्म" not in out and len(llm.calls) == 2
    asyncio.run(run())


def test_tag_fragments_are_never_spoken():
    async def run():
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("जी, थैंक यू। आपका दिन अच्छा बीते। ]]"))
        s.state = "listening"
        await say(s, "ओके")
        assert "]" not in " ".join(spoken(sent))
    asyncio.run(run())


def test_hold_state_waits_only_for_a_reason():
    from app.pipeline.turn import hold_state
    assert hold_state("मुझे वो... अं", "कितने मीटर चाहिए?") == "thinking"
    assert hold_state("देखिए बात ये है कि", "जी, बताइए।") == "thinking"
    assert hold_state("एक मिनट रुकिए", "कब तक चाहिए?") == "request"
    for done in ("बीस मीटर", "हां", "बस इतना ही", "मतलब, पांच सौ मीटर चाहिए", "हां सही है"):
        assert hold_state(done, "कितने मीटर चाहिए?") is None, done


def test_caller_holding_the_floor_gets_a_nudge_not_an_answer():
    async def run():
        from app.providers.base import TranscriptEvent
        llm = FakeLLM("जी, तो 500 मीटर, सही है?")
        s, sent = make("buyer_qualification", "PVC Pipe", llm)
        s.nudges = {"जी, बोलिए…": b"\x00\x01" * 2400, "हम्म, जी?": b"\x00\x01" * 2400}
        s.state = "listening"
        await s._on_transcript(TranscriptEvent(text="मुझे वो... अं", is_final=True, confidence=0.95))
        s.last_voice = s.last_text_change = s.now() - 1.2          # 1.2 s of silence: v2 would have answered by now
        await s._tick()
        assert s.reply_task is None and llm.calls == []
        s.last_voice = s.last_text_change = s.now() - 2.5          # 2.5 s: one nudge, still no answer
        await s._tick()
        assert any(d.get("kind") == "hold_floor" for d in sent) and s.reply_task is None
        await s._on_transcript(TranscriptEvent(text="पांच सौ मीटर चाहिए", is_final=True, confidence=0.95))
        s.last_voice = s.last_text_change = s.now() - 2.0          # the caller finished the thought
        await s._tick()
        await asyncio.wait_for(s.reply_task, 5)
        assert llm.calls and "पांच सौ मीटर" in llm.calls[-1][-1]["content"]   # ONE turn, the whole thought
    asyncio.run(run())


def test_hold_request_is_acknowledged_at_once():
    async def run():
        from app.providers.base import TranscriptEvent
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("जी।"))
        s.nudges = {"जी, आराम से।": b"\x00\x01" * 2400}
        s.state = "listening"
        await s._on_transcript(TranscriptEvent(text="एक मिनट रुकिए", is_final=True, confidence=0.95))
        s.last_voice = s.last_text_change = s.now() - 0.5
        await s._tick()
        ev = [d for d in sent if d.get("kind") == "hold_floor"]
        assert ev and "request" in ev[-1]["detail"] and "आराम से" in ev[-1]["detail"] and s.reply_task is None
        s.last_voice = s.last_text_change = s.now() - 6.0          # still inside the 12 s allowance
        await s._tick()
        assert s.reply_task is None
    asyncio.run(run())


def test_latency_guard_fills_dead_air():
    async def run():
        class SlowLLM(FakeLLM):
            async def stream(self, messages, **kw):
                await asyncio.sleep(1.6)                      # the brain is late (backup model, slow vendor)
                async for t in super().stream(messages, **kw):
                    yield t
        s, sent = make("buyer_qualification", "PVC Pipe", SlowLLM("जी, 10 किलो, सही है?"))
        s.fillers = {"जी,": b"\x00\x01" * 2400}
        s.state = "listening"
        await say(s, "दस किलो चाहिए")
        assert any(d.get("kind") == "latency_guard" for d in sent)
    asyncio.run(run())


def test_hold_request_only_at_the_end():
    from app.pipeline.turn import hold_state
    assert hold_state("एक 2nd रुकिए.", "जी, बताइए।") == "request"
    assert hold_state("अरे रुकिए. मुझे यह चाहिए इंदौर में.", "जी, बताइए।") is None


def test_tag_only_reply_after_the_acknowledgement_still_speaks():
    """The caller asks for a human; the instant "जी," plays; the model answers with only [[HANDOFF]]. The "जी," is not
    an answer: the caller must still hear the handoff line (it used to end in silence after "जी,")."""
    async def run():
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("[[HANDOFF]]"))
        s.state = "listening"
        s.speculate = False                                  # the instant "जी," plays only when no draft is running
        s.fillers = {"जी,": b"\x00\x00" * 2400}
        import random
        random.seed(1)
        orig = random.random
        random.random = lambda: 0.9                                  # always acknowledge
        try:
            await say(s, "मुझे किसी इंसान से बात करनी है, बॉट से नहीं")
        finally:
            random.random = orig
        assert s.filler_played == "जी,"
        out = " ".join(spoken(sent))
        assert len(out.replace("जी,", "").strip()) > 5, out          # a real handoff line, not just "जी,"
        assert "HANDOFF" in s.pending_tags
    asyncio.run(run())


def test_no_eager_acknowledgement_in_front_of_a_drafted_reply():
    # a "जी," before the commit queued the real reply behind it (client_v2v inflated); with a draft running it waits
    async def run():
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("जी, कितने मीटर चाहिए?"))
        s.state = "listening"
        s.fillers = {"जी,": b"\x00\x00" * 2400}
        import random
        orig = random.random
        random.random = lambda: 0.9
        try:
            await say(s, "मुझे चार इंच का पीवीसी पाइप चाहिए")
        finally:
            random.random = orig
        assert s.metrics[-1].speculative and not s.metrics[-1].ack_ms
    asyncio.run(run())


def test_a_drafted_reply_plays_audio_synthesised_during_the_silence():
    # model + voice first-audio (~300 + ~500 ms on Sarvam) were on the critical path even of drafted turns
    async def run():
        from app.pipeline.session import PrefetchedVoice
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("जी, समझ गई। कितने मीटर चाहिए?"))
        s.voice_needs_sentences = True                           # Bulbul rules: the first phrase goes out alone
        s.state = "listening"
        text = "मुझे चार इंच का पीवीसी पाइप चाहिए"
        await s._on_transcript(TranscriptEvent(text=text, is_final=True, confidence=0.95))
        s.last_voice = s.last_text_change = s.now() - 0.3
        await s._maybe_speculate(text, 300, 200)
        for _ in range(50):
            if s.spec and isinstance(s.spec.get("voice"), PrefetchedVoice) and s.spec["voice"].chunks:
                break
            await asyncio.sleep(0.01)
        pre = s.spec["voice"]
        assert pre.text == "जी, समझ गई। " and pre.chunks                 # audio ready before the turn is committed
        s.last_voice = s.last_text_change = s.now() - 2.0
        await s._tick()
        await asyncio.wait_for(s.reply_task, 5)
        m = s.metrics[-1]
        assert m.speculative and m.prefetched_ms is not None
        assert pre.stream.texts[0] == "जी, समझ गई। " and "मीटर" in "".join(pre.stream.texts)   # the rest followed on it
        assert "कितने मीटर चाहिए" in spoken(sent)[-1]
    asyncio.run(run())


def test_a_prefetched_voice_for_other_words_is_never_played():
    async def run():
        s, sent = make("buyer_qualification", "PVC Pipe", FakeLLM("जी, समझ गई। कितने मीटर चाहिए?"))
        s.voice_needs_sentences = True
        s.state = "listening"
        await s._on_transcript(TranscriptEvent(text="मुझे चार इंच का", is_final=True, confidence=0.95))
        s.last_voice = s.last_text_change = s.now() - 0.3
        await s._maybe_speculate("मुझे चार इंच का", 300, 200)
        for _ in range(50):
            if s.spec and s.spec.get("voice"):
                break
            await asyncio.sleep(0.01)
        old = s.spec["voice"]
        await say(s, "पीवीसी पाइप चाहिए")                  # more words: that draft (and its audio) is discarded
        await asyncio.sleep(0.05)
        assert old.stream.cancelled                                   # the stale audio was closed, never played
        assert "कितने मीटर चाहिए" in spoken(sent)[-1]
    asyncio.run(run())


def test_the_first_phrase_is_not_stuck_behind_an_early_comma():
    # on Bulbul a reply opening "जी, …" used to be spoken only after the model had finished the whole reply
    from app.pipeline.session import first_phrase, phrase_end
    assert phrase_end("जी, समझ गई। कितने मीटर?", 8).group(0).startswith("।")
    assert first_phrase("जी, समझ गई। कितने", True) == "जी, समझ गई। "
    assert first_phrase("जी, समझ", True) is None and first_phrase("[[HANDOFF]]", True) is None
