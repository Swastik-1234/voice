from app.agent.playbooks import call_ending_tags, make_playbook, normalize_tags
from app.agent.state import grounded_quantity, hints_for_turn
from app.pipeline.session import ABUSE, FASTER, HANGUP, SLOWER, CallSession

READBACK = "तो 2,500 मीटर पीवीसी पाइप, सही है?"


TRACKER_LINES = ("LEAD FORM", "NEXT STEP", "SETTLED", "Ask at most ONE", "Keep it to about 12 words")


def extra(pb, text, conf, last=""):
    """The safety hints only (line 0 is the slot JSON; the lead form's lines are tested in test_tracker.py)."""
    return "\n".join(l for l in hints_for_turn(pb, text, conf, 0, last).split("\n")[1:] if not l.startswith(TRACKER_LINES))


def test_negation_guard_on_readback():
    pb = make_playbook("buyer_qualification", "PVC Pipe")
    assert "NO to your read-back" in extra(pb, "नहीं, पंद्रह सौ", 0.9, READBACK)
    assert "may have been 'नहीं'" in extra(pb, "हां", 0.55, READBACK)
    assert "may have been" not in extra(pb, "हां", 0.9, READBACK)
    assert extra(pb, "हां सही है", 0.6, READBACK) == ""


def test_repeat_counts_as_confirmation():
    from app.agent.state import commit_turn
    pb = make_playbook("buyer_qualification", "PVC Pipe")
    commit_turn(pb, "बीस मीटर चाहिए", "कितने मीटर चाहिए?")
    h = hints_for_turn(pb, "बीस", 0.7, 0, "ठीक है, और कुछ?")
    assert "quantity: 20 meter [confirmed]" in h and "Speech recognition confidence was low" not in h


def test_grounding_readback_plus_yes():
    h = [{"role": "user", "content": "Dehai haza meter"}, {"role": "assistant", "content": "2,500 मीटर, सही है?"},
         {"role": "user", "content": "हां सही है"}]
    assert grounded_quantity({"value": 2500}, h)
    assert not grounded_quantity({"value": 1500}, h)


def test_tags():
    assert normalize_tags("मैं काम में हूँ। ENDCALL").endswith("[[END_CALL]]")
    assert call_ending_tags("ये plan मेरे लिए कैसे काम करेगा?", ["FOLLOW_UP"]) == []
    assert call_ending_tags("कपड़ा का काम है, जल्दी बोलो।", ["END_CALL"]) == []        # no closing words
    assert call_ending_tags("अच्छा, फोन रखता हूँ।", ["END_CALL"]) == ["END_CALL"]
    assert call_ending_tags("ठीक है, कल 6 बजे मिलते हैं?", ["MEETING_BOOKED"]) == ["MEETING_BOOKED"]


def test_intent_regexes():
    assert HANGUP.search("Call cut कीजिए.") and HANGUP.search("ठीक है, रखो फिर.")
    assert not HANGUP.search("ये बात ध्यान में रखिए") and not HANGUP.search("सबसे पहले बायर चाहिए")
    assert ABUSE.search("tu chutiya hai kya") and not ABUSE.search("मेरा साला भी ये बिज़नेस करता है")
    assert FASTER.search("आप अपनी बोलने की speed थोड़ा बढ़ा सकते") and SLOWER.search("थोड़ा धीरे बोलिए")


def test_output_guards():
    s = CallSession.__new__(CallSession)
    s.pb, s.history = make_playbook("buyer_qualification", "PVC Pipe"), [{"role": "user", "content": "Dehai haza meter"}]
    assert s._guard("ठीक है, 100 मीटर नोट कर लिया।")                   # stated, never heard -> blocked
    assert s._guard("2,500 मीटर, सही है?") is None                       # asking to confirm is allowed
    s.pb = make_playbook("seller_pitch", "Ramesh ji")
    assert s._guard("कस्टम मिनी प्लान का सालाना खर्च 30,000 रुपये होगा।")
    assert s._guard("जी, आपका पेमेंट मिल गया है।")
    assert s._guard("प्लान 2,999 रुपये महीने का है।") is None


def test_long_call_context_is_bounded_and_cache_friendly():
    from app.agent.state import WINDOW_STEP, build_messages
    system = {"role": "system", "content": "PERSONA PROMPT " * 200}
    hist, sizes, prefixes = [system], [], []
    for i in range(80):                                   # a 40-exchange (~15 minute) call
        hist.append({"role": "user", "content": f"caller turn {i}: मुझे पाँच सौ पीस चाहिए, दिल्ली में " * 2})
        msgs = build_messages(hist, "hint")
        sizes.append(sum(len(m["content"]) for m in msgs))
        prefixes.append(msgs[0]["content"])
        hist.append({"role": "assistant", "content": f"agent turn {i}: जी, नोट कर लिया। और कुछ?"})
    assert max(sizes[40:]) < 2.2 * sizes[20], sizes        # grows in steps, not without bound
    assert sizes[-1] < sizes[39] * 1.6
    # the prefix (system + digest) changes only every WINDOW_STEP messages, so prompt caches keep hitting
    changes = sum(1 for a, b in zip(prefixes, prefixes[1:]) if a != b)
    assert changes <= (80 * 2) // WINDOW_STEP + 1
    # the oldest facts survive in the digest
    msgs = build_messages(hist, "hint")
    assert "caller turn 0" in msgs[0]["content"] and any(m["content"].startswith("caller turn 79") for m in msgs[1:])
    assert not any(m["content"].startswith("caller turn 0") for m in msgs[1:])
