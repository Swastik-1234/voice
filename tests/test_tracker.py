"""The lead form kept by code (app/agent/tracker.py): one test per bookkeeping error seen on live calls, plus the
policy order. Pure functions, no LLM."""
from app.agent import tracker as T
from app.agent.entities import extract_range
from app.agent.playbooks import make_playbook
from app.agent.state import commit_turn, hints_for_turn


CITY = {"PVC Pipe": "Indore", "Industrial Sewing Machine": "Ludhiana", "TMT Bar": "Nagpur"}


def pb_for(product):
    return make_playbook("buyer_qualification", {"buyer_name": "Test ji", "city": CITY[product], "searched": product,
                                                 "enquiry": product.lower()})


def say(pb, caller, agent):
    commit_turn(pb, caller, agent)
    return pb.lead


def step(pb):
    return T.next_step(pb.lead)[0]


def test_sewing_machines_never_get_a_unit_question():
    # live call 172225: "जी, 35। पर यूनिट क्या है, पीस हैं या मशीनें?"
    pb = pb_for("Industrial Sewing Machine")
    st = say(pb, "35 चाहिए", "कितनी मशीनें चाहिए?")
    assert st["quantity"]["value"] == {"value": 35.0, "unit": "piece"} and step(pb) == "readback_quantity"
    assert T.extract_quantities("पाँच मशीन")[0]["unit"] == "piece"


def test_quantity_is_read_back_once_then_never_again():
    # live calls: the quantity was confirmed, then confirmed again at the close
    pb = pb_for("PVC Pipe")
    say(pb, "2500 मीटर", "कितने मीटर चाहिए?")
    assert step(pb) == "readback_quantity"
    st = say(pb, "हाँ जी", "तो 2500 मीटर, सही है?")
    assert st["quantity"]["status"] == "confirmed" and "quantity" in T.settled(st)
    assert step(pb) not in ("readback_quantity", "ask_quantity", "ask_unit")
    d = T.directive(st)
    assert "SETTLED" in d and "quantity" in d.split("SETTLED")[1]
    assert pb.slots["confirmed_quantity"] is True and pb.slots["quantity"] == {"value": 2500.0, "unit": "meter"}


def test_a_readback_the_caller_lets_pass_is_not_asked_again():
    pb = pb_for("PVC Pipe")
    say(pb, "500 मीटर", "कितने मीटर?")
    say(pb, "दिल्ली में", "500 मीटर, सही है? और डिलीवरी किस शहर में?")      # answered the next question instead
    assert step(pb) != "readback_quantity" and pb.slots["confirmed_quantity"]


def test_no_to_the_readback_clears_the_quantity_and_asks_again():
    pb = pb_for("PVC Pipe")
    say(pb, "1500 मीटर", "कितने मीटर?")
    st = say(pb, "नहीं", "1500 मीटर, सही है?")
    assert st["quantity"]["value"] is None and step(pb) == "ask_quantity"
    st = say(pb, "नहीं, 2500", "2500 मीटर, सही है?")       # the corrected number keeps the unit
    assert st["quantity"]["value"]["unit"] == "meter"


def test_a_range_stays_a_range():
    # live call: "कम से कम आपको सौ से दो सौ kg" became one number
    assert extract_range("100-200 kg") == {"value": 100.0, "max": 200.0, "unit": "kg"}
    pb = pb_for("TMT Bar")
    st = say(pb, "सौ से दो सौ kg चाहिए", "कितना चाहिए?")
    assert st["quantity"]["value"] == {"value": 100.0, "max": 200.0, "unit": "kg"}
    assert "100-200 kg" in T.directive(st) and "keep BOTH ends" in T.directive(st)
    assert pb.slots["quantity"] == {"value": 100.0, "max": 200.0, "unit": "kg"}


def test_a_settled_quantity_is_not_asked_again_and_a_new_number_is_a_conflict():
    # live call: the quantity was asked again after it had been given
    pb = pb_for("PVC Pipe")
    say(pb, "500 मीटर", "कितने मीटर?")
    say(pb, "हाँ", "500 मीटर, सही है?")
    st = say(pb, "दिल्ली में", "डिलीवरी किस शहर में?")
    assert st["quantity"]["status"] == "confirmed" and step(pb) != "ask_quantity"
    st = say(pb, "800 मीटर", "कब तक चाहिए?")
    assert st["quantity"]["status"] == "conflict" and step(pb) == "resolve_quantity"
    st = say(pb, "800 मीटर ही", "500 या 800 मीटर, कौन सा सही है?")
    assert st["quantity"]["status"] == "confirmed" and st["quantity"]["value"]["value"] == 800


def test_policy_order_and_close():
    pb = pb_for("PVC Pipe")
    assert step(pb) == "ask_spec"                               # product known from the enquiry
    say(pb, "हाँ जी बोलिए", "आपने PVC पाइप के लिए इन्क्वायरी की थी, दो मिनट बात कर सकते हैं?")
    assert pb.lead["product"]["status"] == "confirmed"
    say(pb, "चार इंच", "कौन सा diameter चाहिए?")
    say(pb, "छह kg वाला", "और pressure class कितना?")
    assert step(pb) == "ask_quantity"
    say(pb, "2500 मीटर", "कितने मीटर चाहिए?")
    say(pb, "हाँ", "2500 मीटर, सही है?")
    assert step(pb) == "ask_city"
    say(pb, "हाँ जी", "डिलीवरी इंदौर में ही चाहिए?")
    assert pb.lead["city"]["status"] == "confirmed", pb.lead["city"]
    assert step(pb) == "ask_timeline"
    say(pb, "अगले हफ्ते तक", "कब तक चाहिए?")
    assert step(pb) == "ask_purpose"
    say(pb, "अपनी साइट के लिए", "खुद के इस्तेमाल के लिए है या रीसेल?")
    assert pb.lead["purpose"]["value"] == "own_use" and step(pb) == "close"
    assert "[[END_CALL]]" in T.next_step(pb.lead)[1] and "not a question" in T.next_step(pb.lead)[1]


def test_hints_are_pure_and_extractor_cannot_override_the_callers_words():
    pb = pb_for("PVC Pipe")
    before = repr(pb.lead)
    h1 = hints_for_turn(pb, "2500 मीटर", 0.9, 0, "कितने मीटर?")
    h2 = hints_for_turn(pb, "2500 मीटर", 0.9, 0, "कितने मीटर?")
    assert h1 == h2 and repr(pb.lead) == before and "NEXT STEP (readback_quantity)" in h1
    say(pb, "2500 मीटर", "कितने मीटर?")
    pb.lead = T.merge_extractor(pb.lead, {"quantity": {"value": 1500, "unit": "meter"}, "timeline": "next week"})
    pb.slots = T.to_slots(pb.lead, pb.slots)
    assert pb.slots["quantity"]["value"] == 2500 and pb.slots["timeline"] == "next week"
    assert pb.lead["timeline"]["status"] == "heard"


def test_topics():
    assert T.topics("ठीक है। कितने पीस चाहिए?") == {"quantity"}
    assert T.topics("तो 35 पीस, सही है?") == {"readback"}
    assert "city" in T.topics("डिलीवरी किस शहर में चाहिए?")
    assert T.topics("ठीक है, नोट कर लिया।") == set()


def test_self_correction_takes_the_last_number():
    # gym: "पचास? 150 पीस" was captured as 50
    pb = pb_for("Industrial Sewing Machine")
    assert say(pb, "पचास? 150 पीस", "कितनी मशीनें चाहिए?")["quantity"]["value"] == {"value": 150.0, "unit": "piece"}
    pb = pb_for("PVC Pipe")
    assert say(pb, "1500 नहीं, 2500 मीटर", "कितने मीटर?")["quantity"]["value"]["value"] == 2500


def test_extractor_fills_a_quantity_our_parser_missed():
    pb = pb_for("PVC Pipe")
    say(pb, "पचहत्तर सौ के आसपास", "कितने मीटर?")
    pb.lead["quantity"]["value"] = None                  # pretend the parser missed it
    pb.lead = T.merge_extractor(pb.lead, {"quantity": {"value": 7500, "unit": "meters"}})
    assert pb.lead["quantity"]["value"] == {"value": 7500.0, "unit": "meter"} and pb.lead["quantity"]["status"] == "heard"
    assert T.next_step(pb.lead)[0] == "readback_quantity"


def test_a_devanagari_spec_question_and_an_impossible_unit():
    # live call 2026-12-07: "डायमीटर कितना चाहिए?" -> "12 12." became the quantity, and "पीस" was accepted for TMT bars
    pb = pb_for("TMT Bar")
    st = say(pb, "12 12.", "जी, बताइए। TMT बार का डायमीटर कितना चाहिए?")
    assert st["quantity"]["value"] is None and st["specs"]["asked"] == 1
    st = say(pb, "बारह पीस", "कितना चाहिए?")
    assert st["quantity"]["value"] == {"value": 12.0, "unit": None} and T.next_step(st)[0] == "ask_unit"


def test_live_call_163749_lead_form_follows_the_callers_words():
    # live call 20261207-163749 (WebRTC): the form ended as "LED Panel Light, corugated box, 10 pieces, Ludhiana,
    # own_use" for a lockstitch overhead machine, one piece, to Rourkela, for resale. Every turn below is verbatim.
    pb = pb_for("Industrial Sewing Machine")
    say(pb, "Flat lock नहीं चाहिए बस lock stitcher overhead कर दीजिए. सबके एक एक piece.", "कितनी पीस मशीन")
    # refusing the enquiry's city while naming the right one (STT split राउरकेला into two words)
    st = say(pb, "लुधियाना में नहीं चाहिए मुझे तो राउर किला में चाहिए आप थोड़ा fast बोलिए ना",
             "जी। डिलीवरी लुधियाना में चाहिए, सही?")
    assert st["city"]["value"] == "Rourkela" and st["city"]["status"] == "confirmed"
    # a sentence that merely contains "का" must not switch the product to "गत्ते का डिब्बा" (Corrugated Box)
    st = say(pb, "लुधियाना में नहीं करनी है रावरकेला, उड़ीसा का रावरकेला शहर में करना है.", "डिलीवरी लुधियाना में ही करनी है?")
    assert st["product"]["value"] == "Industrial Sewing Machine" and st["city"]["value"] == "Rourkela"
    # "दस दिन के अंदर" is when, not how many
    st = say(pb, "Maybe अगले महीने या फिर आप अगर दस दिन के अंदर भी करा दोगे तो भी सही रहेगा.", "आपको ये कब तक चाहिए?")
    assert st["quantity"]["value"] == {"value": 1.0, "unit": "piece"} and st["timeline"]["status"] == "confirmed"
    # the last mention wins: a rhetorical "खुद के लिए रखकर क्या करूंगा?" is not own use
    st = say(pb, "Resell के लिए. मैं खुद के लिए रखकर क्या ही करूंगा? मैं resale ही करूंगा.",
             "अपने इस्तेमाल के लिए चाहिए या resale के लिए?")
    assert st["purpose"]["value"] == "resale"
    # "Side panel पर ..." names no LED panel light
    st = say(pb, "Side panel पर O news दिखा रहा है.", "सॉरी जी")
    assert st["product"]["value"] == "Industrial Sewing Machine"


def test_a_refused_city_is_cleared_and_never_restored():
    pb = pb_for("Industrial Sewing Machine")
    st = say(pb, "लुधियाना में नहीं चाहिए", "डिलीवरी लुधियाना में चाहिए, सही?")
    assert st["city"]["value"] is None and st["city"]["rejected"] == ["Ludhiana"]
    st = T.merge_extractor(st, {"city": "Ludhiana"})
    assert st["city"]["value"] is None
    st = T.merge_extractor(st, {"city": "Rourkela"})
    assert st["city"] == {**st["city"], "value": "Rourkela", "status": "heard", "src": "extractor"}


def test_product_needs_to_be_named_not_fuzzily_resembled():
    for text, want in [("पीवीसी पाइप चाहिए", ["PVC Pipe"]), ("सरिया चाहिए", ["TMT Bar"]), ("सोलर पैनल चाहिए", ["Solar Panel"]),
                       ("गत्ते का डिब्बा चाहिए", ["Corrugated Box"]), ("corugated box चाहिए", ["Corrugated Box"]),
                       ("बोलने का speed थोड़ा तेज़ कीजिए.", []), ("नहीं और एक बार पूछिए.", []),
                       ("Pologated box यहां से कहां पर आ गया?", []), ("ragging hair और, चाहिए", [])]:
        assert T.named_products(text) == want, text


def test_purpose_corrections_mid_call_and_negations():
    # calls 20261207-164447 / 163749: own_use was confirmed, the caller corrected it unasked, and it stayed own_use
    pb = pb_for("PVC Pipe")
    say(pb, "अपने इस्तेमाल के", "ये अपने इस्तेमाल के लिए चाहिए या resale के लिए?")
    assert pb.lead["purpose"]["value"] == "own_use"
    st = say(pb, "Resell, हां resell के लिए चाहिए, note कर लीजिए उसको.", "जी, और कुछ?")
    assert st["purpose"]["value"] == "resale" and st["purpose"]["status"] == "confirmed"
    pb = pb_for("PVC Pipe")
    st = say(pb, "अपने इस्तेमाल के लिए नहीं, resale के लिए", "जी, बताइए।")
    assert st["purpose"]["value"] == "resale"
    st = say(pb, "मेरी company Indore में है", "जी।")            # a weak cue in passing never overturns it
    assert st["purpose"]["value"] == "resale"
    st = say(pb, "नहीं नहीं अपने इस्तेमाल के लिए चाहिए", "जी।")
    assert st["purpose"]["value"] == "own_use"


def test_a_rating_per_unit_is_not_the_quantity():
    # call 20261207-164447: "2 to 2.5 kilogram per centimeter" (the pressure class) became an order of 2-2.5
    pb = pb_for("PVC Pipe")
    st = say(pb, "2 to 2.5 kilogram per centimeter कीजिए उसको correct करके.", "कितनी मात्रा चाहिए, मीटर या किलो में?")
    assert st["quantity"]["value"] is None
    st = say(pb, "500 मीटर पर discount मिलेगा?", "कितने मीटर चाहिए?")         # "पर" = "on": still the quantity
    assert st["quantity"]["value"] == {"value": 500.0, "unit": "meter"}


def test_live_call_180050_cities_and_timeline():
    # call 20261208-180050: four delivery cities kept as one ("Kolkata"); "कलकत्ता" stored as the TIMELINE ("कल")
    pb = pb_for("PVC Pipe")
    say(pb, "नहीं, इंदौर में नहीं चाहिए.", "जी। delivery Indore में ही चाहिए?")
    st = say(pb, "PAN India as in चाहिए कि, रांची, कलकत्ता,", "जी। delivery किस शहर में चाहिए?")
    assert st["city"]["value"] == "Ranchi, Kolkata" and st["timeline"]["value"] is None
    st = say(pb, "और नागपुर में भी", "जी।")                                   # "भी": one more, not a replacement
    assert st["city"]["value"] == "Ranchi, Kolkata, Nagpur"
    st = say(pb, "नहीं, मुझे सूरत में चाहिए", "जी।")                           # no "भी": a new answer replaces them
    assert st["city"]["value"] == "Surat"
    assert T.TIMELINE.search("कल तक चाहिए") and not T.TIMELINE.search("कलकत्ता में चाहिए")
