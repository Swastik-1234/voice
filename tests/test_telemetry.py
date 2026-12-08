"""One trace per call: call -> turn -> stage spans at the real times, plus latency/stage histograms and event counters
(in-memory exporters, no collector)."""
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.platform import telemetry


def test_call_becomes_a_trace_with_stage_spans_and_metrics(monkeypatch):
    monkeypatch.setattr(telemetry, "_state", {})
    spans, reader = InMemorySpanExporter(), InMemoryMetricReader()
    tp = TracerProvider()
    tp.add_span_processor(SimpleSpanProcessor(spans))
    assert telemetry.init(tp, MeterProvider(metric_readers=[reader]))
    rec = {"call_id": "c1", "mode": "buyer_qualification", "source": "phone", "agent_id": "agt_x", "agent_version": 3,
           "business_id": "biz_indiamart", "duration_s": 60, "providers": {"llm": "sarvam"},
           "metrics": [{"turn": 1, "at_s": 10.0, "endpoint_ms": 200, "commit_ms": 300, "stt_final_ms": 280, "first_token_ms": 550,
                        "first_audio_ms": 900, "client_v2v_ms": 1000},
                       {"turn": 2, "at_s": 20.0, "commit_ms": 250, "first_token_ms": 450, "first_audio_ms": 700},
                       {"turn": 3, "commit_ms": 1}],                          # an old record without at_s: skipped
           "events": [{"t": 15.0, "kind": "barge_in"}, {"t": 21.0, "kind": "llm_fallback"}, {"t": 59.0, "kind": "call_ended",
                                                                                            "reason": "caller_ended"}]}
    assert telemetry.emit_call(rec, started_at=1000.0) == 2
    got = {s.name: s for s in spans.get_finished_spans()}
    root, t1 = got["call buyer_qualification"], got["turn 1"]
    assert root.attributes["call.channel"] == "phone" and root.attributes["agent.version"] == 3
    assert root.attributes["call.outcome"] == "caller_ended" and [e.name for e in root.events] == ["barge_in", "llm_fallback"]
    assert t1.parent.span_id == root.context.span_id and t1.attributes["turn.measured_at_ear"] is True
    assert (t1.start_time, t1.end_time) == (1010 * 10**9, int(1011.0 * 1e9))      # last voice -> heard 1000 ms later
    stage = {s.name: s for s in spans.get_finished_spans() if s.parent and s.parent.span_id == t1.context.span_id}
    assert set(stage) == {"endpoint", "stt_final", "llm", "tts", "line"}
    assert stage["llm"].attributes["stage.ms"] == 250 and stage["line"].attributes["stage.ms"] == 100
    m = {x.name: x for rm in reader.get_metrics_data().resource_metrics for sm in rm.scope_metrics for x in sm.metrics}
    reply = [p for p in m["asha.reply.latency"].data.data_points]
    assert sorted(p.attributes["measured"] for p in reply) == ["at_ear", "sent"]
    kinds = {p.attributes["kind"]: p.value for p in m["asha.events"].data.data_points}
    assert kinds == {"barge_in": 1, "fallback": 1}
    assert m["asha.calls"].data.data_points[0].attributes["outcome"] == "caller_ended"


def test_off_without_an_endpoint(monkeypatch):
    monkeypatch.setattr(telemetry, "_state", {})
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert telemetry.init() is False and telemetry.emit_call({"metrics": []}, 0) == 0
