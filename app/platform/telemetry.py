"""OpenTelemetry: one trace per call, one span per agent reply, one span per stage; metrics for dashboards and alerts.

Built AFTER the call from the timings the session already records, so tracing adds nothing to a live reply. Off unless
OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. http://localhost:4318, the collector in deploy/observability/).

Trace shape (span start/end are the real wall-clock times, reconstructed from the turn trace):
  call  <agent> (call.id, call.channel, agent.id/version, business.id, providers, outcome)
    turn n   caller's last voice -> reply heard (or sent)        attributes: interrupted, overlap, measured_at_ear
      endpoint   last voice -> turn committed
      stt_final  last voice -> final transcript
      llm        committed -> first model token
      tts        first token -> first audio sent
      line       first audio sent -> heard at the ear (when the line reported playback)
Metrics (OTLP, exported to Prometheus by the collector):
  asha.reply.latency (histogram, ms; attribute measured=at_ear|sent), asha.stage.latency (histogram, ms; stage),
  asha.calls (counter; channel, mode, outcome), asha.events (counter; kind = fallback, cut_in, barge_in, error...)
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("telemetry")
# 100 ms steps around the 800 ms / 1.5 s targets (the SDK default jumps 750 -> 1000 -> 2500)
LATENCY_BUCKETS_MS = [50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 6000, 10000]
_state: dict = {}
COUNTED_EVENTS = {"llm_fallback": "fallback", "premature_endpoint": "cut_in", "barge_in": "barge_in", "error": "error",
                  "latency_guard": "latency_guard", "guard_ungrounded": "guard", "guard_unapproved_claim": "guard",
                  "handoff": "handoff", "whatsapp": "whatsapp", "meeting_booked": "meeting_booked"}


def enabled() -> bool:
    return bool(_state.get("tracer"))


def init(tracer_provider=None, meter_provider=None) -> bool:
    """Set up exporters once. Tests pass in-memory providers; production reads the OTLP endpoint from the environment."""
    if _state.get("tracer"):
        return True
    if tracer_provider is None and not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    try:
        from opentelemetry.sdk.resources import Resource
        import uuid
        # service.instance.id: every process (app run, worker, backfill) is its own series, so totals from several runs
        # add up in the dashboard instead of one run's counters overwriting another's
        res = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "asha-voice"),
                               "service.instance.id": uuid.uuid4().hex[:12],
                               "deployment.environment": os.getenv("ENVIRONMENT", "dev")})
        if tracer_provider is None:
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            tracer_provider = TracerProvider(resource=res)
            tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
            meter_provider = MeterProvider(resource=res, metric_readers=[
                PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=15000)],
                views=[View(instrument_name=n, aggregation=ExplicitBucketHistogramAggregation(LATENCY_BUCKETS_MS))
                       for n in ("asha.reply.latency", "asha.stage.latency")])     # histograms only, not the counters
        meter = meter_provider.get_meter("asha-voice")
        _state.update(tracer=tracer_provider.get_tracer("asha-voice"), tp=tracer_provider, mp=meter_provider,
                      reply=meter.create_histogram("asha.reply.latency", unit="ms",
                                                   description="caller stops -> reply audible (at_ear) or sent"),
                      stage=meter.create_histogram("asha.stage.latency", unit="ms", description="per pipeline stage"),
                      calls=meter.create_counter("asha.calls", description="finished calls"),
                      events=meter.create_counter("asha.events", description="notable call events"))
        log.info("telemetry on: %s", os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "in-process"))
        return True
    except Exception as e:                                       # telemetry must never take a call down
        log.warning("telemetry off: %s", e)
        return False


def _ns(t: float) -> int:
    return int(t * 1e9)


def stages(m: dict) -> list[tuple[str, float, float]]:
    """(name, start_ms, end_ms) relative to the caller's last voice, for the stages this turn has timings for."""
    out = []
    if m.get("commit_ms") is not None:
        out.append(("endpoint", 0.0, m["commit_ms"]))
    if m.get("stt_final_ms") is not None:
        out.append(("stt_final", 0.0, m["stt_final_ms"]))
    if m.get("commit_ms") is not None and m.get("first_token_ms") is not None:
        out.append(("llm", m["commit_ms"], m["first_token_ms"]))
    if m.get("first_token_ms") is not None and m.get("first_audio_ms") is not None:
        out.append(("tts", m["first_token_ms"], m["first_audio_ms"]))
    if m.get("first_audio_ms") is not None and m.get("client_v2v_ms") is not None:
        out.append(("line", m["first_audio_ms"], m["client_v2v_ms"]))
    return [(n, a, b) for n, a, b in out if b >= a]


def emit_call(rec: dict, started_at: float) -> int:
    """Export one finished call (its record) as a trace + metrics. Returns the number of turn spans."""
    if not enabled():
        return 0
    try:
        from opentelemetry import trace
        tr = _state["tracer"]
        from app.analysis.callmetrics import channel as _channel
        channel = _channel(rec)                                  # phone | webrtc | web | simulator
        outcome = (rec.get("slots") or {}).get("outcome") or next(
            (e.get("reason") for e in rec.get("events") or [] if e.get("kind") == "call_ended"), "") or "ended"
        attrs = {"call.id": rec.get("call_id", ""), "call.channel": channel, "call.transport": rec.get("transport") or "",
                 "call.mode": rec.get("mode", ""),
                 "agent.id": rec.get("agent_id") or "", "agent.version": int(rec.get("agent_version") or 0),
                 "business.id": rec.get("business_id") or "", "call.duration_s": float(rec.get("duration_s") or 0),
                 "call.outcome": str(outcome)}
        for k, v in (rec.get("providers") or {}).items():
            attrs[f"provider.{k}"] = str(v)
        end = started_at + float(rec.get("duration_s") or 0)
        root = tr.start_span(f"call {rec.get('mode', '')}", start_time=_ns(started_at), attributes=attrs)
        ctx = trace.set_span_in_context(root)
        n = 0
        for m in rec.get("metrics") or []:
            if m.get("at_s") is None:
                continue
            t0 = started_at + float(m["at_s"])
            heard = m.get("client_v2v_ms")
            total = heard if heard is not None else (m.get("first_audio_ms") or m.get("voice_to_voice_ms"))
            if not total:
                continue
            ta = {"turn.n": int(m.get("turn") or 0), "turn.interrupted": bool(m.get("interrupted")),
                  "turn.overlap": bool(m.get("overlap")), "turn.measured_at_ear": heard is not None,
                  "turn.speculative": bool(m.get("speculative")), "turn.latency_ms": float(total),
                  "turn.model": str(m.get("model") or "")}
            ts = tr.start_span(f"turn {m.get('turn')}", context=ctx, start_time=_ns(t0), attributes=ta)
            tctx = trace.set_span_in_context(ts)
            for name, a, b in stages(m):
                tr.start_span(name, context=tctx, start_time=_ns(t0 + a / 1000),
                              attributes={"stage.ms": float(b - a)}).end(end_time=_ns(t0 + b / 1000))
                if not m.get("overlap"):
                    _state["stage"].record(b - a, {"stage": name, "channel": channel})
            ts.end(end_time=_ns(t0 + total / 1000))
            if not m.get("overlap"):
                _state["reply"].record(float(total), {"measured": "at_ear" if heard is not None else "sent", "channel": channel,
                                                      "mode": rec.get("mode", ""), "model": str(m.get("model") or "unknown")})
            n += 1
        for e in rec.get("events") or []:
            kind = COUNTED_EVENTS.get(e.get("kind"))
            if kind:
                root.add_event(e["kind"], {"t_s": float(e.get("t") or 0), "detail": str(e.get("detail") or "")[:200]},
                               timestamp=_ns(started_at + float(e.get("t") or 0)))
                _state["events"].add(1, {"kind": kind, "channel": channel})
        _state["calls"].add(1, {"channel": channel, "mode": rec.get("mode", ""), "outcome": str(outcome)})
        root.end(end_time=_ns(end))
        return n
    except Exception as e:
        log.warning("could not export call %s: %s", rec.get("call_id"), e)
        return 0


def shutdown():
    for k in ("tp", "mp"):
        try:
            _state[k].shutdown()
        except Exception:
            pass
