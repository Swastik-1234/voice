# Platform: agents as data, call workers, event bus (phases 1 + 2)

The single-process trainer became a voice-agent platform shaped like the reference design for phone voice agents
(gateway → session router → pool of stateful call orchestrators → GPU/model pool, with an event bus feeding
eventually-consistent workers). Everything still runs as one command on a laptop; the same code splits into
separate processes for production.

```
 browser ──wss──► GATEWAY (app/server.py)                 Exotel ──wss──► WORKER /exotel/ws   (phone media goes
   │               console + APIs, auth, agents CRUD            control ──► gateway             straight to a worker)
   │               session router (app/platform/router.py)
   │               media proxy (one hop) ──────────────┐
   │                                                    ▼
   │                                CALL WORKER (app/platform/worker.py)   × N, capacity C each
   │                                  CallSession: VAD · STT · turn detector · LLM · TTS · barge-in (unchanged)
   │                                  Tap: client messages → ordered bus events, never waits on the bus
   │                                  end of call → record + WAV to BLOB STORE, publish call.ended
   │                                                    │ publish
   │                                                    ▼
   │                               EVENT BUS (app/platform/bus.py)  stream "calls", consumer groups:
   │                                  db        → calls / call_turns / scorecards   (DATABASE)
   │                                  postcall  → LLM-judge scorecard + second-model audit (×4 in parallel)
   │                                  alerts    → slow turns, model fallbacks, errors, abuse, silent calls
   │◄──── scorecard + audit ── per-call results channel ◄── postcall
   │
   LIVE STATE (app/platform/live.py): worker registry (heartbeat, TTL 15 s), live calls (TTL 30 s)
```

| Piece | Local default (zero setup) | Production |
|---|---|---|
| Database | SQLite `data/platform.db` | Postgres, `DATABASE_URL=postgresql+asyncpg://…` |
| Event bus, live state, worker registry | in-process | Redis Streams, `REDIS_URL=redis://…` |
| Recordings + call records | `data/calls/<id>.json·.wav` (same files the gym and scripts read) | S3 / MinIO, `BLOB_URL=s3://bucket/prefix` |
| Processes | `ROLE=all`: gateway + 1 worker + consumers | `ROLE=gateway`, `python -m app.platform.worker`, `python -m app.platform.consumers` |

`docker compose up --build` starts the production shape (Postgres, Redis, MinIO, 1 gateway, 2 workers,
consumers); `--scale worker=6` adds capacity.

## Phase 1: data

Schema (`app/platform/db.py`): **Business → Agent → AgentVersion**, **PhoneNumber → Agent**, **Call → CallTurn**,
**Scorecard**, **Alert**.

* **Agents are versioned data.** `AgentVersion.config` = persona (the scenario dict the prompt builders take),
  optional voice / opening line overrides, `plan` (per-agent turn-taking and call-limit overrides), and reserved
  `tools` / `knowledge` for phase 5. Saving in the console creates version n+1 and points the agent at it; a call
  records the version it ran; any version can be restored. First boot seeds one agent per built-in persona
  (the old scenario ids still work: `sunil_angry` → `agt_sunil_angry`).
* **Validation before save**: required persona fields per kind, difficulty values, and the config must build a
  playbook and a system prompt, so a bad edit is rejected with a message instead of breaking live calls.
* **Phone numbers** map an E.164 number to the agent that answers it (the phone line looks the called number up).
* **Backfill**: pre-platform call files are imported on first boot (`python -m app.platform.backfill --force`
  re-runs it); 176 saved calls were imported, 169 linked to their agent.
* **Console**: new *Agents* page (edit persona and behaviour, version history with restore, archive, new agent,
  phone numbers); Library and Analytics now read the database.

## Phase 2: services

* **The call path never touches the database.** The gateway resolves the agent and passes its full config in the
  start message; the worker publishes events and writes only blobs. A slow or down database, scorer or analytics
  cannot slow a live call.
* **Session router, no queue**: picks the least-loaded live worker from the registry; if every worker is full the
  call is declined at once with "All lines are busy" (a caller won't wait in a queue). Workers enforce capacity
  themselves, so two gateways racing for the last slot can't overfill one; an unreachable worker is skipped.
* **At-least-once consumers**: Redis consumer groups ack only after handling; a crash means redelivery; three
  failures move the event to `calls.dead`. The DB consumer is idempotent (upserts, the final record rewrites the
  call's turns). Live turn text is redacted by the consumer; the final record is redacted by the session.
* **Results back to the caller**: the scorecard and audit travel over a per-call results channel, so the browser
  still gets them on the call screen, while the scoring itself runs in the consumers (4 in parallel).
* **Live operations** (Control tower): workers with load and heartbeat, live calls with state, bus backlog per
  consumer group, recent alerts, and which backends are in use. `GET /api/live`.

## Measured: drills on real processes (fake AI providers, no API spend)

Redis-protocol server + gateway + 2 workers (capacity 1 each) + consumers, driven over WebSockets
(`scratchpad split/`):

| Drill | Result |
|---|---|
| 2 calls at once, then 3 at once | calls spread over both workers; the 3rd concurrent call got `busy` |
| every completed call | in the database as *scored* + *audited*, linked to agent + version; scorecard delivered to the browser |
| consumers stopped, call made, consumers restarted | the call ran normally; the backlog was processed on restart (row, score, audit); lag back to 0 |
| a worker killed with `kill -9` | the next call skipped it (unreachable) and ran on the other; the registry dropped it after its TTL |

The bug the drills found: when a worker turned a call away, the media proxy also closed the browser's socket, so
the router could not try the next worker. Fixed in `router._proxy`.

Tests: `tests/test_platform.py` (bus groups, fan-out and dead letters; per-call results; agents API with
versioning, validation, rollback, numbers, archive; a browser call end to end through gateway → worker → bus →
DB → scorer → back to the browser; busy and unknown-agent refusals; backfill; simulated calls hidden), 60 tests
pass in total.

## Measured on the real production stack (2026-12-05)

`docker compose -f docker-compose.yml -f deploy/drill.compose.yml up -d --build` then `scripts/drill_platform.py`:
real Postgres 16, Redis 7 (Streams, append-only), S3 (SeaweedFS), 1 gateway, 2 workers, consumers. `PROVIDERS=fake`
scripts every AI call and the drill blanks every API key, so it costs nothing. **15/15 checks pass**:

| Drill | Result |
|---|---|
| 6 calls at once | 3 + 3 over the two workers; all 6 scored, 13 turns each, rows in Postgres, record + WAV in S3 |
| recording playback | the gateway streams it (HTTP 200, WAV) |
| worker `docker kill`ed mid-call | caller's socket closed at once; the reaper closed the row as `worker_lost` with an alert; the next 3 calls ran on the surviving worker |
| consumers stopped, call made, Redis restarted, consumers started | the call ran and was saved; the backlog was scored after restart; bus lag 0 |

Bugs the drill found, fixed and covered by tests (`tests/test_infra.py`):
* **Bursts went to one worker**: the router's load figures are a 5 s heartbeat old, so 6 simultaneous calls all
  went to worker A. The router now counts the calls it routed in the last 6 s.
* **Recordings unplayable**: the pre-signed link pointed at the compose-internal host `s3:8333`. A private store
  (`S3_ENDPOINT_URL` without `S3_PUBLIC_URL`) is now streamed through the gateway.
* **Cold start crashed**: the gateway and consumers connected before Postgres accepted connections and only came up
  through Docker's restart loop. Services now wait for a healthy Postgres, and `init_db` retries.
* **Call library hidden**: the image defaults to `CALL_LIBRARY=off` (public demo); the production compose turns it on.
* MinIO no longer publishes free images (pulls are refused), so the compose uses SeaweedFS (S3 API, Apache-2.0).

## Observability: traces and dashboards

`docker compose -f deploy/observability/compose.yml up -d` starts an OpenTelemetry Collector, Tempo (traces),
Prometheus (metrics) and Grafana (http://localhost:3001, dashboard "Asha Voice · calls"). Run the app with
`OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318` and every finished call is exported (`app/platform/telemetry.py`):

* **Trace per call**: `call <mode>` -> `turn n` (caller's last voice -> reply heard) -> `endpoint`, `stt_final`, `llm`,
  `tts`, `line` spans at their real times; notable events (barge-in, fallback, guards) on the call span. Built after
  the call from timings the session already keeps, so tracing costs a live reply nothing.
* **Metrics**: `asha_reply_latency_milliseconds` and `asha_stage_latency_milliseconds` (100 ms buckets around the
  800 ms / 1.5 s targets), `asha_calls_total` (channel, mode, outcome), `asha_events_total` (fallback, cut_in, ...).
* **Dashboard**: reply p50/p95 vs targets, stage medians vs budget, calls by outcome, event rates, recent traces
  (click one for the waterfall). `scripts/export_traces.py --days 7` backfills saved calls.
* Rate panels need steady traffic: Prometheus cannot see a series' very first jump, so a one-off backfill shows in the
  totals and traces but not in per-hour rates.

## Limits and next steps

* SQLite allows one writer at a time: fine for one process (`ROLE=all`), not for split processes on one file.
  Split mode is meant for Postgres (the drills used one SQLite file at low load).
* The gateway proxies media (one extra hop, sub-millisecond on one host). With a public worker endpoint the
  router could hand the browser the worker's URL directly.
* Phase 3 (phone line: Exotel numbers, jitter buffer, transfer, consent line), phase 4 (latency), phase 5 (tools
  and knowledge in the agent config), phase 6 (trace viewer, load test).
