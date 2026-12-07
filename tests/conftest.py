import pytest


@pytest.fixture
def platform_env(monkeypatch, tmp_path):
    """A throwaway platform for one test: its own SQLite file, blob dir, in-process bus and live state, fake
    providers on the call worker, no network probes. Yields the gateway app module."""
    import asyncio

    from app import server
    from app.config import settings
    from app.platform import blobs, bus, db, live, worker
    from tests.fakes import FakeLLM, FakeSTT, FakeTTS
    monkeypatch.setattr(settings, "database_url", f"sqlite+aiosqlite:///{tmp_path / 'platform.db'}")
    monkeypatch.setattr(settings, "blob_url", str(tmp_path / "blobs"))
    monkeypatch.setattr(settings, "calls_dir", tmp_path / "blobs" / "calls")      # backfill source (empty)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "access_code", "")
    for k in ("exotel_auth", "exotel_sid", "exotel_api_key", "exotel_api_token", "exotel_flow_id", "exotel_caller_id",
              "twilio_account_sid", "twilio_auth_token", "twilio_from", "signalwire_space", "signalwire_project_id",
              "signalwire_token", "signalwire_from", "vonage_application_id", "vonage_private_key", "vonage_from",
              "phone_provider", "public_url", "livekit_url", "livekit_api_key", "livekit_api_secret"):
        monkeypatch.setattr(settings, k, "")                    # no phone provider from the developer's .env
    asyncio.run(db.reset_engine())
    blobs.reset_blobs()
    bus.set_bus(None)
    live.set_live(None)
    from app.platform import auth
    monkeypatch.setenv("SECRET_KEY", "test-secret")
    monkeypatch.setattr(auth, "_secret", None)
    auth.reset_cache()
    monkeypatch.setattr(server, "probe_providers", lambda: asyncio.sleep(0))
    monkeypatch.setattr(worker, "make_tts", FakeTTS)
    monkeypatch.setattr(worker, "make_llm", lambda: FakeLLM())
    monkeypatch.setattr(worker, "make_state_llm", lambda: None)
    monkeypatch.setattr(worker, "make_stt_factory", lambda: (lambda cb, keyterms=None: FakeSTT(cb)))
    monkeypatch.setattr(server, "LOCAL_WORKER", worker.CallWorker(url="local", capacity=4))
    yield server
    asyncio.run(db.reset_engine())
    blobs.reset_blobs()
    bus.set_bus(None)
    live.set_live(None)
