"""Regressions from the production-stack drill (scripts/drill_platform.py on Postgres + Redis + S3)."""
import asyncio

from app.platform import router


def test_a_burst_of_calls_spreads_over_workers(monkeypatch):
    # drill: 6 simultaneous calls all went to one worker (registry load is a heartbeat old)
    workers = [{"id": "a", "url": "ws://a", "capacity": 20, "active": 0}, {"id": "b", "url": "ws://b", "capacity": 20, "active": 0}]

    async def fake_workers():
        return [dict(w) for w in workers]
    monkeypatch.setattr(router.live, "workers", fake_workers)
    monkeypatch.setattr(router, "_recent", {})
    picks = []
    for _ in range(6):
        w = asyncio.run(router.candidates())[0]
        router._recent.setdefault(w["url"], []).append(router.time.monotonic())   # what route_browser_call records
        picks.append(w["id"])
    assert picks.count("a") == 3 and picks.count("b") == 3


def test_full_workers_are_not_candidates(monkeypatch):
    async def fake_workers():
        return [{"id": "a", "url": "ws://a", "capacity": 1, "active": 1}, {"id": "b", "url": "ws://b", "capacity": 1, "active": 0,
                                                                           "draining": True}]
    monkeypatch.setattr(router.live, "workers", fake_workers)
    monkeypatch.setattr(router, "_recent", {})
    assert asyncio.run(router.candidates()) == []


def test_private_s3_recordings_are_streamed_not_presigned(monkeypatch):
    # drill: the pre-signed link pointed at the compose-internal host s3:8333, unplayable in a browser
    import pytest
    pytest.importorskip("boto3")
    from app.platform.blobs import S3Blobs
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "x")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "y")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://s3:8333")
    monkeypatch.delenv("S3_PUBLIC_URL", raising=False)
    b = S3Blobs("s3://voice-calls/p")
    assert asyncio.run(b.url("calls/x.wav")) is None
    monkeypatch.setenv("S3_PUBLIC_URL", "https://files.example.com")
    assert asyncio.run(b.url("calls/x.wav")).startswith("https://files.example.com/voice-calls/p/calls/x.wav")


def test_hosted_postgres_urls_become_asyncpg():
    from app.platform.db import async_url
    assert async_url("sqlite+aiosqlite:///x.db") == ("sqlite+aiosqlite:///x.db", {"timeout": 15})
    url, args = async_url("postgresql://u:p@ep-x-pooler.ap-southeast-1.aws.neon.tech/db?sslmode=require&channel_binding=require")
    assert url == "postgresql+asyncpg://u:p@ep-x-pooler.ap-southeast-1.aws.neon.tech/db"
    assert args == {"ssl": "require", "statement_cache_size": 0}
    url, args = async_url("postgres://u:p@host:5432/db")
    assert url == "postgresql+asyncpg://u:p@host:5432/db" and args == {}
    assert async_url("postgresql+asyncpg://u:p@h/db")[0] == "postgresql+asyncpg://u:p@h/db"
