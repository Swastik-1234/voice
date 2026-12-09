"""Relational store for the platform: businesses, agents (versioned), phone numbers, calls, turns, scorecards.

One schema, two engines: SQLite (zero setup, the local default) and Postgres (production, DATABASE_URL). The call
path never writes here directly: call workers publish events and the bus consumers (app/platform/consumers.py)
write rows, so a slow or unavailable database cannot slow down a live call.
"""
from __future__ import annotations

import time
import os
import uuid
from contextlib import asynccontextmanager

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.config import settings


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


class Base(DeclarativeBase):
    type_annotation_map = {dict: JSON, list: JSON}


class Business(Base):
    __tablename__ = "businesses"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[float] = mapped_column(Float, default=now)


class Agent(Base):
    """A deployable voice agent. Its behaviour lives in AgentVersion rows; editing creates a new version, and a
    running call keeps the version it started with."""
    __tablename__ = "agents"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    business_id: Mapped[str] = mapped_column(ForeignKey("businesses.id"), index=True)
    kind: Mapped[str] = mapped_column(String(40))          # trainer | buyer_qualification | seller_pitch
    name: Mapped[str] = mapped_column(String(200))
    current_version: Mapped[int] = mapped_column(Integer, default=1)
    archived: Mapped[bool] = mapped_column(Boolean, default=False)
    sort: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[float] = mapped_column(Float, default=now)
    updated_at: Mapped[float] = mapped_column(Float, default=now)


class AgentVersion(Base):
    __tablename__ = "agent_versions"
    __table_args__ = (UniqueConstraint("agent_id", "version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id"), index=True)
    version: Mapped[int] = mapped_column(Integer)
    # persona/scenario (the context dict make_playbook takes), voice, opening, plan (turn-taking overrides),
    # tools, knowledge: see app/platform/agents.py for the schema
    config: Mapped[dict] = mapped_column(JSON)
    note: Mapped[str] = mapped_column(String(500), default="")
    created_at: Mapped[float] = mapped_column(Float, default=now)


class PhoneNumber(Base):
    __tablename__ = "phone_numbers"
    number: Mapped[str] = mapped_column(String(32), primary_key=True)     # E.164, e.g. +918047000000
    business_id: Mapped[str] = mapped_column(ForeignKey("businesses.id"), index=True)
    agent_id: Mapped[str | None] = mapped_column(ForeignKey("agents.id"), nullable=True)
    provider: Mapped[str] = mapped_column(String(40), default="exotel")
    created_at: Mapped[float] = mapped_column(Float, default=now)


class Call(Base):
    __tablename__ = "calls"
    __table_args__ = (Index("ix_calls_started", "started_at"), Index("ix_calls_business_started", "business_id", "started_at"))
    id: Mapped[str] = mapped_column(String(40), primary_key=True)          # the session id, e.g. 20261023-014954-80ae82
    business_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String(40), nullable=True)
    agent_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mode: Mapped[str] = mapped_column(String(40))
    title: Mapped[str] = mapped_column(String(300), default="")
    who: Mapped[str] = mapped_column(String(200), default="")
    industry: Mapped[str] = mapped_column(String(100), default="")
    source: Mapped[str] = mapped_column(String(20), default="live")       # live | simulator | phone
    channel: Mapped[str] = mapped_column(String(20), default="web")       # web | phone
    status: Mapped[str] = mapped_column(String(20), default="live")       # live | ended | scored
    worker_id: Mapped[str] = mapped_column(String(80), default="")
    started_at: Mapped[float] = mapped_column(Float, default=now)
    ended_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    end_reason: Mapped[str] = mapped_column(String(60), default="")
    turns: Mapped[int] = mapped_column(Integer, default=0)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    outcome: Mapped[str] = mapped_column(String(60), default="")
    audit_verdict: Mapped[str] = mapped_column(String(40), default="")
    lead: Mapped[str] = mapped_column(Text, default="")
    qualified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    handoff: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_p50_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    experiment: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    providers: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    slots: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    record_key: Mapped[str] = mapped_column(String(300), default="")     # blob: full redacted call record (JSON)
    audio_key: Mapped[str] = mapped_column(String(300), default="")      # blob: stereo WAV


class CallTurn(Base):
    __tablename__ = "call_turns"
    __table_args__ = (UniqueConstraint("call_id", "seq"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id", ondelete="CASCADE"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    role: Mapped[str] = mapped_column(String(20))                         # user | assistant
    text: Mapped[str] = mapped_column(Text, default="")
    t_start: Mapped[float | None] = mapped_column(Float, nullable=True)
    t_end: Mapped[float | None] = mapped_column(Float, nullable=True)
    interrupted: Mapped[bool] = mapped_column(Boolean, default=False)
    asr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)


class Scorecard(Base):
    __tablename__ = "scorecards"
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id", ondelete="CASCADE"), primary_key=True)
    card: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[float] = mapped_column(Float, default=now)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[float] = mapped_column(Float, default=now, index=True)
    kind: Mapped[str] = mapped_column(String(60))
    severity: Mapped[str] = mapped_column(String(10), default="warn")      # info | warn | crit
    call_id: Mapped[str] = mapped_column(String(40), default="")
    detail: Mapped[str] = mapped_column(Text, default="")


class User(Base):
    """A person who signs in. Passwords: scrypt (stdlib), salted; never stored or logged in clear."""
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    pw_hash: Mapped[str] = mapped_column(String(300), default="")          # empty until the invite is accepted
    setup_token_hash: Mapped[str] = mapped_column(String(100), default="")  # one-time invite link (sha256)
    setup_expires: Mapped[float] = mapped_column(Float, default=0)
    disabled: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[float] = mapped_column(Float, default=now)
    last_login_at: Mapped[float | None] = mapped_column(Float, nullable=True)


class Membership(Base):
    """A user's role in one business (tenant): viewer < operator < builder < admin."""
    __tablename__ = "memberships"
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    business_id: Mapped[str] = mapped_column(ForeignKey("businesses.id"), primary_key=True)
    role: Mapped[str] = mapped_column(String(20), default="viewer")
    created_at: Mapped[float] = mapped_column(Float, default=now)


class ApiKey(Base):
    """Machine access for integrations (CRM, dialers): shown once, stored as sha256, scoped to one business."""
    __tablename__ = "api_keys"
    id: Mapped[str] = mapped_column(String(40), primary_key=True)
    business_id: Mapped[str] = mapped_column(ForeignKey("businesses.id"), index=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    prefix: Mapped[str] = mapped_column(String(16))                       # shown in the console to tell keys apart
    key_hash: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    role: Mapped[str] = mapped_column(String(20), default="operator")
    created_by: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[float] = mapped_column(Float, default=now)
    last_used_at: Mapped[float | None] = mapped_column(Float, nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)


class AuditLog(Base):
    """Who changed what, when: every mutation through the console or the API, plus sign-ins."""
    __tablename__ = "audit_log"
    __table_args__ = (Index("ix_audit_business_at", "business_id", "at"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[float] = mapped_column(Float, default=now)
    business_id: Mapped[str] = mapped_column(String(40), default="")
    actor: Mapped[str] = mapped_column(String(200), default="")           # "user:<email>" | "key:<prefix>" | "system"
    action: Mapped[str] = mapped_column(String(80))
    target: Mapped[str] = mapped_column(String(200), default="")
    detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    ip: Mapped[str] = mapped_column(String(64), default="")


class Integration(Base):
    """Where a business wants call outcomes delivered: one signed webhook (its CRM, Zapier, a queue...)."""
    __tablename__ = "integrations"
    business_id: Mapped[str] = mapped_column(ForeignKey("businesses.id"), primary_key=True)
    webhook_url: Mapped[str] = mapped_column(String(500), default="")
    webhook_secret: Mapped[str] = mapped_column(String(100), default="")     # signs every delivery (HMAC-SHA256)
    events: Mapped[list | None] = mapped_column(JSON, nullable=True)         # None = all events
    updated_at: Mapped[float] = mapped_column(Float, default=now)


class ToolRun(Base):
    """One action taken because of a call (lead created, WhatsApp requested, handoff, meeting): what was sent where,
    and what came back. Unique per call and tool, so a redelivered event never acts twice."""
    __tablename__ = "tool_runs"
    __table_args__ = (UniqueConstraint("call_id", "tool"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    call_id: Mapped[str] = mapped_column(String(40), index=True)
    business_id: Mapped[str] = mapped_column(String(40), default="")
    tool: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20))            # delivered | recorded | failed
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    response: Mapped[str] = mapped_column(Text, default="")
    at: Mapped[float] = mapped_column(Float, default=now)


_engine = None
_sessionmaker: async_sessionmaker | None = None


def async_url(url: str) -> tuple[str, dict]:
    """A hosted Postgres URL (Neon, Render: postgres://... or postgresql://...?sslmode=require) in the form asyncpg
    takes, plus its connect args. sslmode/channel_binding are libpq options asyncpg rejects; TLS becomes ssl=require.
    A pgbouncer pooler (Neon's "-pooler" host) cannot keep prepared statements, so asyncpg's cache is turned off."""
    from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
    if url.startswith("sqlite"):
        return url, {"timeout": 15}
    u = urlsplit(url)
    scheme = "postgresql+asyncpg" if u.scheme in ("postgres", "postgresql") else u.scheme
    q = dict(parse_qsl(u.query))
    args: dict = {}
    if q.pop("sslmode", None) in ("require", "verify-ca", "verify-full", "prefer") or q.pop("ssl", None) in ("require", "true"):
        args["ssl"] = "require"
    q.pop("channel_binding", None)
    if "-pooler" in (u.hostname or ""):
        args["statement_cache_size"] = 0
    return urlunsplit((scheme, u.netloc, u.path, urlencode(q), u.fragment)), args


def engine():
    global _engine, _sessionmaker
    if _engine is None:
        url, args = async_url(settings.database_url)
        pool = int(os.getenv("DB_POOL_SIZE", "10"))
        kw = {"connect_args": args} if url.startswith("sqlite") else {"connect_args": args, "pool_size": pool, "max_overflow": pool * 2, "pool_pre_ping": True}
        _engine = create_async_engine(url, **kw)
        _sessionmaker = async_sessionmaker(_engine, expire_on_commit=False)
    return _engine


@asynccontextmanager
async def session() -> AsyncSession:
    engine()
    async with _sessionmaker() as s:
        yield s


async def init_db(attempts: int = 30):
    """Create the tables. Retries: on a cold start the database may not accept connections yet, and two processes
    (gateway + consumers) creating the same tables at once can collide; the second try finds them in place."""
    import asyncio
    import logging
    for i in range(attempts):
        try:
            async with engine().begin() as conn:
                if settings.database_url.startswith("sqlite"):
                    await conn.exec_driver_sql("PRAGMA journal_mode=WAL")
                await conn.run_sync(Base.metadata.create_all)
            return
        except Exception as e:
            if i == attempts - 1:
                raise
            logging.getLogger("db").warning("database not ready (%s); retrying", str(e)[:120])
            await asyncio.sleep(min(1 + i, 5))


async def reset_engine():
    """Tests point DATABASE_URL elsewhere and need a fresh engine."""
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine, _sessionmaker = None, None
