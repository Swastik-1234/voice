"""Sign-in, roles, tenants, API keys and the audit log.

Who is calling (a Principal) is resolved once per request by the gateway middleware, from:
  1. a session cookie (signed, 12 h, after POST /auth/login), or
  2. an API key (Authorization: Bearer ak_...), or
  3. the legacy ACCESS_CODE cookie, ONLY while no user account exists yet (so nothing locks the owner out before
     the first admin is created with `python -m app.platform.auth create-admin --email you@example.com`).
Roles, lowest to highest: viewer (read) < operator (calls, gold labels) < builder (agents) < admin (team, keys,
numbers). A principal belongs to one business; every query it makes is scoped to that business.

No password ever passes through code we do not control or is typed by anyone but its owner: invites are one-time
setup links where the invited person chooses their own password.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

from sqlalchemy import func, select

from app.config import ROOT, settings
from app.platform import db

ROLES = ("viewer", "operator", "builder", "admin")
RANK = {r: i for i, r in enumerate(ROLES)}
SESSION_S = 12 * 3600
INVITE_S = 72 * 3600
COOKIE = "sess"


@dataclass
class Principal:
    kind: str                 # user | key | code
    business_id: str
    role: str
    actor: str                # "user:<email>" / "key:<prefix>" / "access-code"
    user_id: str = ""
    name: str = ""

    def can(self, role: str) -> bool:
        return RANK.get(self.role, -1) >= RANK[role]


# ------------------------------------------------------------------ secrets and hashing
_secret: bytes | None = None


def secret() -> bytes:
    """SECRET_KEY from the environment, else one generated once and kept in data/.secret_key (never committed)."""
    global _secret
    if _secret is None:
        env = os.getenv("SECRET_KEY", "")
        if env:
            _secret = env.encode()
        else:
            f = ROOT / "data" / ".secret_key"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(secrets.token_hex(32))
                f.chmod(0o600)
            _secret = f.read_text().strip().encode()
    return _secret


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt$16384$8$1${base64.b64encode(salt).decode()}${base64.b64encode(h).decode()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, h = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got, base64.b64decode(h))
    except Exception:
        return False


def sha(x: str) -> str:
    return hashlib.sha256(x.encode()).hexdigest()


def make_session(user_id: str, business_id: str, ttl: int = SESSION_S, now: float | None = None) -> str:
    body = base64.urlsafe_b64encode(json.dumps({"u": user_id, "b": business_id,
                                                "e": int((now or time.time()) + ttl)}).encode()).decode()
    sig = hmac.new(secret(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def read_session(token: str, now: float | None = None) -> dict | None:
    try:
        body, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, hmac.new(secret(), body.encode(), hashlib.sha256).hexdigest()):
            return None
        d = json.loads(base64.urlsafe_b64decode(body))
        return d if d["e"] > (now or time.time()) else None
    except Exception:
        return None


# ------------------------------------------------------------------ resolving the caller
_users_exist: bool | None = None


async def users_exist() -> bool:
    global _users_exist
    if not _users_exist:                          # once true it stays true (cached); false is re-checked
        async with db.session() as s:
            # only an ACTIVE account (password set) ends access-code mode: a pending invite must not lock the owner
            # out before anyone can sign in (2026-12-06: the owner invited themselves and lost access)
            _users_exist = bool((await s.execute(select(func.count()).select_from(db.User)
                                                 .where(db.User.pw_hash != "", db.User.disabled.is_(False)))).scalar())
    return _users_exist


def reset_cache():
    global _users_exist
    _users_exist = None


async def principal(cookies: dict, headers: dict) -> Principal | None:
    from app.platform.agents import DEFAULT_BUSINESS
    authz = headers.get("authorization", "")
    if authz.lower().startswith("bearer ak_"):
        key = authz.split(None, 1)[1].strip()
        async with db.session() as s:
            k = (await s.execute(select(db.ApiKey).where(db.ApiKey.key_hash == sha(key)))).scalar_one_or_none()
            if k is None or k.revoked:
                return None
            k.last_used_at = time.time()
            await s.commit()
            return Principal("key", k.business_id, k.role, f"key:{k.prefix}")
    sess = read_session(cookies.get(COOKIE, "")) if cookies.get(COOKIE) else None
    if sess:
        async with db.session() as s:
            u = await s.get(db.User, sess["u"])
            m = await s.get(db.Membership, (sess["u"], sess["b"]))
            if u and m and not u.disabled:
                return Principal("user", m.business_id, m.role, f"user:{u.email}", u.id, u.name)
        return None
    if not await users_exist():
        # bootstrap mode: the single access code (or none at all, on a laptop) is the owner, as before
        if not settings.access_code or hmac.compare_digest(cookies.get("access", ""), settings.access_code):
            return Principal("code", DEFAULT_BUSINESS[0], "admin", "access-code")
    return None


# what a route needs: (method or "*", path prefix) -> minimum role. First match wins; default for /api is viewer.
RULES = [
    ("*", "/api/team", "admin"), ("*", "/api/keys", "admin"), ("*", "/api/audit", "admin"), ("*", "/api/integrations", "admin"),
    ("PUT", "/api/numbers", "admin"), ("DELETE", "/api/numbers", "admin"),
    ("POST", "/api/agents", "builder"), ("PUT", "/api/agents", "builder"),
    ("PUT", "/api/gold", "operator"), ("POST", "/api/phone/call", "operator"), ("POST", "/api/twilio/call", "operator"),
    ("POST", "/record", "operator"), ("POST", "/api/asr-test", "operator"), ("POST", "/api/livekit", "operator"),
]


def required_role(method: str, path: str) -> str:
    for m, prefix, role in RULES:
        if (m == "*" or m == method) and path.startswith(prefix):
            return role
    return "operator" if method in ("POST", "PUT", "DELETE", "PATCH") else "viewer"


# ------------------------------------------------------------------ audit
async def audit(p: Principal | None, action: str, target: str = "", detail: dict | None = None, ip: str = "",
                business_id: str | None = None):
    async with db.session() as s:
        s.add(db.AuditLog(business_id=business_id or (p.business_id if p else ""), actor=p.actor if p else "anonymous",
                          action=action, target=str(target)[:200], detail=detail, ip=ip[:64]))
        await s.commit()


# ------------------------------------------------------------------ accounts
async def create_user(email: str, name: str, business_id: str, role: str, password: str | None = None) -> tuple[db.User, str]:
    """A new member. With a password: active at once (the owner's own CLI bootstrap). Without: an invite, returning
    the one-time setup token the invited person uses to choose their own password."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    email = email.strip().lower()
    token = "" if password else secrets.token_urlsafe(24)
    async with db.session() as s:
        u = (await s.execute(select(db.User).where(db.User.email == email))).scalar_one_or_none()
        if u is None:
            u = db.User(id=db.new_id("usr"), email=email, name=name or email.split("@")[0])
            s.add(u)
        if password:
            u.pw_hash = hash_password(password)
        elif not u.pw_hash:
            u.setup_token_hash, u.setup_expires = sha(token), time.time() + INVITE_S
        else:
            token = ""                                          # existing account: just add the membership
        m = await s.get(db.Membership, (u.id, business_id))
        if m is None:
            s.add(db.Membership(user_id=u.id, business_id=business_id, role=role))
        else:
            m.role = role
        await s.commit()
    reset_cache()
    return u, token


async def accept_invite(token: str, password: str) -> db.User | None:
    if len(password) < 10:
        raise ValueError("Choose a password of at least 10 characters.")
    async with db.session() as s:
        u = (await s.execute(select(db.User).where(db.User.setup_token_hash == sha(token)))).scalar_one_or_none()
        if u is None or u.setup_expires < time.time():
            return None
        u.pw_hash, u.setup_token_hash, u.setup_expires = hash_password(password), "", 0
        await s.commit()
    reset_cache()                                   # the first active account switches sign-in on right away
    return u


async def login(email: str, password: str) -> tuple[db.User, db.Membership] | None:
    async with db.session() as s:
        u = (await s.execute(select(db.User).where(db.User.email == email.strip().lower()))).scalar_one_or_none()
        if u is None or u.disabled or not u.pw_hash or not check_password(password, u.pw_hash):
            check_password(password, "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$AAAA")   # same time either way
            return None
        m = (await s.execute(select(db.Membership).where(db.Membership.user_id == u.id)
                             .order_by(db.Membership.created_at))).scalars().first()
        if m is None:
            return None
        u.last_login_at = time.time()
        await s.commit()
        return u, m


async def create_key(business_id: str, name: str, role: str, created_by: str) -> tuple[db.ApiKey, str]:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    key = "ak_" + secrets.token_urlsafe(32)
    k = db.ApiKey(id=db.new_id("key"), business_id=business_id, name=name, prefix=key[:10], key_hash=sha(key),
                  role=role, created_by=created_by)
    async with db.session() as s:
        s.add(k)
        await s.commit()
    return k, key


# ------------------------------------------------------------------ CLI: the first admin
def _cli():
    import argparse
    import asyncio
    import getpass
    ap = argparse.ArgumentParser(description="Create an admin account (you type your own password; it is not echoed).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-admin")
    c.add_argument("--email", required=True)
    c.add_argument("--name", default="")
    a = ap.parse_args()

    async def run():
        from app.platform.agents import DEFAULT_BUSINESS, seed
        await db.init_db()
        await seed()
        pw = getpass.getpass("Password (10+ characters): ")
        if len(pw) < 10 or pw != getpass.getpass("Repeat: "):
            raise SystemExit("Passwords must match and be at least 10 characters.")
        u, _ = await create_user(a.email, a.name, DEFAULT_BUSINESS[0], "admin", password=pw)
        await audit(None, "user.create_admin", u.email, business_id=DEFAULT_BUSINESS[0])
        print(f"admin {u.email} created for {DEFAULT_BUSINESS[1]}. The access code no longer opens the console; sign in.")
    asyncio.run(run())


if __name__ == "__main__":
    _cli()
