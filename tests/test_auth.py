"""Accounts, roles, tenants, API keys and the audit log (app/platform/auth.py + the gateway middleware)."""
import asyncio
import time

from fastapi.testclient import TestClient

from app.platform import agents, auth, db

PW = "correct horse battery"


def test_password_hash_and_signed_sessions(monkeypatch):
    monkeypatch.setattr(auth, "_secret", b"k")
    h = auth.hash_password(PW)
    assert h.startswith("scrypt$") and PW not in h and auth.check_password(PW, h) and not auth.check_password("x", h)
    t = auth.make_session("usr_1", "biz_1", ttl=60, now=1000)
    assert auth.read_session(t, now=1030)["u"] == "usr_1"
    assert auth.read_session(t, now=1100) is None                        # expired
    body, sig = t.rsplit(".", 1)
    assert auth.read_session(body + "." + "0" * len(sig), now=1030) is None   # tampered
    assert auth.required_role("GET", "/api/calls") == "viewer" and auth.required_role("PUT", "/api/agents/x") == "builder"
    assert auth.required_role("POST", "/api/keys") == "admin" and auth.required_role("POST", "/api/phone/call") == "operator"


def _admin(email="owner@example.com", business="biz_indiamart"):
    return asyncio.run(auth.create_user(email, "Owner", business, "admin", password=PW))


def _login(c, email, pw=PW):
    return c.post("/auth/login", json={"email": email, "password": pw})


def test_access_code_until_the_first_account_then_sign_in(monkeypatch, platform_env):
    from app.config import settings
    monkeypatch.setattr(settings, "access_code", "letmein")
    with TestClient(platform_env.app) as c:
        assert c.get("/api/calls").status_code == 401
        assert c.post("/unlock", json={"code": "letmein"}).status_code == 204
        assert c.get("/api/calls").status_code == 200                      # bootstrap: the access code is the owner
        assert c.get("/auth/me").json()["mode"] == "code"
        _admin()
        assert c.get("/api/calls").status_code == 401                      # an account exists: the code stops working
        assert c.post("/unlock", json={"code": "letmein"}).status_code == 401
        assert _login(c, "owner@example.com", "wrong password!").status_code == 401
        assert _login(c, "owner@example.com").status_code == 200
        me = c.get("/auth/me").json()
        assert me["signed_in"] and me["role"] == "admin" and me["mode"] == "accounts"
        acts = [a["action"] for a in c.get("/api/audit").json()]
        assert "auth.login" in acts
        c.post("/auth/logout")
        assert c.get("/api/calls").status_code == 401


def test_invite_link_roles_and_last_admin(platform_env):
    with TestClient(platform_env.app) as c:
        u, _ = _admin()
        _login(c, "owner@example.com")
        r = c.post("/api/team", json={"email": "Viewer@Example.com", "role": "viewer"}).json()
        token = r["setup_link"].rsplit("/", 1)[1]
        assert c.post("/auth/setup", json={"token": token, "password": "short"}).status_code == 400
        assert c.post("/auth/setup", json={"token": token, "password": PW}).json()["email"] == "viewer@example.com"
        assert c.post("/auth/setup", json={"token": token, "password": PW}).status_code == 400   # one-time
        assert c.put(f"/api/team/{u.id}", json={"role": "viewer"}).status_code == 409           # last admin stays
        team = c.get("/api/team").json()
        assert {m["email"]: m["role"] for m in team} == {"owner@example.com": "admin", "viewer@example.com": "viewer"}
        c.post("/auth/logout")
        _login(c, "viewer@example.com")
        assert c.get("/api/calls").status_code == 200
        assert c.post("/api/agents", json={"kind": "trainer", "name": "x", "config": {}}).status_code == 403
        assert c.get("/api/team").status_code == 403
        assert c.put("/api/gold/20261204-100000-aaaaaa", json={}).status_code == 403          # labelling = operator
        import pytest
        from starlette.websockets import WebSocketDisconnect
        with pytest.raises(WebSocketDisconnect) as e:                                         # viewers cannot call
            with c.websocket_connect("/ws"):
                pass
        assert e.value.code == 4403


def test_api_keys_scoped_and_revocable(platform_env):
    with TestClient(platform_env.app) as c:
        _admin()
        _login(c, "owner@example.com")
        assert c.post("/api/keys", json={"name": "crm", "role": "admin"}).status_code == 422     # keys are never admin
        k = c.post("/api/keys", json={"name": "crm", "role": "operator"}).json()
        assert k["key"].startswith("ak_") and k["key"] not in str(c.get("/api/keys").json())
        c.post("/auth/logout")
        h = {"Authorization": f"Bearer {k['key']}"}
        assert c.get("/api/calls", headers=h).status_code == 200
        assert c.get("/api/team", headers=h).status_code == 403
        assert c.get("/api/calls", headers={"Authorization": "Bearer ak_forged"}).status_code == 401
        _login(c, "owner@example.com")
        c.delete(f"/api/keys/{k['id']}")
        c.post("/auth/logout")
        assert c.get("/api/calls", headers=h).status_code == 401


def test_businesses_never_see_each_other(platform_env):
    async def second_business():
        async with db.session() as s:
            s.add(db.Business(id="biz_other", name="Other Co"))
            s.add(db.Call(id="20261204-100000-bbbbbb", business_id="biz_indiamart", mode="trainer", status="ended",
                          turns=4, started_at=time.time(), record_key="calls/20261204-100000-bbbbbb.json"))
            await s.commit()
        await auth.create_user("other@example.com", "Other", "biz_other", "admin", password=PW)
    with TestClient(platform_env.app) as c:
        _admin()
        asyncio.run(second_business())
        _login(c, "other@example.com")
        assert c.get("/api/agents").json() == []                                             # IndiaMART's are hidden
        assert c.get("/api/agents/agt_sunil_angry").status_code == 404
        assert c.get("/api/calls?include_tests=true").json() == []
        assert c.get("/api/calls/20261204-100000-bbbbbb").status_code == 404
        assert c.get("/api/calls/20261204-100000-bbbbbb/audio").status_code == 404
        assert all(not v for v in c.get("/api/modes").json()["modes"].values())
        made = c.post("/api/agents", json={"kind": "trainer", "name": "Mine", "config": agents.builtin_agents()[0]["config"]})
        assert made.status_code == 200 and made.json()["business_id"] == "biz_other"
        with c.websocket_connect("/ws") as w:                                                # someone else's agent
            w.send_text('{"type": "start", "agent_id": "agt_sunil_angry"}')
            assert '"unknown_agent"' in w.receive_text()
        c.post("/auth/logout")
        _login(c, "owner@example.com")
        assert "Mine" not in [a["name"] for a in c.get("/api/agents").json()]
        assert any(a["action"] == "agent.create" for a in c.get("/api/audit").json()) is False   # other tenant's log


def test_a_pending_invite_does_not_lock_out_the_access_code(monkeypatch, platform_env):
    from app.config import settings
    monkeypatch.setattr(settings, "access_code", "letmein")
    with TestClient(platform_env.app) as c:
        c.post("/unlock", json={"code": "letmein"})
        link = c.post("/api/team", json={"email": "me@example.com", "role": "admin"}).json()["setup_link"]
        assert c.get("/api/calls").status_code == 200                   # still the access code: nobody can sign in yet
        assert c.get("/auth/me").json()["mode"] == "code"
        c.post("/auth/setup", json={"token": link.rsplit("/", 1)[1], "password": PW})
        assert c.get("/api/calls").status_code == 401                   # an active account now exists: sign in
        assert _login(c, "me@example.com").status_code == 200
