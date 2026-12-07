"""Agents as data: a versioned config per agent instead of personas hard-coded in Python.

AgentVersion.config:
  persona   dict   the scenario context make_playbook takes (trainer: name, label, difficulty, public, hidden,
                   personality, voice...; buyer: buyer_name, city, searched, enquiry; seller: seller_name, business...)
  voice     str    optional TTS voice override ("<bulbul speaker>:<fallback voice>")
  opening   str    optional first line override
  plan      dict   optional per-agent overrides of turn-taking / call limits (silence_timeout_s, max_call_s,
                   any config.TurnTaking field)
  tools     list   reserved for tool calls (phase 5)
  knowledge str    reserved for retrieval (phase 5)

The first boot seeds one business and one agent per built-in persona/scenario; after that the database is the
source of truth and the console edits it.
"""
from __future__ import annotations

import copy
import re

from sqlalchemy import func, select

from app.agent.playbooks import BUYER_ENQUIRIES, SELLER_LEADS, TRAINER_PERSONAS, Playbook, make_playbook
from app.platform import db

KINDS = ("trainer", "buyer_qualification", "seller_pitch")
DEFAULT_BUSINESS = ("biz_indiamart", "IndiaMART")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:28]


def builtin_agents() -> list[dict]:
    out = []
    for i, p in enumerate(TRAINER_PERSONAS):
        out.append({"id": f"agt_{p['id']}", "kind": "trainer", "name": p["name"], "sort": i, "legacy": p["id"],
                    "config": {"persona": copy.deepcopy(p)}})
    for i, e in enumerate(BUYER_ENQUIRIES):
        out.append({"id": f"agt_buyer_{_slug(e['searched'])}", "kind": "buyer_qualification", "sort": 100 + i,
                    "name": f"{e['buyer_name']} · {e['enquiry']}", "legacy": e["searched"], "config": {"persona": copy.deepcopy(e)}})
    for i, s in enumerate(SELLER_LEADS):
        out.append({"id": f"agt_seller_{_slug(s['seller_name'])}", "kind": "seller_pitch", "sort": 200 + i,
                    "name": f"{s['seller_name']} · {s['business']}", "legacy": s["seller_name"], "config": {"persona": copy.deepcopy(s)}})
    return out


LEGACY = {}          # (kind, old scenario id) -> agent id, for clients and links that still send the old ids
for _a in builtin_agents():
    LEGACY[(_a["kind"], _a["legacy"])] = _a["id"]


async def seed():
    """Idempotent: creates the default business and any built-in agent that does not exist yet."""
    async with db.session() as s:
        if not await s.get(db.Business, DEFAULT_BUSINESS[0]):
            s.add(db.Business(id=DEFAULT_BUSINESS[0], name=DEFAULT_BUSINESS[1]))
        for a in builtin_agents():
            if await s.get(db.Agent, a["id"]):
                continue
            s.add(db.Agent(id=a["id"], business_id=DEFAULT_BUSINESS[0], kind=a["kind"], name=a["name"], sort=a["sort"]))
            s.add(db.AgentVersion(agent_id=a["id"], version=1, config=a["config"], note="built-in"))
        await s.commit()


def validate(kind: str, config: dict) -> list[str]:
    errs = []
    if kind not in KINDS:
        errs.append(f"kind must be one of {', '.join(KINDS)}")
    p = config.get("persona")
    if not isinstance(p, dict):
        return errs + ["persona must be an object"]
    need = {"trainer": ["name", "label", "difficulty", "public", "voice", "hidden"],
            "buyer_qualification": ["buyer_name", "city", "searched", "enquiry"],
            "seller_pitch": ["seller_name", "business"]}.get(kind, [])
    errs += [f"persona.{k} is required" for k in need if not p.get(k)]
    if kind == "trainer" and p.get("difficulty") not in (None, "easy", "medium", "hard"):
        errs.append("persona.difficulty must be easy, medium or hard")
    if not isinstance(config.get("plan", {}), dict):
        errs.append("plan must be an object")
    if config.get("workflow") is not None:
        from app.agent import workflow
        errs += ["workflow: " + e for e in (workflow.validate(config["workflow"]) if isinstance(config["workflow"], dict)
                                            else ["must be an object"])]
    if not errs:
        try:
            pb = playbook(kind, config)
            pb.system_prompt()                  # the prompt builder must accept this persona
        except Exception as e:
            errs.append(f"persona does not build a playbook: {type(e).__name__}: {e}")
    return errs


def playbook(kind: str, config: dict) -> Playbook:
    pb = make_playbook(kind, copy.deepcopy(config["persona"]))
    if config.get("voice"):
        pb.voice_id = config["voice"]
    if config.get("opening"):
        pb.opening = config["opening"]
    if config.get("plan"):
        pb.plan = {**pb.plan, **config["plan"]}
    if isinstance(config.get("workflow"), dict) and pb.lead is None:
        from app.agent import workflow                     # a per-agent conversation plan (validated on save)
        pb.flow_spec, pb.flow = config["workflow"], workflow.new_state(config["workflow"])
    return pb


async def resolve(agent_id: str | None = None, kind: str | None = None, legacy: str | None = None,
                  version: int | None = None) -> tuple[db.Agent, db.AgentVersion] | None:
    """agent id (or an old mode + scenario id) -> the agent and the version a new call should run."""
    if not agent_id and kind:
        agent_id = LEGACY.get((kind, legacy))
    async with db.session() as s:
        a = await s.get(db.Agent, agent_id) if agent_id else None
        if a is None and kind:                       # unknown scenario: the first agent of that kind
            a = (await s.execute(select(db.Agent).where(db.Agent.kind == kind, db.Agent.archived.is_(False))
                                 .order_by(db.Agent.sort))).scalars().first()
        if a is None:
            return None
        v = (await s.execute(select(db.AgentVersion).where(db.AgentVersion.agent_id == a.id,
                                                           db.AgentVersion.version == (version or a.current_version)))).scalar_one_or_none()
        return (a, v) if v else None


async def list_agents(include_archived: bool = False) -> list[dict]:
    async with db.session() as s:
        q = select(db.Agent, db.AgentVersion).join(db.AgentVersion, (db.AgentVersion.agent_id == db.Agent.id)
                                                   & (db.AgentVersion.version == db.Agent.current_version))
        if not include_archived:
            q = q.where(db.Agent.archived.is_(False))
        rows = (await s.execute(q.order_by(db.Agent.sort, db.Agent.created_at))).all()
        counts = dict((await s.execute(select(db.Call.agent_id, func.count()).group_by(db.Call.agent_id))).all())
    return [agent_json(a, v, calls=counts.get(a.id, 0)) for a, v in rows]


def agent_json(a: db.Agent, v: db.AgentVersion, calls: int | None = None) -> dict:
    return {"id": a.id, "business_id": a.business_id, "kind": a.kind, "name": a.name, "version": a.current_version,
            "archived": a.archived, "updated_at": a.updated_at, "config": v.config, "calls": calls}


async def create(kind: str, name: str, config: dict, business_id: str = DEFAULT_BUSINESS[0]) -> dict:
    a = db.Agent(id=db.new_id("agt"), business_id=business_id, kind=kind, name=name, sort=1000)
    v = db.AgentVersion(agent_id=a.id, version=1, config=config, note="created")
    async with db.session() as s:
        s.add(a)
        s.add(v)
        await s.commit()
    return agent_json(a, v)


async def update(agent_id: str, name: str | None, config: dict, note: str = "") -> dict | None:
    """A new version; the agent points at it. Calls already running keep the version they started with."""
    async with db.session() as s:
        a = await s.get(db.Agent, agent_id)
        if a is None:
            return None
        last = (await s.execute(select(func.max(db.AgentVersion.version)).where(db.AgentVersion.agent_id == agent_id))).scalar() or 0
        v = db.AgentVersion(agent_id=agent_id, version=last + 1, config=config, note=note[:500])
        s.add(v)
        a.current_version, a.updated_at = last + 1, db.now()
        if name:
            a.name = name
        await s.commit()
        return agent_json(a, v)


async def versions(agent_id: str) -> list[dict]:
    async with db.session() as s:
        rows = (await s.execute(select(db.AgentVersion).where(db.AgentVersion.agent_id == agent_id)
                                .order_by(db.AgentVersion.version.desc()))).scalars().all()
        calls = dict((await s.execute(select(db.Call.agent_version, func.count()).where(db.Call.agent_id == agent_id)
                                      .group_by(db.Call.agent_version))).all())
    return [{"version": v.version, "note": v.note, "created_at": v.created_at, "config": v.config,
             "calls": calls.get(v.version, 0)} for v in rows]


async def set_current(agent_id: str, version: int) -> bool:
    """Roll back (or forward) to an existing version."""
    async with db.session() as s:
        a = await s.get(db.Agent, agent_id)
        v = (await s.execute(select(db.AgentVersion).where(db.AgentVersion.agent_id == agent_id,
                                                           db.AgentVersion.version == version))).scalar_one_or_none()
        if not a or not v:
            return False
        a.current_version, a.updated_at = version, db.now()
        await s.commit()
        return True


async def archive(agent_id: str, archived: bool = True) -> bool:
    async with db.session() as s:
        a = await s.get(db.Agent, agent_id)
        if not a:
            return False
        a.archived, a.updated_at = archived, db.now()
        await s.commit()
        return True


async def catalogue(business_id: str | None = None) -> dict:
    """What the practice page lists: the same shape the console always used, with agent ids as the scenario ids."""
    out = {k: [] for k in KINDS}
    for a in await list_agents():
        if business_id and a["business_id"] != business_id:
            continue
        p = a["config"].get("persona", {})
        if a["kind"] == "trainer":
            out["trainer"].append({"id": a["id"], "label": f"{p.get('name')} · {p.get('label')} · {p.get('difficulty')}",
                                   "name": p.get("name"), "trait": p.get("label"), "difficulty": p.get("difficulty"),
                                   "about": p.get("public"), "version": a["version"]})
        elif a["kind"] == "buyer_qualification":
            out["buyer_qualification"].append({"id": a["id"], "version": a["version"],
                                               "label": f"{p.get('buyer_name')} · {p.get('enquiry')} · {p.get('city')}"})
        else:
            out["seller_pitch"].append({"id": a["id"], "version": a["version"],
                                        "label": f"{p.get('seller_name')} · {p.get('business')}"})
    return out


# ------------------------------------------------------------------ phone numbers
async def list_numbers() -> list[dict]:
    async with db.session() as s:
        rows = (await s.execute(select(db.PhoneNumber).order_by(db.PhoneNumber.created_at))).scalars().all()
    return [{"number": n.number, "agent_id": n.agent_id, "provider": n.provider, "business_id": n.business_id} for n in rows]


E164 = re.compile(r"^\+[1-9]\d{7,14}$")


async def put_number(number: str, agent_id: str | None, provider: str = "exotel",
                     business_id: str = DEFAULT_BUSINESS[0]) -> dict | None:
    async with db.session() as s:
        n = await s.get(db.PhoneNumber, number)
        if n is not None and n.business_id != business_id:
            return None                                       # another business's number
        if n is None:
            n = db.PhoneNumber(number=number, business_id=business_id, provider=provider)
            s.add(n)
        n.agent_id, n.provider = agent_id, provider
        await s.commit()
    return {"number": number, "agent_id": agent_id, "provider": provider}


async def delete_number(number: str, business_id: str | None = None) -> bool:
    async with db.session() as s:
        n = await s.get(db.PhoneNumber, number)
        if not n or (business_id and n.business_id != business_id):
            return False
        await s.delete(n)
        await s.commit()
        return True


async def agent_for_number(number: str) -> str | None:
    async with db.session() as s:
        n = await s.get(db.PhoneNumber, number)
        return n.agent_id if n else None


# ------------------------------------------------------------------ pre-publish checks
def flatten(d, prefix: str = "") -> dict:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}." if not isinstance(v, (dict,)) else f"{prefix}{k}."))
        if not d and prefix:
            out[prefix.rstrip(".")] = {}
        return {k.rstrip("."): v for k, v in out.items()}
    return {prefix.rstrip("."): d}


def diff(old: dict, new: dict) -> list[dict]:
    """Field-by-field changes between two configs: {"path", "change": added|removed|changed, "old", "new"}."""
    a, b = flatten(old or {}), flatten(new or {})
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a:
            out.append({"path": k, "change": "added", "new": b[k]})
        elif k not in b:
            out.append({"path": k, "change": "removed", "old": a[k]})
        elif a[k] != b[k]:
            out.append({"path": k, "change": "changed", "old": a[k], "new": b[k]})
    return out


def check(kind: str, config: dict, live: dict | None) -> dict:
    """What publishing this config would do, before it goes live: validation, the diff against the live version, the
    opening line through the output guards, the conversation plan, and the prompt size."""
    errors = validate(kind, config)
    out = {"ok": not errors, "errors": errors, "diff": diff(live or {}, config), "warnings": []}
    if errors:
        return out
    pb = playbook(kind, config)
    prompt = pb.system_prompt()
    out["prompt_chars"] = len(prompt)
    if live:
        try:
            out["prompt_chars_live"] = len(playbook(kind, live).system_prompt())
        except Exception:
            pass
    opening = pb.opening or ""
    if kind == "seller_pitch" and opening:
        from app.agent.claims import unapproved_promise
        why = unapproved_promise(opening)
        if why:
            out["warnings"].append(f"the opening line makes an unapproved promise ({why}); the live guard would replace it")
    if len(opening) > 220:
        out["warnings"].append(f"the opening line is long ({len(opening)} characters, ~{len(opening) // 15} s of speech)")
    if pb.flow_spec:
        plan = [f"ask {f['name'].replace('_', ' ')}" + (" (read back once)" if f.get("confirm") else "") +
                ("" if f.get("required") else " (optional)") for f in pb.flow_spec["fields"] if not f.get("after")]
        for st in pb.flow_spec.get("steps") or []:
            plan.append(f"{st['name']} (a statement)")
            plan += [f"ask {f['name'].replace('_', ' ')}" + (" (read back once)" if f.get("confirm") else "")
                     for f in pb.flow_spec["fields"] if f.get("after") == st["name"]]
        plan.append("close" + (f" with [[{pb.flow_spec['close']['tag']}]]" if (pb.flow_spec.get("close") or {}).get("tag") else ""))
        out["plan"] = plan
    elif pb.lead is not None:
        out["plan"] = ["confirm the product", "up to 2 key specs", "quantity (unit only if the product has several)",
                       "one read-back of the quantity", "city", "timeline", "purpose (asked once)", "close with a summary"]
    return out
