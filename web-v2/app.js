// Role-play console: live call (mic -> 16 kHz PCM16 over WebSocket, agent PCM16 24 kHz -> speakers), call library,
// analytics, quality and control tower. Echo cancellation / noise suppression come from the browser's WebRTC audio
// stack (getUserMedia constraints). The orb on the stage is driven by the real audio levels of both sides.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => x == null ? "–" : Math.round(x * 100) + "%";
const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const human = (s) => String(s || "").replace(/_/g, " ");

let mode = "trainer", scenario = null, modes = {}, plan = null, ws = null, micCtx = null, micStream = null, playCtx = null;
let sources = [], callStart = 0, timerId = null, latencies = [], libFilter = "all", libCache = [], showTests = false;
let callState = "idle", muted = false, micAnalyser = null, playAnalyser = null, playBus = null, turns = 0, evN = 0, got = {};

const ICON = {
  check: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  mic: '<svg viewBox="0 0 24 24"><rect x="9" y="2" width="6" height="12" rx="3"/><path d="M19 10v1a7 7 0 0 1-14 0v-1M12 18v4"/></svg>',
  micOff: '<svg viewBox="0 0 24 24"><path d="M2 2l20 20M9 9v2a3 3 0 0 0 5.1 2.1M15 9.3V5a3 3 0 0 0-5.7-1.3M19 10v1a7 7 0 0 1-1.2 3.9M5 10v1a7 7 0 0 0 11.4 5.4M12 18v4"/></svg>',
  sun: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>',
  moon: '<svg viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M7 4v16l13-8z"/></svg>',
  pause: '<svg viewBox="0 0 24 24"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>',
  back: '<svg viewBox="0 0 24 24"><path d="M15 18l-6-6 6-6"/></svg>',
  trainer: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/></svg>',
  buyer_qualification: '<svg viewBox="0 0 24 24"><path d="M21 8 12 3 3 8l9 5 9-5ZM3 8v8l9 5 9-5V8"/></svg>',
  seller_pitch: '<svg viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M8 7V5a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>',
};
const MODE_COPY = {
  trainer: { eyebrow: "Practice · Role-play", title: "Practice call", pick: "Choose a supplier", live: "Supplier",
    lede: "Pick a supplier, then call them. Speak Hindi, English or Hinglish, and interrupt any time, like a real call. Headphones work best." },
  buyer_qualification: { eyebrow: "Demo · AI agent", title: "Buyer call", pick: "Choose an enquiry", live: "Lead",
    lede: "The AI agent calls a buyer about their enquiry and qualifies it into a structured lead. You play the buyer." },
  seller_pitch: { eyebrow: "Demo · AI agent", title: "Seller pitch", pick: "Choose a seller", live: "Deal",
    lede: "The AI agent is the sales executive, so you can hear a model pitch. You play the seller." },
};
// avatar colour per person: stable, from a short curated set (never random per render)
const GRADS = [["#E8552A", "#F4A261"], ["#1F6FEB", "#76A9FA"], ["#7B61FF", "#B8A9FF"], ["#12805C", "#5CC9A0"], ["#B83280", "#F08BB4"], ["#A8650A", "#E2B656"]];
const grad = (id) => { let h = 0; for (const c of String(id)) h = (h * 31 + c.charCodeAt(0)) >>> 0; const [a, b] = GRADS[h % GRADS.length]; return `linear-gradient(135deg, ${a}, ${b})`; };
const initials = (n) => String(n || "?").split("·")[0].replace(/\b(ji|bhai)\b/gi, "").trim().split(/\s+/).filter(w => /\p{L}/u.test(w)).map(w => w[0]).join("").slice(0, 2).toUpperCase() || "?";

// ================================================================= theme
function theme() { return document.documentElement.dataset.theme || "dark"; }        // v2: night by default
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("theme", t); } catch (_) {}
  paintThemeBtn();
}
function paintThemeBtn() { $("themeBtn").innerHTML = theme() === "dark" ? ICON.sun : ICON.moon; }
$("themeBtn").onclick = () => setTheme(theme() === "dark" ? "light" : "dark");
paintThemeBtn();

// ================================================================= toasts + tooltips
function toast(text, kind = "") {
  const t = document.createElement("div");
  t.className = `toast ${kind}`; t.innerHTML = `<i class="d"></i><span>${esc(text)}</span>`;
  $("toasts").appendChild(t);
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 220); }, 3600);
}
const tip = $("tip");
function bindTips(root) {
  root.querySelectorAll("[data-tip]").forEach(el => {
    el.addEventListener("mousemove", e => { tip.textContent = el.dataset.tip; tip.style.opacity = 1; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY - 32 + "px"; });
    el.addEventListener("mouseleave", () => tip.style.opacity = 0);
  });
}

// ================================================================= router
const PAGES = ["overview", "call", "library", "detail", "agents", "scoreboard", "analytics", "quality", "control", "settings"];
function route() {
  const [, page = "overview", id] = location.hash.split("/");
  let p = PAGES.includes(page) ? page : "overview";
  if (id && (p === "call" || p === "library") && PAGES.includes("detail")) p = "detail";   // #/library/<id> (and old #/call/<id> links)
  PAGES.forEach(x => $("page-" + x).classList.toggle("hidden", x !== p));
  document.querySelectorAll(".nav a").forEach(a => a.classList.toggle("on", a.dataset.page === (p === "detail" ? "library" : p)));
  closeCmdk(); navCounts();
  if (p === "detail") return showDetail(id);
  clearInterval(liveTimer); clearInterval(ovTimer);
  if (p === "agents" && id) return loadAgents(id);              // #/agents/<id> (command palette, links)
  ({ settings: loadSettings, overview: loadOverview, library: loadLibrary, agents: loadAgents, scoreboard: loadScoreboard, analytics: loadAnalytics, quality: loadQuality, control: loadControl }[p] || (() => {}))();
}
window.addEventListener("hashchange", route);
let navT = 0;
async function navCounts() {            // the small counts beside Calls, Agents and Quality (refreshed at most once a minute)
  if (Date.now() - navT < 60e3) return; navT = Date.now();
  const [c, a] = await Promise.all([fetch("/api/calls?include_tests=false").then(r => r.ok ? r.json() : null).catch(() => null),
                                    fetch("/api/agents").then(r => r.ok ? r.json() : null).catch(() => null)]);
  if (!c) { navT = 0; return; }
  const set = (k, v) => { const el = $("navN-" + k); if (el) el.textContent = v ? Number(v).toLocaleString("en-IN") : ""; };
  set("library", c.length); set("agents", a && a.length); set("quality", c.filter(x => x.audit === "needs_review").length);
}

// ================================================================= setup
const GATE_MARK = '<span class="mark"><svg viewBox="0 0 24 24"><path d="M4 10v4M8 7v10M12 4v16M16 8v8M20 11v2"/></svg></span>';
const GATE_ART = `<section class="gate-art" aria-label="Asha"><canvas class="gate-orb" role="img" aria-label="A dithered voice orb lit like a planet; its light follows the pointer"></canvas>
  <div class="gate-copy"><div class="gate-brand">${GATE_MARK}<b>Asha</b><span>voice agents for IndiaMART</span></div>
    <h1>Every caller,<br><em>heard.</em></h1>
    <p>Asha calls buyers in Hinglish, understands what they need and hands verified suppliers a ready lead.</p>
    <div class="gate-stats" id="gateStats"></div></div>
  <p class="gate-hint">Move the pointer · the light follows</p></section>`;
const GATE_FOOT = `<div class="gate-status hidden" id="gateStatus"></div>`;
async function gateFacts() {          // real numbers only: shown when the server shares them before sign-in, otherwise left out
  const b = await fetch("/api/scoreboard?channel=all&days=7").then(r => r.ok ? r.json() : null).catch(() => null);
  if (b && b.calls != null) {
    const p50 = ((b.metrics || {}).v2v_p50_ms || {}).value;
    $("gateStats").innerHTML = [[b.calls.toLocaleString("en-IN"), "calls this week"], [b.qualified ?? 0, "leads qualified"], [p50 != null ? (p50 / 1000).toFixed(2) + " s" : "–", "median reply"]]
      .map(([v, l]) => `<span><b>${v}</b><small>${l}</small></span>`).join("");
  }
  const c = await fetch("/api/control").then(r => r.ok ? r.json() : null).catch(() => null);
  const ps = (c && c.provider_status) || {};
  if (Object.keys(ps).length) {
    const bad = Object.values(ps).filter(x => x !== "ok" && x !== "on-device").length;
    $("gateStatus").innerHTML = `<span class="st"><i class="${bad ? "warn" : "good"}"></i>${bad ? "Some providers are degraded" : "All systems normal"}</span><span>Speech, model and voice providers${bad ? `: ${bad} not answering, fallbacks active` : " are healthy"}</span>`;
    $("gateStatus").classList.remove("hidden");
  }
}
function gateShake(msg) { $("gateErr").textContent = msg; $("gate").classList.remove("shake"); void $("gate").offsetWidth; $("gate").classList.add("shake"); }
async function unlock() {          // signed out: accounts -> sign in; before the first account -> the access code
  if ($("gate")) return;
  const setup = location.hash.match(/^#\/setup\/(.+)$/);
  if (setup) return inviteSetup(setup[1]);
  const me = await fetch("/auth/me").then(r => r.json()).catch(() => ({}));
  if (me.mode === "accounts") {
    document.body.insertAdjacentHTML("beforeend", `<div class="gate">${GATE_ART}<section class="gate-side" aria-label="Sign in"><form class="gate-card" id="gate">
        <div class="gate-title"><h2>Sign in</h2><p>to your team's console</p></div>
        <label class="gate-fld">Work email<input class="input plain" id="gateEmail" type="email" autocomplete="username" placeholder="you@company.in" required></label>
        <label class="gate-fld">Password<input class="input plain" id="gatePw" type="password" autocomplete="current-password" required></label>
        <button class="btn primary" type="submit">Continue</button><div class="gate-err" id="gateErr"></div></form>${GATE_FOOT}</section></div>`);
    $("gateEmail").focus(); gateOrb();
    $("gate").onsubmit = async (e) => {
      e.preventDefault();
      const r = await fetch("/auth/login", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ email: $("gateEmail").value, password: $("gatePw").value }) });
      if (r.ok) return location.reload();
      gateShake("Email or password is wrong.");
    };
    return;
  }
  document.body.insertAdjacentHTML("beforeend", `<div class="gate">${GATE_ART}<section class="gate-side" aria-label="Sign in"><form class="gate-card" id="gate">
      <div class="gate-title"><h2>Sign in</h2><p>This workspace is private. Enter the access code you were given.</p></div>
      <label class="gate-fld">Access code<input class="input plain" id="gateCode" type="password" autocomplete="current-password" required></label>
      <button class="btn primary" type="submit">Continue</button><div class="gate-err" id="gateErr"></div></form>${GATE_FOOT}</section></div>`);
  $("gateCode").focus(); gateOrb();
  $("gate").onsubmit = async (e) => {
    e.preventDefault();
    const ok = (await fetch("/unlock", { method: "POST", body: JSON.stringify({ code: $("gateCode").value }) })).ok;
    if (ok) return location.reload();
    gateShake("That code didn't work. Check it and try again.");
  };
}
function inviteSetup(token) {      // the invited person chooses their own password
  document.body.insertAdjacentHTML("beforeend", `<div class="gate">${GATE_ART}<section class="gate-side" aria-label="Sign in"><form class="gate-card" id="gate">
      <div class="gate-title"><h2>Set your password</h2><p>You were invited to Asha Voice. Choose a password of 10 or more characters.</p></div>
      <label class="gate-fld">New password<input class="input plain" id="gatePw" type="password" autocomplete="new-password" minlength="10" required></label>
      <label class="gate-fld">Repeat it<input class="input plain" id="gatePw2" type="password" autocomplete="new-password" minlength="10" required></label>
      <button class="btn primary" type="submit">Activate account</button><div class="gate-err" id="gateErr"></div></form>${GATE_FOOT}</section></div>`);
  $("gatePw").focus(); gateOrb();
  $("gate").onsubmit = async (e) => {
    e.preventDefault();
    if ($("gatePw").value !== $("gatePw2").value) return gateShake("The two passwords are different.");
    const r = await fetch("/auth/setup", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ token, password: $("gatePw").value }) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return gateShake(d.detail || "That did not work.");
    $("gate").outerHTML = "";
    location.hash = "#/overview";
    unlock();
  };
}
if (/^#\/setup\//.test(location.hash)) unlock();
fetch("/api/modes").then(r => { if (r.status === 401) { unlock(); throw new Error("locked"); } return r.json(); }).then(d => {
  modes = d.modes; plan = d.plan;
  loadMe();
  setupTransport(!!d.livekit);
  setTimeout(prewarmWebRTC, 500);
  if (!d.call_library) {          // CALL_LIBRARY=off: recordings and transcripts are never served
    document.querySelector('.nav a[data-page="library"]').remove();
    PAGES.splice(PAGES.indexOf("library"), 1); PAGES.splice(PAGES.indexOf("detail"), 1);
  }
  $("providers").textContent = `${d.providers.stt} · ${d.providers.llm.split(":").pop()} · ${d.providers.tts_effective || d.providers.tts}`;
  fillPersonas();
  if (d.phone) setupPhoneCall();
}).catch(() => {});

// "Call my phone": the server asks Twilio to ring this number; the call then runs on the same engine, and appears
// in the call library / live panel like any other (source: phone)
async function watchPhoneCall(sid, msg) {
  // Exotel rings the phone first, then fetches our voicebot URL once the call is answered. If that never happens,
  // the flow points at an old tunnel address (it changes whenever this computer's connection drops).
  const t0 = Date.now();
  while (Date.now() - t0 < 45000) {
    await new Promise(r => setTimeout(r, 2000));
    const s = await fetch(`/api/phone/call/${sid}`).then(r => r.ok ? r.json() : {}).catch(() => ({}));
    if (s.reached) { msg.textContent = "connected"; setTimeout(() => { if (msg.textContent === "connected") msg.textContent = ""; }, 4000); return; }
  }
  msg.textContent = "";
  toast("Exotel rang your phone but could not reach the agent. The tunnel address has probably changed (this happens when this computer's internet drops): the Exotel flow needs the new address.", "bad");
}
function setupPhoneCall() {
  const f = $("phoneCall"), inp = $("phoneNum"), msg = $("phoneMsg"), btn = $("phoneBtn");
  f.hidden = false;
  try { inp.value = localStorage.getItem("phoneNum") || ""; } catch (e) {}
  f.onsubmit = async (e) => {
    e.preventDefault();
    if (ws) return toast("End the browser call first.", "bad");
    const to = inp.value.trim();
    try { localStorage.setItem("phoneNum", to); } catch (e) {}
    btn.disabled = true; msg.textContent = "dialling…";
    try {
      const r = await fetch("/api/phone/call", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ to, mode, agent_id: scenario, vary: varyDetails() }) });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
      msg.textContent = "ringing · pick up";
      toast(`Calling ${to}. ${personaName()} picks up when you answer.`, "ok");
      if (d.provider === "exotel" && d.call_sid) watchPhoneCall(d.call_sid, msg);
    } catch (err) {
      msg.textContent = ""; toast(err.message, "bad");
    } finally {
      setTimeout(() => { btn.disabled = false; if (msg.textContent.startsWith("ringing")) msg.textContent = ""; }, 8000);
    }
  };
}
fetch("/api/control").then(r => r.json()).then(c => {
  const st = Object.values(c.provider_status || {});
  const degraded = st.some(s => s !== "ok" && s !== "on-device");
  $("sideFoot").className = "health " + (degraded ? "warn" : "ok");
  $("sideFoot").innerHTML = `<i class="dot"></i><span>${degraded ? "Degraded · fallbacks active" : "All providers healthy"}</span>`;
}).catch(() => {});

document.querySelectorAll("#modes button").forEach(b => b.onclick = () => {
  if (ws) return;
  document.querySelectorAll("#modes button").forEach(x => x.classList.toggle("on", x === b));
  mode = b.dataset.mode; fillPersonas(); renderLead({}); prewarmWebRTC();
});
function selected() { return (modes[mode] || []).find(x => x.id === scenario) || {}; }
function personaName(s = selected()) { return mode === "trainer" ? (s.name || "The supplier") : String(s.label || "").split(" · ")[0]; }
function aiName() { return mode === "trainer" ? personaName().split(" ")[0] : "Asha"; }

function fillPersonas() {
  const list = modes[mode] || [], copy = MODE_COPY[mode];
  scenario = list[0] && list[0].id;
  $("modeEyebrow").textContent = copy.eyebrow; $("modeTitle").textContent = copy.title; $("modeLede").textContent = copy.lede;
  $("pickLabel").textContent = copy.pick; $("pickHint").textContent = `${list.length} available`;
  $("liveTabLabel").textContent = copy.live;
  $("personas").innerHTML = list.map((s, i) => {
    const trainer = mode === "trainer";
    const [name, ...rest] = trainer ? [s.name] : s.label.split(" · ");
    return `<button class="persona ${i ? "" : "on"}" data-id="${esc(s.id)}">
      <span class="tick">${ICON.check}</span>
      <div class="top"><span class="pa" style="background:${grad(s.id)}">${esc(initials(name))}</span>
        <div><div class="nm">${esc(name)}</div><div class="tr">${esc(trainer ? s.trait : rest.join(" · "))}</div></div></div>
      ${trainer ? `<div class="ab">${esc(s.about)}</div><span class="diff ${esc(s.difficulty)}"><i><b></b><b></b><b></b></i>${esc(s.difficulty)}</span>` : ""}
    </button>`;
  }).join("");
  document.querySelectorAll("#personas .persona").forEach(b => b.onclick = () => {
    if (ws) return;
    document.querySelectorAll("#personas .persona").forEach(x => x.classList.toggle("on", x === b));
    scenario = b.dataset.id; renderBrief(); idleHead(); prewarmWebRTC();
  });
  $("leadTitle").textContent = mode === "trainer" ? "Supplier mood" : mode === "seller_pitch" ? "Deal notes" : "Lead capture";
  $("tabBrief").classList.toggle("hidden", mode !== "trainer");
  setTab(mode === "trainer" ? "brief" : "live");
  renderBrief(); renderLead({}); idleHead();
}
function aiAvatar() {                 // the header shows the AI side of the call: the persona, or Asha the agent
  const s = selected();
  $("avatar").textContent = initials(mode === "trainer" ? personaName(s) : "Asha");
  $("avatar").style.background = grad(mode === "trainer" ? s.id || "x" : "asha");
}
function idleHead() {                 // before a call: the header previews who you're about to call
  if (ws) return;
  const n = personaName();
  $("title").textContent = !n ? "Ready when you are" : mode === "trainer" ? `Call ${n}` : `Asha calls ${n}`;
  aiAvatar();
  if (callState === "idle" || callState === "ended") caption();
}
$("callBtn").onclick = () => ws ? endCall() : startCall();

// ================================================================= rail tabs
function setTab(name) {
  document.querySelectorAll(".tabsbar button").forEach(b => { const on = b.dataset.tab === name; b.classList.toggle("on", on); if (on) b.classList.remove("fresh"); });
  document.querySelectorAll(".rail [data-panel]").forEach(p => p.classList.toggle("hidden", p.dataset.panel !== name));
}
document.querySelectorAll(".tabsbar button").forEach(b => b.onclick = () => setTab(b.dataset.tab));
function ping(tab) { const b = document.querySelector(`.tabsbar button[data-tab="${tab}"]`); if (b && !b.classList.contains("on")) b.classList.add("fresh"); }

// ================================================================= keyboard
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable) return;
  const onCall = !$("page-call").classList.contains("hidden");
  if (e.code === "Space" && onCall && e.target.tagName !== "BUTTON" && !$("callBtn").disabled) { e.preventDefault(); $("callBtn").click(); }
  else if (e.key === "m" || e.key === "M") { if (ws) toggleMute(); }
  else if (e.key === "t" || e.key === "T") setTheme(theme() === "dark" ? "light" : "dark");
  else if (/^[1-8]$/.test(e.key)) { const a = document.querySelectorAll(".nav a")[+e.key - 1]; if (a) location.hash = a.getAttribute("href"); }
});

// ================================================================= mic capture (AudioWorklet)
const WORKLET = `
class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.buf = new Int16Array(512); this.n = 0; }
  process(inputs) {
    const ch = inputs[0][0]; if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === 512) { this.port.postMessage(this.buf.buffer.slice(0)); this.n = 0; }  // 32 ms frames
    }
    return true;
  }
}
registerProcessor("mic", Mic);`;

async function startMic() {
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
  });
  micCtx = new AudioContext({ sampleRate: 16000 });          // browser resamples the mic for us
  await micCtx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  const node = new AudioWorkletNode(micCtx, "mic");
  node.port.onmessage = (e) => { if (ws && ws.readyState === 1) ws.send(e.data); };
  const src = micCtx.createMediaStreamSource(micStream);
  src.connect(node);
  micAnalyser = micCtx.createAnalyser(); micAnalyser.fftSize = 512; src.connect(micAnalyser);
  setMuted(false);
}
function setMuted(m) {       // muted = the track sends silence, so the server's VAD and turn-taking simply hear nothing
  muted = m;
  if (micStream) micStream.getAudioTracks().forEach(t => t.enabled = !m);
  $("muteBtn").classList.toggle("on", m); $("muteBtn").innerHTML = m ? ICON.micOff : ICON.mic;
  $("muteBtn").title = m ? "Unmute (M)" : "Mute microphone (M)";
}
function toggleMute() { if (!micStream) return; setMuted(!muted); moment(muted ? "Microphone muted" : "Microphone on", muted ? "warn" : "you"); }
$("muteBtn").onclick = toggleMute;
$("muteBtn").innerHTML = ICON.mic;

// ================================================================= playback (interruptible)
// Scheduling, the jitter buffer and "what has the caller actually heard" live in web/playout.js (unit-tested in
// Node); this file only turns its decisions into Web Audio calls and reports them to the server.
let playout = null, rttMs = null, reportTimer = 0, pingTimer = 0, reportedStart = new Set(), reportedDone = new Set();
const sendCtl = (d) => {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify(d));
  else if (lkRoom && lkRoom.state === "connected")
    lkRoom.localParticipant.publishData(new TextEncoder().encode(JSON.stringify(d)), { reliable: true, topic: "asha" }).catch(() => {});
};
function playPcm(buf) {
  if (!playout || !playout.accepts()) return;          // audio of a cleared generation, still in flight: drop it
  const i16 = new Int16Array(buf), f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const ab = playCtx.createBuffer(1, f32.length, 24000);
  ab.copyToChannel(f32, 0);
  const now = playCtx.currentTime, start = playout.schedule(ab.duration, now);
  if (start == null) return;
  const s = playCtx.createBufferSource(); s.buffer = ab; s.connect(playBus);
  s.start(start);
  sources.push(s); s.onended = () => { sources = sources.filter(x => x !== s); };
  const seg = playout.seg;
  if (!reportedStart.has(seg)) {                        // the server measures latency at the caller's speaker from this
    reportedStart.add(seg);
    sendCtl({ type: "playout", seg, gen: playout.gen, played_ms: 0, state: "queued", audible_in_ms: Math.round((start - now) * 1000), rtt_ms: rttMs });
  }
}
function reportPlayout() {
  if (!playout || !playCtx) return;
  const now = playCtx.currentTime, seg = playout.current(now);
  if (seg == null) return;
  const state = playCtx.state === "suspended" ? "paused" : playout.state(seg, now);
  if (state === "done") { if (reportedDone.has(seg)) return; reportedDone.add(seg); }
  sendCtl({ type: "playout", seg, gen: playout.gen, played_ms: Math.round(playout.played(seg, now) * 1000), state, rtt_ms: rttMs });
}
function clearPlayback(gen) {        // barge-in: drop everything queued, instantly, and say exactly what was heard
  sources.forEach(s => { try { s.stop(); } catch (_) {} }); sources = [];
  if (playout && playCtx) {
    const cut = playout.onClear(gen ?? playout.gen + 1, playCtx.currentTime);
    if (cut) sendCtl({ type: "playout", seg: cut.seg, gen: playout.gen, played_ms: Math.round(cut.played * 1000), state: "cleared", rtt_ms: rttMs });
  }
  if (playCtx && playCtx.state === "suspended") playCtx.resume();
}
// two-stage barge-in: the server pauses us the instant the caller talks over the agent, then resumes (false alarm)
// or sends "clear" (real interruption). Suspending the context freezes the schedule, so resume continues mid-word.
function pausePlayback() { if (playCtx && playCtx.state === "running") playCtx.suspend(); }
function resumePlayback() { if (playCtx && playCtx.state === "suspended") playCtx.resume(); }

// ================================================================= call lifecycle
let transport = "ws", lkRoom = null;
function setupTransport(enabled) {
  const box = $("transport"); if (!box) return;
  box.hidden = !enabled;
  if (!enabled) { transport = "ws"; return; }
  try { transport = localStorage.getItem("transport") === "webrtc" ? "webrtc" : "ws"; } catch (_) {}
  const paint = () => { box.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.t === transport));
    $("transportHint").textContent = transport === "webrtc" ? "Opus over UDP · ~4× less data" : "raw audio over TCP"; };
  box.querySelectorAll("button").forEach(b => b.onclick = () => { if (ws || lkRoom) return; transport = b.dataset.t;
    try { localStorage.setItem("transport", transport); } catch (_) {} paint(); transport === "webrtc" ? prewarmWebRTC() : dropWarm(); });
  paint();
}
// WebRTC is connected BEFORE Start (pre-warm): picking an agent quietly joins a room, the agent joins too, and the
// signalling, ICE and DTLS handshakes finish in the background. Start then only publishes the mic and says "begin",
// so the first words come as fast as on the WebSocket line (on a lossy network the setup took 3-7 s when it ran after
// Start). A warm room nobody starts is released by the server after 90 s and re-warmed on the next pick.
let lkWarm = null, warmTimer = null;
function lkWire(room, LK) {
  room.on(LK.RoomEvent.DataReceived, (payload, participant, kind, topic) => {
    if (topic !== "asha") return;
    let m; try { m = JSON.parse(new TextDecoder().decode(payload)); } catch (_) { return; }
    if (m.type === "agent_ready") { if (lkWarm && lkWarm.room === room) { lkWarm.ready = true; $("transportHint").textContent = "WebRTC line ready"; } return; }
    if (m.type === "seg_on_air") { if (lkRoom === room) onAirMark(m); return; }
    if (lkRoom === room) onEvent(m);
  });
  room.on(LK.RoomEvent.TrackSubscribed, (track) => {
    if (track.kind !== "audio") return;
    document.querySelectorAll("#lkAudio").forEach(e => e.remove());    // exactly one player for the agent's voice
    const el = track.attach(); el.id = "lkAudio"; el.autoplay = true; document.body.appendChild(el);
    room._agentTrack = track;
    if (lkRoom === room) {             // a pre-warmed room is wired at Start (startCallWebRTC), on that call's meter
      if (playCtx && playAnalyser) { try { playCtx.createMediaStreamSource(new MediaStream([track.mediaStreamTrack])).connect(playAnalyser); } catch (_) {} }
      watchOnsets(track);
    }
  });
  room.on(LK.RoomEvent.ParticipantDisconnected, (p) => { if (p.identity === "asha") { if (lkRoom === room) stopLocal(); else dropWarm(); } });
  room.on(LK.RoomEvent.Disconnected, () => { if (lkRoom === room) { document.querySelectorAll("#lkAudio").forEach(e => e.remove()); lkRoom = null; stopLocal(); } });
}
// ---- WebRTC: when did the caller HEAR each reply? The voice is one continuous track, so the agent marks the moment a
// reply's first audible frame enters it ("seg_on_air"), and we report the first sound heard after that marker. The
// marker usually arrives before the sound (data is not jitter-buffered), so a sound up to 300 ms before it also counts.
let onsets = [], onAir = [], onsetTimer = 0;
const ONSET_RMS = 0.01, ONSET_QUIET_MS = 150, MARK_EARLY_MS = 300, MARK_TTL_MS = 3000;
function watchOnsets(track) {
  clearInterval(onsetTimer); onsets = []; onAir = [];
  if (!playCtx) return;
  let an;
  try { an = playCtx.createAnalyser(); an.fftSize = 256; playCtx.createMediaStreamSource(new MediaStream([track.mediaStreamTrack])).connect(an); }
  catch (_) { return; }
  const buf = new Float32Array(an.fftSize);
  let loud = false, quietFrom = performance.now();
  onsetTimer = setInterval(() => {
    an.getFloatTimeDomainData(buf);
    let e = 0; for (const v of buf) e += v * v;
    const now = performance.now(), on = Math.sqrt(e / buf.length) > ONSET_RMS;
    if (on && !loud && now - quietFrom >= ONSET_QUIET_MS) { onsets.push(now + (playCtx.outputLatency || 0) * 1000); matchOnAir(); }   // + the speaker's own delay
    if (!on && loud) quietFrom = now;
    loud = on;
    if (onsets.length > 50) onsets.splice(0, onsets.length - 50);
  }, 10);
}
function onAirMark(m) { onAir.push({ seg: m.seg, gen: m.gen, at: performance.now() }); matchOnAir(); }
function matchOnAir() {
  const now = performance.now();
  onAir = onAir.filter(k => now - k.at < MARK_TTL_MS);
  for (const k of [...onAir]) {
    const heard = onsets.find(t => t >= k.at - MARK_EARLY_MS);
    if (heard == null) continue;
    onsets = onsets.filter(t => t > heard);
    onAir.splice(onAir.indexOf(k), 1);
    sendCtl({ type: "playout", seg: k.seg, gen: k.gen, played_ms: Math.max(0, Math.round(now - heard)), state: "playing",
              audible_in_ms: Math.round(heard - now), rtt_ms: rttMs });       // played so far: audible since `heard`
  }
}
function dropWarm() {
  clearTimeout(warmTimer);
  if (lkWarm) { const r = lkWarm.room; lkWarm = null; r.disconnect().catch(() => {}); document.querySelectorAll("#lkAudio").forEach(e => e.remove()); }
}
async function prewarmWebRTC() {
  if (transport !== "webrtc" || ws || lkRoom || !scenario || !window.LivekitClient) return;
  if (lkWarm && lkWarm.agent === scenario && lkWarm.mode === mode) return;
  dropWarm();
  const LK = window.LivekitClient, want = { agent: scenario, mode };
  $("transportHint").textContent = "connecting WebRTC…";
  const r = await fetch("/api/livekit/session", { method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ mode, agent_id: scenario, vary: varyDetails(), prewarm: true }) }).catch(() => null);
  if (!r || !r.ok || scenario !== want.agent || mode !== want.mode) return;        // the pick changed meanwhile
  const s = await r.json();
  const room = new LK.Room({ adaptiveStream: false, dynacast: false,
    audioCaptureDefaults: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  lkWarm = { room, agent: want.agent, mode: want.mode, ready: false };
  lkWire(room, LK);
  try { await room.connect(s.url, s.token); } catch (_) { dropWarm(); return; }
  warmTimer = setTimeout(() => { dropWarm(); $("transportHint").textContent = "Opus over UDP"; }, 85000);   // the server lets go at 90 s
}
async function startCallWebRTC() {
  if (!window.LivekitClient) { toast("WebRTC library did not load. Check your connection or use the Internet line.", "bad"); return stopLocal(); }
  const LK = window.LivekitClient;
  if (lkWarm && lkWarm.agent === scenario && lkWarm.mode === mode && lkWarm.room.state === "connected") {
    lkRoom = lkWarm.room; lkWarm = null; clearTimeout(warmTimer);          // the warm line: no setup left to do
  } else {
    dropWarm();
    const r = await fetch("/api/livekit/session", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ mode, agent_id: scenario, vary: varyDetails(), prewarm: true }) });
    const s = await r.json().catch(() => ({}));
    if (!r.ok) { toast(s.detail || "Could not start the WebRTC call.", "bad"); return stopLocal(); }
    lkRoom = new LK.Room({ adaptiveStream: false, dynacast: false,
      audioCaptureDefaults: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
    lkWire(lkRoom, LK);
    try { await lkRoom.connect(s.url, s.token); } catch (e) { toast("Could not join the WebRTC call: " + (e.message || e), "bad"); return stopLocal(); }
  }
  if (lkRoom._agentTrack) { try { playCtx.createMediaStreamSource(new MediaStream([lkRoom._agentTrack.mediaStreamTrack])).connect(playAnalyser); } catch (_) {} watchOnsets(lkRoom._agentTrack); }
  clearInterval(pingTimer); pingTimer = setInterval(() => sendCtl({ type: "ping", c: performance.now() }), 2000);
  try {
    await lkRoom.localParticipant.setMicrophoneEnabled(true);
  } catch (e) {
    const mic = e && (e.name === "NotAllowedError" || /permission|denied/i.test(e.message || ""));
    toast(mic ? "Microphone blocked. Allow mic access for this site and try again." : "Could not start the microphone: " + (e.message || e), "bad");
    try { await lkRoom.disconnect(); } catch (_) {} return;
  }
  const pub = [...lkRoom.localParticipant.audioTrackPublications.values()][0];
  if (pub && pub.track) {            // mute + the "You" level meter work on the same track the room sends
    micStream = new MediaStream([pub.track.mediaStreamTrack]);
    micCtx = new AudioContext();
    micAnalyser = micCtx.createAnalyser(); micAnalyser.fftSize = 512;
    micCtx.createMediaStreamSource(micStream).connect(micAnalyser);
    setMuted(false);
  }
  await lkRoom.localParticipant.publishData(new TextEncoder().encode(JSON.stringify({ type: "begin" })), { reliable: true, topic: "asha" });
}
async function startCall() {
  resetCall();
  if (playCtx) playCtx.close().catch(() => {});
  playCtx = new AudioContext();
  playBus = playCtx.createGain();
  playAnalyser = playCtx.createAnalyser(); playAnalyser.fftSize = 512;
  playBus.connect(playAnalyser);
  // WebRTC: LiveKit already plays the agent through its own <audio> element; the meter chain must stay silent, or
  // the voice plays twice with two different delays (heard as an echo / double voice, and more of it leaks into the mic)
  if (transport !== "webrtc") playAnalyser.connect(playCtx.destination);
  playout = new Playout(); reportedStart = new Set(); reportedDone = new Set(); rttMs = null;
  clearInterval(reportTimer); clearInterval(pingTimer);
  reportTimer = setInterval(reportPlayout, 250);
  pingTimer = setInterval(() => sendCtl({ type: "ping", c: performance.now() }), 2000);
  setState("connecting", "connecting");
  $("setup").classList.add("locked"); $("muteBtn").disabled = false;
  if (transport === "webrtc") {
    $("callLabel").textContent = "End call"; $("callBtn").classList.add("danger");
    callStart = Date.now(); $("timer").classList.add("live");
    timerId = setInterval(() => $("timer").textContent = mmss((Date.now() - callStart) / 1000), 500);
    clearInterval(reportTimer); clearInterval(pingTimer);       // WebRTC reports playback itself
    return startCallWebRTC();
  }
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = async () => {
    ws.send(JSON.stringify({ type: "start", mode, agent_id: scenario, vary: varyDetails() }));
    try { await startMic(); }
    catch (e) { toast("Microphone blocked. Allow mic access for this site and try again.", "bad"); endCall(); }
  };
  ws.onmessage = (e) => typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : playPcm(e.data);
  ws.onclose = () => stopLocal();
  ws.onerror = () => toast("Connection to the call server failed.", "bad");
  $("callLabel").textContent = "End call"; $("callBtn").classList.add("danger");
  callStart = Date.now(); $("timer").classList.add("live");
  timerId = setInterval(() => $("timer").textContent = mmss((Date.now() - callStart) / 1000), 500);
}
function endCall() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "end" }));
  if (lkRoom) lkRoom.localParticipant.publishData(new TextEncoder().encode(JSON.stringify({ type: "end" })), { reliable: true, topic: "asha" }).catch(() => {});
  stopMic(); clearPlayback(); $("callBtn").disabled = true; $("muteBtn").disabled = true;
  clearInterval(timerId); $("timer").classList.remove("live");
  setState("scoring", "scoring");
}
function stopMic() { if (micStream) micStream.getTracks().forEach(t => t.stop()); if (micCtx) micCtx.close(); micStream = micCtx = micAnalyser = null; }
function stopLocal() {
  if (lkRoom) { const r = lkRoom; lkRoom = null; r.disconnect().catch(() => {}); document.querySelectorAll("#lkAudio").forEach(e => e.remove());
    setTimeout(prewarmWebRTC, 1500); }
  stopMic(); clearInterval(timerId); clearInterval(reportTimer); clearInterval(pingTimer); clearInterval(onsetTimer); ws = null;
  $("callLabel").textContent = "Start call"; $("callBtn").classList.remove("danger"); $("callBtn").disabled = false;
  $("setup").classList.remove("locked"); $("muteBtn").disabled = true; setMuted(false); $("timer").classList.remove("live");
  $("partial").innerHTML = "";
  if (got.error) { setState("idle", got.error === "busy" ? "lines busy" : "idle"); $("timer").textContent = "00:00"; return; }
  setState(got.scorecard ? "ended" : callState === "connecting" ? "idle" : "ended", got.scorecard || callState !== "connecting" ? "call ended" : "idle");
}

// state = what the call is doing right now; the pill, the caption and the orb all follow it
let headSaved = null;
function callHeader(on) {
  if (on) {
    if (!headSaved) headSaved = [$("modeEyebrow").textContent, $("modeTitle").innerHTML];
    const sel = document.querySelector("#personas .persona.on .nm"), person = sel ? sel.textContent : "you";
    const ai = mode === "trainer" ? person : "Asha", human_ = mode === "trainer" ? "you" : person;
    $("modeEyebrow").textContent = `${headSaved[0]} · ${$("title") ? $("title").textContent : ""}`.replace(/ · $/, "");
    $("modeTitle").innerHTML = `${esc(ai)} <span class="h1-muted">with</span> ${esc(human_)}`;
  } else if (headSaved) { $("modeEyebrow").textContent = headSaved[0]; $("modeTitle").innerHTML = headSaved[1]; headSaved = null; }
}
function setState(s, label) {
  callState = s;
  callHeader(!!ws && s !== "idle" && s !== "ended");
  if (s === "ended" || s === "idle") $("nextBar").classList.add("hidden");
  $("stage").classList.toggle("idle", s === "idle" || s === "ended");
  $("status").className = "state-pill " + s; $("status").textContent = label || s;
  caption();
}
function caption() {
  const n = aiName(), you = orb.you > 0.035 && !muted;
  const map = {
    idle: ["Ready when you are", mode === "trainer" ? `${personaName()} picks up first. Introduce yourself.` : "Asha speaks first. Answer as the " + (mode === "seller_pitch" ? "seller." : "buyer.")],
    connecting: ["Connecting…", "Opening the line and your microphone"],
    listening: muted ? ["Muted", "Press M to unmute"] : you ? ["Listening…", "It waits until you've finished your thought"] : ["Your turn", "Speak whenever you're ready"],
    thinking: [`${n} is thinking…`, "Streaming the reply phrase by phrase"],
    speaking: [`${n} is speaking`, "Talk over it any time; it stops for you"],
    paused: ["You cut in", "Paused mid-word: yields if you keep talking"],
    scoring: ["Scoring your call…", "Rubric with evidence, then a second-model audit"],
    ended: ["Call ended", got.scorecard ? "Your scorecard is below" : "Start another call any time"],
  }[callState] || ["", ""];
  if ($("cap1").textContent !== map[0]) $("cap1").textContent = map[0];
  if ($("cap2").textContent !== map[1]) $("cap2").textContent = map[1];
}
let momentT = 0;
function moment(text, kind = "") {      // a short-lived chip on the stage for things that just happened
  const m = $("moment"); m.className = `moment show ${kind}`; m.querySelector("span").textContent = text;
  clearTimeout(momentT); momentT = setTimeout(() => m.classList.remove("show"), 2600);
}

// ================================================================= the orb (canvas, audio-reactive)
const orb = { amp: 0, you: 0, ai: 0, spin: 0 };
const ORB = {           // [core, highlight, rim] per state — marigold = Asha, indigo = the caller, teal = thinking
  light: { idle: ["#E3B067", "#FFF4E0", "#B9A37A"], listening: ["#1F5FC4", "#D6E4FB", "#173F86"], thinking: ["#138A7F", "#D2F1EC", "#0D5C55"],
           speaking: ["#E39B2D", "#FFE9C7", "#9A5A06"], paused: ["#9A6A06", "#F6E3B4", "#6E4A04"] },
  dark: { idle: ["#C98A2E", "#FFE3B0", "#4A3418"], listening: ["#5E9BF0", "#CFE0FF", "#2B4F8F"], thinking: ["#2EC4B6", "#C9F2EC", "#13665E"],
          speaking: ["#F2A93B", "#FFE3B0", "#9A5A10"], paused: ["#E9C46A", "#F7E6B5", "#8A6A1C"] },
};
const rgba = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
const tdBuf = new Float32Array(512);
function level(an) {
  if (!an) return 0;
  an.getFloatTimeDomainData(tdBuf);
  let s = 0; for (let i = 0; i < tdBuf.length; i++) s += tdBuf[i] * tdBuf[i];
  return Math.sqrt(s / tdBuf.length);
}
const cv = $("orb"), g2 = cv.getContext("2d");
// the voice orb's light follows the pointer over the stage (option D); still when nothing changes
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
let stagePtr = null;
$("stage").addEventListener("mousemove", (e) => { if (REDUCED) return; const r = cv.getBoundingClientRect(); stagePtr = { x: e.clientX - r.left, y: e.clientY - r.top }; });
$("stage").addEventListener("mouseleave", () => { stagePtr = null; });
const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
const hexRGB = (h) => { const n = parseInt(h.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
const VU = 10;
$("vuYou").innerHTML = $("vuAi").innerHTML = "<i></i>".repeat(VU);
function vu(el, v) { const n = Math.round(Math.min(1, v * 9) * VU); el.querySelectorAll("i").forEach((b, i) => b.classList.toggle("on", i < n)); }
let lastCap = 0;
function frame(now) {
  requestAnimationFrame(frame);
  if (document.hidden || $("page-call").classList.contains("hidden")) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1), W = cv.clientWidth * dpr, H = cv.clientHeight * dpr;
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  orb.you += ((muted ? 0 : level(micAnalyser)) - orb.you) * 0.35;
  orb.ai += (level(playAnalyser) - orb.ai) * 0.35;
  if (now - lastCap > 120) { vu($("vuYou"), orb.you); vu($("vuAi"), orb.ai); if (callState === "listening") caption(); lastCap = now; }
  const st = ORB[theme()][callState] ? callState : "idle";
  const [c1, c2, c3] = ORB[theme()][st];
  let target = 0.05;                                                   // idle: still (no breathing)
  if (st === "speaking") target = 0.1 + Math.min(0.75, orb.ai * 5);
  else if (st === "listening" || st === "paused") target = 0.06 + Math.min(0.75, orb.you * 5);
  else if (st === "thinking") target = 0.16 + 0.06 * Math.sin(now / 160);
  orb.amp += (target - orb.amp) * 0.16;
  // light direction eases towards the pointer; at rest it sits top-left
  if (orb.lx === undefined) { orb.lx = -0.55; orb.ly = -0.6; }
  const clamp = (v) => Math.max(-1, Math.min(1, v));
  const tlx = stagePtr ? clamp((stagePtr.x * dpr - W / 2) / (W * 0.3)) : -0.55, tly = stagePtr ? clamp((stagePtr.y * dpr - H * 0.42) / (H * 0.35)) : -0.6;
  orb.lx += (tlx - orb.lx) * 0.08; orb.ly += (tly - orb.ly) * 0.08;
  const busy = st === "thinking" || callState === "connecting" || callState === "scoring";
  if (busy) orb.spin += 0.045;
  const key = [W, H, st, theme(), orb.lx.toFixed(3), orb.ly.toFixed(3), orb.amp.toFixed(3), busy ? orb.spin.toFixed(2) : 0].join("|");
  if (key === orb.key) return;                                          // nothing changed: the last frame stays
  orb.key = key;
  const a = orb.amp, cell = 3 * dpr, cols = Math.ceil(W / cell), rows = Math.ceil(H / cell);
  const cx = W / 2 / cell, cy = H * 0.42 / cell, R = Math.min(W, H) * 0.27 * (1 + a * 0.2) / cell;
  const core = hexRGB(c1), lite = hexRGB(c2), rim = hexRGB(c3);
  const ll = Math.hypot(orb.lx, orb.ly, 0.8), Lx = orb.lx / ll, Ly = orb.ly / ll, Lz = 0.8 / ll;
  g2.clearRect(0, 0, W, H);
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const dx = (i - cx) / R, dy = (j - cy) / R, r2 = dx * dx + dy * dy, thr = (BAYER[(j & 3) * 4 + (i & 3)] + 0.5) / 16;
    if (r2 > 1) {                                                       // halo: grows with the voice
      const halo = (0.12 + 0.45 * a) * Math.exp(-(Math.sqrt(r2) - 1) * 5);
      if (halo <= thr) continue;
      g2.fillStyle = `rgba(${core[0]},${core[1]},${core[2]},0.3)`; g2.fillRect(i * cell, j * cell, cell * 0.8, cell * 0.8); continue;
    }
    const nz = Math.sqrt(1 - r2), dif = Math.max(0, dx * Lx + dy * Ly + nz * Lz), spec = Math.pow(Math.max(0, 2 * dif * nz - Lz), 18);
    const l = 0.08 + 0.85 * dif + 0.35 * spec + 0.2 * a;
    if (l <= thr) continue;
    if (spec > 0.7) { g2.fillStyle = "rgba(255,246,226,0.9)"; }
    else {
      const m = Math.min(1, l * 1.2), c = m < 0.5 ? rim.map((v, k) => Math.round(v + (core[k] - v) * m * 2)) : core.map((v, k) => Math.round(v + (lite[k] - v) * (m - 0.5) * 1.2));
      g2.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${(0.5 + 0.5 * m).toFixed(2)})`;
    }
    g2.fillRect(i * cell, j * cell, cell * 0.8, cell * 0.8);
  }
  if (busy) {                                                           // thinking / connecting / scoring: an orbiting arc
    g2.lineWidth = 2 * dpr; g2.lineCap = "round"; g2.strokeStyle = rgba(st === "thinking" ? c1 : (theme() === "dark" ? "#A3A19A" : "#5F5E59"), 0.8);
    g2.beginPath(); g2.arc(W / 2, H * 0.42, R * cell * 1.45, orb.spin, orb.spin + Math.PI * 0.55); g2.stroke();
  }
}
requestAnimationFrame(frame);

// ================================================================= server events
const EVENTS = {     // kind -> [label, dot colour, stage moment?]
  barge_in: ["You interrupted, it stopped", "you", true], soft_pause: ["You started talking, it paused", "you", false],
  resumed: ["False alarm, it resumed", "", false], premature_endpoint: ["Replied too early, took it back", "warn", true],
  hold_floor: ["Waited: you sounded mid-thought", "think", true], silence_check: ["Long silence, checked in", "think", false],
  silence_timeout: ["Silence timeout", "warn", true], max_duration: ["Maximum call length reached", "warn", true],
  asr_rescue: ["Recovered words the recogniser dropped", "", false], caller_emotion: ["Caller emotion", "accent", false],
  speech_rate: ["Speaking pace adjusted", "", false], abuse: ["Abusive language: warning", "bad", true],
  llm_fallback: ["Switched to a backup model", "warn", true], latency_guard: ["Acknowledged to avoid dead air", "think", false],
  narration_dropped: ["Guard: dropped narration", "", false], persona_guard: ["Guard: kept the persona in character", "", false],
  guard_ungrounded: ["Guard: removed an unverified claim", "", false], repeat_regenerated: ["Guard: avoided repeating itself", "", false],
  meeting_booked: ["Meeting booked", "good", true], follow_up: ["Follow-up agreed", "good", true], end_call: ["They ended the call", "bad", true],
  handoff: ["Handed off to a human", "accent", true], whatsapp: ["Moved to WhatsApp", "accent", true],
  caller_ended: ["Call ended by you", "", false], call_ended: ["Call ended", "", false], error: ["Error", "bad", true],
};
function onEvent(m) {
  switch (m.type) {
    case "ready": if (m.about) { const ab = $("aboutLine"); if (ab) ab.textContent = m.about; }
      $("title").textContent = m.title; aiAvatar(); break;
    case "state": setState(m.state); break;
    case "user_partial": $("partial").innerHTML = m.text ? `<span>${esc(m.text)}</span>` : ""; break;
    case "user_final": $("partial").innerHTML = ""; addMsg("user", m.text, youLabel(), false, null, m.confidence); break;
    case "agent_text": {
      const last = [...document.querySelectorAll("#transcript .msg.assistant")].pop();
      if (m.replace && last) {                    // interrupted after the full text arrived: cut the bubble back
        last.classList.add("interrupted");
        last.querySelector(".bub").textContent = m.text || "…";
        last.querySelector(".tag") || last.querySelector(".who").insertAdjacentHTML("beforeend", '<span class="tag">· cut off</span>');
      } else if (m.text) addMsg("assistant", m.text, aiLabel(), m.interrupted);
      break;
    }
    case "seg": if (playout) playout.onSeg(m.gen, m.seg); break;
    case "clear": clearPlayback(m.gen); break;
    case "pong": rttMs = Math.round(performance.now() - m.c); break;
    case "agent_retract": { const a = [...document.querySelectorAll("#transcript .msg.assistant")].pop(); if (a) { const ex = a.closest(".ex.solo"); a.remove(); ex && ex.remove(); } break; }
    case "pause": pausePlayback(); reportPlayout(); setState("paused", "paused"); break;
    case "resume": resumePlayback(); setState("speaking"); break;
    case "user_retract": { const u = [...document.querySelectorAll("#transcript .msg.user")].pop(); if (u) { const ex = u.closest(".ex"); u.remove(); if (ex && !ex.querySelector(".msg")) ex.remove(); } break; }
    case "slots": capturedChips(m.slots); renderLead(m.slots); if (m.sentiment) $("sentiment").textContent = m.sentiment; ping("live"); break;
    case "metrics": addLatency(m); ping("latency"); break;
    case "event": addEvent(m); break;
    case "agent_hangup": setTimeout(endCall, 400); break;
    case "error": toast(m.message || "The call could not start.", "bad"); got.error = m.code; break;
    case "call_saved": got.saved = m.call_id; break;
    case "scorecard": got.scorecard = true; $("scorecard").innerHTML = scorecardHTML(m); $("scorecard").classList.remove("hidden");
      setState("scoring", "auditing"); animateRing($("scorecard"));
      setTimeout(() => $("scorecard").scrollIntoView({ behavior: "smooth", block: "start" }), 120); break;
    case "audit": $("scorecard").insertAdjacentHTML("beforeend", auditHTML(m)); setState("ended", "call ended"); ws && ws.close(); break;
  }
}
const youLabel = () => mode === "trainer" ? "You" : mode === "seller_pitch" ? "You · seller" : "You · buyer";
const aiLabel = () => mode === "trainer" ? `${aiName()} · AI` : "Asha · AI";
function addMsg(role, text, who, interrupted, ts, conf) {     // one card per exchange: what you said, what it gave the lead, the reply
  $("emptyMsg") && $("emptyMsg").remove();
  const d = document.createElement("div");
  const t = ts != null ? ts : callStart ? (Date.now() - callStart) / 1000 : null;
  d.className = `msg ${role}${interrupted ? " interrupted" : ""}`;
  d.innerHTML = `<span class="who">${esc(role === "user" ? `${String(who).split(" · ")[0]} said` : who)}${t != null ? `<span class="ts">${mmss(t)}</span>` : ""}${conf != null ? `<span class="conf" title="speech-recognition confidence">asr ${conf}</span>` : ""}${interrupted ? '<span class="tag">· cut off</span>' : ""}</span><div class="bub">${esc(text)}</div>`;
  const tr = $("transcript"), last = tr.lastElementChild;
  if (role === "user") {
    const ex = document.createElement("article"); ex.className = "ex";
    ex.innerHTML = `<span class="ex-av" aria-hidden="true">${esc((who || "Y")[0])}</span><div class="ex-body"></div>`;
    const body = ex.querySelector(".ex-body"); body.appendChild(d);
    body.insertAdjacentHTML("beforeend", '<div class="ex-mid"><span class="caught"></span><span class="ex-ms"></span></div><div class="ex-reply"></div>');
    tr.appendChild(ex);
    turns++; $("turnCount").textContent = `${turns} turn${turns > 1 ? "s" : ""}`;
  } else if (last && last.classList.contains("ex") && !last.querySelector(".ex-reply .msg")) {
    last.querySelector(".ex-reply").appendChild(d);
  } else {
    const ex = document.createElement("article"); ex.className = "ex solo"; ex.appendChild(d); tr.appendChild(ex);
  }
  tr.scrollTop = 1e9;
}
// "Caller said" cards: what the agent just captured from that turn shows under it, as field · value chips
let lastSlots = {};
function capturedChips(slots) {
  slots = slots || {};
  const fields = FIELDS[mode] || [], fresh = [];
  for (const [k, l] of fields) {
    const v = fmtVal(slots[k]);
    if (v && v !== fmtVal(lastSlots[k])) fresh.push([l, v, (k === "quantity" && slots.confirmed_quantity) || (k === "product" && slots.confirmed_product)]);
  }
  lastSlots = JSON.parse(JSON.stringify(slots));
  const u = [...document.querySelectorAll("#transcript .msg.user")].pop();
  if (!fresh.length || !u) return;
  const ex = u.closest(".ex");
  let row = ex ? ex.querySelector(".caught") : u.querySelector(".caught");
  if (!row) { row = document.createElement("div"); row.className = "caught"; u.appendChild(row); }
  row.insertAdjacentHTML("beforeend", fresh.map(([l, v, ok]) => `<span class="cap${ok ? " ok" : ""}"><i>${esc(l)}</i>${esc(v)}${ok ? ` ${ICON.check}` : ""}</span>`).join(""));
  $("transcript").scrollTop = 1e9;
}
let bargeN = 0, lastSlotsForStats = {};
function callStats() {                    // "This call": the numbers worth watching while it runs
  const lat = latRows.filter(r => !r.overlap && r.v2v).map(r => r.v2v), tts = latRows.map(r => r.tts_ttfb_ms).filter(x => x != null);
  const f = FIELDS[mode] || [], got = f.filter(([k]) => fmtVal(lastSlotsForStats[k])).length;
  const rows = [["Median reply", lat.length ? (q(lat, .5) / 1000).toFixed(2) + " s" : "–", lat.length ? (q(lat, .5) <= 800 ? "on target" : `target 0.8 s`) : "", lat.length && q(lat, .5) <= 800 ? "good" : ""],
                ...(f.length ? [["Fields captured", `${got} / ${f.length}`, "", ""]] : []), ["You cut in", String(bargeN), "", ""],
                ["Voice first audio", tts.length ? `${Math.round(q(tts, .5))} ms` : "–", tts.length && q(tts, .5) <= 250 ? "on target" : "", tts.length && q(tts, .5) <= 250 ? "good" : ""]];
  $("callStats").innerHTML = rows.map(([k, v, n, c]) => `<div class="cs"><span>${k}</span><span><small class="${c}">${n}</small><b>${v}</b></span></div>`).join("");
}
function addEvent(e) {
  if (e.kind === "barge_in") { bargeN++; setTimeout(callStats, 0); }
  const [label, dot, stage] = EVENTS[e.kind] || [human(e.kind).replace(/^./, c => c.toUpperCase()), "", false];
  const detail = e.detail != null ? String(e.detail) : e.reason ? human(e.reason) : "";
  const li = document.createElement("li");
  li.innerHTML = `<span class="t">${e.t.toFixed(1)}s</span><i class="d ${dot}"></i><span class="e">${esc(label)}${detail ? `<small>${esc(detail.slice(0, 140))}</small>` : ""}</span>`;
  $("events").prepend(li); $("evEmpty").classList.add("hidden");
  evN++; $("evCount").textContent = evN; ping("events");
  if (stage && ws) moment(label, { you: "you", think: "think", good: "good", warn: "warn", bad: "bad", accent: "accent" }[dot] || "");
}

// ================================================================= rail renderers
const FIELDS = {
  buyer_qualification: [["product", "Product"], ["specs", "Specs"], ["quantity", "Quantity"], ["city", "City"], ["timeline", "Timeline"], ["purpose", "Purpose"]],
  seller_pitch: [["products", "Sells"], ["current_lead_sources", "Lead sources"], ["monthly_enquiries", "Enquiries/mo"], ["pain_points", "Pain points"],
                 ["recommended_package", "Package"], ["objections_raised", "Objections"], ["next_step", "Next step"]],
};
function fmtVal(v) {
  if (v == null || v === "" || (Array.isArray(v) && !v.length) || (typeof v === "object" && !Array.isArray(v) && !Object.keys(v).length)) return null;
  if (Array.isArray(v)) return v.join(", ");
  if (typeof v === "object" && "value" in v) return v.value == null ? null : `${Number(v.value).toLocaleString("en-IN")} ${v.unit || ""}`;
  if (typeof v === "object") return Object.values(v).join(", ");
  return { own_use: "Own use", resale: "Resale" }[v] || String(v);     // a caller read "own_use" off the panel as "O news"
}
function renderBrief() {
  if (mode !== "trainer" || !plan) { $("brief").innerHTML = ""; return; }
  const p = selected();
  $("brief").innerHTML = `<p><b>You are</b> an IndiaMART sales executive. <b>${esc(p.name || "The supplier")}</b> already sells on IndiaMART with a free listing: <span id="aboutLine">${esc(p.about || "")}</span></p>
    <div class="goal"><b>Goal</b> · get them interested in the paid plan and agree to a <b>meeting at a specific time</b>. You're selling the subscription, not buying their products.</div>
    <div class="opener">"Namaste, main ___ IndiaMART se bol raha/rahi hoon. Kya do minute baat ho sakti hai?"</div>
    <label class="switch vary"><input type="checkbox" id="varyBox" ${varyDetails() ? "checked" : ""}>New business details every call (same personality)</label>
    <div class="plan"><div class="pn"><b>${esc(plan.name)}</b></div><div class="price">${esc(plan.price)}</div>
      <ul>${plan.benefits.map(b => `<li>${esc(b)}</li>`).join("")}</ul>
      <div class="foot">Suits ${esc(plan.suits)}. Meeting = ${esc(plan.meeting)}.</div></div>`;
}
function varyDetails() { try { return localStorage.getItem("varyDetails") === "1"; } catch (_) { return false; } }
document.addEventListener("change", e => { if (e.target && e.target.id === "varyBox") { try { localStorage.setItem("varyDetails", e.target.checked ? "1" : "0"); } catch (_) {} } });
function renderLead(s) {
  s = s || {};
  if (mode === "trainer") {
    const m = [["interest", "Interest"], ["patience", "Patience"]].map(([k, l]) => `<div class="meter ${k}"><div class="row"><span>${l}</span><b>${s[k] ?? "–"}</b></div>
      <div class="bar"><div class="fill" style="width:${s[k] || 0}%"></div></div></div>`).join("");
    const chk = [["real_need_uncovered", "Real need uncovered"], ["hidden_objection_uncovered", "Hidden objection uncovered"],
                 ["plan_pitched", "Plan explained"], ["meeting_asked", "Meeting asked for"]]
      .map(([k, l]) => `<div class="check ${s[k] ? "done" : ""}"><span class="box">${ICON.check}</span><span class="lbl">${l}</span><span class="st">${s[k] ? "done" : "not yet"}</span></div>`).join("");
    const out = s.outcome && s.outcome !== "ongoing" ? `<div class="outcome"><span class="chip ${s.outcome === "meeting_booked" ? "good" : s.outcome === "follow_up" ? "warn" : "bad"}"><i class="d"></i>${esc(human(s.outcome))}</span></div>` : "";
    $("meters").innerHTML = m + '<div class="meter-sub">Checklist</div>'; $("lead").innerHTML = `<div class="checks">${chk}</div>${out}`; return;
  }
  $("meters").innerHTML = "";
  lastSlotsForStats = s; callStats();
  const fl = FIELDS[mode] || [], have = fl.map(([k]) => !!fmtVal(s[k]));
  $("leadH").innerHTML = fl.length ? `<div class="lh"><h3>Lead</h3><span>${have.filter(Boolean).length} of ${fl.length}</span></div><div class="dots">${have.map(h => `<i class="${h ? "on" : ""}"></i>`).join("")}</div>` : "";
  const nextF = fl.find(([k]) => !fmtVal(s[k]));
  const inCall = !!ws && callState !== "ended" && callState !== "idle";
  $("nextBar").classList.toggle("hidden", !inCall || !nextF);
  if (nextF) $("nextText").innerHTML = `<i></i>Next: ${mode === "seller_pitch" ? "learn" : "ask"} the ${esc(nextF[1].toLowerCase())}`;
  $("lead").innerHTML = (FIELDS[mode] || []).map(([k, l]) => {
    const v = fmtVal(s[k]);
    const ok = (k === "quantity" && s.confirmed_quantity) || (k === "product" && s.confirmed_product);
    return `<div class="field"><span class="k">${l}</span><span class="v ${v ? "" : "none"}">${esc(v || "—")}</span><span>${ok ? `<span class="chip good">${ICON.check.replace("<svg", '<svg width="10" height="10" style="stroke:currentColor;fill:none;stroke-width:3"')} confirmed</span>` : ""}</span></div>`;
  }).join("");
}
const q = (arr, p) => { if (!arr.length) return null; const s = [...arr].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
// The five DISJOINT stages of one reply, the same split as the scoreboard (app/analysis/callmetrics.py turn_stages):
// they add up to the reply latency. (The live tab used endpoint/llm_ttft/tts_ttfb and put STT finalize, first-clause
// buffering and filler waits into "network"; the scoreboard counted the STT twice.)
const STAGES5 = [["endpoint", "Silence wait"], ["stt", "STT finalize"], ["llm", "Model first words"], ["tts", "Clause + voice"], ["net", "Line to the ear"]];
function stagesOf(m) {
  const d = (a, b) => m[a] != null && m[b] != null ? Math.max(0, Math.round(m[b] - m[a])) : null;
  const c = m.commit_ms, silence = m.endpoint_ms != null && c != null ? Math.min(m.endpoint_ms, c) : c;   // VAD on noise: endpoint_ms > commit_ms
  return { endpoint: silence == null ? null : Math.max(0, Math.round(silence)),
           stt: c != null && m.endpoint_ms != null ? Math.max(0, Math.round(c - silence)) : null,
           llm: d("commit_ms", "first_token_ms"), tts: d("first_token_ms", "first_audio_ms"), net: d("first_audio_ms", "client_v2v_ms") };
}
let latRows = [];
function addLatency(m) {
  // the number that matters is what the caller experiences: measured at their speaker (playout report, RTT-
  // corrected) when available, else the server's send-time estimate
  m.v2v = m.client_v2v_ms ?? m.voice_to_voice_ms;
  latRows.push(m);
  const lastEx = [...document.querySelectorAll("#transcript .ex:not(.solo)")].pop();
  if (lastEx && m.v2v && !m.overlap) { const el = lastEx.querySelector(".ex-ms"); if (el && !el.textContent) { el.textContent = `reply in ${(m.v2v / 1000).toFixed(2)} s`; el.className = `ex-ms ${latCls(m.v2v)}`; } }
  setTimeout(callStats, 0);
  if (!m.overlap) latencies.push(m.v2v);
  const st = stagesOf(m), total = m.v2v || 1, parts = STAGES5.map(([k]) => st[k] || 0);
  const other = Math.max(0, total - parts.reduce((a, b) => a + b, 0));          // not traced on this turn
  const p50 = q(latencies, 0.5), p90 = q(latencies, 0.9);
  const ms = (v) => v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(2)}<small>s</small>` : `${Math.round(v)}<small>ms</small>`;
  const rows = latRows.slice(-24), maxV = Math.max(1500, ...rows.map(r => r.v2v || 0));
  const bw = 100 / Math.max(rows.length, 12);
  const spark = rows.map((r, i) => { const h = Math.max(2, (r.v2v / maxV) * 60);
    return `<rect x="${i * bw + bw * 0.18}%" y="${64 - h}" width="${bw * 0.64}%" height="${h}" rx="2" fill="${r.overlap ? "var(--line-2)" : r.v2v > 1000 ? "var(--warn)" : "var(--ink)"}" data-tip="turn ${r.turn}: ${r.v2v} ms${r.overlap ? " (overlap, excluded)" : ""}"></rect>`; }).join("");
  const p50y = p50 ? 64 - (p50 / maxV) * 60 : null;
  $("latency").innerHTML = `<div class="lat-hero"><div><span>Last turn${m.client_v2v_ms != null ? " · at your ear" : ""}</span><b>${ms(m.v2v)}</b></div><div><span>p50</span><b>${ms(p50)}</b></div><div><span>p90</span><b>${ms(p90)}</b></div></div>
    <div class="h3" style="margin-bottom:0">Where the last turn's time went</div>
    <div class="stack">${STAGES5.map((_, i) => `<i style="width:${parts[i] / total * 100}%;background:var(--s${i + 1})"></i>`).join("")}<i style="width:${other / total * 100}%;background:var(--line-2)"></i></div>
    <div class="legend">${STAGES5.map(([k, l], i) => `<div><i style="background:var(--s${i + 1})"></i>${l}<b>${st[k] == null ? "–" : Math.round(parts[i]) + " ms"}</b></div>`).join("")}
      ${other >= 1 ? `<div><i style="background:var(--line-2)"></i>Not traced<b>${Math.round(other)} ms</b></div>` : ""}
      ${m.ack_ms ? `<div><i style="background:transparent;border:1.5px solid var(--good)"></i>Acknowledged ("जी…") at<b>${Math.round(m.ack_ms)} ms</b></div>` : ""}</div>
    <div class="spark"><div class="h3" style="margin-bottom:8px;display:flex;justify-content:space-between">Every turn<span class="mono muted" style="font-size:10.5px">max ${(maxV / 1000).toFixed(1)} s</span></div><svg viewBox="0 0 100 64" preserveAspectRatio="none">${spark}
      ${p50y ? `<line x1="0" x2="100" y1="${p50y}" y2="${p50y}" stroke="var(--muted)" stroke-dasharray="1.5 1.5" stroke-width=".4" vector-effect="non-scaling-stroke"/>` : ""}</svg>
      <div class="cap"><span>turn 1</span><span>dashed = p50 · amber &gt; 1 s · grey = overlap (excluded)</span><span>turn ${m.turn}</span></div></div>`;
  $("latSummary").textContent = p50 ? `p50 ${p50} ms` : "";
  bindTips($("latency"));
}
function resetCall() {
  lastSlots = {}; lastSlotsForStats = {}; bargeN = 0; $("callStats").innerHTML = ""; $("leadH").innerHTML = ""; $("transcript").innerHTML = ""; $("events").innerHTML = ""; $("partial").innerHTML = ""; $("sentiment").textContent = "";
  $("latency").innerHTML = '<div class="panel-empty">Per-turn timings appear after the first reply.</div>';
  $("latSummary").textContent = ""; $("scorecard").classList.add("hidden"); $("scorecard").innerHTML = "";
  $("evCount").textContent = ""; $("evEmpty").classList.remove("hidden"); $("turnCount").textContent = "";
  document.querySelectorAll(".tabsbar button").forEach(b => b.classList.remove("fresh"));
  latencies = []; latRows = []; turns = 0; evN = 0; got = {}; renderLead({});
}

// ================================================================= scorecard, audit, follow-up
function ring(score) {
  const v = Math.max(0, Math.min(100, score || 0)), r = 58, c = 2 * Math.PI * r;
  const col = score == null ? "var(--line-2)" : v >= 70 ? "var(--good)" : v >= 40 ? "var(--warn)" : "var(--bad)";
  return `<div class="ring" role="img" aria-label="Score ${score ?? "unavailable"} of 100"><svg viewBox="0 0 136 136"><circle cx="68" cy="68" r="${r}" fill="none" stroke="var(--bg-sunk)" stroke-width="9"/>
    <circle cx="68" cy="68" r="${r}" fill="none" stroke="${col}" stroke-width="9" stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${c}" data-off="${c * (1 - v / 100)}"/></svg>
    <div class="val"><b>${score ?? "–"}</b><span>OF 100</span></div></div>`;
}
function animateRing(root) { requestAnimationFrame(() => requestAnimationFrame(() => root.querySelectorAll("circle[data-off]").forEach(c => c.style.strokeDashoffset = c.dataset.off))); }
function howChip(h, k) {              // uncovered by your question / volunteered by the supplier / missed
  const how = (h.how || {})[k] || ((h.uncovered || {})[k + "_uncovered"] ? "uncovered" : "missed");
  return { uncovered: '<span class="chip good">uncovered by you</span>', volunteered: '<span class="chip warn">came up, not from your questions</span>' }[how]
    || '<span class="chip bad">missed</span>';
}
const stamp = (s) => String(s || "").replace(/^\[|\]$/g, "");
function evidence(e) {                // "[01:23] quote" -> quote with its timestamp set apart
  const m = String(e || "").match(/^\s*\[?(\d+:\d+)\]?\s*(?:TRAINEE|SUPPLIER|user|assistant)?:?\s*(.*)$/s);
  if (!e || /^absent$/i.test(e.trim())) return '<div class="ev"><span class="none">Not observed in the call</span></div>';
  return m ? `<div class="ev"><span class="mono">${m[1]}</span><q>${esc(m[2])}</q></div>` : `<div class="ev"><q>${esc(e)}</q></div>`;
}
function scorecardHTML(c) {
  const j = c.judge || {}, sp = c.speech || {}, s = c.slots || {}, w = c.weights || {};
  let tiles;
  if (c.mode === "trainer") {
    tiles = [["Your talk share", pct(sp.human_talk_ratio)], ["Pace", sp.human_wpm ? sp.human_wpm + " wpm" : "–"], ["Questions asked", sp.human_questions ?? "–"],
             ["Filler words", sp.filler_count ?? "–"], ["Longest monologue", (sp.longest_monologue_s ?? "–") + " s"], ["You interrupted", sp.barge_ins ?? "–"]];
  } else {
    const f = (FIELDS[c.mode] || []).map(x => x[0]); const n = f.filter(k => fmtVal(s[k])).length;
    tiles = [["Lead fields captured", `${n}/${f.length}`], ...(c.mode === "buyer_qualification" ? [["Quantity read back", s.confirmed_quantity ? "yes" : "no"]] : []),
             ["Agent latency p50", sp.agent_latency_p50_ms ? sp.agent_latency_p50_ms + " ms" : "–"], ["Agent talk share", sp.human_talk_ratio != null ? pct(1 - sp.human_talk_ratio) : "–"],
             ["Caller interruptions", sp.barge_ins ?? "–"], ["Turns", sp.turns ?? "–"]];
  }
  const crit = Object.entries(j.scores || {}).map(([k, v]) => {
    const sc = v && typeof v.score === "number" ? v.score : null;
    return `<div class="crit"><div class="ch"><span class="cn">${esc(human(k))}</span>${w[k] ? `<span class="w">weight ${w[k]}</span>` : ""}
      <span class="segs s${sc || 0}" aria-label="${sc ?? "n/a"} of 5"><i></i><i></i><i></i><i></i><i></i></span><span class="sc">${sc ? sc + "/5" : "n/a"}</span></div>
      ${evidence(v && v.evidence)}<div class="cm">${esc((v && v.comment) || "")}</div></div>`;
  }).join("");
  const imp = (j.improvements || []).map(i => `<div class="tip-row"><span class="at">${esc(stamp(i.at))}</span><div><div class="no">${esc(i.instead_of || "")}</div><div class="yes">${esc(i.try || "")}</div></div></div>`).join("");
  const strengths = (j.strengths || []).length ? `<div class="card pad"><div class="h3">What went well</div><ul class="clean">${j.strengths.map(x => `<li>${ICON.check.replace("<svg", '<svg width="12" height="12" style="stroke:var(--good);fill:none;stroke-width:3;margin-right:6px;vertical-align:-1px"')}${esc(x)}</li>`).join("")}</ul></div>` : "";
  const nextP = j.next_practice ? `<div class="card pad"><div class="h3">Practise next</div><p class="next">${esc(j.next_practice)}</p></div>` : "";
  const hr = c.hidden_reveal ? `<div class="card pad"><div class="h3">What ${esc(c.hidden_reveal.persona)} was hiding</div><div class="reveal two">
      <div class="ri"><span>Their situation</span><div>${esc(c.hidden_reveal.situation || "")}</div></div>
      <div class="ri"><span>Would agree to a meeting if</span><div>${esc(c.hidden_reveal.agrees_if || c.hidden_reveal.buys_if || "")}</div></div>
      <div class="ri"><span>Hidden objection</span><div>${esc(c.hidden_reveal.hidden_objection)} ${howChip(c.hidden_reveal, "hidden_objection")}</div></div>
      <div class="ri"><span>Real need</span><div>${esc(c.hidden_reveal.real_need)} ${howChip(c.hidden_reveal, "real_need")}</div></div></div></div>` : "";
  const fu = c.followup ? `<div class="card pad"><div class="h3">WhatsApp follow-up ${c.followup.ready_to_send ? '<span class="chip good">ready to send</span>' : '<span class="chip warn">incomplete lead</span>'}</div>
      <div class="wa">${esc(c.followup.text)}</div><p class="note">Drafted from the structured lead, not by the LLM, so it can't invent details. Sending needs a WhatsApp Business API account.</p></div>` : "";
  const chips = [j.provisional ? `<span class="chip warn" title="The main evaluator was unavailable. Scores from different models are not comparable.">Provisional · backup evaluator ${esc((j.evaluator || "").split(":").pop())}</span>` : "",
                 j.evaluator && !j.provisional ? `<span class="chip">Evaluator · ${esc(String(j.evaluator).split(":").pop())}</span>` : "",
                 (j.evidence_misattributed || []).length ? `<span class="chip warn">Evidence check: ${j.evidence_misattributed.length} quote(s) unverified</span>` : ""].join("");
  return `<div class="card score-hero"><div class="inner">${ring(j.overall)}<div>
      <div class="kicker">${c.mode === "trainer" ? "Your practice score" : "QA scorecard · " + esc(human(c.mode))}</div>
      <div class="outc">${esc(human(j.outcome || (j.error ? "Not scored" : "–")))}</div>
      <p class="sum">${esc(j.summary || j.error || "")}</p><div class="chips">${chips}</div></div></div>
      <div class="stats">${tiles.map(([k, v]) => `<div class="stat"><span>${k}</span><b>${esc(v ?? "–")}</b></div>`).join("")}</div></div>
    ${hr}<div class="grid-2"><div class="card pad"><div class="h3">Rubric with evidence${c.mode === "trainer" ? '<span class="mono" style="text-transform:none;letter-spacing:0">weighted, computed in code</span>' : ""}</div>${crit || '<div class="panel-empty">No rubric (evaluator unavailable).</div>'}</div>
    <div class="stack-v">${imp ? `<div class="card pad"><div class="h3">Say this instead</div><div class="tips">${imp}</div></div>` : ""}${nextP}${strengths}${fu}</div></div>`;
}
function auditHTML(a) {
  const badge = { verified: '<span class="chip good"><i class="d"></i>verified</span>', needs_review: '<span class="chip warn"><i class="d"></i>needs review</span>',
                  no_quantity_to_verify: '<span class="chip">nothing to verify</span>' }[a.verdict] || `<span class="chip">${esc(a.verdict)}</span>`;
  const lq = a.lead_quantity && a.lead_quantity.value != null ? `${a.lead_quantity.value} ${a.lead_quantity.unit || ""}` : "–";
  const flags = (a.flags || []).map(f => f.kind === "lead_quantity_unverified"
    ? `<li>Lead quantity <b>${esc(lq)}</b> was not heard by the auditor (it heard: ${esc((f.audit_heard || []).join(", ") || "none")})</li>`
    : `<li><span class="mono muted" style="margin-right:8px">${f.t}s</span>live: “${esc(f.live)}” · auditor: “${esc(f.audit)}”</li>`).join("");
  return `<div class="card pad"><div class="h3">Post-call audit<span class="mono" style="text-transform:none;letter-spacing:0">second model · ${esc(a.auditor)}</span></div>
    <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap">${badge}<span style="font-size:13px">Lead quantity <b>${esc(lq)}</b></span></div>
    ${flags ? `<ul class="clean">${flags}</ul>` : `<p class="note">An independent re-transcription of the recording agrees with what the agent captured.</p>`}</div>`;
}

// ================================================================= library
const AUDIT_CHIP = { verified: '<span class="chip good">audited</span>', needs_review: '<span class="chip warn">review</span>' };
let player = null, playingId = null;
document.addEventListener("click", (e) => { if (e.target.closest("#cmdkBtn")) openCmdk(); });
function scoreBadge(v) { return v == null ? '<span class="score-badge">–</span>' : `<span class="score-badge ${v >= 70 ? "hi" : v >= 40 ? "mid" : "lo"}">${v}</span>`; }
// Calls: titled by what happened, searchable, with a preview of the selected call beside the list
let libQuery = "", libChan = "all", libSel = 0, libRows = [];
libFilter = "all";
const CHAN = (c) => /phone|exotel|twilio|pstn/i.test(c.channel || "") ? "phone" : /webrtc|livekit/i.test(c.channel || "") ? "webrtc" : "web";
function callStatus(c) {
  if (c.status === "live") return ["live", "Live", "info"];
  if (c.handoff) return ["handoff", "Handed off", "info"];
  if (c.qualified) return ["lead", "Lead sent", "good"];
  const o = (c.outcome || "").toLowerCase();
  if (/meeting/.test(o)) return ["lead", "Meeting", "good"];
  if (/follow/.test(o)) return ["follow", "Follow-up", "warn"];
  if (/hung|drop/.test(o)) return ["hung", "Hung up", "bad"];
  if ((c.duration_s || 0) < 15) return ["short", "Too short", "bad"];
  return ["stall", (human(c.outcome) || "stalled").replace(/^./, x => x.toUpperCase()), "warn"];
}
function ago(iso) {
  const s = (Date.now() - new Date(iso)) / 1000;
  if (s < 60) return "just now"; if (s < 3600) return `${Math.round(s / 60)} min ago`; if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 7 * 86400) return `${Math.round(s / 86400)} d ago`;
  return new Date(iso).toLocaleDateString("en-IN", { day: "numeric", month: "short" });
}
const latCls = (ms) => ms == null ? "" : ms <= 800 ? "good" : ms <= 1200 ? "warn" : "bad";
async function loadLibrary() {
  $("libGrid").innerHTML = `<div class="pad"><div class="skeleton" style="height:16px;width:40%;margin-bottom:12px"></div><div class="skeleton" style="height:16px;width:70%;margin-bottom:12px"></div><div class="skeleton" style="height:16px;width:55%"></div></div>`;
  libCache = await fetch(`/api/calls?include_tests=${showTests}`).then(r => r.json());
  $("showTests").checked = showTests;
  renderLibrary();
}
const VIEWS = [["all", "All calls", () => true], ["lead", "Leads", (c) => c.qualified || /meeting/.test(c.outcome || "")],
  ["review", "Needs review", (c) => c.audit === "needs_review"], ["hand", "Handed over", (c) => !!c.handoff],
  ["early", "Ended early", (c) => !c.qualified && !c.handoff && ((c.duration_s || 0) < 30 || /hung|drop/.test(c.outcome || ""))]];
let libAgent = "all", libPeriod = 7, agentNames = {};
function callStatus2(c) {               // the mockup's five states (plus live)
  if (c.status === "live") return ["Live", "info"];
  if (c.audit === "needs_review") return ["Needs review", "warn"];
  if (c.handoff) return ["Handed over", "info"];
  if (/meeting/.test(c.outcome || "")) return ["Meeting booked", "good"];
  if (c.qualified) return ["Lead sent", "good"];
  if ((c.duration_s || 0) < 30 || /hung|drop/.test(c.outcome || "")) return ["Ended early", "muted"];
  return [(human(c.outcome) || "No lead").replace(/^./, x => x.toUpperCase()), "muted"];
}
const AGENT_SHORT = { buyer_qualification: "Asha, buyer", seller_pitch: "Asha, seller", trainer: "Practice" };
function agentLabel(c) { return `${AGENT_SHORT[c.mode] || c.mode_label}${c.agent_version ? ` v${c.agent_version}` : ""}`; }
function callTitle(c) {                 // titled by what happened: the lead, or why there is none
  if (c.lead) return c.lead;
  if (c.mode === "trainer") return c.title || "Practice call";
  if ((c.duration_s || 0) < 20) return "Hung up after the greeting";
  if (c.handoff) return "Asked for a person · handed over";
  return /meeting/.test(c.outcome || "") ? "Meeting booked" : `No lead · ${human(c.outcome) || "ended before the details"}`;
}
function turnBars(c) {                   // one bar per turn (up to 16), caller and Asha alternating; heights vary by call so rows read apart
  const n = Math.max(2, Math.min(16, c.turns || 2)); let h = 0;
  for (const ch of String(c.call_id)) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return `<span class="vbars" title="${c.turns || 0} turns" aria-hidden="true">${[...Array(n)].map((_, i) => { h = (h * 1103515245 + 12345) >>> 0;
    return `<i class="${i % 2 ? "a" : "c"}" style="height:${6 + (h % 16)}px"></i>`; }).join("")}</span>`;
}
async function renderLibrary() {
  if (!Object.keys(agentNames).length) { const ag = await fetch("/api/agents").then(r => r.ok ? r.json() : []).catch(() => []); ag.forEach(a => agentNames[a.id] = a.name); }
  const since = libPeriod ? (libPeriod === 1 ? new Date(new Date().setHours(0, 0, 0, 0)).getTime() : Date.now() - libPeriod * 864e5) : 0;
  const inPeriod = libCache.filter(c => new Date(c.created_at).getTime() >= since);
  $("libCount").textContent = `${inPeriod.length.toLocaleString("en-IN")} ${{ 1: "today", 7: "this week", 30: "in 30 days", 0: "in all" }[libPeriod]}`;
  // agent menu: every agent that has calls here
  const ids = [...new Set(libCache.map(c => c.agent_id).filter(Boolean))];
  $("libAgent").innerHTML = `<option value="all">all</option>` + ids.map(id => `<option value="${esc(id)}" ${libAgent === id ? "selected" : ""}>${esc(agentNames[id] || id)}</option>`).join("");
  const chans = [["all", "All"], ["phone", "Phone"], ["web", "Browser"]];
  $("libChannel").innerHTML = chans.map(([k, l]) => `<button data-v="${k}" class="${libChan === k ? "on" : ""}">${l}</button>`).join("");
  document.querySelectorAll("#libChannel button").forEach(b => b.onclick = () => { libChan = b.dataset.v; libSel = 0; renderLibrary(); });
  const q = libQuery.toLowerCase();
  const base = inPeriod.filter(c => (libAgent === "all" || c.agent_id === libAgent) && (libChan === "all" || CHAN(c) === libChan)
    && (!q || [c.title, c.who, c.lead, c.industry, c.mode_label, c.call_id, c.outcome].join(" ").toLowerCase().includes(q)));
  $("libTabs").innerHTML = VIEWS.map(([k, l, f]) => `<button data-f="${k}" aria-pressed="${libFilter === k}">${l}<span class="n">${base.filter(f).length.toLocaleString("en-IN")}</span></button>`).join("");
  document.querySelectorAll("#libTabs button").forEach(b => b.onclick = () => { libFilter = b.dataset.f; libSel = 0; renderLibrary(); });
  if (!VIEWS.some(v => v[0] === libFilter)) libFilter = "all";
  libRows = base.filter(VIEWS.find(v => v[0] === libFilter)[2]);
  $("libShowing").textContent = `Showing ${libRows.length.toLocaleString("en-IN")} of ${libCache.length.toLocaleString("en-IN")}`;
  if (!libRows.length) {
    $("libGrid").innerHTML = libCache.length ? '<div class="empty-state"><b>Nothing matches</b>Try fewer words, another view or a longer period.</div>'
      : '<div class="empty-state"><b>No calls yet</b>Start one from Practice call. It shows up here with its recording and scorecard.</div>';
    $("libPeek").innerHTML = ""; return;
  }
  libSel = Math.min(libSel, libRows.length - 1);
  const CH = { web: "Browser", webrtc: "WebRTC", phone: "Phone" };
  $("libGrid").innerHTML = `<div class="lrow lhead"><span>Status</span><span>What happened</span><span>Voice</span><span class="r">Reply</span><span class="r">Length</span><span class="r">When</span></div>
    ${libRows.slice(0, 300).map((c, i) => { const [sl, sc] = callStatus2(c);
      return `<a class="lrow ${i === libSel ? "sel" : ""}" data-i="${i}" href="#/library/${esc(c.call_id)}">
      <span><span class="pill ${sc}"><i></i>${esc(sl)}</span></span>
      <span class="what"><span class="t">${esc(callTitle(c))}</span><span class="s">${esc(c.who || "–")} · ${esc(agentLabel(c))} · ${esc(CH[CHAN(c)])}</span></span>
      ${turnBars(c)}
      <span class="r mono ${latCls(c.latency_p50)}">${c.latency_p50 != null ? (c.latency_p50 / 1000).toFixed(2) + " s" : "—"}</span>
      <span class="r mono muted">${mmss(c.duration_s || 0)}</span>
      <span class="r mono muted" title="${esc(new Date(c.created_at).toLocaleString("en-IN"))}">${ago(c.created_at)}</span></a>`; }).join("")}`;
  document.querySelectorAll("#libGrid a.lrow").forEach(row => row.onclick = (e) => {
    if (e.metaKey || e.ctrlKey) return;                     // open in a new tab as usual
    const i = +row.dataset.i; if (i !== libSel) { e.preventDefault(); selectCall(i); }
  });
  selectCall(libSel);
}
let peekSeq = 0;
async function selectCall(i) {
  libSel = i;
  document.querySelectorAll("#libGrid a.lrow").forEach(r => r.classList.toggle("sel", +r.dataset.i === i));
  const row = document.querySelector(`#libGrid a.lrow[data-i="${i}"]`); row && row.scrollIntoView({ block: "nearest" });
  const c = libRows[i]; if (!c) return;
  const [sl, sc] = callStatus2(c), seq = ++peekSeq, CH = { web: "Browser", webrtc: "WebRTC", phone: "Phone" };
  const head = `<div class="peek-head"><span class="pill ${sc}"><i></i>${esc(sl)}</span><span class="mono muted">CALL ${esc(String(c.call_id).slice(9, 15))}</span></div>
    <h2 class="peek-title">${esc(callTitle(c))}</h2>
    <div class="peek-sub">${esc(c.who || "–")} · ${esc(agentLabel(c))} · ${esc(CH[CHAN(c)])} · ${mmss(c.duration_s || 0)}</div>`;
  $("libPeek").innerHTML = head + '<div class="skeleton" style="height:60px;margin:14px 0"></div>';
  const [d, acts] = await Promise.all([fetch(`/api/calls/${c.call_id}`).then(x => x.ok ? x.json() : null).catch(() => null),
    fetch(`/api/calls/${c.call_id}/actions`).then(x => x.ok ? x.json() : []).catch(() => [])]);
  if (seq !== peekSeq) return;
  const call = d && d.call || {}, s = call.slots || {};
  const said = (call.transcript || []).filter(t => t.role === "user").map(t => t.text).sort((a, b) => b.length - a.length)[0];
  const fields = (FIELDS[c.mode] || []).map(([k, l]) => [l.toLowerCase(), fmtVal(s[k])]).filter(([, v]) => v);
  const lat = (call.metrics || []).filter(m => m.voice_to_voice_ms && !m.overlap).map(m => m.voice_to_voice_ms);
  const lc = acts.find(a => /lead/.test(a.event || a.tool || "")) || acts[0];
  const hook = !lc ? "none on this call" : lc.status === "delivered" ? `delivered${lc.response && /^\d{3}/.test(lc.response) ? " · " + String(lc.response).slice(0, 3) : ""}` : lc.status === "failed" ? "failed" : "recorded (no webhook)";
  const audit = { verified: "agrees", needs_review: "disagrees · listen", no_quantity_to_verify: "no quantity to check" }[c.audit] || "not audited";
  const mini = [["Median reply", lat.length ? (q(lat, .5) / 1000).toFixed(2) + " s" : "—"], ["Webhook", hook], ["Audit", audit]];
  $("libPeek").innerHTML = head
    + (said ? `<blockquote class="peek-quote">“${esc(said)}”</blockquote>` : "")
    + (fields.length ? `<div class="peek-caps">${fields.map(([l, v]) => `<span class="cap"><i>${esc(l)}</i>${esc(v)}</span>`).join("")}</div>` : "")
    + `<div class="peek-mini">${mini.map(([k, v]) => `<div><span>${k}</span><b>${esc(v)}</b></div>`).join("")}</div>`
    + `<div class="peek-btns"><a class="btn primary" href="#/library/${esc(c.call_id)}">Open call</a>${c.has_audio ? `<button class="btn play-sq" data-audio="${esc(c.call_id)}" aria-label="Play recording" title="Play recording">${ICON.play}</button>` : ""}</div>`;
  const pb = $("libPeek").querySelector("[data-audio]"); if (pb) pb.onclick = () => togglePlay(pb);
}
$("libAgent").onchange = (e) => { libAgent = e.target.value; libSel = 0; renderLibrary(); };
$("libPeriod").onchange = (e) => { libPeriod = +e.target.value; libSel = 0; renderLibrary(); };
$("libSearch").addEventListener("input", (e) => { libQuery = e.target.value; libSel = 0; renderLibrary(); });
document.addEventListener("keydown", (e) => {
  if ($("page-library").classList.contains("hidden") || e.target.closest("input, textarea, select") || e.metaKey || e.ctrlKey) return;
  if ((e.key === "j" || e.key === "ArrowDown") && libSel < libRows.length - 1) { e.preventDefault(); selectCall(libSel + 1); }
  else if ((e.key === "k" || e.key === "ArrowUp") && libSel > 0) { e.preventDefault(); selectCall(libSel - 1); }
  else if (e.key === "Enter" && libRows[libSel]) location.hash = `#/library/${libRows[libSel].call_id}`;
  else if (e.key === "/") { e.preventDefault(); $("libSearch").focus(); }
});
$("showTests").onchange = (e) => { showTests = e.target.checked; loadLibrary(); };
function togglePlay(btn) {             // one shared player for the list; the button shows play/pause
  const id = btn.dataset.audio;
  document.querySelectorAll("#libGrid .play, #libPeek [data-audio]").forEach(b => { b.classList.remove("playing"); b.innerHTML = ICON.play; });
  if (player && playingId === id && !player.paused) { player.pause(); return; }
  if (!player || playingId !== id) { if (player) player.pause(); player = new Audio(`/api/calls/${id}/audio`); playingId = id; player.onended = () => { btn.classList.remove("playing"); btn.innerHTML = ICON.play; }; }
  player.play(); btn.classList.add("playing"); btn.innerHTML = ICON.pause;
}

// a caller turn's captured fields: quantities the audit pulled from that turn, and lead values that appear in its words
const normTxt = (x) => String(x || "").toLowerCase().replace(/[.,!?।"“”'’\-]/g, " ").replace(/\s+/g, " ").trim();
function turnChips(text, slots, mode, auditTurn) {
  const out = [], t = normTxt(text);
  if (auditTurn && (auditTurn.live_quantities || []).length) {
    const qv = auditTurn.live_quantities[0];
    out.push(["quantity", `${Number(qv.value).toLocaleString("en-IN")} ${qv.unit || ""}`.trim()]);
  }
  for (const [k, l] of FIELDS[mode] || []) {
    if (k === "quantity") continue;
    const v = slots[k], vals = Array.isArray(v) ? v : typeof v === "string" ? v.split(/,\s*/) : [];
    const hit = vals.filter(x => { const w = normTxt(x); return w.length >= 3 && t.includes(w); });
    if (hit.length) out.push([l.toLowerCase(), hit.join(", ")]);
  }
  return out;
}
async function showDetail(id) {
  if (player) player.pause();
  $("page-detail").innerHTML = '<div class="skeleton" style="height:40px;width:40%;margin-bottom:20px"></div><div class="skeleton" style="height:320px"></div>';
  const d = await fetch(`/api/calls/${id}`).then(r => r.ok ? r.json() : null).catch(() => null);
  if (!d) { $("page-detail").innerHTML = `<a class="back" href="#/library">${ICON.back}Calls</a><div class="empty-state"><b>Call not found</b></div>`; return; }
  const c = d.call, card = d.scorecard, trainer = c.mode === "trainer", slots = c.slots || {};
  const who = (c.context || {}).name || (c.context || {}).buyer_name || (c.context || {}).seller_name || "Caller";
  if (!libCache.some(x => x.call_id === c.call_id)) libCache = await fetch(`/api/calls?include_tests=true`).then(r => r.ok ? r.json() : libCache).catch(() => libCache);
  if (!Object.keys(agentNames).length) { const ag = await fetch("/api/agents").then(r => r.ok ? r.json() : []).catch(() => []); ag.forEach(a => agentNames[a.id] = a.name); }
  const sumRow = libCache.find(x => x.call_id === c.call_id) || {}, row = { ...c, ...sumRow };
  const [stL, stC] = callStatus2(row);
  const chan = { web: "Browser", webrtc: "WebRTC", phone: "Phone" }[CHAN(row)];
  const when = sumRow.created_at ? new Date(sumRow.created_at) : c.created_at ? new Date(typeof c.created_at === "number" ? c.created_at * 1000 : c.created_at) : null;
  const metrics = (c.metrics || []).filter(m => !m.overlap && (m.first_audio_ms || m.voice_to_voice_ms));
  const lat = metrics.map(m => turnSegments(m).total).filter(x => x != null);
  const p50 = lat.length ? q(lat, .5) : null;
  const audit = (card && card.audit) || null, aTurns = (audit && audit.turns) || [];
  const callerName = trainer ? "Trainee" : String(who).split(/[ ,]/)[0] || "Caller", aiName_ = trainer ? String(who).split(" ")[0] : "Asha";
  const fieldMarks = [];
  // ---- transcript: live words, what the audit re-heard, and what the turn gave the lead
  const turnsHTML = c.transcript.filter(t => String(t.text || "").trim()).map(t => {
    const user = t.role === "user", at = +t.t_start || 0;
    let auditLine = "", chips = [];
    if (user) {
      const a = aTurns.reduce((best, x) => Math.abs(x.t - at) < 1.2 && (!best || Math.abs(x.t - at) < Math.abs(best.t - at)) ? x : best, null);
      if (a) {
        const same = normTxt(a.audit) === normTxt(a.live) || normTxt(a.audit).includes(normTxt(a.live));
        auditLine = a.audit ? (same ? `<span class="aud good">✓ Audit heard the same</span>` : `<span class="aud warn">⚠ Audit heard “${esc(a.audit)}”</span>`) : "";
        if (a.agree === false) auditLine = `<span class="aud bad">✕ Audit heard “${esc(a.audit)}”: the quantity differs</span>`;
      }
      chips = turnChips(t.text, slots, c.mode, a);
      if (chips.length) fieldMarks.push({ kind: "field_captured", t: +t.t_end || at });
    }
    return `<article class="tturn ${user ? "caller" : "asha"}${t.interrupted ? " cut" : ""}" data-t="${at}" title="Play from here">
      <span class="tw"><span class="at">${mmss(at)}</span><span class="who ${user ? "c" : "a"}">${esc(user ? callerName : aiName_)}</span></span>
      <span class="tb"><span class="tx">${esc(t.text)}${t.interrupted ? ' <span class="cutoff">· cut off</span>' : ""}</span>${auditLine}
        ${chips.map(([k, v]) => `<span class="tchip"><i>${esc(k)}</i>${esc(v)}</span>`).join("")}</span></article>`;
  }).join("");
  const leadHtml = (FIELDS[c.mode] || []).map(([k, l]) => { const v = fmtVal(slots[k]);
    return `<div class="lf"><span>${l}</span><b class="${v ? "" : "none"}">${esc(v || "—")}</b></div>`; }).join("");
  // ---- reply time per turn, against the 0.8 s target
  const top = Math.max(2200, ...lat) , tgt = 800;
  const rt = lat.length ? `<div class="rt" role="img" aria-label="Reply time for each of ${lat.length} turns against the 0.8 second target">
      ${lat.map((v, i) => `<span class="${v <= 1000 ? "good" : v <= 1300 ? "mid" : "warn"}" style="height:${Math.round(v / top * 100)}%" data-tip="Turn ${i + 1}: ${(v / 1000).toFixed(2)} s"></span>`).join("")}
      <u style="bottom:${tgt / top * 100}%"></u></div>` : '<div class="panel-empty">No timed turns on this call.</div>';
  const slowest = lat.length ? lat.indexOf(Math.max(...lat)) : -1;
  $("page-detail").innerHTML = `<a class="back" href="#/library">${ICON.back}Calls</a>
    <header class="cd-head"><div class="cd-title">
      <div class="detail-eyebrow"><span class="pill ${stC}"><i></i>${esc(stL)}</span><span class="eyebrow">Call ${esc(c.call_id.slice(0, 15))}${when ? " · " + esc(when.toLocaleString("en-IN", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" })) : ""} · ${mmss(c.duration_s)} · ${esc(chan)}</span></div>
      <h1>${esc(callTitle(row))}</h1>
      <span class="cd-sub">${esc(who)} · ${esc(agentLabel(row))}${c.agent_version ? ` v${esc(c.agent_version)}` : ""}${(c.providers || {}).tts ? ` · voice ${esc(String(c.providers.tts).split(/[:/]/).pop())}` : ""}${p50 != null ? ` · reply <b class="${latCls(p50)}">${(p50 / 1000).toFixed(2)} s</b> median` : ""}</span></div>
      <div class="cd-actions"><button class="btn" id="cdRef">Mark as reference</button><button class="btn" id="cdShare">Share</button></div></header>
    <section class="card cd-rec" aria-label="Recording">
      <div class="cd-ctl"><button class="cd-play" id="cdPlay" aria-label="Play">${ICON.play}</button><span class="mono cd-time" id="cdTime">0:00 / ${mmss(c.duration_s)}</span>
        <div class="seg sm" id="detailLane" aria-label="Listen to"><button data-v="both" class="on">Both</button><button data-v="caller">Caller</button><button data-v="agent">Asha</button></div>
        <div class="seg sm" id="detailRate" aria-label="Speed"><button data-v="1" class="on">1×</button><button data-v="1.25">1.25×</button><button data-v="1.5">1.5×</button></div>
        <span class="cd-key"><span><i class="mk barge"></i>you cut in</span><span><i class="mk early"></i>replied early</span><span><i class="mk field"></i>field captured</span></span></div>
      <div class="wave-wrap"><canvas id="wave" aria-label="Two-lane waveform of the call: caller above, Asha below, with markers for interruptions and captured fields; click to play from there"></canvas></div>
      <audio id="detailAudio" preload="none" src="/api/calls/${esc(c.call_id)}/audio"></audio></section>
    <div class="cd-grid">
      <section class="cd-tr" aria-label="Transcript"><div class="cd-sec-h"><h2>Transcript</h2><span>Live words, the after-call audit and what was captured, side by side</span></div>
        <div class="dtranscript">${turnsHTML}</div></section>
      <aside class="cd-side">
        ${leadHtml ? `<section class="card cd-card"><h2>${trainer ? "Outcome" : "Lead"}</h2>${leadHtml}</section>` : ""}
        <section class="card cd-card" id="afterCard"><h2>After the call</h2><div id="afterList"><div class="skeleton" style="height:40px"></div></div></section>
        <section class="card cd-card"><div class="cd-sec-h"><h2>Reply time</h2><span>${lat.length} turns${p50 != null ? ` · p50 ${(p50 / 1000).toFixed(2)} s` : ""}</span></div>${rt}
          <span class="cd-note">Line = 0.8 s target.${slowest >= 0 && lat[slowest] > 1500 ? ` Slowest: turn ${slowest + 1} (${(lat[slowest] / 1000).toFixed(1)} s).` : ""}</span></section>
      </aside></div>
    <details class="card pad cd-more"><summary>Where each reply's time went · stage by stage</summary>${latencyTimelineHTML(c.metrics)}</details>
    ${(c.events || []).length ? `<details class="card pad cd-more" id="evCard"><summary>Events · ${c.events.length}</summary>
      <div class="seg sm" id="evFilter" aria-label="Event type">${Object.keys(EVENT_GROUPS).map((g, i) => `<button data-v="${g}" class="${i ? "" : "on"}">${g}</button>`).join("")}</div>
      <ul class="timeline" id="evList">${c.events.map((e, i) => { const [l, dot] = EVENTS[e.kind] || [human(e.kind), ""];
        return `<li data-kind="${esc(e.kind)}" data-t="${+e.t || 0}" class="${i >= EVENTS_SHOWN ? "more hidden" : ""}"><span class="t">${(+e.t).toFixed(1)}s</span><i class="d ${dot}"></i><span class="e">${esc(l)}${e.detail ? `<small>${esc(String(e.detail).slice(0, 120))}</small>` : ""}</span></li>`; }).join("")}</ul>
      ${c.events.length > EVENTS_SHOWN ? `<button class="btn sm" type="button" id="evAll">Show all ${c.events.length}</button>` : ""}</details>` : ""}
    <div class="card pad" id="goldCard" style="margin-top:14px"></div>
    <div class="score-wrap">${card ? scorecardHTML(card) : '<div class="card pad muted">No scorecard for this call.</div>'}</div>`;
  animateRing($("page-detail"));
  bindTips($("page-detail"));
  const audio = $("detailAudio");
  drawWaveform(c.call_id, audio, [...(c.events || []), ...fieldMarks]);
  wireDetail(audio);
  // custom player: the marigold button and the running time
  const playBtn = $("cdPlay"), dur = c.duration_s || 0;
  playBtn.onclick = () => { audio.paused ? audio.play().catch(() => toast("The recording could not play.", "bad")) : audio.pause(); };
  audio.addEventListener("play", () => { playBtn.innerHTML = ICON.pause; playBtn.setAttribute("aria-label", "Pause"); });
  audio.addEventListener("pause", () => { playBtn.innerHTML = ICON.play; playBtn.setAttribute("aria-label", "Play"); });
  audio.addEventListener("timeupdate", () => { $("cdTime").textContent = `${mmss(audio.currentTime)} / ${mmss(audio.duration || dur)}`; });
  $("cdShare").onclick = async () => { try { await navigator.clipboard.writeText(location.href); toast("Link copied. Anyone signed in to this workspace can open it.", "good"); } catch (_) { toast(location.href); } };
  $("cdRef").onclick = () => { const g = $("goldCard"); g.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" }); const b = $("goldOpen"); b && !b.classList.contains("hidden") && b.click(); };
  afterCall(c, card);
  goldCard(c.call_id, c);
}
async function afterCall(c, card) {        // what happened once the call ended: deliveries, the audit, follow-ups
  const rows = await fetch(`/api/calls/${c.call_id}/actions`).then(r => r.ok ? r.json() : []).catch(() => []);
  const t = (x) => x ? new Date(typeof x === "number" ? x * 1000 : x).toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" }) : "—";
  const items = rows.map(a => [a.status === "delivered" ? "good" : a.status === "failed" ? "bad" : "muted",
    `${esc(a.event || a.tool)} ${a.status === "delivered" ? "sent to your CRM" : a.status === "failed" ? "failed to reach your CRM" : "recorded"}`,
    `${esc(ACTION_LABEL[a.tool] || a.tool)}${a.attempts ? ` · ${a.attempts} attempt${a.attempts > 1 ? "s" : ""}` : ""}${a.status === "failed" && a.response ? " · " + esc(String(a.response).slice(0, 60)) : ""}${a.status !== "delivered" && a.status !== "failed" ? " · no webhook set" : ""}`,
    t(a.updated_at || a.created_at)]);
  const au = card && card.audit;
  if (au) items.push([au.verdict === "verified" ? "good" : au.verdict === "needs_review" ? "warn" : "muted", "Audit finished",
    `${esc(au.auditor || "second model")} re-heard every caller turn · ${{ verified: "agrees with the lead", needs_review: "disagrees: listen and settle it", no_quantity_to_verify: "no quantity to check" }[au.verdict] || esc(au.verdict)}`, "—"]);
  if (c.followup || (card && card.followup)) items.push(["good", "Follow-up prepared", esc(String((card && card.followup && (card.followup.channel || card.followup.kind)) || "summary for the supplier")), "—"]);
  $("afterList").innerHTML = items.length ? items.map(([cl, tt, dd, w]) => `<div class="ac"><i class="${cl}"></i><span><b>${tt}</b><small>${dd}</small></span><span class="mono">${w}</span></div>`).join("")
    : '<div class="panel-empty">Nothing ran after this call.</div>';
}

// ================================================================= charts (single-series SVG, hover tooltips)
function barChart(el, data, { fmt = v => v, max } = {}) {          // data: [[label, value]]
  if (!data.length) { el.innerHTML = '<div class="panel-empty">No data yet.</div>'; return; }
  const W = 560, H = 220, L = 30, B = 26, T = 18, w = Math.min((W - L) / data.length, 110), top = max || Math.max(...data.map(d => d[1]), 1);
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><g>${[0, .5, 1].map(f => { const y = H - B - (H - B - T) * f;
      return `<line class="gl" x1="${L}" x2="${W}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${fmt(Math.round(top * f * 10) / 10)}</text>`; }).join("")}</g>
    ${data.map(([l, v], i) => { const h = (H - B - T) * v / top, x = L + i * w + w * .22, bw = w * .56;
      return `<g data-tip="${esc(l)}: ${esc(fmt(v))}"><rect x="${L + i * w}" y="${T}" width="${w}" height="${H - B - T}" fill="transparent"/>
        <path d="M${x},${H - B} v${-Math.max(h - 4, 0)} q0,-4 4,-4 h${bw - 8} q4,0 4,4 v${Math.max(h - 4, 0)} z" fill="var(--ink)"/>
        ${data.length <= 8 ? `<text class="vl" x="${x + bw / 2}" y="${H - B - h - 7}" text-anchor="middle">${esc(fmt(v))}</text>` : ""}
        ${data.length <= 10 || i % Math.ceil(data.length / 8) === 0 ? `<text x="${x + bw / 2}" y="${H - 8}" text-anchor="middle">${esc(l)}</text>` : ""}</g>`; }).join("")}</svg>`;
  bindTips(el);
}
function lineChart(el, pts, { max = 100 } = {}) {               // pts: [[label, value]]
  if (pts.length < 2) { el.innerHTML = '<div class="panel-empty">Needs at least two scored calls.</div>'; return; }
  const W = 560, H = 220, L = 30, B = 20, T = 14, step = (W - L - 10) / (pts.length - 1);
  const xy = pts.map(([, v], i) => [L + i * step, H - B - (H - B - T) * v / max]);
  const area = `M${xy[0][0]},${H - B} ` + xy.map(p => `L${p[0]},${p[1]}`).join(" ") + ` L${xy[xy.length - 1][0]},${H - B} Z`;
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><defs><linearGradient id="lg" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="var(--accent)" stop-opacity=".18"/><stop offset="1" stop-color="var(--accent)" stop-opacity="0"/></linearGradient></defs>
    <g>${[0, 50, 100].map(t => { const y = H - B - (H - B - T) * t / max;
      return `<line class="gl" x1="${L}" x2="${W}" y1="${y}" y2="${y}"/><text x="${L - 8}" y="${y + 4}" text-anchor="end">${t}</text>`; }).join("")}</g>
    <path d="${area}" fill="url(#lg)"/>
    <polyline points="${xy.map(p => p.join(",")).join(" ")}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
    ${xy.map(([x, y], i) => `<g data-tip="${esc(pts[i][0])}: ${pts[i][1]}"><rect x="${x - step / 2}" y="0" width="${step}" height="${H}" fill="transparent"/>
      <circle cx="${x}" cy="${y}" r="4" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/></g>`).join("")}</svg>`;
  bindTips(el);
}
const kpiHTML = (k) => k.map(([l, v, s]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");


// ================================================================= signed-in user + settings (team, API keys, audit)
let ME = null;
const ROLE_HELP = { viewer: "read only", operator: "calls + gold labels", builder: "operator + edit agents", admin: "everything, incl. team and keys" };
async function loadMe() {
  ME = await fetch("/auth/me").then(r => r.ok ? r.json() : null).catch(() => null);
  if (!ME) return;
  const nav = document.querySelector('.nav a[data-page="settings"]');
  if (nav) nav.style.display = ME.role === "admin" ? "" : "none";
  const el = $("userChip");
  if (!el) return;
  const who = ME.kind === "user" ? ME.name : ME.mode === "open" ? "Local (no sign-in)" : "Access code";
  el.innerHTML = `<span class="avatar">${esc((who || "?").slice(0, 1).toUpperCase())}</span><span class="uc-text"><b>${esc(who)}</b><small>${esc(ME.role)}</small></span>
    ${ME.kind === "user" ? '<button class="icon-btn" id="signOut" title="Sign out" aria-label="Sign out"><svg viewBox="0 0 24 24"><path d="M15 3h4a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-4M10 17l5-5-5-5M15 12H3"/></svg></button>' : ""}`;
  if ($("signOut")) $("signOut").onclick = async () => { await fetch("/auth/logout", { method: "POST" }); location.reload(); };
}
async function loadSettings() {
  const [team, keys, log] = await Promise.all(["/api/team", "/api/keys", "/api/audit?limit=60"].map(u => fetch(u).then(r => r.ok ? r.json() : null).catch(() => null)));
  if (!team) { $("setTeam").innerHTML = '<div class="panel-empty">Only admins can manage the team.</div>'; return; }
  const roleSel = (cur, id) => `<select class="input plain role-sel" data-user="${esc(id)}">${["viewer", "operator", "builder", "admin"].map(r => `<option ${r === cur ? "selected" : ""}>${r}</option>`).join("")}</select>`;
  const RC = { admin: "var(--accent)", builder: "var(--you)", operator: "var(--good)", viewer: "var(--muted)" };
  $("setTeam").innerHTML = `<table class="an-t team-t"><thead><tr><th>Person</th><th>Role</th><th>Can</th><th>Last active</th><th></th></tr></thead><tbody>
    ${team.map(m => `<tr><th scope="row"><span class="person"><span class="ini" style="background:${RC[m.role] || "var(--muted)"}">${esc((m.name || m.email || "?").trim()[0].toUpperCase())}</span>
        <span><b>${esc(m.name || m.email.split("@")[0])}</b><small>${esc(m.email)}</small></span></span></th><td>${roleSel(m.role, m.user_id)}</td>
      <td class="muted">${esc(ROLE_HELP[m.role] || "")}</td>
      <td class="${m.invited ? "warnc" : "muted"}">${m.invited ? "invite pending" : m.last_login_at ? ago(new Date(m.last_login_at * 1000).toISOString()) : "never"}</td>
      <td class="r"><button class="btn sm" data-remove="${esc(m.user_id)}">Remove</button></td></tr>`).join("")}</tbody></table>
    <form class="inline-form" id="inviteForm"><input class="input plain" id="invEmail" type="email" placeholder="name@company.com" required>
      <select class="input plain" id="invRole">${["viewer", "operator", "builder", "admin"].map(r => `<option value="${r}" ${r === "operator" ? "selected" : ""}>${r} · ${ROLE_HELP[r]}</option>`).join("")}</select>
      <button class="btn primary" type="submit">Invite</button></form><div id="invOut"></div>`;
  $("setTeam").querySelectorAll(".role-sel").forEach(sel => sel.onchange = async () => {
    const r = await fetch(`/api/team/${sel.dataset.user}`, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify({ role: sel.value }) });
    const d = await r.json().catch(() => ({})); toast(r.ok ? "Role updated" : (d.errors || ["Could not change the role"])[0], r.ok ? "good" : "bad"); loadSettings();
  });
  $("setTeam").querySelectorAll("[data-remove]").forEach(b => b.onclick = async () => {
    const r = await fetch(`/api/team/${b.dataset.remove}`, { method: "DELETE" }); const d = await r.json().catch(() => ({}));
    toast(r.ok ? "Removed from the team" : (d.errors || ["Could not remove"])[0], r.ok ? "good" : "bad"); loadSettings();
  });
  $("inviteForm").onsubmit = async (e) => {
    e.preventDefault();
    const r = await fetch("/api/team", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ email: $("invEmail").value, role: $("invRole").value }) });
    const d = await r.json();
    if (!r.ok) return toast((d.errors || ["Invite failed"])[0], "bad");
    $("invOut").innerHTML = d.setup_link ? `<div class="secret-box"><b>Send this one-time link to ${esc(d.email)}</b> (valid 72 h; they choose their own password):
      <code>${esc(d.setup_link)}</code><button class="btn sm" onclick="navigator.clipboard.writeText('${esc(d.setup_link)}');toast('Copied','good')">Copy</button></div>`
      : `<div class="secret-box">${esc(d.email)} already has an account and was added with the role ${esc(d.role)}.</div>`;
    loadSettings.keepInvite = $("invOut").innerHTML;
  };
  if (loadSettings.keepInvite) { $("invOut").innerHTML = loadSettings.keepInvite; loadSettings.keepInvite = ""; }
  const ts = (t) => t ? new Date(t * 1000).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "never";
  $("setKeys").innerHTML = `${keys.length ? `<table class="data"><thead><tr><th>Name</th><th>Key</th><th>Role</th><th>Last used</th><th></th></tr></thead><tbody>
    ${keys.map(k => `<tr${k.revoked ? ' class="muted"' : ""}><td>${esc(k.name)}</td><td class="mono">${esc(k.prefix)}…</td><td>${esc(k.role)}</td><td>${ts(k.last_used_at)}</td>
      <td class="c">${k.revoked ? '<span class="chip">revoked</span>' : `<button class="btn sm" data-revoke="${esc(k.id)}">Revoke</button>`}</td></tr>`).join("")}</tbody></table>` : '<p class="panel-empty">No API keys yet.</p>'}
    <form class="inline-form" id="keyForm"><input class="input plain" id="keyName" placeholder="What it is for (e.g. CRM sync)" required>
      <select class="input plain" id="keyRole"><option value="viewer">viewer · read calls and leads</option><option value="operator" selected>operator · place calls</option><option value="builder">builder · edit agents</option></select>
      <button class="btn primary" type="submit">Create key</button></form><div id="keyOut"></div>`;
  $("setKeys").querySelectorAll("[data-revoke]").forEach(b => b.onclick = async () => { await fetch(`/api/keys/${b.dataset.revoke}`, { method: "DELETE" }); toast("Key revoked", "good"); loadSettings(); });
  $("keyForm").onsubmit = async (e) => {
    e.preventDefault();
    const r = await fetch("/api/keys", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ name: $("keyName").value, role: $("keyRole").value }) });
    const d = await r.json();
    if (!r.ok) return toast((d.errors || ["Could not create the key"])[0], "bad");
    await loadSettings();
    $("keyOut").innerHTML = `<div class="secret-box"><b>Copy this key now. It will not be shown again.</b><code>${esc(d.key)}</code>
      <button class="btn sm" onclick="navigator.clipboard.writeText('${esc(d.key)}');toast('Copied','good')">Copy</button>
      <small class="muted" style="display:block">Use it as <code>Authorization: Bearer &lt;key&gt;</code>.</small></div>`;
  };
  loadIntegrations();
  renderAudit(log);
}
async function refreshAudit() { renderAudit(await fetch("/api/audit?limit=60").then(r => r.ok ? r.json() : null).catch(() => null)); }
function renderAudit(log) {
  const ts = (t) => t ? new Date(t * 1000).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "never";
  $("setAudit").innerHTML = (log && log.length) ? `<table class="data"><thead><tr><th>When</th><th>Who</th><th>What</th><th>On</th></tr></thead><tbody>
    ${log.map(a => `<tr><td class="mono">${ts(a.at)}</td><td>${esc(a.actor)}</td><td>${esc(a.action)}</td><td class="mono">${esc(a.target)}</td></tr>`).join("")}</tbody></table>`
    : '<p class="panel-empty">Nothing recorded yet. Sign-ins, invites, agent edits, gold labels, phone calls and key changes show up here.</p>';
}

const EVENT_HELP = { "lead.created": "a buyer lead was captured (product, quantity, city)", "whatsapp.requested": "the agent offered a WhatsApp follow-up",
  "handoff.requested": "the caller wanted a person", "meeting.booked": "the seller agent booked a meeting",
  "call.ended": "every agent call ends: outcome + the lead so far (complete or not)" };
async function loadIntegrations() {
  const i = await fetch("/api/integrations").then(r => r.ok ? r.json() : null).catch(() => null);
  if (!i) return;
  $("setInteg").innerHTML = `<p class="note" style="margin-top:0">After each call, its outcome is POSTed to your system (CRM, Zapier, a queue), signed with
      <code>X-Asha-Signature: sha256=HMAC(secret, timestamp + "." + body)</code>. Three attempts; every delivery shows on the call page.</p>
    <form class="integ-form" id="integForm"><input class="input plain" id="integUrl" type="url" placeholder="https://your-crm.example.com/asha-webhook" value="${esc(i.webhook_url)}">
      <div class="integ-events">${i.all_events.map(e => `<label><input type="checkbox" value="${e}" ${i.events.includes(e) ? "checked" : ""}> <code>${e}</code><small class="muted">${esc(EVENT_HELP[e] || "")}</small></label>`).join("")}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn primary" type="submit">Save</button>
        <button class="btn" type="button" id="integTest" ${i.webhook_url ? "" : "disabled"}>Send test event</button>
        ${i.has_secret ? '<button class="btn" type="button" id="integRotate">Rotate secret</button>' : ""}</div></form><div id="integOut"></div><div id="integTestOut"></div>`;
  const save = async (rotate) => {
    const events = [...$("integForm").querySelectorAll("input[type=checkbox]:checked")].map(x => x.value);
    const r = await fetch("/api/integrations", { method: "PUT", headers: { "content-type": "application/json" },
      body: JSON.stringify({ webhook_url: $("integUrl").value.trim(), events, rotate_secret: !!rotate }) });
    const d = await r.json();
    if (!r.ok) return toast((d.errors || ["Could not save"])[0], "bad");
    toast("Integration saved", "good");
    await loadIntegrations();
    refreshAudit();
    if (d.secret) $("integOut").innerHTML = `<div class="secret-box"><b>Signing secret: copy it now, it will not be shown again.</b><code>${esc(d.secret)}</code>
      <button class="btn sm" onclick="navigator.clipboard.writeText('${esc(d.secret)}');toast('Copied','good')">Copy</button></div>`;
  };
  $("integForm").onsubmit = (e) => { e.preventDefault(); save(false); };
  if ($("integRotate")) $("integRotate").onclick = () => save(true);
  if ($("integTest")) $("integTest").onclick = async () => {
    $("integTestOut").innerHTML = '<p class="muted">Sending…</p>';
    const d = await fetch("/api/integrations/test", { method: "POST" }).then(r => r.json());
    refreshAudit();
    $("integTestOut").innerHTML = `<div class="secret-box"><b>Test event: ${esc(d.status || (d.errors || [""])[0])}</b><small>${esc(d.response || "")} · ${d.attempts ?? 0} attempt(s)</small></div>`;
  };
}
const ACTION_LABEL = { create_lead: "Lead sent to CRM", send_whatsapp: "WhatsApp follow-up", handoff: "Handoff to a person", book_meeting: "Meeting booked",
  call_summary: "Call summary" };
async function actionsCard(id) {
  const el = $("actionsCard"); if (!el) return;
  const rows = await fetch(`/api/calls/${id}/actions`).then(r => r.ok ? r.json() : []).catch(() => []);
  if (!rows.length) { el.remove(); return; }
  const chip = (s) => s === "delivered" ? '<span class="chip good"><i class="d"></i>✓ delivered</span>' : s === "failed" ? '<span class="chip bad"><i class="d"></i>! failed</span>'
    : '<span class="chip"><i class="d"></i>recorded (no webhook)</span>';
  el.innerHTML = `<div class="h3">Actions<span class="mono">after the call</span></div>${rows.map(a => `<div class="status-row"><span><b style="font-weight:500">${esc(ACTION_LABEL[a.tool] || a.tool)}</b>
      <small class="muted" style="display:block">${esc(a.event)}${a.attempts ? ` · ${a.attempts} attempt(s)` : ""}${a.status === "failed" ? " · " + esc(a.response) : ""}</small></span>${chip(a.status)}</div>`).join("")}`;
}
// ================================================================= overview (live wall + today vs targets)
let ovTimer = null;
const STAGE_NAMES = Object.fromEntries(STAGES5);
function stageBars(el, st, bud) {
  const top = Math.max(1, ...Object.keys(STAGE_NAMES).map(k => Math.max((st[k] || {}).p50 || 0, bud[k] || 0))) * 1.15;
  el.innerHTML = Object.keys(STAGE_NAMES).map(k => { const s = st[k] || {}, p = s.p50, over = p != null && p > bud[k];
    return `<div class="sbar" data-tip="${esc(STAGE_NAMES[k])}: median ${p ?? "–"} ms, slowest 5% ${s.p95 ?? "–"} ms, budget ${bud[k]} ms (${s.n || 0} turns)">
      <span>${STAGE_NAMES[k]}</span><div class="track"><i class="${over ? "over" : ""}" style="width:${p ? p / top * 100 : 0}%"></i><u style="left:${bud[k] / top * 100}%"></u></div>
      <b>${p != null ? p + " ms" : "–"}</b></div>`; }).join("");
  bindTips(el);
}
async function loadOverview() {
  clearInterval(ovTimer);
  ovTimer = setInterval(() => { if (!$("page-overview").classList.contains("hidden") && !document.hidden) refreshOverview(false); }, 5000);
  refreshOverview(true);
}
// ================================================================= overview (redesign)
let ovDays = 7;
document.querySelectorAll("#ovPeriod button").forEach(btn => btn.onclick = () => {
  document.querySelectorAll("#ovPeriod button").forEach(x => x.classList.toggle("on", x === btn)); ovDays = +btn.dataset.v; refreshOverview(true);
});
const STATE_STEP = { listening: "Listening", speaking: "Speaking", thinking: "Thinking", paused: "Caller paused", connecting: "Connecting" };
const tone = (ok) => ok == null ? "muted" : ok ? "good" : "warn";
function goalTile(k, v, val, ref, lowerBetter, note) {     // value bar with a tick at the goal; colour says whether it is met
  const met = val == null || ref == null ? null : lowerBetter ? val <= ref : val >= ref;
  const scale = Math.max(val || 0, ref || 0) * 1.3 || 1;
  return `<div class="ov-tile"><span class="k">${k}</span><span class="v">${v}</span>
    <div class="bar" aria-hidden="true"><i class="${tone(met)}" style="width:${val != null ? Math.min(100, val / scale * 100) : 0}%"></i>${ref != null ? `<u style="left:${ref / scale * 100}%"></u>` : ""}</div>
    <span class="note ${tone(met)}"><i></i>${note}</span></div>`;
}
async function refreshOverview(full) {
  const [l, b, c, all] = await Promise.all([fetch("/api/live").then(r => r.json()).catch(() => null),
    full || !refreshOverview.board ? fetch(`/api/scoreboard?channel=all&days=${ovDays}`).then(r => r.json()).catch(() => null) : Promise.resolve(refreshOverview.board),
    full || !refreshOverview.control ? fetch("/api/control").then(r => r.json()).catch(() => null) : Promise.resolve(refreshOverview.control),
    full || !refreshOverview.calls ? fetch("/api/calls?include_tests=false").then(r => r.ok ? r.json() : []).catch(() => []) : Promise.resolve(refreshOverview.calls)]);
  refreshOverview.board = b; refreshOverview.control = c; refreshOverview.calls = all;
  if (!l || !b) return;
  const now = new Date(), h = now.getHours(), day = 864e5, period = { 1: "today", 7: "this week", 30: "in 30 days" }[ovDays];
  const n = l.calls.length;
  $("ovDate").textContent = now.toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long" }) + ` · ${ovDays === 1 ? "today" : `last ${ovDays} days`}`;
  $("ovHello").innerHTML = `${h < 12 ? "Good morning." : h < 17 ? "Good afternoon." : "Good evening."} <span class="h1-muted">${n ? `Asha is on ${n} call${n > 1 ? "s" : ""}.` : "No calls live right now."}</span>`;

  // ---- hero: calls in the period vs the one before, and four goals
  const start = ovDays === 1 ? new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() : Date.now() - ovDays * day, len = ovDays * day;
  const cur = all.filter(x => new Date(x.created_at) >= start), prev = all.filter(x => { const t = new Date(x.created_at); return t >= start - len && t < start; });
  const talked = (xs) => xs.filter(x => (x.duration_s || 0) >= 15 && (x.turns || 0) >= 2).length;
  const leads = (xs) => xs.filter(x => x.qualified).length;
  const buyer = (xs) => xs.filter(x => x.mode === "buyer_qualification");
  const delta = prev.length >= 20 ? Math.round((cur.length - prev.length) / prev.length * 100) : null;
  const conn = cur.length ? Math.round(talked(cur) / cur.length * 100) : null;
  const mt = b.metrics || {}, v = (k) => mt[k] || {};
  const p50 = v("v2v_p50_ms").value, p50t = v("v2v_p50_ms").target || 800, cut = v("cut_in_rate").value, cutT = v("cut_in_rate").target ?? 0.03;
  const qNow = buyer(cur).length ? leads(buyer(cur)) / buyer(cur).length : null, qPrev = buyer(prev).length ? leads(buyer(prev)) / buyer(prev).length : null;
  $("ovHero").innerHTML = `<span class="ghost" aria-hidden="true">${cur.length.toLocaleString("en-IN")}</span>
    <div class="ov-hero-in"><div class="ov-big"><span class="num">${cur.length.toLocaleString("en-IN")} <span>calls ${period}</span></span>
      <span class="sub ${delta == null ? "" : delta >= 0 ? "good" : "bad"}">${delta != null ? `${delta >= 0 ? "+" : ""}${delta}% vs the period before` : `${prev.length} call${prev.length === 1 ? "" : "s"} the period before`}${conn != null ? ` · ${conn}% connected` : ""}</span></div>
    <div class="ov-tiles">
      ${goalTile("Leads sent to suppliers", leads(cur), leads(cur), leads(prev) || null, false, leads(prev) ? `${leads(prev)} the period before` : "first leads of the period")}
      ${goalTile("Qualified", qNow != null ? pct(qNow) : "–", qNow, qPrev, false, qPrev != null ? `was ${pct(qPrev)} the period before` : "of buyer calls")}
      ${goalTile("Median reply", p50 != null ? (p50 / 1000).toFixed(2) + " s" : "–", p50, p50t, true, p50 != null ? (p50 <= p50t ? `On target · ${(p50t / 1000).toFixed(1)} s` : `Target ${(p50t / 1000).toFixed(1)} s · ${((p50 - p50t) / 1000).toFixed(2)} s to go`) : "no timed turns")}
      ${goalTile("Cut the caller off", cut != null ? pct(cut) : "–", cut, cutT, true, `Target under ${pct(cutT)}`)}
    </div></div>`;

  // ---- live now
  const t0 = Date.now() / 1000;
  $("ovLiveSub").textContent = n ? `${n} call${n > 1 ? "s" : ""}` : "";
  $("ovLive").innerHTML = n ? l.calls.map(x => `<a class="ov-row" href="#/control"><span class="ov-orb" aria-hidden="true"></span>
      <span class="ov-txt"><span>${esc(x.title)}</span><small>${esc(human(x.mode))} · ${x.source === "phone" ? "Phone" : "Browser"} · ${x.turns} turns</small></span>
      <span class="ov-step">${esc(STATE_STEP[x.state] || human(x.state))}</span><span class="ov-t">${mmss(t0 - x.started_at)}</span></a>`).join("")
    : `<div class="ov-empty"><span class="ov-orb still" aria-hidden="true"></span><span>No calls right now. <a href="#/call">Start a practice call</a> or call in on the phone line.</span></div>`;

  // ---- latest calls, titled by outcome
  $("ovAll").textContent = `All ${all.length.toLocaleString("en-IN")} calls →`;
  $("ovCalls").innerHTML = all.length ? all.slice(0, 6).map(r => { const [, , sc] = callStatus(r);
      return `<a class="ov-row slim" href="#/library/${esc(r.call_id)}"><i class="dot ${sc}"></i><span class="ttl">${esc(callTitle(r))}</span>
        <span class="who">${esc(r.who || "–")}</span><span class="lat ${latCls(r.latency_p50)}">${r.latency_p50 != null ? (r.latency_p50 / 1000).toFixed(2) + " s" : "—"}</span><span class="ago">${ago(r.created_at)}</span></a>`; }).join("")
    : '<div class="panel-empty">No calls yet.</div>';

  // ---- needs you: what someone should act on, grouped (not a raw alert feed)
  const recent = l.alerts.filter(a => t0 - a.at < 86400), by = (k) => recent.filter(a => a.kind === k);
  const review = all.filter(x => x.audit === "needs_review").length, ps = (c && c.provider_status) || {};
  const down = Object.entries(ps).filter(([, x]) => x !== "ok" && x !== "on-device").map(([k]) => k);
  const first = (xs) => esc(String(xs[0].detail || "").slice(0, 110));
  const todo = [];
  if (by("action_failed").length) todo.push(["bad", `Delivery to your CRM failed ${by("action_failed").length} time${by("action_failed").length > 1 ? "s" : ""}`, first(by("action_failed")), "Open the call", `#/library/${esc(by("action_failed")[0].call_id || "")}`]);
  const errs = [...by("error"), ...by("call_failed")];
  if (errs.length) todo.push(["bad", `${errs.length} call${errs.length > 1 ? "s" : ""} hit an error`, first(errs), "Open the call", `#/library/${esc(errs[0].call_id || "")}`]);
  if (down.length || by("provider_failing").length) todo.push(["warn", down.length ? `${down.length} provider${down.length > 1 ? "s" : ""} not answering` : "A provider failed during calls", down.length ? esc(down.join(", ")) : first(by("provider_failing")), "Open control tower", "#/control"]);
  if (review) todo.push(["warn", `${review} lead${review > 1 ? "s" : ""} the audit disagrees with`, "The after-call re-check heard something different from what the agent captured. Listen and settle it.", "Review the calls", "#/quality"]);
  if (by("slow_turn").length) todo.push(["warn", `${by("slow_turn").length} slow repl${by("slow_turn").length > 1 ? "ies" : "y"} in the last day`, first(by("slow_turn")), "See where the time goes", "#/scoreboard"]);
  if (by("llm_fallback").length) todo.push(["warn", `The backup model stepped in ${by("llm_fallback").length} time${by("llm_fallback").length > 1 ? "s" : ""}`, first(by("llm_fallback")), "Open control tower", "#/control"]);
  $("ovNeedN").textContent = todo.length ? `· ${todo.length}` : "";
  $("ovNeed").innerHTML = todo.length ? todo.slice(0, 4).map(([cl, t, d, a, href]) => `<div class="ov-todo"><span class="t"><i class="${cl}"></i>${t}</span><span class="d">${d}</span><a class="btn sm" href="${href}">${a}</a></div>`).join("")
    : '<div class="ov-todo"><span class="t"><i class="good"></i>Nothing needs you</span><span class="d">No failures, disagreements or slow replies in the last day.</span></div>';
  $("ovNeed").closest(".ov-need").classList.toggle("calm", !todo.length);

  // ---- calls and leads per day, last 7 days
  const today0 = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime(), D = 7;
  const days = [...Array(D)].map((_, i) => ({ t: today0 - (D - 1 - i) * day, c: 0, l: 0 }));
  for (const x of all) { const i = Math.floor((new Date(x.created_at).getTime() - days[0].t) / day); if (i >= 0 && i < D) { days[i].c++; if (x.qualified) days[i].l++; } }
  const top = Math.max(1, ...days.map(d => d.c));
  $("ovWeekT").textContent = "Last 7 days";
  $("ovWeek").innerHTML = `<div class="ov-week" role="img" aria-label="Calls and leads per day, last 7 days">${days.map(d => `<div class="d" data-tip="${new Date(d.t).toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" })}: ${d.c} calls · ${d.l} leads">
      <div class="col" style="height:${Math.max(2, d.c / top * 100)}%"><i style="height:${d.c ? d.l / d.c * 100 : 0}%"></i></div><span>${new Date(d.t).toLocaleDateString("en-IN", { weekday: "narrow" })}</span></div>`).join("")}</div>`;
  bindTips($("ovWeek"));

  // ---- providers: what each stage runs on, its median time in the period, and whether it answers
  const pv = (c && c.providers) || {}, st = b.stages || {}, ms = (k) => (st[k] || {}).p50 != null ? `${st[k].p50} ms` : "—";
  const okOf = (keys) => { const xs = Object.entries(ps).filter(([k]) => keys(k)); return !xs.length ? null : xs.every(([, x]) => x === "ok" || x === "on-device"); };
  const models = Object.keys(ps).filter(k => !/tts/i.test(k));
  const prov = [["Speech to text", esc(pv.stt || "–"), ms("stt"), null],
                ["Model", `${esc((models[0] || pv.talker || "–").replace(/^[^:]+:/, ""))}${models.length > 1 ? ` · ${models.length - 1} backup${models.length > 2 ? "s" : ""}` : ""}`, ms("llm"), okOf(k => !/tts/i.test(k))],
                ["Voice", esc(pv.tts || "–"), ms("tts"), okOf(k => /tts/i.test(k))]];
  $("ovProv").innerHTML = prov.map(([k, who, m, ok]) => `<div class="ov-prow"><span><b>${k}</b><small>${who}</small></span>
      <span class="r"><span class="ms">${m}</span><span class="st ${ok == null ? "muted" : ok ? "good" : "warn"}"><i></i>${ok == null ? "Not checked" : ok ? "Healthy" : "Needs a look"}</span></span></div>`).join("");
}

// ================================================================= call timeline: waveform + per-turn latency
const LAT_STAGES = STAGES5;
function turnSegments(m) {
  const seg = stagesOf(m);
  const total = m.client_v2v_ms ?? m.first_audio_ms ?? m.voice_to_voice_ms;
  return { seg, total, heard: m.client_v2v_ms != null };
}
function latencyTimelineHTML(metrics) {
  const turns = (metrics || []).filter(m => !m.overlap && (m.first_audio_ms || m.voice_to_voice_ms)).map(m => ({ m, ...turnSegments(m) }));
  if (!turns.length) return '<div class="panel-empty">No per-turn timing on this call.</div>';
  const max = Math.max(...turns.map(t => t.total || 0), 800);
  const legend = `<div class="lat-legend">${LAT_STAGES.map(([k, l], i) => `<span><i class="sw s${i + 1}"></i>${l}</span>`).join("")}<span><i class="tick"></i>800 ms target</span></div>`;
  const rows = turns.map(t => `<div class="lat-row" data-tip="Turn ${t.m.turn}: ${LAT_STAGES.map(([k, l]) => `${l} ${t.seg[k] ?? "–"} ms`).join(", ")}${t.heard ? "" : " (line time unknown: no playback report)"}">
      <span class="mono">${t.m.turn}</span><div class="lat-track">${LAT_STAGES.map(([k], i) => t.seg[k] ? `<i class="s${i + 1}" style="width:${t.seg[k] / max * 100}%"></i>` : "").join("")}
      <u style="left:${800 / max * 100}%"></u></div><b>${t.total != null ? (t.total / 1000).toFixed(2) + " s" : "–"}${t.heard ? "" : "*"}</b></div>`).join("");
  const table = `<table class="data lat-table hidden"><thead><tr><th>Turn</th>${LAT_STAGES.map(([, l]) => `<th class="c">${l}</th>`).join("")}<th class="c">Total</th></tr></thead><tbody>
    ${turns.map(t => `<tr><td class="mono">${t.m.turn}</td>${LAT_STAGES.map(([k]) => `<td class="c num">${t.seg[k] ?? "–"}</td>`).join("")}<td class="c num">${t.total ?? "–"}${t.heard ? "" : "*"}</td></tr>`).join("")}</tbody></table>`;
  return `${legend}<div class="lat-rows">${rows}</div>${table}
    <div class="lat-foot"><button class="btn sm" type="button" onclick="this.closest('.card').querySelectorAll('.lat-rows,.lat-table').forEach(e=>e.classList.toggle('hidden'));this.textContent=this.textContent.includes('table')?'Show as bars':'Show as table'">Show as table</button>
      <span class="muted">* heard time unknown (no playback report): the time audio left the server</span></div>`;
}
// what the waveform marks, and the event filter's groups
const WAVE_MARKS = { barge_in: "barge", soft_pause: "pause", premature_endpoint: "early", llm_fallback: "fallback", field_captured: "field" };
const EVENT_GROUPS = { All: null, "Turn-taking": /^(barge_in|soft_pause|resumed|premature_endpoint|answered_over_question|hold_floor|endpoint_reconsidered|speech_rate)$/,
                       Model: /^(llm_fallback|latency_guard|guard_|repeat_regenerated|caller_emotion)/, Other: "other" };
const EVENTS_SHOWN = 40;
async function drawWaveform(id, audio, events = []) {
  const cv = $("wave"); if (!cv) return;
  let buf;
  try {
    const ab = await fetch(`/api/calls/${id}/audio`).then(r => r.ok ? r.arrayBuffer() : Promise.reject());
    buf = await new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(2, 1, 16000).decodeAudioData(ab);
  } catch (_) { cv.closest(".wave-wrap").innerHTML = '<div class="panel-empty">Recording not available.</div>'; return; }
  const css = getComputedStyle(cv), lanes = [["--wave-caller", 0], ["--wave-agent", 1]];
  let W = 0, H = 0, ctx, peaks, norms;
  function measure() {
    const dpr = window.devicePixelRatio || 1;
    W = cv.clientWidth; H = cv.clientHeight; if (!W || !H) return false;
    cv.width = W * dpr; cv.height = H * dpr; ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    peaks = lanes.map(([, ch]) => { const d = buf.getChannelData(Math.min(ch, buf.numberOfChannels - 1)), step = Math.max(1, Math.floor(d.length / W)), out = new Float32Array(W);
      for (let x = 0; x < W; x++) { let m = 0; for (let i = x * step, e = Math.min(d.length, i + step); i < e; i++) { const a = Math.abs(d[i]); if (a > m) m = a; } out[x] = m; } return out; });
    // each lane on its own scale (its 99th-percentile peak, above a noise floor): the agent's TTS and a single mic spike
    // used to set one shared scale that flattened a quiet caller
    norms = peaks.map(p => { const v = [...p].sort((a, b) => a - b); return Math.max(0.02, v[Math.floor(v.length * 0.99)] || 0); });
    return true;
  }
  const marks = events.filter(e => WAVE_MARKS[e.kind] && e.t != null);
  function paint(t) {
    if (!ctx) return;
    ctx.clearRect(0, 0, W, H);
    const lh = (H - 6) / 2;
    lanes.forEach(([v], li) => { ctx.fillStyle = css.getPropertyValue(v).trim(); const mid = 3 + lh * li + lh / 2;
      for (let x = 0; x < W; x += 2) {          // one bar per 2 px: the louder of the two peak buckets it covers
        const p = Math.max(peaks[li][x], x + 1 < W ? peaks[li][x + 1] : 0);
        const h = Math.max(1, Math.min(1, p / norms[li]) * (lh / 2 - 1)); ctx.fillRect(x, mid - h, 1.5, h * 2); } });
    for (const e of marks) {
      ctx.fillStyle = css.getPropertyValue(`--mk-${WAVE_MARKS[e.kind]}`).trim() || "#888";
      ctx.fillRect(Math.round(e.t / buf.duration * W), 0, 1, H);
    }
    if (t != null) { ctx.fillStyle = css.getPropertyValue("--ink").trim(); ctx.fillRect(Math.round(t / buf.duration * W), 0, 2, H); }
  }
  if (measure()) paint(0);
  let raf = 0;
  const loop = () => { paint(audio.currentTime); raf = audio.paused ? 0 : requestAnimationFrame(loop); };
  audio.addEventListener("play", () => { if (!raf) raf = requestAnimationFrame(loop); });
  audio.addEventListener("seeked", () => paint(audio.currentTime));
  audio.addEventListener("pause", () => paint(audio.currentTime));
  if (window.ResizeObserver) {
    let last = W;
    new ResizeObserver(() => { if (cv.clientWidth && cv.clientWidth !== last) { last = cv.clientWidth; if (measure()) paint(audio.currentTime); } }).observe(cv);
  }
  cv.onclick = (e) => { const r = cv.getBoundingClientRect(); audio.currentTime = (e.clientX - r.left) / r.width * buf.duration; audio.play().catch(() => {}); };
}
// call detail: transcript click-to-seek + the line being played, lane and speed controls, event filter
function wireDetail(audio) {
  const msgs = [...document.querySelectorAll("#page-detail .dtranscript [data-t]")];
  msgs.forEach(m => m.onclick = () => { audio.currentTime = +m.dataset.t; audio.play().catch(() => {}); });
  let active = null;
  audio.addEventListener("timeupdate", () => {
    const t = audio.currentTime;
    const cur = msgs.filter(m => +m.dataset.t <= t + 0.05).pop() || null;
    if (cur === active) return;
    if (active) active.classList.remove("playing");
    active = cur;
    if (cur && !audio.paused) { cur.classList.add("playing"); cur.scrollIntoView({ block: "nearest", behavior: "smooth" }); }
  });
  let graph = null;
  function lane(v) {                        // Stereo, or one side on both ears (Web Audio split of the stereo recording)
    if (!graph) {
      try {
        const ac = new AudioContext(), src = ac.createMediaElementSource(audio), split = ac.createChannelSplitter(2), merge = ac.createChannelMerger(2);
        const g = [0, 1, 2, 3].map(() => ac.createGain());                   // caller->L, caller->R, agent->L, agent->R
        src.connect(split);
        split.connect(g[0], 0); split.connect(g[1], 0); split.connect(g[2], 1); split.connect(g[3], 1);
        g[0].connect(merge, 0, 0); g[1].connect(merge, 0, 1); g[2].connect(merge, 0, 0); g[3].connect(merge, 0, 1);
        merge.connect(ac.destination); graph = { ac, g };
      } catch (_) { return; }
    }
    graph.ac.resume().catch(() => {});
    const [cl, cr, al, ar] = v === "caller" ? [1, 1, 0, 0] : v === "agent" ? [0, 0, 1, 1] : [1, 0, 0, 1];
    [cl, cr, al, ar].forEach((x, i) => graph.g[i].gain.value = x);
  }
  const seg = (id, fn) => { const el = $(id); if (!el) return; el.querySelectorAll("button").forEach(b => b.onclick = () => {
    el.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); fn(b.dataset.v); }); };
  seg("detailLane", lane);
  seg("detailRate", v => { audio.playbackRate = +v; });
  const showAll = () => document.querySelectorAll("#evList li.more").forEach(li => li.classList.remove("more"));
  if ($("evAll")) $("evAll").onclick = () => { showAll(); applyFilter(); $("evAll").remove(); };
  let group = "All";
  function applyFilter() {
    const rx = EVENT_GROUPS[group];
    document.querySelectorAll("#evList li").forEach(li => {
      const k = li.dataset.kind, inGroup = rx == null ? true : rx === "other"
        ? !Object.values(EVENT_GROUPS).some(r => r instanceof RegExp && r.test(k)) : rx.test(k);
      li.classList.toggle("hidden", !inGroup || li.classList.contains("more"));
    });
  }
  seg("evFilter", v => { group = v; if (v !== "All") { showAll(); if ($("evAll")) $("evAll").remove(); } applyFilter(); });
  document.querySelectorAll("#evList li").forEach(li => li.onclick = () => { audio.currentTime = Math.max(0, +li.dataset.t - 1); audio.play().catch(() => {}); });
}

// ================================================================= command palette (⌘K)
let cmdItems = [], cmdSel = 0;
async function openCmdk() {
  if ($("cmdk")) return;
  document.body.insertAdjacentHTML("beforeend", `<div class="cmdk-back" id="cmdk"><div class="cmdk card" role="dialog" aria-label="Search and commands">
      <input class="input plain" id="cmdkInput" placeholder="Search pages, calls, agents, actions…" autocomplete="off"><div class="cmdk-list" id="cmdkList"></div>
      <div class="cmdk-foot"><span><kbd>↑</kbd><kbd>↓</kbd> move</span><span><kbd>↵</kbd> open</span><span><kbd>esc</kbd> close</span></div></div></div>`);
  $("cmdk").onclick = (e) => { if (e.target.id === "cmdk") closeCmdk(); };
  const pages = [...document.querySelectorAll(".nav a")].map(a => ({ kind: "Page", label: a.querySelector("span").textContent, go: a.getAttribute("href") }));
  const actions = [{ kind: "Action", label: "Toggle light / dark theme", run: () => setTheme(theme() === "dark" ? "light" : "dark") },
                   { kind: "Action", label: "Export leads (CSV)", run: () => { location.href = "/api/leads.csv"; } },
                   { kind: "Action", label: "New agent", run: () => { location.hash = "#/agents"; setTimeout(() => $("newAgentBtn") && $("newAgentBtn").click(), 300); } }];
  cmdItems = [...pages, ...actions];
  render("");
  $("cmdkInput").focus();
  $("cmdkInput").oninput = (e) => render(e.target.value);
  $("cmdkInput").onkeydown = (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); cmdSel = Math.max(0, cmdSel + (e.key === "ArrowDown" ? 1 : -1)); render($("cmdkInput").value, true); }
    else if (e.key === "Enter") { const it = render.shown[cmdSel]; if (it) choose(it); }
    else if (e.key === "Escape") closeCmdk();
  };
  const [calls, agents] = await Promise.all([fetch("/api/calls").then(r => r.ok ? r.json() : []).catch(() => []),
                                             fetch("/api/agents").then(r => r.ok ? r.json() : []).catch(() => [])]);
  cmdItems = [...cmdItems, ...(agents.agents || agents || []).slice(0, 40).map(a => ({ kind: "Agent", label: a.name || a.id, sub: human(a.kind || ""), go: `#/agents/${a.id}` })),
              ...calls.slice(0, 60).map(c => ({ kind: "Call", label: c.title || c.call_id, sub: `${c.call_id} · ${human(c.mode_label || c.mode || "")}`, go: `#/library/${c.call_id}` }))];
  if ($("cmdk")) render($("cmdkInput").value, true);
  function score(it, q) { const s = (it.label + " " + (it.sub || "") + " " + it.kind).toLowerCase(); return q.split(/\s+/).every(w => s.includes(w)) ? (s.startsWith(q) ? 2 : 1) : 0; }
  function render(q, keep) {
    q = q.trim().toLowerCase(); if (!keep) cmdSel = 0;
    const shown = (q ? cmdItems.map(it => [score(it, q), it]).filter(x => x[0]).sort((a, b) => b[0] - a[0]).map(x => x[1]) : cmdItems).slice(0, 12);
    render.shown = shown; cmdSel = Math.min(cmdSel, Math.max(0, shown.length - 1));
    $("cmdkList").innerHTML = shown.length ? shown.map((it, i) => `<div class="cmdk-item${i === cmdSel ? " on" : ""}" data-i="${i}"><span class="chip">${it.kind}</span><b>${esc(it.label)}</b>${it.sub ? `<small class="muted">${esc(it.sub)}</small>` : ""}</div>`).join("")
      : '<div class="panel-empty">Nothing matches.</div>';
    $("cmdkList").querySelectorAll(".cmdk-item").forEach(el => el.onclick = () => choose(shown[+el.dataset.i]));
  }
  function choose(it) { closeCmdk(); if (it.run) it.run(); else location.hash = it.go; }
}
function closeCmdk() { const c = $("cmdk"); if (c) c.remove(); }
document.addEventListener("keydown", (e) => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); $("cmdk") ? closeCmdk() : openCmdk(); } });

// ================================================================= scoreboard
const SB_LABEL = {
  v2v_p50_ms: ["Reply latency, median", "caller stops → reply audible"], v2v_p95_ms: ["Reply latency, slowest 5%", "the turns callers remember"],
  cut_in_rate: ["Cut-ins", "agent spoke while the caller was mid-thought"], barge_stop_p50_ms: ["Barge-in stop", "caller starts → our voice stops"],
  fallback_rate: ["Model fallbacks", "turns that needed the backup model"], silent_call_rate: ["Silent calls", "the caller heard no agent"],
  error_rate: ["Calls with errors", "any pipeline error"], agent_talk_share: ["Agent talk share", "of all speech in the call"],
  entity_accuracy: ["Lead fields right", "against the gold set"], judge_mean: ["QA judge score", "agent calls only"],
};
const sbState = { channel: "all", days: 30 };
function sbFmt(m) {
  if (m.value == null) return "–";
  return m.unit === "%" ? pct(m.value) : m.unit === "ms" ? `${m.value} ms` : String(m.value);
}
function sbStatus(m) {
  if (m.status == null) return '<span class="chip">no data</span>';
  return m.status === "pass" ? '<span class="chip good"><i class="d"></i>on target</span>' : '<span class="chip bad"><i class="d"></i>off target</span>';
}
function sbTarget(m) { return `${m.dir === "max" ? "≤" : "≥"} ${m.unit === "%" ? pct(m.target) : m.target + (m.unit === "ms" ? " ms" : "")}`; }
function setupSeg(id, key) {
  $(id).querySelectorAll("button").forEach(b => b.onclick = () => {
    $(id).querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    sbState[key] = key === "days" ? +b.dataset.v : b.dataset.v; loadScoreboard();
  });
}
let sbBound = false;
const SB_CARDS = [["v2v_p50_ms", "Median reply"], ["v2v_p95_ms", "Slowest 5% of replies"], ["cut_in_rate", "Cut the caller off"],
                  ["fallback_rate", "Backup model needed"], ["agent_talk_share", "Asha’s share of talking"], ["judge_mean", "Judge score"]];
function sbVal(m) { return m.value == null ? "–" : m.unit === "%" ? pct(m.value) : m.unit === "ms" ? (m.value >= 1000 ? (m.value / 1000).toFixed(2) + " s" : m.value + " ms") : String(m.value); }
function sbTgt(m, k) { if (m.target == null) return "–"; const t = m.unit === "%" ? pct(m.target) : m.unit === "ms" ? (m.target >= 1000 || (k || "").startsWith("v2v") ? (m.target / 1000).toFixed(2) + " s" : m.target + " ms") : m.target;
  return m.dir === "max" ? (m.unit === "ms" ? t : `under ${t}`) : `${t}+`; }
function sbCards(v) {
  $("sbCards").innerHTML = SB_CARDS.map(([k, l]) => { const m = v(k), met = m.status == null ? null : m.status === "pass";
    const scale = Math.max(m.value || 0, m.target || 0) * 1.35 || 1;
    return `<article class="card sb-card"><div class="top"><span>${l}</span><span class="st ${met == null ? "muted" : met ? "good" : "warn"}"><i></i>${met == null ? "No data" : met ? "Met" : "Watch"}</span></div>
      <span class="v">${sbVal(m)}</span>
      <div class="bar" aria-hidden="true"><i class="${met == null ? "" : met ? "good" : "warn"}" style="width:${m.value != null ? Math.min(100, m.value / scale * 100) : 0}%"></i>${m.target != null ? `<u style="left:${m.target / scale * 100}%"></u>` : ""}</div>
      <div class="ft"><span>target ${sbTgt(m, k)}</span>${m.measured_share != null && m.measured_share < 1 && k.startsWith("v2v") ? `<span class="warn" title="${pct(1 - m.measured_share)} of turns have no playback report">partly estimated</span>` : ""}</div></article>`; }).join("");
}
function sbStages2(b) {
  const st = b.stages || {}, bud = b.budgets || {}, top = Math.max(1, ...STAGES5.map(([k]) => Math.max((st[k] || {}).p50 || 0, bud[k] || 0))) * 1.15;
  $("sbStages2").innerHTML = STAGES5.map(([k, l]) => { const p = (st[k] || {}).p50, over = p != null && bud[k] != null && p > bud[k];
    return `<div class="sg" data-tip="${esc(l)}: median ${p ?? "–"} ms, slowest 5% ${(st[k] || {}).p95 ?? "–"} ms, budget ${bud[k] ?? "–"} ms">
      <div class="r1"><span>${l}</span><span class="mono">${p != null ? p + " ms" : "–"} <span class="muted">/ ${bud[k] ?? "–"} ms</span></span></div>
      <div class="bar"><i class="${p == null ? "" : over ? "warn" : "good"}" style="width:${p ? p / top * 100 : 0}%"></i>${bud[k] != null ? `<u style="left:${bud[k] / top * 100}%"></u>` : ""}</div></div>`; }).join("");
  bindTips($("sbStages2"));
}
async function sbByChannel() {
  const chans = [["phone", "Phone (Exotel)"], ["web", "Browser"]];
  const res = await Promise.all(chans.map(([c]) => fetch(`/api/scoreboard?channel=${c}&days=${sbState.days}`).then(r => r.ok ? r.json() : null).catch(() => null)));
  const f = (m) => m && m.value != null ? (m.unit === "%" ? pct(m.value) : (m.value / 1000).toFixed(2) + " s") : "–";
  $("sbByChan").innerHTML = `<table class="an-t"><thead><tr><th>Channel</th><th class="r">Calls</th><th class="r">Reply p50</th><th class="r">p95</th><th class="r">Cut-ins</th><th class="r">Qualified</th></tr></thead><tbody>
    ${chans.map(([, l], i) => { const b = res[i], mt = (b && b.metrics) || {}, p50 = mt.v2v_p50_ms || {}, cut = mt.cut_in_rate || {};
      return `<tr><th scope="row">${l}</th><td class="r mono">${b ? b.calls : "–"}</td><td class="r mono ${p50.status === "pass" ? "good" : p50.value != null ? "warnc" : ""}">${f(p50)}</td><td class="r mono">${f(mt.v2v_p95_ms)}</td>
        <td class="r mono ${cut.status === "pass" ? "good" : cut.value != null ? "warnc" : ""}">${f(cut)}</td><td class="r mono">${b ? b.qualified ?? 0 : "–"}</td></tr>`; }).join("")}</tbody></table>`;
}
function sbHeadline(b, v) {
  const chan = { all: "all channels", phone: "phone", web: "browser", webrtc: "WebRTC" }[sbState.channel] || sbState.channel;
  $("sbEyebrow").textContent = `Measure · scoreboard · ${sbState.days} day${sbState.days === 1 ? "" : "s"} · ${chan}`;
  const ms = Object.keys(SB_LABEL).map(k => [k, v(k)]).filter(([, m]) => m.status != null);
  const met = ms.filter(([, m]) => m.status === "pass").length;
  const off = ms.filter(([, m]) => m.status !== "pass" && m.value != null && m.target)
    .map(([k, m]) => [k, m.dir === "max" ? m.value / m.target : m.target / Math.max(m.value, 1e-9)]).sort((a, c) => c[1] - a[1]);
  $("sbHead").innerHTML = !ms.length ? "Scoreboard <span class=\"h1-muted\">no calls in this period.</span>"
    : `${met} of ${ms.length} targets met. <span class="h1-muted">${off.length ? esc(SB_LABEL[off[0][0]][0].replace(/, median$/, "")) + " is the one to beat." : "Every target is on track."}</span>`;
  // hero: median reply per day across the period, against the target line
  const m = v("v2v_p50_ms"), target = m.target || 800, byDay = {};
  for (const r of b.per_call || []) { const d = String(r.call_id || "").slice(0, 8); if (/^\d{8}$/.test(d) && r.v2v_p50_ms) (byDay[d] ||= []).push(r.v2v_p50_ms); }
  const days = Object.keys(byDay).sort().map(d => [d, q(byDay[d], .5)]);
  const W = 640, H = 150, L = 8, R = 8, T = 12, B = 22, ys = [...days.map(x => x[1]), target], top = Math.max(...ys) * 1.1, bot = Math.min(...ys) * 0.85;
  const X = (i) => L + (days.length > 1 ? i * (W - L - R) / (days.length - 1) : (W - L - R) / 2), Y = (y) => T + (H - T - B) * (1 - (y - bot) / (top - bot || 1));
  const lbl = (d) => new Date(`${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}`).toLocaleDateString("en-IN", { day: "numeric", month: "short" });
  const first = days[0], last = days[days.length - 1], diff = first && last && days.length > 1 ? last[1] - first[1] : null;
  $("sbHero").innerHTML = `<div class="hero-num"><span class="eyebrow">Median reply · caller stops → reply heard</span>
      <span class="big ${latCls(m.value)}">${m.value != null ? (m.value / 1000).toFixed(2) + " s" : "–"}</span>
      <span class="delta">${diff != null ? `<b class="${diff <= 0 ? "good" : "bad"}">${diff <= 0 ? "−" : "+"}${Math.abs(diff / 1000).toFixed(2)} s</b> since ${lbl(first[0])} · ` : ""}target ${(target / 1000).toFixed(2)} s</span></div>
    ${days.length ? `<svg class="sb-trend" viewBox="0 0 ${W} ${H}" role="img" aria-label="Median reply per day against the target">
      <line class="tgt" x1="${L}" x2="${W - R}" y1="${Y(target)}" y2="${Y(target)}"/><text class="tgt-l" x="${L}" y="${Y(target) - 6}">target ${(target / 1000).toFixed(1)} s</text>
      <path class="area" d="M${X(0)},${H - B} ${days.map((x, i) => `L${X(i)},${Y(x[1])}`).join(" ")} L${X(days.length - 1)},${H - B} Z"/>
      <polyline points="${days.map((x, i) => `${X(i)},${Y(x[1])}`).join(" ")}"/>
      ${days.map((x, i) => `<g data-tip="${lbl(x[0])}: ${(x[1] / 1000).toFixed(2)} s median (${byDay[x[0]].length} calls)"><rect x="${X(i) - 12}" y="0" width="24" height="${H}" fill="transparent"/><circle cx="${X(i)}" cy="${Y(x[1])}" r="${i === days.length - 1 ? 4.5 : 3}" class="${latCls(x[1])}"/></g>`).join("")}
      <text x="${L}" y="${H - 4}">${lbl(first[0])}</text><text x="${W - R}" y="${H - 4}" text-anchor="end">${days.length > 1 ? lbl(last[0]) : ""}</text></svg>` : '<div class="panel-empty">No timed turns in this period.</div>'}`;
  bindTips($("sbHero"));
}
async function loadScoreboard() {
  if (!sbBound) { setupSeg("sbChannel", "channel"); setupSeg("sbDays", "days"); sbBound = true; }
  const b = await fetch(`/api/scoreboard?channel=${sbState.channel}&days=${sbState.days}`).then(r => r.json());
  const mt = b.metrics || {}, v = (k) => mt[k] || { value: null };
  const share = v("v2v_p50_ms").measured_share;
  $("sbKpis").innerHTML = kpiHTML([["Calls", b.calls, `${b.turns || 0} agent replies`],
    ["Reply latency p50", sbFmt(v("v2v_p50_ms")), share != null ? `${pct(share)} of turns measured at the ear` : "–"],
    ["Cut-ins", sbFmt(v("cut_in_rate")), "target ≤ 3%"], ["Lead fields right", sbFmt(v("entity_accuracy")), `${(b.gold || {}).calls || 0} gold calls`],
    ["Qualified", b.qualified ?? 0, "agent calls, judge outcome"]]);
  $("sbN").textContent = `${b.calls} calls`;
  sbHeadline(b, v); sbCards(v); sbStages2(b); sbByChannel();
  $("sbTargets").innerHTML = b.calls ? `<table class="data sb"><thead><tr><th>Metric</th><th class="c">Now</th><th class="c">Target</th><th class="c">Status</th></tr></thead><tbody>
    ${Object.keys(SB_LABEL).map(k => { const m = v(k); const [l, s] = SB_LABEL[k];
      const est = (k.startsWith("v2v") && m.measured_share != null && m.measured_share < 1) ? ` <span class="chip warn" title="${pct(1 - m.measured_share)} of turns have no playback report: their time is when audio left the server, which is optimistic">${m.measured_share ? "partly estimated" : "server-side estimate"}</span>` : "";
      return `<tr><td><b>${l}</b><small class="muted" style="display:block">${s}</small></td><td class="c num">${sbFmt(m)}${est}</td><td class="c num muted">${m.target != null ? sbTarget(m) : "–"}</td><td class="c">${sbStatus(m)}</td></tr>`; }).join("")}</tbody></table>`
    : '<div class="panel-empty">No calls in this period.</div>';
  stageBars($("sbStages"), b.stages || {}, b.budgets || {});
  const g = b.gold || {};
  $("sbGoldN").textContent = `${g.calls || 0} labelled calls`;
  $("sbGold").innerHTML = g.calls ? `<div class="kpis" style="box-shadow:none">${kpiHTML([["Word error rate", g.wer != null ? pct(g.wer) : "–", `${g.words} words checked`],
      ["Character error rate", g.cer != null ? pct(g.cer) : "–", "fairer for Hindi spelling variants"],
      ["Lead fields right", g.entity_accuracy != null ? pct(g.entity_accuracy) : "–", `${g.entity_fields} fields checked`],
      ...Object.entries(g.per_field || {}).filter(([, x]) => x.n).map(([k, x]) => [human(k), `${x.right}/${x.n}`, "right / labelled"])])}</div>`
    : `<p class="panel-empty">No calls labelled yet. Open a call below and use <b>Gold label</b> to correct the transcript and the lead. Labelled calls become the yardstick for speech recognition and lead capture.</p>`;
  const rows = b.per_call || [];
  $("sbCalls").innerHTML = rows.length ? `<table class="data"><thead><tr><th>Call</th><th>Channel</th><th class="c">Latency p50</th><th class="c">p95</th><th class="c">Cut-ins</th><th class="c">Barge-ins</th><th class="c">Fallbacks</th><th class="c">Agent talk</th><th class="c">Judge</th><th class="c">Gold</th></tr></thead><tbody>
    ${rows.map(r => `<tr class="click" onclick="location.hash='#/library/${esc(r.call_id)}'"><td class="mono">${esc((r.call_id || "").slice(0, 15))}<small class="muted" style="display:block">${esc(human(r.mode || ""))}</small></td>
      <td><span class="chip">${esc(r.channel)}</span></td><td class="c num">${r.v2v_p50_ms ?? "–"}${r.v2v_measured ? "" : ' <span class="muted" title="no playback reports: server-side time">*</span>'}</td><td class="c num">${r.v2v_p95_ms ?? "–"}</td>
      <td class="c num">${r.cut_ins}</td><td class="c num">${r.barge_ins}</td><td class="c num">${r.fallbacks}</td><td class="c num">${r.agent_talk_share != null ? pct(r.agent_talk_share) : "–"}</td>
      <td class="c num">${r.judge ?? "–"}</td><td class="c">${r.gold ? '<span class="chip good">labelled</span>' : ""}</td></tr>`).join("")}</tbody></table>` : "";
}

// ================================================================= gold label editor (call detail)
async function goldCard(id, c) {
  const el = $("goldCard"); if (!el) return;
  const g = await fetch(`/api/gold/${id}`).then(r => r.ok ? r.json() : null).catch(() => null);
  if (!g) { el.innerHTML = ""; return; }
  const L = g.label, s = g.score;
  const summary = s ? `<span class="chip good">labelled</span> ${s.words ? `<span class="chip">${s.word_errors}/${s.words} words wrong</span>` : ""}
      ${Object.keys(s.fields || {}).length ? `<span class="chip">${Object.values(s.fields).filter(Boolean).length}/${Object.keys(s.fields).length} lead fields right</span>` : ""}` : '<span class="chip">not labelled</span>';
  el.innerHTML = `<div class="h3">Gold label<span>${summary}</span></div>
    <p class="note" style="margin-top:0">Correct what the caller really said and what the lead really was. Saving marks every turn as checked.</p>
    <button class="btn" id="goldOpen">${g.saved ? "Edit label" : "Label this call"}</button><div id="goldForm" class="hidden"></div>`;
  $("goldOpen").onclick = () => {
    $("goldOpen").classList.add("hidden");
    const q = L.slots && L.slots.quantity || {};
    $("goldForm").classList.remove("hidden");
    $("goldForm").innerHTML = `<div class="gold-turns">${L.turns.map((t, i) => `<label class="gold-turn"><span class="mono">${mmss(t.t)}</span>
        <small class="muted">heard: ${esc(t.asr)}</small><input class="input plain" data-i="${i}" value="${esc(t.truth || t.asr)}"></label>`).join("")}</div>
      <div class="h3" style="margin-top:16px">Lead truth</div><div class="gold-slots">
        <label>Product<input class="input plain" id="gProduct" value="${esc(typeof L.slots?.product === "string" ? L.slots.product : "")}" placeholder="use | between accepted spellings"></label>
        <label>Quantity<input class="input plain" id="gQty" value="${esc(q.value ?? "")}" inputmode="decimal"></label>
        <label>Unit<input class="input plain" id="gUnit" value="${esc(q.unit ?? "")}"></label>
        <label>City<input class="input plain" id="gCity" value="${esc(typeof L.slots?.city === "string" ? L.slots.city : "")}"></label>
        <label>Timeline<input class="input plain" id="gTime" value="${esc(typeof L.slots?.timeline === "string" ? L.slots.timeline : "")}"></label></div>
      <label class="gold-check"><input type="checkbox" id="gChecked" ${L.slots_checked ? "checked" : ""}> I checked the lead fields against the recording</label>
      <textarea class="input plain" id="gNotes" rows="2" placeholder="Notes (optional)">${esc(L.notes || "")}</textarea>
      <div style="display:flex;gap:8px;margin-top:10px"><button class="btn primary" id="goldSave">Save label</button><button class="btn" id="goldCancel">Cancel</button></div>`;
    $("goldCancel").onclick = () => goldCard(id, c);
    $("goldSave").onclick = async () => {
      $("goldForm").querySelectorAll(".gold-turn input").forEach(inp => { L.turns[+inp.dataset.i].truth = inp.value.trim(); });
      const qv = $("gQty").value.trim();
      L.slots = { product: $("gProduct").value.trim() || null, quantity: qv ? { value: +qv, unit: $("gUnit").value.trim() || null } : null,
                  city: $("gCity").value.trim() || null, timeline: $("gTime").value.trim() || null };
      L.slots_checked = $("gChecked").checked; L.notes = $("gNotes").value.trim();
      const r = await fetch(`/api/gold/${id}`, { method: "PUT", headers: { "content-type": "application/json" }, body: JSON.stringify(L) });
      if (r.ok) { toast("Gold label saved", "good"); goldCard(id, c); } else toast("Could not save the label", "bad");
    };
  };
}

// ================================================================= analytics
function leadParts(lead) {             // "Product · 10 piece · City" (missing parts are skipped)
  const ps = String(lead || "").split(" · ").filter(Boolean), qi = ps.findIndex(x => /^\d/.test(x));
  const words = ps.filter(x => !/^\d/.test(x));
  return { product: words[0] || null, quantity: qi >= 0 ? ps[qi] : null, city: qi >= 0 ? (ps.slice(qi + 1).find(x => !/^\d/.test(x)) || null) : (words[1] || null) };
}
async function analyticsExtra() {
  const all = await fetch("/api/calls?include_tests=false").then(r => r.ok ? r.json() : []).catch(() => []);
  const since = Date.now() - 30 * 864e5, recent = all.filter(c => new Date(c.created_at) >= since);
  const calls = recent.filter(c => c.mode === "buyer_qualification");
  const P = calls.map(c => ({ c, ...leadParts(c.lead) }));
  // ---- funnel: five steps, each step's drop from the one before; the worst drop is marked
  const steps = [["Calls placed", () => true], ["Connected", (x) => (x.c.duration_s || 0) >= 15 && (x.c.turns || 0) >= 2],
                 ["Gave a product", (x) => x.product], ["Gave a quantity", (x) => x.product && x.quantity], ["Lead sent", (x) => x.c.qualified]];
  const counts = steps.map(([, f]) => P.filter(f).length), n = counts[0];
  let worst = 1;
  for (let i = 1; i < counts.length; i++) if ((1 - counts[i] / Math.max(1, counts[i - 1])) > (1 - counts[worst] / Math.max(1, counts[worst - 1]))) worst = i;
  const leads = counts[counts.length - 1];
  const lostBefore = { 1: "they talk", 2: "the product", 3: "the quantity", 4: "the lead is sent" }[worst];
  $("anHead").innerHTML = !n ? `No buyer calls in 30 days. <span class="h1-muted">Run one from Practice call.</span>`
    : leads ? `1 in ${Math.max(1, Math.round(n / leads))} calls becomes a lead. <span class="h1-muted">Most are lost before ${lostBefore}.</span>`
    : `No leads yet from ${n} calls. <span class="h1-muted">Most are lost before ${lostBefore}.</span>`;
  $("anFunnelN").textContent = `${n} buyer calls`;
  $("anFunnel").innerHTML = n ? `<div class="fun">${steps.map(([k], i) => { const drop = i ? Math.round(100 * (1 - counts[i] / Math.max(1, counts[i - 1]))) : null;
      return `<div class="fs" data-tip="${k}: ${counts[i]} of ${n} (${pct(counts[i] / n)})"><span class="v">${counts[i].toLocaleString("en-IN")}</span><span class="k">${k}</span>
        <div class="fb"><i class="${i === steps.length - 1 ? "good" : i === worst ? "warn" : ""}" style="height:${Math.max(2, counts[i] / n * 100)}%;opacity:${i === steps.length - 1 || i === worst ? 1 : 0.85 - i * 0.12}"></i></div>
        <span class="dr ${i === worst ? "warn" : ""}">${i ? `−${drop}%` : "100%"}</span></div>`; }).join("")}</div>` : '<div class="panel-empty">No buyer calls yet.</div>';
  bindTips($("anFunnel"));
  // ---- when buyers answer: connect rate by weekday and hour (9 am to 8 pm)
  const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], H0 = 9, HN = 12;
  const grid = DAYS.map(() => [...Array(HN)].map(() => ({ n: 0, ok: 0 })));
  for (const c of recent.filter(c => c.mode !== "trainer")) { const d = new Date(c.created_at), h = d.getHours() - H0; if (h < 0 || h >= HN) continue;
    const cell = grid[(d.getDay() + 6) % 7][h]; cell.n++; if ((c.duration_s || 0) >= 15 && (c.turns || 0) >= 2) cell.ok++; }
  let best = null;
  grid.forEach((row, di) => row.forEach((x, h) => { if (x.n >= 2 && (!best || x.ok / x.n > best.r || (x.ok / x.n === best.r && x.n > best.n))) best = { di, h, r: x.ok / x.n, n: x.n }; }));
  const hl = (h) => `${h % 12 || 12} ${h < 12 ? "am" : "pm"}`;
  $("anBest").textContent = best ? `best: ${DAYS[best.di]} ${hl(best.h + H0)}–${hl(best.h + H0 + 1)}` : "";
  $("anHeat").innerHTML = `<div class="heat">${grid.map((row, di) => `<span class="dl">${DAYS[di]}</span>${row.map((x, h) =>
      `<span class="hc${x.n ? "" : " none"}" style="${x.n ? `--a:${(0.12 + 0.8 * x.ok / x.n).toFixed(2)}` : ""}" data-tip="${DAYS[di]} ${hl(h + H0)}: ${x.n ? `${x.ok} of ${x.n} connected` : "no calls"}"></span>`).join("")}`).join("")}</div>
    <div class="heat-x"><span>9 am</span><span>12 pm</span><span>3 pm</span><span>8 pm</span></div>`;
  bindTips($("anHeat"));
  // ---- every call: reply time against judge score; leads in green
  const pts = recent.filter(c => c.latency_p50 != null && c.score != null), X0 = 600, X1 = 2400, tgt = 800;
  const xp = (v) => (Math.min(X1, Math.max(X0, v)) - X0) / (X1 - X0) * 100;
  $("anScatter").innerHTML = pts.length ? `<div class="scat" role="img" aria-label="Each call by reply time and judge score; green dots are leads">
      <span class="tg" style="left:${xp(tgt)}%"></span>
      ${pts.map(c => `<a class="dot ${c.qualified ? "g" : ""}" href="#/library/${esc(c.call_id)}" style="left:${xp(c.latency_p50)}%;bottom:${Math.max(0, Math.min(100, c.score))}%"
         data-tip="${esc(c.lead || c.title || "Call")} · reply ${(c.latency_p50 / 1000).toFixed(2)} s · score ${c.score}${c.qualified ? " · lead sent" : ""}" aria-label="${esc(c.lead || c.title || "Call")}"></a>`).join("")}
      <span class="yl t">100</span><span class="yl b">0</span></div>
    <div class="scat-x"><span>0.6 s</span><span>0.8 s target</span><span>reply time →</span><span>2.4 s+</span></div>`
    : '<div class="panel-empty">No scored calls with timing yet.</div>';
  bindTips($("anScatter"));
  // ---- by product
  const byP = {};
  const shown = {};
  for (const x of P) { if (!x.product) continue; const key = x.product.trim().toLowerCase(); shown[key] ||= x.product.trim().replace(/^./, ch => ch.toUpperCase());
    const k = shown[key]; const r = byP[k] ||= { n: 0, l: 0, len: 0, lost: {} }; r.n++; r.len += x.c.duration_s || 0;
    if (x.c.qualified) r.l++; else { const at = !x.quantity ? "Before the quantity" : !x.city ? "Before the city" : "At confirmation"; r.lost[at] = (r.lost[at] || 0) + 1; } }
  const rows = Object.entries(byP).sort((a, b) => b[1].n - a[1].n);
  const avgRate = calls.length ? leads / calls.length : 0;
  $("anProducts").innerHTML = rows.length ? `<table class="an-t"><thead><tr><th>Product</th><th class="r">Calls</th><th class="r">Lead rate</th><th>Where it is lost</th><th class="r">Avg call</th></tr></thead><tbody>
    ${rows.map(([k, r]) => { const lost = Object.entries(r.lost).sort((a, b) => b[1] - a[1])[0], rate = r.l / r.n;
      return `<tr><th scope="row">${esc(k)}</th><td class="r mono">${r.n}</td><td class="r mono ${rate >= avgRate && r.n >= 2 ? "good" : ""}">${pct(rate)}</td><td class="lost">${lost ? `${esc(lost[0])} · ${lost[1]}` : "Nothing lost"}</td><td class="r mono muted">${mmss(r.len / r.n)}</td></tr>`; }).join("")}</tbody></table>`
    : '<div class="panel-empty pad">No products captured yet.</div>';
}
async function loadAnalytics() {
  analyticsExtra();
  const a = await fetch("/api/analytics").then(r => r.json());
  $("kpis").innerHTML = kpiHTML([["Total calls", a.total_calls, "recorded and scored"], ["Lead qualification", pct(a.qualification_rate), "product + quantity + city captured"],
    ["Avg QA score", a.avg_score ?? "–", "LLM judge, evidence-backed"], ["Audit verified", pct(a.audit_verified_rate), `${a.audited_calls} calls with a quantity`],
    ["Median latency", a.latency_p50_ms ? a.latency_p50_ms + " ms" : "–", "caller stops → agent speaks"], ["Handoffs", a.handoffs, "to WhatsApp or a human"]]);
  barChart($("chartDays"), Object.entries(a.calls_per_day).map(([d, n]) => [new Date(d).toLocaleDateString("en-IN", { day: "numeric", month: "short" }), n]));
  lineChart($("chartScores"), a.score_trend.map(s => [s.call_id.slice(9, 15).replace(/(..)(..)(..)/, "$1:$2"), s.score]));
  const bm = Object.entries(a.by_mode), tot = bm.reduce((x, [, n]) => x + n, 0) || 1;
  $("chartModes").innerHTML = bm.map(([l, n]) => `<div class="hbar" data-tip="${esc(l)}: ${n} calls"><span>${esc(l)}</span><div class="track"><i style="width:${n / tot * 100}%"></i></div><b>${n}</b></div>`).join("");
  bindTips($("chartModes"));
  const ex = a.experiments || [];
  $("abCard").innerHTML = `<div class="h3">Live A/B test</div>` + (ex.length ? `<table class="data">
    <thead><tr><th>Experiment</th><th class="c">Arm</th><th>Setting</th><th class="c">Calls</th><th class="c">Mean score</th><th class="c">Meeting / qualified</th><th class="c">Median latency</th></tr></thead><tbody>
    ${ex.map(e => `<tr><td>${esc(e.name)}</td><td class="c">${e.arm}</td><td><code>${esc(e.setting)}=${esc(e.value)}</code></td><td class="c num">${e.calls}${e.enough_data ? "" : ' <span class="chip warn" title="Under 30 calls per arm: the difference is mostly noise">few</span>'}</td>
      <td class="c num">${e.mean_score ?? "–"}</td><td class="c num">${pct(e.success_rate)}</td><td class="c num">${e.latency_p50_ms ? e.latency_p50_ms + " ms" : "–"}</td></tr>`).join("")}</tbody></table>`
    : `<p class="panel-empty">No experiment running. Set <code>AB_EXPERIMENT=name:setting=A|B</code> (for example <code>barge:soft_pause_min_speech_ms=300|450</code>) and restart: each call is assigned A or B at random and compared here.</p>`);
}

// ================================================================= quality
const TRAITS = { hindi_numbers: "Says numbers in Hindi words", no_unit_first: "Gives a number without a unit",
  confusable_product: "Similar-sounding product", product_pivot: "Switches product mid-call", vague_brief: "Vague requirement",
  busy_caller: "Busy, impatient buyer", corrects_agent: "Corrects the agent", wants_human: "Demands a human", self_correction: "Corrects themselves" };
const PERSONA_NAMES = { ramesh_busy: "Ramesh · busy", gurpreet_price: "Gurpreet · price", sunil_angry: "Sunil · angry",
                        meena_confused: "Meena · confused", neha_curious: "Neha · curious" };
function trainerValHTML(t) {
  if (!t) return '<div class="h3">Role-play trainer validation</div><div class="panel-empty">Run <code>python -m gym.trainer_sim --reps 2</code> to validate the personas and the evaluator.</div>';
  const by = (lv) => t.rows.filter(r => r.level === lv);
  const meet = (rs) => `${rs.filter(r => r.outcome === "meeting_booked").length}/${rs.length}`;
  const mean = (rs) => { const s = rs.map(r => r.overall).filter(x => x != null); return s.length ? Math.round(s.reduce((a, b) => a + b, 0) / s.length) : "–"; };
  const ex = by("expert"), wk = by("weak");
  const cell = (rs) => `<div class="scores">${rs.map(r => `<span class="chip ${r.outcome === "meeting_booked" ? "good" : r.outcome === "hung_up" ? "bad" : "warn"}" title="${esc(human(r.outcome))}">${r.overall ?? "–"}</span>`).join("")}</div>`;
  const rows = Object.keys(PERSONA_NAMES).map(p => `<tr><td>${PERSONA_NAMES[p]}</td><td>${cell(ex.filter(r => r.persona === p))}</td><td>${cell(wk.filter(r => r.persona === p))}</td></tr>`).join("");
  return `<div class="h3">Role-play trainer validation<span class="mono" style="text-transform:none;letter-spacing:0">simulated trainees vs the production personas and evaluator</span></div>
    <div class="kpis" style="box-shadow:none">${kpiHTML([["Expert · meetings booked", meet(ex), "good technique should win"], ["Weak · meetings booked", meet(wk), "weak calls should be refused"],
      ["Expert · mean score", mean(ex), "out of 100"], ["Weak · mean score", mean(wk), "out of 100"]])}</div>
    <table class="data"><thead><tr><th>Persona</th><th>Expert trainee · score per call</th><th>Weak trainee</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="note">Green = meeting booked, amber = brushed off / follow-up, red = hung up. A fair trainer lets good technique win and refuses weak calls.</p>`;
}
const RUBRIC = { requirement_capture: "Captures the full requirement", entity_confirmation: "Reads the quantity back", adaptivity: "Adapts to the caller",
  accuracy: "Never invents prices or promises", escalation_judgement: "Hands over at the right moment", efficiency: "Keeps the call short",
  tone: "Polite and warm", language: "Speaks the caller’s language" };
async function qualityQueue() {
  const all = await fetch("/api/calls?include_tests=false").then(r => r.ok ? r.json() : []).catch(() => []);
  const since = Date.now() - 30 * 864e5, recent = all.filter(c => new Date(c.created_at) >= since);
  const need = all.filter(c => c.audit === "needs_review").sort((a, b) => new Date(a.created_at) - new Date(b.created_at));
  const verified = all.filter(c => c.audit === "verified").length, audited = verified + need.length;
  $("qHead").innerHTML = need.length ? `${need.length} call${need.length > 1 ? "s" : ""} need a listen. <span class="h1-muted">${need.length === audited ? "None of the audited calls agree yet." : "Everything else agrees."}</span>`
    : `Nothing needs a listen. <span class="h1-muted">${audited ? "Everything agrees." : "No audited calls yet."}</span>`;
  // ---- review queue: what the agent took down against what the audit heard, with a jump to the moment
  const items = need.slice(0, 6), details = await Promise.all(items.map(c => fetch(`/api/calls/${c.call_id}`).then(r => r.ok ? r.json() : null).catch(() => null)));
  $("qQueue").innerHTML = items.length ? items.map((c, i) => {
    const au = details[i] && details[i].scorecard && details[i].scorecard.audit || {}, f = (au.flags || [])[0] || {};
    const heard = (f.audit_heard || []).map(x => Number(x).toLocaleString("en-IN")).join(" or ");
    const at = (au.turns || []).find(t => (t.audit_quantities || []).length && (t.audit_quantities || []).some(q => (f.audit_heard || []).includes(q.value)));
    const unit = ((details[i] && details[i].call && details[i].call.slots || {}).quantity || {}).unit || "";
    const reason = f.kind === "lead_quantity_unverified" ? "The audit could not confirm the quantity" : f.kind === "quantity_mismatch" ? "The audit heard a different quantity in one turn" : human(f.kind || "needs review").replace(/^./, x => x.toUpperCase());
    const clip = (x) => { x = String(x || "").trim(); return x.length > 60 ? x.slice(0, 58) + "…" : x; };
    const liveV = f.kind === "quantity_mismatch" ? clip(f.live) : (f.lead && f.lead.value != null ? `${Number(f.lead.value).toLocaleString("en-IN")} ${f.lead.unit || unit}` : "");
    const auditV = f.kind === "quantity_mismatch" ? clip(f.audit) : (heard ? `${heard} ${(f.lead && f.lead.unit) || unit}` : "");
    const atT = f.t != null ? f.t : at && at.t;
    return `<div class="qq"><div class="qq-main"><span class="qq-r"><i></i>${esc(reason)}</span>
        <span class="qq-c">${esc(c.who || "–")} · ${esc(c.lead || c.title || "")} · ${ago(c.created_at)}</span>
        <span class="qq-v"><span>live: <b>${esc(liveV || "—")}</b></span><span>audit: <b>${esc(auditV || "—")}</b></span></span></div>
      <div class="qq-btns"><a class="btn sm" href="#/library/${esc(c.call_id)}">Listen${atT != null ? ` at ${mmss(atT)}` : ""}</a><a class="btn sm" href="#/library/${esc(c.call_id)}">Settle the lead</a></div></div>`; }).join("")
    + (need.length > items.length ? `<p class="note">and ${need.length - items.length} more in <a href="#/library">Calls → Needs review</a>.</p>` : "")
    : '<div class="panel-empty">The after-call audit agrees with every captured lead.</div>';
  // ---- judge scores: distribution in 10-point buckets
  const scores = recent.map(c => c.score).filter(x => x != null), hc = Array(10).fill(0);
  scores.forEach(x => hc[Math.min(9, Math.floor(x / 10))]++);
  const med = scores.length ? q(scores, .5) : null, topH = Math.max(1, ...hc);
  $("qHistSub").textContent = med != null ? `median ${Math.round(med)} · target 80` : "";
  $("qHist").innerHTML = scores.length ? `<div class="hist" role="img" aria-label="Judge scores in 10-point buckets">${hc.map((v, i) => `<div class="hb2" data-tip="${i * 10}–${i * 10 + 9}: ${v} call${v === 1 ? "" : "s"}">
      <span class="${i >= 8 ? "good" : i >= 7 ? "acc" : ""}" style="height:${Math.max(2, v / topH * 100)}%"></span><small>${i * 10}</small></div>`).join("")}</div>` : '<div class="panel-empty">No judged calls in 30 days.</div>';
  bindTips($("qHist"));
  // ---- agreement
  const gold = await fetch("/api/scoreboard?channel=all&days=30").then(r => r.ok ? r.json() : null).catch(() => null);
  const agree = [["Audit agrees with the lead", "live words against the after-call re-hearing", audited ? pct(verified / audited) : "–"],
                 ["Reference calls labelled", "the gold set new versions are tested on", String(((gold || {}).gold || {}).calls || 0)],
                 ["Calls judged", "scored on the rubric below", String(scores.length)]];
  $("qAgree").innerHTML = agree.map(([k, d, v]) => `<div class="qa"><span><b>${k}</b><small>${d}</small></span><span class="v">${v}</span></div>`).join("");
  // ---- rubric: the judge's 1–5 scores per criterion, averaged over the latest judged calls
  const judged = recent.filter(c => c.score != null).slice(0, 25);
  const cards = await Promise.all(judged.map(c => fetch(`/api/calls/${c.call_id}`).then(r => r.ok ? r.json() : null).catch(() => null)));
  const agg = {};
  cards.forEach(d => { const sc = d && d.scorecard && d.scorecard.judge && d.scorecard.judge.scores; if (!sc) return;
    for (const [k, v] of Object.entries(sc)) { const n = typeof v === "object" ? v.score : v; if (typeof n !== "number") continue; (agg[k] ||= []).push(n); } });
  const rub = Object.entries(agg).map(([k, xs]) => [RUBRIC[k] || human(k).replace(/^./, c => c.toUpperCase()), xs.reduce((a, b) => a + b, 0) / xs.length / 5, xs.length]).sort((a, b) => b[1] - a[1]);
  $("qRubSub").textContent = rub.length ? `average of ${Math.max(...rub.map(r => r[2]))} judged calls` : "";
  $("qRubric").innerHTML = rub.length ? rub.map(([k, v, n]) => `<div class="qr" data-tip="${esc(k)}: ${pct(v)} of the best score, over ${n} calls"><div class="r1"><span>${esc(k)}</span><span class="mono">${pct(v)}</span></div>
      <div class="bar"><i class="${v >= .9 ? "good" : v >= .85 ? "acc" : "warn"}" style="width:${v * 100}%"></i></div></div>`).join("") : '<div class="panel-empty">No judge scores yet.</div>';
  bindTips($("qRubric"));
}
async function loadQuality() {
  qualityQueue();
  const qd = await fetch("/api/quality").then(r => r.json());
  $("trainerVal").innerHTML = trainerValHTML(qd.trainer_sim);
  const ev = qd.gym_runs.filter(r => r.kind === "eval");
  const cur = ev[ev.length - 1];                         // the current production configuration
  if (!cur) { $("qKpis").innerHTML = '<div class="kpi"><div class="l">No evaluation run yet</div></div>'; return; }
  $("qSub").textContent = "Simulated callers through the same code path as live calls.";
  $("buyerSub").textContent = `Latest evaluation · ${cur.n} simulated buyers with known requirements`;
  $("qKpis").innerHTML = kpiHTML([["Lead fully qualified", pct(cur.qualification), "product, quantity, city and timeline all correct"],
    ["Quantity accuracy", pct(cur.quantity), "captured quantity matches what the buyer wanted"],
    ["Misheard quantities caught", pct(cur.asr_recovery), "speech-recognition errors fixed by read-back"],
    ["Correct escalation", pct(cur.handoff), "human / WhatsApp handoff when needed"], ["QA score", cur.judge ?? "–", "evidence-backed call review"]]);
  const traits = Object.entries(cur.by_trait || {}).sort((a, b) => b[1] - a[1]);
  hbarChart($("chartTraits"), traits.map(([t, v]) => [TRAITS[t] || t, Math.round(v * 100)]));
}
function hbarChart(el, data) {                                 // horizontal bars, values in %
  if (!data.length) { el.innerHTML = '<div class="panel-empty">No data yet.</div>'; return; }
  el.innerHTML = data.map(([l, v]) => `<div class="hbar" data-tip="${esc(l)}: ${v}% qualified"><span>${esc(l)}</span><div class="track"><i style="width:${v}%"></i></div><b>${v}%</b></div>`).join("");
  bindTips(el);
}

// ================================================================= control tower
async function loadControl() {
  loadLive(); clearInterval(liveTimer); liveTimer = setInterval(() => { if (!$("page-control").classList.contains("hidden") && !document.hidden) loadLive(); }, 3000);
  const [c, b] = await Promise.all([fetch("/api/control").then(r => r.json()), fetch("/api/scoreboard?channel=all&days=1").then(r => r.ok ? r.json() : null).catch(() => null)]);
  loadControl.c = c; ctPipeline(c, b || {});
  const chip = (s) => `<span class="chip ${s === "ok" ? "good" : s === "on-device" ? "info" : "warn"}"><i class="d"></i>${esc(s)}</span>`;
  const roles = Object.entries(c.providers).map(([k, v]) => `<div class="status-row"><span class="k">${esc(k)}</span><span class="chain">${String(v).split(",").map(x => `<span>${esc(x)}</span>`).join('<span class="arrow">→</span>')}</span></div>`).join("");
  const st = Object.entries(c.provider_status || {}).map(([k, v]) => `<div class="status-row"><span class="mono" style="font-size:12px">${esc(k)}</span>${chip(v)}</div>`).join("");
  $("ctProviders").innerHTML = `${roles}<div class="h3" style="margin:22px 0 6px">Health at boot</div>${st || '<div class="panel-empty">No probe results.</div>'}`;
  const cm = c.compliance;
  const row = (k, v, x = "") => `<div class="status-row"><span class="k">${k}</span><span style="display:flex;gap:8px;align-items:center;text-align:right">${v}${x}</span></div>`;
  $("ctCompliance").innerHTML = row("Calling window", esc(cm.calling_window), cm.inside_window_now ? '<span class="chip good">open now</span>' : '<span class="chip warn">closed now</span>')
    + row("PII redaction", "Phone, email, PAN, GSTIN, Aadhaar masked before storage", '<span class="chip good">on</span>')
    + row("Recording", esc(cm.recording)) + row("Human handoff", esc(cm.human_handoff))
    + row("Second-model audit", "Every call with a quantity", '<span class="chip good">on</span>')
    + row("ASR test set", '<a href="/record" style="text-decoration:underline;text-underline-offset:3px">Record real-voice test lines →</a>');
  const pf = c.platform || {};
  $("ctCompliance").insertAdjacentHTML("beforeend", `<div class="h3" style="margin:22px 0 6px">Platform</div>` + row("Process role", esc(pf.role)) + row("Database", esc(pf.database))
    + row("Event bus", esc(pf.bus)) + row("Recordings", esc(pf.blobs)) + row("Calls per worker", esc(pf.worker_capacity)));
  const t = c.turn_taking;
  $("ctTurn").innerHTML = `<div class="kv"><span class="k">Endpoint silence</span><span><span class="num">${t.endpoint_ms} ms</span> after a complete phrase · <span class="num">${t.endpoint_incomplete_ms} ms</span> after "aur…", "500…"</span>
    <span class="k">Barge-in</span><span>pause after <span class="num">${t.soft_pause_ms} ms</span> of the caller's voice; stop on 1-2 confirmed words (one stop-word like "ruko" is enough); resume after <span class="num">${t.resume_after_s} s</span> if no words; near-field gated, echo-filtered</span>
    <span class="k">VAD threshold</span><span><span class="num">${t.vad_threshold}</span> (Silero v5, 32 ms frames)</span></div>`;
}

function ctPipeline(c, b) {
  const st = b.stages || {}, bud = b.budgets || {}, ps = c.provider_status || {}, pv = c.providers || {}, t = c.turn_taking || {};
  const ok = (re) => { const xs = Object.entries(ps).filter(([k]) => re.test(k)); return !xs.length ? null : xs.every(([, x]) => x === "ok" || x === "on-device"); };
  const ms = (k) => (st[k] || {}).p50 != null ? `${st[k].p50} ms` : "—", over = (k) => (st[k] || {}).p50 != null && bud[k] != null && st[k].p50 > bud[k];
  const models = Object.keys(ps).filter(k => !/tts/i.test(k));
  const steps = [["Line in", "Exotel phone · browser", "", null],
                 ["Turn detector", `waits ${t.endpoint_ms ?? "–"} ms after a finished phrase`, ms("endpoint"), over("endpoint") ? false : (st.endpoint || {}).p50 != null ? true : null],
                 ["Speech to text", esc(pv.stt || "–"), ms("stt"), over("stt") ? false : (st.stt || {}).p50 != null ? true : null],
                 ["Model", (() => { const chain = String(pv.talker || models.join(",")).split(",").map(x => x.trim()).filter(Boolean);
                    return `${esc((chain[0] || "–").replace(/^[^:]+:/, ""))}${chain.length > 1 ? ` · ${chain.length - 1} backup${chain.length > 2 ? "s" : ""}` : ""}`; })(), ms("llm"), ok(/^(?!.*tts)/i) === false ? false : over("llm") ? false : true],
                 ["Voice", esc(pv.tts || "–"), ms("tts"), ok(/tts/i) === false ? false : over("tts") ? false : true],
                 ["Line out", "to the caller's ear", ms("net"), (st.net || {}).p50 != null ? !over("net") : null]];
  const v2v = ((b.metrics || {}).v2v_p50_ms || {}).value;
  $("ctPipeSub").textContent = `medians · today${v2v != null ? ` · ${(v2v / 1000).toFixed(2)} s end to end` : ""}`;
  $("ctPipe").innerHTML = steps.map(([k, who, m, good]) => `<div class="ps ${good === false ? "warn" : ""}"><span class="st ${good == null ? "muted" : good ? "good" : "warn"}"><i></i>${good == null ? "No data today" : good ? "Healthy" : "Over budget"}</span>
      <b>${k}</b><small>${who}</small><span class="ms">${m}</span></div>`).join('<span class="arr" aria-hidden="true">→</span>');
  const cm = c.compliance || {}, pf = c.platform || {};
  const acc = [["Speech perception", `silence wait ${ms("endpoint")} · final transcript ${ms("stt")}`, [
      ["Turn-taking", `Waits ${t.endpoint_ms} ms after a finished phrase, ${t.endpoint_incomplete_ms} ms when the sentence sounds unfinished.`],
      ["Interruptions", `Pauses after ${t.soft_pause_ms} ms of the caller talking over; resumes after ${t.resume_after_s} s if it was only a short word.`],
      ["Voice detector", `Threshold ${t.vad_threshold} (Silero v5, 32 ms frames).`]]],
    ["Reasoning", `first words ${ms("llm")}`, [["Talker", esc(String(pv.talker || "–").split(",").join(" → "))], ["Lead tracker", esc(pv.state || "–")], ["Judge", esc(pv.judge || "–")]]],
    ["Response", `first audio ${ms("tts")}`, [["Voice", esc(pv.tts || "–")]]],
    ["After the call", "audit on every call with a quantity", [["Calling window", `${esc(cm.calling_window || "–")} · ${cm.inside_window_now ? "open now" : "closed now"}`],
      ["Privacy", "Phone, email, PAN, GSTIN and Aadhaar masked before storage"], ["Recording", esc(cm.recording || "–")], ["Platform", `${esc(pf.database || "–")} · ${esc(pf.bus || "–")} · ${esc(pf.blobs || "–")}`]]]];
  $("ctAcc").innerHTML = acc.map(([k, sum, items], i) => `<details class="acc" ${i ? "" : "open"}><summary><span>${k}</span><span class="sum">${sum}</span></summary>
      ${items.map(([a, v]) => `<div class="ai"><span>${a}</span><span>${v}</span></div>`).join("")}</details>`).join("");
}

// ================================================================= agents (versioned config)
const KIND_LABEL = { trainer: "Practice suppliers", buyer_qualification: "Buyer enquiries", seller_pitch: "Seller leads" };
const FIELDS_BY_KIND = {
  trainer: [["persona.name", "Name"], ["persona.label", "Character (one line)"], ["persona.difficulty", "Difficulty", "select:easy,medium,hard"],
            ["persona.public", "What the trainee sees", "area"], ["persona.personality", "How they behave", "area"],
            ["persona.hidden.situation", "Hidden: situation", "area"], ["persona.hidden.hidden_objection", "Hidden: objection", "area"],
            ["persona.hidden.real_need", "Hidden: real need", "area"], ["persona.hidden.agrees_if", "Agrees to a meeting if", "area"],
            ["persona.hidden.ends_if", "Hangs up if", "area"], ["persona.voice", "Voice (bulbul speaker:fallback)"]],
  buyer_qualification: [["persona.buyer_name", "Buyer name"], ["persona.city", "City"], ["persona.searched", "Product searched"], ["persona.enquiry", "Enquiry (as said)"]],
  seller_pitch: [["persona.seller_name", "Seller name"], ["persona.business", "Business"], ["persona.city", "City"], ["persona.products", "Products"],
                 ["persona.status", "Their status", "area"]],
};
const COMMON_FIELDS = [["opening", "Opening line (overrides the default)", "area"], ["voice", "Voice override"],
                       ["plan.silence_timeout_s", "Silence before check-in (s)", "num"], ["plan.max_call_s", "Max call length (s)", "num"],
                       ["plan.soft_pause_min_speech_ms", "Barge-in: pause after caller speech (ms)", "num"]];
const getp = (o, path) => path.split(".").reduce((x, k) => x == null ? undefined : x[k], o);
function setp(o, path, v) {
  const ks = path.split("."), last = ks.pop();
  const t = ks.reduce((x, k) => (x[k] = x[k] && typeof x[k] === "object" ? x[k] : {}), o);
  if (v === "" || v == null) delete t[last]; else t[last] = v;
}
let agentsCache = [], agentSel = null, liveTimer = 0;

function reviewHTML(c, publishLabel, title) {
  const show = (v) => esc(typeof v === "string" ? v : JSON.stringify(v)).slice(0, 160);
  const rows = (c.diff || []).map(d => `<tr><td class="mono">${esc(d.path)}</td><td><span class="chip ${d.change === "removed" ? "bad" : d.change === "added" ? "good" : "warn"}">${d.change}</span></td>
      <td class="muted">${d.old !== undefined ? show(d.old) : "—"}</td><td>${d.new !== undefined ? show(d.new) : "—"}</td></tr>`).join("");
  const size = c.prompt_chars ? `<span class="chip">prompt ${c.prompt_chars.toLocaleString("en-IN")} chars${c.prompt_chars_live ? ` (live ${c.prompt_chars_live.toLocaleString("en-IN")})` : ""}</span>` : "";
  return `<div class="card pad review"><div class="h3">${esc(title || "Before publishing")}${size}</div>
    ${rows ? `<table class="data diff"><thead><tr><th>Field</th><th>Change</th><th>Live</th><th>${publishLabel ? "New" : "That version"}</th></tr></thead><tbody>${rows}</tbody></table>` : '<p class="panel-empty">No changes.</p>'}
    ${(c.warnings || []).map(w => `<div class="review-warn">! ${esc(w)}</div>`).join("")}
    ${c.plan ? `<div class="h3" style="margin-top:14px">The call will follow</div><ol class="plan">${c.plan.map(p => `<li>${esc(p)}</li>`).join("")}</ol>` : ""}
    <div style="display:flex;gap:8px;margin-top:12px">${publishLabel ? `<button class="btn primary" id="aePublish">${esc(publishLabel)}</button>` : ""}<button class="btn" id="aeCancel">${publishLabel ? "Back to editing" : "Close"}</button></div></div>`;
}
// a small still voice orb for an agent card; its light swings toward the pointer while it is hovered
function miniOrb(cv, hex, lx = -0.55, ly = -0.6) {
  const dpr = Math.min(2, devicePixelRatio || 1), S = cv.clientWidth * dpr; if (!S) return;
  if (cv.width !== S) { cv.width = S; cv.height = S; }
  const g = cv.getContext("2d"), cell = 2 * dpr, n = Math.ceil(S / cell), c = n / 2, R = n * 0.4, col = hexRGB(hex);
  const ll = Math.hypot(lx, ly, 0.8), Lx = lx / ll, Ly = ly / ll, Lz = 0.8 / ll;
  g.clearRect(0, 0, S, S);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const dx = (i - c) / R, dy = (j - c) / R, r2 = dx * dx + dy * dy, thr = (BAYER[(j & 3) * 4 + (i & 3)] + 0.5) / 16;
    let l, sp = 0, out = r2 > 1;
    if (out) l = 0.16 * Math.exp(-(Math.sqrt(r2) - 1) * 6);
    else { const nz = Math.sqrt(1 - r2), dif = Math.max(0, dx * Lx + dy * Ly + nz * Lz); sp = Math.pow(Math.max(0, 2 * dif * nz - Lz), 18); l = 0.1 + 0.9 * dif + 0.35 * sp; }
    if (l <= thr) continue;
    const m = Math.min(1, l), w = Math.min(1, sp * 1.4);       // toward white only at the highlight
    g.fillStyle = out ? `rgba(${col[0]},${col[1]},${col[2]},0.3)` : `rgba(${Math.round(col[0] + (255 - col[0]) * w)},${Math.round(col[1] + (255 - col[1]) * w)},${Math.round(col[2] + (255 - col[2]) * w)},${(0.45 + 0.55 * m).toFixed(2)})`;
    g.fillRect(i * cell, j * cell, cell * 0.8, cell * 0.8);
  }
}
const KIND_TINT = { trainer: "#7DB4FF", buyer_qualification: "#F2A93B", seller_pitch: "#2EC4B6" };
async function agentGallery() {
  $("agentsEdit").classList.add("hidden"); $("agentGallery").classList.remove("hidden");
  const calls = await fetch("/api/calls?include_tests=false").then(r => r.ok ? r.json() : []).catch(() => []);
  const wk = Date.now() - 7 * 864e5, stats = {};
  for (const c of calls) {
    if (!c.agent_id || new Date(c.created_at) < wk) continue;
    const st = stats[c.agent_id] ||= { n: 0, won: 0, lat: [] };
    st.n++; if (c.qualified || /meeting/.test(c.outcome || "")) st.won++; if (c.latency_p50 != null) st.lat.push(c.latency_p50);
  }
  const ROLE = { trainer: "Practice supplier", buyer_qualification: "Buyer qualification", seller_pitch: "Seller pitch" };
  const persona = (a) => { const p = (a.config || {}).persona || {};
    return a.kind === "trainer" ? [p.label, p.difficulty && `${p.difficulty} difficulty`].filter(Boolean).join(" · ")
      : a.kind === "buyer_qualification" ? [p.enquiry || p.searched, p.city].filter(Boolean).join(" · ")
      : [p.business || p.company || p.products, p.city].filter(Boolean).join(" · "); };
  const voice = (a) => { const v = ((a.config || {}).persona || {}).voice || (a.config || {}).voice; return v ? String(v).split(":")[0] : "default voice"; };
  const kinds = Object.keys(KIND_LABEL).map(k => [k, agentsCache.filter(a => a.kind === k).length]).filter(([, n]) => n);
  $("agCount").textContent = kinds.map(([k, n]) => `${n} ${{ trainer: "practice", buyer_qualification: "buyer", seller_pitch: "seller" }[k]}`).join(" · ");
  const order = ["buyer_qualification", "seller_pitch", "trainer"];
  const list = [...agentsCache].sort((x, y) => order.indexOf(x.kind) - order.indexOf(y.kind) || (y.calls || 0) - (x.calls || 0));
  $("agentGallery").innerHTML = `<div class="ag-cards">${list.map(a => { const k = a.kind, st = stats[a.id] || { n: 0, won: 0, lat: [] }, p50 = st.lat.length ? q(st.lat, .5) : null;
      return `<article class="card ag-card" data-id="${esc(a.id)}">
        <div class="ag-top"><canvas class="ag-orb" data-tint="${KIND_TINT[k]}" aria-hidden="true"></canvas>
          <div class="ag-id"><span class="pill ${st.n ? "good" : ""}"><i></i>${st.n ? "Live" : "Quiet"}</span><span class="mono muted">v${a.version}</span></div></div>
        <h3 class="ag-name">${esc(a.name)}</h3><div class="ag-role">${esc(ROLE[k] || k)}</div>
        ${persona(a) ? `<div class="ag-persona">${esc(persona(a))}</div>` : ""}
        <dl class="ag-stats"><div><dt>calls · 7 d</dt><dd>${st.n}</dd></div><div><dt>${k === "trainer" ? "meetings" : k === "seller_pitch" ? "meetings" : "qualified"}</dt><dd>${st.n ? Math.round(st.won / st.n * 100) + "%" : "–"}</dd></div>
          <div><dt>reply p50</dt><dd class="${latCls(p50)}">${p50 != null ? (p50 / 1000).toFixed(2) + " s" : "–"}</dd></div></dl>
        <div class="ag-voice">voice ${esc(voice(a))}</div>
        <div class="ag-btns"><button class="btn primary" data-talk="${esc(a.id)}" data-kind="${esc(k)}">${ICON.play}Talk</button><a class="btn" href="#/agents/${encodeURIComponent(a.id)}">Edit</a></div></article>`; }).join("")}
    <article class="card ag-card ag-new"><h3 class="ag-name">Start a new agent</h3><p class="ag-persona">Pick a starting point. It copies that kind's lead form, guardrails and test call; edit it, then publish.</p>
      ${kinds.map(([k]) => `<button class="ag-tpl" data-tpl="${esc(k)}"><span><b>${esc(ROLE[k])}</b><small>${esc({ buyer_qualification: "Qualify a buyer enquiry: product, quantity, city, timeline", seller_pitch: "Pitch a paid plan to a supplier and book a meeting", trainer: "A supplier persona your sales team practises on" }[k])}</small></span><span aria-hidden="true">→</span></button>`).join("")}</article></div>`;
  document.querySelectorAll("#agentGallery [data-tpl]").forEach(b => b.onclick = async () => {
    const base = agentsCache.find(a => a.kind === b.dataset.tpl); if (!base) return;
    const r = await fetch("/api/agents", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: base.kind, name: `New ${ROLE[base.kind].toLowerCase()}`, config: base.config }) });
    const j = await r.json(); if (!r.ok) return toast((j.errors || ["Could not create the agent"])[0], "bad");
    toast(`Created ${j.name}: edit it, then publish`, "good"); refreshModes(); location.hash = `#/agents/${encodeURIComponent(j.id)}`;
  });
  document.querySelectorAll("#agentGallery .ag-orb").forEach(cv => {
    miniOrb(cv, cv.dataset.tint);
    const card = cv.closest(".ag-card"); let raf = 0, lx = -0.55, ly = -0.6, tx = lx, ty = ly;
    const step = () => { lx += (tx - lx) * 0.15; ly += (ty - ly) * 0.15; miniOrb(cv, cv.dataset.tint, lx, ly); raf = Math.abs(tx - lx) + Math.abs(ty - ly) > 0.01 ? requestAnimationFrame(step) : 0; };
    if (REDUCED) return;
    card.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(); tx = Math.max(-1, Math.min(1, (e.clientX - r.left - r.width / 2) / 90)); ty = Math.max(-1, Math.min(1, (e.clientY - r.top - r.height / 2) / 90)); if (!raf) raf = requestAnimationFrame(step); });
    card.addEventListener("mouseleave", () => { tx = -0.55; ty = -0.6; if (!raf) raf = requestAnimationFrame(step); });
  });
  document.querySelectorAll("#agentGallery [data-talk]").forEach(b => b.onclick = () => { location.hash = "#/call"; const m = document.querySelector(`#modes button[data-mode="${b.dataset.kind}"]`); if (m && !ws) m.click();
    setTimeout(() => { const p = document.querySelector(`#personas .persona[data-id="${b.dataset.talk}"]`); p && p.click(); }, 50); });
}
async function loadAgents(selectId) {
  const nc = $("numbers"), home = document.querySelector("#page-agents .section-title");
  if (nc && home && nc.parentElement !== $("page-agents")) home.after(nc);
  agentsCache = await fetch("/api/agents").then(r => r.json());
  loadNumbers();
  $("page-agents").classList.toggle("editing", !!selectId);
  if (!selectId) { agentSel = null; return agentGallery(); }
  $("agentGallery").classList.add("hidden"); $("agentsEdit").classList.remove("hidden");
  const groups = Object.keys(KIND_LABEL).map(k => [k, agentsCache.filter(a => a.kind === k)]).filter(([, a]) => a.length);
  $("agentList").innerHTML = groups.map(([k, as]) => `<div class="al-group">${KIND_LABEL[k]}</div>` + as.map(a => `
    <button class="al-item ${a.id === (selectId || agentSel) ? "on" : ""}" data-id="${esc(a.id)}">
      <span class="pa" style="background:${grad(a.id)}">${esc(initials(a.name))}</span>
      <span class="al-txt"><b>${esc(a.name)}</b><small>${esc(a.id)}</small></span>
      <span class="al-meta"><span class="chip">v${a.version}</span><span class="mono muted">${a.calls ?? 0} calls</span></span></button>`).join("")).join("");
  document.querySelectorAll("#agentList .al-item").forEach(b => b.onclick = () => { history.replaceState(null, "", `#/agents/${encodeURIComponent(b.dataset.id)}`); openAgent(b.dataset.id); });
  openAgent(selectId);
}
function fieldHTML([path, label, type = "text"], cfg) {
  const v = getp(cfg, path) ?? "";
  const id = "f_" + path.replace(/\./g, "_");
  if (type === "area") return `<label class="fld"><span>${label}</span><textarea id="${id}" data-path="${path}" rows="2">${esc(v)}</textarea></label>`;
  if (type.startsWith("select:")) return `<label class="fld"><span>${label}</span><select id="${id}" data-path="${path}">${type.slice(7).split(",").map(o => `<option ${o === v ? "selected" : ""}>${o}</option>`).join("")}</select></label>`;
  return `<label class="fld"><span>${label}</span><input id="${id}" data-path="${path}" data-type="${type}" type="${type === "num" ? "number" : "text"}" value="${esc(v)}"></label>`;
}
async function openAgent(id) {
  agentSel = id;
  document.querySelectorAll("#agentList .al-item").forEach(b => b.classList.toggle("on", b.dataset.id === id));
  const a = await fetch(`/api/agents/${encodeURIComponent(id)}`).then(r => r.json());
  const cfg = a.config;
  const ROLE_ = { trainer: "practice supplier", buyer_qualification: "buyer qualification", seller_pitch: "seller pitch" };
  const liveV = a.versions.find(v => v.version === a.version) || {}, nextV = ((a.versions[0] || {}).version || a.version) + 1;
  $("agentEditor").innerHTML = `<a class="back" href="#/agents">${ICON.back}Agents</a><header class="ae-head2"><div class="ae-id">
      <canvas class="ae-orb" aria-hidden="true"></canvas><div><div class="ae-namerow"><input class="ae-name" id="aeName" value="${esc(a.name)}" aria-label="Agent name"><span class="ae-role">· ${esc(ROLE_[a.kind] || a.kind)}</span></div>
      <span class="ae-sub"><span class="pill warn"><i></i>Draft v${nextV}</span> live version v${a.version}${liveV.created_at ? ` · last published ${ago(new Date(liveV.created_at * 1000).toISOString())}` : ""} · <span class="mono">${esc(a.id)}</span></span></div></div>
      <div class="ae-actions"><button class="btn" id="aeHist">Version history</button><button class="btn" id="aeDup">Duplicate</button></div></header>
    <div class="ae-cols"><div>
      <div class="h3">Persona</div><div class="fields">${(FIELDS_BY_KIND[a.kind] || []).map(f => fieldHTML(f, cfg)).join("")}</div>
      <div class="h3" style="margin-top:20px">Behaviour</div><div class="fields">${COMMON_FIELDS.map(f => fieldHTML(f, cfg)).join("")}</div>
      <details class="adv"><summary>Advanced: full configuration (JSON)</summary><textarea id="aeJson" rows="14" spellcheck="false">${esc(JSON.stringify(cfg, null, 2))}</textarea>
        <p class="note">Editing the JSON overrides the form fields above for this save.</p></details>
      <div class="ae-bar"><span class="ae-bar-t" id="aeChanges">No changes since v${a.version}</span><input class="input plain" id="aeNote" placeholder="What changed? (shown in the version history)">
        <button class="btn" id="aeDiscard">Discard</button><button class="btn primary" id="aeSave">Review &amp; publish v${nextV}</button></div>
      <div class="ae-err" id="aeErr"></div>
    </div><div>
      <section class="ae-test"><canvas class="ae-orb sm" aria-hidden="true"></canvas><b>Test draft v${nextV} before anyone else hears it</b>
        <span class="muted">Calls use the published version; a test call here uses what you publish next.</span>
        <button class="btn primary" id="aeTry">${ICON.play}Talk to ${esc(a.name.split(" ")[0])}</button></section>
      <div class="h3" id="aeVersions" style="margin-top:20px">Version history</div><div class="versions">${a.versions.map(v => `<div class="ver ${v.version === a.version ? "cur" : ""}">
        <span class="mono">v${v.version}</span><span class="vn">${esc(v.note || "—")}<small>${new Date(v.created_at * 1000).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })} · ${v.calls} calls</small></span>
        ${v.version === a.version ? '<span class="chip good">live</span>' : `<span class="ver-btns"><button class="btn sm" data-compare="${v.version}">Compare</button><button class="btn sm" data-restore="${v.version}">Restore</button></span>`}</div>`).join("")}</div>
      <div class="h3" style="margin-top:20px">Danger zone</div><button class="btn" id="aeArchive">Archive agent</button>
      <p class="note">Archived agents disappear from the practice page; their calls and versions are kept.</p></div></div>
    <div id="aeReview"></div>`;
  let jsonDirty = false;
  $("aeJson").oninput = () => { jsonDirty = true; markDirty(); };
  const orbs = $("agentEditor").querySelectorAll(".ae-orb"); orbs.forEach(cv => miniOrb(cv, KIND_TINT[a.kind] || "#F2A93B"));
  const start = JSON.stringify(cfg) + "|" + a.name;
  function markDirty() {
    let n = 0; document.querySelectorAll("#agentEditor [data-path]").forEach(el => { if (String(getp(cfg, el.dataset.path) ?? "") !== el.value) n++; });
    if ($("aeName").value !== a.name) n++; if (jsonDirty) n = Math.max(n, 1);
    $("aeChanges").innerHTML = n ? `<b>${n} change${n > 1 ? "s" : ""}</b> since v${a.version}` : `No changes since v${a.version}`;
    $("agentEditor").querySelector(".ae-bar").classList.toggle("dirty", n > 0);
  }
  $("agentEditor").querySelectorAll("[data-path], #aeName").forEach(el => el.addEventListener("input", markDirty));
  $("aeDiscard").onclick = () => openAgent(id);
  $("aeHist").onclick = () => $("aeVersions").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
  $("aeDup").onclick = async () => {
    const r = await fetch("/api/agents", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ kind: a.kind, name: `Copy of ${a.name}`, config: cfg }) });
    const j = await r.json(); if (!r.ok) return toast((j.errors || ["Could not duplicate"])[0], "bad");
    toast(`Created ${j.name}`, "good"); refreshModes(); location.hash = `#/agents/${encodeURIComponent(j.id)}`;
  };
  $("aeTry").onclick = () => { location.hash = "#/call"; const m = document.querySelector(`#modes button[data-mode="${a.kind}"]`); if (m && !ws) { m.click(); }
    setTimeout(() => { const p = document.querySelector(`#personas .persona[data-id="${a.id}"]`); p && p.click(); }, 50); };
  $("aeSave").onclick = async () => {
    const next = draftConfig();
    if (!next) return;
    // review first: what changes, what the guards say, the plan the call will follow; then publish
    const c = await fetch(`/api/agents/${encodeURIComponent(id)}/check`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: next }) }).then(r => r.json());
    if (!c.ok) { $("aeErr").innerHTML = (c.errors || [c.detail || "Check failed"]).map(esc).join("<br>"); return; }
    $("aeErr").textContent = "";
    $("aeReview").innerHTML = reviewHTML(c, `Publish v${(a.versions[0] || {}).version + 1 || 2}`);
    $("aeReview").scrollIntoView({ behavior: "smooth", block: "nearest" });
    $("aePublish").onclick = () => publish(next);
    $("aeCancel").onclick = () => { $("aeReview").innerHTML = ""; };
  };
  function draftConfig() {
    let next;
    if (jsonDirty) { try { next = JSON.parse($("aeJson").value); } catch (e) { $("aeErr").textContent = "The JSON is not valid: " + e.message; return; } }
    else {
      next = JSON.parse(JSON.stringify(cfg));
      document.querySelectorAll("#agentEditor [data-path]").forEach(el => {
        const raw = el.value.trim();
        setp(next, el.dataset.path, el.dataset.type === "num" ? (raw === "" ? "" : Number(raw)) : raw);
      });
      if (next.plan && !Object.keys(next.plan).length) delete next.plan;
    }
    return next;
  }
  async function publish(next) {
    const r = await fetch(`/api/agents/${encodeURIComponent(id)}`, { method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: $("aeName").value, config: next, note: $("aeNote").value }) });
    const j = await r.json();
    if (!r.ok) { $("aeErr").innerHTML = (j.errors || [j.detail || "Save failed"]).map(esc).join("<br>"); return; }
    toast(`Published ${j.name} v${j.version}. New calls use it now.`, "good");
    refreshModes(); loadAgents(id);
  }
  document.querySelectorAll("#agentEditor [data-compare]").forEach(b => b.onclick = async () => {
    const v = a.versions.find(x => x.version === +b.dataset.compare);
    const c = await fetch(`/api/agents/${encodeURIComponent(id)}/check`, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: v.config }) }).then(r => r.json());
    $("aeReview").innerHTML = reviewHTML(c, null, `Restoring v${v.version} would change (compared with live v${a.version}):`);
    $("aeReview").scrollIntoView({ behavior: "smooth", block: "nearest" });
    if ($("aeCancel")) $("aeCancel").onclick = () => { $("aeReview").innerHTML = ""; };
  });
  document.querySelectorAll("#agentEditor [data-restore]").forEach(b => b.onclick = async () => {
    await fetch(`/api/agents/${encodeURIComponent(id)}/rollback/${b.dataset.restore}`, { method: "POST" });
    toast(`Restored v${b.dataset.restore}`, "good"); refreshModes(); loadAgents(id);
  });
  $("aeArchive").onclick = async () => {
    if (!confirm(`Archive ${a.name}? It will no longer appear on the practice page.`)) return;
    await fetch(`/api/agents/${encodeURIComponent(id)}/archive`, { method: "POST", headers: { "Content-Type": "application/json" }, body: '{"archived":true}' });
    agentSel = null; toast(`Archived ${a.name}`); refreshModes(); loadAgents();
    $("agentEditor").innerHTML = '<div class="empty-state"><b>Select an agent</b>Pick one on the left to see and edit its configuration.</div>';
  };
}
$("newAgentBtn").onclick = async () => {
  const base = agentsCache.find(a => a.id === agentSel) || agentsCache[0];
  if (!base) return;
  const r = await fetch("/api/agents", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind: base.kind, name: `Copy of ${base.name}`, config: base.config }) });
  const j = await r.json();
  if (!r.ok) return toast((j.errors || ["Could not create the agent"])[0], "bad");
  toast(`Created ${j.name}: edit it, then save`, "good"); refreshModes(); loadAgents(j.id);
};
function refreshModes() {
  fetch("/api/modes").then(r => r.json()).then(d => { modes = d.modes; if (!ws) { const keep = scenario; fillPersonas();
    const p = document.querySelector(`#personas .persona[data-id="${keep}"]`); p && p.click(); } }).catch(() => {});
}
async function loadNumbers() {
  const nums = await fetch("/api/numbers").then(r => r.json());
  const opts = (sel) => `<option value="">— nobody —</option>` + agentsCache.map(a => `<option value="${esc(a.id)}" ${a.id === sel ? "selected" : ""}>${esc(a.name)}</option>`).join("");
  $("numbers").innerHTML = `<table class="data"><thead><tr><th>Number</th><th>Answered by</th><th>Provider</th><th></th></tr></thead><tbody>
    ${nums.map(n => `<tr><td class="mono">${esc(n.number)}</td><td><select data-num="${esc(n.number)}">${opts(n.agent_id)}</select></td><td>${esc(n.provider)}</td>
      <td class="c"><button class="btn" data-del="${esc(n.number)}">Remove</button></td></tr>`).join("")}
    <tr><td><input class="input plain" id="numNew" placeholder="+918047000000" style="height:32px"></td><td><select id="numAgent">${opts(agentSel)}</select></td><td>exotel</td>
      <td class="c"><button class="btn primary" id="numAdd">Add number</button></td></tr></tbody></table>
    <p class="note">When a call arrives on a number, its agent answers. Numbers come from the telephony provider (Exotel) in phase 3.</p>`;
  const put = async (num, agent) => { const r = await fetch(`/api/numbers/${encodeURIComponent(num)}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ agent_id: agent }) });
    const j = await r.json(); if (!r.ok) toast((j.errors || ["Could not save"])[0], "bad"); else toast(`${num} → ${agent || "nobody"}`, "good"); loadNumbers(); };
  document.querySelectorAll("#numbers select[data-num]").forEach(sel => sel.onchange = () => put(sel.dataset.num, sel.value));
  document.querySelectorAll("#numbers [data-del]").forEach(b => b.onclick = async () => { await fetch(`/api/numbers/${encodeURIComponent(b.dataset.del)}`, { method: "DELETE" }); loadNumbers(); });
  $("numAdd").onclick = () => put($("numNew").value.trim(), $("numAgent").value);
}

// ================================================================= live operations (control tower)
async function loadLive() {
  const l = await fetch("/api/live").then(r => r.json()).catch(() => null);
  if (!l) return;
  const cap = l.workers.reduce((a, w) => a + (w.capacity || 0), 0), act = l.workers.reduce((a, w) => a + (w.active || 0), 0);
  const lagTotal = Object.values(l.bus.lag || {}).reduce((a, b) => a + (b || 0), 0);
  $("liveKpis").innerHTML = kpiHTML([["Live calls", l.calls.length, "right now"], ["Capacity in use", cap ? `${act}/${cap}` : "–", `${l.workers.length} call worker${l.workers.length === 1 ? "" : "s"}`],
    ["Bus backlog", lagTotal, "events not yet consumed"], ["Alerts", l.alerts.length, "most recent 30"]]);
  $("liveRole").textContent = `role ${l.role}`;
  const busy = act, capN = cap || 0;
  $("ctCap").innerHTML = !capN ? `<span class="cap-n">0 <span>lines: no call worker is running</span></span>` : `<span class="cap-n">${busy} <span>of ${capN} lines busy</span></span>
    <div class="slots" aria-hidden="true">${[...Array(Math.min(40, capN || 0))].map((_, i) => `<i class="${i < busy ? "on" : ""}"></i>`).join("")}</div>
    <span class="cd-note">${l.workers.length} worker${l.workers.length === 1 ? "" : "s"} · queue ${Object.values(l.bus.lag || {}).some(n => n) ? "has a backlog" : "empty"}</span>`;
  const t0 = Date.now() / 1000;
  $("ctLine").innerHTML = l.calls.length ? l.calls.map(x => `<div class="ln"><span><b>${esc(x.title)}</b><small>${esc(human(x.mode))} · ${x.source === "phone" ? "phone" : "browser"} · ${esc(STATE_STEP[x.state] || human(x.state))}</small></span><span class="mono">${mmss(t0 - x.started_at)}</span></div>`).join("")
    : '<div class="panel-empty">Nobody on the line right now.</div>';
  const FIX = { slow_turn: ["See where the time goes", "#/scoreboard"], provider_failing: ["Check providers", "#/control"], llm_fallback: ["See the call", null],
                action_failed: ["Open the call", null], error: ["Open the call", null], call_failed: ["Open the call", null], no_conversation: ["Open the call", null], handoff_requested: ["Open the call", null] };
  $("ctAlerts").innerHTML = l.alerts.length ? l.alerts.slice(0, 4).map(a => { const [fx, href] = FIX[a.kind] || ["Open the call", null], link = href || (a.call_id ? `#/library/${esc(a.call_id)}` : "#/control");
      return `<div class="al"><span class="t"><i class="${a.severity === "crit" ? "bad" : "warn"}"></i>${esc(human(a.kind).replace(/^./, x => x.toUpperCase()))}<span class="mono">${new Date(a.at * 1000).toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" })}</span></span>
        <span class="d">${esc(String(a.detail).slice(0, 120))}</span><a href="${link}">${fx} →</a></div>`; }).join("")
    : '<div class="panel-empty">No alerts.</div>';
  $("ctUpdated").innerHTML = `<i class="dot"></i>Updated ${new Date().toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit", second: "2-digit" })}`;
  const ps = (loadControl.c || {}).provider_status || {}, bad = Object.entries(ps).filter(([, x]) => x !== "ok" && x !== "on-device");
  const recent = l.alerts.filter(a => Date.now() / 1000 - a.at < 3600).length;
  $("ctHead").innerHTML = `${bad.length ? `${bad.length} provider${bad.length > 1 ? "s" : ""} not answering.` : "Everything is answering."} <span class="h1-muted">${
    recent ? `${recent} alert${recent > 1 ? "s" : ""} in the last hour.` : l.calls.length ? `${l.calls.length} call${l.calls.length > 1 ? "s" : ""} on the line.` : "Nothing needs attention."}</span>`;

  const now = Date.now() / 1000;
  $("liveWorkers").innerHTML = l.workers.length ? `<table class="data"><thead><tr><th>Worker</th><th class="c">Load</th><th class="c">Calls</th><th class="c">Heartbeat</th></tr></thead><tbody>
    ${l.workers.map(w => `<tr><td><span class="mono">${esc(w.id)}</span>${w.draining ? ' <span class="chip warn">draining</span>' : ""}<div class="sub muted" style="font-size:11.5px">${esc(w.url)}</div></td>
      <td class="c"><div class="load"><i style="width:${Math.min(100, ((w.active + w.reserved) / Math.max(1, w.capacity)) * 100)}%"></i></div><span class="mono">${w.active}/${w.capacity}</span></td>
      <td class="c num">${w.calls_total}</td><td class="c num">${Math.max(0, Math.round(now - w.seen))} s ago</td></tr>`).join("")}</tbody></table>`
    : '<div class="panel-empty">No call worker is registered. Start one: <code>ROLE=worker python -m app.platform.worker</code></div>';
  $("liveCount").textContent = l.calls.length;
  $("liveCalls").innerHTML = l.calls.length ? l.calls.map(c => `<div class="status-row"><span><b style="font-weight:500">${esc(c.title)}</b>
      <span class="sub muted" style="display:block;font-size:11.5px">${esc(c.call_id)} · ${esc(c.worker)} · ${c.turns} turns</span></span>
      <span style="display:flex;gap:8px;align-items:center"><span class="state-pill ${esc(c.state)}">${esc(c.state)}</span><span class="mono">${mmss(now - c.started_at)}</span></span></div>`).join("")
    : '<div class="panel-empty">No calls right now.</div>';
  $("busBackend").textContent = l.bus.backend;
  $("busLag").innerHTML = Object.entries(l.bus.lag || {}).map(([g, n]) => `<div class="status-row"><span class="k">${esc(g)}</span><span class="chip ${n ? "warn" : "good"}">${n ? `${n} behind` : "caught up"}</span></div>`).join("")
    || '<div class="panel-empty">No consumer group yet.</div>';
  $("liveAlerts").innerHTML = l.alerts.length ? `<ul class="timeline">${l.alerts.slice(0, 12).map(a => `<li><span class="t">${new Date(a.at * 1000).toLocaleTimeString("en-IN", { hour: "2-digit", minute: "2-digit" })}</span>
      <i class="d ${a.severity === "crit" ? "bad" : "warn"}"></i><span class="e">${esc(human(a.kind))}<small>${esc(a.detail)}${a.call_id ? ` · <a href="#/library/${esc(a.call_id)}" style="text-decoration:underline">${esc(a.call_id)}</a>` : ""}</small></span></li>`).join("")}</ul>`
    : '<div class="panel-empty">No alerts. Slow turns, model fallbacks, errors and silent calls show up here.</div>';
}

route();

// settings: one tab at a time (Team, Webhooks & keys, Phone numbers, Audit log)
function setSettingsTab(t) {
  document.querySelectorAll(".set-tabs [role=tab]").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === t)));
  document.querySelectorAll(".set-panel").forEach(p => p.classList.toggle("hidden", p.dataset.panel !== t));
  if (t === "numbers") {                 // the numbers table lives with the agents; borrow it while this tab is open
    (agentsCache.length ? Promise.resolve() : fetch("/api/agents").then(r => r.json()).then(x => { agentsCache = x; })).then(() => {
      const card = $("numbers"); if (card) { $("setNumbersSlot").appendChild(card); loadNumbers(); } });
  }
}
document.querySelectorAll(".set-tabs [role=tab]").forEach(b => b.onclick = () => setSettingsTab(b.dataset.tab));
$("setInviteBtn").onclick = () => { const f = $("invEmail"); if (f) { f.scrollIntoView({ block: "center" }); f.focus(); } };

// sign-in: the voice orb fills the left panel, right of the headline; still until the pointer moves, its light follows it
function gateOrb() {
  const cv = document.querySelector(".gate-orb"); if (!cv) return;
  gateFacts();
  let lx = -0.55, ly = -0.6, tx = lx, ty = ly, raf = 0;
  const draw = () => {
    const dpr = Math.min(2, devicePixelRatio || 1), W = cv.clientWidth, H = cv.clientHeight; if (!W || !H) return;
    if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const cell = 3, cols = Math.floor(W / cell), rows = Math.floor(H / cell), narrow = W < 720;
    const cx = cols * (narrow ? 0.5 : 0.7), cy = rows * (narrow ? 0.76 : 0.6), R = narrow ? Math.min(rows * 0.16, cols * 0.3) : Math.min(rows * 0.24, cols * 0.22);
    const ll = Math.hypot(lx, ly, 0.8), Lx = lx / ll, Ly = ly / ll, Lz = 0.8 / ll;
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
      const dx = (i - cx) / R, dy = (j - cy) / R, r2 = dx * dx + dy * dy; if (r2 > 2.6) continue;
      const thr = (BAYER[(j & 3) * 4 + (i & 3)] + 0.5) / 16;
      if (r2 > 1) { if (0.15 * Math.exp(-(Math.sqrt(r2) - 1) * 6) <= thr) continue; g.fillStyle = "rgba(242,169,59,0.3)"; g.fillRect(i * cell, j * cell, cell - 0.6, cell - 0.6); continue; }
      const nz = Math.sqrt(1 - r2), dif = Math.max(0, dx * Lx + dy * Ly + nz * Lz), spec = Math.pow(Math.max(0, 2 * dif * nz - Lz), 18);
      const l = 0.06 + 0.8 * dif + 0.5 * spec; if (l <= thr) continue;
      g.fillStyle = spec > 0.5 ? "rgba(255,248,232,0.95)" : `rgba(242,169,59,${(0.4 + 0.6 * Math.min(1, l)).toFixed(2)})`;
      g.fillRect(i * cell, j * cell, cell - 0.6, cell - 0.6);
    }
  };
  requestAnimationFrame(draw);
  addEventListener("resize", () => requestAnimationFrame(draw));
  if (REDUCED) return;
  const step = () => { lx += (tx - lx) * 0.08; ly += (ty - ly) * 0.08; draw(); raf = Math.abs(tx - lx) + Math.abs(ty - ly) > 0.004 ? requestAnimationFrame(step) : 0; };
  const art = cv.closest(".gate-art");
  art.addEventListener("mousemove", (e) => { const r = cv.getBoundingClientRect(), narrow = r.width < 720;
    tx = Math.max(-1, Math.min(1, (e.clientX - r.left - r.width * (narrow ? 0.5 : 0.7)) / (r.width * 0.3)));
    ty = Math.max(-1, Math.min(1, (e.clientY - r.top - r.height * (narrow ? 0.76 : 0.6)) / (r.height * 0.35))); if (!raf) raf = requestAnimationFrame(step); });
  art.addEventListener("mouseleave", () => { tx = -0.55; ty = -0.6; if (!raf) raf = requestAnimationFrame(step); });
}
