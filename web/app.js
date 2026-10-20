// Asha voice console: live call (mic -> 16 kHz PCM16 over WebSocket, agent PCM16 24 kHz -> speakers),
// call library, analytics, quality and control tower. Echo cancellation / noise suppression come from the
// browser's WebRTC audio stack (getUserMedia constraints).

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = (x) => x == null ? "–" : Math.round(x * 100) + "%";
const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
let mode = "trainer", scenario = null, modes = {}, plan = null, ws = null, micCtx = null, micStream = null, playCtx = null;
let playHead = 0, sources = [], callStart = 0, timerId = null, latencies = [], libFilter = "all", libCache = [], showTests = false;

// ================================================================= router
const PAGES = ["call", "library", "detail", "analytics", "quality", "control"];
function route() {
  const [, page = "call", id] = location.hash.split("/");
  const p = PAGES.includes(page) ? page : "call";
  PAGES.forEach(x => $("page-" + x).classList.toggle("hidden", x !== (p === "call" && id ? "detail" : p)));
  document.querySelectorAll(".nav a").forEach(a => a.classList.toggle("on", a.dataset.page === (p === "detail" ? "library" : p)));
  if (p === "call" && id) return showDetail(id);
  ({ library: loadLibrary, analytics: loadAnalytics, quality: loadQuality, control: loadControl }[p] || (() => {}))();
}
window.addEventListener("hashchange", route);

// ================================================================= setup
async function unlock() {        // public deployment: ACCESS_CODE is set on the server
  const code = prompt("Access code");
  if (code && (await fetch("/unlock", { method: "POST", body: JSON.stringify({ code }) })).ok) location.reload();
  else document.body.innerHTML = '<p style="padding:24px">Access code required. Reload to try again.</p>';
}
fetch("/api/modes").then(r => r.status === 401 ? Promise.reject(unlock()) : r.json()).then(d => {
  modes = d.modes; plan = d.plan;
  if (!d.call_library) {          // CALL_LIBRARY=off: recordings and transcripts are never served
    document.querySelector('.nav a[data-page="library"]').remove();
    PAGES.splice(PAGES.indexOf("library"), 1); PAGES.splice(PAGES.indexOf("detail"), 1);
  }
  $("providers").textContent = `${d.providers.stt} · ${d.providers.llm.split(":").pop()} · ${d.providers.tts_effective || d.providers.tts}`;
  fillPersonas();
});
fetch("/api/control").then(r => r.json()).then(c => {
  const st = Object.values(c.provider_status || {});
  const degraded = st.some(s => s !== "ok" && s !== "on-device");
  $("sideFoot").innerHTML = `<span class="chip ${degraded ? "warn" : "good"}">${degraded ? "Degraded: fallbacks active" : "All providers healthy"}</span>`;
});
document.querySelectorAll("#modes .mode").forEach(b => b.onclick = () => {
  if (ws) return;
  document.querySelectorAll("#modes .mode").forEach(x => x.classList.remove("on"));
  b.classList.add("on"); mode = b.dataset.mode; fillPersonas(); renderLead({});
});
function fillPersonas() {
  const list = modes[mode] || [];
  scenario = list[0] && list[0].id;
  $("personas").innerHTML = list.map((s, i) => {
    if (mode === "trainer") {
      const tone = { easy: "good", medium: "warn", hard: "bad" }[s.difficulty] || "";
      return `<button class="persona ${i ? "" : "on"}" data-id="${esc(s.id)}"><b>${esc(s.name)} <span class="chip ${tone}">${esc(s.difficulty)}</span></b>
        <span class="trait">${esc(s.trait)}</span><span class="about">${esc(s.about)}</span></button>`;
    }
    const [name, ...rest] = s.label.split(" · ");
    return `<button class="persona ${i ? "" : "on"}" data-id="${esc(s.id)}"><b>${esc(name)}</b>${esc(rest.join(" · "))}</button>`;
  }).join("");
  $("personas").classList.toggle("rich", mode === "trainer");
  renderBrief();
  document.querySelectorAll("#personas .persona").forEach(b => b.onclick = () => {
    if (ws) return;
    document.querySelectorAll("#personas .persona").forEach(x => x.classList.remove("on"));
    b.classList.add("on"); scenario = b.dataset.id; renderBrief();
  });
  $("leadTitle").firstChild.textContent = mode === "trainer" ? "Supplier mood " : mode === "seller_pitch" ? "Deal notes " : "Lead capture ";
  renderLead({});
}
$("callBtn").onclick = () => ws ? endCall() : startCall();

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
  micCtx.createMediaStreamSource(micStream).connect(node);
}

// ================================================================= playback (interruptible)
function playPcm(buf) {
  const i16 = new Int16Array(buf), f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const ab = playCtx.createBuffer(1, f32.length, 24000);
  ab.copyToChannel(f32, 0);
  const s = playCtx.createBufferSource(); s.buffer = ab; s.connect(playCtx.destination);
  playHead = Math.max(playHead, playCtx.currentTime + 0.02);
  s.start(playHead); playHead += ab.duration;
  sources.push(s); s.onended = () => { sources = sources.filter(x => x !== s); };
}
function clearPlayback() {           // barge-in: drop everything queued, instantly
  sources.forEach(s => { try { s.stop(); } catch (_) {} }); sources = []; playHead = 0;
  if (playCtx && playCtx.state === "suspended") playCtx.resume();
}
// two-stage barge-in: the server pauses us the instant the caller talks over the agent, then resumes (false alarm)
// or sends "clear" (real interruption). Suspending the context freezes the schedule, so resume continues mid-word.
function pausePlayback() { if (playCtx && playCtx.state === "running") playCtx.suspend(); }
function resumePlayback() { if (playCtx && playCtx.state === "suspended") playCtx.resume(); }

// ================================================================= call lifecycle
async function startCall() {
  resetCall();
  playCtx = new AudioContext();
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = async () => { ws.send(JSON.stringify({ type: "start", mode, scenario, vary: varyDetails() })); await startMic(); };
  ws.onmessage = (e) => typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : playPcm(e.data);
  ws.onclose = () => stopLocal();
  $("callLabel").textContent = "End call"; $("callBtn").classList.add("danger");
  callStart = Date.now(); timerId = setInterval(() => $("timer").textContent = mmss((Date.now() - callStart) / 1000), 500);
}
function endCall() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "end" }));
  stopMic(); clearPlayback(); setState("thinking", "analysing call…"); $("callBtn").disabled = true;
}
function stopMic() { if (micStream) micStream.getTracks().forEach(t => t.stop()); if (micCtx) micCtx.close(); micStream = micCtx = null; }
function stopLocal() {
  stopMic(); clearInterval(timerId); ws = null;
  $("callLabel").textContent = "Start call"; $("callBtn").classList.remove("danger"); $("callBtn").disabled = false;
  setState("idle", $("status").textContent.startsWith("analys") || $("status").textContent.startsWith("audit") ? "call ended" : $("status").textContent);
}
function setState(s, label) { $("stage").className = "stage " + s; $("status").className = "state-pill " + s; $("status").textContent = label || s; }

// ================================================================= server events
function onEvent(m) {
  switch (m.type) {
    case "ready": if (m.about) { const ab = document.getElementById("aboutLine"); if (ab) ab.textContent = m.about; }
      $("title").textContent = m.title; $("avatar").textContent = (m.title.match(/[A-Z]/g) || ["A"])[0]; renderLead(m.slots); break;
    case "state": setState(m.state); break;
    case "user_partial": $("partial").textContent = m.text; break;
    case "user_final": $("partial").textContent = ""; addMsg("user", m.text, `${mode === "trainer" ? "you (rep)" : "caller"} · asr ${m.confidence}`); break;
    case "agent_text": {
      const who = (mode === "trainer" ? "customer (AI)" : "Asha") + (m.interrupted ? " · interrupted" : "");
      const last = [...document.querySelectorAll("#transcript .msg.assistant")].pop();
      if (m.replace && last) {                    // interrupted after the full text arrived: cut the bubble back
        last.classList.add("interrupted");
        last.innerHTML = `<span class="who">${esc(who)}</span>${esc(m.text || "…")}`;
      } else if (m.text) addMsg("assistant", m.text, who, m.interrupted);
      break;
    }
    case "clear": clearPlayback(); break;
    case "pause": pausePlayback(); break;
    case "resume": resumePlayback(); break;
    case "user_retract": { const u = [...document.querySelectorAll("#transcript .msg.user")].pop(); if (u) u.remove(); break; }
    case "slots": renderLead(m.slots); if (m.sentiment) $("sentiment").textContent = m.sentiment; break;
    case "metrics": addLatency(m); break;
    case "event": addEvent(m); break;
    case "agent_hangup": setTimeout(endCall, 400); break;
    case "scorecard": $("scorecard").innerHTML = scorecardHTML(m); $("scorecard").classList.remove("hidden"); setState("thinking", "auditing lead…");
      $("scorecard").scrollIntoView({ behavior: "smooth" }); break;
    case "audit": $("scorecard").insertAdjacentHTML("beforeend", auditHTML(m)); setState("idle", "call ended"); ws && ws.close(); break;
  }
}
function addMsg(role, text, who, interrupted, ts) {
  $("emptyMsg") && $("emptyMsg").remove();
  const d = document.createElement("div");
  d.className = `msg ${role}${interrupted ? " interrupted" : ""}`;
  d.innerHTML = `<span class="who">${ts != null ? `<span class="ts">${mmss(ts)}</span>` : ""}${esc(who)}</span>${esc(text)}`;
  $("transcript").appendChild(d); $("transcript").scrollTop = 1e9;
}
function addEvent(e) {
  const li = document.createElement("li");
  li.innerHTML = `<span class="ts">${e.t.toFixed(1)}s</span>${esc(e.kind.replace(/_/g, " "))}${e.detail ? ` <span class="muted">· ${esc(String(e.detail).slice(0, 60))}</span>` : ""}`;
  $("events").prepend(li);
}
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
  return String(v);
}
function renderBrief() {
  $("briefCard").classList.toggle("hidden", mode !== "trainer" || !plan);
  if (mode !== "trainer" || !plan) return;
  const p = (modes.trainer || []).find(x => x.id === scenario) || {};
  $("brief").innerHTML = `<p style="margin:0 0 8px;font-size:14px"><b>You are</b> an IndiaMART sales executive. <b>${esc(p.name || "The supplier")}</b> already sells on IndiaMART with a <b>free listing</b>: <span id="aboutLine">${esc(p.about || "")}</span></p>
    <label style="display:flex;gap:8px;align-items:center;font-size:13px;margin:0 0 8px"><input type="checkbox" id="varyBox" ${varyDetails() ? "checked" : ""}> New business details every call (same personality)</label>
    <p style="margin:0 0 8px;font-size:14px"><b>You are selling</b> the IndiaMART paid subscription below, <b>not</b> buying or selling their products.</p>
    <p style="margin:0 0 10px;font-size:14px"><b>Goal:</b> get them interested and agree to a <b>meeting at a specific time</b>.<br>
    <span class="muted">Try opening with: "Namaste, main ___ IndiaMART se bol raha/rahi hoon. Kya do minute baat ho sakti hai?"</span></p>
    <div class="plan"><b>${esc(plan.name)}</b><div class="muted" style="font-size:13px;margin:2px 0 8px">${esc(plan.price)}</div>
    <ul class="clean" style="font-size:13px">${plan.benefits.map(b => `<li>${esc(b)}</li>`).join("")}</ul>
    <div class="muted" style="font-size:12px;margin-top:8px">Suits ${esc(plan.suits)}. Meeting = ${esc(plan.meeting)}.</div></div>`;
}
function varyDetails() { try { return localStorage.getItem("varyDetails") === "1"; } catch (_) { return false; } }
document.addEventListener("change", e => { if (e.target && e.target.id === "varyBox") { try { localStorage.setItem("varyDetails", e.target.checked ? "1" : "0"); } catch (_) {} } });
function renderLead(s) {
  s = s || {};
  if (mode === "trainer") {
    const m = ["interest", "patience"].map(k => `<div class="meter"><label><span>${k}</span><span>${s[k] ?? "–"}</span></label><div class="bar"><div class="fill" style="width:${s[k] || 0}%"></div></div></div>`).join("");
    const chk = [["real_need_uncovered", "Real need", "uncovered"], ["hidden_objection_uncovered", "Hidden objection", "uncovered"],
                 ["plan_pitched", "Plan explained", "done"], ["meeting_asked", "Meeting asked", "done"]]
      .map(([k, l, yes]) => `<div class="field"><span class="k">${l}</span><span class="v ${s[k] ? "" : "none"}">${s[k] ? yes : "not yet"}</span><span>${s[k] ? '<span class="chip good">✓</span>' : ""}</span></div>`).join("");
    const out = s.outcome && s.outcome !== "ongoing" ? `<div style="margin-top:10px"><span class="chip ${s.outcome === "meeting_booked" ? "good" : s.outcome === "follow_up" ? "warn" : "bad"}">${esc(s.outcome.replace(/_/g, " "))}</span></div>` : "";
    $("meters").innerHTML = m; $("lead").innerHTML = chk + out; return;
  }
  $("meters").innerHTML = "";
  $("lead").innerHTML = (FIELDS[mode] || []).map(([k, l]) => {
    const v = fmtVal(s[k]);
    const ok = (k === "quantity" && s.confirmed_quantity) || (k === "product" && s.confirmed_product);
    return `<div class="field"><span class="k">${l}</span><span class="v ${v ? "" : "none"}">${esc(v || "—")}</span><span>${ok ? '<span class="chip good">✓ confirmed</span>' : ""}</span></div>`;
  }).join("");
}
function addLatency(m) {
  if (!m.overlap) latencies.push(m.voice_to_voice_ms);
  const max = Math.max(1500, m.voice_to_voice_ms);
  const rows = [["Endpoint", m.endpoint_ms], ...(m.ack_ms ? [["Acknowledged", m.ack_ms]] : []), ["LLM first token", m.llm_ttft_ms],
                ["TTS first audio", m.tts_ttfb_ms], ["Full reply", m.voice_to_voice_ms]];
  $("latency").innerHTML = rows.map(([k, v]) => `<div class="lat"><span>${k}</span><div class="track"><div class="bar" style="width:${Math.min(100, (v / max) * 100)}%"></div></div><span>${v} ms</span></div>`).join("");
  const s = [...latencies].sort((a, b) => a - b);
  $("latSummary").textContent = s.length ? `· p50 ${s[Math.floor(s.length / 2)]} ms` : "";
}
function resetCall() {
  $("transcript").innerHTML = ""; $("events").innerHTML = ""; $("partial").textContent = ""; $("sentiment").textContent = "";
  $("latency").innerHTML = '<div class="muted" style="font-size:14px">Per-turn timings appear after the first reply.</div>';
  $("latSummary").textContent = ""; $("scorecard").classList.add("hidden"); latencies = []; renderLead({});
}

// ================================================================= scorecard, audit, follow-up
function donut(score) {
  const v = Math.max(0, Math.min(100, score || 0)), r = 38, c = 2 * Math.PI * r;
  return `<svg class="donut" viewBox="0 0 92 92" role="img" aria-label="QA score ${v} of 100"><circle cx="46" cy="46" r="${r}" fill="none" stroke="var(--line)" stroke-width="8"/>
    <circle cx="46" cy="46" r="${r}" fill="none" stroke="var(--primary)" stroke-width="8" stroke-linecap="round" stroke-dasharray="${c * v / 100} ${c}" transform="rotate(-90 46 46)"/>
    <text x="46" y="51" text-anchor="middle" font-size="22" font-weight="600" fill="var(--ink)">${score ?? "–"}</text></svg>`;
}
function howChip(h, k) {              // uncovered by your question / volunteered by the supplier / missed
  const how = (h.how || {})[k] || ((h.uncovered || {})[k + "_uncovered"] ? "uncovered" : "missed");
  return { uncovered: '<span class="chip good">uncovered by you</span>', volunteered: '<span class="chip warn">came up, but not from your questions</span>' }[how]
    || '<span class="chip bad">missed</span>';
}
function scorecardHTML(c) {
  const j = c.judge || {}, sp = c.speech || {}, s = c.slots || {};
  let tiles;
  if (c.mode === "trainer") {
    tiles = [["Your talk ratio", pct(sp.human_talk_ratio)], ["Pace", sp.human_wpm ? sp.human_wpm + " wpm" : "–"], ["Questions asked", sp.human_questions],
             ["Filler words", sp.filler_count], ["Longest monologue", (sp.longest_monologue_s ?? "–") + " s"], ["You interrupted", sp.barge_ins]];
  } else {
    const f = (FIELDS[c.mode] || []).map(x => x[0]); const got = f.filter(k => fmtVal(s[k])).length;
    tiles = [["Lead fields captured", `${got}/${f.length}`], ...(c.mode === "buyer_qualification" ? [["Quantity read back", s.confirmed_quantity ? "✓ yes" : "✗ no"]] : []),
             ["Agent latency p50", sp.agent_latency_p50_ms ? sp.agent_latency_p50_ms + " ms" : "–"], ["Agent talk share", sp.human_talk_ratio != null ? pct(1 - sp.human_talk_ratio) : "–"],
             ["Caller interruptions", sp.barge_ins], ["Turns", sp.turns]];
  }
  const crit = Object.entries(j.scores || {}).map(([k, v]) => `<div class="crit"><div class="head"><span>${esc(k.replace(/_/g, " "))}</span>
      <span class="dots" aria-label="${v.score} of 5">${[1, 2, 3, 4, 5].map(i => `<i class="${i <= (v.score || 0) ? "on" : ""}"></i>`).join("")}</span></div>
      <q>${esc(v.evidence || "")}</q><div style="font-size:14px">${esc(v.comment || "")}</div></div>`).join("");
  const nextP = j.next_practice ? `<div class="card"><h3>Practise next</h3><p style="margin:0;font-size:14px">${esc(j.next_practice)}</p></div>` : "";
  const imp = (j.improvements || []).map(i => `<li><b>${esc(i.at || "")}</b> instead of “${esc(i.instead_of || "")}” → try “${esc(i.try || "")}”</li>`).join("");
  const hr = c.hidden_reveal ? `<div class="card"><h3>What ${esc(c.hidden_reveal.persona)} was hiding</h3><div class="reveal">
      <div><b>Their situation:</b> ${esc(c.hidden_reveal.situation || "")}</div>
      <div><b>Hidden objection:</b> ${esc(c.hidden_reveal.hidden_objection)} ${howChip(c.hidden_reveal, "hidden_objection")}</div>
      <div><b>Real need:</b> ${esc(c.hidden_reveal.real_need)} ${howChip(c.hidden_reveal, "real_need")}</div>
      <div><b>Would have agreed to a meeting if:</b> ${esc(c.hidden_reveal.agrees_if || c.hidden_reveal.buys_if || "")}</div></div></div>` : "";
  const fu = c.followup ? `<div class="card"><h3>WhatsApp follow-up ${c.followup.ready_to_send ? '<span class="chip good" style="text-transform:none;letter-spacing:0">ready to send</span>' : '<span class="chip warn" style="text-transform:none;letter-spacing:0">incomplete lead</span>'}</h3>
      <div class="wa">${esc(c.followup.text)}</div><p class="muted" style="font-size:12px;margin:8px 0 0">Drafted from the structured lead, not by the LLM, so it can't invent details. Sending needs a WhatsApp Business API account.</p></div>` : "";
  return `<div class="card"><div class="score-top">${donut(j.overall)}<div style="flex:1;min-width:240px">
      <div class="label">${c.mode === "trainer" ? "Your practice score" : "QA scorecard · " + esc(c.mode.replace(/_/g, " "))}</div>
      <div style="font-size:18px;font-weight:600;margin:2px 0">${esc((j.outcome || "–").replace(/_/g, " "))}</div>
      <div class="muted" style="font-size:14px">${esc(j.summary || j.error || "")}</div>
      ${j.provisional ? `<div class="chip warn" style="margin-top:8px;text-transform:none;letter-spacing:0" title="The main evaluator was unavailable. Scores from different models are not comparable.">Provisional: scored by backup evaluator ${esc((j.evaluator || "").split(":").pop())}</div>` : ""}</div></div>
      <div class="tiles" style="margin-top:14px">${tiles.map(([k, v]) => `<div class="tile"><span>${k}</span><b>${v ?? "–"}</b></div>`).join("")}</div></div>
    ${hr}<div class="two"><div class="card"><h3>Rubric with evidence</h3>${crit || '<div class="muted">No rubric (judge unavailable).</div>'}</div>
    <div style="display:grid;gap:16px;align-content:start">${imp ? `<div class="card"><h3>Say this instead</h3><ul class="clean">${imp}</ul></div>` : ""}${nextP}${fu}</div></div>`;
}
function auditHTML(a) {
  const badge = { verified: '<span class="chip good">✓ verified</span>', needs_review: '<span class="chip warn">⚠ needs review</span>',
                  no_quantity_to_verify: '<span class="chip">nothing to verify</span>' }[a.verdict] || esc(a.verdict);
  const lq = a.lead_quantity && a.lead_quantity.value != null ? `${a.lead_quantity.value} ${a.lead_quantity.unit || ""}` : "–";
  const flags = (a.flags || []).map(f => f.kind === "lead_quantity_unverified"
    ? `<li>Lead quantity <b>${esc(lq)}</b> was not heard by the auditor (it heard: ${esc((f.audit_heard || []).join(", ") || "none")})</li>`
    : `<li><span class="ts">${f.t}s</span>live: “${esc(f.live)}” · auditor: “${esc(f.audit)}”</li>`).join("");
  return `<div class="card"><h3>Post-call audit <span class="muted" style="text-transform:none;letter-spacing:0;font-weight:500">second model: ${esc(a.auditor)}</span></h3>
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">${badge}<span>Lead quantity <b>${esc(lq)}</b></span></div>
    ${flags ? `<ul class="clean">${flags}</ul>` : `<p class="muted" style="margin:8px 0 0;font-size:14px">An independent re-transcription of the recording agrees with what the agent captured.</p>`}</div>`;
}

// ================================================================= library
const AUDIT_CHIP = { verified: '<span class="chip good">✓ audited</span>', needs_review: '<span class="chip warn">⚠ review</span>' };
async function loadLibrary() {
  libCache = await fetch(`/api/calls?include_tests=${showTests}`).then(r => r.json());
  const tabs = [["all", "All"], ["trainer", "Practice calls"], ["buyer_qualification", "AI agent: buyer"], ["seller_pitch", "AI agent: seller"]];
  $("libTabs").innerHTML = tabs.map(([k, l]) => `<button data-f="${k}" class="${libFilter === k ? "on" : ""}">${l} <span class="muted">${k === "all" ? libCache.length : libCache.filter(c => c.mode === k).length}</span></button>`).join("");
  $("libTabs").insertAdjacentHTML("beforeend", `<label class="muted" style="margin-left:auto;display:flex;gap:6px;align-items:center;font-size:14px;cursor:pointer">
      <input type="checkbox" id="showTests" ${showTests ? "checked" : ""}> Show test calls (simulated callers)</label>`);
  $("showTests").onchange = (e) => { showTests = e.target.checked; loadLibrary(); };
  document.querySelectorAll("#libTabs button").forEach(b => b.onclick = () => { libFilter = b.dataset.f; loadLibrary(); });
  const rows = libCache.filter(c => libFilter === "all" || c.mode === libFilter);
  $("libGrid").innerHTML = rows.length ? rows.map(c => `<div class="card lcard">
      <div class="row" style="justify-content:space-between"><span class="label">${esc(c.industry)}</span>${c.score != null ? `<span class="chip violet">QA ${c.score}</span>` : ""}</div>
      <div class="title">${esc(c.mode_label)}${c.who ? ` · ${esc(c.who)}` : ""}</div>
      <div class="row">${c.source === "simulator" ? '<span class="chip warn">test call</span>' : ""}${c.languages.map(l => `<span class="chip">${esc(l)}</span>`).join("")}${AUDIT_CHIP[c.audit] || ""}${c.qualified ? '<span class="chip good">qualified</span>' : ""}${c.handoff ? '<span class="chip">handoff</span>' : ""}</div>
      <div class="lead">${esc(c.lead || (c.outcome ? c.outcome.replace(/_/g, " ") : ""))}</div>
      ${c.has_audio ? `<audio controls preload="none" src="/api/calls/${c.call_id}/audio"></audio>` : ""}
      <div class="foot"><span>${new Date(c.created_at).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })} · ${mmss(c.duration_s || 0)}</span>
        <a href="#/call/${c.call_id}">Open →</a></div></div>`).join("")
    : '<div class="muted">No calls yet. Start one from Live call.</div>';
}

async function showDetail(id) {
  const d = await fetch(`/api/calls/${id}`).then(r => r.json()).catch(() => null);
  if (!d) { $("page-detail").innerHTML = '<p class="muted">Call not found.</p>'; return; }
  const c = d.call, card = d.scorecard;
  const tr = c.transcript.map(t => `<div class="msg ${t.role}${t.interrupted ? " interrupted" : ""}"><span class="who"><span class="ts">${mmss(t.t_start)}</span>${t.role === "user" ? "caller" : "Asha"}</span>${esc(t.text)}</div>`).join("");
  const prevMode = mode; mode = c.mode;
  const leadHtml = (FIELDS[c.mode] || []).map(([k, l]) => { const v = fmtVal((c.slots || {})[k]);
    return `<div class="field"><span class="k">${l}</span><span class="v ${v ? "" : "none"}">${esc(v || "—")}</span><span></span></div>`; }).join("");
  mode = prevMode;
  $("page-detail").innerHTML = `<div class="page-head"><div><a href="#/library">← Call library</a><h1 style="margin-top:6px">${esc(c.title)}</h1>
      <p>${esc(c.call_id)} · ${mmss(c.duration_s)} · ${esc((c.providers || {}).llm || "")}${(c.pii_redacted || []).length ? ` · PII redacted: ${esc(c.pii_redacted.join(", "))}` : ""}</p></div></div>
    <div class="call-grid"><div class="card callcard"><div style="padding:14px 18px;border-bottom:1px solid var(--line)"><audio controls preload="none" style="width:100%" src="/api/calls/${c.call_id}/audio"></audio></div>
      <div id="dtranscript" style="max-height:520px;overflow:auto;display:flex;flex-direction:column;gap:10px;padding:16px 18px">${tr}</div></div>
      <div class="rail">${leadHtml ? `<div class="card"><h3>Captured lead</h3>${leadHtml}</div>` : ""}${card && card.audit ? auditHTML(card.audit) : ""}</div></div>
    <div class="score-wrap">${card ? scorecardHTML(card) : '<div class="card muted">No scorecard for this call.</div>'}</div>`;
}

// ================================================================= charts (single-series SVG, hover tooltips)
const tip = $("tip");
function bindTips(root) {
  root.querySelectorAll("[data-tip]").forEach(el => {
    el.addEventListener("mousemove", e => { tip.textContent = el.dataset.tip; tip.style.opacity = 1; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY - 30 + "px"; });
    el.addEventListener("mouseleave", () => tip.style.opacity = 0);
  });
}
function barChart(el, data, { fmt = v => v, max } = {}) {          // data: [[label, value]]
  if (!data.length) { el.innerHTML = '<div class="muted">No data yet.</div>'; return; }
  const W = 560, H = 220, L = 30, B = 26, T = 18, w = Math.min((W - L) / data.length, 120), top = max || Math.max(...data.map(d => d[1]), 1);
  const ticks = [0, .5, 1].map(f => top * f);
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><g class="grid">${ticks.map(t => { const y = H - B - (H - B - T) * t / top;
      return `<line x1="${L}" x2="${W}" y1="${y}" y2="${y}"/><text x="${L - 6}" y="${y + 4}" text-anchor="end">${fmt(Math.round(t * 10) / 10)}</text>`; }).join("")}</g>
    ${data.map(([l, v], i) => { const h = (H - B - T) * v / top, x = L + i * w + w * .2, bw = w * .6;
      return `<g data-tip="${esc(l)}: ${esc(fmt(v))}"><rect x="${L + i * w}" y="${T}" width="${w}" height="${H - B - T}" fill="transparent"/>
        <path d="M${x},${H - B} v${-Math.max(h - 4, 0)} q0,-4 4,-4 h${bw - 8} q4,0 4,4 v${Math.max(h - 4, 0)} z" fill="var(--primary)"/>
        ${data.length <= 8 ? `<text class="val" x="${x + bw / 2}" y="${H - B - h - 6}" text-anchor="middle">${esc(fmt(v))}</text>` : ""}
        <text x="${x + bw / 2}" y="${H - 8}" text-anchor="middle">${esc(l)}</text></g>`; }).join("")}</svg>`;
  bindTips(el);
}
function lineChart(el, pts, { max = 100 } = {}) {               // pts: [[label, value]]
  if (pts.length < 2) { el.innerHTML = '<div class="muted">Needs at least two scored calls.</div>'; return; }
  const W = 560, H = 220, L = 30, B = 20, T = 14, step = (W - L - 10) / (pts.length - 1);
  const xy = pts.map(([, v], i) => [L + i * step, H - B - (H - B - T) * v / max]);
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><g class="grid">${[0, 50, 100].map(t => { const y = H - B - (H - B - T) * t / max;
      return `<line x1="${L}" x2="${W}" y1="${y}" y2="${y}"/><text x="${L - 6}" y="${y + 4}" text-anchor="end">${t}</text>`; }).join("")}</g>
    <polyline points="${xy.map(p => p.join(",")).join(" ")}" fill="none" stroke="var(--primary)" stroke-width="2" stroke-linejoin="round"/>
    ${xy.map(([x, y], i) => `<g data-tip="${esc(pts[i][0])}: ${pts[i][1]}"><rect x="${x - step / 2}" y="0" width="${step}" height="${H}" fill="transparent"/>
      <circle cx="${x}" cy="${y}" r="4" fill="var(--primary)" stroke="var(--card)" stroke-width="2"/></g>`).join("")}</svg>`;
  bindTips(el);
}

// ================================================================= analytics
async function loadAnalytics() {
  const a = await fetch("/api/analytics").then(r => r.json());
  const k = [["Total calls", a.total_calls, "recorded and scored"], ["Lead qualification", pct(a.qualification_rate), "product + quantity + city captured"],
             ["Avg QA score", a.avg_score ?? "–", "LLM judge, evidence-backed"], ["Audit verified", pct(a.audit_verified_rate), `${a.audited_calls} calls with a quantity`],
             ["Median latency", a.latency_p50_ms ? a.latency_p50_ms + " ms" : "–", "caller stops → agent speaks"], ["Handoffs", a.handoffs, "to WhatsApp or a human"]];
  $("kpis").innerHTML = k.map(([l, v, s]) => `<div class="card kpi"><div class="label">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");
  barChart($("chartDays"), Object.entries(a.calls_per_day).map(([d, n]) => [new Date(d).toLocaleDateString("en-IN", { day: "numeric", month: "short" }), n]));
  lineChart($("chartScores"), a.score_trend.map(s => [s.call_id.slice(9, 15).replace(/(..)(..)(..)/, "$1:$2"), s.score]));
  barChart($("chartModes"), Object.entries(a.by_mode));
  const ex = a.experiments || [];
  $("abCard").innerHTML = `<h3>Live A/B test</h3>` + (ex.length ? `<table class="tbl" style="width:100%;font-size:14px">
    <thead><tr><th style="text-align:left">Experiment</th><th>Arm</th><th style="text-align:left">Setting</th><th>Calls</th><th>Mean score</th><th>Meeting / qualified</th><th>Median latency</th></tr></thead><tbody>
    ${ex.map(e => `<tr><td>${esc(e.name)}</td><td style="text-align:center">${e.arm}</td><td><code>${esc(e.setting)}=${esc(e.value)}</code></td><td style="text-align:center">${e.calls}${e.enough_data ? "" : ' <span class="chip warn" title="Under 30 calls per arm: the difference is mostly noise">few</span>'}</td>
      <td style="text-align:center">${e.mean_score ?? "–"}</td><td style="text-align:center">${pct(e.success_rate)}</td><td style="text-align:center">${e.latency_p50_ms ? e.latency_p50_ms + " ms" : "–"}</td></tr>`).join("")}</tbody></table>`
    : `<p class="muted" style="margin:0">No experiment running. Set <code>AB_EXPERIMENT=name:setting=A|B</code> (for example <code>barge:soft_pause_min_speech_ms=300|450</code>) and restart: each call is assigned A or B at random and compared here.</p>`);
}

// ================================================================= quality
const TRAITS = { hindi_numbers: "Says numbers in Hindi words", no_unit_first: "Gives a number without a unit",
  confusable_product: "Similar-sounding product", product_pivot: "Switches product mid-call", vague_brief: "Vague requirement",
  busy_caller: "Busy, impatient buyer", corrects_agent: "Corrects the agent", wants_human: "Demands a human", self_correction: "Corrects themselves" };
const PERSONA_NAMES = { ramesh_busy: "Ramesh · busy", gurpreet_price: "Gurpreet · price", sunil_angry: "Sunil · angry",
                        meena_confused: "Meena · confused", neha_curious: "Neha · curious" };
function trainerValHTML(t) {
  if (!t) return '<h3>Role-play trainer validation</h3><div class="muted">Run <code>python -m gym.trainer_sim --reps 2</code> to validate the personas and the evaluator.</div>';
  const by = (lv) => t.rows.filter(r => r.level === lv);
  const meet = (rs) => `${rs.filter(r => r.outcome === "meeting_booked").length}/${rs.length}`;
  const mean = (rs) => { const s = rs.map(r => r.overall).filter(x => x != null); return s.length ? Math.round(s.reduce((a, b) => a + b, 0) / s.length) : "–"; };
  const ex = by("expert"), wk = by("weak");
  const cell = (rs) => rs.map(r => `<span class="chip ${r.outcome === "meeting_booked" ? "good" : r.outcome === "hung_up" ? "bad" : "warn"}" title="${esc(r.outcome)}">${r.overall ?? "–"}</span>`).join(" ");
  const rows = Object.keys(PERSONA_NAMES).map(p => `<tr><td>${PERSONA_NAMES[p]}</td><td>${cell(ex.filter(r => r.persona === p))}</td><td>${cell(wk.filter(r => r.persona === p))}</td></tr>`).join("");
  return `<h3>Role-play trainer validation <span class="muted" style="text-transform:none;letter-spacing:0;font-weight:500">· simulated trainees vs the production personas and evaluator</span></h3>
    <div class="tiles" style="margin:8px 0 14px"><div class="tile"><span>Expert: meetings booked</span><b>${meet(ex)}</b></div><div class="tile"><span>Weak: meetings booked</span><b>${meet(wk)}</b></div>
    <div class="tile"><span>Expert: mean score</span><b>${mean(ex)}</b></div><div class="tile"><span>Weak: mean score</span><b>${mean(wk)}</b></div></div>
    <table class="tbl" style="width:100%;font-size:14px"><thead><tr><th style="text-align:left">Persona</th><th style="text-align:left">Expert trainee (score per call)</th><th style="text-align:left">Weak trainee</th></tr></thead><tbody>${rows}</tbody></table>
    <p class="muted" style="font-size:12px;margin:10px 0 0">Green = meeting booked, amber = brushed off / follow-up, red = hung up. A fair trainer lets good technique win and refuses weak calls.</p>`;
}
async function loadQuality() {
  const q = await fetch("/api/quality").then(r => r.json());
  $("trainerVal").innerHTML = trainerValHTML(q.trainer_sim);
  const ev = q.gym_runs.filter(r => r.kind === "eval");
  const cur = ev[ev.length - 1];                         // the current production configuration
  if (!cur) { $("qKpis").innerHTML = '<div class="muted">No evaluation run yet.</div>'; return; }
  $("qSub").textContent = "How the role-play trainer and the AI agent are tested: simulated callers through the same code path as live calls.";
  $("buyerSub").textContent = `Latest evaluation: ${cur.n} simulated buyers with known requirements.`;
  const k = [["Lead fully qualified", pct(cur.qualification), "product, quantity, city and timeline all correct"],
             ["Quantity accuracy", pct(cur.quantity), "captured quantity matches what the buyer wanted"],
             ["Misheard quantities caught", pct(cur.asr_recovery), "speech-recognition errors fixed by read-back"],
             ["Correct escalation", pct(cur.handoff), "human / WhatsApp handoff when needed"],
             ["QA score", cur.judge ?? "–", "evidence-backed call review"]];
  $("qKpis").innerHTML = k.map(([l, v, s]) => `<div class="card kpi"><div class="label">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");
  const traits = Object.entries(cur.by_trait || {}).sort((a, b) => b[1] - a[1]);
  hbarChart($("chartTraits"), traits.map(([t, v]) => [TRAITS[t] || t, Math.round(v * 100)]));
}
function hbarChart(el, data) {                                 // horizontal bars, values in %
  if (!data.length) { el.innerHTML = '<div class="muted">No data yet.</div>'; return; }
  el.innerHTML = data.map(([l, v]) => `<div class="lat" style="grid-template-columns:230px 1fr 48px" data-tip="${esc(l)}: ${v}% qualified">
      <span style="font-size:14px">${esc(l)}</span><div class="track" style="height:10px"><div class="bar" style="height:10px;width:${v}%"></div></div><span>${v}%</span></div>`).join("");
  bindTips(el);
}

// ================================================================= control tower
async function loadControl() {
  const c = await fetch("/api/control").then(r => r.json());
  const chip = (s) => `<span class="chip ${s === "ok" ? "good" : s === "on-device" ? "violet" : "warn"}">${esc(s)}</span>`;
  const roles = Object.entries(c.providers).map(([k, v]) => `<div class="field"><span class="k">${k}</span><span class="v" style="font-size:13px">${esc(String(v).replace(/,/g, " → "))}</span><span></span></div>`).join("");
  const st = Object.entries(c.provider_status || {}).map(([k, v]) => `<div class="field"><span class="k" style="grid-column:span 2">${esc(k)}</span><span>${chip(v)}</span></div>`).join("");
  $("ctProviders").innerHTML = `${roles}<div class="label" style="margin:14px 0 4px">Health at boot</div>${st || '<div class="muted">No probe results.</div>'}`;
  const cm = c.compliance;
  $("ctCompliance").innerHTML = `<div class="field"><span class="k">Calling window</span><span class="v">${esc(cm.calling_window)}</span><span>${cm.inside_window_now ? '<span class="chip good">open now</span>' : '<span class="chip warn">closed now</span>'}</span></div>
    <div class="field"><span class="k">PII redaction</span><span class="v">Phone, email, PAN, GSTIN, Aadhaar masked before storage</span><span><span class="chip good">on</span></span></div>
    <div class="field"><span class="k">Recording</span><span class="v">${esc(cm.recording)}</span><span></span></div>
    <div class="field"><span class="k">Human handoff</span><span class="v">${esc(cm.human_handoff)}</span><span></span></div>
    <div class="field"><span class="k">Second-model audit</span><span class="v">Every call with a quantity</span><span><span class="chip good">on</span></span></div>
    <div class="field"><span class="k">ASR test set</span><span class="v"><a href="/record">Record real-voice test lines →</a></span><span></span></div>`;
  const t = c.turn_taking;
  $("ctTurn").innerHTML = `<div class="kv"><span class="k">Endpoint silence</span><span>${t.endpoint_ms} ms (complete phrase) · ${t.endpoint_incomplete_ms} ms after "aur…", "500…"</span>
    <span class="k">Barge-in</span><span>pause after ${t.soft_pause_ms} ms of the caller's voice; stop on 1-2 confirmed words (one stop-word like "ruko" is enough); resume after ${t.resume_after_s} s if no words; near-field gated, echo-filtered</span>
    <span class="k">VAD threshold</span><span>${t.vad_threshold} (Silero v5, 32 ms frames)</span></div>`;
}

route();
