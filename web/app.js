// Browser side of the call: mic -> 16 kHz PCM16 over WebSocket, agent PCM16 24 kHz -> speakers.
// Echo cancellation / noise suppression come from the browser's WebRTC audio stack (getUserMedia constraints).

const $ = (id) => document.getElementById(id);
let mode = "trainer", modes = {}, ws = null, micCtx = null, micStream = null, playCtx = null;
let playHead = 0, sources = [], callStart = 0, timerId = null, latencies = [];

// ---------------------------------------------------------------- setup
fetch("/api/modes").then(r => r.json()).then(d => {
  modes = d.modes;
  $("providers").textContent = `STT ${d.providers.stt} · LLM ${d.providers.llm} · TTS ${d.providers.tts}`;
  fillScenarios();
});
document.querySelectorAll("#modes button").forEach(b => b.onclick = () => {
  if (ws) return;
  document.querySelectorAll("#modes button").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); mode = b.dataset.mode; fillScenarios();
});
function fillScenarios() {
  $("scenario").innerHTML = (modes[mode] || []).map(s => `<option value="${s.id}">${s.label}</option>`).join("");
}
$("callBtn").onclick = () => ws ? endCall() : startCall();

// ---------------------------------------------------------------- past calls
async function loadPast() {
  const calls = await fetch("/api/calls").then(r => r.json());
  $("past").innerHTML = `<option value="">Past calls (${calls.length})…</option>` +
    calls.map(c => `<option value="${c.call_id}">${c.call_id} · ${c.title} · ${Math.round(c.duration_s)}s</option>`).join("");
}
$("past").onchange = async (e) => {
  if (!e.target.value) return;
  const d = await fetch(`/api/calls/${e.target.value}`).then(r => r.json());
  resetUI();
  d.call.transcript.forEach(t => addMsg(t.role, t.text, t.role === "user" ? "caller" : (t.interrupted ? "AI · interrupted" : "AI"), t.interrupted));
  renderSlots(d.call.slots);
  if (d.scorecard) { renderScorecard(d.scorecard); if (d.scorecard.audit) renderAudit(d.scorecard.audit); }
};
loadPast();

// ---------------------------------------------------------------- mic capture (AudioWorklet)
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
  const src = micCtx.createMediaStreamSource(micStream);
  const node = new AudioWorkletNode(micCtx, "mic");
  node.port.onmessage = (e) => { if (ws && ws.readyState === 1) ws.send(e.data); };
  src.connect(node);
}

// ---------------------------------------------------------------- playback (interruptible)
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
}

// ---------------------------------------------------------------- call lifecycle
async function startCall() {
  resetUI();
  playCtx = new AudioContext();
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = async () => {
    ws.send(JSON.stringify({ type: "start", mode, scenario: $("scenario").value }));
    await startMic();
  };
  ws.onmessage = (e) => typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : playPcm(e.data);
  ws.onclose = () => { stopLocal(); };
  $("callBtn").textContent = "End call"; $("callBtn").classList.add("end");
  callStart = Date.now(); timerId = setInterval(tick, 500);
}
function endCall() {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: "end" }));
  stopMic(); clearPlayback();
  $("status").textContent = "analysing call…"; setOrb("thinking");
  $("callBtn").disabled = true;
}
function stopMic() {
  if (micStream) micStream.getTracks().forEach(t => t.stop());
  if (micCtx) micCtx.close(); micStream = micCtx = null;
}
function stopLocal() {
  stopMic(); clearInterval(timerId); ws = null;
  $("callBtn").textContent = "Start call"; $("callBtn").classList.remove("end"); $("callBtn").disabled = false;
  setOrb("idle"); if ($("status").textContent.startsWith("analysing")) $("status").textContent = "call ended";
}
function tick() {
  const s = Math.floor((Date.now() - callStart) / 1000);
  $("timer").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

// ---------------------------------------------------------------- server events
function onEvent(m) {
  switch (m.type) {
    case "ready": $("title").textContent = m.title; renderSlots(m.slots); break;
    case "state": setOrb(m.state); $("status").textContent = m.state; break;
    case "user_partial": $("partial").textContent = m.text; break;
    case "user_final": $("partial").textContent = ""; addMsg("user", m.text, `you · asr ${m.confidence}`); break;
    case "agent_text": if (m.text) addMsg("assistant", m.text, m.interrupted ? "AI · interrupted" : "AI", m.interrupted); break;
    case "clear": clearPlayback(); break;
    case "user_retract": {   // turn was committed too early and merged back: remove its bubble
      const u = [...document.querySelectorAll("#transcript .msg.user")].pop(); if (u) u.remove(); break; }
    case "slots": renderSlots(m.slots); if (m.sentiment) $("sentiment").textContent = m.sentiment; break;
    case "metrics": addLatency(m); break;
    case "event": addEvent(m); break;
    case "agent_hangup": setTimeout(endCall, 400); break;
    case "scorecard": renderScorecard(m); $("status").textContent = "auditing lead…"; break;
    case "audit": renderAudit(m); ws && ws.close(); loadPast(); break;
  }
}
function setOrb(s) { $("orb").className = "orb " + s; }
function addMsg(role, text, who, interrupted) {
  const d = document.createElement("div");
  d.className = `msg ${role}${interrupted ? " interrupted" : ""}`;
  d.innerHTML = `<span class="who">${who}</span>${esc(text)}`;
  $("transcript").appendChild(d); $("transcript").scrollTop = 1e9;
}
function addEvent(e) {
  const li = document.createElement("li");
  li.textContent = `${e.t.toFixed(1)}s · ${e.kind.replace(/_/g, " ")}${e.detail ? " · " + e.detail : ""}`;
  $("events").prepend(li);
}
function renderSlots(s) {
  if (!s) return;
  if ("interest" in s) {
    $("meters").innerHTML = ["interest", "patience"].map(k =>
      `<div class="meter"><label><span>${k}</span><span>${s[k]}</span></label><div class="bar"><div class="fill" style="width:${s[k]}%"></div></div></div>`).join("");
  }
  $("slots").textContent = JSON.stringify(s, null, 2);
}
function addLatency(m) {
  if (!m.overlap) latencies.push(m.voice_to_voice_ms);
  const max = Math.max(1500, m.voice_to_voice_ms);
  const rows = [["endpoint", m.endpoint_ms], ["llm ttft", m.llm_ttft_ms], ["tts ttfb", m.tts_ttfb_ms], ["voice→voice", m.voice_to_voice_ms]];
  $("latency").innerHTML = `<div class="muted">turn ${m.turn}</div>` + rows.map(([k, v]) =>
    `<div class="lat"><span>${k}</span><div class="bar" style="width:${Math.min(100, (v / max) * 100)}%"></div><span>${v} ms</span></div>`).join("");
  const sorted = [...latencies].sort((a, b) => a - b);
  $("latSummary").textContent = `p50 ${sorted[Math.floor(sorted.length / 2)]} ms · ${latencies.length} turns`;
}
function resetUI() {
  $("transcript").innerHTML = ""; $("events").innerHTML = ""; $("latency").innerHTML = ""; $("meters").innerHTML = "";
  $("slots").textContent = "{}"; $("sentiment").textContent = ""; $("latSummary").textContent = "";
  $("scorecard").classList.add("hidden"); latencies = [];
}

// ---------------------------------------------------------------- scorecard
function renderScorecard(c) {
  const j = c.judge || {}, sp = c.speech || {};
  const stars = (n) => "★".repeat(n) + "☆".repeat(5 - n);
  const crit = Object.entries(j.scores || {}).map(([k, v]) => `
    <div class="crit"><div class="head"><span>${k.replace(/_/g, " ")}</span><span class="stars">${stars(v.score || 0)}</span></div>
    <q>${esc(v.evidence || "")}</q><div>${esc(v.comment || "")}</div></div>`).join("");
  const pct = (x) => x != null ? Math.round(x * 100) + "%" : "–";
  let tiles;
  if (c.mode === "trainer") {            // the HUMAN is being coached
    tiles = [
      ["Your talk ratio", pct(sp.human_talk_ratio)], ["Pace", sp.human_wpm ? sp.human_wpm + " wpm" : "–"],
      ["Questions asked", sp.human_questions], ["Filler words", sp.filler_count],
      ["Longest monologue", sp.longest_monologue_s + " s"], ["You interrupted", sp.barge_ins],
    ];
  } else {                               // the AI agent is being audited
    const s = c.slots || {};
    const fields = c.mode === "buyer_qualification" ? ["product", "quantity", "city", "timeline", "purpose"]
                                                     : ["products", "pain_points", "recommended_package", "next_step"];
    const got = fields.filter(f => s[f] && !(Array.isArray(s[f]) && !s[f].length)).length;
    tiles = [
      ["Lead fields captured", `${got}/${fields.length}`],
      ...(c.mode === "buyer_qualification" ? [["Quantity read back", s.confirmed_quantity ? "✅ yes" : "❌ no"]] : []),
      ["Agent talk share", sp.human_talk_ratio != null ? pct(1 - sp.human_talk_ratio) : "–"],
      ["Agent latency p50", sp.agent_latency_p50_ms ? sp.agent_latency_p50_ms + " ms" : "–"],
      ["Agent latency p95", sp.agent_latency_p95_ms ? sp.agent_latency_p95_ms + " ms" : "–"],
      ["Caller interrupted agent", sp.barge_ins], ["Turns", sp.turns],
    ];
  }
  tiles = tiles.map(([k, v]) => `<div class="tile"><span class="muted">${k}</span><b>${v ?? "–"}</b></div>`).join("");
  const imp = (j.improvements || []).map(i => `<li><b>${esc(i.at || "")}</b> instead of “${esc(i.instead_of || "")}” → try “${esc(i.try || "")}”</li>`).join("");
  const hr = c.hidden_reveal ? `<h3>What ${esc(c.hidden_reveal.persona)} was hiding</h3><div class="reveal">
      <div><b>Budget:</b> ₹${(c.hidden_reveal.true_budget_inr || 0).toLocaleString("en-IN")} ${c.hidden_reveal.uncovered.budget_uncovered ? "✅ uncovered" : "❌ missed"}</div>
      <div><b>Hidden objection:</b> ${esc(c.hidden_reveal.hidden_objection)} ${c.hidden_reveal.uncovered.hidden_objection_uncovered ? "✅" : "❌"}</div>
      <div><b>Real need:</b> ${esc(c.hidden_reveal.real_need)} ${c.hidden_reveal.uncovered.real_need_uncovered ? "✅" : "❌"}</div>
      <div><b>Would buy if:</b> ${esc(c.hidden_reveal.buys_if)}</div></div>` : "";
  $("scorecard").innerHTML = `
    <h3>Scorecard · ${esc(c.mode)} · ${esc(c.call_id)}</h3>
    ${j.error ? `<p>Judge error: ${esc(j.error)}</p>` : ""}
    <div style="display:flex;gap:20px;align-items:center;flex-wrap:wrap"><div class="big">${j.overall ?? "–"}<small class="muted">/100</small></div>
      <div><div><b>Outcome:</b> ${esc(j.outcome || "–")}</div><div class="muted">${esc(j.summary || "")}</div></div></div>
    <div class="tiles">${tiles}</div>${hr}
    <h3 style="margin-top:14px">Rubric</h3>${crit}
    ${imp ? `<h3 style="margin-top:14px">Say this instead</h3><ul>${imp}</ul>` : ""}`;
  $("scorecard").classList.remove("hidden");
  $("scorecard").scrollIntoView({ behavior: "smooth" });
  $("status").textContent = "call ended";
}
function renderAudit(a) {
  const badge = { verified: "✅ verified", needs_review: "⚠️ needs review", no_quantity_to_verify: "– nothing to verify" }[a.verdict] || a.verdict;
  const lq = a.lead_quantity && a.lead_quantity.value != null ? `${a.lead_quantity.value} ${a.lead_quantity.unit || ""}` : "–";
  const flags = (a.flags || []).map(f => f.kind === "lead_quantity_unverified"
      ? `<li>Lead quantity <b>${esc(lq)}</b> not heard by the auditor (heard: ${esc((f.audit_heard || []).join(", ") || "none")})</li>`
      : `<li>[${f.t}s] live heard “${esc(f.live)}” but auditor heard “${esc(f.audit)}”</li>`).join("");
  const html = `<h3 style="margin-top:16px">Post-call audit · ${esc(a.auditor)}</h3>
    <div class="reveal"><div><b>${badge}</b> · lead quantity ${esc(lq)}</div>
    ${flags ? `<ul>${flags}</ul>` : `<div class="muted">The independent re-transcription agrees with what the agent captured.</div>`}</div>`;
  $("scorecard").insertAdjacentHTML("beforeend", html);
  $("scorecard").classList.remove("hidden");
  $("status").textContent = "call ended";
}
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
