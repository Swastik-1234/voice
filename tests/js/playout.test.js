// node tests/js/playout.test.js  (run by tests/test_js.py)
const assert = require("assert");
const { Playout } = require("../../web/playout.js");

function rng(seed) { let s = seed; return () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648); }

// a TTS stream near real time (100 ms of audio every 100 ms: the hardest case, nothing builds up on its own),
// sent over a link with up to `jitter` s of random delay per chunk; a socket delivers in order
function simulate({ jitter, chunks = 300, seed = 1, fixed = null }) {
  const p = new Playout(fixed != null ? { minPreroll: fixed, maxPreroll: fixed, startPreroll: fixed } : {}), r = rng(seed);
  p.onSeg(1, 1);
  let last = 0, gaps = 0, prevEnd = null, gapsLate = 0;
  for (let i = 0; i < chunks; i++) {
    const t = Math.max(last, 0.2 + i * 0.1 + r() * jitter);
    last = t;
    const start = p.schedule(0.1, t);
    if (prevEnd != null && start > prevEnd + 1e-9) { gaps++; if (i > chunks / 2) gapsLate++; }
    prevEnd = start + 0.1;
  }
  return { p, gaps, gapsLate };
}

// 1. clean link: no audible gap, a small preroll
let { p, gaps } = simulate({ jitter: 0.005 });
assert.strictEqual(gaps, 0, "gaps on a clean link");
assert.ok(p.preroll <= 0.06, `preroll ${p.preroll}`);

// 2. a bad mobile link (up to 250 ms of jitter): count audible gaps over many replies (each reply restarts the
// buffer). The old fixed 20 ms start stutters at the start of every reply; the adaptive one learns the link once.
function replies(fixed) {
  const p = new Playout(fixed != null ? { minPreroll: fixed, maxPreroll: fixed, startPreroll: fixed } : {});
  const r = rng(5);
  let gaps = 0, base = 0;
  for (let k = 0; k < 20; k++) {                         // 20 replies of 3 s each
    p.onSeg(1, 100 + k);
    let last = 0, prevEnd = null;
    for (let i = 0; i < 30; i++) {
      const t = Math.max(last, base + i * 0.1 + r() * 0.25);
      last = t;
      const start = p.schedule(0.1, t);
      if (prevEnd != null && start > prevEnd + 1e-9) gaps++;
      prevEnd = start + 0.1;
    }
    base = prevEnd + 1.0;
  }
  return { gaps, preroll: p.preroll };
}
const old = replies(0.02), neu = replies(null);
console.log(`jitter 250 ms, 20 replies: fixed 20 ms buffer -> ${old.gaps} audible gaps; adaptive -> ${neu.gaps} (buffer settled at ${(neu.preroll * 1000).toFixed(0)} ms)`);
assert.ok(old.gaps >= 20, `expected the fixed buffer to stutter, got ${old.gaps}`);
assert.ok(neu.gaps <= old.gaps / 3, `adaptive buffer: ${neu.gaps} gaps vs ${old.gaps}`);
assert.ok(neu.preroll <= 0.25);

// 3. clear: audio of the cut generation is refused until a new segment of a newer generation
const q = new Playout();
q.onSeg(1, 10);
q.schedule(0.1, 0.0); q.schedule(0.1, 0.01); q.schedule(0.1, 0.02);
const cut = q.onClear(2, 0.12);
assert.strictEqual(cut.seg, 10);
assert.ok(Math.abs(cut.played - (0.12 - 0.05)) < 1e-9, `played ${cut.played}`);   // heard from its start to the clear
assert.strictEqual(q.schedule(0.1, 0.13), null, "late chunk of the cleared generation must be dropped");
q.onSeg(2, 11);
assert.ok(q.schedule(0.1, 0.2) !== null, "the new reply plays");
assert.ok(q.played(10, 5) < 0.08, "a cleared segment never counts as played after the clear");

// 4. what the server is told: played time of the current segment, and how far ahead its start was scheduled
const w = new Playout({ startPreroll: 0.05 });
w.onSeg(1, 20);
const st = w.schedule(0.5, 1.0);
assert.ok(Math.abs(w.segs.get(20).audibleIn - 0.05) < 1e-9);
assert.strictEqual(w.state(20, 1.02), "queued");
assert.strictEqual(w.state(20, 1.2), "playing");
assert.ok(Math.abs(w.played(20, 1.3) - 0.25) < 1e-9);
assert.strictEqual(w.state(20, 2), "done");
// 5. one underrun spike, then clean short replies (1-3 chunks each, as the TTS sends them): the buffer must come back
// down. It latched at ~250 ms for the rest of call 20261207-164447 (line time 46-55 ms, then 221-254 ms per turn).
const L = new Playout();
const buf = [];
let base = 0;
for (let k = 0; k < 12; k++) {
  L.onSeg(1, 200 + k);
  const a = L.schedule(1.5, base);
  buf.push(Math.round((a - base) * 1000));
  L.schedule(1.5, k === 2 ? base + 1.5 + 0.23 : base + 0.2);       // reply 3: its 2nd chunk came 230 ms late
  base += 10;
}
console.log(`one spike then clean replies, buffer per reply (ms): ${buf.join(", ")}`);
assert.ok(buf[3] >= 200, "the spike is learned at once");
assert.ok(Math.min(...buf.slice(3, 9)) <= 60, `buffer still ${buf.slice(3, 9)} ms five replies after the spike`);
assert.ok(buf[11] <= 40, `buffer settled at ${buf[11]} ms`);
console.log("playout.js: all tests passed");
