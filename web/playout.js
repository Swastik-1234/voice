// Playout scheduling for the agent's voice: pure logic (no Web Audio), so it runs in the browser and in Node tests.
//
//  * generations: every interruption starts a new audio generation on the server; after a "clear" the client
//    drops any audio still tagged with an older one (it can be in flight on the socket)
//  * jitter buffer: a segment starts `preroll` seconds after its first chunk arrives. The preroll adapts: a gap
//    mid-segment (an underrun: the network delivered late) grows it to cover that lateness at once; every reply that
//    played without an underrun takes CLEAN_DECAY of the extra off again (and so does a long healthy stretch inside one
//    reply). Clean links get ~30 ms, a mobile tunnel gets what it needs. Replies are 1-3 chunks, so the old
//    "50 healthy chunks in one reply" rule never fired: one underrun added ~200 ms to every later turn (call 164447).
//  * playout truth: how much of each segment has actually been played, which the server needs to keep exactly
//    what the caller heard when they interrupt, and to measure latency at the caller's ear.
(function (root) {
  class Playout {
    constructor({ minPreroll = 0.03, maxPreroll = 0.25, startPreroll = 0.05 } = {}) {
      this.minPreroll = minPreroll; this.maxPreroll = maxPreroll; this.preroll = startPreroll;
      this.gen = 0; this.minGen = 0; this.seg = null;
      this.playhead = 0;             // context time at which the queued audio ends
      this.segs = new Map();         // seg -> { start, end, gen }
      this.underruns = 0; this.healthy = 0;
      this.segClean = null;          // the current segment so far: played without an underrun?
      this.cleanRun = 0; this.recent = [];   // clean replies in a row; the last 10 replies (clean or not)
    }
    onSeg(gen, seg) { this.gen = gen; this.seg = seg; }
    accepts() { return this.gen >= this.minGen; }
    // returns the segment that was cut and how much of it had been heard
    onClear(gen, now) {
      this.minGen = gen;
      const cut = this.current(now);
      const out = cut != null ? { seg: cut, played: this.played(cut, now) } : null;
      for (const [k, s] of this.segs) if (s.end > now) s.end = Math.max(s.start, now);   // truncated
      this.playhead = 0;
      return out;
    }
    // schedule one chunk of `dur` seconds that arrived at context time `now`; returns its start time, or null to drop
    schedule(dur, now) {
      if (!this.accepts() || this.seg == null) return null;
      let s = this.segs.get(this.seg);
      let start;
      if (!s) {                                            // first chunk of a segment
        if (this.segClean != null) {
          this.recent.push(this.segClean); if (this.recent.length > 10) this.recent.shift();
          this.cleanRun = this.segClean ? this.cleanRun + 1 : 0;
          // shrink after a run of clean replies, longer the more replies underran lately: one spike recovers in two
          // clean replies, a link that keeps underrunning keeps its buffer
          const dirty = this.recent.filter(c => !c).length;
          if (this.segClean && this.cleanRun >= Playout.CLEAN_SEGS + dirty)
            this.preroll = this.minPreroll + (this.preroll - this.minPreroll) * (1 - Playout.CLEAN_DECAY);
        }
        this.segClean = true;
        start = Math.max(this.playhead, now + this.preroll);
        s = { start, end: start, gen: this.gen, audibleIn: start - now };
        this.segs.set(this.seg, s);
        if (this.segs.size > 64) this.segs.delete(this.segs.keys().next().value);
      } else if (this.playhead < now) {                    // underrun: the next chunk came after the audio ran out
        this.underruns++;
        const late = now - this.playhead;                 // how late the network was: learn it in one step
        this.preroll = Math.min(this.maxPreroll, Math.max(this.preroll + 0.02, late + 0.02));
        this.healthy = 0; this.segClean = false;
        start = now + this.preroll;
      } else {
        start = this.playhead;
        if (this.playhead - now > 0.15 && ++this.healthy > 50) {   // ~5 s of comfortable buffer: shrink a little
          this.preroll = Math.max(this.minPreroll, this.preroll - 0.005);
          this.healthy = 0;
        }
      }
      this.playhead = start + dur;
      s.end = this.playhead;
      return start;
    }
    played(seg, now) {
      const s = this.segs.get(seg);
      return s ? Math.max(0, Math.min(now, s.end) - s.start) : 0;
    }
    current(now) {
      let cur = null;
      for (const [k, s] of this.segs) if (s.start <= now && now < s.end) cur = k;
      if (cur == null) for (const [k, s] of this.segs) if (s.start > now) { cur = k; break; }   // queued, not yet audible
      return cur;
    }
    state(seg, now) {
      const s = this.segs.get(seg);
      if (!s) return "unknown";
      return now < s.start ? "queued" : now < s.end ? "playing" : "done";
    }
  }
  Playout.CLEAN_SEGS = 2;             // clean replies in a row before it shrinks, + one per reply that underran among the last 10
  Playout.CLEAN_DECAY = 0.6;          // each such reply takes 60% of the extra off: after one spike 219 -> 105 -> 60 -> 42 -> 35 ms
  if (typeof module !== "undefined" && module.exports) module.exports = { Playout };
  else root.Playout = Playout;
})(typeof window !== "undefined" ? window : globalThis);
