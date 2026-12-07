// Playout scheduling for the agent's voice: pure logic (no Web Audio), so it runs in the browser and in Node tests.
//
//  * generations: every interruption starts a new audio generation on the server; after a "clear" the client
//    drops any audio still tagged with an older one (it can be in flight on the socket)
//  * jitter buffer: a segment starts `preroll` seconds after its first chunk arrives. The preroll adapts: a gap
//    mid-segment (an underrun: the network delivered late) grows it to cover that lateness at once; a long healthy stretch shrinks it
//    back towards the minimum. Clean links get ~30 ms, a mobile tunnel gets what it needs.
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
        start = Math.max(this.playhead, now + this.preroll);
        s = { start, end: start, gen: this.gen, audibleIn: start - now };
        this.segs.set(this.seg, s);
        if (this.segs.size > 64) this.segs.delete(this.segs.keys().next().value);
      } else if (this.playhead < now) {                    // underrun: the next chunk came after the audio ran out
        this.underruns++;
        const late = now - this.playhead;                 // how late the network was: learn it in one step
        this.preroll = Math.min(this.maxPreroll, Math.max(this.preroll + 0.02, late + 0.02));
        this.healthy = 0;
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
  if (typeof module !== "undefined" && module.exports) module.exports = { Playout };
  else root.Playout = Playout;
})(typeof window !== "undefined" ? window : globalThis);
