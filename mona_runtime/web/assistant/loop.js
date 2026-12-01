/* The provider receives only completed dialogue and explicitly confirmed text. */
(function (root) {
  "use strict";
  class Conversation {
    constructor({ask, stopAudio, say, changed = () => {}, timeout = 12000}) {
      Object.assign(this, {ask, stopAudio, say, changed, timeout});
      this.state = "idle";
      this.turns = [];
      this.epoch = 0;
      this.session = null;
      this.phrase = -1;
      this.requestId = null;
      this.replyMs = null;
      this.text = this.answer = this.notice = "";
    }
    emit() { this.changed(this); }
    interrupt() {
      ++this.epoch;
      clearTimeout(this.timer);
      this.pending?.abort();
      this.pending = null;
      this.stopAudio();
    }
    arm(session, phrase) {
      if (typeof session !== "string" || !session || !Number.isSafeInteger(phrase) ||
          phrase < 0 || (this.session !== null && (this.session !== session || phrase <= this.phrase))) return false;
      this.interrupt();
      Object.assign(this, {session, phrase, revision: 0, state: "capture", text: "", answer: "", notice: "", requestId:null, replyMs:null});
      this.emit();
      return true;
    }
    receive(e) {
      if (this.state !== "capture" || !e || e.schema !== 1 || e.session !== this.session ||
          e.phrase_id !== this.phrase || !Number.isSafeInteger(e.revision) || e.revision <= this.revision ||
          !["partial", "final"].includes(e.type) || typeof e.text !== "string") return false;
      this.revision = e.revision;
      this.text = e.text.trim();
      if (e.type === "final") this.state = this.text && this.text.length <= 1200 &&
        e.speakable === true && e.abstained === false ? "review" : "rejected";
      this.emit();
      return true;
    }
    cancel() {
      this.interrupt();
      Object.assign(this, {state: "idle", text: "", answer: "", notice: "", requestId:null, replyMs:null});
      this.emit();
    }
    clear() { this.turns = []; this.cancel(); }
    async confirm(play = false) {
      if (this.state !== "review") return false;
      const epoch = this.epoch, question = this.text;
      const abort = new AbortController();
      const started = performance.now();
      this.requestId = [this.session, this.phrase, this.revision, epoch].join("/");
      this.pending = abort;
      this.state = "waiting";
      this.emit();
      this.timer = setTimeout(() => {
        if (this.epoch !== epoch) return;
        this.interrupt();
        this.state = "error";
        this.notice = "Reply timed out. Start a new turn.";
        this.emit();
      }, this.timeout);
      try {
        // A provider may ignore cancellation. Bound the caller as well as the UI.
        const interrupted = new Promise((_, reject) => abort.signal.addEventListener(
          "abort", () => reject(Error("Interrupted")), {once:true}));
        const reply = await Promise.race([interrupted,
          this.ask({question, history: this.turns.map(t => ({...t})), signal: abort.signal})]);
        if (epoch !== this.epoch) return false;
        if (typeof reply !== "string" || !reply.trim() || reply.trim().length > 2400) throw Error("Invalid reply length");
        this.replyMs = Math.round(performance.now() - started);
        this.answer = reply.trim();
        this.turns = [...this.turns, {question, answer: this.answer}].slice(-6);
        this.state = "answered";
        if (play) {
          try { this.notice = this.say(this.answer) || ""; }
          catch { this.notice = "Playback unavailable. Read the text answer."; }
        }
      } catch {
        if (epoch !== this.epoch) return false;
        this.state = "error";
        this.notice = "Reply unavailable. No audio was queued.";
      } finally {
        if (epoch === this.epoch) { clearTimeout(this.timer); this.pending = null; this.emit(); }
      }
      return this.state === "answered";
    }
  }
  function demoReply({question, history, signal}) {
    let reply = "This is a scripted offline assistant. Ask about opportunity cost, then ask for an example.";
    if (/opportunity cost/i.test(question)) reply = "Opportunity cost is the value of the best alternative you give up when you choose.";
    else if (/example/i.test(question) && /opportunity cost/i.test(history.at(-1)?.question || ""))
      reply = "If you study instead of working a paid shift, the wages you give up are an opportunity cost.";
    else if (/draft/i.test(question)) reply = "Hi! Could we move our meeting to tomorrow morning? Thanks for being flexible.";
    return new Promise((resolve, reject) => {
      const id = setTimeout(() => resolve(reply), 350);
      const cancel = () => { clearTimeout(id); reject(Error("Cancelled")); };
      if (signal.aborted) cancel(); else signal.addEventListener("abort", cancel, {once: true});
    });
  }
  const api = {Conversation, demoReply};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SilentAssistant = api;
})(globalThis);
