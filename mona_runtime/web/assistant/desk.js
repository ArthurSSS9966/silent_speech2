"use strict";
const el = id => document.getElementById(id);
const synth = window.speechSynthesis;
let phrase = -1, draft = "";
function stopAudio() {
  if (synth) { synth.cancel(); clearTimeout(stopAudio.timer); }
}
function say(answer) {
  const voice = synth?.getVoices().find(v => v.localService && /^en(?:[-_]|$)/i.test(v.lang));
  if (!voice) return "No local English voice available. Text only.";
  const utterance = new SpeechSynthesisUtterance(answer);
  utterance.voice = voice;
  const epoch = chat.epoch;
  utterance.onerror = () => {
    if (chat.epoch === epoch) { chat.notice = "Playback failed. Use the text answer."; chat.emit(); }
  };
  synth.speak(utterance);
  stopAudio.timer = setTimeout(() => { if (chat.epoch === epoch) stopAudio(); }, 30000);
  return "Local playback requested.";
}
synth?.getVoices();
const chat = new SilentAssistant.Conversation({
  ask: SilentAssistant.demoReply, say, stopAudio,
  changed(c) {
    el("candidate").textContent = c.text || "No candidate.";
    el("answer").textContent = c.answer || "No reply yet.";
    el("confirm").disabled = c.state !== "review";
    el("cancel").disabled = c.state === "idle";
    el("finish").disabled = c.state !== "capture";
    const labels = {capture:"Partial. Not sent.", review:"Final. Waiting for confirmation.",
      rejected:"Empty or invalid candidate. Start again.", waiting:"Waiting for scripted reply.",
      answered:"Reply received.", idle:"Ready.", error:"Request failed."};
    const timing = c.replyMs === null ? "" : "Mock reply: " + c.replyMs + " ms.";
    el("status").textContent = [labels[c.state], c.notice, timing].filter(Boolean).join(" ");
  }
});
function fixture(type, revision, text) {
  return {schema:1, session:"desk-fixture", phrase_id:phrase, type, revision, text,
    reason:"manual", stable_words:0, abstained:!text.trim(), speakable:type === "final" && !!text.trim()};
}
el("start").onclick = () => {
  draft = el("prompt").value.trim();
  chat.arm("desk-fixture", ++phrase);
  chat.receive(fixture("partial", 1, draft.split(/\s+/).slice(0, 2).join(" ")));
};
el("finish").onclick = () => chat.receive(fixture("final", 2, draft));
el("confirm").onclick = () => chat.confirm(el("audio").checked);
el("cancel").onclick = () => chat.cancel();
el("clear").onclick = () => { draft = ""; el("prompt").value = ""; chat.clear(); };
window.addEventListener("pagehide", () => chat.clear());
