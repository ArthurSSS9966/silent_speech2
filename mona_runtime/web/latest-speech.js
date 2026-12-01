// Explicit opt-in: keep all text, but stop obsolete speech on a newer final.
class LatestSpeechPolicy {
  constructor(interrupt, drop) {
    this.latest = null;
    this.interrupt = interrupt;
    this.drop = drop;
  }
  handle(event) {
    if (event.type === 'started' && this.latest?.session !== event.session) {
      this.latest = {session:event.session, phrase_id:-1};
      this.interrupt({reason:'session-changed'});
    }
    if (event.type === 'final' && event.speakable && event.text) {
      if (this.latest?.session === event.session && event.phrase_id <= this.latest.phrase_id) return true;
      this.latest = {session:event.session, phrase_id:event.phrase_id};
      this.interrupt({reason:'superseded', next_session:event.session, next_phrase_id:event.phrase_id});
    }
    if (event.type === 'audio' && (this.latest?.session !== event.session ||
        this.latest.phrase_id !== event.phrase_id)) {
      this.drop(event);
      return false;
    }
    return true;
  }
}
if (typeof module !== 'undefined') module.exports = LatestSpeechPolicy;
if (typeof window !== 'undefined') {
  window.monaSpeechPolicy = new LatestSpeechPolicy(
    reason => cancelAudio(reason),
    event => window.monaSpeechDropped?.(event));
  const note = document.createElement('p');
  note.className = 'note';
  note.textContent = 'Latest final sentence wins. Earlier speech may be interrupted; all text is retained.';
  document.getElementById('audioState').after(note);
}
