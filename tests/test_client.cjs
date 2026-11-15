// Static and mocked-DOM client checks; not a substitute for browser visual QA.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync('mona_runtime/web/index.html', 'utf8');
const script = [...source.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x => x[1]).join('\n');
new vm.Script(script);
const ids = new Set([...source.matchAll(/id="([^"]+)"/g)].map(x => x[1]));
for (const found of script.matchAll(/\$\('([^']+)'\)/g)) assert(ids.has(found[1]), found[1]);
class Element {
  constructor() { this.children = []; this.textContent = ''; this.clientWidth = 800; this.attributes = {}; }
  append(x) { this.children.push(x); }
  prepend(x) { this.children.unshift(x); }
  setAttribute(k, v) { this.attributes[k] = v; }
  getContext() { return new Proxy({}, { get: () => () => {} }); }
}
const elements = Object.fromEntries([...ids].map(id => [id, new Element()]));
const sent = [];
class Socket {
  constructor() { this.readyState = 1; setTimeout(() => this.onopen(), 0); }
  send(raw) {
    const x = JSON.parse(raw); sent.push(x);
    const emit = value => setTimeout(() => this.onmessage({ data: JSON.stringify(value) }), 0);
    if (x.type === 'start' || x.type === 'reset' || x.type === 'watch') emit({ type: 'started', session: 'mock', next_seq: 0, next_sample: 0,
      contract: { mode: 'prepared_replay', sample_rate: 689.06 } });
    if (x.type === 'samples') {
      emit({ type: 'partial', text: 'MOCK' });
      emit({ type: 'ack', next_seq: x.seq + 1, next_sample: x.start + x.samples.length });
    }
    if (x.type === 'finalize') {
      emit({ type: 'final', text: 'MOCK TRANSCRIPT' });
      emit({ type: 'ack', next_seq: 1, next_sample: 8 });
      emit({ type: 'audio', session: 'mock', phrase_id: 0, url: '/audio/mock' });
    }
  }
}
const context = vm.createContext({
  document: { getElementById: id => elements[id], createElement: () => new Element() },
  window: { devicePixelRatio: 1 }, location: { protocol: 'http:', host: '127.0.0.1:8765' },
  performance, setTimeout, clearTimeout, WebSocket: Socket,
  Audio: class { play() { return Promise.resolve(); } pause() {} },
  fetch: async path => ({ ok: true, json: async () => path === '/health'
    ? { software_ready: true, live_ready: false, preprocessing: 'prepared-v1', model_identity: 'mock' }
    : { samples: Array.from({ length: 8 }, () => Array(8).fill(0.1)),
        contract: { mode: 'prepared_replay', sample_rate: 689.06 } } }),
});
(async () => {
  vm.runInContext(script, context);
  await new Promise(resolve => setTimeout(resolve, 10));
  assert.equal(elements.replay.disabled, false);
  await elements.replay.onclick();
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.equal(elements.finals.children[0].textContent, 'MOCK TRANSCRIPT');
  assert.equal(elements.mode.textContent, 'PREPARED_REPLAY');
  assert(sent.some(x => x.type === 'audio_ack'));
  elements.mute.onclick();
  assert.equal(elements.mute.attributes['aria-pressed'], 'true');
  elements.retry.onclick();
  assert.equal(vm.runInContext('muted', context), true);
  assert.equal(vm.runInContext('audioQueue.length', context), 0);
  vm.runInContext("socket = null; monitoring = true; session = 'adapter';", context);
  await elements.reconnect.onclick();
  assert(sent.some(x => x.type === 'watch' && x.session === 'adapter'));
  assert(!sent.some(x => x.type === 'start' && x.resume_session === 'adapter'));
  console.log('Client syntax, DOM bindings, replay, audio acknowledgement, muted retry and watcher reconnect checks passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
