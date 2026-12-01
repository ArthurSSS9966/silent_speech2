const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
let Probe;
const messages = [];
const scope = vm.createContext({
  currentFrame: 1000, sampleRate: 48000,
  AudioWorkletProcessor: class { constructor() { this.port = {postMessage: x => messages.push(x)}; } },
  registerProcessor(name, value) { assert.equal(name, 'mona-onset-probe'); Probe = value; },
});
vm.runInContext(fs.readFileSync('mona_runtime/web/e2e-audio-worklet.js', 'utf8'), scope);
const probe = new Probe();
const output = () => [[new Float32Array(128), new Float32Array(128)]];
probe.process([[new Float32Array(128)]], output());
assert.equal(messages.length, 0);
const input = new Float32Array(128); input[5] = .25;
const out = output(); probe.process([[input]], out);
assert.deepEqual(Array.from(out[0][0]), Array.from(input));
assert.deepEqual(Array.from(out[0][1]), Array.from(input));
assert.equal(messages.length, 1);
assert.equal(messages[0].frame, 1005);
assert.equal(messages[0].sample_rate, 48000);
probe.process([[input]], output());
assert.equal(messages.length, 1);
console.log('Unchanged PCM pass-through, zero-signal rejection and single precise onset checks passed.');
