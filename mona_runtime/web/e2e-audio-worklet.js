// Pass through unchanged PCM and identify its first nonzero rendered sample.
class MonaOnsetProbe extends AudioWorkletProcessor {
  constructor() { super(); this.reported = false; }
  process(inputs, outputs) {
    const channels = inputs[0] || [];
    for (let ch = 0; ch < outputs[0].length; ch++) {
      const input = channels[ch] || channels[0];
      if (input) outputs[0][ch].set(input);
      if (!this.reported && input) {
        const first = input.findIndex(value => Math.abs(value) > 1e-5);
        if (first >= 0) {
          this.reported = true;
          this.port.postMessage({frame:currentFrame + first, sample_rate:sampleRate});
        }
      }
    }
    return true;
  }
}
registerProcessor('mona-onset-probe', MonaOnsetProbe);
