// Diagnostic-only observers. The actual page, WebSocket, model and TTS remain in use.
(() => {
  let current = null, context = null, config = null, aborted = false;
  const nativeFetch = window.fetch.bind(window), NativeAudio = window.Audio;
  const originalLog = log, originalSend = send;
  const stamp = () => performance.now();
  const status = document.createElement('p');
  status.id = 'e2e-status'; status.className = 'note'; status.setAttribute('role', 'status');
  status.textContent = 'End-to-end check: not started. Real browser speech will play.';
  const run = document.createElement('button'); run.id = 'e2e-run';
  run.textContent = 'Run 20-record E2E check'; run.disabled = true;
  const stop = document.createElement('button'); stop.textContent = 'Stop E2E check'; stop.disabled = true;
  const controls = document.querySelector('aside .stack'); controls.append(run, stop, status);
  window.fetch = (path, options) => nativeFetch(path === '/fixture' && current
    ? `/e2e-fixture/${current.recording_index}` : path, options);
  window.monaTelemetry = event => {
    if (current && event.type === 'replay-start') {
      current.started_ms = event.time_ms;
      current.raw_samples = event.samples;
      current.sample_rate = event.rate;
      current.logical_endpoint_ms = event.time_ms + (event.samples - 1) / event.rate * 1000;
    }
  };
  send = value => {
    if (current && value.type === 'samples') current.packets.push({
      start:value.start, count:value.samples.length, seq:value.seq, sent_ms:stamp(),
      source_end_ms:current.started_ms + (value.start + value.samples.length - 1) / current.sample_rate * 1000
    });
    if (current && value.type === 'finalize') current.finalize_sent_ms = stamp();
    return originalSend(value);
  };
  log = event => {
    const owner = current, received = stamp();
    originalLog(event);
    if (!owner) return;
    const clean = {...event}; delete clean.samples;
    owner.events.push({...clean, received_ms:received});
    if (event.type === 'error' || event.type === 'disconnected') owner.errors.push(event.message || event.type);
    if (event.type === 'partial' || event.type === 'final') {
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const element = event.type === 'final' ? $('finals').lastChild : $('partial');
        const visible = element?.textContent;
        const rect = element?.getBoundingClientRect();
        const clip = event.type === 'final' ? $('finals').getBoundingClientRect() : {top:0,bottom:innerHeight};
        const shown = rect ? Math.max(0, Math.min(rect.bottom, clip.bottom, innerHeight)
          - Math.max(rect.top, clip.top, 0)) : 0;
        const expected = event.text || (event.type === 'final' ? '[abstained]' : 'No confident text yet.');
        owner.text_paints.push({...clean, received_ms:received, visible_ms:stamp(),
          text_matches_dom:visible === expected, visibility:document.visibilityState,
          in_viewport:!!rect && rect.width > 0 && shown >= rect.height * .5
            && rect.left < innerWidth && rect.right > 0,
          visible_height:shown, element_height:rect?.height, viewport:[innerWidth,innerHeight]});
      }));
    }
    if (event.type === 'final') $('finals').scrollTop = $('finals').scrollHeight;
  };
  window.Audio = function(url) {
    const audio = new NativeAudio(url), owner = current;
    if (!owner || !context) return audio;
    const event = owner.events.filter(e => e.type === 'audio' && e.url === url).at(-1);
    const measurement = {url, session:event?.session, phrase_id:event?.phrase_id, constructed_ms:stamp()};
    owner.playbacks.push(measurement);
    const source = context.createMediaElementSource(audio);
    const probe = new AudioWorkletNode(context, 'mona-onset-probe');
    source.connect(probe).connect(context.destination);
    probe.port.onmessage = ({data}) => {
      const clock = context.getOutputTimestamp();
      Object.assign(measurement, {first_pcm_frame:data.frame, pcm_rate:data.sample_rate,
        pcm_message_ms:stamp(), output_clock:clock, output_latency:context.outputLatency,
        base_latency:context.baseLatency, context_state:context.state,
        output_estimate_ms:clock.contextTime > 0 && clock.performanceTime > 0
          ? clock.performanceTime + (data.frame / data.sample_rate - clock.contextTime) * 1000 : null});
    };
    audio.addEventListener('playing', () => { measurement.playing_ms = stamp(); });
    audio.addEventListener('ended', () => {
      Object.assign(measurement, {ended_ms:stamp(), current_time:audio.currentTime, duration:audio.duration,
        muted:audio.muted, volume:audio.volume, ended:audio.ended});
      source.disconnect(); probe.disconnect();
    });
    audio.addEventListener('error', () => { owner.errors.push(`media error ${audio.error?.code}`); });
    const play = audio.play.bind(audio);
    audio.play = () => play().catch(error => { owner.errors.push(`play rejected: ${error.name}`); throw error; });
    return audio;
  };
  const waitFor = async (predicate, milliseconds) => {
    const end = stamp() + milliseconds;
    while (!predicate()) {
      if (stamp() > end) throw Error('Text/audio completion timed out');
      await new Promise(resolve => setTimeout(resolve, 25));
    }
  };
  stop.onclick = () => { aborted = true; stopped = true; cancelAudio(); };
  run.onclick = async () => {
    run.disabled = true; stop.disabled = false; aborted = false;
    try {
      context = new AudioContext({latencyHint:'interactive'});
      document.querySelector('.transcript').scrollIntoView({block:'center'});
      await context.resume();
      await context.audioWorklet.addModule('/e2e-audio-worklet.js');
      if (context.state !== 'running') throw Error('Audio output is not running');
      if (muted) throw Error('Unmute before the E2E check');
      for (let i = 0; i < config.records && !aborted; i++) {
        current = {recording_index:i, events:[], packets:[], text_paints:[], playbacks:[], errors:[],
          browser:navigator.userAgent, visibility_at_start:document.visibilityState};
        status.textContent = `E2E ${i + 1}/${config.records}: sending real EMG and awaiting speech playback.`;
        await replay();
        $('replay').disabled = true;
        const owner = current;
        try {
          await waitFor(() => owner.errors.length || aborted || (
            owner.text_paints.some(e => e.type === 'final' && e.text_matches_dom)
            && owner.playbacks.length && owner.playbacks.every(p => p.ended)), 40000);
        } catch (error) { owner.errors.push(error.message); }
        if (aborted) owner.errors.push('User stopped this check');
        owner.finished_ms = stamp();
        const response = await nativeFetch(`/e2e-observation/${i}`, {method:'POST',
          headers:{'Content-Type':'application/json','X-E2E-Token':config.token}, body:JSON.stringify(owner)});
        if (!response.ok) throw Error(`Cannot preserve observation: HTTP${response.status}`);
        const onset = owner.playbacks[0]?.output_estimate_ms;
        status.textContent = `E2E ${i + 1}/${config.records} saved. Output onset ${onset == null
          ? 'unmeasured' : Math.round(onset - owner.logical_endpoint_ms) + 'ms after EMG end'}.`;
        current = null;
        if (owner.errors.length) throw Error(owner.errors.join('; '));
      }
      if (!aborted) status.textContent = 'E2E 20/20 complete. Measurements saved; acceptance is checked separately.';
    } catch (error) { status.textContent = `E2E stopped: ${error.message}`; }
    finally { current = null; stop.disabled = true; }
  };
  nativeFetch('/e2e-config').then(r => r.json()).then(value => { config = value; run.disabled = false; })
    .catch(error => { status.textContent = `E2E unavailable: ${error.message}`; });
})();
