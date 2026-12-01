// Opt-in measurement harness: original UI, WebSocket and playback queue are used.
(() => {
  const nativeFetch = window.fetch.bind(window), NativeAudio = window.Audio;
  const originalLog = log, stamp = () => performance.now();
  const owners = new Map(), urls = new Map(), pendingAcks = [], saves = [];
  const media = new WeakMap();
  let config, context, running = false, abort = false, startMs = 0, timer;
  const errors = [], gauges = [];
  const status = document.createElement('p');
  status.id = 'continuous-status'; status.setAttribute('role', 'status');
  status.textContent = 'Continuous replay: loading configuration.';
  const run = document.createElement('button');
  run.id = 'continuous-run'; run.textContent = 'Run continuous replay'; run.disabled = true;
  const stop = document.createElement('button');
  stop.id = 'continuous-stop'; stop.textContent = 'Stop continuous replay'; stop.disabled = true;
  document.querySelector('aside .stack').append(run, stop, status);
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const fail = message => { errors.push(message); abort = true; };
  async function post(path, value) {
    const response = await nativeFetch(path, {method:'POST', headers:{
      'Content-Type':'application/json', 'X-E2E-Token':config.token}, body:JSON.stringify(value)});
    if (!response.ok) throw Error(`Measurement save failed: ${response.status}`);
  }
  function save(owner, force = false) {
    if (owner.saving || (!force && (!owner.input_finished ||
      !owner.text_paints.some(e => e.type === 'final') || owner.playbacks.length !== 1 ||
      !(owner.playbacks[0].ended || (config.protocol.speech_policy === 'latest' &&
        owner.playbacks[0].interruption?.reason === 'superseded'))))) return;
    owner.saving = true; owner.finished_ms = stamp();
    saves.push(post(`/continuous-observation/${owner.iteration}`, owner)
      .then(() => { owner.saved = true; }).catch(e => fail(e.message)));
  }
  log = event => {
    const received = stamp();
    originalLog(event);
    if (!running) return;
    if (event.type === 'error' || event.type === 'disconnected') fail(event.message || event.type);
    if (event.type === 'ack') {
      const command = pendingAcks.shift();
      if (!command) { fail('Unexpected ACK'); return; }
      command.owner.acks.push({...event, received_ms:received, command:command.kind});
      if (event.seq !== command.seq) fail('ACK sequence mismatch');
      return;
    }
    const owner = owners.get(event.phrase_id);
    if (!owner || !['partial','final','audio'].includes(event.type)) return;
    const clean = {...event}; delete clean.samples;
    owner.events.push({...clean, received_ms:received});
    if (event.type === 'audio') urls.set(event.url, owner);
    if (event.type === 'partial' || event.type === 'final') {
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const element = event.type === 'final' ? $('finals').lastChild : $('partial');
        const rect = element?.getBoundingClientRect();
        const clip = event.type === 'final' ? $('finals').getBoundingClientRect() : {top:0,bottom:innerHeight};
        const shown = rect ? Math.max(0, Math.min(rect.bottom, clip.bottom, innerHeight)
          - Math.max(rect.top, clip.top, 0)) : 0;
        const expected = event.text || (event.type === 'final' ? '[abstained]' : 'No confident text yet.');
        owner.text_paints.push({...clean, received_ms:received, visible_ms:stamp(),
          text_matches_dom:element?.textContent === expected, visibility:document.visibilityState,
          in_viewport:!!rect && rect.width > 0 && shown >= rect.height * .5
            && rect.left < innerWidth && rect.right > 0});
        save(owner);
      }));
    }
  };
  window.Audio = function(url) {
    const audio = new NativeAudio(url), owner = urls.get(url);
    if (!owner || !context) return audio;
    const event = owner.events.find(e => e.type === 'audio' && e.url === url);
    const measurement = {url, session:event.session, phrase_id:event.phrase_id, constructed_ms:stamp()};
    owner.playbacks.push(measurement);
    const source = context.createMediaElementSource(audio);
    const probe = new AudioWorkletNode(context, 'mona-onset-probe');
    source.connect(probe).connect(context.destination);
    media.set(audio, {owner, measurement, source, probe});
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
      Object.assign(measurement, {ended_ms:stamp(), current_time:audio.currentTime,
        duration:audio.duration, muted:audio.muted, volume:audio.volume, ended:audio.ended});
      source.disconnect(); probe.disconnect(); save(owner);
    });
    audio.addEventListener('error', () => fail(`Media error ${audio.error?.code}`));
    const play = audio.play.bind(audio);
    audio.play = () => play().catch(error => { fail(`Playback rejected: ${error.name}`); throw error; });
    return audio;
  };
  window.monaPlaybackInterrupted = (audio, reason) => {
    const item = media.get(audio);
    if (!item) return;
    Object.assign(item.measurement, {interrupted_ms:stamp(), interruption:reason,
      current_time:audio.currentTime, duration:audio.duration, muted:audio.muted,
      volume:audio.volume, ended:false});
    item.source.disconnect(); item.probe.disconnect(); save(item.owner);
  };
  window.monaSpeechDropped = event => {
    const owner = owners.get(event.phrase_id);
    if (owner) owner.errors.push('Audio superseded before playback started');
  };
  function gauge() {
    const row = {time_ms:stamp(), pending_packets:pendingAcks.filter(x => x.kind === 'samples').length,
      pending_commands:pendingAcks.length, playback_queue:audioQueue.length,
      playing:!!playing, ws_buffered_bytes:socket?.bufferedAmount || 0,
      visibility:document.visibilityState};
    gauges.push(row);
    if (row.pending_packets > config.protocol.max_pending_packets) fail('Input backlog exceeded fixed bound');
    if (row.playback_queue > config.protocol.max_playback_queue) fail('Playback backlog exceeded fixed bound');
    if (document.visibilityState !== 'visible') fail('Measurement page became hidden');
    if ($('error').textContent) fail($('error').textContent);
    status.textContent = `Continuous replay: ${Math.floor((stamp()-startMs)/1000)}s; ` +
      `${[...owners.values()].filter(o => o.saved).length}/${owners.size} saved; ` +
      `input queue ${row.pending_packets}, speech queue ${row.playback_queue}.`;
    window.monaContinuous = {running, aborted:abort, elapsed_seconds:(stamp()-startMs)/1000,
      records:owners.size, saved:[...owners.values()].filter(o=>o.saved).length, latest:row, errors:[...errors]};
  }
  stop.onclick = () => fail('User stopped continuous replay');
  run.onclick = async () => {
    run.disabled = true; stop.disabled = false;
    let sourceFinishedMs = null;
    try {
      // Preload the frozen reference-free inputs before starting the sample clock.
      const fixtures = [];
      for (let i=0; i<config.records; i++) {
        const response = await nativeFetch(`/continuous-fixture/${i}`);
        if (!response.ok) throw Error('Frozen fixture unavailable');
        fixtures.push(await response.json());
      }
      context = new AudioContext({latencyHint:'interactive'});
      await context.resume(); await context.audioWorklet.addModule('/e2e-audio-worklet.js');
      if (context.state !== 'running' || muted) throw Error('Unmuted audio output is required');
      await connect();
      if (session) throw Error('Use a fresh isolated session; do not reset active playback');
      const started = pending('start'); send({type:'start',contract:fixtures[0].contract}); await started;
      for (const id of ['replay','finish','stop','reconnect','watchAdapter','retry']) $(id).disabled=true;
      document.querySelector('.transcript').scrollIntoView({block:'center'});
      $('error').textContent = ''; running = true; startMs = stamp()+200;
      timer = setInterval(gauge, 250);
      let due = startMs, nextSeq = 0, nextSample = 0, iteration = 0;
      while ((due-startMs)/1000 < config.protocol.duration_seconds && !abort) {
        if (iteration >= config.protocol.maximum_records) throw Error('Maximum recording count reached');
        const recording = iteration % fixtures.length, fixture = fixtures[recording];
        const rate = fixture.contract.sample_rate;
        const owner = {iteration, recording_index:recording, phrase_id:iteration, session,
          started_ms:due, raw_samples:fixture.samples.length, sample_rate:rate,
          logical_endpoint_ms:due+(fixture.samples.length-1)/rate*1000,
          server_start_sample:nextSample, first_seq:nextSeq,
          events:[], packets:[], acks:[], text_paints:[], playbacks:[], errors:[],
          browser:navigator.userAgent};
        owners.set(iteration, owner);
        for (let i=0; i<fixture.samples.length && !abort; i+=config.protocol.packet_samples) {
          const chunk = fixture.samples.slice(i,i+config.protocol.packet_samples);
          const packetDue = due+(i+chunk.length-1)/rate*1000;
          const delay = packetDue-stamp(); if (delay>0) await sleep(delay);
          if (abort) break;
          const lateness = (stamp()-packetDue)/1000;
          if (lateness > config.protocol.producer_lateness_seconds) throw Error('Producer clock missed fixed budget');
          if (pendingAcks.filter(x=>x.kind==='samples').length >= config.protocol.max_pending_packets)
            throw Error('Input backlog full; no silent packet drop or clock slowdown');
          owner.packets.push({start:i,count:chunk.length,seq:nextSeq,sent_ms:stamp(),source_end_ms:packetDue});
          pendingAcks.push({kind:'samples',seq:nextSeq,owner});
          send({type:'samples',schema:1,seq:nextSeq,start:nextSample,timestamp:nextSample/rate,samples:chunk});
          nextSeq++; nextSample+=chunk.length; draw(chunk);
        }
        if (abort) break;
        owner.finalize_sent_ms=stamp(); pendingAcks.push({kind:'finalize',seq:nextSeq-1,owner});
        send({type:'finalize'}); owner.input_finished=true;
        // No acknowledgement, synthesis, playback or save is awaited here.
        due += fixture.samples.length/rate*1000 + config.protocol.gap_seconds*1000;
        iteration++;
      }
      sourceFinishedMs=stamp();
      const deadline=stamp()+config.protocol.drain_seconds*1000;
      while (!abort && ([...owners.values()].some(o=>!o.saved) || pendingAcks.length)) {
        if (stamp()>deadline) throw Error('Final audio/ACK drain timed out');
        await sleep(100);
      }
    } catch (error) { fail(error.message); }
    finally {
      clearInterval(timer);
      if (abort) { cancelAudio(); if(session) send({type:'cancel'}); }
      for (const owner of owners.values()) save(owner,true);
      await Promise.all(saves);
      const result = {complete:!abort && owners.size>0, errors, started_ms:startMs,
        input_finished_ms:sourceFinishedMs, finished_ms:stamp(), records:owners.size,
        saved:[...owners.values()].filter(o=>o.saved).length, gauges,
        pending_commands:pendingAcks.length, page_visibility:document.visibilityState};
      try { await post('/continuous-summary',result); }
      catch(error) { errors.push(error.message); }
      running=false; stop.disabled=true;
      window.monaContinuous={...result,running:false};
      status.textContent=abort ? `Continuous replay failed: ${errors.join('; ')}`
        : `Continuous replay complete: ${owners.size} records. Acceptance is scored separately.`;
      if(socket) { socket.onclose=null; socket.close(); }
      if(context) await context.close();
    }
  };
  nativeFetch('/continuous-config').then(r=>r.json()).then(value=>{
    config=value; run.disabled=false;
    run.textContent=`Run ${config.protocol.duration_seconds}s continuous replay`;
    status.textContent='Ready. Real speech will play; keep this isolated page visible.';
  }).catch(error=>{status.textContent=error.message;});
})();
