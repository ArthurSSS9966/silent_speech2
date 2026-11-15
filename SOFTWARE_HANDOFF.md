# MONA Software Handoff

Date: 2026-10-16. Supported paths: local Windows CPU/CUDA environments and a
Linux CPU inference container. This is a hardware-independent research release,
not a qualified personal silent-speech model or the paper's 7.3% WER result.

## Start the Console

From `silent_speech2/`:

```powershell
.\scripts\start_console.ps1
```

Open `http://127.0.0.1:8765`. The default bundle is
`prepared/release-raw-diagnostic-v2/bundle.json`. **Replay EMG** sends actual
recorded raw samples at their declared sample cadence. No reference transcript
or microphone signal is sent to the model. Partial text is revisable; only final
phrases enter the speech queue. Finalization is manual or at the bounded phrase
window limit. Automatic physiological endpoint thresholds are not calibrated.

The light research console includes signal plots, input-mode and model identity,
partial/final text, mute/cancel/replay controls, reconnect and event-log export.
**Adapter monitor** can attach to a separate host adapter session, observe its
downsampled signal and text/audio events, and finalize a phrase without stealing
its acquisition connection. A monitoring client cannot inject samples. Stopping
monitoring does not stop a vendor acquisition process.

The console was checked with static JavaScript and mocked-DOM tests. This chat
had no connected browser-control surface, so visual/mobile and real-browser
autoplay acceptance remain unverified. An app-panel open request was queued,
not claimed to be visibly open. Windows speaker playback was independently
exercised through the playback API; physical audible onset was not measured.

## Implemented Chain

```text
Vendor SDK/LSL process -> documented JSONL adapter boundary -> bridge
Recorded NPY replay -------------------------------------> WebSocket service
  -> input shape/rate/unit/clock validation
  -> stateful causal SOS filters and rational resampling
  -> bounded received-phrase MONA window
  -> phoneme CTC / KenLM -> partial and final events
  -> bounded, deduplicated speech queue -> offline WAV synthesis
  -> local browser audio or Windows playback API
```

The preprocessor uses high-pass, notch and anti-alias low-pass SOS state, then
linear interpolation to 689.06 Hz. Its output is chunk-boundary invariant;
resampling uses at most one source sample of lookahead. It is deliberately
different from offline `filtfilt`. See
`reports/frontend-distribution-change.json`. Neither adjacent recordings nor
paired-audio lengths are read by the streaming path.

The transformer is not falsely advertised as a KV-cached causal model. It
recomputes a fixed, bounded received-phrase window, can revise partial text and
never reads future packets. The diagnostic model's exact training window is
1,760 model samples. The primary recipe uses 8,192. Window overflow explicitly
finalizes a segment rather than growing memory indefinitely.

Only finalized phrases are queued. Acknowledged event IDs prevent ordinary
duplicate delivery; an unacknowledged audio outbox survives a network reconnect
within the running service. Mute/cancel discard pending generations. Queues,
sessions, outboxes, event histories and the WAV cache are bounded. This is not a
claim of physically exactly-once audio across browser/service crashes. Expired
WAVs require a new explicit replay. The service is for a single-user, loopback
research workstation, not an authenticated multi-user Internet deployment.

## Verified Results

- Raw Windows and Linux-container replay both decoded the declared training
  diagnostic as `AT THE WINDOW` and generated valid, nonzero mono PCM16 audio.
- The causally trained eight-utterance diagnostic passed after 200 steps with
  training PER 4.42%. The earlier offline diagnostic's PER 0% is a separate result.
- A real-wall-clock prepared-replay soak completed 702 cycles in 1,801.33 seconds,
  with zero duplicate final events and valid audio throughout. Processing p95
  was 84.05 ms; manual-endpoint-to-audio-delivery p95 was 733.25 ms. This soak used
  the earlier prepared frontend, not a new live device or a raw-mode WER corpus.
- Raw-NPY per-stage profiling is saved in `reports/final-host-raw-pipeline.json`
  and the container report; final per-phrase timing is in
  `reports/final-host-raw-v2.json` and `reports/final-docker-raw-v3.json`.
  These are diagnostic observations, not population
  latency guarantees. Audio delivery/playback submission is not physical onset.
  Multi-window replay records each phrase separately, including empty abstention;
  no manual-endpoint audio latency is fabricated for an earlier automatic segment.
- The Typer `icml_models.py` entry point passed two CPU epochs with offline W&B.
  Optimizer/scheduler restoration continued from step 4 to step 6. Checkpoints
  also save Python, NumPy, Torch and applicable CUDA RNG state.
- Independent development-only scoring emits WER/CER/PER, denominator counts,
  empty rate, session/family groups and session-cluster uncertainty. The two-epoch
  integration model scored WER 133.33% on four inspected development examples:
  insertions can make WER exceed 100%. This correctly fails model-quality
  acceptance; software integration is not evidence of useful generalization.

Artifacts and exact hashes are summarized in `reports/software-validation-summary-v2.json`.
All 70 Python regression tests and the static/mocked-DOM client checks pass.
Rebuild this local evidence summary without training using
`python scripts/summarize_software_validation.py --output reports/NEW_SUMMARY.json`.
For the final client-fix image, add
`--docker-report reports/final-docker-raw-v3.json --docker-receipt reports/docker-verified-receipt-v2.json`.

## Training and Evaluation

The verified CPU environment is `.conda/mona_minimal`; the separate training
environment `.conda/mona_train` has Torch/Torchaudio 2.6.0+cu124 and CUDA 12.4
binaries. Both use Python 3.10 and Lightning 2.5.0.post0. Full GPU training has
**not** been launched, following the user's instruction to wait for free VRAM.
No existing GPU process was stopped. The launcher requires 18,000 MiB free by
default and never silently substitutes CPU for a requested GPU.

```powershell
$cpu = '.\.conda\mona_minimal\python.exe'
$gpu = '.\.conda\mona_train\python.exe'
& $cpu icml_models.py --help
& $cpu icml_models.py --debug --epochs 2 --output prepared/NEW_SMOKE_RUN --wandb-offline
.\scripts\train_when_ready.ps1 -Python $gpu -Output prepared/NEW_PRIMARY_RUN -LossMode ctc
```

Use new run directories. Resume the same cohort/recipe with `--resume`; initialize
a new personal cohort from compatible causal weights with `--initialize` instead.
The two operations are deliberately distinct. JSON recipes record architecture,
loss weights, frame caps, optimizer, warmup, seeds, precision and window policy.
Runs record source commit, working-diff hash, source hashes, environment versions,
effective IDs and explicit long-record exclusions. CUDA CTC loss is evaluated
on CPU for deterministic backward with the nonzero blank index; gradients return
to the model device. This new policy is not a recovered historical setting.

`--loss-mode ctc|cross|supervised|joint` supports EMG CTC, paired-audio CTC and the
repository's actual CrossCon/SupTcon formulas, including masked missing frame
labels and source DTW. This is a new controlled EMG/paired-audio recipe with a
bounded contrastive frame cap. It does not silently claim the paper's original
LibriSpeech mixing schedule or unmodified historical numerical protocol. The
separate safe LibriSpeech adapter remains available; full speech-only mixing and
the historical Slurm experiment suite are not certified by these local tests.

The unified CLI exposes `--scratch-dir`, `--librispeech-dir`, `--lm-dir`,
`--debug/--no-debug` and `--emg-root`. External auxiliary roots are recorded in
lineage, not implicitly unpickled. `--emg-root` / `MONA_EMG_ROOT` relocates public
data on a VM while retaining file-hash checks. Preserve the prepared source bytes
or regenerate a new data version if a checkout changes source fingerprints.
Archived `notebooks/tyler/batch_*.sh` and their historical submission scripts were
left unchanged; no Slurm job was submitted. CSV is the default logger. W&B is
opt-in and offline-only here; error reporting and code/Git capture are disabled.

```powershell
& $cpu -m mona_runtime.evaluate --bundle prepared/YOUR_BUNDLE/bundle.json --prepared prepared/mona-data-v1 --split dev --output reports/NEW_DEV_REPORT.json
```

Final test is locked unless `--allow-test` is explicitly supplied after freezing
the bundle. A one-session cohort has no session-bootstrap interval; it must not
be reported as zero uncertainty. Decoder confidence is an uncalibrated active
phone score, not a calibrated probability that a word is correct.

## Docker

`Dockerfile.runtime` builds Linux KenLM and eSpeak-NG in a minimal inference-only
image. Dataset, LM, checkpoint, Conda, credentials and recordings are excluded
from its build context. Windows `.pyd` files are not copied into Linux. The base
image is digest-pinned; startup checks model/lexicon/LM hashes before readiness.

```powershell
docker build -f Dockerfile.runtime -t mona-local:software-handoff .
```

Mount the release directory at `/bundle` read-only, `lm.binary` at
`/assets/lm.binary` read-only and `cmudict.txt` at `/assets/cmudict.txt` read-only.
Mount a local output folder at `/audio`. The exporter writes `bundle-linux.json`
with these paths. Publish only to `127.0.0.1:8766:8765`; drop capabilities and use
a read-only root filesystem with writable `/tmp` and `/audio`. The tested image
is CPU-only. Full-width/GPU inference timing remains unqualified.

SAPI uses an installed Windows voice without redistribution. The Linux backend
uses eSpeak-NG's installed English voice; its package copyright/source references
remain in the image. Review all model, dictionary and voice distribution terms
before sharing a bundle or image. No asset or data upload/publication occurred.

## When Hardware Arrives

1. Verify the actual eight-channel montage, sample clock, bandwidth, units and
   scaling. The public loader's 1,000 Hz is an assumption, not a measurement of
   a new device. EPOC X is not treated as a substitute for this EMG contract.
2. Write a small vendor-SDK/LSL producer for the JSONL boundary below. The host
   bridge already validates ordering/clock and supports bounded raw capture;
   a vendor-specific driver cannot be validated without the chosen hardware.
3. Reserve independent sessions/prompts before calibration. Use
   `configs/personal-recordings.example.json`, fill real recording metadata and
   label provenance, then run `python -m mona_runtime.personal --help`. It rejects
   repeated raw payloads across partitions and quarantines cross-partition prompts.
   Personal CTC preparation/fine-tuning does not require microphone/paired audio.
4. Fine-tune causal weights with `mona_runtime.training --initialize`, evaluate
   the frozen personal test cohort, and measure actual text/audio latency with
   an approved loopback or external measurement procedure.
5. Export a new bundle and run `mona_runtime.qualification` with real independent
   capture/evaluation/timing evidence. Until then `live_ready` remains false.
   The same bridge, WebSocket service, UI, decoder and speech output are reused.

Adapter packet schema:

```json
{"schema":1,"seq":0,"start":0,"timestamp":0.0,"samples":[[0,0,0,0,0,0,0,0]]}
```

Timestamps refer to the first acquisition sample, in seconds on the adapter's
clock. Do not replace missing acquisition timestamps with wall-clock arrival
times. `seq` and `start` increase monotonically; gaps/duplicates require explicit
reset. Contract metadata declares named channels, rate, units, scaling and mode.

```powershell
& $cpu -m mona_runtime.bridge --contract YOUR_CONTRACT.json --jsonl YOUR_CAPTURE.jsonl --log prepared/CAPTURE_EVENTS.jsonl --capture-only prepared/CAPTURE.npy
```

To stream rather than capture, omit `--capture-only` and provide the local service
URL. In the browser refresh adapter sessions and select **Monitor**. Live mode
requires matching, evidence-qualified device and model contracts; replay remains
explicitly labeled. No current artifact fabricates those missing measurements.

## Limits and Rollback

Keep versioned prepared data, model exports and release manifests separate.
Change `MONA_BUNDLE` and `MONA_FIXTURE` together to a known-good matching bundle,
then restart the service. Do not bypass a checksum or frontend mismatch. Missing
assets make readiness false, not a silent random-model fallback.

Still pending: the user-deferred full GPU run, development selection and genuine
independent model-quality acceptance; real EMG acquisition/calibration and live
accuracy; physical audible-onset measurement; real-browser visual/autoplay QA.
The software tests do not complete those research or hardware acceptance gates.
