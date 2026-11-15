# Offline Data and Learnability Gap Repair

Update (2026-10-16, software integration): see
[SOFTWARE_HANDOFF.md](SOFTWARE_HANDOFF.md) for the subsequently implemented
causal raw-replay, unified training/resume, personal calibration interface,
text/audio service, client and Linux container. Full GPU training remains
explicitly deferred by the user; live/model-quality gates are not complete.

Date: 2026-10-16. Scope: versioned data preparation and bounded CPU training
diagnostics, not a qualified real-time silent-speech system.

## Implemented Repairs

| Gap | Repair and Evidence |
| --- | --- |
| Character targets silently reused for a phoneme model | New EMG manifests contain fresh phoneme targets; speech items receive lazy phoneme recoding. Token order, blank ID and repeated-phone CTC feasibility are checked. Legacy dataset objects are never deserialized. |
| Unknown normalization fitting lineage | New statistics use 51 seeded training-only records after partitioning. The fitting IDs and hashes are saved. Old speech features are inverse-scaled using safely recovered numeric statistics, then normalized with the new statistics. |
| Correlated train/test records | Paired recordings and sentence keys stay together; shared normalized prompts are quarantined. A prospective session-disjoint profile reserves original development/test records. |
| Missing alignment treated as known silence | The prepared loader emits -1 and an explicit supervision mask. Available alignment hashes and deliberately missing files are checked on access. |
| Legacy cache index gaps | All local Arrow source metadata is indexed; missing entries have explicit source-loader evidence. Reused item text must match its source index on access. |
| Attention masks accepted but ignored | The repository attention layer now applies padding and causal masks, with regression tests. Default unmasked forward numerical parity remains tested. |
| Low training loss without inference-mode learnability | A failed experiment is retained; corrected batch/window handling passes the training-only phone-error gate. |

The local legacy Lightning entry point still rejects old character-mode dataset
objects. Use the new prepared-data path for the diagnostic; merely changing
`togglePhones` does not repair an old cache. Integration into a unified full
Lightning trainer is a remaining task, not a completed claim.

## Versioned Data

Artifacts are under `prepared/mona-data-v1/` and ignored by Git.

| Profile | Train | Development | Test | Reserved Original Holdout | Quarantined |
| --- | ---: | ---: | ---: | ---: | ---: |
| session-disjoint, selected | 6221 | 205 | 327 | 297 | 15 |
| paper-clean, comparison membership | 6754 | 198 | 98 | 0 | 15 |

The selected profile uses silent session `5-6_silent` for development and
`5-4_silent`, `5-5_silent` for test. It is not a cross-speaker result. Because
historical training saw parts of the prospective session holdout, training must
start from scratch, not initialize from the old debug checkpoint. Paper-clean
requires separately fitted training statistics before use; its membership and
the neighbor-context change are not claimed identical to the published protocol.

All 8,653 included raw EMG arrays passed numeric finite-value checks, with no
constant-channel warnings. All 6,221/205/327 active primary examples passed
header-derived input/output and repeated-target CTC feasibility checks. These
checks do not establish physiological signal quality or a physical sample rate.

Manifest SHA256:
`2eccda3982f7a0b7f75715fee26346f8ce3c3ca7b0fbd0cf148c8aa8afcb0d99`.
New statistics SHA256:
`4eba6e6533d3df7b6f89bce5db1b1ccf6eb7aea39bc65f394eddfd1c514f15ef`.

See `reports/prepared-validation-20261016.json` and the immutable preparation
provenance for exact IDs and fitting rules. Preprocessing disables neighboring
recording context and still uses offline audio-length cropping. It is not a
causal streaming frontend.

## Speech Cache Qualification

Source metadata covers 281,241 training, 2,703 validation and 2,620 test rows.
The existing 98 GB cache and raw source files were not rewritten.

| Split | Existing Cached Items | Chapter Exclusions | Missing Alignments | Alignment Loader Failures | New Eligible View |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 280830 | 360 | 45 | 6 | 280829 |
| Validation | 2703 | 0 | 0 | 0 | 2703 |
| Test | 2514 | 105 | 0 | 1 | 2514 |

The six training alignment failures have fewer aligned frames than the source
audio requires. The test failure is a malformed TextGrid. These reproduce current
source-loader failures; they do not prove the exact historical cache-building
failure. All missing indices remain explicitly excluded, not filled with guessed
phones. No unexplained omission remains in this audit. One additional speech
training prompt matches the protected EMG cohort and is excluded from the new
training view.

Nine raw-audio/feature spot checks agree after inverse scaling, with maximum
absolute error no greater than 9.54e-7. The finalized SQLite database, prepared
contract and legacy index mappings are hash-bound. Every reused item undergoes
source-text, tensor, frame-vocabulary and CTC checks on access. Frame-supervision
IDs use a separate 48-class vocabulary; they are not the 41-class CTC targets.

This is not a complete waveform/payload checksum scan of LibriSpeech. Phoneme
recoding and payload/CTC checks are lazy, not a claim that all 286,047 cached
items were decoded and phonemized during this audit. Historical normalizer
fitting identity remains unknown; inverse rescaling has float32 roundoff.

See `reports/speech-cache-lineage-20261016.json` for exact omissions and evidence.

## Learnability and Word Decoding

The diagnostic trains a reduced MONA-family model from scratch: dimension 64,
two transformer layers, four heads, dropout 0, AdamW learning rate 0.001,
weight decay 0, seed 20261016, CPU. Eight distinct silent training utterances
span four training sessions and contain 113 target phones.

The initial single-utterance gradient-accumulation experiment had low CTC loss
but 49.56% inference-mode training phone error. Its report is preserved in
`prepared/smoke-v1/report.json`. Differing BatchNorm statistics and evaluation
window behavior were addressed using one right-padded training batch, true CTC
lengths, an attention key mask and a matching fixed evaluation window.

The corrected experiment passed after 125 steps: training phone error 0%, all
eight outputs nonempty, finite loss/gradients, and identical predictions after
strict checkpoint reload. See `prepared/smoke-v2/report.json`; the finalized
loader is independently rechecked in `prepared/smoke-final-v1/report.json`.

The local KenLM adapter decoded a declared training example from
`AT THE WINDOW.` to `AT THE WINDOW`, with exact greedy phone targets. See
`reports/repaired-training-decode-20261016.json`. Its dictionary coverage is
63.77%; existing homophone-trie warnings remain. This example does not measure
held-out WER or qualify the published architecture, a live device or TTS.

## Reproduction

Run from `silent_speech2/` in PowerShell, using the isolated project environment:

```powershell
$py = '.\.conda\mona_minimal\python.exe'
& $py -m pip check
& $py -B -m unittest discover -s tests -p 'test_*.py' -v
& $py validate_prepared.py --prepared prepared/mona-data-v1 --scan-signals --report reports/prepared-recheck.json
& $py train_mona_smoke.py --prepared prepared/mona-data-v1 --output prepared/smoke-recheck --steps 1500
& $py decode_prepared.py --prepared prepared/mona-data-v1 --model-dir prepared/smoke-recheck --report reports/training-decode-recheck.json
```

Use a new diagnostic output directory; the runner refuses overwrites. New data
versions are created with `prepare_training.py --output prepared/NEW_VERSION`,
then qualified with `qualify_speech_cache.py --prepared prepared/NEW_VERSION
--report reports/NEW_LINEAGE.json`. The latter supports `--resume` for a partial
metadata database and verifies existing rows rather than silently replacing them.
English G2P requires the official local NLTK resources under `.cache/nltk_data/`.
Dependencies are recorded in `requirements-data-repair.txt` and provenance.

Final verification: 48 regression tests passed, `pip check` reported no broken
requirements, 12 repaired Python files passed AST syntax checks, and
`git diff --check` passed. The final diagnostic checkpoint has the same SHA256
as the earlier successful run; all eight reload predictions remain identical.

## Remaining Boundaries

- Full-width MONA, joint speech/contrastive losses, CUDA and unified Lightning
  training still require integration and controlled qualification.
- Freeze model/decoder selection on development data before independent WER/CER,
  session-level uncertainty and final offline acceptance. No 7.3% WER claim is made.
- A compatible real EMG device is still unavailable. EPOC X is not a direct
  replacement for the existing EMG input contract. Replay must remain labeled.
- Causal preprocessing, real-device calibration, streaming text, audible local
  TTS, Linux/container deployment and end-to-end latency/reliability are scheduled
  roadmap work, not completed by this repair.

Original data, legacy caches, historical checkpoints and unrelated user edits
are preserved. No Git commit/push, full training run or device purchase occurred.
