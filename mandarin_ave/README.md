# Mandarin EMG decoding on AVE-Speech

Research feasibility only. The question is whether Mandarin can be decoded from
facial EMG beyond picking one of a fixed list of sentences, and whether going
through a speech representation helps compared with decoding text units directly.

## Data

[AVE-Speech](https://huggingface.co/datasets/MML-Group/AVE-Speech) (CC BY-NC-SA 4.0):
100 speakers read 100 short Mandarin sentences ten times each, plus a silence
trial. Every trial is a fixed 2 s window with six bipolar EMG channels at 1000 Hz
and synchronized 44.1 kHz audio. Speech is **voiced**: these experiments do not
validate silent articulation or a deployable Mandarin assistant.

Only the EMG and audio modalities are used. Obtain authorized data separately
and follow the dataset's own terms; no recordings, prompt table, caches or
weights are redistributed here. The lip video is not used.

## Environment

Use Python 3.10 or newer with `requirements.txt`. Install matching PyTorch and
torchaudio builds for the intended CPU/CUDA environment. This module can reuse
the parent repository's Conda environment; it does not require a sibling clone
or an editable package installation. Dependency ranges are compatibility bounds,
not a lockfile for reproducing historical results.

Run commands below from `silent_speech2/mandarin_ave`. `-I` isolates Python's
import paths; it does not sandbox untrusted recordings. Only use trusted inputs.
Data and cache paths must be supplied explicitly so relocation cannot silently
select a different dataset. Replace the example paths with your authorized
local paths. These commands are examples, not an automatic experiment runner.

```powershell
$py = '..\.conda\mona_train\python.exe'  # or your environment's Python
$root = 'E:\authorized-data\AVE-Speech'
$cache = 'E:\authorized-data\AVE-Speech-cache'
$inputs = @('--cache', $cache, '--table', (Join-Path $root 'phonetic_transcription.xlsx'))
& $py -I scripts/build_cache.py --root $root --out $cache
& $py -I scripts/build_audio_cache.py --root $root --cache $cache
& $py -I scripts/run_experiment.py classify --name e0-classify-gru @inputs
& $py -I scripts/run_experiment.py ctc --name e1-units-gru --context gru @inputs
& $py -I scripts/run_experiment.py ctc --name e1-units-local4 --context local --local-blocks 4 @inputs
& $py -I scripts/run_experiment.py ctc --name a1-audio-units-local4 --input mel --context local @inputs
& $py -I scripts/run_experiment.py mel --name e2-mel-local4 --context local @inputs
```

The analysis, candidate-ranking and calibration commands also require `@inputs`.
Named saved models are read from this module's ignored `models/` directory;
existing checkpoints are not moved or implicitly discovered elsewhere.

### Source-only checks

These tests use synthetic inputs on CPU and require no dataset or checkpoint.
The real-corpus test is skipped unless `AVE_SENTENCE_TABLE` is explicitly set.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
Remove-Item Env:AVE_SENTENCE_TABLE -ErrorAction SilentlyContinue
& $py -I -B -m unittest discover -s tests -v
```

Each run writes `reports/<name>.json` plus a per-epoch `reports/<name>.progress.jsonl`,
and refuses to overwrite an existing report. Run one experiment at a time: the GPU
is shared with other projects.

## Experiments

| Name | Task | Question |
| --- | --- | --- |
| `e0-classify-*` | EMG -> 1 of 101 sentences | Is the closed-set data pipeline sound? |
| `e1-units-*` | EMG -> units, CTC | Can units be recognised in sentences absent from training? |
| `a1-audio-units-*` | audio -> units, same code | Control: can this corpus support that at all? |
| `e2-mel-*` | EMG -> log-mel, frame by frame | How much local acoustic information does EMG carry? |
| `e3-mel-*` | same, stricter scoring | Does that survive when timing cannot help? |
| `e4-units-*-melaux` | EMG -> units, mel as second target | Does a dense speech target help unit recognition? |
| `c1-cascade-*` | EMG -> mel -> audio unit recogniser | Does "decode to speech, then recognise" work in-corpus? |
| `s1-*-splice`, `s2-*-splice` | units with spliced training sentences | Does more sentence variety fix unseen sentences? |
| `x1-syllables` | saved unit models, scored per syllable | Is a syllable recognised in a sentence it never trained on? |

| `x2-candidates` | saved unit models, scoring candidates | How much is left beyond greedy decoding? |
| `x3-calibration` | saved EMG unit model, fine-tuned per new speaker | Can a new speaker use the model directly, and what do a few minutes of their data add? |

**Calibration.** `scripts/calibrate_speaker.py --name <new> --model <saved EMG ctc run>`
fine-tunes a copy of the model on each unseen speaker's first 1, 2 or 4 sessions
(trained sentences only) and scores that speaker's sessions 5-10. The learning
rate is chosen on the validation speakers.

**Candidate ranking.** All unit results above use greedy CTC decoding without a
language model. `scripts/rank_candidates.py --name <new> --models <saved ctc runs>`
scores candidate sentences by CTC likelihood instead: the right held-out sentence
against the other held-out sentences, against all 100 sentences, and each syllable
slot against the corpus' 140 syllables with the rest of the sentence given. The
last is an upper bound on what a rescoring stage could recover.

**Per-syllable breakdown.** `scripts/analyze_syllables.py --name <new> --models <saved ctc runs>`
needs no training. For each syllable of the held-out sentences it reports how
often all of its units are matched, grouped by how many training sentences
contain the syllable, next to two references: the same syllable inside trained
sentences, and a control that scores the reference against the model's outputs
for the *other* held-out sentences of the same speaker and session (what the
model's habits achieve without the right signal).

**Identification score for mel runs.** For a trial of one speaker, the candidates
are the true spectrograms of the cell's sentences from a *different* session of
that speaker; the right answer is the other take of the same sentence. Chance is
1 / number of sentences. The earlier same-trial version (`e2`) is inflated,
because EMG reveals when speech starts and the candidates start at different times.

**Splicing.** `--splice-ratio 1 --align-model a2-audio-units-local4` aligns every
training recording with the audio unit model, cuts it into syllables and joins
syllables from different recordings of the same speaker and session into new
random sentences (`src/mandarin_ave/splice.py`). The audio model emits a
syllable's units at the syllable's start, so each syllable is cut from 40 ms
before its first emitted frame to 40 ms before the next one's.

## Design

**Units.** Toneless initials and finals (59 in this corpus), e.g. `我饿了` ->
`w o e l e`. Tones are scored separately because facial EMG is not expected to
carry much pitch information.

**Splits.** Speakers follow the dataset: 1-70 train, 71-80 validation, 81-100
test. Twenty sentences are kept out of training, chosen so that each of their
units still occurs in at least three training sentences. For speakers in the
training set, each speaker's last session is also kept out. This gives four test
cells: seen or unseen speaker, crossed with seen or unseen sentence.

**Reference point for unseen sentences.** A model that only memorises training
sentences can at best answer with the closest one. Its unit error rate is
reported as `nearest_training_sentence_on_unseen`; a model must beat it to show
that it composes new sequences from units.

**Context.** `--context gru` sees the whole trial; `--context local` restricts
each frame's receptive field to a shorter window. This reduces long-context
access but does not prove that sentence identity cannot be learned.

## Integration boundary

This directory was imported from the standalone `mandarin_ave` research tree.
Model definitions, signal processing, split logic, losses and metrics are
unchanged. Integration changes require explicit input paths and make real-data
testing opt-in. Source-only checks do not revalidate the research results.
The original standalone folder and its local research artifacts are retained;
future code development should use this integrated directory to avoid divergence.

## Layout

```
src/mandarin_ave/   corpus.py (units, hold-out), data.py (cache, filtering),
                    model.py, metrics.py
scripts/            build_cache.py, build_audio_cache.py, run_experiment.py,
                    analyze_syllables.py, rank_candidates.py, calibrate_speaker.py
tests/              unit tests that need no recordings
reports/            one JSON per run
```
