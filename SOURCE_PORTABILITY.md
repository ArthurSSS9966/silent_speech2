# Source-only installation boundary

This repository contains the research software, not a snapshot of a configured
workstation. The EMG-to-text frontend, decoder, local assistant, evaluation
scripts and synthetic unit tests are separate from their runtime inputs.

- Supply your own authorized recordings, language resources and checkpoints.
  Do not expect a clone to contain a qualified model or a complete runnable demo.
- Install the appropriate requirements in an isolated environment. Check
  `runtime_paths.py` and pass explicit paths for the new machine rather than
  assuming existing workstation defaults resolve there.
- Evaluation scripts that expect a previously recorded manifest, report,
  local model cache, device-specific configuration or validated checkpoint
  will not run from a source-only clone. Do not bypass their validation gates.
- Historical training launchers are not setup instructions. Review the
  expected config, data, resource, hardware and authorization requirements
  before using them.

Do not add private assessments, project planning, experiment output, machine
settings or local credentials to make a test pass. Supply these separately in
the intended environment. A source snapshot does not qualify live hardware,
promote any recognition model, or reproduce previous research results.

## Mandarin research

The integrated [mandarin_ave](mandarin_ave/README.md) module contains the existing
AVE-Speech Mandarin research source and synthetic tests. It is independent of
the English MONA runtime: no Mandarin model is promoted to serving by this merge.
Data, caches, checkpoints, experiment outputs and private project planning are
not included. Pass explicit dataset/cache paths when running its research tools.
