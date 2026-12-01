# Week 1: confirmed silent-assistant bench

Run from the silent_speech2 repository root:

```powershell
.\.conda\mona_train\python.exe -m http.server 18743 --bind 127.0.0.1 --directory mona_runtime/web/assistant
```

Open http://127.0.0.1:18743/ on the same PC. Start turn, finish input, inspect the final text, then confirm. For a second turn, change the input to "Give me an example." before starting again. Discard interrupts the current turn; clear also forgets completed dialogue. Stop the local server with Ctrl+C.

This bench uses simulated MONA text events and a deterministic scripted provider, not raw EMG, a language model or a microphone. No API keys, network provider, local storage or GPU. The browser blocks outbound connections. Only an installed English voice marked local is eligible for playback; otherwise read the text. Playback is capped at 30 seconds and interrupted by the next turn. The existing research service remains unchanged.

The controller accepts a MONA schema-1 session/phrase/revision envelope but passes only the confirmed question and bounded completed-turn history to its provider. A partial, stale revision, abstention or unarmed event cannot send. Each confirmed request is fenced against late replies, limited to 12 seconds, and never retried automatically. The displayed timing measures confirmation to scripted reply, not model inference or acoustic latency.

**Verification.** Run `node --test tests/test_assistant_loop.cjs`. Eight tests cover lifecycle, negative paths and failure isolation. On November 17 the real Python TextCommitter's partial/final JSON also entered this controller successfully; an isolated browser completed the definition/example sequence with playback muted. No hardware accuracy or physical audio qualification is implied.

**Next gate.** Replace typed fixtures with recorded MONA replay events in a separate opt-in source, without running the old question-TTS path. Compare confirmed text and turn identities to the replay log. Then exercise one approved text-only local provider, measuring confirmed-to-first-answer and confirmed-to-playback separately, including timeout and interrupt. Preserve the mock as a regression baseline. See [Mandarin feasibility](MANDARIN_EMG_FEASIBILITY.md) for the parallel research track.
