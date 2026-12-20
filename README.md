# Shadow — local always-on voice agent (macOS / Apple Silicon)

Shadow is a local, hands-free voice assistant with a small Tkinter UI. Click
**Start Always On**, say **"Shadow"** followed by a request, and Shadow
transcribes on-device, answers through deterministic tools or a local LLM, and
speaks back with macOS `say` (or the optional tiny Chotu-TTS neural voice) — in
real time, with barge-in so you can interrupt it just by talking.

Everything runs locally: `mlx-whisper` for speech recognition, `mlx-lm` for
chat, macOS `say` (or Chotu-TTS) for text-to-speech. No API keys, no network
calls at runtime (after the models are cached on first run).

## Features

- **Always-on mode** after clicking a button; mic stays listening until stopped.
- **Wake word "Shadow"** with tolerance for common Whisper mishearings
  (`Shado`, `Seto`, `Shadho`, `Shatter`, ...), while blocking real English
  words (`show`, `shall`, `sad`, ...).
- **Wake-only pause**: say just `"Shadow"`, pause, then give the command.
- **Wake-drop recovery**: if Whisper drops the leading "Shadow" on a clear
  deterministic command (e.g. `"What is your time?"` or `"in the time"`), the
  command is still answered immediately via the tool fast path.
- **Natural follow-ups**: for a few seconds after a reply you can answer
  without repeating the wake word.
- **Deterministic fast path** for time/date, notes, timers and short small
  talk — no LLM load or generation delay on these turns.
- **Streaming LLM chat** for everything else: sentences are sent to TTS as
  soon as they are ready.
- **Pluggable TTS**: natural macOS `say` by default; optional tiny
  [Chotu-TTS v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3) backend
  (~1 MB ONNX, ~5 ms first audio chunk, 8 voices) when you want minimum
  latency/memory or are off macOS. Select with `SHADOW_TTS_BACKEND`.
- **Full-duplex barge-in**: start talking while Shadow is speaking and the
  current `say` process is killed immediately, your interrupting command is
  captured from a pre-roll buffer, and answered.
- **Memory-bounded by design**: one reusable VAD buffer, bounded audio queue,
  capped conversation history, lazy LLM loading, and MLX cache release after
  each turn.
- **Verification harness** that feeds real synthesized speech through the whole
  pipeline and checks the TTS output, including barge-in (`verify_e2e.py`).
- **JSONL event log** at `logs/events_realtime.jsonl`.

## Setup

Requires macOS on Apple Silicon with Python 3.10+.

```bash
cd voice-mvp
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Also install `ffmpeg` (used by Whisper on some paths) and, if `sounddevice`
cannot find PortAudio:

```bash
brew install ffmpeg portaudio
```

The first run downloads `mlx-community/whisper-base-mlx` (~150 MB) and, the
first time you ask a non-tool question, `mlx-community/Llama-3.2-3B-Instruct-4bit`
(~1.8 GB). Both are cached locally by Hugging Face/MLX.

`requirements.txt` also installs the lightweight Chotu-TTS ONNX stack
(espeak G2P only — no torch/spacy). On first boot the Chotu model/voice files
 (~1 MB) are fetched from Hugging Face and cached; `say` always works offline
without this backend.

## Run the UI

```bash
source .venv/bin/activate
python realtime_agent.py
```

1. Wait for `Speech recognition ready. Click 'Start Always On'.`
2. Click **Start Always On**.
3. Say **"Shadow, what time is it?"** (or try the requests below).
4. Shadow replies through your default macOS output device.

Try:

- `Shadow, what time is it?` / `Shadow, what's the date?` — instant, no LLM
- `Shadow, remember to buy milk` — saves a note (`notes.jsonl`)
- `Shadow, list my notes`
- `Shadow, set a timer for 10 seconds`
- `Shadow, what can you do?` — instant canned reply
- `Shadow, tell me a quick joke` — lazy-loads the LLM once, then streams
- While Shadow is speaking, simply start talking to interrupt it; the new
  request is answered right away.
- `Shadow` (pause) `what time is it?`

UI buttons: **Start Always On**, **Stop**, **Interrupt Speech**, **Test Voice**,
**Simulate 'Shadow' Command** (replays the bundled sample
`sample_shadow_time.wav` through the same pipeline), and a text box to send a
typed command. The **Require wake word** checkbox switches to open-conversation
mode (off by default).

## Architecture

```text
voice-mvp/
├── realtime_agent.py      thin entry point (+ backwards-compatible exports)
├── verify_e2e.py          end-to-end verification harness
├── shadow/
│   ├── config.py          tunables (env-overridable)
│   ├── text.py            normalization, wake word, command extraction, TTS chunking
│   ├── audio.py           memory-bounded energy VAD + WAV helpers
│   ├── tools.py           time/notes/timers, fast intent routing, canned replies
│   ├── tts.py             interruptible `say` worker + optional Chotu-TTS ONNX speaker
│   ├── agent.py           STT, streaming LLM, conversation history, event log
│   ├── controller.py      always-on full-duplex state machine
│   └── ui.py              Tkinter UI
├── sample_shadow_time.wav cached fixture for Simulate (auto-generated if missing)
└── app.py                 original push-to-talk prototype (kept for reference)
```

### Turn flow

1. **Listener thread** consumes 30 ms mic blocks from a bounded queue and runs
   an energy VAD with a 15 s reusable buffer.
2. An utterance is transcribed by `mlx-whisper` on the **worker thread**.
3. Wake word / follow-up / wake-only logic decides whether to handle it.
4. Routing:
   - deterministic tool call (`get_time`, `add_note`, `list_notes`,
     `set_timer`) → executed in-process, typically < 1 ms;
   - canned small talk → instant reply;
   - anything else → lazy-load LLM, stream tokens, split at sentence
     boundaries, and queue TTS chunks immediately.
5. **TTS thread** plays chunks through the configured backend:
   - `say` (default): one chunk per process; `stop()` kills the running
     `say` immediately and clears the queue.
   - `chotu` (optional): streams synthetic audio through a `sounddevice`
     output stream; `stop()` aborts and closes the stream immediately.
   In both cases interruption is immediate and the pre-roll replay keeps the
   start of your interrupting command.
6. After speaking, a short echo guard runs, then a follow-up window opens
   during which no wake word is needed.

### Barge-in (full duplex without hardware echo cancellation)

While Shadow speaks, the listener keeps reading mic blocks:

- The first ~360 ms of active sound calibrates the speaker echo level using a
  median-based estimate, capped so loud user speech cannot raise the threshold
  out of reach.
- Barge-in triggers only after ~180 ms of sustained sound louder than both the
  minimum threshold and the learned echo level.
- On trigger, the turn epoch is bumped (cancelling LLM streaming/TTS wait), the
  `say` process is killed, and up to ~660 ms of buffered audio is replayed into
  the VAD so the start of the interrupting command is not lost.

Because this is level-based (no AEC API is used), very loud speakers or quiet
voices may need tuning; see tunables below.

## TTS backends

Shadow supports two interchangeable local backends:

| Backend | How to select | Strengths | Tradeoffs |
| --- | --- | --- | --- |
| macOS `say` (default) | `SHADOW_TTS_BACKEND=say` or `auto` | Most natural built-in voices, zero model/memory overhead, robust | macOS-only, per-sentence process, no mid-sentence streaming |
| Chotu-TTS v0.3 | `SHADOW_TTS_BACKEND=chotu` | ~1 MB ONNX model, ~5 ms first chunk, streams audio, CPU-friendly | Smaller/robotic voice; espeak G2P pronunciation quirks; extra optional deps |

`auto` (the default) uses macOS `say` when available and falls back to Chotu
when `say` is missing. Pick a Chotu voice with `SHADOW_CHOTU_VOICE`
(`af_heart`, `af_bella`, `af_nicole`, `am_adam`, `am_fenrir`, `am_michael`,
`bf_emma`, `bm_lewis`).

Measured on Apple Silicon (Chotu-TTS warmup + synthesis):

- model load + primer: ~1.1–1.2 s at boot
- first audio chunk: **~5 ms**, full 4.1 s sentence synthesized in **~30 ms**
- Whisper transcribes the synthesized reply intelligibly
- interruption aborts the active stream in <1 ms
- verifier peak RSS (without LLM): ~650 MB; with LLM loaded: ~2–2.7 GB

## Verification

The harness synthesizes speech with macOS `say`, feeds it through the real
controller/agent/TTS pipeline using a recording `say` shim, and asserts the
spoken replies, timings, and barge-in behavior. It also exercises the optional
Chotu-TTS backend with a capturing output stream (streaming latency,
intelligibility via Whisper, clean teardown, and instant stream abort).

```bash
source .venv/bin/activate
python verify_e2e.py            # full suite (loads LLM once)
python verify_e2e.py --no-llm   # skip LLM + barge-in scenarios (fast)
python verify_e2e.py --keep     # keep generated fixtures and logs
```

Covered scenarios: wake + time fast path, misheard wake + phrasing, garbled
`"Shadow in the time."`, follow-up window, wake-word-required outside
follow-up, dropped-wake deterministic recovery, wake-only then command, notes
save/list, 1-second timer announcement, lazy LLM load + streaming joke,
simulated speaker echo not self-interrupting, barge-in killing TTS mid-reply
and answering the interrupting command, real `say` synthesis, and Chotu-TTS
streaming/interruption.

Last full run on Apple Silicon: **45/45 checks passed** (36 checks in `--no-llm`),
STT ~55–90 ms, fast-path thinking ~0.3 ms, ~0.8–1.2 s wall from feed to TTS
completion (mostly synthetic fixture playback), first LLM question (including
one-time model load) ~2.4–4.5 s, peak RSS ~1.9–2.7 GB with the LLM loaded.

## Tunables (environment variables)

| Variable | Default | Purpose |
| --- | --- | --- |
| `SHADOW_WHISPER_MODEL` | `mlx-community/whisper-base-mlx` | STT model |
| `SHADOW_LLM_MODEL` | `mlx-community/Llama-3.2-3B-Instruct-4bit` | chat model |
| `SHADOW_LLM_MAX_TOKENS` | `100` | max reply tokens |
| `SHADOW_PRELOAD_LLM` | `0` | `1` loads the chat model at startup |
| `SHADOW_VAD_THRESHOLD` | `260` | int16 RMS speech threshold |
| `SHADOW_SILENCE_END_MS` | `420` | end-of-utterance silence |
| `SHADOW_BARGE_IN` | `1` | `0` disables voice barge-in |
| `SHADOW_BARGE_IN_MIN_RMS` | `442` | minimum RMS to interrupt |
| `SHADOW_BARGE_IN_RATIO` | `1.5` | threshold vs. learned echo level |
| `SHADOW_BARGE_IN_MAX_BASELINE_RMS` | `1800` | cap on learned echo level |
| `SHADOW_BARGE_IN_BLOCKS` | `6` | sustained blocks (~180 ms) to interrupt |
| `SHADOW_BARGE_IN_CALIBRATION_MS` | `360` | active-speech echo calibration |
| `SHADOW_WAKE_ACK` | `0` | `1` says "Yes?" on wake-only |
| `SHADOW_TTS_BACKEND` | `auto` | `auto` (prefer `say`) \| `say` \| `chotu` |
| `SHADOW_TTS_VOICE` | system default | macOS `say` voice name |
| `SHADOW_TTS_RATE` | `190` | words per minute |
| `SHADOW_CHOTU_VOICE` | `af_heart` | Chotu-TTS voice |
| `SHADOW_CHOTU_MODEL` | `int8_mm` | Chotu ONNX model (`int8_mm` \| `int8_all` \| `fp32`) |
| `SHADOW_TTS_VOLUME` | `1.0` | Chotu playback gain (0–2) |
| `SHADOW_OUTPUT_DEVICE` | system default | sounddevice output device index (Chotu) |
| `SHADOW_LOG_DIR` | `voice-mvp/logs` | event log directory |
| `SHADOW_NOTES_PATH` | `voice-mvp/notes.jsonl` | notes file |

All settings live in `shadow/config.py`.

## Troubleshooting

- **No reply to "Shadow ..."** — check the log line `[heard ...]` in the UI or
  `logs/events_realtime.jsonl`. If the wake word is transcribed as a different
  word, add it to `WAKE_ALIASES` in `shadow/text.py`.
- **Shadow interrupts itself while speaking** — reduce output volume or
  increase `SHADOW_BARGE_IN_RATIO` / `SHADOW_BARGE_IN_MIN_RMS`; as a fallback
  set `SHADOW_BARGE_IN=0` and use the **Interrupt Speech** button.
- **Barge-in doesn't trigger** — speak a bit louder/closer, or lower
  `SHADOW_BARGE_IN_RATIO` / `SHADOW_BARGE_IN_MIN_RMS`.
- **No sound from Test Voice** — check macOS output device/volume; Test Voice
  bypasses the mic/STT and only exercises TTS.
- **Mic error on Start** — grant Terminal/Python microphone permission in
  System Settings → Privacy & Security → Microphone, and install `portaudio`.

## Notes

- Logs (`logs/*.jsonl`) and notes (`notes.jsonl`) are gitignored.
- `verify_e2e.py` uses macOS `say`, `afconvert`, and pure-Python WAV I/O.
- Wake word selection was benchmarked against a synthesized corpus across
  voices: `whisper-base-mlx` without an initial prompt gave the best
  recall/false-positive tradeoff; prompting was rejected because it produced
  `"Shadow."` on silence.
