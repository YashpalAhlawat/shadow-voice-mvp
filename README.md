# Voice MVP (Shadow)

Local macOS voice agent (Apple Silicon) with an always-on UI mode.

## What this version does
- **UI button:** click **Start Always On** to keep the mic listening.
- **Wake word:** say **"Shadow"** (e.g. `Shadow, what time is it?`).
- **Flow:** wake word -> STT (`mlx-whisper`) -> LLM/tools (`mlx-lm`) -> TTS (`macOS say`).
- **Actions/tools:** `get_time`, `add_note`, `list_notes`, `set_timer`.
- **Conversation memory:** keeps recent turns in-session.
- **Barge-in:** if you start speaking while Shadow is talking, playback is interrupted.
- **Follow-up window:** after a reply, you can speak a follow-up for a few seconds without repeating the wake word.
- **Logs:** `logs/events_realtime.jsonl`.

## Setup

```bash
cd /Users/yashpal/Desktop/projects/ml-exploration/voice-mvp
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Also install ffmpeg (required by Whisper audio loading on some paths / generally useful):

```bash
brew install ffmpeg
```

> If `sounddevice` fails, install PortAudio: `brew install portaudio` then reinstall requirements.

## Run (Always-on UI)

```bash
cd /Users/yashpal/Desktop/projects/ml-exploration/voice-mvp
source .venv/bin/activate
python realtime_agent.py
```

When the window opens:
1. Wait for status to show models are ready.
2. Click **Start Always On**.
3. Say: **"Shadow, what time is it?"**
4. Try:
   - "Shadow, remember to buy milk"
   - "Shadow, list my notes"
   - "Shadow, set a timer for 10 seconds"
   - "Shadow, tell me a quick joke"
   - After it replies, say a follow-up like "what did I just ask you to remember?" (within a few seconds)

You can also say **"Shadow"**, pause, then give the command.

## Latency notes
This is a local MVP optimized for lower latency (not cloud realtime speech-to-speech).

Current optimizations:
- Faster VAD end-of-turn (`SILENCE_END_MS` lowered)
- Deterministic fast path for core commands (time/notes/timer) = no LLM delay for those actions
- Streaming LLM text for general chat (starts speaking early)
- Whisper tiny model by default for speed (`WHISPER_MODEL` in `realtime_agent.py`)
- STT warmup on startup

Tuning knobs in `realtime_agent.py`:
- `WHISPER_MODEL` (`tiny` faster, `small` more accurate)
- `SILENCE_END_MS` (lower = faster, but may cut you off)
- `VAD_RMS_THRESHOLD` (raise in noisy rooms, lower if it misses speech)

## Files
- `realtime_agent.py` — always-on wake-word UI agent (main)
- `app.py` — earlier push-to-talk CLI MVP
- `logs/events_realtime.jsonl` — runtime event log

## Smoke test (no microphone)
```bash
cd /Users/yashpal/Desktop/projects/ml-exploration/voice-mvp
source .venv/bin/activate
say -o /tmp/shadow_time.aiff "Shadow, what time is it?"
afconvert /tmp/shadow_time.aiff /tmp/shadow_time.wav -d LEI16@16000 -c 1
python - <<'PY'
from realtime_agent import VoiceAgent, extract_command_after_wake
import mlx_whisper
agent = VoiceAgent(on_status=print, on_timer_done=print)
agent.load()
heard = mlx_whisper.transcribe('/tmp/shadow_time.wav', path_or_hf_repo='mlx-community/whisper-tiny-mlx', language='en').get('text','').strip()
print('heard=', heard)
cmd = extract_command_after_wake(heard)
print('cmd=', cmd)
print(agent.respond(cmd))
PY
```
