"""Configuration for the Shadow voice agent.

All tunables can be overridden with environment variables so latency can be
tuned on a specific Mac without editing code.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


BASE_DIR = Path(__file__).resolve().parent.parent
LOGS_DIR = Path(os.getenv("SHADOW_LOG_DIR", str(BASE_DIR / "logs")))
EVENTS_PATH = LOGS_DIR / "events_realtime.jsonl"
NOTES_PATH = Path(os.getenv("SHADOW_NOTES_PATH", str(BASE_DIR / "notes.jsonl")))
SAMPLE_WAV = BASE_DIR / "sample_shadow_time.wav"

# Models (cached locally by mlx-whisper / mlx-lm on first use).
# whisper-base-mlx is ~50 ms per utterance on Apple Silicon and much more
# accurate than whisper-tiny for the wake word; tiny dropped "Shadow" often.
WHISPER_MODEL = os.getenv("SHADOW_WHISPER_MODEL", "mlx-community/whisper-base-mlx")
LLM_MODEL = os.getenv("SHADOW_LLM_MODEL", "mlx-community/Llama-3.2-3B-Instruct-4bit")
LLM_MAX_TOKENS = _env_int("SHADOW_LLM_MAX_TOKENS", 100)

# Audio capture / VAD.
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_MS = 30
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_MS / 1000)  # 480 samples
VAD_RMS_THRESHOLD = _env_float("SHADOW_VAD_THRESHOLD", 260.0)  # int16 RMS
SPEECH_START_BLOCKS = 3  # ~90 ms of speech starts an utterance
SILENCE_END_MS = _env_int("SHADOW_SILENCE_END_MS", 420)
MIN_UTTERANCE_MS = 250
MAX_UTTERANCE_MS = 15000
MAX_COMMAND_WAIT_MS = 8000  # after wake-word-only ("Shadow" ... pause)
FOLLOW_UP_WINDOW_MS = 6000  # follow-up without wake word after a reply
POST_TTS_GUARD_MS = 80  # ignore residual speaker echo after `say` ends

# Wake word.
WAKE_WORD = "shadow"
WAKE_ACK_ENABLED = os.getenv("SHADOW_WAKE_ACK", "0") == "1"

# TTS (`say`).
TTS_VOICE = os.getenv("SHADOW_TTS_VOICE") or None
TTS_RATE = _env_int("SHADOW_TTS_RATE", 190)  # words per minute; default ~175
TTS_BIN = os.getenv("SHADOW_SAY_BIN", "say")

# Conversation.
HISTORY_MAX_MESSAGES = 12  # excluding the system message

# Full-duplex / barge-in: while `say` is speaking, listen for speech that is
# clearly louder than the estimated speaker echo and interrupt immediately.
BARGE_IN_ENABLED = os.getenv("SHADOW_BARGE_IN", "1") != "0"
BARGE_IN_RATIO = _env_float("SHADOW_BARGE_IN_RATIO", 1.5)
BARGE_IN_MIN_RMS = _env_float("SHADOW_BARGE_IN_MIN_RMS", VAD_RMS_THRESHOLD * 1.7)
BARGE_IN_BLOCKS = _env_int("SHADOW_BARGE_IN_BLOCKS", 6)  # ~180 ms sustained
BARGE_IN_CALIBRATION_MS = _env_int("SHADOW_BARGE_IN_CALIBRATION_MS", 360)
BARGE_IN_CALIB_TIMEOUT_MS = _env_int("SHADOW_BARGE_IN_CALIB_TIMEOUT_MS", 2000)
# Never trust calibration louder than this (it is probably the user interrupting).
BARGE_IN_MAX_BASELINE_RMS = _env_float("SHADOW_BARGE_IN_MAX_BASELINE_RMS", 1800.0)
BARGE_IN_PREROLL_BLOCKS = 22  # ~660 ms kept so the command is not clipped

# Memory: load the 3B chat model only when a non-tool question needs it.
PRELOAD_LLM = os.getenv("SHADOW_PRELOAD_LLM", "0") == "1"
AUDIO_QUEUE_MAX_BLOCKS = 400  # ~12 s of audio; bounded so it can never grow

# TTS backend:
#   auto  -> prefer macOS `say` (natural voice), fall back to Chotu-TTS
#   chotu -> Chotu-TTS v0.3 (tiny 0.95 MB ONNX model, ~5 ms first chunk)
#   say   -> force macOS `say`
TTS_BACKEND = os.getenv("SHADOW_TTS_BACKEND", "auto")
CHOTU_VOICE = os.getenv("SHADOW_CHOTU_VOICE", "af_heart")
CHOTU_ONNX_MODEL = os.getenv("SHADOW_CHOTU_MODEL", "int8_mm")  # int8_mm | int8_all | fp32
TTS_VOLUME = _env_float("SHADOW_TTS_VOLUME", 1.0)
OUTPUT_DEVICE = os.getenv("SHADOW_OUTPUT_DEVICE") or None
