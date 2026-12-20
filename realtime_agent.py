#!/usr/bin/env python3
"""Always-on local voice agent "Shadow" - entry point.

Run:
    python realtime_agent.py

Architecture lives in the `shadow` package:
    shadow/audio.py       bounded-memory VAD + WAV helpers
    shadow/text.py        wake word, command extraction, TTS chunking
    shadow/tools.py       deterministic tools/fast-intent routing (no LLM)
    shadow/tts.py         interruptible macOS `say` worker
    shadow/agent.py       STT + streaming LLM + conversation memory
    shadow/controller.py  always-on full-duplex conversation state machine
    shadow/ui.py          Tkinter UI

Backwards-compatible helpers are re-exported below for scripts and tests.
"""

from __future__ import annotations

from shadow.agent import ShadowAgent, TurnResult
from shadow.audio import VadSegmenter, read_wav_int16, write_wav_int16
from shadow.config import WAKE_WORD
from shadow.controller import ShadowController
from shadow.text import (
    contains_wake_word,
    extract_command_after_wake,
    normalize_text,
    split_for_tts,
    wake_match,
)
from shadow.tools import format_tool_response, route_canned, route_tool
from shadow.tts import TTSSpeaker
from shadow.ui import ShadowUI, main

# Older scripts referred to these names.
VoiceAgent = ShadowAgent

__all__ = [
    "ShadowAgent",
    "ShadowController",
    "ShadowUI",
    "TTSSpeaker",
    "TurnResult",
    "VadSegmenter",
    "VoiceAgent",
    "WAKE_WORD",
    "contains_wake_word",
    "extract_command_after_wake",
    "format_tool_response",
    "main",
    "normalize_text",
    "read_wav_int16",
    "route_canned",
    "route_tool",
    "split_for_tts",
    "wake_match",
    "write_wav_int16",
]

if __name__ == "__main__":
    main()
