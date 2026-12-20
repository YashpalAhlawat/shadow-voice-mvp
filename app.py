#!/usr/bin/env python3
"""Minimal local voice agent MVP (macOS, Apple Silicon).

Loop: push-to-talk -> STT (mlx-whisper) -> LLM (mlx-lm) -> tool (optional) -> TTS (macOS say)
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wav
import mlx_whisper
from mlx_lm import generate, load

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
NOTES_PATH = BASE_DIR / "notes.jsonl"
INPUT_WAV = BASE_DIR / "in.wav"
EVENTS_PATH = LOGS_DIR / "events.jsonl"

# Small/default models for a fast local MVP (downloaded on first run).
LLM_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
WHISPER_MODEL = "mlx-community/whisper-small-mlx"

SAMPLE_RATE = 16000
RECORD_SECONDS = 5
MAX_TOKENS = 220

SYSTEM_PROMPT = """You are a helpful local voice assistant.
Be brief and conversational (1-2 short sentences).

You can use tools. If a tool is needed, respond with ONLY a JSON object:
{"tool":"tool_name","args":{...}}
No markdown, no extra text.

Available tools:
- get_time(): get current local time
- add_note(text: string): save a note
- list_notes(limit: int = 5): list recent notes
- set_timer(seconds: int, label: string = "timer"): start a timer

Use tools when the user asks to remember something, list notes, asks for time, or asks for a timer.
After tool results are provided, reply to the user in plain text (not JSON).
If no tool is needed, reply in plain text.
"""


# ---------- Utilities ----------

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_event(event: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with EVENTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def speak(text: str) -> None:
    text = (text or "").strip()
    if not text:
        return
    # macOS built-in TTS. Keep it simple/reliable for MVP.
    subprocess.run(["say", text], check=False)


def run_llm(model: Any, tokenizer: Any, messages: list[dict[str, str]], max_tokens: int = MAX_TOKENS) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens).strip()


# ---------- Tools ----------

def tool_get_time() -> dict[str, Any]:
    now = datetime.now().astimezone()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "spoken": now.strftime("%A, %B %d, %I:%M %p").lstrip("0").replace(" 0", " "),
    }


def tool_add_note(text: str) -> dict[str, Any]:
    note = {"ts": now_iso(), "text": text.strip()}
    NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NOTES_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(note, ensure_ascii=False) + "\n")
    return {"ok": True, "saved": note}


def tool_list_notes(limit: int = 5) -> dict[str, Any]:
    if not NOTES_PATH.exists():
        return {"notes": [], "count": 0}
    lines = [ln for ln in NOTES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    notes = []
    for ln in lines[-max(1, min(limit, 20)):]:
        try:
            notes.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return {"notes": notes, "count": len(notes)}


def _timer_worker(seconds: int, label: str) -> None:
    time.sleep(seconds)
    msg = f"Timer done: {label}."
    print(f"\n[ timer] {msg}")
    speak(msg)


def tool_set_timer(seconds: int, label: str = "timer") -> dict[str, Any]:
    seconds = int(seconds)
    if seconds < 1 or seconds > 24 * 60 * 60:
        return {"ok": False, "error": "seconds must be between 1 and 86400"}
    label = (label or "timer").strip()[:60] or "timer"
    t = threading.Thread(target=_timer_worker, args=(seconds, label), daemon=True)
    t.start()
    return {"ok": True, "seconds": seconds, "label": label, "message": f"Timer set for {seconds} seconds"}


TOOLS = {
    "get_time": lambda args: tool_get_time(),
    "add_note": lambda args: tool_add_note(str(args.get("text", "")).strip()),
    "list_notes": lambda args: tool_list_notes(int(args.get("limit", 5))),
    "set_timer": lambda args: tool_set_timer(int(args.get("seconds", 0)), str(args.get("label", "timer"))),
}


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """Parse a tool call JSON object from model output. Returns None if not a tool call."""
    raw = text.strip()
    if not raw:
        return None

    # Direct JSON
    candidates = [raw]

    # JSON inside code fences or extra text
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.insert(0, fence.group(1).strip())

    if "{" in raw and "}" in raw:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            candidates.append(raw[start : end + 1].strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("args", {})
            if not isinstance(args, dict):
                args = {}
            return {"tool": obj["tool"], "args": args}
    return None


# ---------- Audio / STT ----------

def record_wav(path: Path, seconds: int = RECORD_SECONDS, sample_rate: int = SAMPLE_RATE) -> Path:
    print(f"\n[record] Listening for {seconds}s... speak now.")
    audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()
    wav.write(str(path), sample_rate, audio)
    return path


def transcribe_wav(path: Path) -> str:
    result = mlx_whisper.transcribe(str(path), path_or_hf_repo=WHISPER_MODEL)
    text = (result.get("text") or "").strip()
    # Whisper sometimes returns punctuation-only noise on silence.
    if re.fullmatch(r"[\s\.,!\?\-\"']*", text):
        return ""
    return text


# ---------- Agent turn ----------

def handle_user_text(model: Any, tokenizer: Any, messages: list[dict[str, str]], user_text: str) -> dict[str, Any]:
    turn_id = str(uuid.uuid4())[:8]
    t0 = time.perf_counter()

    messages.append({"role": "user", "content": user_text})
    llm_t0 = time.perf_counter()
    first = run_llm(model, tokenizer, messages)
    llm_t1 = time.perf_counter()

    tool_call = parse_tool_call(first)
    tool_result = None
    final_text = first

    if tool_call:
        name = tool_call["tool"]
        args = tool_call.get("args", {})
        fn = TOOLS.get(name)
        if fn is None:
            tool_result = {"ok": False, "error": f"unknown tool: {name}"}
        else:
            try:
                tool_result = fn(args)
            except Exception as e:
                tool_result = {"ok": False, "error": f"{type(e).__name__}: {e}"}

        # Feed tool result back for a natural spoken response.
        messages.append({"role": "assistant", "content": json.dumps(tool_call, ensure_ascii=False)})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Tool result (JSON): "
                    + json.dumps(tool_result, ensure_ascii=False)
                    + "\nRespond to the user in one short sentence. Plain text only."
                ),
            }
        )
        llm_t2 = time.perf_counter()
        final_text = run_llm(model, tokenizer, messages)
        llm_t3 = time.perf_counter()
        llm_ms = round((llm_t1 - llm_t0 + (llm_t3 - llm_t2)) * 1000)
    else:
        llm_ms = round((llm_t1 - llm_t0) * 1000)

    # Guard against model returning JSON as final answer.
    maybe_tool = parse_tool_call(final_text)
    if maybe_tool and not tool_call:
        final_text = "I can help with time, notes, and timers. What would you like?"
    elif maybe_tool and tool_call:
        # Fallback deterministic response if model still emitted JSON.
        if tool_call["tool"] == "get_time" and isinstance(tool_result, dict) and tool_result.get("spoken"):
            final_text = f"It's {tool_result['spoken']}."
        elif tool_call["tool"] == "add_note" and isinstance(tool_result, dict) and tool_result.get("ok"):
            final_text = "Saved your note."
        elif tool_call["tool"] == "list_notes" and isinstance(tool_result, dict):
            count = tool_result.get("count", 0)
            final_text = f"You have {count} recent note(s)."
        elif tool_call["tool"] == "set_timer" and isinstance(tool_result, dict) and tool_result.get("ok"):
            final_text = f"Timer set for {tool_result.get('seconds')} seconds."
        else:
            final_text = "Done."

    final_text = final_text.strip().strip('"')
    messages.append({"role": "assistant", "content": final_text})

    total_ms = round((time.perf_counter() - t0) * 1000)
    event = {
        "id": turn_id,
        "ts": now_iso(),
        "user_text": user_text,
        "assistant_text": final_text,
        "tool_call": tool_call,
        "tool_result": tool_result,
        "latency_ms": {"llm": llm_ms, "turn_total": total_ms},
    }
    log_event(event)
    return event


# ---------- Main ----------

def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading local models (first run may download)...")
    t0 = time.perf_counter()
    model, tokenizer = load(LLM_MODEL)
    load_ms = round((time.perf_counter() - t0) * 1000)
    print(f"LLM ready: {LLM_MODEL} ({load_ms} ms)")
    print(f"STT model: {WHISPER_MODEL}")
    print("Tools: get_time, add_note, list_notes, set_timer")
    print("Tip: say things like 'what time is it', 'remember to buy milk', 'list my notes', 'set a timer for 10 seconds'.")

    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    speak("Voice agent ready. Press enter to talk.")

    while True:
        try:
            cmd = input("\n[Enter=record, q=quit] > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if cmd in {"q", "quit", "exit"}:
            print("Bye.")
            break

        # Allow quick typed input for debugging
        if cmd.startswith("t:"):
            user_text = cmd[2:].strip()
        else:
            try:
                record_wav(INPUT_WAV, seconds=RECORD_SECONDS, sample_rate=SAMPLE_RATE)
            except Exception as e:
                print(f"[error] Recording failed: {e}")
                print("Check microphone permissions and PortAudio/sounddevice setup.")
                continue

            stt_t0 = time.perf_counter()
            try:
                user_text = transcribe_wav(INPUT_WAV)
            except Exception as e:
                print(f"[error] Transcription failed: {e}")
                continue
            stt_ms = round((time.perf_counter() - stt_t0) * 1000)
            print(f"[stt] ({stt_ms} ms) {user_text!r}")

        if not user_text:
            print("[info] No speech detected.")
            continue

        print(f"[you] {user_text}")
        try:
            event = handle_user_text(model, tokenizer, messages, user_text)
        except Exception as e:
            print(f"[error] Agent turn failed: {e}")
            continue

        reply = event["assistant_text"]
        tool_call = event.get("tool_call")
        if tool_call:
            print(f"[tool] {tool_call['tool']}({tool_call.get('args', {})}) -> {event.get('tool_result')}")
        print(f"[agent] {reply}")
        print(f"[latency] llm={event['latency_ms']['llm']}ms total={event['latency_ms']['turn_total']}ms")

        tts_t0 = time.perf_counter()
        try:
            speak(reply)
        except Exception as e:
            print(f"[warn] TTS failed: {e}")
        tts_ms = round((time.perf_counter() - tts_t0) * 1000)
        print(f"[tts] {tts_ms} ms")


if __name__ == "__main__":
    main()
