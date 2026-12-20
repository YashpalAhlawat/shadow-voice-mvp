#!/usr/bin/env python3
"""
Always-on voice agent MVP ("Shadow").

- Click "Start Always On" in UI: mic starts listening continuously.
- Wake word: "Shadow" (e.g. "Shadow, what's the time?")
- After wake word: STT transcribes command, LLM+tools decide action, TTS speaks reply.
- Keeps conversation context for a more natural back-and-forth.

Run:
  python realtime_agent.py

Notes:
  - First run downloads MLX Whisper/LLM models.
  - Requires macOS microphone permission for the terminal/python app.
"""

from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import scipy.io.wavfile as wav
import sounddevice as sd
import tkinter as tk
from tkinter import scrolledtext

import mlx.core as mx
import mlx_whisper
from mlx_lm import generate, load, stream_generate
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = Path(__file__).resolve().parent
LOGS_DIR = BASE_DIR / "logs"
NOTES_PATH = BASE_DIR / "notes.jsonl"
TMP_WAV = BASE_DIR / "utterance.wav"
EVENTS_PATH = LOGS_DIR / "events_realtime.jsonl"

LLM_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
WHISPER_MODEL = "mlx-community/whisper-tiny-mlx"  # faster; change to whisper-small-mlx for accuracy

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_MS = 30
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_MS / 1000)  # 480 samples
VAD_RMS_THRESHOLD = 260.0  # int16 RMS; raise if noisy, lower if mic is quiet
SPEECH_START_BLOCKS = 3    # ~90ms speech to trigger
SILENCE_END_MS = 450       # silence to end utterance (lower = faster response)
MIN_UTTERANCE_MS = 250
MAX_UTTERANCE_MS = 15000
MAX_COMMAND_WAIT_MS = 8000  # after wake-word-only prompt
FOLLOW_UP_WINDOW_MS = 6000  # allow follow-up without wake word after reply
WAKE_ACK_ENABLED = False  # skip 'Yes?' for faster turn-taking

WAKE_WORD = "shadow"
WAKE_ALIASES = [
    "shadow", "shado", "shadou", "shallow", "chadow", "shadoe",
    "seto", "shadho", "shaddo", "shadoh", "sado", "shadda", "shadoo",
    "shada", "shadaw", "shadha", "chedo", "sharrow",
]  # light mishear tolerance for Whisper variants

SYSTEM_PROMPT = """You are Shadow, a helpful voice assistant having a real-time spoken conversation.
Be concise, natural, and conversational (1-3 short sentences). No markdown.

You can use tools. If a tool is needed, respond with ONLY a JSON object:
{"tool":"tool_name","args":{...}}
No extra text.

Available tools:
- get_time(): get current local time
- add_note(text: string): save a note the user asked to remember
- list_notes(limit: int = 5): list recent notes
- set_timer(seconds: int, label: string = "timer"): start a background timer

Rules:
- Use tools when needed.
- After a tool result is given to you, answer the user in plain conversational text.
- If user says something unclear, ask a short clarifying question.
- Do not mention tools/JSON to the user.
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_event(event: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with EVENTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_wake_word(text: str) -> bool:
    n = normalize_text(text)
    if not n:
        return False
    # word boundary match for wake aliases
    for alias in WAKE_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", n):
            return True
    # common STT variants
    if "hey shadow" in n:
        return True
    # fuzzy: first token or any token sounds like shadow (handles Seto/Shadho/etc.)
    for tok in n.split():
        if _sounds_like_shadow(tok):
            return True
    return False


def extract_command_after_wake(text: str) -> str:
    """Return command text after wake word, or empty string if wake-only."""
    raw = text.strip()
    n = normalize_text(raw)
    # remove common leading phrases (include common mishearings)
    alias_pat = "|".join(re.escape(a) for a in WAKE_ALIASES)
    patterns = [
        rf"^(?:hey\s+)?(?:{alias_pat})\s*[,\:\-]?\s*",
        rf"^(?:hi|hello|ok|okay)\s+(?:{alias_pat})\s*[,\:\-]?\s*",
    ]
    for pat in patterns:
        m = re.search(pat, n)
        if m:
            remainder = n[m.end():].strip()
            return remainder
    # fallback: if wake word appears later, take text after it
    for alias in WAKE_ALIASES:
        idx = n.find(alias)
        if idx != -1:
            remainder = n[idx + len(alias):].strip(" ,:-")
            return remainder
    # final fallback: if first token is close to "shadow", drop it
    parts = n.split(" ", 1)
    if parts and _sounds_like_shadow(parts[0]):
        return parts[1].strip() if len(parts) > 1 else ""
    return ""


def _sounds_like_shadow(token: str) -> bool:
    t = normalize_text(token).replace("'", "")
    if not t:
        return False
    if t in WAKE_ALIASES:
        return True
    # common real word that is NOT the wake word
    if t in {"set", "said", "sad", "shed", "chat", "shall", "shut", "shot", "show"}:
        return False
    # simple phonetic-ish heuristics for "shadow" mishears
    if t.startswith(("shad", "shod", "shedo", "chado", "sado", "sedo", "seto", "shud")):
        return len(t) <= 7
    # consonant skeleton similarity (sh d w)
    consonants = re.sub(r"[aeiou]+", "", t)
    return consonants in {"shdw", "shd", "sht", "std", "chdw", "stdw"}


def split_for_tts(text: str) -> list[str]:
    text = " ".join((text or "").split()).strip()
    if not text:
        return []
    # split into sentence-ish chunks for faster first audio
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    buf = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if not buf:
            buf = p
        elif len(buf) < 120:
            buf = buf + " " + p
        else:
            out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    return out


def _looks_like_hallucination(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    low = normalize_text(t)
    if not low:
        return True
    # common whisper noise/hallucination fragments
    bad_phrases = [
        "thank you for watching", "thanks for watching", "subtitles by", "bye bye",
        "you you you", "be be be", "be sir be sir", "i i i"
    ]
    if any(p in low for p in bad_phrases):
        return True
    # repeated token loops
    words = [w for w in re.split(r"\s+", low) if w]
    if len(words) >= 6:
        uniq = len(set(words))
        if uniq <= max(2, len(words) // 4):
            return True
        # same short token repeated many times
        counts = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        if max(counts.values()) >= max(6, len(words) * 0.6):
            return True
    # too little alphabetic content
    letters = sum(ch.isalpha() for ch in t)
    if letters < 3:
        return True
    return False


class TTSSpeaker:
    """Simple queued TTS with interrupt support (macOS `say`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._speaking = False
        self._q: "queue.Queue[str]" = queue.Queue()
        self._stop_flag = threading.Event()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking or not self._q.empty()

    def stop(self) -> None:
        self._stop_flag.set()
        # clear queued utterances
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        with self._lock:
            proc = self._proc
            self._proc = None
            self._speaking = False
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def speak(self, text: str, should_stop: Optional[Callable[[], bool]] = None) -> None:
        """Queue text for speech and return immediately."""
        for chunk in split_for_tts(text):
            if should_stop and should_stop():
                break
            self._stop_flag.clear()
            self._q.put(chunk)

    def speak_blocking(self, text: str, should_stop: Optional[Callable[[], bool]] = None) -> None:
        self.speak(text, should_stop=should_stop)
        # wait for queue to drain
        while self.is_speaking:
            if should_stop and should_stop():
                self.stop()
                break
            time.sleep(0.05)

    def _run(self) -> None:
        while True:
            chunk = self._q.get()
            if self._stop_flag.is_set():
                continue
            with self._lock:
                self._speaking = True
            try:
                proc = subprocess.Popen(["say", chunk])
                with self._lock:
                    self._proc = proc
                while proc.poll() is None:
                    if self._stop_flag.is_set():
                        try:
                            proc.terminate()
                            proc.wait(timeout=0.3)
                        except Exception:
                            try:
                                proc.kill()
                            except Exception:
                                pass
                        break
                    time.sleep(0.03)
            finally:
                with self._lock:
                    self._proc = None
                    # speaking remains true if more items queued
                    self._speaking = False


# ---------- Tools / Agent ----------

def tool_get_time() -> dict[str, Any]:
    now = datetime.now().astimezone()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "spoken": now.strftime("%I:%M %p").lstrip("0"),
        "day": now.strftime("%A, %B %d"),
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
    for ln in lines[-max(1, min(int(limit), 20)):]:
        try:
            notes.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return {"notes": notes, "count": len(notes)}


def _timer_worker(seconds: int, label: str, on_done: Callable[[str], None]) -> None:
    time.sleep(seconds)
    on_done(f"Timer done{': ' + label if label and label != 'timer' else ''}.")


def tool_set_timer(seconds: int, label: str, on_done: Callable[[str], None]) -> dict[str, Any]:
    seconds = int(seconds)
    if seconds < 1 or seconds > 24 * 60 * 60:
        return {"ok": False, "error": "seconds must be between 1 and 86400"}
    label = (label or "timer").strip()[:60] or "timer"
    t = threading.Thread(target=_timer_worker, args=(seconds, label, on_done), daemon=True)
    t.start()
    return {"ok": True, "seconds": seconds, "label": label}


class VoiceAgent:
    def __init__(self, on_status: Callable[[str], None], on_timer_done: Callable[[str], None]):
        self.on_status = on_status
        self.on_timer_done = on_timer_done
        self.model = None
        self.tokenizer = None
        self.messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.lock = threading.Lock()

    def load(self) -> None:
        self.on_status("Loading LLM model...")
        t0 = time.perf_counter()
        self.model, self.tokenizer = load(LLM_MODEL)
        ms = round((time.perf_counter() - t0) * 1000)
        self.on_status(f"LLM ready ({ms} ms). Loading STT model {WHISPER_MODEL}...")
        # Warm up STT so first real utterance is fast.
        try:
            t1 = time.perf_counter()
            self._ensure_mlx()
            silent = np.zeros(SAMPLE_RATE, dtype=np.float32)  # 1s silence
            mlx_whisper.transcribe(
                silent,
                path_or_hf_repo=WHISPER_MODEL,
                language="en",
                condition_on_previous_text=False,
                temperature=0.0,
            )
            stt_ms = round((time.perf_counter() - t1) * 1000)
            self.on_status(f"Ready. LLM loaded ({ms} ms), STT warmed ({stt_ms} ms). Click 'Start Always On'.")
        except Exception as e:
            self.on_status(f"LLM ready ({ms} ms). STT warmup failed: {e}. You can still try Start.")

    def _run_llm(self, messages: list[dict[str, str]], max_tokens: int = 120) -> str:
        assert self.model is not None and self.tokenizer is not None
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens).strip()

    def _stream_llm(self, messages: list[dict[str, str]], max_tokens: int = 120):
        assert self.model is not None and self.tokenizer is not None
        self._ensure_mlx()
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for resp in stream_generate(self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens):
            text = getattr(resp, "text", "")
            if text:
                yield text

    def _parse_tool_call(self, text: str) -> dict[str, Any] | None:
        raw = (text or "").strip()
        if not raw:
            return None
        candidates = [raw]
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            candidates.insert(0, fence.group(1).strip())
        if "{" in raw and "}" in raw:
            s, e = raw.find("{"), raw.rfind("}")
            if e > s:
                candidates.append(raw[s : e + 1])
        for c in candidates:
            try:
                obj = json.loads(c)
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                args = obj.get("args", {})
                if not isinstance(args, dict):
                    args = {}
                return {"tool": obj["tool"], "args": args}
        return None

    def _exec_tool(self, call: dict[str, Any]) -> dict[str, Any]:
        name = call["tool"]
        args = call.get("args", {})
        try:
            if name == "get_time":
                return tool_get_time()
            if name == "add_note":
                return tool_add_note(str(args.get("text", "")).strip())
            if name == "list_notes":
                return tool_list_notes(int(args.get("limit", 5)))
            if name == "set_timer":
                return tool_set_timer(int(args.get("seconds", 0)), str(args.get("label", "timer")), self.on_timer_done)
            return {"ok": False, "error": f"unknown tool: {name}"}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _rule_tool(self, user_text: str) -> dict[str, Any] | None:
        """Deterministic tool routing for core MVP intents (more reliable than small-model JSON)."""
        n = normalize_text(user_text)
        # time
        if re.search(r"\b(what time|current time|time is it|what s the time)\b", n):
            return {"tool": "get_time", "args": {}}
        # list notes
        if re.search(r"\b(list|show|read|what are)\b.*\b(notes|note|reminders)\b", n) or re.search(r"\bmy notes\b", n):
            return {"tool": "list_notes", "args": {"limit": 5}}
        # add note / remember
        m = re.search(r"\b(?:remember|remind me|note|save a note|add a note)\b(?:\s+(?:that|to))?\s+(.+)", user_text, flags=re.IGNORECASE)
        if m:
            text = m.group(1).strip().strip(".!?")
            if text:
                return {"tool": "add_note", "args": {"text": text}}
        if re.search(r"\bremember this\b", n):
            return {"tool": "add_note", "args": {"text": user_text.strip()}}
        # timer
        if re.search(r"\b(timer|set a timer|remind me in)\b", n):
            total_seconds = 0
            for val, unit in re.findall(r"(\d+)\s*(hour|hours|hr|hrs|minute|minutes|min|mins|second|seconds|sec|secs)\b", n):
                v = int(val)
                if unit.startswith("hour") or unit.startswith("hr"):
                    total_seconds += v * 3600
                elif unit.startswith("min"):
                    total_seconds += v * 60
                else:
                    total_seconds += v
            if total_seconds == 0:
                m2 = re.search(r"\b(\d+)\b", n)
                if m2:
                    total_seconds = int(m2.group(1))
            if total_seconds > 0:
                # label after "for ..." but not the duration itself
                label = "timer"
                lm = re.search(r"\bfor\s+(?:a\s+)?(.+)$", user_text, flags=re.IGNORECASE)
                if lm:
                    cand = lm.group(1).strip().strip('.!?')
                    # if it's just the duration, keep generic label
                    if not re.fullmatch(r"(?i)\d+\s*(hour|hours|hr|hrs|minute|minutes|min|mins|second|seconds|sec|secs)\b", cand):
                        label = cand[:50]
                return {"tool": "set_timer", "args": {"seconds": total_seconds, "label": label}}
        return None

    def _ensure_mlx(self) -> None:
        # MLX streams can be thread-local; make sure this thread has one.
        try:
            mx.set_default_device(mx.gpu)
            mx.synchronize()
        except Exception:
            pass

    def transcribe(self, audio_int16: np.ndarray) -> str:
        self._ensure_mlx()
        # Pass float32 audio directly (no temp wav) for lower latency.
        audio = audio_int16.astype(np.float32) / 32768.0
        result = mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=WHISPER_MODEL,
            language="en",
            condition_on_previous_text=False,
            temperature=0.0,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.2,
            hallucination_silence_threshold=0.2,
        )
        text = (result.get("text") or "").strip()
        if re.fullmatch(r"[\s\.,!\?\-\"'\-]*", text):
            return ""
        # Filter obvious hallucination loops / junk
        if _looks_like_hallucination(text):
            return ""
        return text

    def respond(self, user_text: str) -> dict[str, Any]:
        turn_id = str(uuid.uuid4())[:8]
        t0 = time.perf_counter()
        with self.lock:
            self.messages.append({"role": "user", "content": user_text})
            # keep context bounded
            if len(self.messages) > 14:
                self.messages = [self.messages[0]] + self.messages[-12:]

            # Fast deterministic path for common actions (low latency + reliable)
            tool_call = self._rule_tool(user_text)
            tool_result = None
            final_text = ""

            if tool_call:
                tool_result = self._exec_tool(tool_call)
                final_text = self._response_from_tool(tool_call, tool_result)
            else:
                # LLM path for conversational/general requests
                first = self._run_llm(self.messages, max_tokens=120)
                parsed = self._parse_tool_call(first)
                if parsed:
                    tool_call = parsed
                    tool_result = self._exec_tool(tool_call)
                    final_text = self._response_from_tool(tool_call, tool_result)
                else:
                    final_text = first
                    maybe = self._parse_tool_call(final_text)
                    if maybe:
                        final_text = "Sorry, I missed that. Could you say it again?"

            final_text = " ".join((final_text or "").replace("\n", " ").split()).strip().strip('"')
            if not final_text:
                final_text = "I'm here."
            self.messages.append({"role": "assistant", "content": final_text})
            if len(self.messages) > 14:
                self.messages = [self.messages[0]] + self.messages[-12:]

        event = {
            "id": turn_id,
            "ts": now_iso(),
            "user_text": user_text,
            "assistant_text": final_text,
            "tool_call": tool_call,
            "tool_result": tool_result,
            "latency_ms": {"turn_total": round((time.perf_counter() - t0) * 1000)},
        }
        log_event(event)
        return event

    def _response_from_tool(self, tool_call: dict[str, Any], tool_result: dict[str, Any]) -> str:
        name = tool_call.get("tool")
        if name == "get_time" and isinstance(tool_result, dict):
            spoken = tool_result.get("spoken")
            day = tool_result.get("day")
            if spoken and day:
                return f"It's {spoken} on {day}."
            if spoken:
                return f"It's {spoken}."
        if name == "add_note" and isinstance(tool_result, dict):
            if tool_result.get("ok"):
                text = (tool_result.get("saved") or {}).get("text", "")
                return f"Got it. I'll remember {text}." if text else "Got it, I saved that note."
            return "I couldn't save that note."
        if name == "list_notes" and isinstance(tool_result, dict):
            notes = tool_result.get("notes") or []
            if not notes:
                return "You don't have any notes yet."
            # speak up to last 3 notes briefly
            items = [n.get("text", "") for n in notes[-3:] if isinstance(n, dict) and n.get("text")]
            if not items:
                return f"You have {len(notes)} notes."
            if len(items) == 1:
                return f"You have {len(notes)} note. Most recent: {items[0]}."
            joined = "; ".join(items)
            return f"Here are your recent notes: {joined}."
        if name == "set_timer" and isinstance(tool_result, dict):
            if tool_result.get("ok"):
                secs = int(tool_result.get("seconds", 0))
                label = tool_result.get("label", "timer")
                if secs % 3600 == 0 and secs >= 3600:
                    amt = f"{secs // 3600} hour" + ("s" if secs >= 7200 else "")
                elif secs % 60 == 0 and secs >= 60:
                    amt = f"{secs // 60} minute" + ("s" if secs >= 120 else "")
                else:
                    amt = f"{secs} seconds"
                if label and label != "timer":
                    return f"Done. Timer set for {amt} for {label}."
                return f"Done. Timer set for {amt}."
            return "I couldn't set that timer."
        # fallback
        return "Done." 


class RealtimeShadowApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Shadow - Always On Voice Agent")
        self.root.geometry("820x560")

        self.status_var = tk.StringVar(value="Idle. Click 'Start Always On'.")
        self.mode_var = tk.StringVar(value="Mode: stopped")
        self.wake_var = tk.StringVar(value=f"Wake word: '{WAKE_WORD}'")

        self.ui_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self.stop_event = threading.Event()
        self.listening = False
        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self.follow_up_deadline = 0.0
        self.processing = False

        self.audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
        self.stream: Optional[sd.InputStream] = None
        self.listener_thread: Optional[threading.Thread] = None

        self.tts = TTSSpeaker()
        self.agent = VoiceAgent(on_status=self._status_threadsafe, on_timer_done=self._on_timer_done)
        self.worker_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="shadow-worker")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self._drain_ui_queue)

        # Load models in background so UI appears immediately.
        threading.Thread(target=self._load_models, daemon=True).start()

    def _build_ui(self) -> None:
        top = tk.Frame(self.root, padx=12, pady=10)
        top.pack(fill="x")

        title = tk.Label(top, text="Shadow", font=("Helvetica", 24, "bold"))
        title.pack(anchor="w")
        subtitle = tk.Label(top, text="Always-on local voice agent (wake word: \"Shadow\")", font=("Helvetica", 12))
        subtitle.pack(anchor="w", pady=(2, 8))

        btns = tk.Frame(top)
        btns.pack(fill="x", pady=(4, 4))
        self.start_btn = tk.Button(btns, text="Start Always On", width=16, command=self.start_listening, bg="#1f7a3a", fg="white")
        self.start_btn.pack(side="left")
        self.stop_btn = tk.Button(btns, text="Stop", width=10, command=self.stop_listening, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.say_btn = tk.Button(btns, text="Interrupt Speech", width=14, command=self.tts.stop)
        self.say_btn.pack(side="left")
        self.test_tts_btn = tk.Button(btns, text="Test Voice", width=10, command=self.test_voice)
        self.test_tts_btn.pack(side="left", padx=8)
        self.sim_btn = tk.Button(btns, text="Simulate 'Shadow' Command", width=24, command=self.simulate_wake_command)
        self.sim_btn.pack(side="left", padx=8)

        opts = tk.Frame(top)
        opts.pack(fill="x", pady=(4, 0))
        self.require_wake = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Require wake word 'Shadow' (turn off for open conversation mode)", variable=self.require_wake).pack(anchor="w")

        tk.Label(top, textvariable=self.mode_var, font=("Helvetica", 11, "bold")).pack(anchor="w", pady=(8, 0))
        tk.Label(top, textvariable=self.wake_var, font=("Helvetica", 11)).pack(anchor="w")
        tk.Label(top, textvariable=self.status_var, font=("Helvetica", 11), wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, padx=12, pady=8)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Conversation / events", font=("Helvetica", 11, "bold")).pack(anchor="w")
        self.log = scrolledtext.ScrolledText(body, wrap="word", height=22, font=("Menlo", 11))
        self.log.pack(fill="both", expand=True, pady=(6, 0))
        self.log.insert("end", "Tips:\n- Click Start Always On, then say: 'Shadow, what time is it?'\n- 'Shadow, remember to buy milk'\n- 'Shadow, list my notes'\n- 'Shadow, set a timer for 10 seconds'\n- You can also say 'Shadow' then pause, then give the command.\n\n")
        self.log.configure(state="disabled")

        bottom = tk.Frame(self.root, padx=12, pady=8)
        bottom.pack(fill="x")
        tk.Label(bottom, text="Manual test (optional):", font=("Helvetica", 10)).pack(side="left")
        self.entry = tk.Entry(bottom, width=50)
        self.entry.pack(side="left", padx=8)
        self.entry.bind("<Return>", lambda _e: self.send_text_command())
        tk.Button(bottom, text="Send", command=self.send_text_command).pack(side="left")

    # ---------- UI helpers ----------
    def _status_threadsafe(self, msg: str) -> None:
        self.ui_queue.put(("status", msg))

    def _log_threadsafe(self, msg: str) -> None:
        self.ui_queue.put(("log", msg))

    def _mode_threadsafe(self, msg: str) -> None:
        self.ui_queue.put(("mode", msg))

    def _on_timer_done(self, msg: str) -> None:
        self._log_threadsafe(f"[timer] {msg}")
        # speak timer notifications (best-effort)
        self.tts.speak(msg)

    def _wait_for_tts_then_listen(self) -> None:
        # Wait until TTS queue drains, then return to listening mode.
        while self.listening and self.tts.is_speaking and not self.stop_event.is_set():
            time.sleep(0.05)
        if self.listening and not self.stop_event.is_set():
            # brief follow-up window so user can reply naturally without repeating wake word
            self.follow_up_deadline = time.time() + (FOLLOW_UP_WINDOW_MS / 1000)
            self._mode_threadsafe("Mode: listening (say 'Shadow' or just reply...)")
            self._status_threadsafe("Listening... (you can reply, or say 'Shadow' for a new command)")

    def _drain_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "status":
                    self.status_var.set(str(payload))
                elif kind == "mode":
                    self.mode_var.set(str(payload))
                elif kind == "log":
                    self.log.configure(state="normal")
                    self.log.insert("end", str(payload) + "\n")
                    self.log.see("end")
                    self.log.configure(state="disabled")
        except queue.Empty:
            pass
        self.root.after(100, self._drain_ui_queue)

    def on_close(self) -> None:
        self.stop_listening()
        self.tts.stop()
        try:
            self.worker_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.root.destroy()

    # ---------- Model loading ----------
    def _load_models(self) -> None:
        try:
            self.agent.load()
            self._status_threadsafe("Ready. Click 'Start Always On' and say 'Shadow...'.")
        except Exception as e:
            self._status_threadsafe(f"Model load failed: {e}")
            self._log_threadsafe(f"[error] model load failed: {e}")

    # ---------- Controls ----------
    def start_listening(self) -> None:
        if self.listening:
            return
        if self.agent.model is None:
            self._status_threadsafe("Models are still loading. Please wait a moment...")
            return
        self.stop_event.clear()
        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        try:
            self.audio_q = queue.Queue()
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=BLOCK_SIZE,
                callback=self._audio_callback,
            )
            self.stream.start()
        except Exception as e:
            self._status_threadsafe(f"Mic error: {e}")
            self._log_threadsafe(f"[error] mic start failed: {e}")
            return

        self.listening = True
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')")
        self._status_threadsafe("Listening... say 'Shadow' followed by your command.")
        self._log_threadsafe("[system] always-on listening started")
        self.listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.listener_thread.start()

    def stop_listening(self) -> None:
        self.stop_event.set()
        self.listening = False
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        self.stream = None
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._mode_threadsafe("Mode: stopped")
        self._status_threadsafe("Stopped listening.")
        self._log_threadsafe("[system] listening stopped")

    def send_text_command(self) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self._log_threadsafe(f"[you/text] {text}")
        threading.Thread(target=self._handle_command_text, args=(text, "typed"), daemon=True).start()

    def test_voice(self) -> None:
        self._log_threadsafe("[system] testing TTS...")
        self._status_threadsafe("Testing voice output...")
        def run():
            try:
                self.tts.stop()
                # direct blocking check so we can surface errors
                proc = subprocess.Popen(["say", "This is Shadow. Voice output is working."])
                proc.wait(timeout=10)
                self._status_threadsafe("Voice test finished. If you heard nothing, check macOS output volume/device.")
            except Exception as e:
                self._status_threadsafe(f"TTS test failed: {e}")
                self._log_threadsafe(f"[error] TTS test failed: {e}")
        threading.Thread(target=run, daemon=True).start()

    def simulate_wake_command(self) -> None:
        """UI test helper: inject a sample 'Shadow, what time is it?' utterance through the same processing path."""
        if not self.listening:
            self._status_threadsafe("Click Start Always On first (simulation uses always-on mode).")
            self._log_threadsafe("[system] simulation blocked: always-on mode is not active")
            return
        if self.agent.model is None:
            self._status_threadsafe("Models are still loading. Please wait...")
            return

        def run():
            try:
                self._log_threadsafe("[system] simulating wake utterance: 'Shadow, what time is it?'")
                self._status_threadsafe("Simulating wake-word command...")
                sample = BASE_DIR / "sample_shadow_time.wav"
                if not sample.exists():
                    # generate sample audio using macOS say+afconvert
                    aiff = BASE_DIR / "sample_shadow_time.aiff"
                    subprocess.run(["say", "-o", str(aiff), "Shadow, what time is it?"], check=True, timeout=15)
                    subprocess.run(["afconvert", str(aiff), str(sample), "-d", "LEI16@16000", "-c", "1"], check=True, timeout=15)
                    try:
                        aiff.unlink()
                    except Exception:
                        pass
                sr, audio = wav.read(str(sample))
                if hasattr(audio, 'ndim') and audio.ndim > 1:
                    audio = audio[:, 0]
                audio = audio.astype(np.int16)
                dur_ms = int(len(audio) / sr * 1000)
                self._mode_threadsafe("Mode: processing simulated utterance...")
                # Run through the SAME processing path used by always-on listener
                self._process_utterance(audio, dur_ms)
            except Exception as e:
                self._status_threadsafe(f"Simulation failed: {e}")
                self._log_threadsafe(f"[error] simulation failed: {e}")

        threading.Thread(target=run, daemon=True).start()

    # ---------- Audio capture ----------
    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            # don't spam UI; status often includes minor warnings
            pass
        if self.stop_event.is_set():
            return
        try:
            # copy to avoid referencing underlying buffer
            self.audio_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def _listen_loop(self) -> None:
        in_speech = False
        speech_blocks: list[np.ndarray] = []
        voiced_run = 0
        silence_ms = 0
        utterance_ms = 0
        last_voice_ts = 0.0

        while not self.stop_event.is_set():
            try:
                block = self.audio_q.get(timeout=0.2)
            except queue.Empty:
                # if wake word was heard but no follow-up command arrived
                if self.awaiting_command and time.time() > self.pending_wake_deadline:
                    self.awaiting_command = False
                    self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')")
                    self._status_threadsafe("Listening for 'Shadow'...")
                continue

            samples = block.astype(np.float32)
            rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
            is_voice = rms >= VAD_RMS_THRESHOLD

            # Barge-in: if user starts speaking while TTS is talking, stop TTS.
            if is_voice and self.tts.is_speaking:
                self.tts.stop()
                self._status_threadsafe("Interrupted speech (barge-in). Listening...")

            if not in_speech:
                if is_voice:
                    voiced_run += 1
                    speech_blocks.append(block)
                    utterance_ms += BLOCK_MS
                    if voiced_run >= SPEECH_START_BLOCKS:
                        in_speech = True
                        silence_ms = 0
                        last_voice_ts = time.time()
                        self._mode_threadsafe("Mode: hearing speech...")
                else:
                    # keep a tiny pre-roll (last block) to avoid clipping start
                    voiced_run = 0
                    speech_blocks = [block[-BLOCK_SIZE:]] if block.size else []
                    utterance_ms = 0
                continue

            # in speech
            speech_blocks.append(block)
            utterance_ms += BLOCK_MS
            if is_voice:
                silence_ms = 0
                last_voice_ts = time.time()
            else:
                silence_ms += BLOCK_MS

            should_end = silence_ms >= SILENCE_END_MS or utterance_ms >= MAX_UTTERANCE_MS
            if not should_end:
                continue

            # finalize utterance
            audio = np.concatenate(speech_blocks) if speech_blocks else np.array([], dtype=np.int16)
            in_speech = False
            speech_blocks = []
            voiced_run = 0
            silence_ms = 0
            dur_ms = utterance_ms
            utterance_ms = 0

            if audio.size == 0 or dur_ms < MIN_UTTERANCE_MS:
                self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')")
                continue

            # Skip very short/low-energy noise bursts
            audio_f = audio.astype(np.float32)
            rms_total = float(np.sqrt(np.mean(audio_f * audio_f))) if audio_f.size else 0.0
            if rms_total < VAD_RMS_THRESHOLD * 0.8:
                self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')" if not self.awaiting_command else "Mode: waiting for your command...")
                continue

            # Don't process our own TTS echo while speaking.
            if self.tts.is_speaking:
                continue

            # Process in a worker so the listener loop keeps draining audio.
            try:
                self.worker_pool.submit(self._process_utterance, audio.copy(), dur_ms)
            except Exception:
                threading.Thread(target=self._process_utterance, args=(audio.copy(), dur_ms), daemon=True).start()
            self._mode_threadsafe("Mode: processing...")

        self._mode_threadsafe("Mode: stopped")

    # ---------- Utterance handling ----------
    def _process_utterance(self, audio: np.ndarray, dur_ms: int) -> None:
        if self.processing:
            return
        self.processing = True
        try:
            self._status_threadsafe("Transcribing...")
            t0 = time.perf_counter()
            text = self.agent.transcribe(audio)
            stt_ms = round((time.perf_counter() - t0) * 1000)

            if not text:
                if self.awaiting_command and time.time() > self.pending_wake_deadline:
                    self.awaiting_command = False
                self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')" if not self.awaiting_command else "Mode: waiting for your command...")
                self._status_threadsafe("Didn't catch that. Listening...")
                return

            norm = normalize_text(text)
            self._log_threadsafe(f"[heard {dur_ms}ms/{stt_ms}ms] {text}")

            has_wake = contains_wake_word(text)
            command = extract_command_after_wake(text) if has_wake else ""

            if self.awaiting_command and not has_wake:
                # Treat this utterance as the command following "Shadow"
                command = normalize_text(text)
                has_wake = True

            # Natural follow-up window (after a reply) accepts speech without wake word.
            if not has_wake and time.time() <= self.follow_up_deadline:
                command = normalize_text(text)
                has_wake = True
                self.follow_up_deadline = 0.0

            # Optional open-conversation mode (no wake word required)
            if not has_wake and not self.require_wake.get():
                command = normalize_text(text)
                has_wake = True

            if not has_wake:
                # Ignore non-wake speech in always-on mode.
                self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')")
                self._status_threadsafe("Heard speech, but wake word 'Shadow' was not detected.")
                self._log_threadsafe(f"[ignored: say 'Shadow ...'] {text}")
                return

            if not command:
                # Wake word only: wait for next utterance as command.
                self.awaiting_command = True
                self.pending_wake_deadline = time.time() + (MAX_COMMAND_WAIT_MS / 1000)
                self._mode_threadsafe("Mode: wake word heard, waiting for command...")
                self._status_threadsafe("Yes? I'm listening...")
                if WAKE_ACK_ENABLED:
                    self.tts.speak("Yes?")
                return

            # Wake + command in same utterance
            self.awaiting_command = False
            self.pending_wake_deadline = 0.0
            self._handle_command_text(command, source="voice")

        except Exception as e:
            self._log_threadsafe(f"[error] processing failed: {e}")
            self._status_threadsafe(f"Error: {e}")
        finally:
            self.processing = False
            if self.listening and not self.awaiting_command:
                self._mode_threadsafe("Mode: always-on listening (waiting for 'Shadow')")
                self._status_threadsafe("Listening for 'Shadow'...")
            elif self.listening and self.awaiting_command:
                self._mode_threadsafe("Mode: wake word heard, waiting for command...")

    def _handle_command_text(self, command: str, source: str) -> None:
        command = command.strip()
        if not command:
            return
        self._log_threadsafe(f"[you/{source}] {command}")
        self._status_threadsafe("Thinking...")
        t0 = time.perf_counter()

        # Fast path for core actions (time/notes/timer)
        tool_call = self.agent._rule_tool(command)
        if tool_call:
            tool_result = self.agent._exec_tool(tool_call)
            reply = self.agent._response_from_tool(tool_call, tool_result)
            event = {
                "id": str(uuid.uuid4())[:8], "ts": now_iso(), "user_text": command,
                "assistant_text": reply, "tool_call": tool_call, "tool_result": tool_result,
                "latency_ms": {"turn_total": round((time.perf_counter()-t0)*1000)}
            }
            log_event(event)
            with self.agent.lock:
                self.agent.messages.append({"role":"user","content":command})
                self.agent.messages.append({"role":"assistant","content":reply})
                if len(self.agent.messages) > 14:
                    self.agent.messages = [self.agent.messages[0]] + self.agent.messages[-12:]
            think_ms = event["latency_ms"]["turn_total"]
            self._log_threadsafe(f"[tool] {tool_call.get('tool')} {tool_call.get('args', {})} -> {tool_result}")
            self._log_threadsafe(f"[shadow {think_ms}ms] {reply}")
            if source == "voice":
                self._mode_threadsafe("Mode: speaking...")
                self._status_threadsafe("Speaking...")
            self.tts.speak(reply)
            if source == "voice":
                self._wait_for_tts_then_listen()
            return

        # Streaming LLM path for general conversation (speak first sentence ASAP)
        full = ""
        speak_buf = ""
        spoken_any = False
        try:
            for chunk in self.agent._stream_llm(self.agent.messages + [{"role":"user","content":command}], max_tokens=100):
                full += chunk
                speak_buf += chunk
                # speak on sentence boundary for low latency
                if (not spoken_any and len(speak_buf.strip()) >= 24 and re.search(r"[.!?]\s$", speak_buf)) or                    (spoken_any and re.search(r"[.!?]\s$", speak_buf)):
                    part = speak_buf.strip()
                    if part:
                        if not spoken_any:
                            think_ms = round((time.perf_counter() - t0) * 1000)
                            self._log_threadsafe(f"[shadow first-audio {think_ms}ms] ...")
                            if source == "voice":
                                self._mode_threadsafe("Mode: speaking...")
                                self._status_threadsafe("Speaking...")
                        spoken_any = True
                        self.tts.speak(part)
                        speak_buf = ""
                # hard cap to keep responses snappy
                if len(full) > 320:
                    break
        except Exception as e:
            self._log_threadsafe(f"[error] stream failed: {e}")
            if not full:
                full = "Sorry, I had trouble responding."

        tail = speak_buf.strip()
        if tail:
            if not spoken_any and source == "voice":
                self._mode_threadsafe("Mode: speaking...")
                self._status_threadsafe("Speaking...")
            self.tts.speak(tail)
            spoken_any = True

        reply = " ".join(full.replace("\n", " ").split()).strip() or "I'm here."
        # update conversation memory
        with self.agent.lock:
            self.agent.messages.append({"role":"user","content":command})
            self.agent.messages.append({"role":"assistant","content":reply})
            if len(self.agent.messages) > 14:
                self.agent.messages = [self.agent.messages[0]] + self.agent.messages[-12:]
        total_ms = round((time.perf_counter() - t0) * 1000)
        log_event({"id":str(uuid.uuid4())[:8],"ts":now_iso(),"user_text":command,"assistant_text":reply,"tool_call":None,"tool_result":None,"latency_ms":{"turn_total":total_ms}})
        self._log_threadsafe(f"[shadow {total_ms}ms] {reply}")
        if self.listening and source == "voice":
            self._wait_for_tts_then_listen()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    app = RealtimeShadowApp()
    app.run()


if __name__ == "__main__":
    main()
