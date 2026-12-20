"""Deterministic tools and fast intent routing.

Core commands (time, notes, timers, simple small talk) never touch the LLM:
they are routed with rules, so they answer in a few milliseconds instead of
waiting 1-2 s for local Llama generation.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .text import normalize_text


# ---------- Tools ----------

class ToolBox:
    """Executes tools; all writes are guarded by a lock."""

    def __init__(self, notes_path: Path):
        self.notes_path = Path(notes_path)
        self._lock = threading.Lock()

    def get_time(self) -> dict[str, Any]:
        now = datetime.now().astimezone()
        return {
            "iso": now.isoformat(timespec="seconds"),
            "spoken": now.strftime("%I:%M %p").lstrip("0"),
            "day": now.strftime("%A, %B %d"),
        }

    def add_note(self, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {"ok": False, "error": "empty note"}
        note = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"), "text": text}
        with self._lock:
            self.notes_path.parent.mkdir(parents=True, exist_ok=True)
            with self.notes_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(note, ensure_ascii=False) + "\n")
        return {"ok": True, "saved": note}

    def list_notes(self, limit: int = 5) -> dict[str, Any]:
        try:
            limit = max(1, min(int(limit), 20))
        except (TypeError, ValueError):
            limit = 5
        with self._lock:
            if not self.notes_path.exists():
                return {"notes": [], "count": 0}
            raw = self.notes_path.read_text(encoding="utf-8")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        notes: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                notes.append(obj)
        return {"notes": notes, "count": len(notes)}

    def set_timer(
        self, seconds: int, label: str, on_done: Callable[[str], None]
    ) -> dict[str, Any]:
        try:
            seconds = int(seconds)
        except (TypeError, ValueError):
            return {"ok": False, "error": "invalid seconds"}
        if seconds < 1 or seconds > 24 * 60 * 60:
            return {"ok": False, "error": "seconds must be between 1 and 86400"}
        label = (label or "timer").strip()[:60] or "timer"

        def worker() -> None:
            time.sleep(seconds)
            on_done(f"Timer done: {label}." if label != "timer" else "Timer done.")

        threading.Thread(target=worker, daemon=True, name="shadow-timer").start()
        return {"ok": True, "seconds": seconds, "label": label}

    def execute(
        self, tool_call: dict[str, Any], on_timer_done: Callable[[str], None]
    ) -> dict[str, Any]:
        name = tool_call.get("tool")
        args = tool_call.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        try:
            if name == "get_time":
                return self.get_time()
            if name == "add_note":
                return self.add_note(str(args.get("text", "")))
            if name == "list_notes":
                return self.list_notes(args.get("limit", 5))
            if name == "set_timer":
                return self.set_timer(
                    args.get("seconds", 0), str(args.get("label", "timer")), on_timer_done
                )
            return {"ok": False, "error": f"unknown tool: {name}"}
        except Exception as exc:  # never let a tool crash a turn
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------- Deterministic routing ----------

_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "a": 1, "an": 1,
}
_NUM = r"(?:\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")"
_UNIT = r"(hours?|hrs?|minutes?|mins?|seconds?|secs?)"
_DURATION_RE = re.compile(rf"\b({_NUM})\s*{_UNIT}\b")
_NUMBER_RE = re.compile(rf"\b({_NUM})\b")

_TIME_RE = re.compile(
    r"("
    r"whats\s+(?:the\s+|that\s+|this\s+)?(?:current\s+)?time"
    r"|what\s+is\s+(?:the\s+|that\s+|this\s+)?(?:current\s+)?time"
    r"|what\s+is\s+(?:your|my)\s+time"
    r"|whats\s+(?:your|my)\s+time"
    r"|what\s+(?:the\s+|that\s+|this\s+)?(?:current\s+)?time"
    r"|whats\s+time"
    r"|what\s+is\s+time"
    r"|what\s+time"
    r"|in\s+(?:the\s+)?time"
    r"|what\s+time\s+is\s+it"
    r"|what\s+time\s+it\s+is"
    r"|tell\s+me\s+(?:the\s+)?(?:current\s+)?time"
    r"|give\s+me\s+(?:the\s+)?(?:current\s+)?time"
    r"|current\s+time"
    r"|time\s+is\s+it"
    r"|time\s+now"
    r"|time\s+please"
    r"|(?:got|have|know)\s+the\s+time"
    r"|whats\s+the\s+date"
    r"|what\s+is\s+(?:the\s+|todays\s+)?date"
    r"|what\s+day\s+is\s+it"
    r"|todays\s+date"
    r")\b"
)

_LIST_NOTES_RE = re.compile(
    r"\b(?:list|show|read|tell\s+me|what\s+are|whats|see)\b.*\b(?:notes?|reminders?)\b"
    r"|\bmy\s+notes\b"
)

_ADD_NOTE_RE = re.compile(
    r"\b(?:remember|remind\s+me|make\s+a\s+note|save\s+a\s+note|add\s+a\s+note|"
    r"take\s+a\s+note|note\s+down|note\s+that)\b(?:\s+(?:that|to))?\s+(.+)"
)

_TIMER_TRIGGER_RE = re.compile(
    r"\b(?:timer|remind\s+me\s+in|reminder\s+in|alarm\s+in|countdown)\b"
)

_CANNED: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(?:hi|hello|hey|hey there|hi there|hello there|good morning|good afternoon|good evening|yo)$"),
     "Hey! How can I help?"),
    (re.compile(r"^(?:who are you|what are you|whats your name|what is your name)$"),
     "I'm Shadow, your local voice assistant."),
    (re.compile(r"^(?:what can you do|what do you do|help|what are your capabilities|how can you help)$"),
     "I can tell you the time, take and list notes, set timers, and just chat with you."),
    (re.compile(r"^(?:thank you|thanks|thank you shadow|thanks shadow|thank you so much)$"),
     "You're welcome."),
    (re.compile(r"^(?:how are you|how are you doing|how is it going|whats up)$"),
     "I'm doing well. How can I help?"),
    (re.compile(r"^(?:are you there|are you listening|you there)$"),
     "Yes, I'm here."),
    (re.compile(r"^(?:never mind|nevermind|cancel|stop|forget it)$"),
     "Okay."),
]


def _word_to_number(token: str) -> float:
    if token in _WORD_NUMBERS:
        return float(_WORD_NUMBERS[token])
    return float(token)


def _parse_duration_seconds(norm: str) -> tuple[int, str]:
    """Parse '10 seconds', 'five minutes', '1 minute 30 seconds' from text."""
    total = 0.0
    matched_units = False
    for value, unit in _DURATION_RE.findall(norm):
        seconds = _word_to_number(value)
        if unit.startswith(("hour", "hr")):
            total += seconds * 3600
        elif unit.startswith("min"):
            total += seconds * 60
        else:
            total += seconds
        matched_units = True
    if total <= 0:
        return 0, ""
    return int(round(total)), norm


def route_tool(user_text: str) -> dict[str, Any] | None:
    """Return a tool call for deterministic intents, else None."""
    norm = normalize_text(user_text)
    if not norm:
        return None

    # --- Timer (check before time/notes so "remind me in 5 minutes" is a timer)
    if _TIMER_TRIGGER_RE.search(norm):
        seconds, _ = _parse_duration_seconds(norm)
        if seconds <= 0:
            fallback = _NUMBER_RE.search(norm)
            if fallback:
                seconds = int(round(_word_to_number(fallback.group(1))))
        if 0 < seconds <= 24 * 60 * 60:
            label = "timer"
            m = _DURATION_RE.search(norm)
            if m:
                rest = norm[m.end():].strip()
                rest = re.sub(r"^(?:for|to|and)\s+", "", rest).strip()
                if rest and rest not in {"timer", "please"}:
                    label = rest[:50]
            return {"tool": "set_timer", "args": {"seconds": seconds, "label": label}}
        # No duration could be parsed -> let the LLM ask for clarification.
        return None

    # --- Time / date
    if "timer" not in norm and _TIME_RE.search(norm):
        return {"tool": "get_time", "args": {}}

    # --- List notes
    if _LIST_NOTES_RE.search(norm):
        return {"tool": "list_notes", "args": {"limit": 5}}

    # --- Add note
    m = _ADD_NOTE_RE.search(user_text)
    if m:
        note_text = m.group(1).strip().strip(".!?").strip()
        if note_text:
            return {"tool": "add_note", "args": {"text": note_text}}

    return None


def route_canned(user_text: str) -> str | None:
    """Instant replies for common small talk (skip the LLM)."""
    norm = normalize_text(user_text).strip(" .!?")
    if not norm:
        return None
    for pattern, reply in _CANNED:
        if pattern.match(norm):
            return reply
    return None


def format_tool_response(tool_call: dict[str, Any], result: dict[str, Any]) -> str:
    """Turn a tool result into a short conversational reply."""
    name = tool_call.get("tool")
    if name == "get_time" and isinstance(result, dict):
        spoken = result.get("spoken")
        day = result.get("day")
        if spoken and day:
            return f"It's {spoken} on {day}."
        if spoken:
            return f"It's {spoken}."
    if name == "add_note" and isinstance(result, dict):
        if result.get("ok"):
            note = (result.get("saved") or {}).get("text", "")
            return f"Got it. I'll remember {note}." if note else "Got it, I saved that note."
        return "I couldn't save that note."
    if name == "list_notes" and isinstance(result, dict):
        notes = result.get("notes") or []
        if not notes:
            return "You don't have any notes yet."
        items = [n.get("text", "") for n in notes[-3:] if isinstance(n, dict) and n.get("text")]
        if not items:
            return f"You have {len(notes)} notes."
        if len(items) == 1:
            return f"You have {len(notes)} note. Most recent: {items[0]}."
        return "Here are your recent notes: " + "; ".join(items) + "."
    if name == "set_timer" and isinstance(result, dict):
        if result.get("ok"):
            secs = int(result.get("seconds", 0))
            label = result.get("label", "timer")
            if secs % 3600 == 0 and secs >= 3600:
                amt = f"{secs // 3600} hour" + ("s" if secs >= 7200 else "")
            elif secs % 60 == 0 and secs >= 60:
                amt = f"{secs // 60} minute" + ("s" if secs >= 120 else "")
            else:
                amt = "1 second" if secs == 1 else f"{secs} seconds"
            if label and label != "timer":
                return f"Done. Timer set for {amt}. Reminder: {label}."
            return f"Done. Timer set for {amt}."
        return "I couldn't set that timer."
    return "Done."
