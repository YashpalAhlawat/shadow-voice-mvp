"""Text utilities: normalization, wake-word handling, TTS chunking."""

from __future__ import annotations

import json
import re

# Whisper (and humans) can render "Shadow" in a few ways. Only unambiguous
# tokens belong here: real English words such as "show", "shall", "set",
# "sad", "shed" are deliberately excluded so normal speech cannot wake us.
WAKE_ALIASES = frozenset(
    {
        "shadow",
        "shado",
        "shadou",
        "shadoe",
        "shadoh",
        "shadoo",
        "shadho",
        "shaddo",
        "shadaw",
        "shadha",
        "shadda",
        "chadow",
        "chado",
        "chedo",
        "seto",
        "setto",
        "sado",
        "sato",
        "sedo",
        "sadu",
        "saddle",
        "shatter",
        "shedhoe",
    }
)

# Tokens that look like "shadow" but must never trigger the agent.
_WAKE_BLOCKLIST = frozenset(
    {
        "shadows",
        "shadowing",
        "shadowy",
        "shadowed",
        "shallow",
        "show",
        "shall",
        "shed",
        "sad",
        "said",
        "set",
        "chat",
        "shut",
        "shot",
    }
)

WAKE_WORD = "shadow"


def normalize_text(text: str) -> str:
    """Lowercase, drop apostrophes, replace punctuation with spaces."""
    text = (text or "").lower()
    text = text.replace("'", "").replace("\u2019", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def _is_wake_token(token: str) -> bool:
    t = token.strip()
    if not t or t in _WAKE_BLOCKLIST:
        return False
    return t in WAKE_ALIASES


def wake_match(text: str) -> str | None:
    """Return the wake token found in *text*, or None."""
    for token in normalize_text(text).split():
        if _is_wake_token(token):
            return token
    return None


def contains_wake_word(text: str) -> bool:
    return wake_match(text) is not None


def extract_command_after_wake(text: str) -> str:
    """Return the command after the wake word (normalized), or ''.

    Works for "Shadow, what time is it?", "Hey Shadow set a timer", and
    misheard wake words like "Seto, what is that time?". Returns '' when the
    wake word is the only thing said (then we wait for the next utterance),
    and also returns '' when no wake word is present.
    """
    tokens = normalize_text(text).split()
    for i, token in enumerate(tokens):
        if _is_wake_token(token):
            return " ".join(tokens[i + 1 :])
    return ""


def clean_for_tts(text: str) -> str:
    """Strip things that sound wrong when spoken (markdown, extra quotes)."""
    text = (text or "").replace("\u2019", "'")
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*[-+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().strip('"')


def split_for_tts(text: str, max_chars: int = 140) -> list[str]:
    """Split a reply into natural, speakable chunks (faster first audio)."""
    clean = clean_for_tts(text)
    if not clean:
        return []

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    merged: list[str] = []
    buf = ""
    for sentence in sentences:
        if not buf:
            buf = sentence
        elif len(buf) + 1 + len(sentence) <= max_chars:
            buf = f"{buf} {sentence}"
        else:
            merged.append(buf)
            buf = sentence
    if buf:
        merged.append(buf)

    out: list[str] = []
    for chunk in merged:
        if len(chunk) <= max_chars:
            out.append(chunk)
            continue
        parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", chunk) if p.strip()]
        piece = ""
        for part in parts:
            if not piece:
                piece = part
            elif len(piece) + 1 + len(part) <= max_chars:
                piece = f"{piece} {part}"
            else:
                out.append(piece)
                piece = part
        if piece:
            out.append(piece)
    return out


_HALLUCINATION_PHRASES = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "amara org",
    "transcribed by",
    "bye bye",
    "you you you",
    "be be be",
    "i i i",
)


def looks_like_hallucination(text: str) -> bool:
    """Reject Whisper noise loops / non-speech artifacts."""
    raw = (text or "").strip()
    if not raw:
        return True
    low = normalize_text(raw)
    if not low:
        return True
    if any(p in low for p in _HALLUCINATION_PHRASES):
        return True
    words = low.split()
    if len(words) >= 5:
        uniq = len(set(words))
        if uniq <= max(2, len(words) // 4):
            return True
        counts: dict[str, int] = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        if max(counts.values()) >= max(5, len(words) * 0.6):
            return True
    letters = sum(ch.isalpha() for ch in raw)
    if letters < 3:
        return True
    return False


def parse_tool_call(text: str) -> dict | None:
    """Extract a {"tool": ..., "args": {...}} object from LLM output."""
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


def first_ready_sentence(buffer: str) -> tuple[str, str]:
    """Split off the first complete sentence (or a long clause) from buffer.

    Used while streaming LLM tokens so TTS can start before generation ends.
    Returns (ready_text, remainder); ready_text is '' if nothing is ready.
    """
    if not buffer:
        return "", ""
    match = re.search(r"[.!?](?=\s|$)", buffer)
    if match:
        cut = match.end()
        return buffer[:cut], buffer[cut:]
    if len(buffer) >= 160:
        idx = buffer.rfind(" ", 0, 160)
        if idx > 0:
            return buffer[:idx], buffer[idx:]
    return "", buffer
