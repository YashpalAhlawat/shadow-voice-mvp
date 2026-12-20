"""Shadow's agent: memory-bounded STT, fast deterministic routing, streaming LLM."""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import mlx.core as mx
import mlx_whisper
import numpy as np
from mlx_lm import load, stream_generate

from .config import (
    EVENTS_PATH,
    HISTORY_MAX_MESSAGES,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    NOTES_PATH,
    SAMPLE_RATE,
    WHISPER_MODEL,
)
from .text import (
    clean_for_tts,
    first_ready_sentence,
    looks_like_hallucination,
    parse_tool_call,
)
from .tools import ToolBox, format_tool_response, route_canned, route_tool

SYSTEM_PROMPT = """You are Shadow, a friendly voice assistant in a live spoken conversation.
Answer in 1-2 short, natural sentences. No markdown, lists, or emojis.
The app handles telling the time, notes, and timers automatically.
If a tool is genuinely required, reply with ONLY JSON: {"tool":"name","args":{...}}
Tools: get_time(), add_note(text), list_notes(limit), set_timer(seconds,label).
Never mention tools or JSON to the user."""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class TurnResult:
    user_text: str
    assistant_text: str
    engine: str
    tool_call: Optional[dict[str, Any]] = None
    tool_result: Optional[dict[str, Any]] = None
    stt_ms: float = 0.0
    first_chunk_ms: Optional[float] = None
    total_ms: float = 0.0
    cancelled: bool = False
    error: Optional[str] = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    ts: str = field(default_factory=_now_iso)

    def latency(self) -> dict[str, float]:
        out: dict[str, float] = {"turn_total": round(self.total_ms, 1)}
        if self.stt_ms:
            out["stt"] = round(self.stt_ms, 1)
        if self.first_chunk_ms is not None:
            out["first_chunk"] = round(self.first_chunk_ms, 1)
        return out

    def to_event(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "user_text": self.user_text,
            "assistant_text": self.assistant_text,
            "engine": self.engine,
            "tool_call": self.tool_call,
            "tool_result": self.tool_result,
            "stt_ms": round(self.stt_ms, 1),
            "latency_ms": self.latency(),
            "cancelled": self.cancelled,
            "error": self.error,
        }


class ShadowAgent:
    """Owns STT, the conversation history, tools and the (lazy-loaded) LLM.

    Memory notes:
      - LLM weights are only loaded on the first non-deterministic request
        (unless preloaded); time/notes/timers never touch the LLM.
      - Conversation history is capped at HISTORY_MAX_MESSAGES.
      - MLX temporary buffers are released after each turn when supported.
    """

    def __init__(
        self,
        *,
        on_status: Optional[Callable[[str], None]] = None,
        on_timer_done: Optional[Callable[[str], None]] = None,
        notes_path: Path = NOTES_PATH,
        events_path: Path = EVENTS_PATH,
        whisper_model: str = WHISPER_MODEL,
        llm_model: str = LLM_MODEL,
        max_history: int = HISTORY_MAX_MESSAGES,
        llm_max_tokens: int = LLM_MAX_TOKENS,
    ) -> None:
        self.on_status = on_status or (lambda _msg: None)
        self.on_timer_done = on_timer_done or (lambda _msg: None)
        self.notes_path = Path(notes_path)
        self.events_path = Path(events_path)
        self.whisper_model = whisper_model
        self.llm_model = llm_model
        self.max_history = max_history
        self.llm_max_tokens = llm_max_tokens

        self.tools = ToolBox(self.notes_path)
        self.messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._history_lock = threading.Lock()
        self._log_lock = threading.Lock()

        self.model: Any = None
        self.tokenizer: Any = None
        self.stt_ready = False
        self.llm_ready = False

    # ---------- model lifecycle ----------

    @staticmethod
    def _ensure_mlx() -> None:
        # MLX streams are thread-local; bind this thread to the GPU.
        try:
            mx.set_default_device(mx.gpu)
            mx.synchronize()
        except Exception:
            pass

    @staticmethod
    def _release_mlx_cache() -> None:
        clear = getattr(mx, "clear_cache", None)
        if clear is not None:
            try:
                clear()
            except Exception:
                pass

    def warmup_stt(self) -> float:
        """Load/warm the Whisper model so the first utterance is fast."""
        t0 = time.perf_counter()
        self._ensure_mlx()
        silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        try:
            mlx_whisper.transcribe(
                silence,
                path_or_hf_repo=self.whisper_model,
                language="en",
                condition_on_previous_text=False,
                temperature=0.0,
            )
        finally:
            self._release_mlx_cache()
        self.stt_ready = True
        return (time.perf_counter() - t0) * 1000

    def load_llm(self) -> float:
        """Load the chat model on demand (called from the worker thread)."""
        if self.model is not None and self.tokenizer is not None:
            self.llm_ready = True
            return 0.0
        self.on_status("Loading chat model...")
        t0 = time.perf_counter()
        self._ensure_mlx()
        self.model, self.tokenizer = load(self.llm_model)
        self.llm_ready = True
        return (time.perf_counter() - t0) * 1000

    def load(self) -> None:
        """Eagerly warm STT and load the LLM (useful for benchmarks/tests)."""
        stt_ms = self.warmup_stt()
        llm_ms = self.load_llm()
        self.on_status(
            f"Ready. STT warmed ({stt_ms:.0f} ms), chat model loaded ({llm_ms:.0f} ms)."
        )

    # ---------- STT ----------

    def transcribe(self, audio_int16: np.ndarray) -> str:
        if audio_int16 is None or len(audio_int16) == 0:
            return ""
        self._ensure_mlx()
        audio = np.asarray(audio_int16, dtype=np.float32) / 32768.0
        try:
            result = mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self.whisper_model,
                language="en",
                condition_on_previous_text=False,
                temperature=0.0,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.2,
                hallucination_silence_threshold=0.2,
            )
        finally:
            self._release_mlx_cache()
        text = (result.get("text") or "").strip()
        if not text or not any(ch.isalnum() for ch in text):
            return ""
        if looks_like_hallucination(text):
            return ""
        return text

    # ---------- history / events ----------

    def _history_snapshot(self, extra_user: Optional[str] = None) -> list[dict[str, str]]:
        with self._history_lock:
            msgs = list(self.messages)
        if extra_user is not None:
            msgs.append({"role": "user", "content": extra_user})
        return msgs

    def _commit_turn(self, user_text: str, assistant_text: str) -> None:
        assistant_text = (assistant_text or "").strip()
        if not assistant_text:
            return
        with self._history_lock:
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": assistant_text})
            # Keep system + last max_history messages.
            if len(self.messages) > 1 + self.max_history:
                self.messages = [self.messages[0]] + self.messages[-(self.max_history):]

    def reset_conversation(self) -> None:
        with self._history_lock:
            self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _log_event(self, result: TurnResult) -> None:
        try:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(result.to_event(), ensure_ascii=False) + "\n"
            with self._log_lock:
                with self.events_path.open("a", encoding="utf-8") as f:
                    f.write(line)
        except Exception:
            pass

    # ---------- generation ----------

    def _iter_llm(self, messages: list[dict[str, str]], max_tokens: int) -> Iterator[str]:
        assert self.model is not None and self.tokenizer is not None
        self._ensure_mlx()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        for resp in stream_generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens
        ):
            text = getattr(resp, "text", "")
            if text:
                yield text

    def _run_llm(
        self,
        user_text: str,
        emit: Callable[[str], float],
        should_stop: Optional[Callable[[], bool]],
        result: TurnResult,
        t0: float,
    ) -> None:
        if self.model is None or self.tokenizer is None:
            self.load_llm()
        messages = self._history_snapshot(extra_user=user_text)
        raw = ""
        pending = ""
        decided = False
        json_mode = False
        pieces: list[str] = []
        stopped = False
        error: Optional[str] = None

        def emit_piece(piece: str) -> None:
            piece = clean_for_tts(piece)
            if not piece:
                return
            pieces.append(piece)
            emit(piece)

        try:
            for delta in self._iter_llm(messages, self.llm_max_tokens):
                if should_stop and should_stop():
                    stopped = True
                    break
                raw += delta
                if json_mode:
                    continue
                if not decided:
                    pending += delta
                    if not pending.strip():
                        continue
                    decided = True
                    if pending.lstrip().startswith("{"):
                        json_mode = True
                        pending = ""
                        continue
                else:
                    pending += delta

                ready, pending = first_ready_sentence(pending)
                if ready:
                    emit_piece(ready)
        except Exception as exc:  # keep the voice UX graceful
            error = f"{type(exc).__name__}: {exc}"
            result.error = error
        finally:
            self._release_mlx_cache()

        # ---- JSON tool-call mode ----
        if json_mode:
            if stopped:
                result.cancelled = True
                result.engine = "llm"
                result.assistant_text = "".join(pieces)
                return
            call = parse_tool_call(raw)
            if call is not None:
                result.tool_call = call
                result.tool_result = self.tools.execute(call, self.on_timer_done)
                reply = format_tool_response(call, result.tool_result)
                result.engine = "llm_tool"
                emit_piece(reply)
                result.assistant_text = reply
                self._commit_turn(user_text, reply)
                return
            # Model tried to output JSON but it was malformed: don't read JSON aloud.
            reply = "Sorry, I didn't catch that. Could you try again?"
            emit_piece(reply)
            result.engine = "llm"
            result.assistant_text = reply
            self._commit_turn(user_text, reply)
            return

        # ---- Normal text mode ----
        tail = clean_for_tts(pending)
        if tail and not stopped:
            emit_piece(tail)

        if stopped:
            result.cancelled = True
            result.engine = "llm"
            result.assistant_text = " ".join(pieces).strip()
            # Interrupted turn: don't commit half an answer to memory.
            return

        reply = " ".join(pieces).strip()
        if not reply:
            if error:
                reply = "Sorry, I had trouble responding."
            else:
                reply = "I'm here."
            emit_piece(reply)
            result.error = result.error or error
        elif error:
            # Some text was already spoken; don't append an abrupt apology.
            self.on_status("Chat model stuttered; partial reply spoken.")
        result.engine = "llm"
        result.assistant_text = reply
        self._commit_turn(user_text, reply)

    def respond_stream(
        self,
        user_text: str,
        *,
        on_chunk: Optional[Callable[[str], None]] = None,
        stt_ms: float = 0.0,
        should_stop: Optional[Callable[[], bool]] = None,
        source: str = "voice",
    ) -> TurnResult:
        """Answer *user_text*, calling on_chunk(text) as speakable pieces are ready."""
        t0 = time.perf_counter()
        user_text = (user_text or "").strip()
        result = TurnResult(
            user_text=user_text,
            assistant_text="",
            engine="none",
            stt_ms=stt_ms,
        )

        def emit(piece: str) -> None:
            nonlocal result
            if result.first_chunk_ms is None:
                result.first_chunk_ms = (time.perf_counter() - t0) * 1000
            if on_chunk is not None:
                on_chunk(piece)

        if not user_text:
            result.assistant_text = "I'm here."
            result.engine = "fallback"
            emit(result.assistant_text)
            result.total_ms = (time.perf_counter() - t0) * 1000
            return result

        # ---- 1) Deterministic tool fast path (no LLM, no GPU memory) ----
        tool_call = route_tool(user_text)
        if tool_call is not None:
            tool_result = self.tools.execute(tool_call, self.on_timer_done)
            reply = format_tool_response(tool_call, tool_result)
            result.engine = "fast_tool"
            result.tool_call = tool_call
            result.tool_result = tool_result
            result.assistant_text = reply
            emit(reply)
            self._commit_turn(user_text, reply)
            result.total_ms = (time.perf_counter() - t0) * 1000
            self._log_event(result)
            return result

        # ---- 2) Canned small talk (no LLM) ----
        canned = route_canned(user_text)
        if canned is not None:
            result.engine = "canned"
            result.assistant_text = canned
            emit(canned)
            self._commit_turn(user_text, canned)
            result.total_ms = (time.perf_counter() - t0) * 1000
            self._log_event(result)
            return result

        # ---- 3) Streaming LLM path ----
        self._run_llm(user_text, emit, should_stop, result, t0)
        result.total_ms = (time.perf_counter() - t0) * 1000
        if not result.cancelled:
            self._log_event(result)
        return result

    # Backwards-compatible blocking helper (used by old scripts/tests).
    def respond(self, user_text: str) -> dict[str, Any]:
        result = self.respond_stream(user_text)
        return result.to_event()
