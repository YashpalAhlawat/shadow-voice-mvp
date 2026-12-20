"""Always-on, full-duplex conversation controller (UI-independent).

Threads
-------
- listener : drains mic blocks; runs VAD or barge-in detection; never blocked by STT/TTS
- worker   : serialises turns (STT -> fast route / streaming LLM -> TTS) one at a time
- TTS      : inside TTSSpeaker (`say`), interrupts instantly

Key properties
--------------
- Echo-safe while speaking: mic audio is ignored unless it is clearly louder
  than the learned speaker echo level (barge-in).
- A single bounded audio queue and a reusable VAD buffer keep memory flat.
- Every turn can be cancelled by bumping `_turn_epoch` (barge-in / Stop).
"""

from __future__ import annotations

import collections
import math
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .agent import ShadowAgent, TurnResult
from .audio import VadSegmenter, read_wav_int16, stream_blocks
from .config import (
    AUDIO_QUEUE_MAX_BLOCKS,
    BARGE_IN_BLOCKS,
    BARGE_IN_CALIB_TIMEOUT_MS,
    BARGE_IN_CALIBRATION_MS,
    BARGE_IN_ENABLED,
    BARGE_IN_MAX_BASELINE_RMS,
    BARGE_IN_MIN_RMS,
    BARGE_IN_PREROLL_BLOCKS,
    BARGE_IN_RATIO,
    BLOCK_SIZE,
    EVENTS_PATH,
    FOLLOW_UP_WINDOW_MS,
    MAX_COMMAND_WAIT_MS,
    NOTES_PATH,
    POST_TTS_GUARD_MS,
    PRELOAD_LLM,
    SAMPLE_WAV,
    SAMPLE_RATE,
    TTS_BIN,
    TTS_RATE,
    TTS_VOICE,
    WAKE_ACK_ENABLED,
    WAKE_WORD,
    WHISPER_MODEL,
)
from .text import contains_wake_word, extract_command_after_wake, normalize_text, wake_match
from .tools import route_tool
from .tts import TTSSpeaker, make_speaker

STOPPED = "stopped"
LISTENING = "listening"
PROCESSING = "processing"
SPEAKING = "speaking"


class ShadowController:
    def __init__(
        self,
        on_event: Callable[[str, Any], None],
        *,
        use_mic: bool = True,
        preload_llm: bool = PRELOAD_LLM,
        whisper_model: str = WHISPER_MODEL,
        notes_path: Path = NOTES_PATH,
        events_path: Path = EVENTS_PATH,
        tts: Optional[TTSSpeaker] = None,
        audio_device: Optional[int] = None,
    ) -> None:
        self.on_event = on_event
        self.use_mic = use_mic
        self.preload_llm = preload_llm
        self.audio_device = audio_device
        self.require_wake = True

        self._events: "queue.Queue[Any]" = queue.Queue()
        self._audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=AUDIO_QUEUE_MAX_BLOCKS)
        self._shutdown = threading.Event()
        self._state = STOPPED
        self._state_lock = threading.Lock()
        self._listening = False
        self._stt_ready = False
        self._ready_event = threading.Event()
        self._turn_epoch = 0

        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self.follow_up_deadline = 0.0
        self._post_tts_guard_until = 0.0

        self._vad = VadSegmenter()
        self._was_in_speech = False

        # barge-in state
        self._barge_pre: "collections.deque[np.ndarray]" = collections.deque(
            maxlen=BARGE_IN_PREROLL_BLOCKS
        )
        self._barge_run = 0
        self._echo_baseline = 0.0
        self._speak_started_at = 0.0
        self._calib_rms: list[float] = []
        self._calib_done = False

        self._mic_stream: Any = None
        self._mic_lock = threading.Lock()

        def _emit_status(msg: str) -> None:
            self._emit("status", msg)

        self.agent = ShadowAgent(
            on_status=_emit_status,
            on_timer_done=self._enqueue_timer,
            notes_path=notes_path,
            events_path=events_path,
            whisper_model=whisper_model,
        )
        self._tts_injected = tts is not None
        self.tts = tts or make_speaker(
            on_error=lambda msg: self._emit("log", f"[error] {msg}"),
        )

        self._worker = threading.Thread(target=self._worker_loop, name="shadow-worker", daemon=True)
        self._listener = threading.Thread(target=self._listener_loop, name="shadow-listener", daemon=True)
        self._worker.start()
        self._listener.start()
        self._events.put(("boot",))

    # ---------- events / state ----------

    def _emit(self, kind: str, payload: Any) -> None:
        try:
            self.on_event(kind, payload)
        except Exception:
            pass

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    @property
    def listening(self) -> bool:
        return self._listening

    @property
    def stt_ready(self) -> bool:
        return self._stt_ready

    def _set_state(self, state: str) -> None:
        with self._state_lock:
            self._state = state

    def wait_ready(self, timeout: float = 30.0) -> bool:
        return self._ready_event.wait(timeout)

    def _enqueue_timer(self, msg: str) -> None:
        self._events.put(("timer", msg))

    # ---------- public controls ----------

    def start_listening(self) -> bool:
        if self._listening:
            return True
        if not self._stt_ready:
            self._emit("status", "Speech recognition is still loading. Please wait a moment...")
            return False

        self._drain_audio_queue()
        self._vad.reset()
        self._was_in_speech = False
        self._barge_pre.clear()
        self._barge_run = 0
        self._echo_baseline = 0.0
        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self.follow_up_deadline = 0.0
        self._post_tts_guard_until = 0.0

        if self.use_mic:
            try:
                self._start_mic()
            except Exception as exc:
                self._emit("status", f"Mic error: {exc}")
                self._emit("log", f"[error] mic start failed: {exc}")
                return False

        self._listening = True
        self._set_state(LISTENING)
        self._emit("listening", True)
        self._emit("mode", "Mode: always-on listening (waiting for 'Shadow')")
        self._emit("status", "Listening... say 'Shadow' followed by your command.")
        self._emit("log", "[system] always-on listening started")
        return True

    def stop_listening(self) -> None:
        was_active = self._listening or self.state != STOPPED
        self._listening = False
        self._turn_epoch += 1  # cancels any in-flight LLM/TTS turn
        self._set_state(STOPPED)
        self._stop_mic()
        try:
            self.tts.stop()
        except Exception:
            pass
        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self.follow_up_deadline = 0.0
        self._vad.reset()
        self._drain_audio_queue()
        if was_active:
            self._emit("listening", False)
            self._emit("mode", "Mode: stopped")
            self._emit("status", "Stopped listening.")
            self._emit("log", "[system] listening stopped")

    def interrupt(self) -> None:
        """Interrupt current speech/thinking (barge-in or UI button)."""
        self._turn_epoch += 1
        try:
            self.tts.stop()
        except Exception:
            pass
        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self._vad.reset()
        self._was_in_speech = False
        self._barge_pre.clear()
        self._barge_run = 0
        self._echo_baseline = 0.0
        if self._listening:
            self._set_state(LISTENING)
            self._post_tts_guard_until = time.time() + POST_TTS_GUARD_MS / 1000.0
            self._emit("mode", "Mode: always-on listening (waiting for 'Shadow')")
            self._emit("status", "Interrupted. Listening...")
        self._emit("log", "[system] interrupted speech")

    def submit_text(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if not self._stt_ready:
            self._emit("status", "Still loading. Please wait...")
            return
        self._events.put(("text", text))

    def test_voice(self) -> None:
        if not self._ready_event.is_set():
            self._emit("status", "Still loading. Please wait...")
            return
        self._events.put(("test_voice",))

    def simulate_wake_command(self) -> None:
        if not self._stt_ready:
            self._emit("status", "Still loading speech recognition. Please wait...")
            return
        self._events.put(("simulate",))

    def shutdown(self) -> None:
        self._shutdown.set()
        self._listening = False
        self._turn_epoch += 1
        self._set_state(STOPPED)
        self._stop_mic()
        try:
            self.tts.close()
        except Exception:
            pass
        self._events.put(None)
        try:
            self._worker.join(timeout=1.5)
        except Exception:
            pass
        with self._state_lock:
            pass

    # ---------- microphone ----------

    def _start_mic(self) -> None:
        import sounddevice as sd

        with self._mic_lock:
            self._mic_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=BLOCK_SIZE,
                device=self.audio_device,
                callback=self._audio_callback,
            )
            self._mic_stream.start()

    def _stop_mic(self) -> None:
        with self._mic_lock:
            stream = self._mic_stream
            self._mic_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if not self._listening:
            return
        try:
            block = indata[:, 0].copy()
        except Exception:
            return
        try:
            self._audio_q.put_nowait(block)
        except queue.Full:
            # Drop rather than block the real-time audio thread.
            pass

    # ---------- verification / simulation helpers ----------

    def feed_block(self, block: np.ndarray) -> None:
        """Push one VAD block (480 int16 samples) as if from the mic."""
        if not self._listening or self._shutdown.is_set():
            return
        try:
            self._audio_q.put(np.asarray(block, dtype=np.int16), timeout=0.5)
        except queue.Full:
            pass

    def feed_pcm(self, audio_int16: np.ndarray, trailing_silence_ms: int = 500, pace: float = 0.0) -> None:
        """Push PCM audio as if it came from the mic (used by the verifier)."""
        audio = np.asarray(audio_int16, dtype=np.int16)
        silence = np.zeros(int(SAMPLE_RATE * trailing_silence_ms / 1000), dtype=np.int16)
        combined = np.concatenate([audio, silence])
        for block in stream_blocks(combined, BLOCK_SIZE):
            if not self._listening or self._shutdown.is_set():
                return
            try:
                self._audio_q.put(block, timeout=0.5)
            except queue.Full:
                pass
            if pace > 0:
                time.sleep(pace)

    def _drain_audio_queue(self) -> None:
        while True:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                return

    # ---------- listener thread ----------

    def _listener_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                block = self._audio_q.get(timeout=0.05)
            except queue.Empty:
                self._expire_deadlines()
                continue

            if not self._listening or self._shutdown.is_set():
                self._vad.reset()
                self._barge_pre.clear()
                continue

            state = self.state
            if state == SPEAKING:
                self._handle_speaking_block(block)
                continue
            if state != LISTENING:
                self._vad.reset()
                self._was_in_speech = False
                continue
            if time.time() < self._post_tts_guard_until:
                continue

            self._expire_deadlines()
            self._process_listening_block(block)

    def _process_listening_block(self, block: np.ndarray) -> None:
        utt = self._vad.process(block)
        if utt is None:
            if self._vad.in_speech and not self._was_in_speech:
                self._was_in_speech = True
                self._emit("mode", "Mode: hearing speech...")
            elif not self._vad.in_speech:
                self._was_in_speech = False
            return
        self._was_in_speech = False
        if not self._listening:
            return
        if utt.rms < self._vad.rms_threshold * 0.8:
            return
        # Claim the turn before the next audio block arrives.
        self._set_state(PROCESSING)
        self._emit("mode", "Mode: processing...")
        self._events.put(("utterance", utt.audio, utt.dur_ms, "voice"))

    def _expire_deadlines(self) -> None:
        if not self._listening or self.state != LISTENING:
            return
        now = time.time()
        if self.awaiting_command and now > self.pending_wake_deadline:
            self.awaiting_command = False
            self.pending_wake_deadline = 0.0
            self._emit("mode", "Mode: always-on listening (waiting for 'Shadow')")
            self._emit("status", "Listening for 'Shadow'...")
        if self.follow_up_deadline and now > self.follow_up_deadline:
            self.follow_up_deadline = 0.0
            self._emit("mode", "Mode: always-on listening (waiting for 'Shadow')")
            self._emit("status", "Listening for 'Shadow'...")

    # ---------- barge-in (full duplex) ----------

    @staticmethod
    def _block_rms(block: np.ndarray) -> float:
        x = block.astype(np.float32)
        return math.sqrt(float(np.dot(x, x)) / max(1, x.size))

    def _begin_speaking(self) -> None:
        """Mark the transition into SPEAKING and reset echo calibration."""
        self._speak_started_at = time.time()
        self._echo_baseline = 0.0
        self._barge_run = 0
        self._barge_pre.clear()
        self._calib_rms = []
        self._calib_done = False
        self._set_state(SPEAKING)

    def _finish_calibration(self) -> None:
        """Estimate our own speaker echo from the first ~360 ms of active sound.

        Uses the median (robust to a user talking over the start of the reply)
        and caps it so loud user speech can never raise the barge-in threshold
        beyond reach.
        """
        vals = sorted(self._calib_rms)
        median = vals[len(vals) // 2] if vals else 0.0
        self._echo_baseline = min(median * 2.0, BARGE_IN_MAX_BASELINE_RMS)
        self._calib_rms = []
        self._calib_done = True

    def _handle_speaking_block(self, block: np.ndarray) -> None:
        """Listen while Shadow talks; stop talking if the user clearly barges in."""
        if not BARGE_IN_ENABLED or not self.tts.is_speaking:
            return
        rms = self._block_rms(block)
        now = time.time()
        self._barge_pre.append(block)

        # 1) Calibration: learn our own speaker echo level before allowing
        #    barge-in, so Shadow never interrupts itself when `say` starts.
        if not self._calib_done:
            if rms >= self._vad.rms_threshold:
                self._calib_rms.append(rms)
            elapsed_ms = (now - self._speak_started_at) * 1000.0
            enough_audio = len(self._calib_rms) >= max(1, BARGE_IN_CALIBRATION_MS // 30)
            if enough_audio or elapsed_ms >= BARGE_IN_CALIB_TIMEOUT_MS:
                self._finish_calibration()
            return

        threshold = max(BARGE_IN_MIN_RMS, self._echo_baseline * BARGE_IN_RATIO)
        if rms >= threshold:
            self._barge_run += 1
        else:
            self._barge_run = 0
            # Track echo level slowly; never let loud user speech raise it.
            self._echo_baseline = min(
                BARGE_IN_MAX_BASELINE_RMS,
                max(rms * 1.05, self._echo_baseline * 0.998),
            )

        if self._barge_run < BARGE_IN_BLOCKS:
            return

        # --- user barged in ---
        pre_blocks = list(self._barge_pre)
        self._turn_epoch += 1
        try:
            self.tts.stop()
        except Exception:
            pass
        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self.follow_up_deadline = time.time() + FOLLOW_UP_WINDOW_MS / 1000.0
        self._barge_pre.clear()
        self._barge_run = 0
        self._echo_baseline = 0.0
        self._calib_rms = []
        self._calib_done = False
        self._vad.reset()
        self._was_in_speech = False
        # Replay the buffered speech into VAD so the command isn't clipped.
        self._set_state(LISTENING)
        for b in pre_blocks:
            utt = self._vad.process(b)
            if utt is not None and self._listening:
                self._set_state(PROCESSING)
                self._emit("mode", "Mode: processing...")
                self._events.put(("utterance", utt.audio, utt.dur_ms, "voice"))
                return
        self._was_in_speech = self._vad.in_speech
        self._emit("mode", "Mode: hearing speech...")
        self._emit("status", "Go ahead, I'm listening...")
        self._emit("log", "[system] barge-in: interrupted speech")

    # ---------- worker thread ----------

    def _worker_loop(self) -> None:
        while not self._shutdown.is_set():
            try:
                item = self._events.get()
            except Exception:
                continue
            if item is None:
                break
            kind = item[0]
            try:
                if kind == "boot":
                    self._handle_boot()
                elif kind == "utterance":
                    self._process_utterance(item[1], item[2], item[3])
                elif kind == "text":
                    self._handle_text(item[1])
                elif kind == "simulate":
                    self._handle_simulate()
                elif kind == "test_voice":
                    self._handle_test_voice()
                elif kind == "timer":
                    self._handle_timer(item[1])
            except Exception as exc:
                self._emit("log", f"[error] {type(exc).__name__}: {exc}")
                self._emit("status", f"Error: {exc}")
                self._finish_turn()
        self._set_state(STOPPED)

    def _handle_boot(self) -> None:
        self._emit("status", "Loading speech recognition...")
        t0 = time.perf_counter()
        try:
            stt_ms = self.agent.warmup_stt()
        except Exception as exc:
            self._emit("status", f"STT load failed: {exc}")
            self._emit("log", f"[error] STT load failed: {exc}")
            return
        self._stt_ready = True
        self._emit("mode", "Mode: stopped")
        self._emit("log", f"[system] STT warmup {stt_ms:.0f} ms")

        warmup = getattr(self.tts, "warmup", None)
        if callable(warmup):
            self._emit("status", "Warming up voice...")
            try:
                tts_ms = warmup()
                self._emit(
                    "log",
                    f"[system] TTS warmup {tts_ms:.0f} ms ({type(self.tts).__name__})",
                )
            except Exception as exc:
                self._emit("log", f"[error] TTS warmup failed: {exc}")
                if not self._tts_injected:
                    try:
                        self.tts.close()
                    except Exception:
                        pass
                    self.tts = TTSSpeaker(
                        say_bin=TTS_BIN,
                        voice=TTS_VOICE,
                        rate=TTS_RATE,
                        on_error=lambda msg: self._emit("log", f"[error] {msg}"),
                    )
                    self._emit("log", "[system] TTS fell back to macOS say")

        self._ready_event.set()
        self._emit("ready", True)
        self._emit(
            "status",
            f"Speech recognition ready ({stt_ms:.0f} ms). Click 'Start Always On'.",
        )

        if self.preload_llm:
            try:
                llm_ms = self.agent.load_llm()
                self._emit("log", f"[system] chat model loaded {llm_ms:.0f} ms")
                self._emit(
                    "status",
                    f"Ready. Speech ({stt_ms:.0f} ms) + chat ({llm_ms:.0f} ms) loaded. Click 'Start Always On'.",
                )
            except Exception as exc:
                self._emit("log", f"[error] chat model load failed: {exc}")

    # ---------- turns ----------

    def _handle_text(self, text: str) -> None:
        self._set_state(PROCESSING)
        self._run_command(text.strip(), source="typed", stt_ms=0.0)

    def _handle_simulate(self) -> None:
        if not self._listening:
            self._emit("status", "Click Start Always On first (simulation uses always-on mode).")
            self._emit("log", "[system] simulation blocked: always-on mode is not active")
            return
        self._set_state(PROCESSING)
        self._emit("log", "[system] simulating wake utterance: 'Shadow, what time is it?'")
        try:
            wav_path = self._ensure_sample_wav()
            audio, _ = read_wav_int16(wav_path)
            dur_ms = int(audio.size / SAMPLE_RATE * 1000)
            self._process_utterance(audio, dur_ms, "simulated")
        except Exception as exc:
            self._emit("log", f"[error] simulation failed: {exc}")
            self._emit("status", f"Simulation failed: {exc}")
            self._finish_turn()

    def _ensure_sample_wav(self) -> Path:
        if SAMPLE_WAV.exists():
            return SAMPLE_WAV
        aiff = SAMPLE_WAV.with_suffix(".aiff")
        subprocess.run(
            ["say", "-o", str(aiff), "Shadow, what time is it?"],
            check=True,
            timeout=15,
        )
        subprocess.run(
            ["afconvert", str(aiff), str(SAMPLE_WAV), "-d", "LEI16@16000", "-c", "1"],
            check=True,
            timeout=15,
        )
        try:
            aiff.unlink()
        except Exception:
            pass
        return SAMPLE_WAV

    def _process_utterance(self, audio: np.ndarray, dur_ms: int, source: str) -> None:
        self._emit("status", "Transcribing...")
        self._emit("mode", "Mode: transcribing...")
        t0 = time.perf_counter()
        text = self.agent.transcribe(audio)
        stt_ms = (time.perf_counter() - t0) * 1000.0

        if not text:
            self._emit("status", "Didn't catch that. Listening...")
            self._finish_turn()
            return

        self._emit("log", f"[heard {dur_ms}ms/{stt_ms:.0f}ms] {text}")
        has_wake = contains_wake_word(text)
        matched = wake_match(text)
        command = extract_command_after_wake(text) if has_wake else ""
        now = time.time()

        if self.awaiting_command and not has_wake:
            command = normalize_text(text)
            has_wake = True
        elif not has_wake and self.follow_up_deadline and now <= self.follow_up_deadline:
            command = normalize_text(text)
            has_wake = True
            self.follow_up_deadline = 0.0
        elif not has_wake and not self.require_wake:
            command = normalize_text(text)
            has_wake = True

        # Wake-word recovery: Whisper sometimes drops the leading "Shadow"
        # (especially at low volume). A clear deterministic command such as
        # "what is your time?" should still be answered instead of ignored.
        if not has_wake and self.require_wake:
            recovered = route_tool(text)
            if recovered is not None:
                command = normalize_text(text)
                has_wake = True
                self._emit(
                    "log",
                    f"[wake] wake word not heard; recovered deterministic command: {command}",
                )

        if not has_wake:
            self._emit("mode", "Mode: always-on listening (waiting for 'Shadow')")
            self._emit("status", "Heard speech, but wake word 'Shadow' was not detected.")
            self._emit("log", f"[ignored: say 'Shadow ...'] {text}")
            self._finish_turn()
            return

        if not command:
            self.awaiting_command = True
            self.pending_wake_deadline = time.time() + MAX_COMMAND_WAIT_MS / 1000.0
            self.follow_up_deadline = 0.0
            self._emit("log", f"[wake] heard '{matched or WAKE_WORD}' - waiting for command...")
            self._emit("mode", "Mode: wake word heard, waiting for command...")
            self._emit("status", "Yes? I'm listening...")
            if WAKE_ACK_ENABLED:
                self._begin_speaking()
                self.tts.speak("Yes?")
                self.tts.wait(should_stop=lambda: self._shutdown.is_set() or not self._listening)
                self._post_tts_guard_until = time.time() + POST_TTS_GUARD_MS / 1000.0
            self._finish_turn()
            return

        self.awaiting_command = False
        self.pending_wake_deadline = 0.0
        self.follow_up_deadline = 0.0
        if matched and matched != WAKE_WORD:
            self._emit("log", f"[wake] matched '{matched}' as 'Shadow'")
        self._run_command(command, source=source, stt_ms=stt_ms)

    def _run_command(self, command: str, source: str, stt_ms: float) -> None:
        self._emit("log", f"[you/{source}] {command}")
        self._emit("status", "Thinking...")
        self._emit("mode", "Mode: thinking...")
        epoch = self._turn_epoch

        def should_stop() -> bool:
            return self._shutdown.is_set() or epoch != self._turn_epoch

        spoke = [False]

        def on_chunk(piece: str) -> None:
            if epoch != self._turn_epoch or self._shutdown.is_set():
                return
            if not piece.strip():
                return
            if not spoke[0]:
                spoke[0] = True
                self._begin_speaking()
                self._emit("mode", "Mode: speaking...")
                self._emit("status", "Speaking...")
            self.tts.speak(piece)

        result: TurnResult = self.agent.respond_stream(
            command,
            on_chunk=on_chunk,
            stt_ms=stt_ms,
            should_stop=should_stop,
            source=source,
        )

        if epoch != self._turn_epoch:
            # Interrupted (barge-in / interrupt / stop); listener or interrupt() owns state.
            return

        if result.tool_call:
            self._emit(
                "log",
                f"[tool] {result.tool_call.get('tool')} {result.tool_call.get('args', {})} -> {result.tool_result}",
            )
        first_ms = result.first_chunk_ms if result.first_chunk_ms is not None else result.total_ms
        self._emit(
            "log",
            f"[shadow {first_ms:.0f}ms/{result.engine} total {result.total_ms:.0f}ms] {result.assistant_text}",
        )

        if not spoke[0] and result.assistant_text:
            on_chunk(result.assistant_text)

        if spoke[0] or self.tts.is_speaking:
            self.tts.wait(should_stop=should_stop)
            if epoch != self._turn_epoch:
                return
            self._post_tts_guard_until = time.time() + POST_TTS_GUARD_MS / 1000.0
            if self._listening:
                self.follow_up_deadline = time.time() + FOLLOW_UP_WINDOW_MS / 1000.0

        if epoch != self._turn_epoch:
            return
        self._finish_turn()

    def _handle_timer(self, msg: str) -> None:
        self._emit("log", f"[timer] {msg}")
        epoch = self._turn_epoch

        def should_stop() -> bool:
            return self._shutdown.is_set() or epoch != self._turn_epoch

        self._begin_speaking()
        self._emit("mode", "Mode: speaking...")
        self._emit("status", "Timer finished.")
        self.tts.speak(msg)
        self.tts.wait(should_stop=should_stop)
        if epoch != self._turn_epoch:
            return
        self._post_tts_guard_until = time.time() + POST_TTS_GUARD_MS / 1000.0
        self._finish_turn()

    def _handle_test_voice(self) -> None:
        epoch = self._turn_epoch
        self._begin_speaking()
        self._emit("mode", "Mode: speaking...")
        self._emit("status", "Testing voice output...")
        self._emit("log", "[system] testing TTS...")
        ok = self.tts.speak_blocking(
            "This is Shadow. Voice output is working.",
            timeout=10.0,
            should_stop=lambda: self._shutdown.is_set() or epoch != self._turn_epoch,
        )
        if epoch != self._turn_epoch:
            return
        if ok:
            self._emit(
                "status",
                "Voice test finished. If you heard nothing, check macOS output volume/device.",
            )
        else:
            self._emit("status", "Voice test did not complete (timeout or interrupted).")
        self._post_tts_guard_until = time.time() + POST_TTS_GUARD_MS / 1000.0
        self._finish_turn()

    def _finish_turn(self) -> None:
        self._vad.reset()
        self._was_in_speech = False
        self._barge_pre.clear()
        self._barge_run = 0
        self._echo_baseline = 0.0
        self._calib_rms = []
        self._calib_done = False
        if self._listening and not self._shutdown.is_set():
            self._set_state(LISTENING)
            if self.awaiting_command:
                self._emit("mode", "Mode: wake word heard, waiting for command...")
                self._emit("status", "Waiting for your command...")
            else:
                self._emit("mode", "Mode: always-on listening (waiting for 'Shadow')")
                self._emit("status", "Listening... (say 'Shadow', or just reply)")
        else:
            self._set_state(STOPPED)
            if not self._shutdown.is_set():
                self._emit("mode", "Mode: stopped")
                self._emit("status", "Stopped listening.")
