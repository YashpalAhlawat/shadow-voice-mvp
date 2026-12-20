"""Interruptible TTS backends: macOS `say` and Chotu-TTS v0.3 (ONNX)."""

from __future__ import annotations

import collections
import shutil
import subprocess
import threading
from typing import Any, Callable, Optional

import numpy as np

from .config import (
    CHOTU_ONNX_MODEL,
    CHOTU_VOICE,
    OUTPUT_DEVICE,
    TTS_BACKEND,
    TTS_BIN,
    TTS_RATE,
    TTS_VOICE,
    TTS_VOLUME,
)
from .text import split_for_tts


class TTSSpeaker:
    """Speaks text chunks via `say` on a dedicated worker thread.

    - speak() is non-blocking and splits text into natural chunks.
    - stop() clears queued chunks and kills the running `say` immediately.
    - wait() blocks until all queued speech has finished (or was stopped).
    """

    def __init__(
        self,
        *,
        say_bin: str = "say",
        voice: Optional[str] = TTS_VOICE,
        rate: int = TTS_RATE,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._say_bin = say_bin
        self._voice = voice
        self._rate = rate
        self._on_error = on_error

        self._cond = threading.Condition()
        self._queue: collections.deque[str] = collections.deque()
        self._proc: Optional[subprocess.Popen] = None
        self._speaking = False
        self._epoch = 0
        self._closed = False

        self._worker = threading.Thread(target=self._run, name="shadow-tts", daemon=True)
        self._worker.start()

    # ---------- public API ----------

    @property
    def is_speaking(self) -> bool:
        with self._cond:
            return self._speaking or bool(self._queue)

    @staticmethod
    def available(say_bin: str = "say") -> bool:
        return shutil.which(say_bin) is not None

    def speak(self, text: str) -> None:
        chunks = split_for_tts(text)
        if not chunks:
            return
        with self._cond:
            if self._closed:
                return
            self._queue.extend(chunks)
            self._cond.notify_all()

    def stop(self) -> None:
        """Drop queued speech and kill the current `say` process."""
        with self._cond:
            self._epoch += 1
            self._queue.clear()
            proc = self._proc
            self._cond.notify_all()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.3)
                except Exception:
                    pass
        with self._cond:
            self._proc = None
            self._speaking = False
            self._cond.notify_all()

    def wait(self, timeout: Optional[float] = None, should_stop: Optional[Callable[[], bool]] = None) -> bool:
        """Wait until no speech is queued/playing. Returns True if drained."""
        import time as _time

        deadline = None if timeout is None else _time.monotonic() + timeout
        with self._cond:
            while self._speaking or self._queue:
                if self._closed:
                    return False
                if should_stop and should_stop():
                    return False
                remaining = None if deadline is None else deadline - _time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=0.1 if remaining is None else min(0.1, remaining))
                if should_stop and should_stop():
                    return False
            return True

    def speak_blocking(
        self, text: str, timeout: Optional[float] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> bool:
        self.speak(text)
        return self.wait(timeout=timeout, should_stop=should_stop)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._queue.clear()
            self._epoch += 1
            self._cond.notify_all()
        self.stop()
        with self._cond:
            self._closed = True
        self._worker.join(timeout=1.0)

    # ---------- worker ----------

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed and not self._queue:
                    return
                chunk = self._queue.popleft()
                self._speaking = True
                epoch = self._epoch
            proc: Optional[subprocess.Popen] = None
            try:
                args = [self._say_bin]
                if self._voice:
                    args += ["-v", self._voice]
                if self._rate:
                    args += ["-r", str(self._rate)]
                args.append(chunk)
                proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                with self._cond:
                    if self._epoch != epoch or self._closed:
                        stale = True
                        self._proc = None
                    else:
                        stale = False
                        self._proc = proc
                if stale:
                    self._kill(proc)
                    proc = None
                else:
                    stderr = proc.communicate()[1] if proc.stderr else b""
                    if proc.returncode not in (0, None, -15, -9) and self._on_error:
                        msg = (stderr or b"").decode("utf-8", "replace").strip()
                        self._on_error(f"TTS failed ({proc.returncode}): {msg or chunk}")
            except FileNotFoundError:
                if self._on_error:
                    self._on_error(f"TTS binary not found: {self._say_bin}")
            except Exception as exc:
                if self._on_error:
                    self._on_error(f"TTS error: {exc}")
            finally:
                if proc is not None and proc.poll() is None:
                    self._kill(proc)
                with self._cond:
                    if self._proc is proc:
                        self._proc = None
                    if not self._queue:
                        self._speaking = False
                    self._cond.notify_all()

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=0.3)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Chotu-TTS v0.3 backend (optional, tiny 0.95 MB ONNX model, CPU streaming)
# ---------------------------------------------------------------------------

class _ChotuStop(Exception):
    """Internal: the current utterance was superseded/stopped."""


class ChotuSpeaker:
    """Streaming neural TTS speaker with the same API as TTSSpeaker.

    Uses the tiny Chotu-TTS v0.3 ONNX model (~1 MB) with a lightweight espeak
    G2P (no torch/spacy), synthesising 24 kHz float32 audio in ~4-25 ms and
    playing it through `sounddevice`. `stop()` aborts the output stream
    immediately for barge-in.
    """

    SAMPLE_RATE = 24000
    VOICES = (
        "af_heart", "af_bella", "af_nicole",
        "am_adam", "am_fenrir", "am_michael",
        "bf_emma", "bm_lewis",
    )

    def __init__(
        self,
        *,
        voice: str = "af_heart",
        onnx_model: str = "int8_mm",
        volume: float = 1.0,
        on_error: Optional[Callable[[str], None]] = None,
        output_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._voice = voice if voice in self.VOICES else "af_heart"
        self._onnx_model = onnx_model
        self._gain = max(0.0, min(2.0, float(volume)))
        self._on_error = on_error
        self._output_factory = output_factory

        self._cond = threading.Condition()
        self._queue: collections.deque[str] = collections.deque()
        self._speaking = False
        self._closed = False
        self._epoch = 0
        self._stream: Any = None

        self._load_lock = threading.Lock()
        self._tts: Any = None
        self._vocab: dict[str, int] = {}
        self._g2p: Any = None
        self._voice_vec: Any = None

        self._worker = threading.Thread(target=self._run, name="shadow-tts-chotu", daemon=True)
        self._worker.start()

    # ---------- availability / lifecycle ----------

    @staticmethod
    def available() -> bool:
        try:
            import onnxruntime  # noqa: F401
            import chotu_tts  # noqa: F401
            from misaki import espeak  # noqa: F401
            return True
        except Exception:
            return False

    @property
    def is_speaking(self) -> bool:
        with self._cond:
            return self._speaking or bool(self._queue)

    def warmup(self) -> float:
        """Load the ONNX model/voice/G2P and prime inference; returns ms.

        The tiny priming pass avoids paying first-inference overhead on the
        first user reply.
        """
        import time as _time
        t0 = _time.perf_counter()
        self._load()
        for _ in self._synth("Ready."):
            pass
        return (_time.perf_counter() - t0) * 1000.0

    def speak(self, text: str) -> None:
        chunks = split_for_tts(text)
        if not chunks:
            return
        with self._cond:
            if self._closed:
                return
            self._queue.extend(chunks)
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._epoch += 1
            self._queue.clear()
            stream = self._stream
            self._stream = None
            self._speaking = False
            self._cond.notify_all()
        self._abort_stream(stream)

    def wait(self, timeout: Optional[float] = None, should_stop: Optional[Callable[[], bool]] = None) -> bool:
        import time as _time
        deadline = None if timeout is None else _time.monotonic() + timeout
        with self._cond:
            while self._speaking or self._queue:
                if self._closed:
                    return False
                if should_stop and should_stop():
                    return False
                remaining = None if deadline is None else deadline - _time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=0.1 if remaining is None else min(0.1, remaining))
                if should_stop and should_stop():
                    return False
            return True

    def speak_blocking(
        self, text: str, timeout: Optional[float] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> bool:
        self.speak(text)
        return self.wait(timeout=timeout, should_stop=should_stop)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._epoch += 1
            self._queue.clear()
            stream = self._stream
            self._stream = None
            self._speaking = False
            self._cond.notify_all()
        self._abort_stream(stream)
        self._worker.join(timeout=1.0)

    # ---------- model ----------

    def _load(self) -> None:
        if self._tts is not None:
            return
        with self._load_lock:
            if self._tts is not None:
                return
            import json

            from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
            from chotu_tts.cli.voices import load_voice
            from misaki.espeak import EspeakG2P

            vocab_path = get_vocab_path()
            self._vocab = json.loads(open(vocab_path, encoding="utf-8").read())
            tts = OnnxBackend(
                model_path=get_onnx_model_path(self._onnx_model),
                vocab_path=vocab_path,
                sample_rate=self.SAMPLE_RATE,
            )
            self._g2p = EspeakG2P("en-gb" if self._voice.startswith(("bf_", "bm_")) else "en-us")
            self._voice_vec = load_voice(get_voice_path(self._voice), dim=tts.voice_dim)
            self._tts = tts

    def _synth(self, text: str):
        assert self._tts is not None and self._g2p is not None
        ipa, _ = self._g2p(text)
        vocab = self._vocab
        ids = [0]
        for ch in ipa:
            idx = vocab.get(ch)
            if idx is not None:
                ids.append(int(idx))
        ids.append(0)
        if len(ids) <= 2:
            raise ValueError(f"No phonemes produced for: {text!r}")
        for chunk in self._tts._synth_ids(ids, self._voice_vec):
            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if arr.size:
                if self._gain != 1.0:
                    arr = arr * self._gain
                yield arr

    # ---------- playback ----------

    def _default_output(self) -> Any:
        import sounddevice as sd
        return sd.OutputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=OUTPUT_DEVICE,
        )

    @staticmethod
    def _abort_stream(stream: Any) -> None:
        if stream is None:
            return
        for name in ("abort", "stop"):
            fn = getattr(stream, name, None)
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
        close = getattr(stream, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                pass

    def _open_stream(self) -> Any:
        factory = self._output_factory or self._default_output
        stream = factory()
        start = getattr(stream, "start", None)
        if start is not None:
            try:
                start()
            except Exception:
                pass
        return stream

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if self._closed and not self._queue:
                    return
                text = self._queue.popleft()
                if not self._speaking:
                    self._speaking = True
                epoch = self._epoch
            stream: Any = None
            try:
                self._load()
                stream = self._open_stream()
                with self._cond:
                    stale = epoch != self._epoch or self._closed
                    if not stale:
                        self._stream = stream
                if stale:
                    self._abort_stream(stream)
                    stream = None
                    continue
                while True:
                    for audio in self._synth(text):
                        with self._cond:
                            if epoch != self._epoch or self._closed:
                                raise _ChotuStop()
                        stream.write(audio.reshape(-1, 1))
                    with self._cond:
                        if epoch != self._epoch or self._closed:
                            raise _ChotuStop()
                        if not self._queue:
                            break
                        text = self._queue.popleft()
                # Drain the hardware buffer (blocks until playback finishes).
                with self._cond:
                    if self._stream is stream:
                        self._stream = None
                try:
                    stop = getattr(stream, "stop", None)
                    if stop is not None:
                        stop()
                    close = getattr(stream, "close", None)
                    if close is not None:
                        close()
                except Exception:
                    self._abort_stream(stream)
                stream = None
            except _ChotuStop:
                self._abort_stream(stream)
                stream = None
            except Exception as exc:
                if self._on_error:
                    try:
                        self._on_error(f"Chotu TTS error: {type(exc).__name__}: {exc}")
                    except Exception:
                        pass
                self._abort_stream(stream)
                stream = None
            finally:
                if stream is not None:
                    self._abort_stream(stream)
                with self._cond:
                    if self._stream is stream:
                        self._stream = None
                    if not self._queue and epoch == self._epoch:
                        self._speaking = False
                    self._cond.notify_all()


def make_speaker(
    *, on_error: Optional[Callable[[str], None]] = None
) -> Any:
    """Create the configured TTS backend: auto | chotu | say.

    `auto` prefers macOS `say` for natural voice quality and falls back to
    Chotu-TTS when `say` is unavailable; set SHADOW_TTS_BACKEND=chotu to opt
    into the tiny neural streaming voice explicitly.
    """
    backend = (TTS_BACKEND or "auto").strip().lower()
    if backend == "auto":
        use_chotu = not TTSSpeaker.available(TTS_BIN) and ChotuSpeaker.available()
    elif backend == "chotu":
        use_chotu = ChotuSpeaker.available()
    else:
        use_chotu = False
    if use_chotu:
        try:
            return ChotuSpeaker(
                voice=CHOTU_VOICE,
                onnx_model=CHOTU_ONNX_MODEL,
                volume=TTS_VOLUME,
                on_error=on_error,
            )
        except Exception as exc:
            if on_error:
                on_error(f"Chotu TTS init failed, falling back to say: {exc}")
    return TTSSpeaker(
        say_bin=TTS_BIN,
        voice=TTS_VOICE,
        rate=TTS_RATE,
        on_error=on_error,
    )
