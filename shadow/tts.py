"""Thread-safe macOS `say` wrapper with instant interruption."""

from __future__ import annotations

import collections
import shutil
import subprocess
import threading
from typing import Callable, Optional

from .config import TTS_RATE, TTS_VOICE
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
