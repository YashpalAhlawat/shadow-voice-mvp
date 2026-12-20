#!/usr/bin/env python3
"""End-to-end verification for Shadow.

Feeds real synthesized speech (macOS `say` -> 16 kHz WAV) through the real
controller pipeline (VAD -> Whisper -> wake word -> tools/LLM -> TTS) and
asserts that the expected reply is handed to TTS.

TTS is invoked through a recording `say` shim so we can verify:
  - which text chunks were spoken, and in what order
  - that barge-in actually kills the speaking process mid-sentence
  - how fast the first TTS chunk is requested

Run:
    source .venv/bin/activate
    python verify_e2e.py            # full suite (loads LLM once for chat test)
    python verify_e2e.py --no-llm   # skip the LLM/barge-in tests (fast)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from shadow.audio import read_wav_int16, stream_blocks, write_wav_int16  # noqa: E402
from shadow.config import BLOCK_SIZE, SAMPLE_RATE  # noqa: E402
from shadow.controller import LISTENING, SPEAKING, ShadowController  # noqa: E402
from shadow.tts import ChotuSpeaker, TTSSpeaker, make_speaker  # noqa: E402

FAKE_SAY_SRC = r'''#!/usr/bin/env python3
import json, os, signal, sys, time
log = os.environ["FAKE_SAY_LOG"]
args = sys.argv[1:]
text = args[-1] if args else ""

def rec(event):
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": event, "text": text, "args": args, "t": time.time()}) + "\n")

def on_term(signum, frame):
    rec("killed")
    raise SystemExit(0)

signal.signal(signal.SIGTERM, on_term)
rec("start")
words = max(1, len(text.split()))
dur = float(os.environ.get("FAKE_SAY_WORD_SECS", "0.06")) * words + float(os.environ.get("FAKE_SAY_BASE_SECS", "0.08"))
time.sleep(dur)
rec("done")
'''


class Result:
    def __init__(self) -> None:
        self.items: list[tuple[str, bool, str]] = []

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        self.items.append((name, bool(cond), detail))
        mark = "PASS" if cond else "FAIL"
        print(f"  [{mark}] {name}" + (f" - {detail}" if detail else ""))
        return bool(cond)

    @property
    def failed(self) -> int:
        return sum(1 for _, ok, _ in self.items if not ok)


class Harness:
    def __init__(self, tmp: Path, word_secs: float = 0.06) -> None:
        self.tmp = tmp
        self.say_log = tmp / "fake_say.jsonl"
        self.fake_say = tmp / "fake_say"
        self.fake_say.write_text(FAKE_SAY_SRC)
        self.fake_say.chmod(0o755)
        os.environ["FAKE_SAY_LOG"] = str(self.say_log)
        os.environ["FAKE_SAY_WORD_SECS"] = str(word_secs)
        os.environ["FAKE_SAY_BASE_SECS"] = "0.08"

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.log_lines: list[tuple[float, str]] = []
        self.status: str = ""
        self.mode: str = ""
        self.tts_errors: list[str] = []

        os.environ["SHADOW_LOG_DIR"] = str(tmp)

        self.tts = TTSSpeaker(
            say_bin=str(self.fake_say),
            voice=None,
            rate=190,
            on_error=lambda msg: self.tts_errors.append(msg),
        )
        self.controller = ShadowController(
            self._on_event,
            use_mic=False,
            preload_llm=False,
            notes_path=tmp / "notes.jsonl",
            events_path=tmp / "events.jsonl",
            tts=self.tts,
        )

    # ---------- event capture ----------

    def _on_event(self, kind: str, payload: Any) -> None:
        now = time.time()
        with self._cond:
            if kind == "log":
                self.log_lines.append((now, str(payload)))
            elif kind == "status":
                self.status = str(payload)
            elif kind == "mode":
                self.mode = str(payload)
            self._cond.notify_all()

    def log_count(self) -> int:
        with self._lock:
            return len(self.log_lines)

    def logs_since(self, index: int) -> list[str]:
        with self._lock:
            return [line for _, line in self.log_lines[index:]]

    def wait_for_log(
        self, pred: Callable[[str], bool], start: int = 0, timeout: float = 10.0
    ) -> Optional[str]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for _, line in self.log_lines[start:]:
                    if pred(line):
                        return line
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)

    def wait_until(self, pred: Callable[[], bool], timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if pred():
                return True
            time.sleep(0.02)
        return bool(pred())

    # ---------- TTS log ----------

    def say_entries(self) -> list[dict[str, Any]]:
        for _ in range(3):
            try:
                if not self.say_log.exists():
                    return []
                text = self.say_log.read_text(encoding="utf-8")
                return [json.loads(line) for line in text.splitlines() if line.strip()]
            except Exception:
                time.sleep(0.01)
        return []

    def new_speech_started(self, say_index: int) -> bool:
        return any(e.get("event") == "start" for e in self.say_entries()[say_index:])

    def wait_new_speech_started(self, say_index: int, timeout: float = 10.0) -> Optional[dict[str, Any]]:
        found: list[dict[str, Any]] = []

        def check() -> bool:
            found.clear()
            found.extend(e for e in self.say_entries()[say_index:] if e.get("event") == "start")
            return bool(found)

        if self.wait_until(check, timeout):
            return found[0]
        return None

    def wait_new_speech_done(self, say_index: int, timeout: float = 10.0) -> list[dict[str, Any]]:
        self.wait_until(
            lambda: any(e.get("event") in ("done", "killed") for e in self.say_entries()[say_index:]),
            timeout,
        )
        return self.say_entries()[say_index:]

    # ---------- actions ----------

    def boot_and_listen(self) -> bool:
        if not self.controller.wait_ready(60):
            return False
        return self.controller.start_listening()

    def feed_wav(self, wav: Path, trailing_silence_ms: int = 600) -> None:
        audio, _ = read_wav_int16(wav)
        self.controller.feed_pcm(audio, trailing_silence_ms=trailing_silence_ms)

    def wait_listening(self, timeout: float = 15.0) -> bool:
        """Wait until a turn is finished and post-TTS echo guard has elapsed."""
        ok = self.wait_until(
            lambda: self.controller.state == LISTENING
            and time.time() >= getattr(self.controller, "_post_tts_guard_until", 0.0),
            timeout,
        )
        time.sleep(0.03)
        return ok

    def close(self) -> None:
        try:
            self.controller.shutdown()
        except Exception:
            pass


# ---------- speech fixtures ----------

def synthesize(text: str, path: Path, voice: str = "Samantha") -> Path:
    if path.exists():
        return path
    if not shutil.which("say") or not shutil.which("afconvert"):
        raise RuntimeError("macOS `say` and `afconvert` are required for verification fixtures")
    aiff = path.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True, timeout=30)
    subprocess.run(
        ["afconvert", str(aiff), str(path), "-d", "LEI16@16000", "-c", "1"],
        check=True,
        timeout=30,
    )
    try:
        aiff.unlink()
    except OSError:
        pass
    return path


def last_event(events_path: Path) -> dict[str, Any]:
    if not events_path.exists():
        return {}
    lines = [ln for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return {}
    return json.loads(lines[-1])


# ---------- scenarios ----------

def run_suite(tmp: Path, include_llm: bool = True, keep: bool = False) -> int:
    res = Result()
    fixtures = {
        "time": synthesize("Shadow, what time is it?", tmp / "time.wav"),
        "time_nowake": synthesize("what time is it?", tmp / "time_nowake.wav"),
        "your_time": synthesize("What is your time?", tmp / "your_time.wav"),
        "weather": synthesize("The weather is nice today.", tmp / "weather.wav"),
        "misheard": synthesize("Shatter, what is that time?", tmp / "misheard.wav"),
        "misheard_time": synthesize("Shadow in the time.", tmp / "misheard_time.wav"),
        "wake_only": synthesize("Shadow", tmp / "wake_only.wav"),
        "remember": synthesize("Shadow, remember to buy milk.", tmp / "remember.wav"),
        "list": synthesize("Shadow, list my notes.", tmp / "list.wav"),
        "timer": synthesize("Shadow, set a timer for 1 second.", tmp / "timer.wav"),
        "canned": synthesize("Shadow, what can you do?", tmp / "canned.wav"),
        "joke": synthesize("Shadow, tell me a quick joke.", tmp / "joke.wav", voice="Aman"),
    }
    for name, path in fixtures.items():
        audio, _ = read_wav_int16(path)
        rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
        print(f"[fixture] {name:11} {audio.size / SAMPLE_RATE:4.2f}s rms={rms:5.0f}  {path.name}")

    h = Harness(tmp)
    events_path = tmp / "events.jsonl"
    timings: list[str] = []

    try:
        if not h.boot_and_listen():
            res.check("controller boot + always-on", False, f"ready={h.controller.stt_ready} listening={h.controller.listening}")
            return finish(res, h, timings)
        res.check("controller boot + always-on", True)
        res.check("agent uses whisper-base by default", "whisper-base" in h.controller.agent.whisper_model,
                  h.controller.agent.whisper_model)
        res.check("chat model is NOT loaded at startup (lazy memory saving)",
                  h.controller.agent.model is None)

        # ---- 1) Wake + time: must hit the deterministic fast path (no LLM) ----
        print("\n[scenario] voice: Shadow, what time is it?")
        idx, say_idx = h.log_count(), len(h.say_entries())
        t_feed = time.perf_counter()
        h.feed_wav(fixtures["time"])
        shadow_line = h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        ev = last_event(events_path)
        reply = (first_say or {}).get("text", "")
        res.check("voice command answered", shadow_line is not None, shadow_line or "")
        res.check("reply came from fast_tool engine (no LLM)", ev.get("engine") == "fast_tool",
                  f"engine={ev.get('engine')}")
        res.check("LLM still unloaded after time query", h.controller.agent.model is None)
        res.check("TTS received time reply", bool(re.search(r"It's \d{1,2}:\d{2} [AP]M on ", reply)), reply)
        wall_ms = (time.perf_counter() - t_feed) * 1000
        think_ms = float(ev.get("latency_ms", {}).get("turn_total", -1))
        stt_ms = float(ev.get("stt_ms", -1))
        timings.append(
            f"time query: stt={stt_ms:.0f}ms think={think_ms:.0f}ms wall_to_tts_done~{wall_ms:.0f}ms"
        )
        print(f"  [metric] stt={stt_ms:.0f}ms think={think_ms:.0f}ms wall~{wall_ms:.0f}ms reply={reply!r}")
        res.check("fast-path thinking under 150 ms", 0 <= think_ms < 150, f"{think_ms:.1f} ms")

        # ---- 2) Misheard wake word + loose phrasing ("what is that time") ----
        print("\n[scenario] voice: Shatter, what is that time? (misheard wake + phrasing)")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.feed_wav(fixtures["misheard"])
        logs = h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        reply = (first_say or {}).get("text", "")
        heard_logs = [l for l in h.logs_since(idx) if l.startswith("[heard ")]
        res.check("misheard wake word accepted", logs is not None, "; ".join(heard_logs))
        res.check("misheard command routed to time tool", bool(re.search(r"It's \d{1,2}:\d{2} [AP]M", reply)), reply)

        # ---- 2b) Garbled time phrase: "Shadow in the time." ----
        print("\n[scenario] voice: Shadow in the time. (garbled time phrase on fast path)")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.wait_listening(timeout=8)
        h.controller.follow_up_deadline = 0.0
        h.feed_wav(fixtures["misheard_time"])
        logs = h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        reply = (first_say or {}).get("text", "")
        res.check("garbled 'in the time' answered via fast tool",
                  logs is not None and "/fast_tool " in logs and bool(re.search(r"It's \d{1,2}:\d{2} [AP]M", reply)),
                  logs or reply)

        # ---- 3) Follow-up window: a reply invites a natural follow-up ----
        print("\n[scenario] voice follow-up within window: what time is it? (no wake word)")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.wait_listening(timeout=8)
        h.feed_wav(fixtures["time_nowake"])
        follow_line = h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        res.check("follow-up within window answered without wake word",
                  follow_line is not None and bool(first_say), (first_say or {}).get("text", ""))

        # ---- 3b) Outside the follow-up window the wake word is required ----
        print("\n[scenario] voice: The weather is nice today. (no wake word, follow-up expired)")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.controller.follow_up_deadline = 0.0  # simulate the window expiring
        h.feed_wav(fixtures["weather"])
        ignored = h.wait_for_log(lambda l: l.startswith("[ignored"), idx, timeout=8)
        time.sleep(0.35)
        res.check("no-wake chit-chat ignored", ignored is not None, ignored or "")
        res.check("ignored speech produced no TTS", not h.new_speech_started(say_idx))
        h.wait_listening(timeout=5)

        # ---- 3c) Wake-word recovery for dropped "Shadow" on clear commands ----
        print("\n[scenario] voice: What is your time? (wake dropped by STT; deterministic recovery)")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.controller.follow_up_deadline = 0.0
        h.feed_wav(fixtures["your_time"])
        recovered = h.wait_for_log(lambda l: "recovered deterministic command" in l, idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        reply = (first_say or {}).get("text", "")
        res.check("dropped wake recovered for time command", recovered is not None, recovered or "")
        res.check("recovered time command answered with TTS",
                  bool(re.search(r"It's \d{1,2}:\d{2} [AP]M on ", reply)), reply)

        # ---- 4) Wake-only then paused command ----
        print("\n[scenario] voice: 'Shadow' -> pause -> 'what time is it?'")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.feed_wav(fixtures["wake_only"])
        wake_wait = h.wait_for_log(lambda l: l.startswith("[wake]"), idx, timeout=8)
        res.check("wake-only enters command wait", wake_wait is not None, wake_wait or "")
        h.wait_listening(timeout=5)
        idx2 = h.log_count()
        h.feed_wav(fixtures["time_nowake"])
        ans = h.wait_for_log(lambda l: l.startswith("[shadow "), idx2, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        res.check("paused command answered without repeating wake word",
                  ans is not None and bool(first_say), (first_say or {}).get("text", ""))

        # ---- 5) Notes tool ----
        print("\n[scenario] voice: remember / list notes")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.feed_wav(fixtures["remember"])
        h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        saved = h.wait_until(lambda: (tmp / "notes.jsonl").exists() and "buy milk" in (tmp / "notes.jsonl").read_text(), 2)
        res.check("note saved to disk", saved)
        res.check("TTS confirms note", "remember" in (first_say or {}).get("text", "").lower(), (first_say or {}).get("text", ""))

        idx, say_idx = h.log_count(), len(h.say_entries())
        h.feed_wav(fixtures["list"])
        h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        first_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_new_speech_done(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        res.check("list notes reply includes saved note", "buy milk" in (first_say or {}).get("text", "").lower(),
                  (first_say or {}).get("text", ""))

        # ---- 6) Timer fires and speaks ----
        print("\n[scenario] voice: set a 1 second timer -> timer announcement")
        idx, say_idx = h.log_count(), len(h.say_entries())
        h.feed_wav(fixtures["timer"])
        h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=8)
        set_say = h.wait_new_speech_started(say_idx, timeout=8)
        h.wait_listening(timeout=8)
        res.check("timer set reply", "timer set" in (set_say or {}).get("text", "").lower(), (set_say or {}).get("text", ""))
        done_line = h.wait_for_log(lambda l: l.startswith("[timer]"), idx, timeout=6)
        res.check("timer callback fired", done_line is not None, done_line or "")
        res.check("timer announcement spoken",
                  h.wait_until(lambda: any("Timer done" in e.get("text", "") and e.get("event") == "done"
                                           for e in h.say_entries()[say_idx:]), 5))
        h.wait_listening(timeout=8)

        if include_llm:
            # ---- 7) Lazy LLM load + streaming response ----
            print("\n[scenario] voice: tell me a quick joke (lazy LLM streaming)")
            idx, say_idx = h.log_count(), len(h.say_entries())
            t0 = time.perf_counter()
            h.feed_wav(fixtures["joke"])
            shadow_line = h.wait_for_log(lambda l: l.startswith("[shadow "), idx, timeout=90)
            load_ms = (time.perf_counter() - t0) * 1000
            h.wait_until(
                lambda: any(e.get("event") == "done" for e in h.say_entries()[say_idx:]),
                timeout=30,
            )
            h.wait_listening(timeout=30)
            ev = last_event(events_path)
            starts = [e for e in h.say_entries()[say_idx:] if e.get("event") == "start"]
            reply = " ".join(e.get("text", "") for e in starts)
            res.check("LLM loaded lazily on first chat question", h.controller.agent.model is not None)
            res.check("LLM reply generated and spoken", bool(reply.strip()) and shadow_line is not None,
                      f"{len(starts)} TTS chunk(s): {reply[:90]!r}")
            res.check("LLM engine used", ev.get("engine") in ("llm", "llm_tool"), f"engine={ev.get('engine')}")
            timings.append(
                f"first LLM question (incl. one-time {ev.get('error') or 'load'}): wall={load_ms:.0f}ms, "
                f"first_chunk={ev.get('latency_ms', {}).get('first_chunk')}ms, total={ev.get('latency_ms', {}).get('turn_total')}ms"
            )
            print(f"  [metric] include-load wall={load_ms:.0f}ms event={json.dumps(ev.get('latency_ms'))}")

            # ---- 8) Full-duplex barge-in ----
            print("\n[scenario] full-duplex: play long reply, simulate speaker echo, then interrupt with voice")
            os.environ["FAKE_SAY_WORD_SECS"] = "0.12"  # make canned reply ~2s so it is interruptible
            idx, say_idx = h.log_count(), len(h.say_entries())
            h.feed_wav(fixtures["canned"])
            started = h.wait_new_speech_started(say_idx, timeout=10)
            res.check("long reply started speaking", started is not None, (started or {}).get("text", "")[:60])
            # Echo phase: own speaker at RMS 320 for ~0.5 s (must NOT trigger barge-in)
            echo_block = np.full(BLOCK_SIZE, 320, dtype=np.int16)
            for _ in range(17):
                h.controller.feed_block(echo_block)
                time.sleep(0.03)
            barge_during_echo = [l for l in h.logs_since(idx) if "barge-in" in l]
            res.check("speaker echo alone does not trigger barge-in", not barge_during_echo, str(barge_during_echo))
            # User barges in with a command (no wake word needed mid-conversation)
            barge_wav, _ = read_wav_int16(fixtures["time_nowake"])
            pad = np.zeros(int(SAMPLE_RATE * 0.7), dtype=np.int16)
            for block in stream_blocks(np.concatenate([barge_wav, pad]), BLOCK_SIZE):
                h.controller.feed_block(block)
                time.sleep(0.03)
            barge_line = h.wait_for_log(lambda l: "barge-in" in l, idx, timeout=6)
            res.check("barge-in detected and TTS interrupted", barge_line is not None, barge_line or "")
            first_entries = h.say_entries()[say_idx:]
            first_text = (started or {}).get("text", "")
            killed = [e for e in first_entries if e.get("event") == "killed" and e.get("text") == first_text]
            res.check("interrupted TTS process was killed mid-reply", bool(killed),
                      f"killed={len(killed)} of first chunk")
            after_barge_idx = h.log_count()
            # wait for the interrupting command to be answered by TTS
            ok_reply = h.wait_until(
                lambda: any(re.search(r"It's \d{1,2}:\d{2} [AP]M", e.get("text", "")) and e.get("event") in ("start", "done")
                            for e in h.say_entries()[say_idx + len(first_entries) - 1:]),
                timeout=12,
            )
            if not ok_reply:
                ok_reply = h.wait_until(
                    lambda: any(re.search(r"It's \d{1,2}:\d{2} [AP]M", e.get("text", ""))
                                for e in h.say_entries()[say_idx:] if e.get("text") != first_text),
                    timeout=8,
                )
            res.check("interrupting voice command answered with TTS", ok_reply,
                      str([e.get("text") for e in h.say_entries()[say_idx:] if e.get("event") == "start"]))
            h.wait_listening(timeout=15)
            res.check("controller listening again after barge-in", h.controller.state == LISTENING, h.controller.state)

        # ---- 9) Real macOS `say` can synthesize the reply to audio (not just the shim) ----
        print("\n[scenario] real `say` synthesis check")
        reply_text = "It's 11:37 PM on Sunday, December 20."
        aiff = tmp / "real_tts.aiff"
        real_ok = False
        try:
            subprocess.run(["say", "-o", str(aiff), reply_text], check=True, timeout=20)
            real_ok = aiff.exists() and aiff.stat().st_size > 2000
        except Exception as exc:
            res.check("real say synthesis", False, str(exc))
        if real_ok:
            res.check("real say synthesis produces audio", True, f"{aiff.stat().st_size} bytes")
        res.check("no TTS subprocess errors", not h.tts_errors, "; ".join(h.tts_errors))

        # ---- 10) Chotu-TTS v0.3 neural backend (optional, default when installed) ----
        print("\n[scenario] Chotu-TTS v0.3 neural TTS backend (streaming + abort)")
        if not ChotuSpeaker.available():
            res.check("Chotu-TTS backend available", True, "not installed - macOS say fallback")
        else:
            class _FakeOutputStream:
                def __init__(self, delay: float = 0.0) -> None:
                    self.delay = delay
                    self.writes: list[np.ndarray] = []
                    self.times: list[float] = []
                    self.lock = threading.Lock()
                    self.started = False
                    self.stopped = False
                    self.aborted = False
                    self.closed = False

                def start(self) -> None:
                    self.started = True

                def write(self, data: Any) -> None:
                    if self.aborted or self.closed:
                        return
                    if self.delay:
                        time.sleep(self.delay)
                    if self.aborted or self.closed:
                        return
                    with self.lock:
                        self.writes.append(np.asarray(data, dtype=np.float32).reshape(-1).copy())
                        self.times.append(time.perf_counter())

                def stop(self) -> None:
                    self.stopped = True

                def abort(self) -> None:
                    self.aborted = True

                def close(self) -> None:
                    self.closed = True

            streams: list[_FakeOutputStream] = []
            delay = [0.0]
            errors: list[str] = []

            def factory() -> _FakeOutputStream:
                stream = _FakeOutputStream(delay[0])
                streams.append(stream)
                return stream

            spk = ChotuSpeaker(voice="af_heart", output_factory=factory, on_error=errors.append)
            try:
                warm_ms = spk.warmup()
                res.check("Chotu-TTS loads + primes tiny ONNX model",
                          0 <= warm_ms < 15000, f"{warm_ms:.0f} ms ({type(spk).__name__})")

                t0 = time.perf_counter()
                drained = spk.speak_blocking("It's 10:45 AM on Monday, December 21.", timeout=10.0)
                wait_ms = (time.perf_counter() - t0) * 1000.0
                out = streams[-1]
                with out.lock:
                    chunks = list(out.writes)
                    first_ms = (out.times[0] - t0) * 1000.0 if out.times else -1.0
                audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
                dur = audio.size / ChotuSpeaker.SAMPLE_RATE
                peak = float(np.max(np.abs(audio))) if audio.size else 0.0
                res.check("Chotu-TTS streams non-silent audio faster than realtime",
                          drained and dur > 1.0 and peak > 0.05 and wait_ms < dur * 1000.0,
                          f"dur={dur:.2f}s synth={wait_ms:.0f}ms peak={peak:.2f}")
                res.check("Chotu-TTS first audio chunk is fast",
                          0.0 <= first_ms < 500.0, f"first_chunk={first_ms:.1f}ms")
                res.check("Chotu-TTS uses/tears down output stream cleanly",
                          out.started and out.stopped and out.closed,
                          f"started={out.started} stopped={out.stopped} closed={out.closed}")

                wav = tmp / "chotu_reply.wav"
                write_wav_int16(wav, (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2"),
                                ChotuSpeaker.SAMPLE_RATE)
                heard = h.controller.agent.transcribe(read_wav_int16(wav)[0])
                res.check("Whisper transcribes Chotu-TTS speech intelligibly",
                          bool(re.search(r"10|time|monday", heard, re.I)), heard)
                timings.append(
                    f"chotu tts: warm={warm_ms:.0f}ms first_chunk={first_ms:.1f}ms "
                    f"synth={wait_ms:.0f}ms for {dur:.2f}s audio"
                )

                # Interrupt a long utterance mid-stream with a deliberately slow sink.
                delay[0] = 0.03
                long_text = (
                    "I can tell you the time, take and list notes, set timers, and just chat "
                    "with you. This is a longer reply so we can interrupt it in the middle."
                )
                before_streams = len(streams)
                spk.speak(long_text)
                started_ok = h.wait_until(
                    lambda: len(streams) > before_streams and bool(streams[-1].writes),
                    timeout=3.0,
                )
                active = streams[-1]
                with active.lock:
                    at_interrupt = len(active.writes)
                t_stop = time.perf_counter()
                spk.stop()
                stop_ms = (time.perf_counter() - t_stop) * 1000.0
                time.sleep(0.12)
                with active.lock:
                    after = len(active.writes)
                res.check("Chotu-TTS interruption aborts the active stream",
                          started_ok and active.aborted and after == at_interrupt,
                          f"writes {at_interrupt}->{after}, aborted={active.aborted}")
                res.check("Chotu-TTS stop returns immediately", stop_ms < 250.0, f"{stop_ms:.1f} ms")
                res.check("no Chotu-TTS errors", not errors, "; ".join(errors))

                import shadow.tts as tts_mod
                previous = tts_mod.TTS_BACKEND
                selected_say = selected_chotu = None
                try:
                    tts_mod.TTS_BACKEND = "auto"
                    selected_say = make_speaker(on_error=errors.append)
                    res.check("auto TTS backend prefers macOS say when available",
                              isinstance(selected_say, TTSSpeaker), type(selected_say).__name__)
                    tts_mod.TTS_BACKEND = "chotu"
                    selected_chotu = make_speaker(on_error=errors.append)
                    res.check("SHADOW_TTS_BACKEND=chotu selects ChotuSpeaker",
                              isinstance(selected_chotu, ChotuSpeaker), type(selected_chotu).__name__)
                finally:
                    tts_mod.TTS_BACKEND = previous
                    for selected in (selected_say, selected_chotu):
                        if selected is not None:
                            selected.close()
            finally:
                spk.close()

    except Exception as exc:
        import traceback
        traceback.print_exc()
        res.check("verification harness completed without exception", False, f"{type(exc).__name__}: {exc}")
    return finish(res, h, timings, keep=keep, tmp=tmp)


def finish(res: Result, h: Optional[Harness], timings: list[str], keep: bool = False, tmp: Optional[Path] = None) -> int:
    print("\n===== SUMMARY =====")
    passed = sum(1 for _, ok, _ in res.items if ok)
    total = len(res.items)
    print(f"checks: {passed}/{total} passed")
    if h is not None and res.failed:
        print("\n--- recent controller log lines ---")
        with h._lock:
            for _, line in h.log_lines[-40:]:
                print(" ", line[:220])
    for line in timings:
        print("perf:", line)
    try:
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss_mb *= 1024
        print(f"peak RSS: {rss_mb / (1024 * 1024):.0f} MB (models + verify harness)")
    except Exception:
        pass
    if tmp is not None:
        print(f"artifacts: {tmp}" + ("" if keep else " (removed)"))
    if h is not None:
        try:
            h.close()
        except Exception:
            pass
    if tmp is not None and not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    ok = res.failed == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="skip LLM and barge-in scenarios (fast)")
    parser.add_argument("--keep", action="store_true", help="keep temporary fixtures/logs")
    parser.add_argument("--dir", type=Path, default=None, help="use a specific temp directory")
    args = parser.parse_args()
    tmp = args.dir or Path(tempfile.mkdtemp(prefix="shadow_verify_"))
    tmp.mkdir(parents=True, exist_ok=True)
    if not shutil.which("say"):
        print("ERROR: macOS `say` not found", file=sys.stderr)
        sys.exit(2)
    code = run_suite(tmp, include_llm=not args.no_llm, keep=args.keep)
    sys.exit(code)


if __name__ == "__main__":
    main()
