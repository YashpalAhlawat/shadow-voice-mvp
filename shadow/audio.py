"""Audio helpers and a memory-bounded VAD segmenter.

The segmenter owns a single pre-allocated buffer (15 s @ 16 kHz = 480 KB)
that is reused for every utterance; nothing is allocated per audio block.
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .config import (
    BLOCK_MS,
    BLOCK_SIZE,
    CHANNELS,
    MAX_UTTERANCE_MS,
    MIN_UTTERANCE_MS,
    SAMPLE_RATE,
    SILENCE_END_MS,
    SPEECH_START_BLOCKS,
    VAD_RMS_THRESHOLD,
)


@dataclass
class Utterance:
    audio: np.ndarray  # int16 mono @ 16 kHz
    dur_ms: int
    rms: float


class VadSegmenter:
    """Energy VAD that turns a stream of 30 ms blocks into utterances."""

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        block_size: int = BLOCK_SIZE,
        block_ms: int = BLOCK_MS,
        rms_threshold: float = VAD_RMS_THRESHOLD,
        speech_start_blocks: int = SPEECH_START_BLOCKS,
        silence_end_ms: int = SILENCE_END_MS,
        min_utterance_ms: int = MIN_UTTERANCE_MS,
        max_utterance_ms: int = MAX_UTTERANCE_MS,
        preroll_blocks: int = 2,
    ) -> None:
        self.block_size = block_size
        self.block_ms = block_ms
        self.rms_threshold = rms_threshold
        self.speech_start_blocks = max(1, speech_start_blocks)
        self.silence_end_ms = silence_end_ms
        self.min_utterance_ms = min_utterance_ms
        self.max_utterance_ms = max_utterance_ms
        self.preroll_blocks = max(0, preroll_blocks)

        max_samples = int(sample_rate * max_utterance_ms / 1000)
        self._max_samples = max_samples
        self._audio = np.empty(max_samples, dtype=np.int16)
        self._ring = np.zeros((self.preroll_blocks, block_size), dtype=np.int16)
        self._ring_count = 0
        self._ring_pos = 0
        self._cand = np.empty((self.speech_start_blocks, block_size), dtype=np.int16)

        self.in_speech = False
        self._voiced_run = 0
        self._n = 0
        self._ms = 0
        self._silence_ms = 0
        self._sum_sq = 0.0

    # ---------- state ----------

    def reset(self) -> None:
        self.in_speech = False
        self._voiced_run = 0
        self._n = 0
        self._ms = 0
        self._silence_ms = 0
        self._sum_sq = 0.0
        self._ring_count = 0
        self._ring_pos = 0

    def _append(self, block: np.ndarray, sum_sq: float) -> bool:
        n = block.size
        if self._n + n > self._max_samples:
            return False
        self._audio[self._n : self._n + n] = block
        self._n += n
        self._ms += self.block_ms
        self._sum_sq += sum_sq
        return True

    def _remember_preroll(self, block: np.ndarray) -> None:
        if self.preroll_blocks <= 0:
            return
        self._ring[self._ring_pos] = block
        self._ring_pos = (self._ring_pos + 1) % self.preroll_blocks
        self._ring_count = min(self.preroll_blocks, self._ring_count + 1)

    def _start_speech(self) -> None:
        self._n = 0
        self._ms = 0
        self._sum_sq = 0.0
        self._silence_ms = 0
        # oldest -> newest pre-roll
        if self._ring_count:
            start = (self._ring_pos - self._ring_count) % self.preroll_blocks
            for i in range(self._ring_count):
                block = self._ring[(start + i) % self.preroll_blocks]
                self._append(block, float(np.dot(block, block)))
        for i in range(self._voiced_run):
            block = self._cand[i]
            self._append(block, float(np.dot(block, block)))
        self.in_speech = True
        self._voiced_run = 0

    # ---------- streaming API ----------

    def process(self, block: np.ndarray) -> Optional[Utterance]:
        """Consume one block (int16, 480 samples). Returns utterance on endpoint."""
        if block.ndim > 1:
            block = block[:, 0]
        if block.size == 0:
            return None
        if block.size > self.block_size:
            block = block[: self.block_size]
        elif block.size < self.block_size:
            padded = np.zeros(self.block_size, dtype=np.int16)
            padded[: block.size] = block
            block = padded

        if block.dtype != np.int16:
            block = block.astype(np.int16)
        b = block.astype(np.float32)
        sum_sq = float(np.dot(b, b))
        rms = math.sqrt(sum_sq / b.size)
        is_voice = rms >= self.rms_threshold

        if not self.in_speech:
            if is_voice:
                self._cand[self._voiced_run] = block
                self._voiced_run += 1
                if self._voiced_run >= self.speech_start_blocks:
                    self._start_speech()
            else:
                self._voiced_run = 0
                self._remember_preroll(block)
            return None

        # currently inside an utterance
        added = self._append(block, sum_sq)
        if is_voice:
            self._silence_ms = 0
        else:
            self._silence_ms += self.block_ms

        limit_hit = (not added) or self._ms >= self.max_utterance_ms
        if not limit_hit and self._silence_ms < self.silence_end_ms:
            return None
        return self._finish()

    def _finish(self) -> Optional[Utterance]:
        dur_ms = self._ms
        n = self._n
        rms = math.sqrt(self._sum_sq / n) if n else 0.0
        audio = self._audio[:n].copy()
        self.reset()
        if dur_ms < self.min_utterance_ms or n == 0:
            return None
        return Utterance(audio=audio, dur_ms=dur_ms, rms=rms)


# ---------- WAV helpers ----------

def read_wav_int16(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a mono 16-bit PCM WAV as int16 (resampled to 16 kHz if needed)."""
    with wave.open(str(path), "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit PCM wav, got {width * 8}-bit: {path}")
    audio = np.frombuffer(frames, dtype="<i2")
    if channels > 1:
        audio = audio[::channels]
    audio = audio.astype(np.int16, copy=False)
    if rate != SAMPLE_RATE and audio.size:
        # Linear resample is enough for speech input in tests / simulations.
        n_out = int(round(audio.size * SAMPLE_RATE / rate))
        x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        audio = np.interp(x_new, x_old, audio.astype(np.float32)).astype(np.int16)
        rate = SAMPLE_RATE
    return audio, rate


def write_wav_int16(path: str | Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    audio = np.asarray(audio, dtype="<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.tobytes())


def stream_blocks(audio: np.ndarray, block_size: int = BLOCK_SIZE):
    """Yield fixed-size int16 blocks from an audio array."""
    audio = np.asarray(audio, dtype=np.int16)
    for i in range(0, audio.size, block_size):
        chunk = audio[i : i + block_size]
        if chunk.size < block_size:
            pad = np.zeros(block_size, dtype=np.int16)
            pad[: chunk.size] = chunk
            chunk = pad
        yield chunk
