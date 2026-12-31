"""Turn what somebody says to a voice assistant into a recording that tts-clone can speak from.

Assistants already send speech here to be transcribed. Nothing is kept unless a recording was asked for, then only
that request's audio, in memory until there is enough of it."""
from __future__ import annotations

import array
import io
import json
import re
import sys
import threading
import time
import wave
from email.message import Message
from pathlib import Path

from . import denoise

ENOUGH = 6.0  # seconds of speech; about 10 is better
WAIT = 90  # seconds until a recording that was asked for is given up
FRAME = 0.02
PAUSE = 0.3  # between two clips
PEAK = 0.8  # of full scale: a quiet recording makes a quiet voice


def wav_in(content_type: str, body: bytes) -> bytes | None:
    """The file in a multipart/form-data request."""
    m = Message()
    m["Content-Type"] = content_type
    boundary = m.get_param("boundary")
    if not boundary:
        return None
    for part in body.split(b"--" + str(boundary).encode()):
        head, _, data = part.partition(b"\r\n\r\n")
        if re.search(rb'[; ]name="?file"?', head):
            return data.removesuffix(b"\r\n")
    return None


def speech(samples: array.array, rate: int) -> array.array:
    """Without the quiet before and after the speech."""
    n = int(rate * FRAME)
    levels = [sum(s * s for s in samples[i:i + n]) / n for i in range(0, len(samples) - n + 1, n)]
    loud = [i for i, x in enumerate(levels) if x > max(levels) * 0.0025]  # 26 dB below the loudest
    if not loud or not max(levels):
        return array.array("h")
    return samples[max(0, loud[0] - 5) * n:(loud[-1] + 10) * n]


def write(path: Path, samples: array.array, rate: int) -> None:
    """Save a recording at a good volume."""
    gain = PEAK * 32767 / max(1, max(map(abs, samples)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(array.array("h", (int(s * gain) for s in samples)).tobytes())


def finish(voices: Path, name: str, cleaner: Path | None) -> None:
    """Make <name>.wav, which tts-clone uses, from the untouched originals/<name>.wav."""
    original, final = voices / "originals" / f"{name}.wav", voices / f"{name}.wav"
    source = original
    if cleaner:
        cleaned = original.with_suffix(".cleaned.wav")
        try:
            denoise.clean(cleaner, original, cleaned)
            source = cleaned
        except denoise.CannotClean as e:
            print(f"{name}: not cleaned: {e}", file=sys.stderr, flush=True)
    try:
        with wave.open(str(source)) as w:
            write(final, array.array("h", w.readframes(w.getnframes())), w.getframerate())
    finally:
        if source != original:
            source.unlink()


class Recorder:
    def __init__(self, clock=time.monotonic):
        self._lock, self._clock = threading.Lock(), clock
        self._name, self._until, self._clips = None, 0.0, []  # clips: (samples, rate, text)

    def listen(self, name: str) -> None:
        """Keep the speech that's transcribed from now on, for a voice of this name."""
        with self._lock:
            self._name, self._until, self._clips = name, self._clock() + WAIT, []

    def stop(self) -> None:
        with self._lock:
            self._name, self._clips = None, []

    def wanted(self) -> str | None:
        """The name of the voice being recorded."""
        with self._lock:
            if self._name and self._clock() > self._until:
                self._name, self._clips = None, []
            return self._name

    def hear(self, content_type: str, body: bytes, reply: bytes) -> None:
        """A request for a transcription, and the answer to it."""
        if not self.wanted():
            return
        try:
            text = " ".join(json.loads(reply)["text"].split())
            with wave.open(io.BytesIO(wav_in(content_type, body) or b"")) as w:
                if (w.getnchannels(), w.getsampwidth()) != (1, 2):
                    return
                rate, samples = w.getframerate(), array.array("h", w.readframes(w.getnframes()))
        except (ValueError, KeyError, TypeError, AttributeError, EOFError, wave.Error):
            return
        samples = speech(samples, rate)
        if not text or not samples:
            return
        with self._lock:
            if self._name and all(r == rate for _, r, _ in self._clips):
                self._clips.append((samples, rate, text))
                self._until = self._clock() + WAIT

    def seconds(self) -> float:
        with self._lock:
            return sum(len(s) / r for s, r, _ in self._clips)

    def save(self, voices: Path, description: str, cleaner: Path | None = None) -> None:
        """Write the recording, its transcript and what it is. cleaner: the folder with DeepFilterNet."""
        with self._lock:
            name, rate = self._name, self._clips[0][1]
            samples = array.array("h")
            for clip, _, _ in self._clips:
                if samples:
                    samples.extend([0] * int(rate * PAUSE))
                samples.extend(clip)
            text = " ".join(t if t[-1] in ".!?" else t + "." for _, _, t in self._clips)
        (voices / "originals").mkdir(parents=True, exist_ok=True)
        write(voices / "originals" / f"{name}.wav", samples, rate)
        finish(voices, name, cleaner)
        (voices / f"{name}.txt").write_text(text + "\n")
        (voices / f"{name}.json").write_text(json.dumps({"description": description, "recorded": True}, indent=2) + "\n")
        self.stop()
