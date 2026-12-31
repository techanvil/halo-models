"""Make a voice from a description: VoxCPM2 records it, then tts-clone speaks in it like any other recording."""
from __future__ import annotations

import difflib
import io
import json
import random
import re
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

from .config import ConfigError

# What the recording says unless told otherwise. Varied sounds, and about the 12 s that cloning does well with.
TEXT = ("Good evening. The last bath in the castle was after the dance, and nobody could ask for a better party. "
        "I've put the kettle on, and tomorrow should be mostly dry.")
TAKES = 3
WORDS = range(20, 61)  # roughly 8 to 25 s


def files(voices: Path, name: str) -> dict[str, Path]:
    return {kind: voices / f"{name}.{kind}" for kind in ("wav", "txt", "json")}


def check_name(voices: Path, name: str, taken: list[str], replace: bool) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or name in ("create", "remove", "current"):
        raise ConfigError(f"voice name {name!r}: use lowercase letters, digits and dashes")
    f = files(voices, name)
    if f["wav"].exists():
        if not f["json"].exists():
            raise ConfigError(f"{name!r} is a recording that `halo voice create` didn't make; choose another name")
        if not replace:
            raise ConfigError(f"there is already a voice {name!r}; add --replace to make it again")
    elif name in taken:
        raise ConfigError(f"there is already a voice {name!r}; choose another name")


def check_text(text: str) -> None:
    n = len(text.split())
    if n not in WORDS:
        raise ConfigError(f"the text has {n} words; use {WORDS[0]} to {WORDS[-1]}, two or three sentences")


def record(port: int, description: str, text: str, seed: int) -> bytes:
    body = {"model": "voxcpm2", "voice": "voice-design", "input": text, "instructions": description, "language": "en",
            "seed": seed, "response_format": "wav"}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            audio = r.read()
    except urllib.error.HTTPError as e:
        raise ConfigError(f"making the voice failed: {e.read().decode(errors='replace')[:300]}") from e
    except OSError as e:
        raise ConfigError(f"making the voice failed: {e}") from e
    with wave.open(io.BytesIO(audio)) as w:
        if not w.getnframes():
            raise ConfigError("making the voice failed: the recording is empty")
    return audio


def transcribe(port: int, audio: bytes) -> str | None:
    """What speech-to-text hears, or None if it isn't running."""
    b = uuid.uuid4().hex
    part = f'--{b}\r\nContent-Disposition: form-data; name='
    body = (f'{part}"model"\r\n\r\nqwen3-asr-1.7b\r\n{part}"file"; filename="a.wav"\r\n'
            f'Content-Type: audio/wav\r\n\r\n').encode() + audio + f"\r\n--{b}--\r\n".encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/transcriptions", body,
                {"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=60) as r:
            return json.load(r)["text"]
    except (OSError, ValueError, KeyError):
        return None


def says_it(text: str, heard: str) -> bool:
    """VoxCPM2 sometimes adds syllables or repeats a sentence, which a clone would pick up.

    Speech-to-text spells dialect its own way ("nowt" as "nout", "nae bother" as "neighbor"), so any other text is
    compared by its letters, and mustn't have more than 10 extra or missing in one place."""
    want, got = (re.findall(r"[a-z']+", s.lower()) for s in (text, heard))
    if text == TEXT:
        return difflib.SequenceMatcher(None, want, got).ratio() > 0.93
    m = difflib.SequenceMatcher(None, "".join(want), "".join(got), autojunk=False)
    return m.ratio() > 0.75 and all(abs((j2 - j1) - (i2 - i1)) <= 10 for _, i1, i2, j1, j2 in m.get_opcodes())


def create(voices: Path, name: str, description: str, design_port: int, asr_port: int | None,
           text: str = TEXT) -> Path:
    for take in range(1, TAKES + 1):
        seed = random.randrange(1, 2**31)
        audio = record(design_port, description, text, seed)
        heard = transcribe(asr_port, audio) if asr_port else None
        if heard is None:
            print("Speech-to-text isn't running, so the words weren't checked.")
            break
        if says_it(text, heard):
            break
        print(f"Take {take} got the words wrong: {heard!r}")
    else:
        raise ConfigError("no take got the words right; try again or change the description")
    f = files(voices, name)
    voices.mkdir(parents=True, exist_ok=True)
    f["wav"].write_bytes(audio)
    f["txt"].write_text(text + "\n")
    f["json"].write_text(json.dumps({"description": description, "seed": seed}, indent=2) + "\n")
    return f["wav"]


def remove(voices: Path, name: str) -> None:
    f = files(voices, name)
    if not f["json"].exists():
        raise ConfigError(f"no voice {name!r} made by `halo voice create` (recordings of your own are in {voices})")
    for path in (*f.values(), voices / "originals" / f"{name}.wav"):  # the last: if it was cloned by talking
        path.unlink(missing_ok=True)
