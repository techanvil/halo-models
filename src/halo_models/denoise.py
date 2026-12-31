"""Take the background noise out of a recording with DeepFilterNet, as a cloned voice copies it.

Its program comes ready-built from github.com/Rikorose/DeepFilterNet, so it only runs if it's exactly the file
that was tried, in a container that holds nothing else and has no network. `folder` is that container's root."""
from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

PROGRAM = "deep-filter"  # 0.5.6, x86_64-unknown-linux-musl
SHA256 = "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"
LIMIT = 20  # dB at most. The user preferred this by ear to no limit, which sounds more processed
RATE = 24000  # what tts-clone works in


class CannotClean(Exception):
    pass


def run(*args) -> None:
    try:
        subprocess.run([str(a) for a in args], check=True, capture_output=True, text=True, timeout=60)
    except subprocess.CalledProcessError as e:
        raise CannotClean(f"{args[0]} failed: {e.stderr.strip()[-300:]}") from e
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CannotClean(f"{args[0]} failed: {e}") from e


def clean(folder: Path, recording: Path, result: Path) -> None:
    """Write a cleaned copy of a recording."""
    try:
        digest = hashlib.sha256((folder / PROGRAM).read_bytes()).hexdigest()
    except OSError as e:
        raise CannotClean(f"DeepFilterNet isn't installed (see the README): {e}") from e
    if digest != SHA256:
        raise CannotClean(f"{folder / PROGRAM} isn't the expected file: its SHA-256 is {digest}")
    with tempfile.TemporaryDirectory(prefix="halo-denoise-") as d:
        # It only takes 48 kHz. There's no speech below 80 Hz.
        run("ffmpeg", "-v", "error", "-i", recording, "-af", "highpass=f=80", "-ar", 48000, "-ac", 1,
            "-c:a", "pcm_s16le", f"{d}/in.wav")
        run("podman", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "all",
            "--security-opt", "no-new-privileges", "-v", f"{d}:/work", "--rootfs", folder,
            f"/{PROGRAM}", "-D", "-a", LIMIT, "-o", "/work/out", "/work/in.wav")
        run("ffmpeg", "-v", "error", "-y", "-i", f"{d}/out/in.wav", "-ar", RATE, "-c:a", "pcm_s16le", result)
