"""Render systemd user units for services."""
from __future__ import annotations

import sys
from pathlib import Path

from .config import Config, Service

UNIT_DIR = Path.home() / ".config/systemd/user"


def clone_voice_args(voices_dir: Path) -> tuple[list[str], list[str]]:
    """--voice/--voice-text/--voice-lang for every <name>.wav with a <name>.txt transcript.

    Returns (args, skipped names)."""
    args: list[str] = []
    skipped: list[str] = []
    if not voices_dir.is_dir():
        return args, skipped
    for wav in sorted(voices_dir.glob("*.wav")):
        name, txt = wav.stem, wav.with_suffix(".txt")
        if not txt.is_file():
            skipped.append(name)
            continue
        args += ["--voice", f"{name}={wav}", "--voice-text", f"{name}={txt}", "--voice-lang", f"{name}=english"]
    return args, skipped


def command_for(cfg: Config, svc: Service) -> list[str]:
    cmd = list(svc.command)
    if svc.clone_voices:
        args, skipped = clone_voice_args(Path(cfg.paths["voices"]))
        for name in skipped:
            print(f"{svc.name}: skipping voice {name!r}: no transcript", file=sys.stderr)
        cmd += args
    return cmd


def _quote(arg: str) -> str:
    """Quote one ExecStart argument for systemd ($ and % are expanded by systemd otherwise)."""
    arg = arg.replace("%", "%%").replace("$", "$$")
    if arg and not any(c in arg for c in ' \t"\'\\;'):
        return arg
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _quote_env(assignment: str) -> str:
    """Quote one Environment= assignment (systemd expands % there, but not $)."""
    assignment = assignment.replace("%", "%%")
    if not any(c in assignment for c in ' \t"\'\\'):
        return assignment
    return '"' + assignment.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(cfg: Config, svc: Service) -> str:
    lines = [
        "# Written by halo-models (`halo up`); edit models.toml instead, it is rewritten on every start.",
        "[Unit]",
        f"Description=halo-models {svc.name}: {svc.description}",
        "",
        "[Service]",
        "Type=exec",
        "ExecStart=" + " ".join(_quote(a) for a in command_for(cfg, svc)),
    ]
    lines += [f"Environment={_quote_env(f'{k}={v}')}" for k, v in sorted(svc.env.items())]
    lines += [
        "Restart=on-failure",
        "RestartSec=5",
        "TimeoutStopSec=30",
        "",
    ]
    return "\n".join(lines)


def write(cfg: Config, svc: Service, unit_dir: Path = UNIT_DIR) -> bool:
    """Write the unit; return True if it changed."""
    unit_dir.mkdir(parents=True, exist_ok=True)
    path = unit_dir / svc.unit
    text = render(cfg, svc)
    if path.exists() and path.read_text() == text:
        return False
    path.write_text(text)
    return True
