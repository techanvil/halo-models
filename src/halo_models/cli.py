"""halo: start, stop and inspect the model servers declared in models.toml."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import add, design, units
from .config import Config, ConfigError, Service, load
from .rules import RuleError, check_start


# --- systemd and HTTP helpers ---

def systemctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, check=check)


def unit_state(svc: Service) -> str:
    return systemctl("is-active", svc.unit, check=False).stdout.strip() or "unknown"


def running(cfg: Config) -> list[Service]:
    return [s for s in cfg.services.values() if unit_state(s) in ("active", "activating", "reloading")]


def get(url: str, timeout: float = 2) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read() if r.status == 200 else None
    except Exception:
        return None


def healthy(svc: Service) -> bool:
    return get(f"http://127.0.0.1:{svc.port}{svc.health}") is not None


def port_open(port: int) -> bool:
    import socket
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def journal_tail(svc: Service, lines: int = 25) -> str:
    r = subprocess.run(["journalctl", "--user", "-u", svc.unit, "-n", str(lines), "--no-pager", "-o", "cat"],
                       capture_output=True, text=True)
    return r.stdout


def wait_healthy(svc: Service) -> bool:
    deadline = time.monotonic() + svc.start_timeout
    while time.monotonic() < deadline:
        if healthy(svc):
            return True
        if unit_state(svc) == "failed":
            return False
        time.sleep(1)
    return False


def gpu_memory() -> str:
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        try:
            vram = int((card / "mem_info_vram_used").read_text())
            gtt = int((card / "mem_info_gtt_used").read_text())
        except OSError:
            continue
        return f"{(vram + gtt) / 2**30:.1f} GiB"
    return "unknown"


def process_gpu_memory(pid: str, proc: Path = Path("/proc")) -> int:
    """Bytes of GPU memory (VRAM and GTT) a process holds, from the kernel's DRM fdinfo."""
    clients = {}  # several descriptors can share one client, whose memory counts once
    try:
        for f in (proc / pid / "fdinfo").iterdir():
            try:
                info = dict(ln.split(":", 1) for ln in f.read_text().splitlines() if ":" in ln)
            except OSError:  # closed meanwhile
                continue
            if "drm-client-id" in info:
                sizes = [info.get(f"drm-resident-{r}", "0").split() for r in ("vram", "gtt")]
                clients[info.get("drm-pdev"), info["drm-client-id"]] = sum(
                    int(n) * {"KiB": 2**10, "MiB": 2**20}.get("".join(unit), 1) for n, *unit in sizes)
    except OSError:  # the process is gone
        pass
    return sum(clients.values())


def service_memory(svc: Service) -> int | None:
    """Bytes of GPU memory plus ordinary RAM of a running service, without the file cache, which the kernel can reclaim."""
    group = systemctl("show", "-p", "ControlGroup", "--value", svc.unit, check=False).stdout.strip()
    if not group:
        return None
    cgroup = Path("/sys/fs/cgroup") / group.lstrip("/")
    try:
        ram = int(dict(ln.split() for ln in (cgroup / "memory.stat").read_text().splitlines())["anon"])
        pids = (cgroup / "cgroup.procs").read_text().split()
    except (OSError, KeyError):
        return None
    return ram + sum(process_gpu_memory(p) for p in pids)


# --- commands ---

def start(cfg: Config, wanted: list[Service]) -> int:
    active = running(cfg)
    check_start(cfg, active, wanted)
    new = [s for s in wanted if s not in active]
    for svc in new:
        if port_open(svc.port):
            raise RuleError(f"port {svc.port} is already in use by something outside halo-models "
                            f"(an old serve-*.sh script?); stop it before `halo up {svc.name}`")
    changed = [units.write(cfg, s) for s in new]
    if any(changed):
        systemctl("daemon-reload")
    for svc in wanted:
        if svc in active:
            print(f"{svc.name}: already running on :{svc.port}")
            continue
        print(f"{svc.name}: starting on :{svc.port} ({svc.device})...", flush=True)
        t0 = time.monotonic()
        systemctl("start", svc.unit)
        # One at a time: NPU models load in turn, and a failure stops the rest.
        if not wait_healthy(svc):
            print(f"{svc.name}: did not become healthy (state {unit_state(svc)}). Last log lines:\n"
                  f"{journal_tail(svc)}", file=sys.stderr)
            return 1
        print(f"{svc.name}: ready in {time.monotonic() - t0:.0f} s")
    return 0


def stop(cfg: Config, names: list[str]) -> int:
    targets = running(cfg) if not names or names == ["all"] else cfg.resolve(names)
    targets = [s for s in targets if unit_state(s) not in ("inactive", "unknown")]
    if not targets:
        print("Nothing to stop.")
        return 0
    systemctl("stop", *[s.unit for s in targets])
    for s in targets:
        if unit_state(s) == "failed":
            systemctl("reset-failed", s.unit, check=False)
        print(f"{s.name}: stopped")
    return 0


def cmd_up(cfg: Config, a) -> int:
    return start(cfg, cfg.resolve(a.names))


def cmd_down(cfg: Config, a) -> int:
    return stop(cfg, a.names)


def cmd_restart(cfg: Config, a) -> int:
    svcs = cfg.resolve(a.names)
    stop(cfg, [s.name for s in svcs])
    return start(cfg, svcs)


def cmd_switch(cfg: Config, a) -> int:
    target = cfg.services.get(a.name)
    if not target or not target.group:
        llms = [s.name for s in cfg.services.values() if s.group]
        raise ConfigError(f"{a.name!r} is not a switchable service (choose from {', '.join(llms)})")
    current = [s for s in running(cfg) if s.group == target.group]
    if current == [target]:
        print(f"{target.name}: already running")
        return 0
    if current:
        stop(cfg, [s.name for s in current])
    return start(cfg, [target])


def status_table(rows: list[tuple], columns: int | None) -> list[str]:
    """The lines of the status table. On a terminal of `columns`, cut descriptions to fit and dim what is inactive."""
    heads = ("SERVICE", "STATE", "PORT", "DEVICE", "MEMORY", "HEALTH", "DESCRIPTION")
    widths = [max(len(r[i]) for r in [heads, *rows]) for i in range(6)]
    lines = []
    for r in [heads, *rows]:
        left = "  ".join(c.ljust(w) for c, w in zip(r, widths)) + "  "
        text = r[6]
        if columns:
            room = max(columns - len(left), 20)
            if len(text) > room:
                text = text[:room - 1].rstrip() + "…"
        line = left + text
        if columns and r[1] == "inactive" and not os.environ.get("NO_COLOR"):
            line = f"\033[90m{line}\033[0m"  # bright black: the grey of the terminal's theme
        lines.append(line)
    return lines


SORT_KEYS = {
    "name": lambda svc, memory: svc.name,
    "port": lambda svc, memory: svc.port,
    "memory": lambda svc, memory: -(memory or 0),  # largest first
}


def cmd_status(cfg: Config, a) -> int:
    found = []  # (service, memory, table row)
    npu_used = 0
    for svc in cfg.services.values():
        state, memory = unit_state(svc), None
        if state == "active":
            memory = service_memory(svc)
            npu_used += svc.npu_contexts
            health = "ok" if healthy(svc) else "not ready"
        elif port_open(svc.port) and not any(
                o.port == svc.port and unit_state(o) == "active" for o in cfg.services.values()):
            state, health = "-", "port used outside halo"
        else:
            health = ""
        size = "" if memory is None else f"{memory / 2**30:.1f} GiB"
        found.append((svc, memory, (svc.name, state, f":{svc.port}", svc.device, size, health, svc.description)))
    if a.sort:
        found.sort(key=lambda f: SORT_KEYS[a.sort](f[0], f[1]))
    rows = [row for _, _, row in found]
    rows.sort(key=lambda r: r[1] == "inactive")  # stable: keeps the order above within each group
    print("\n".join(status_table(rows, shutil.get_terminal_size().columns if sys.stdout.isatty() else None)))
    print(f"\nNPU contexts in use: {npu_used} of {cfg.npu_contexts}    GPU memory in use: {gpu_memory()}")
    return 0


def voice(cfg: Config, name: str | None = None) -> dict:
    """The current voice and those available; with a name, change it."""
    svc = cfg.services.get("voices")
    if not svc:
        raise ConfigError("there is no `voices` service in the config")
    data = json.dumps({"voice": name}).encode() if name else None
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{svc.port}/voice", data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=240) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise ConfigError(json.load(e).get("error", str(e))) from e
    except OSError as e:
        raise ConfigError("the voice server isn't running: `halo up voices`") from e


def create_voice(cfg: Config, name: str, description: str, replace: bool, text: str | None = None) -> int:
    voices, svc = Path(cfg.paths["voices"]), cfg.services["tts-design"]
    now = voice(cfg)
    design.check_name(voices, name, now["voices"], replace)
    text = " ".join(text.split()) if text is not None else design.TEXT
    design.check_text(text)
    was_running = svc in running(cfg)
    try:
        if start(cfg, [svc]):
            return 1
        path = design.create(voices, name, description, svc.port, cfg.services["asr"].port, text)
    finally:
        if not was_running:
            stop(cfg, [svc.name])
    clone = cfg.services["tts-clone"]
    if clone in running(cfg):  # it reads the recordings when it starts
        stop(cfg, [clone.name])
        if start(cfg, [clone]):
            return 1
    print(f"\nMade {name}. Listen: aplay {path}\n"
          f"Use it: halo voice {name}    Another take: add --replace    Delete it: halo voice remove {name}")
    return 0


def cmd_voice(cfg: Config, a) -> int:
    if a.name == "create":
        if len(a.args) != 2:
            raise ConfigError('usage: halo voice create NAME "what the voice is like"')
        return create_voice(cfg, *a.args, a.replace, a.text)
    if a.name == "remove":
        if len(a.args) != 1 or a.replace or a.text is not None:
            raise ConfigError("usage: halo voice remove NAME")
        if voice(cfg)["voice"] == a.args[0]:
            raise ConfigError(f"{a.args[0]} is the current voice; choose another first")
        design.remove(Path(cfg.paths["voices"]), a.args[0])
        print(f"Removed {a.args[0]}.")
        return 0
    if a.args or a.replace or a.text is not None:
        raise ConfigError("usage: halo voice [NAME], halo voice create NAME DESCRIPTION, or halo voice remove NAME")
    if a.name:
        print(f"Voice: {voice(cfg, a.name)['voice']}")
        return 0
    now = voice(cfg)
    for name in now["voices"]:
        print(f"{'*' if name == now['voice'] else ' '} {name}")
    if now["voice"] not in now["voices"]:
        print(f"\nThe current voice, {now['voice']}, isn't available, so the fallback speaks.")
    return 0


def cmd_logs(cfg: Config, a) -> int:
    svc = cfg.resolve([a.name])[0]
    args = ["journalctl", "--user", "-u", svc.unit, "-n", str(a.lines), "--no-pager"]
    if a.follow:
        args.append("-f")
    os.execvp("journalctl", args)


def cmd_unit(cfg: Config, a) -> int:
    for svc in cfg.resolve(a.names):
        print(units.render(cfg, svc))
    return 0


def cmd_code(cfg: Config, a) -> int:
    if not shutil.which("opencode"):
        raise ConfigError("opencode is not installed (npm i -g @opencode/cli)")
    llms = [s for s in running(cfg) if s.group == "llm"]
    if not llms:
        llm = cfg.services[cfg.default_llm]
        if port_open(llm.port):
            print(f"Using the server already on :{llm.port} (not started by halo).", file=sys.stderr)
        elif start(cfg, [llm]):
            return 1
    os.execvp("opencode", ["opencode", *a.args])


def cmd_add(cfg: Config, a) -> int:
    llms = [s for s in running(cfg) if s.group == "llm"]
    return add.add(cfg, a.model, a.name, a.context, a.engine, a.dry_run, [s.name for s in llms])


def cmd_extension(cfg: Config, a) -> int:
    return add.install_extension(cfg, a.name)


def cmd_names(cfg: Config, a) -> int:
    """Names for completions/_halo, one `name:description` per line (zsh's _describe format)."""
    if a.kind == "voices":
        for name in voice(cfg)["voices"]:
            print(f"{name}:voice")
        return 0
    services = list(cfg.services.values())
    if a.kind == "llms":
        services = [s for s in services if s.group == "llm"]
    elif a.kind in ("running", "stopped"):
        active = running(cfg)
        services = [s for s in services if (s in active) == (a.kind == "running")]
    names = {s.name: s.description for s in services}
    if a.kind in ("all", "running", "stopped"):
        # A partly running profile is offered as both running and stopped.
        names |= {prof: f"profile: {', '.join(members)}" for prof, members in cfg.profiles.items()
                  if a.kind == "all" or any(s in services for s in cfg.resolve([prof]))}
    for name, description in names.items():
        print(f"{name}:{description}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="halo", description=__doc__)
    p.add_argument("--config", help="models.toml to use (default: the repo's, or $HALO_CONFIG)")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    s = sub.add_parser("up", help="start services or profiles and wait until they are ready")
    s.add_argument("names", nargs="+"); s.set_defaults(fn=cmd_up)
    s = sub.add_parser("down", help="stop services or profiles (default: all running)")
    s.add_argument("names", nargs="*"); s.set_defaults(fn=cmd_down)
    s = sub.add_parser("restart", help="stop and start again (e.g. after adding a cloned voice)")
    s.add_argument("names", nargs="+"); s.set_defaults(fn=cmd_restart)
    s = sub.add_parser("switch", help="replace the running LLM with another")
    s.add_argument("name"); s.set_defaults(fn=cmd_switch)
    s = sub.add_parser("status", help="show every service, its state, memory and health")
    s.add_argument("--sort", choices=list(SORT_KEYS),
                   help="order by this, memory largest first; inactive services stay last (default: config order)")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("voice", help="show the voices, change the current one, or make one from a description")
    s.add_argument("name", nargs="?", metavar="NAME | create | remove"); s.add_argument("args", nargs="*")
    s.add_argument("--replace", action="store_true", help="with create: make an existing voice again")
    s.add_argument("--text", help="with create: what the recording says; dialect words strengthen an accent")
    s.set_defaults(fn=cmd_voice)
    s = sub.add_parser("logs", help="show a service's log (journalctl)")
    s.add_argument("name"); s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("-n", "--lines", type=int, default=100); s.set_defaults(fn=cmd_logs)
    s = sub.add_parser("unit", help="print the systemd unit a service would get")
    s.add_argument("names", nargs="+"); s.set_defaults(fn=cmd_unit)
    s = sub.add_parser("code", help="start the LLM if needed, then OpenCode in the current folder")
    s.add_argument("args", nargs=argparse.REMAINDER); s.set_defaults(fn=cmd_code)
    s = sub.add_parser("add", help="download a GGUF from Hugging Face and add it to models.local.toml")
    s.add_argument("model", metavar="OWNER/REPO[:QUANT]", help="e.g. unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL")
    s.add_argument("--name", help="service name (default: from the repo name)")
    s.add_argument("--context", type=int, metavar="N",
                   help=f"context tokens (default: the model's maximum, at most {add.DEFAULT_CONTEXT})")
    s.add_argument("--engine", choices=["auto", "gufo", "llamacpp"], default="auto",
                   help="auto: Gufo if it runs the model, else llama.cpp")
    s.add_argument("--dry-run", action="store_true", help="show what would be added, change nothing")
    s.set_defaults(fn=cmd_add)
    s = sub.add_parser("extension", help="build a Gufo extension, for models Gufo lacks (needs podman)")
    s.add_argument("name", help="a name from `gufo extension list`, or `update` to rebuild all after a Gufo update")
    s.set_defaults(fn=cmd_extension)
    # For shell completion; without help= it stays out of `halo --help`.
    s = sub.add_parser("_names")
    s.add_argument("kind", choices=["all", "running", "stopped", "services", "llms", "voices"]); s.set_defaults(fn=cmd_names)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with those of commands we run
    try:
        return a.fn(load(a.config), a)
    except (ConfigError, RuleError) as e:
        print(f"halo: {e}", file=sys.stderr)
        return 2
    except subprocess.CalledProcessError as e:
        print(f"halo: {' '.join(e.cmd)} failed: {e.stderr.strip()}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
