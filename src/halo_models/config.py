"""Load and validate models.toml, with models.local.toml merged over it."""
from __future__ import annotations

import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "models.toml"
DEVICES = {"gpu", "npu", "cpu"}
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Service:
    name: str
    description: str
    device: str
    port: int
    health: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    group: str | None = None
    npu_contexts: int = 0
    start_timeout: int = 180
    clone_voices: bool = False

    @property
    def unit(self) -> str:
        return f"halo-{self.name}.service"


@dataclass(frozen=True)
class Config:
    services: dict[str, Service]
    profiles: dict[str, list[str]]
    paths: dict[str, str]
    npu_contexts: int
    default_llm: str
    path: Path

    def resolve(self, names: list[str]) -> list[Service]:
        """Expand profile names into services, keeping order and dropping duplicates."""
        out: list[Service] = []
        for name in names:
            if name in self.profiles:
                members = self.profiles[name]
            elif name in self.services:
                members = [name]
            else:
                known = ", ".join(sorted(self.services) + sorted(self.profiles))
                raise ConfigError(f"unknown service or profile {name!r} (known: {known})")
            for m in members:
                svc = self.services[m]
                if svc not in out:
                    out.append(svc)
        return out


def expand(text: str, values: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in values:
            raise ConfigError(f"unknown placeholder {{{key}}} in {text!r}")
        return values[key]

    return _PLACEHOLDER.sub(sub, text)


def _resolve_paths(raw: dict[str, str]) -> dict[str, str]:
    values = {"python": sys.executable}
    pending = dict(raw)
    # Paths may refer to each other ({data} inside gufo); resolve until nothing changes.
    for _ in range(len(pending) + 1):
        for key, val in list(pending.items()):
            if all(k in values for k in _PLACEHOLDER.findall(val)):
                values[key] = os.path.expanduser(expand(val, values))
                del pending[key]
    if pending:
        raise ConfigError(f"[paths] entries refer to unknown or circular placeholders: {sorted(pending)}")
    return values


def local_path(path: Path) -> Path:
    """This machine's own settings, next to the main file: models.toml -> models.local.toml."""
    return path.with_name(f"{path.stem}.local{path.suffix}")


def _read(path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e


def _merge(base: dict, local: dict, name: str) -> dict:
    """Local settings win one by one. A service in both files must say `override = true` in the local one."""
    out = dict(base)
    for table, entries in local.items():
        if table != "services":
            out[table] = {**base.get(table, {}), **entries}
            continue
        services = dict(base.get("services", {}))
        for svc, settings in entries.items():
            settings = dict(settings)
            override = settings.pop("override", False)
            if svc in services and not override:
                raise ConfigError(f"service {svc!r} in {name} already exists; to change it, "
                                  "add `override = true` and only the settings that differ")
            if override and svc not in services:
                raise ConfigError(f"service {svc!r} in {name} has `override = true` but there is nothing to override")
            services[svc] = {**services.get(svc, {}), **settings}
        out["services"] = services
    return out


def load(path: Path | str | None = None, local: Path | str | None = None) -> Config:
    """`local`: a file to use in place of the models.local.toml next to `path`."""
    path = Path(path or os.environ.get("HALO_CONFIG") or DEFAULT_CONFIG)
    raw = _read(path)
    local = Path(local or local_path(path))
    if local.exists():
        raw = _merge(raw, _read(local), local.name)

    paths = _resolve_paths(raw.get("paths", {}))
    services: dict[str, Service] = {}
    for name, s in raw.get("services", {}).items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
            raise ConfigError(f"service name {name!r}: use lowercase letters, digits and dashes")
        for key in ("description", "device", "port", "health", "command"):
            if key not in s:
                raise ConfigError(f"service {name!r} is missing {key!r}")
        if s["device"] not in DEVICES:
            raise ConfigError(f"service {name!r}: device must be one of {sorted(DEVICES)}")
        npu = int(s.get("npu_contexts", 1 if s["device"] == "npu" else 0))
        if s["device"] != "npu" and npu:
            raise ConfigError(f"service {name!r}: npu_contexts set but device is {s['device']!r}")
        values = {**paths, "port": str(s["port"])}
        services[name] = Service(
            name=name,
            description=expand(s["description"], values),
            device=s["device"],
            port=int(s["port"]),
            health=s["health"],
            command=[expand(str(a), values) for a in s["command"]],
            env={k: expand(str(v), values) for k, v in s.get("env", {}).items()},
            group=s.get("group"),
            npu_contexts=npu,
            start_timeout=int(s.get("start_timeout", 180)),
            clone_voices=bool(s.get("clone_voices", False)),
        )

    profiles = {k: list(v) for k, v in raw.get("profiles", {}).items()}
    for prof, members in profiles.items():
        if prof in services:
            raise ConfigError(f"profile {prof!r} has the same name as a service")
        for m in members:
            if m not in services:
                raise ConfigError(f"profile {prof!r} lists unknown service {m!r}")

    limit = int(raw.get("limits", {}).get("npu_contexts", 3))
    for svc in services.values():
        if svc.npu_contexts > limit:
            raise ConfigError(f"service {svc.name!r} needs {svc.npu_contexts} NPU contexts; the limit is {limit}")

    default_llm = raw.get("defaults", {}).get("llm", "")
    if default_llm and default_llm not in services:
        raise ConfigError(f"[defaults] llm {default_llm!r} is not a service")

    return Config(services, profiles, paths, limit, default_llm, path)
