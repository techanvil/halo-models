"""halo add: download a GGUF from Hugging Face and add it to models.local.toml, on Gufo where possible.

Routes, fastest first:
  1. a model in Gufo's own catalog: Gufo downloads it with its drafter and vision file
  2. any other GGUF that Gufo accepts, found out by running a short benchmark on it
  3. llama.cpp
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config, ConfigError, load, local_path

HF = "https://huggingface.co"
PORT = 8080
SHARED_NAME = "local-llm"  # every LLM also answers to this, so apps can use whichever is running
BUILD_IMAGE = "ghcr.io/gufo-org/toolboxes/gufo-runtime"
DEFAULT_QUANTS = ("UD-Q4_K_XL", "Q4_K_XL", "Q4_K_M", "UD-Q4_K_M")
DEFAULT_CONTEXT = 131072
_SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")
_QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d[A-Z0-9_]*|BF16|F16|F32))$", re.I)
_NOT_WEIGHTS = re.compile(r"mmproj|imatrix|^mtp-|dflash|dspark", re.I)


# --- Hugging Face ---

@dataclass
class Weights:
    """One model in a repo: a GGUF file, or all shards of a split one."""
    quant: str
    files: list[str]
    size: int


@dataclass
class Repo:
    id: str
    sha: str
    files: dict[str, int]
    bases: list[str] = field(default_factory=list)
    context: int = 0
    architecture: str = "unknown"
    thinks: bool = False


def fetch_repo(repo: str) -> Repo:
    req = urllib.request.Request(f"{HF}/api/models/{urllib.parse.quote(repo)}?blobs=true")
    if token := os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        # Hugging Face answers 401 for repos that don't exist, too.
        hint = " (no such repo, or it is private or gated: set HF_TOKEN)" if e.code in (401, 403, 404) else ""
        raise ConfigError(f"Hugging Face answered {e.code} for {repo}{hint}") from e
    except (OSError, ValueError) as e:
        raise ConfigError(f"cannot read {repo} from Hugging Face: {e}") from e
    gguf = d.get("gguf") or {}
    bases = (d.get("cardData") or {}).get("base_model") or []
    return Repo(
        id=d.get("id", repo),
        sha=d["sha"],
        files={s["rfilename"]: s.get("size") or 0 for s in d.get("siblings", [])},
        bases=[bases] if isinstance(bases, str) else list(bases),
        context=int(gguf.get("context_length") or 0),
        architecture=gguf.get("architecture") or "unknown",
        thinks="think" in (gguf.get("chat_template") or ""),
    )


def list_weights(repo: Repo) -> list[Weights]:
    groups: dict[str, list[str]] = {}
    shards: dict[str, int] = {}
    for f in sorted(repo.files):
        if not f.lower().endswith(".gguf") or _NOT_WEIGHTS.search(Path(f).name):
            continue
        stem = f[:-len(".gguf")]
        if m := _SHARD.search(stem):
            stem = stem[:m.start()]
            shards[stem] = int(m.group(2))
        groups.setdefault(stem, []).append(f)
    out = []
    for stem, files in groups.items():
        if len(files) != shards.get(stem, 1):
            continue  # an incomplete upload can't be loaded
        name = Path(stem).name
        m = _QUANT.search(name)
        out.append(Weights(m.group(1) if m else name, files, sum(repo.files[f] for f in files)))
    return out


def pick_weights(repo: Repo, quant: str | None) -> Weights:
    found = list_weights(repo)
    if not found:
        raise ConfigError(f"{repo.id} has no GGUF model files; look for a repo whose name ends in -GGUF")
    for want in [quant] if quant else DEFAULT_QUANTS:
        hits = [w for w in found if w.quant.lower() == want.lower()]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise ConfigError(f"{repo.id} has several {want} models: {', '.join(w.files[0] for w in hits)}")
    if not quant and len(found) == 1:
        return found[0]
    listing = "\n".join(f"  {w.quant:<14} {gb(w.size)}" for w in sorted(found, key=lambda w: w.size))
    what = f"no {quant} model" if quant else "no Q4_K_XL or Q4_K_M model"
    raise ConfigError(f"{repo.id} has {what}; choose one with {repo.id}:<quant>\n{listing}")


def pick_extra(repo: Repo, prefix: str, order: tuple[str, ...]) -> str | None:
    """The repo's mmproj-* or mtp-* file in the most preferred format."""
    files = sorted(f for f in repo.files
                   if Path(f).name.lower().startswith(prefix) and f.lower().endswith(".gguf"))
    for want in order:
        for f in files:
            if f.lower().endswith(f"-{want.lower()}.gguf"):
                return f
    return files[0] if files else None


# --- Gufo ---

def models_dir(cfg: Config) -> Path:
    return Path(cfg.paths["data"]) / "gufo/models"


def gufo(cfg: Config, *args: str, capture: bool = True) -> subprocess.CompletedProcess:
    env = {**os.environ, "GUFO_MODELS_DIR": str(models_dir(cfg))}
    try:
        return subprocess.run([cfg.paths["gufo"], *args], env=env, text=True, capture_output=capture)
    except OSError as e:
        raise ConfigError(f"cannot run Gufo: {e}") from e


def catalog(cfg: Config, registry: bool = False) -> list[dict]:
    r = gufo(cfg, "model", "list", "--json", *(["--registry"] if registry else []))
    try:
        return json.loads(r.stdout)["models"]
    except (ValueError, KeyError) as e:
        raise ConfigError(f"cannot read Gufo's model list: {r.stderr.strip() or e}") from e


def catalog_match(models: list[dict], repo: Repo, w: Weights) -> dict | None:
    """The catalog model made from these weights: same repo, and same size or quant.

    The catalog pins a revision, so after a re-upload only the quant in its description matches."""
    def weights(m: dict) -> dict | None:
        return next((c for c in m.get("components", []) if c["role"] == "weights"), None)

    same_repo = [m for m in models if m.get("downloadable") and (c := weights(m))
                 and c["source"].split("@")[0].lower() == repo.id.lower()]
    for m in same_repo:
        if weights(m)["bytes"] == w.size:
            return m
    quant = re.compile(rf"(?<![\w-]){re.escape(w.quant)}(?![\w-])", re.I)
    return next((m for m in same_repo if quant.search(m.get("description", ""))), None)


def extension_hint(models: list[dict], repo: Repo) -> str | None:
    """A registry extension that seems to be for this model, going by its name only."""
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    name = norm(re.sub(r"-gguf$", "", repo.id.split("/")[-1], flags=re.I))
    if len(name) <= 5:  # too short to mean anything
        return None
    for m in models:
        if m.get("extensionStatus") == "not installed" and len(norm(m["id"])) > 5 and (
                norm(m["id"]) in name or name in norm(m["id"])):
            return m["extension"]
    return None


def tip_extension(cfg: Config, repo: Repo) -> None:
    try:
        hint = extension_hint(catalog(cfg, registry=True), repo)
    except ConfigError:
        return  # the registry needs the network; the tip is optional
    if hint:
        print(f"Tip: Gufo's {hint!r} extension looks made for this model. To use it, run "
              f"`halo extension {hint}` first, then this command again.", flush=True)


def install_extension(cfg: Config, name: str) -> int:
    """Build a reviewed registry extension (or `update` all) with the SDK in Gufo's container image.

    Our release archive has no SDK. The image of the same version is the same build, so its modules load."""
    if not re.fullmatch(r"[a-z0-9_]+(@[\w.]+)?", name):
        raise ConfigError(f"{name!r} is not an extension name; see `gufo extension list`")
    if not shutil.which("podman"):
        raise ConfigError("podman is not installed; it runs the image that builds extensions")
    m = re.search(r"version (\d+\.\d+\.\d+)", gufo(cfg, "--version").stdout)
    if not m:
        raise ConfigError("cannot tell Gufo's version")
    data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    store = Path(os.environ.get("GUFO_EXTENSIONS_DIR") or Path(data) / "gufo/extensions")
    store.mkdir(parents=True, exist_ok=True)
    action = ["update"] if name == "update" else ["install", name]
    r = subprocess.run([
        "podman", "run", "--rm", "--userns=keep-id:uid=1000,gid=1000",
        "--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "keep-groups",
        "-v", f"{store}:/ext", "-e", "GUFO_EXTENSIONS_DIR=/ext",
        f"{BUILD_IMAGE}:{m.group(1)}", "gufo", "extension", *action])
    if r.returncode:
        raise ConfigError("building the extension failed; its output is above")
    print("Done. Gufo servers load it the next time they start.")
    return 0


def bench_speed(output: str) -> float | None:
    """Generation speed from `gufo bench`'s table (tg<N> rows; the column is
    `t/s` for built-in models and `tokens/s` for some extensions)."""
    column, speed = None, None
    for line in output.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header := {"t/s", "tokens/s"} & set(cells):
            column = cells.index(header.pop())
        elif column is not None and len(cells) > column and any(re.match(r"tg\s*\d", c) for c in cells):
            if m := re.match(r"[\d.,]+", cells[column]):
                speed = float(m.group().replace(",", ""))
    return speed


def bench(cfg: Config, model: Path, extra: list[str]) -> tuple[bool, float | None, str]:
    """Run the model briefly: (works, tokens per second if known, output)."""
    r = gufo(cfg, "bench", "--model", str(model), "--n-prompt", "512", "--n-gen", "128", *extra)
    return r.returncode == 0, bench_speed(r.stdout), (r.stdout + r.stderr).strip()


def lineage(repo: Repo) -> set[str]:
    """What the repo was made from, two steps back: a fine-tune's GGUF, the fine-tune, the original."""
    out = {b.lower() for b in repo.bases}
    for base in repo.bases:
        try:
            out |= {b.lower() for b in fetch_repo(base).bases}
        except ConfigError:
            pass
    return out


def installed_drafter(cfg: Config, repo: Repo) -> Path | None:
    """The DFlash2 drafter of an installed Gufo model with the same base model."""
    try:
        installed = json.loads((models_dir(cfg) / "installed.json").read_text())["models"]
    except (OSError, ValueError, KeyError):
        return None
    family = None
    for m in installed:
        parts = {c["option"]: c for c in m["components"]}
        if "--dflash-model" not in parts or "--model" not in parts:
            continue
        path = models_dir(cfg) / m["id"] / parts["--dflash-model"]["entry"]
        if not path.is_file():
            continue
        if family is None:
            family = lineage(repo)
        try:
            bases = {b.lower() for b in fetch_repo(parts["--model"]["repo"]).bases}
        except ConfigError:
            continue
        if bases & family:
            return path
    return None


# --- models.local.toml ---

def short_name(repo_id: str) -> str:
    return re.sub(r"-gguf$", "", repo_id.split("/")[-1].lower())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def portable(cfg: Config, path: Path) -> str:
    data = Path(cfg.paths["data"])
    return "{data}/" + str(path.relative_to(data)) if path.is_relative_to(data) else str(path)


def gufo_command(model: str, served: str, context: int, extra: list[str]) -> list[list[str]]:
    lines = [["{gufo}", "serve", "llm"], ["--model", model], ["--served-model-name", served],
             ["--served-model-name", SHARED_NAME]]
    lines += [extra[i:i + 2] for i in range(0, len(extra), 2)]
    return lines + [["--context", str(context)], ["--sessions", "1"],
                    ["--host", "127.0.0.1", "--port", "{port}"], ["--no-download"]]


def llama_command(model: str, served: str, context: int, mmproj: str | None, mtp: str | None) -> list[list[str]]:
    lines = [["{llama}/llama-server"], ["-m", model], ["--alias", f"{served},{SHARED_NAME}"]]
    if mtp:
        lines += [["-md", mtp], ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
                  ["-ngld", "999", "-ctkd", "q8_0", "-ctvd", "q8_0"]]
    if mmproj:
        lines += [["--mmproj", mmproj]]
    return lines + [["-ngl", "999"], ["-fa", "on"], ["-b", "4096", "-ub", "2048"],
                    ["-ctk", "q8_0", "-ctv", "q8_0"], ["-c", str(context)], ["-np", "1"], ["-lm", "dio"],
                    ["--host", "127.0.0.1", "--port", "{port}"]]


def render(name: str, description: str, source: str, command: list[list[str]], on_gufo: bool, size: int) -> str:
    q = lambda s: json.dumps(s, ensure_ascii=False)
    lines = [
        f"# Added by `halo add` from {source}",
        f"[services.{name}]",
        f"description = {q(description)}",
        'group = "llm"',
        'device = "gpu"',
        f"port = {PORT}",
        'health = "/health"',
        f"start_timeout = {600 if size > 50e9 else 300}",
    ]
    if on_gufo:
        lines.append('env = { GUFO_MODELS_DIR = "{data}/gufo/models" }')
    lines += ["command = [", *("  " + ", ".join(map(q, args)) + "," for args in command), "]"]
    return "\n".join(lines) + "\n"


LOCAL_HEADER = """\
# Models and settings for this machine only (not in git), merged over models.toml.
# `halo add` appends here. To change a service from models.toml, repeat its [services.<name>] with
# `override = true` and only the settings that differ.
"""


def append(config: Path, block: str) -> Path:
    """Add the block to models.local.toml, only if the result is a valid config. Returns that file."""
    path = local_path(config).resolve()
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".models-", suffix=".toml")
    try:
        with os.fdopen(fd, "w") as f:
            f.write((path.read_text() if path.exists() else LOCAL_HEADER).rstrip("\n") + "\n\n" + block)
        load(config, local=tmp)
        shutil.copymode(path if path.exists() else config, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def opencode_entry(name: str, served: str, title: str, context: int, images: bool, thinks: bool) -> str:
    entry = {
        "modelID": served,
        "name": f"{title} (local)",
        "capabilities": {
            "tools": True, "freeform": [], "input": ["text", "image"] if images else ["text"],
            "output": ["text"], "reasoning": {"supported": thinks},
        },
        "compatibility": {"reasoningField": "reasoning_content", "maxTokensField": "max_tokens"},
        "limit": {"context": context, "output": min(32768, context // 2)},
    }
    return f'"{name}": ' + json.dumps(entry, indent=2)


# --- the command ---

def gb(size: int) -> str:
    return f"{size / 1e9:.1f} GB"


def check_space(cfg: Config, need: int) -> None:
    free = shutil.disk_usage(cfg.paths["data"]).free
    if need > free:
        raise ConfigError(f"needs {gb(need)} of disk space; {gb(free)} is free")


def warn_memory(size: int) -> None:
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if size > total * 0.85:
        print(f"Warning: the weights are {gb(size)} and this machine has {gb(total)} of memory.")


def download(repo: Repo, files: list[str], dest: Path) -> None:
    if not shutil.which("hf"):
        raise ConfigError("the Hugging Face CLI `hf` is not installed (pipx install huggingface_hub)")
    r = subprocess.run(["hf", "download", repo.id, *files, "--revision", repo.sha, "--local-dir", str(dest)])
    if r.returncode or not all((dest / f).is_file() for f in files):
        raise ConfigError("the download failed; run the same command again to resume it")


def try_gufo(cfg: Config, repo: Repo, model: Path) -> tuple[list[str] | None, str]:
    """Extra `gufo serve` arguments if Gufo runs the model, else None and Gufo's reason."""
    print("Trying it on Gufo (short benchmark)...", flush=True)
    ok, speed, output = bench(cfg, model, [])
    if not ok:
        return None, output
    print(f"Gufo runs it: {f'{speed:.1f} tokens/s' if speed else 'speed unknown'}")
    drafter = installed_drafter(cfg, repo)
    if drafter:
        print(f"Trying it with the drafter {drafter.name}...", flush=True)
        args = ["--speculative", "dflash2", "--dflash-model", str(drafter)]
        ok, drafted, output = bench(cfg, model, args)
        if ok and speed and drafted and drafted > speed:
            print(f"The drafter helps: {drafted:.1f} tokens/s")
            args[-1] = portable(cfg, drafter)
            return args, ""
        if ok and speed and drafted:
            print(f"The drafter doesn't help ({drafted:.1f} tokens/s); leaving it out.")
        else:
            reason = output.splitlines()[-1] if output and not ok else "no speed in Gufo's output"
            print(f"The drafter couldn't be measured, so it is left out: {reason}")
    return [], ""


def add(cfg: Config, spec: str, name: str | None = None, context: int | None = None, engine: str = "auto",
        dry_run: bool = False, gpu_users: list[str] | None = None) -> int:
    """`gpu_users`: LLMs running now, which would be in the way of a benchmark."""
    repo_id, _, quant = spec.removeprefix(f"{HF}/").strip("/").partition(":")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise ConfigError(f"{spec!r} is not a Hugging Face model; use owner/repo or owner/repo:quant")
    name = name or slug(short_name(repo_id))
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ConfigError(f"service name {name!r}: use lowercase letters, digits and dashes")
    if context is not None and context < 1:
        raise ConfigError("--context must be a positive number of tokens")

    repo = fetch_repo(repo_id)
    weights = pick_weights(repo, quant or None)
    if name in cfg.services or name in cfg.profiles:
        raise ConfigError(f"{name!r} already exists; choose another name with --name")
    if context and repo.context and context > repo.context:
        raise ConfigError(f"--context {context} is above the model's maximum, {repo.context}")
    context = context or min(repo.context or DEFAULT_CONTEXT, DEFAULT_CONTEXT)
    title, served = re.sub(r"-gguf$", "", repo.id.split("/")[-1], flags=re.I), short_name(repo.id)
    mmproj = pick_extra(repo, "mmproj", ("BF16", "F16"))
    print(f"{repo.id} {weights.quant}: {gb(weights.size)}, architecture {repo.architecture}, context {context}")
    warn_memory(weights.size)

    match = catalog_match(catalog(cfg), repo, weights) if engine != "llamacpp" else None
    on_gufo = engine != "llamacpp"
    size = weights.size
    if match:
        print(f"Engine: Gufo, as its catalog model {match['id']}")
        parts = [c for c in match["components"] if c["install"] != "optional"]
        size = sum(c["bytes"] for c in parts)
        images = any(c["role"] == "mmproj" for c in parts)
        command = gufo_command(match["id"], served, context, [])
        if not dry_run:
            check_space(cfg, sum(c["bytes"] for c in parts if not c["installed"]))
            if gufo(cfg, "model", "install", match["id"], capture=False).returncode:
                raise ConfigError(f"`gufo model install {match['id']}` failed")
    else:
        dest = Path(cfg.paths["data"]) / "models" / name
        # Gufo reads Qwen's BF16 vision file; llama.cpp takes any.
        gufo_mmproj = mmproj if mmproj and mmproj.lower().endswith("bf16.gguf") else None
        mtp = pick_extra(repo, "mtp-", ("Q8_0", "Q4_0")) if engine != "gufo" else None
        files = weights.files + [f for f in (mmproj, mtp) if f]
        local = lambda f: portable(cfg, dest / f) if f else None
        extra: list[str] | None = []
        if engine == "llamacpp":
            print("Engine: llama.cpp")
        elif dry_run:
            print("Engine: not in Gufo's catalog; would try the file on Gufo"
                  + ("" if engine == "gufo" else ", then fall back to llama.cpp"))
        elif gpu_users:
            raise ConfigError(f"trying the model on Gufo needs the GPU, and {', '.join(gpu_users)} is running. "
                              f"Stop it first (`halo down {gpu_users[0]}`), or skip the trial with --engine llamacpp")
        if on_gufo:
            tip_extension(cfg, repo)
        if not dry_run:
            missing = [f for f in files if not (dest / f).is_file() or (dest / f).stat().st_size != repo.files[f]]
            check_space(cfg, sum(repo.files[f] for f in missing))
            download(repo, files, dest)
            if on_gufo:
                extra, reason = try_gufo(cfg, repo, dest / weights.files[0])
                if extra is None:
                    print(f"Gufo can't run it:\n{reason}")
                    if engine == "gufo":
                        raise ConfigError(f"Gufo can't run this model; the files are in {dest}")
                    on_gufo = False
                    print("Engine: llama.cpp")
        model = local(weights.files[0])
        if on_gufo:
            extra = extra + (["--mmproj", local(gufo_mmproj)] if gufo_mmproj else [])
            command, images = gufo_command(model, served, context, extra), bool(gufo_mmproj)
        else:
            command, images = llama_command(model, served, context, local(mmproj), local(mtp)), bool(mmproj)

    label = "Gufo" if on_gufo else "llama.cpp"
    model_title = title if weights.quant.lower() == title.lower() else f"{title} {weights.quant}"
    block = render(name, f"{model_title} on {label} (~{size / 1e9:.0f} GB weights)",
                   f"{repo.id}:{weights.quant}", command, on_gufo, size)
    print(f"\n{block}")
    if dry_run:
        print("Dry run: nothing was downloaded or changed.")
        return 0
    path = append(cfg.path, block)
    print(f"Added {name} to {path}. Start it with: halo switch {name}\n")
    print("To use it in OpenCode, add this under provider local > models in opencode.jsonc:\n")
    print(opencode_entry(name, served, title, context, images, repo.thinks))
    return 0
