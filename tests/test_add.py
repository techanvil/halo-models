import json
import subprocess
from pathlib import Path

import pytest

from halo_models import add
from halo_models.config import DEFAULT_CONFIG, ConfigError, load, local_path

# As printed by Gufo v0.45.0: built-in models, then the lfm3 extension.
BUILT_IN_TABLE = """| model                            |       size | backend    |               test |                   t/s |
| -------------------------------- | ---------- | ---------- | ------------------ | --------------------- |
| Qwen4-35B-A3B                    |  30.64 GiB | ROCm (HIP) |              pp512 |       2122.70 ± 0.00 |
| Qwen4-35B-A3B                    |  30.64 GiB | ROCm (HIP) |              tg128 |         93.67 ± 0.00 |
"""
TABLE = """| model | test | depth | repetition | tokens/s | seconds |
| :-- | :-- | --: | --: | --: | --: |
| LFM3-1.7B | pp512 | 0 | 0 | 8650.21 | 0.0591893 |
| LFM3-1.7B | tg128 | 0 | 0 | {} | 1.14716 |
"""
FILES = {
    "README.md": 1,
    "M-UD-Q4_K_XL.gguf": 1000,
    "M-Q4_K_M.gguf": 900,
    "Q8_0/M-Q8_0-00001-of-00002.gguf": 1500,
    "Q8_0/M-Q8_0-00002-of-00002.gguf": 500,
    "BF16/M-BF16-00001-of-00002.gguf": 9,  # second shard missing
    "MTP/mtp-M-Q8_0.gguf": 10,
    "MTP/dflash-M-Q8_0.gguf": 10,
    "mmproj-F16.gguf": 20,
    "mmproj-BF16.gguf": 20,
    "imatrix_unsloth.gguf": 5,
}
CATALOG = [{
    "id": "m-q4", "extension": "m", "extensionStatus": "built-in", "downloadable": True,
    "description": "M, UD-Q4_K_XL GGUF",
    "components": [
        {"role": "weights", "source": "org/M-GGUF@abc", "bytes": 1000, "install": "required", "installed": False},
        {"role": "mmproj", "source": "org/M-GGUF@abc", "bytes": 20, "install": "default", "installed": False}],
}]


def repo(**kw):
    return add.Repo(**{"id": "org/M-GGUF", "sha": "abc", "files": FILES, "bases": ["org/M"],
                       "context": 262144, "architecture": "m", **kw})


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A temporary models.toml and data folder, with Hugging Face, `hf` and Gufo faked."""
    conf = tmp_path / "models.toml"
    conf.write_text(DEFAULT_CONFIG.read_text().replace('data = "~/.local/share/halo-models"', f'data = "{tmp_path}"'))

    class World:
        path = conf
        local = local_path(conf)
        cfg = load(conf)
        calls: list[list[str]] = []
        bench = lambda self, args: (0, TABLE.format("50.0"))
        repos = {"org/M-GGUF": repo(), "org/M": repo(id="org/M", bases=[])}

        def add(self, *args, **kw):
            return add.add(self.cfg, *args, **kw)

        def command(self, name):
            return load(conf).services[name].command

    w = World()
    w.calls = []

    def fetch(name):
        if name not in w.repos:
            raise ConfigError("not found")
        return w.repos[name]

    def run(cmd, **kw):
        w.calls.append(cmd)
        rc, out = 0, ""
        if cmd[0] == "hf":
            dest = Path(cmd[cmd.index("--local-dir") + 1])
            for f in cmd[3:cmd.index("--revision")]:
                (dest / f).parent.mkdir(parents=True, exist_ok=True)
                (dest / f).write_bytes(b"")
        elif cmd[1:3] == ["model", "list"]:
            out = json.dumps({"models": CATALOG})
        elif cmd[1] == "--version":
            out = "gufo version 0.45.0 (3b440f2)"
        elif cmd[1] == "bench":
            rc, out = w.bench(cmd)
        return subprocess.CompletedProcess(cmd, rc, out, "")

    monkeypatch.setattr(add, "fetch_repo", fetch)
    monkeypatch.setattr(add.subprocess, "run", run)
    monkeypatch.setattr(add.shutil, "which", lambda n: f"/bin/{n}")
    return w


def test_weights_skip_helpers_and_incomplete_uploads():
    found = {w.quant: w for w in add.list_weights(repo())}
    assert set(found) == {"UD-Q4_K_XL", "Q4_K_M", "Q8_0"}
    assert found["Q8_0"].size == 2000
    assert found["Q8_0"].files[0].endswith("00001-of-00002.gguf")


def test_pick_weights():
    assert add.pick_weights(repo(), None).quant == "UD-Q4_K_XL"
    assert add.pick_weights(repo(), "q8_0").quant == "Q8_0"
    assert add.pick_weights(repo(files={"only-Q6_K.gguf": 1}), None).quant == "Q6_K"
    with pytest.raises(ConfigError, match="(?s)no Q2_K model.*UD-Q4_K_XL"):
        add.pick_weights(repo(), "Q2_K")
    with pytest.raises(ConfigError, match="several Q4_K_M"):
        add.pick_weights(repo(files={"a-Q4_K_M.gguf": 1, "b-Q4_K_M.gguf": 1}), None)
    with pytest.raises(ConfigError, match="no GGUF"):
        add.pick_weights(repo(files={"model.safetensors": 1}), None)


def test_catalog_match():
    pick = lambda q: add.pick_weights(repo(), q)
    assert add.catalog_match(CATALOG, repo(), pick("UD-Q4_K_XL"))["id"] == "m-q4"
    assert add.catalog_match(CATALOG, repo(), pick("Q4_K_M")) is None
    assert add.catalog_match(CATALOG, repo(id="other/M-GGUF"), pick("UD-Q4_K_XL")) is None
    # Re-uploaded since the catalog pinned it: the size differs, the quant still matches.
    assert add.catalog_match(CATALOG, repo(), add.Weights("UD-Q4_K_XL", ["x"], 1001))["id"] == "m-q4"
    assert add.catalog_match(CATALOG, repo(), add.Weights("Q4_K_XL", ["x"], 1001)) is None


def test_bench_speed():
    assert add.bench_speed(TABLE.format("1,234.5")) == 1234.5
    assert add.bench_speed(BUILT_IN_TABLE) == 93.67
    assert add.bench_speed("something else") is None


def test_catalog_route(world):
    before = world.path.read_text()
    assert world.add("org/M-GGUF", gpu_users=["qwen4"]) == 0  # no benchmark, so a running LLM is fine
    assert world.path.read_text() == before
    assert world.local.read_text().startswith(add.LOCAL_HEADER)
    cmd = world.command("m")
    assert cmd[cmd.index("--model") + 1] == "m-q4"
    assert cmd[cmd.index("--context") + 1] == "131072"
    assert cmd.count("--served-model-name") == 2 and "local-llm" in cmd
    assert any(c[1:] == ["model", "install", "m-q4"] for c in world.calls)
    assert not any(c[0] == "hf" for c in world.calls)
    with pytest.raises(ConfigError, match="already exists"):
        add.add(load(world.path), "org/M-GGUF")
    with pytest.raises(ConfigError, match="no list model"):  # listing quants works for a model already added
        add.add(load(world.path), "org/M-GGUF:list")


def test_gufo_file_route(world, tmp_path):
    world.add("org/M-GGUF:Q4_K_M", name="mine", context=4096)
    cmd = world.command("mine")
    assert cmd[cmd.index("--model") + 1] == f"{tmp_path}/models/mine/M-Q4_K_M.gguf"
    assert cmd[cmd.index("--mmproj") + 1].endswith("mmproj-BF16.gguf")
    assert cmd[cmd.index("--context") + 1] == "4096"
    assert "--dflash-model" not in cmd
    assert '"{data}/models/mine/M-Q4_K_M.gguf"' in world.local.read_text()


@pytest.mark.parametrize("drafted, used", [("80.0", True), ("40.0", False)])
def test_installed_drafter_is_kept_only_if_faster(world, tmp_path, drafted, used):
    store = tmp_path / "gufo/models"
    (store / "m-q4").mkdir(parents=True)
    (store / "m-q4/draft.gguf").write_bytes(b"")
    (store / "installed.json").write_text(json.dumps({"models": [{"id": "m-q4", "components": [
        {"option": "--model", "repo": "org/M-GGUF", "entry": "x"},
        {"option": "--dflash-model", "repo": "org/D", "entry": "draft.gguf"}]}]}))
    # A fine-tune: its GGUF repo names the fine-tune, which names the original.
    world.repos |= {"me/Tune-GGUF": repo(id="me/Tune-GGUF", bases=["me/Tune"]), "me/Tune": repo(id="me/Tune")}
    world.bench = lambda cmd: (0, TABLE.format(drafted if "--dflash-model" in cmd else "50.0"))
    world.add("me/Tune-GGUF")
    assert (f"{store}/m-q4/draft.gguf" in world.command("tune")) is used


def test_falls_back_to_llamacpp(world, capsys):
    world.bench = lambda cmd: (1, "Error: unsupported model architecture")
    world.add("org/M-GGUF:Q8_0")
    cmd = world.command("m")
    assert cmd[0].endswith("/llama-server")
    assert cmd[cmd.index("--alias") + 1] == "m,local-llm"
    assert cmd[cmd.index("-m") + 1].endswith("Q8_0/M-Q8_0-00001-of-00002.gguf")
    assert cmd[cmd.index("-md") + 1].endswith("MTP/mtp-M-Q8_0.gguf")
    assert "unsupported model architecture" in capsys.readouterr().out


def test_forced_engines(world):
    world.bench = lambda cmd: (1, "Error: unsupported")
    with pytest.raises(ConfigError, match="Gufo can't run"):
        world.add("org/M-GGUF:Q8_0", engine="gufo")
    assert not world.local.exists()
    world.calls.clear()
    world.add("org/M-GGUF", engine="llamacpp", gpu_users=["qwen4"])
    assert [c[0] for c in world.calls] == ["hf"]


def test_running_llm_stops_the_trial_before_downloading(world):
    with pytest.raises(ConfigError, match="halo down qwen4"):
        world.add("org/M-GGUF:Q8_0", gpu_users=["qwen4"])
    assert not any(c[0] == "hf" for c in world.calls)


def test_dry_run_changes_nothing(world, capsys):
    for spec in ("org/M-GGUF", "org/M-GGUF:Q8_0"):
        world.add(spec, dry_run=True, gpu_users=["qwen4"])
        assert "[services.m]" in capsys.readouterr().out
    assert not world.local.exists()
    assert all(c[1:3] == ["model", "list"] for c in world.calls)


def test_bad_input(world):
    for spec, kw in (("nonsense", {}), ("org/M-GGUF", {"name": "Bad Name"}), ("org/M-GGUF", {"name": "coding"}),
                     ("org/M-GGUF", {"context": 999999}), ("org/M-GGUF", {"context": 0})):
        with pytest.raises(ConfigError):
            world.add(spec, **kw)
    assert not any(c[0] == "hf" for c in world.calls)


def test_append_keeps_what_is_there_and_rejects_an_invalid_block(world):
    world.add("org/M-GGUF", name="one")
    before = world.local.read_text()
    with pytest.raises(ConfigError):
        add.append(world.path, "[services.broken]\nport = 1\n")
    assert world.local.read_text() == before
    world.cfg = load(world.path)
    world.add("org/M-GGUF", name="two")
    assert world.local.read_text().startswith(before)
    assert not list(world.path.parent.glob(".models-*"))


def test_extension_hint():
    models = [{"id": "gemma-4-31B-it", "extension": "gemma4", "extensionStatus": "not installed"}]
    assert add.extension_hint(models, repo(id="unsloth/gemma-4-31B-it-GGUF")) == "gemma4"
    assert add.extension_hint(models, repo()) is None


def test_extension_builds_in_the_image_of_the_same_version(world, tmp_path, monkeypatch):
    monkeypatch.setenv("GUFO_EXTENSIONS_DIR", str(tmp_path / "ext"))
    add.install_extension(world.cfg, "nemotron")
    assert world.calls[-1][-5:] == [f"{add.BUILD_IMAGE}:0.45.0", "gufo", "extension", "install", "nemotron"]
    add.install_extension(world.cfg, "update")
    assert world.calls[-1][-2:] == ["extension", "update"]
    with pytest.raises(ConfigError, match="not an extension name"):
        add.install_extension(world.cfg, "https://example.com/x@abc")
