from pathlib import Path

import pytest

from halo_models import cli, units
from halo_models.config import DEFAULT_CONFIG, ConfigError, load, local_path
from halo_models.rules import RuleError, check_start


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """The repo's models.toml, without this machine's models.local.toml."""
    path = tmp_path / "repo.toml"
    path.write_text(DEFAULT_CONFIG.read_text())
    monkeypatch.setenv("HALO_CONFIG", str(path))
    return load()


def test_repo_config_loads(cfg):
    assert {"qwen4", "qwen4-llamacpp", "asr", "tts-clone", "kokoro"} <= set(cfg.services)
    assert cfg.default_llm == "qwen4"
    qwen4 = cfg.services["qwen4"]
    assert "{" not in " ".join(qwen4.command)
    assert qwen4.command[qwen4.command.index("--port") + 1] == "8080"
    assert qwen4.env["GUFO_MODELS_DIR"].endswith("/.local/share/halo-models/gufo/models")
    assert not qwen4.command[0].startswith("~")


def test_every_llm_answers_to_the_shared_name(cfg):
    for svc in cfg.services.values():
        if svc.group == "llm":
            names = [v for flag, v in zip(svc.command, svc.command[1:]) if flag in ("--served-model-name", "--alias")]
            names = ",".join(names).split(",")
            assert names[-1] == "local-llm" and len(names) == 2, svc.name


def test_profiles_expand_in_order_without_duplicates(cfg):
    names = [s.name for s in cfg.resolve(["voice", "asr", "qwen4"])]
    assert names == ["asr", "kokoro", "tts-clone", "qwen4"]


def test_unknown_name(cfg):
    with pytest.raises(ConfigError, match="unknown service or profile"):
        cfg.resolve(["nope"])


def test_rules_allow_voice_profile(cfg):
    check_start(cfg, [], cfg.resolve(["voice", "qwen4"]))


def test_rules_refuse_second_llm(cfg):
    with pytest.raises(RuleError, match="halo switch qwen4-llamacpp"):
        check_start(cfg, [cfg.services["qwen4"]], [cfg.services["qwen4-llamacpp"]])


def test_rules_ignore_already_running(cfg):
    asr = cfg.services["asr"]
    check_start(cfg, [asr], [asr])


def write_config(tmp_path: Path, extra: str) -> Path:
    p = tmp_path / "models.toml"
    p.write_text(f"""
[paths]
data = "{tmp_path}"
voices = "{{data}}/voices"
[limits]
npu_contexts = 3
{extra}
""")
    return p


def npu_service(name, port, contexts=1):
    return f"""
[services.{name}]
description = "test"
device = "npu"
npu_contexts = {contexts}
port = {port}
health = "/ready"
command = ["x", "--port", "{{port}}"]
"""


def test_rules_refuse_fourth_npu_context(tmp_path):
    cfg = load(write_config(tmp_path, npu_service("a", 1, 2) + npu_service("b", 2) + npu_service("c", 3)))
    check_start(cfg, [], [cfg.services["a"], cfg.services["b"]])
    with pytest.raises(RuleError, match="fits 3 contexts"):
        check_start(cfg, [cfg.services["a"], cfg.services["b"]], [cfg.services["c"]])


def test_config_rejects_too_many_contexts(tmp_path):
    with pytest.raises(ConfigError, match="limit is 3"):
        load(write_config(tmp_path, npu_service("a", 1, 4)))


def test_config_rejects_unknown_placeholder(tmp_path):
    with pytest.raises(ConfigError, match="unknown placeholder"):
        load(write_config(tmp_path, npu_service("a", 1).replace('"x"', '"{nope}"')))


def test_unit_render(cfg, tmp_path):
    text = units.render(cfg, cfg.services["qwen4"])
    assert "ExecStart=" in text and "--served-model-name qwen4-35b-a3b" in text
    assert "Environment=GUFO_MODELS_DIR=" in text
    assert "Restart=on-failure" in text
    assert units.write(cfg, cfg.services["qwen4"], tmp_path) is True
    assert units.write(cfg, cfg.services["qwen4"], tmp_path) is False


def test_quoting():
    assert units._quote("plain") == "plain"
    assert units._quote("a b") == '"a b"'
    assert units._quote("50%") == "50%%"
    assert units._quote("$HOME") == "$$HOME"
    assert units._quote_env("A=$x") == "A=$x"


def test_clone_voice_args(tmp_path):
    (tmp_path / "me.wav").write_bytes(b"")
    (tmp_path / "me.txt").write_text("hello")
    (tmp_path / "half.wav").write_bytes(b"")
    args, skipped = units.clone_voice_args(tmp_path)
    assert args == ["--voice", f"me={tmp_path}/me.wav", "--voice-text", f"me={tmp_path}/me.txt",
                    "--voice-lang", "me=english"]
    assert skipped == ["half"]


def test_names_for_completion(cfg, capsys):
    def names(kind):
        assert cli.main(["_names", kind]) == 0
        return {line.split(":", 1)[0] for line in capsys.readouterr().out.splitlines()}

    assert names("all") == set(cfg.services) | set(cfg.profiles)
    assert names("services") == set(cfg.services)
    assert names("llms") == {s.name for s in cfg.services.values() if s.group == "llm"}
    assert {"qwen4", "qwen4-llamacpp"} <= names("llms")


def test_names_by_state_for_completion(tmp_path, monkeypatch, capsys):
    path = write_config(tmp_path, "".join(SERVICE.format(n) for n in "abc") + '[defaults]\nllm = "a"\n'
                        '[profiles]\nup = ["a"]\nmixed = ["a", "b"]\ndown = ["b", "c"]\n')
    monkeypatch.setattr(cli, "unit_state", lambda s: "active" if s.name == "a" else "inactive")

    def names(kind):
        assert cli.main(["--config", str(path), "_names", kind]) == 0
        return {line.split(":", 1)[0] for line in capsys.readouterr().out.splitlines()}

    assert names("running") == {"a", "up", "mixed"}
    assert names("stopped") == {"b", "c", "mixed", "down"}


def test_zsh_completion_lists_every_subcommand():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "cmd")
    text = (Path(__file__).parent.parent / "completions" / "_halo").read_text()
    block = text.split("commands=(", 1)[1].split("\n  )", 1)[0]
    listed = {line.strip().strip("'").split(":", 1)[0] for line in block.splitlines() if line.strip()}
    assert listed == {c for c in sub.choices if not c.startswith("_")}


SERVICE = """[services.{}]
description = "x"
device = "gpu"
port = 1
health = "/"
command = ["x", "{{port}}"]
"""


def test_local_file_is_merged_over_the_main_one(tmp_path):
    path = write_config(tmp_path, SERVICE.format("a") + '[defaults]\nllm = "a"\n[profiles]\np = ["a"]\n')
    local_path(path).write_text(SERVICE.format("b") + '[services.a]\noverride = true\nport = 2\n'
                                '[defaults]\nllm = "b"\n[profiles]\nq = ["a", "b"]\n')
    cfg = load(path)
    assert (cfg.services["a"].port, cfg.services["a"].command) == (2, ["x", "2"])
    assert cfg.services["a"].description == "x"
    assert cfg.default_llm == "b"
    assert cfg.profiles == {"p": ["a"], "q": ["a", "b"]}


def test_local_file_errors(tmp_path):
    path = write_config(tmp_path, SERVICE.format("a"))
    local = local_path(path)
    for text, error in ((SERVICE.format("a"), "already exists"),
                        ("[services.b]\noverride = true\n", "nothing to override"),
                        ("not toml", "models.local.toml")):
        local.write_text(text)
        with pytest.raises(ConfigError, match=error):
            load(path)


def test_status_lists_inactive_last(monkeypatch, capsys):
    from types import SimpleNamespace as NS
    from halo_models import cli
    states = {"a": "inactive", "b": "active", "c": "failed", "d": "inactive", "e": "active"}
    svcs = {n: NS(name=n, port=9 - i, device="gpu", npu_contexts=0, description="x" * 200)
            for i, n in enumerate(states)}
    monkeypatch.setattr(cli, "unit_state", lambda s: states[s.name])
    monkeypatch.setattr(cli, "healthy", lambda s: True)
    monkeypatch.setattr(cli, "port_open", lambda p: False)
    monkeypatch.setattr(cli, "gpu_memory", lambda: "?")
    monkeypatch.setattr(cli, "service_memory", lambda s: {"b": 1, "c": None, "e": 2}[s.name] * 2**30)
    cfg = NS(services=svcs, npu_contexts=3)
    cli.cmd_status(cfg, NS(sort=None))
    lines = capsys.readouterr().out.splitlines()
    assert [ln[0] for ln in lines[1:6]] == ["b", "c", "e", "a", "d"]
    assert all(ln.endswith("x" * 200) for ln in lines[1:6])  # whole when piped
    for sort, order in (("memory", "ebcad"), ("name", "bcead"), ("port", "ecbda")):
        cli.cmd_status(cfg, NS(sort=sort))
        assert "".join(ln[0] for ln in capsys.readouterr().out.splitlines()[1:6]) == order


def test_status_table_fits_the_terminal(monkeypatch):
    from halo_models import cli
    monkeypatch.delenv("NO_COLOR", raising=False)
    rows = [("a", "active", ":1", "gpu", "1.0 GiB", "ok", "x" * 200), ("b", "inactive", ":2", "gpu", "", "", "short")]
    _, a, b = cli.status_table(rows, 80)
    assert len(a) == 80 and a.endswith("…")
    assert b.startswith("\033[90m") and b.endswith("short\033[0m")


def test_process_gpu_memory_counts_each_client_once(tmp_path):
    fds = tmp_path / "42" / "fdinfo"
    fds.mkdir(parents=True)
    client = "pos:\t0\ndrm-client-id:\t{}\ndrm-pdev:\t0000:c3:00.0\ndrm-resident-vram:\t{}\ndrm-resident-gtt:\t{}\n"
    (fds / "3").write_text(client.format(7, "512 KiB", "3 MiB"))
    (fds / "4").write_text(client.format(7, "512 KiB", "3 MiB"))
    (fds / "5").write_text(client.format(8, "0", "1 MiB"))
    (fds / "6").write_text("pos:\t0\nflags:\t02\n")
    assert cli.process_gpu_memory("42", tmp_path) == 4 * 2**20 + 512 * 2**10
    assert cli.process_gpu_memory("43", tmp_path) == 0
