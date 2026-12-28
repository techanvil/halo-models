import importlib.util
import struct
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "gguf_fix_shapes", Path(__file__).parent.parent / "scripts/gguf_fix_shapes.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def text(s: str) -> bytes:
    return struct.pack("<Q", len(s)) + s.encode()


def gguf(shapes: dict[str, list[int]], data: bytes) -> bytes:
    out = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), 3)
    out += text("general.alignment") + struct.pack("<II", 4, 64)
    out += text("words") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc")
    out += text("n") + struct.pack("<IIQ", 9, 4, 2) + bytes(8)
    for i, (name, dims) in enumerate(shapes.items()):
        out += text(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, 0, i * 64)
    return out + bytes(-len(out) % 64) + data


def test_only_trailing_ones_are_dropped(tmp_path):
    data = bytes(range(200))
    (tmp_path / "in").write_bytes(gguf({"a": [8, 4, 1, 1], "b": [16, 1, 1, 1], "c": [1, 8], "d": [1, 1]}, data))
    assert tool.fix(tmp_path / "in", tmp_path / "out") == 3
    assert (tmp_path / "out").read_bytes() == gguf({"a": [8, 4], "b": [16], "c": [1, 8], "d": [1]}, data)


def test_refuses_other_files_and_overwriting(tmp_path):
    (tmp_path / "in").write_bytes(b"nope" * 20)
    with pytest.raises(ValueError, match="not a GGUF"):
        tool.fix(tmp_path / "in", tmp_path / "out")
    (tmp_path / "in").write_bytes(gguf({"a": [2]}, b"x"))
    (tmp_path / "out").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        tool.fix(tmp_path / "in", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == b"keep"
