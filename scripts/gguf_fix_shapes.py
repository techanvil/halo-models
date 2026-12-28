#!/usr/bin/env python3
"""Copy a GGUF, dropping trailing 1s from its tensor shapes (2048 x 64 x 1 x 1 -> 2048 x 64).

Some llama-quantize builds write every shape with four dimensions, and Gufo then reports tensors as
missing. Metadata and tensor data are copied unchanged. See "Adapting a GGUF for Gufo" in docs/notes.md.

Usage: gguf_fix_shapes.py IN.gguf OUT.gguf
"""
import shutil
import struct
import sys
from pathlib import Path
from typing import BinaryIO

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value types
STRING, ARRAY = 8, 9


class Copier:
    """Reads fields from one file and keeps the bytes read, to write them out again."""

    def __init__(self, f: BinaryIO):
        self.f, self.out = f, bytearray()

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("the file is truncated")
        self.out += b
        return b

    def number(self, fmt: str) -> int:
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self) -> bytes:
        return self.take(self.number("Q"))

    def value(self, kind: int) -> bytes:
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            item, count = self.number("I"), self.number("Q")
            if item in SIZES:
                return self.take(SIZES[item] * count)
            for _ in range(count):
                self.value(item)
            return b""
        return self.take(SIZES[kind])


def fix(src: Path, dst: Path) -> int:
    """Returns how many tensors had their shape shortened."""
    with open(src, "rb") as f:
        c = Copier(f)
        if c.take(4) != b"GGUF":
            raise ValueError(f"{src} is not a GGUF file")
        c.number("I")  # version
        tensors, pairs = c.number("Q"), c.number("Q")
        align = 32
        for _ in range(pairs):
            key = c.string()
            value = c.value(c.number("I"))
            if key == b"general.alignment":
                align = struct.unpack("<I", value)[0]
        fixed = 0
        for _ in range(tensors):
            c.string()
            keep = len(c.out)
            count = c.number("I")
            dims = [c.number("Q") for _ in range(count)]
            while len(dims) > 1 and dims[-1] == 1:
                dims.pop()
            fixed += len(dims) != count
            del c.out[keep:]
            c.out += struct.pack(f"<I{len(dims)}Q", len(dims), *dims)
            c.take(12)  # type and data offset, which is relative to the start of the data
        f.seek(-f.tell() % align, 1)
        c.out += bytes(-len(c.out) % align)
        with open(dst, "xb") as out:
            out.write(c.out)
            shutil.copyfileobj(f, out, 64 * 2**20)
    return fixed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        print(f"Shortened {fix(Path(sys.argv[1]), Path(sys.argv[2]))} tensor shapes")
    except (OSError, ValueError) as e:
        sys.exit(f"gguf_fix_shapes: {e}")
