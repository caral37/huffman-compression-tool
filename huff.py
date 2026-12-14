#!/usr/bin/env python3
"""huff - lossless file compression with Huffman coding.

Usage:
    python huff.py compress   file.txt            -> file.txt.huf
    python huff.py decompress file.txt.huf        -> file.txt
    python huff.py compress   file.txt --verify   (round-trip check after compressing)

File format (integers are big-endian)
-------------------------------------
offset  size  field
0       4     magic  b"HUF1"
4       8     original length in bytes (uint64)
12      ...   tree, as a pre-order bitstream, zero-padded to a byte boundary:
                  1 + 8-bit symbol        -> leaf
                  0, <left>, <right>      -> internal node
...     ...   payload: the Huffman code of every input byte, zero-padded

Special cases
  * empty input     -> header only, no tree, no payload
  * one distinct byte -> the tree is a single leaf; its code has length 0, so
                        the payload is empty and the length field says how
                        many times to repeat the byte
"""
from __future__ import annotations

import argparse
import heapq
import os
import struct
import sys
from collections import Counter

MAGIC = b"HUF1"
HEADER = struct.Struct(">4sQ")
SUFFIX = ".huf"


# --------------------------------------------------------------------------
# Binary tree + min-heap: building the Huffman tree
# --------------------------------------------------------------------------
class Node:
    """A node of the Huffman tree. Internal nodes always have two children."""

    __slots__ = ("freq", "symbol", "left", "right")

    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right

    @property
    def is_leaf(self):
        return self.left is None


def build_frequency_table(data: bytes) -> Counter:
    """Step 1: count how often each byte value occurs."""
    return Counter(data)


def build_tree(freqs) -> Node | None:
    """Step 2: repeatedly merge the two least frequent nodes (min-heap).

    Heap entries are (frequency, tie_breaker, node). The unique tie_breaker
    means two equal frequencies never fall through to comparing Node objects,
    and it makes the resulting tree deterministic.
    """
    heap = [(f, i, Node(f, s)) for i, (s, f) in enumerate(sorted(freqs.items()))]
    if not heap:
        return None
    heapq.heapify(heap)
    counter = len(heap)
    while len(heap) > 1:
        f1, _, a = heapq.heappop(heap)
        f2, _, b = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, counter, Node(f1 + f2, None, a, b)))
        counter += 1
    return heap[0][2]


def build_codes(root: Node | None) -> dict[int, tuple[int, int]]:
    """Step 3: walk the tree; left edge = 0, right edge = 1.

    Returns {symbol: (code_value, code_length_in_bits)}. A single-leaf tree
    gets length 0 (nothing needs to be stored, see module docstring).
    """
    codes: dict[int, tuple[int, int]] = {}
    if root is None:
        return codes
    stack = [(root, 0, 0)]
    while stack:  # iterative DFS, no recursion limit worries
        node, code, length = stack.pop()
        if node.is_leaf:
            codes[node.symbol] = (code, length)
        else:
            stack.append((node.right, (code << 1) | 1, length + 1))
            stack.append((node.left, code << 1, length + 1))
    return codes


# --------------------------------------------------------------------------
# Bit manipulation: packing and unpacking bits
# --------------------------------------------------------------------------
class BitWriter:
    """Accumulates bits MSB-first into a bytearray."""

    def __init__(self):
        self.buf = bytearray()
        self._acc = 0  # bits not yet flushed to buf
        self._n = 0    # how many bits are in _acc

    def write(self, value: int, nbits: int) -> None:
        self._acc = (self._acc << nbits) | value
        self._n += nbits
        while self._n >= 8:
            self._n -= 8
            self.buf.append((self._acc >> self._n) & 0xFF)
        self._acc &= (1 << self._n) - 1

    def flush(self) -> None:
        """Pad the final partial byte with zero bits."""
        if self._n:
            self.buf.append((self._acc << (8 - self._n)) & 0xFF)
            self._acc = 0
            self._n = 0


class BitReader:
    """Reads bits MSB-first from a bytes-like object."""

    def __init__(self, data, pos: int = 0):
        self.data = data
        self.pos = pos  # next byte
        self.bit = 0    # next bit inside that byte (0 = MSB)

    def read_bit(self) -> int:
        if self.pos >= len(self.data):
            raise ValueError("unexpected end of data")
        b = (self.data[self.pos] >> (7 - self.bit)) & 1
        self.bit += 1
        if self.bit == 8:
            self.bit = 0
            self.pos += 1
        return b

    def read_bits(self, n: int) -> int:
        v = 0
        for _ in range(n):
            v = (v << 1) | self.read_bit()
        return v

    def align(self) -> None:
        """Skip to the next byte boundary."""
        if self.bit:
            self.bit = 0
            self.pos += 1


# --------------------------------------------------------------------------
# Tree (de)serialisation: this is the file header
# --------------------------------------------------------------------------
def write_tree(root: Node, w: BitWriter) -> None:
    stack = [root]
    while stack:
        n = stack.pop()
        if n.is_leaf:
            w.write(1, 1)
            w.write(n.symbol, 8)
        else:
            w.write(0, 1)
            stack.append(n.right)  # pushed first so left is popped first
            stack.append(n.left)


def read_tree(r: BitReader, depth: int = 0) -> Node:
    if depth > 256:  # a valid tree over 256 symbols is at most 255 deep
        raise ValueError("corrupt tree")
    if r.read_bit():
        return Node(0, r.read_bits(8))
    left = read_tree(r, depth + 1)
    right = read_tree(r, depth + 1)
    return Node(0, None, left, right)


# --------------------------------------------------------------------------
# Compress / decompress (in memory)
# --------------------------------------------------------------------------
def compress_bytes(data: bytes) -> bytes:
    header = HEADER.pack(MAGIC, len(data))
    if not data:
        return header

    root = build_tree(build_frequency_table(data))
    codes = build_codes(root)

    w = BitWriter()
    write_tree(root, w)
    w.flush()  # payload starts on a byte boundary
    write = w.write
    for byte in data:
        code, length = codes[byte]
        write(code, length)
    w.flush()
    return header + bytes(w.buf)


def decompress_bytes(blob: bytes) -> bytes:
    if len(blob) < HEADER.size:
        raise ValueError("file too short to be a .huf file")
    magic, size = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError("not a .huf file (bad magic number)")
    if size == 0:
        return b""

    r = BitReader(blob, HEADER.size)
    root = read_tree(r)
    r.align()

    if root.is_leaf:  # one distinct byte, repeated
        return bytes([root.symbol]) * size

    out = bytearray()
    node = root
    remaining = size
    for byte in memoryview(blob)[r.pos:]:
        for shift in range(7, -1, -1):
            node = node.right if (byte >> shift) & 1 else node.left
            if node.is_leaf:
                out.append(node.symbol)
                remaining -= 1
                if remaining == 0:
                    return bytes(out)
                node = root
    raise ValueError("unexpected end of data (file is truncated or corrupt)")


# --------------------------------------------------------------------------
# File helpers and reporting
# --------------------------------------------------------------------------
def compression_ratio(original: int, compressed: int) -> float:
    """compressed / original; smaller is better, > 1 means the file grew."""
    return compressed / original if original else float("inf")


def format_report(src: str, dst: str, original: int, compressed: int) -> str:
    lines = [
        f"{src} -> {dst}",
        f"  original:   {original:>12,} bytes",
        f"  compressed: {compressed:>12,} bytes",
    ]
    if original:
        ratio = compression_ratio(original, compressed)
        saved = (1 - ratio) * 100
        verdict = f"{saved:.1f}% saved" if saved >= 0 else f"{-saved:.1f}% larger"
        lines.append(f"  ratio:      {ratio:>12.3f}  ({verdict})")
    else:
        lines.append("  ratio:      n/a (empty input)")
    return "\n".join(lines)


def _check_destination(src: str, dst: str, force: bool) -> None:
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("input and output are the same file")
    if os.path.exists(dst) and not force:
        raise FileExistsError(f"{dst} already exists (use -f to overwrite)")


def cmd_compress(args) -> int:
    dst = args.output or args.input + SUFFIX
    _check_destination(args.input, dst, args.force)
    with open(args.input, "rb") as f:
        data = f.read()
    packed = compress_bytes(data)
    if args.verify and decompress_bytes(packed) != data:
        raise ValueError("verification FAILED: round trip differs from input")
    with open(dst, "wb") as f:
        f.write(packed)
    print(format_report(args.input, dst, len(data), len(packed)))
    if args.verify:
        print("  verified:   round trip is byte-for-byte identical")
    return 0


def cmd_decompress(args) -> int:
    src = args.input
    if args.output:
        dst = args.output
    elif src.endswith(SUFFIX) and len(src) > len(SUFFIX):
        dst = src[: -len(SUFFIX)]
    else:
        dst = src + ".out"
    _check_destination(src, dst, args.force)
    with open(src, "rb") as f:
        blob = f.read()
    data = decompress_bytes(blob)
    with open(dst, "wb") as f:
        f.write(data)
    print(f"{src} -> {dst}  ({len(blob):,} -> {len(data):,} bytes)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="huff", description="Huffman file compressor")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compress", help="compress a file to <file>.huf")
    c.add_argument("input")
    c.add_argument("-o", "--output", help="output path (default: <input>.huf)")
    c.add_argument("--verify", action="store_true",
                   help="decompress in memory and compare before writing")
    c.add_argument("-f", "--force", action="store_true", help="overwrite output")
    c.set_defaults(func=cmd_compress)

    d = sub.add_parser("decompress", help="restore the original file")
    d.add_argument("input")
    d.add_argument("-o", "--output", help="output path (default: strip .huf)")
    d.add_argument("-f", "--force", action="store_true", help="overwrite output")
    d.set_defaults(func=cmd_decompress)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"huff: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
