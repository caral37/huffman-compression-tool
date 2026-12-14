"""Compare huff against zlib on different kinds of data.

    python benchmark.py                 # built-in synthetic datasets
    python benchmark.py a.txt b.png     # plus your own files

Ratio = compressed / original (smaller is better).
'H bound' is the order-0 Shannon entropy limit: the best any code that treats
bytes independently can do, so Huffman should land just above it.
"""
import math
import os
import random
import sys
import time
import zlib
from collections import Counter
from contextlib import contextmanager

import huff

N = 200_000


@contextmanager
def timer(result: dict, key: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        result[key] = time.perf_counter() - start


def entropy_ratio(data: bytes) -> float:
    n = len(data)
    h = -sum(c / n * math.log2(c / n) for c in Counter(data).values())
    return h / 8


def zipf_words(rng, vocab, n_bytes, sep=" "):
    weights = [1 / (i + 1) for i in range(len(vocab))]
    out, size = [], 0
    while size < n_bytes:
        w = rng.choices(vocab, weights, k=64)
        chunk = sep.join(w) + sep
        out.append(chunk)
        size += len(chunk.encode("utf-8"))
    return "".join(out).encode("utf-8")[:n_bytes]


def make_datasets():
    rng = random.Random(42)
    letters = "etaoinshrdlcumwfgypbvkjxqz"
    english_vocab = ["".join(rng.choices(letters, weights=range(26, 0, -1), k=rng.randrange(2, 9)))
                     for _ in range(2000)]
    multi_vocab = ["héllo", "wörld", "naïve", "café", "नमस्ते", "भारत", "你好", "世界",
                   "മലയാളം", "കേരളം", "привет", "мир", "🙂", "🚀"] + english_vocab[:200]

    text = zipf_words(rng, english_vocab, N)
    sets = {
        "English-like text": text,
        "Unicode text (UTF-8)": zipf_words(rng, multi_vocab, N),
        "Python source (huff.py)": open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "huff.py"), "rb").read(),
        "Repeated phrase": b"the quick brown fox jumps over the lazy dog. " * (N // 45),
        "Skewed binary (geometric)": bytes(min(255, int(rng.expovariate(0.35))) for _ in range(N)),
        "Zero-heavy binary (95% 0)": bytes(0 if rng.random() < 0.95 else rng.randrange(1, 256) for _ in range(N)),
        "Random bytes": bytes(rng.randrange(256) for _ in range(N)),
        "Already zlib-compressed": zlib.compress(text, 9),
        "Single repeated byte": b"A" * N,
    }
    for path in sys.argv[1:]:
        with open(path, "rb") as f:
            sets[os.path.basename(path)] = f.read()
    return sets


def main():
    rows = []
    for name, data in make_datasets().items():
        t = {}
        with timer(t, "huff"):
            h = huff.compress_bytes(data)
        with timer(t, "huff_d"):
            assert huff.decompress_bytes(h) == data, f"round trip failed for {name}"
        with timer(t, "zlib"):
            z = zlib.compress(data, 9)
        assert zlib.decompress(z) == data
        rows.append((name, len(data), entropy_ratio(data), len(h) / len(data), len(z) / len(data),
                     t["huff"], t["huff_d"], t["zlib"]))

    print(f"{'dataset':<28}{'bytes':>9}{'H bound':>9}{'huff':>8}{'zlib-9':>8}"
          f"{'huff c(s)':>11}{'huff d(s)':>11}{'zlib c(s)':>11}")
    print("-" * 95)
    for name, size, hb, hr, zr, tc, td, tz in rows:
        print(f"{name:<28}{size:>9,}{hb:>9.3f}{hr:>8.3f}{zr:>8.3f}{tc:>11.3f}{td:>11.3f}{tz:>11.3f}")
    print("\nratio = compressed/original (lower is better)")


if __name__ == "__main__":
    main()
