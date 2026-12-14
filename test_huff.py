"""Tests for huff.py. Run with:  python -m unittest -v   (or pytest)"""
import contextlib
import io
import math
import os
import random
import tempfile
import unittest

import huff


def roundtrip(data: bytes) -> bytes:
    packed = huff.compress_bytes(data)
    assert huff.decompress_bytes(packed) == data
    return packed


class RoundTripTests(unittest.TestCase):
    def test_empty(self):
        packed = roundtrip(b"")
        self.assertEqual(len(packed), huff.HEADER.size)

    def test_single_byte(self):
        roundtrip(b"x")

    def test_single_repeated_character(self):
        data = b"a" * 100_000
        packed = roundtrip(data)
        self.assertLess(len(packed), 20)  # header + tiny tree only

    def test_single_repeated_zero_byte(self):
        roundtrip(b"\x00" * 1000)

    def test_two_symbols(self):
        roundtrip(b"ab" * 500 + b"a" * 7)

    def test_all_256_byte_values(self):
        roundtrip(bytes(range(256)) * 4)

    def test_random_binary(self):
        rng = random.Random(1)
        roundtrip(bytes(rng.randrange(256) for _ in range(50_000)))

    def test_skewed_binary(self):
        rng = random.Random(2)
        data = bytes(rng.choices(range(256), weights=[2 ** -(i % 16) for i in range(256)], k=50_000))
        packed = roundtrip(data)
        self.assertLess(len(packed), len(data))

    def test_unicode_text(self):
        text = "Héllo, wörld! नमस्ते 你好 മലയാളം 🙂🚀 " * 200
        data = text.encode("utf-8")
        roundtrip(data)
        self.assertEqual(huff.decompress_bytes(huff.compress_bytes(data)).decode("utf-8"), text)

    def test_ascii_text_shrinks(self):
        data = (b"the quick brown fox jumps over the lazy dog " * 500)
        self.assertLess(len(roundtrip(data)), len(data) * 0.7)

    def test_deep_tree_fibonacci_frequencies(self):
        fib = [1, 1]
        while len(fib) < 20:
            fib.append(fib[-1] + fib[-2])
        data = b"".join(bytes([i]) * n for i, n in enumerate(fib))
        random.Random(3).shuffle(l := list(data))
        data = bytes(l)
        codes = huff.build_codes(huff.build_tree(huff.build_frequency_table(data)))
        self.assertGreaterEqual(max(n for _, n in codes.values()), 15)
        roundtrip(data)

    def test_many_random_small_inputs(self):
        rng = random.Random(4)
        for _ in range(200):
            n = rng.randrange(0, 60)
            alphabet = rng.randrange(1, 10)
            roundtrip(bytes(rng.randrange(alphabet) for _ in range(n)))


class CodeProperties(unittest.TestCase):
    def setUp(self):
        self.data = b"abracadabra alakazam " * 50
        self.freqs = huff.build_frequency_table(self.data)
        self.codes = huff.build_codes(huff.build_tree(self.freqs))

    def test_prefix_free(self):
        strings = [format(c, f"0{n}b") for c, n in self.codes.values()]
        for a in strings:
            for b in strings:
                if a is not b:
                    self.assertFalse(b.startswith(a), (a, b))

    def test_kraft_equality(self):  # a full binary tree satisfies sum 2^-len == 1
        self.assertAlmostEqual(sum(2.0 ** -n for _, n in self.codes.values()), 1.0)

    def test_average_length_within_one_bit_of_entropy(self):
        total = len(self.data)
        entropy = -sum(f / total * math.log2(f / total) for f in self.freqs.values())
        avg = sum(self.freqs[s] * n for s, (_, n) in self.codes.items()) / total
        self.assertGreaterEqual(avg, entropy - 1e-9)
        self.assertLess(avg, entropy + 1)

    def test_more_frequent_never_gets_longer_code(self):
        # ties may differ by a bit, so only compare strictly different frequencies
        for a in self.freqs:
            for b in self.freqs:
                if self.freqs[a] > self.freqs[b]:
                    self.assertLessEqual(self.codes[a][1], self.codes[b][1], (a, b))

    def test_deterministic(self):
        self.assertEqual(huff.compress_bytes(self.data), huff.compress_bytes(self.data))


class BitIOTests(unittest.TestCase):
    def test_writer_reader_roundtrip(self):
        rng = random.Random(5)
        items = [(rng.getrandbits(n), n) for n in (rng.randrange(1, 40) for _ in range(500))]
        w = huff.BitWriter()
        for v, n in items:
            w.write(v, n)
        w.flush()
        r = huff.BitReader(bytes(w.buf))
        for v, n in items:
            self.assertEqual(r.read_bits(n), v)


class CorruptInputTests(unittest.TestCase):
    def test_too_short(self):
        with self.assertRaises(ValueError):
            huff.decompress_bytes(b"HUF")

    def test_bad_magic(self):
        with self.assertRaises(ValueError):
            huff.decompress_bytes(b"NOPE" + bytes(20))

    def test_truncated(self):
        packed = huff.compress_bytes(b"hello huffman world " * 100)
        with self.assertRaises(ValueError):
            huff.decompress_bytes(packed[: len(packed) // 2])


class CLITests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = huff.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_compress_decompress_files(self):
        data = "Unicode ✓ and bytes \x00\xff".encode("utf-8") * 300
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "file.txt")
            with open(src, "wb") as f:
                f.write(data)

            code, out, _ = self.run_cli("compress", src, "--verify")
            self.assertEqual(code, 0)
            self.assertIn("ratio", out)
            self.assertTrue(os.path.exists(src + ".huf"))

            restored = os.path.join(tmp, "restored.txt")
            code, _, _ = self.run_cli("decompress", src + ".huf", "-o", restored)
            self.assertEqual(code, 0)
            with open(restored, "rb") as f:
                self.assertEqual(f.read(), data)

    def test_refuses_to_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "a.txt")
            with open(src, "wb") as f:
                f.write(b"hello hello hello")
            self.assertEqual(self.run_cli("compress", src)[0], 0)
            # default output of decompress is a.txt, which already exists
            code, _, err = self.run_cli("decompress", src + ".huf")
            self.assertEqual(code, 1)
            self.assertIn("already exists", err)
            self.assertEqual(self.run_cli("decompress", src + ".huf", "-f")[0], 0)

    def test_empty_file_via_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "empty")
            open(src, "wb").close()
            self.assertEqual(self.run_cli("compress", src, "--verify")[0], 0)
            out = os.path.join(tmp, "empty.out")
            self.assertEqual(self.run_cli("decompress", src + ".huf", "-o", out)[0], 0)
            self.assertEqual(os.path.getsize(out), 0)

    def test_missing_and_garbage_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(self.run_cli("compress", os.path.join(tmp, "nope"))[0], 1)
            bad = os.path.join(tmp, "bad.huf")
            with open(bad, "wb") as f:
                f.write(b"this is not huffman data")
            self.assertEqual(self.run_cli("decompress", bad)[0], 1)


if __name__ == "__main__":
    unittest.main()
