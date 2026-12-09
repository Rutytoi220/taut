"""Bit-exactness, LZ-feature parity, and framing tests for `codec`.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import codec  # noqa: E402

HAVE_MODEL = codec.neural_available()
TEXT = (b"def compress(chunk, state):\n"
        b"    # deterministic integer inference only\n"
        b"    return state.encode(chunk)\n" * 40)
RANDOM = bytes(range(256)) * 8
ZEROS = b"\x00" * 4096
REPEAT = (b"2026-01-01T00:00:00Z INFO  worker-1 chunk=00042 status=ok\n" * 300)
COMPRESSED = bytes(np.random.default_rng(7).integers(0, 256, 8192, dtype=np.uint8).tobytes())


class TestExpLut(unittest.TestCase):
    def test_monotone_and_bounded(self):
        freqs, probs = codec.exp_lut()
        self.assertEqual(freqs.shape, (codec.EXP_LUT_LEN,))
        self.assertTrue(np.all(np.diff(freqs) <= 0))
        self.assertTrue(np.all(freqs >= 1))
        self.assertEqual(freqs[0], 1 << 16)
        self.assertTrue(np.allclose(probs, freqs / 65536.0, rtol=0, atol=0))

    def test_integer_recurrence_is_reproducible(self):
        """The table must be pure integer arithmetic (no libm exp)."""
        v, expect = 1 << 16, []
        for _ in range(64):
            expect.append(max(v, 1))
            v = (v * codec.DEFAULT_EXP_STEP_Q20) >> 20
        freqs, _ = codec.exp_lut()
        self.assertEqual(freqs[:64].tolist(), expect)


@unittest.skipUnless(HAVE_MODEL, "neural weights missing (run train.py)")
class TestNeuralRoundtrip(unittest.TestCase):
    def test_bit_exact_roundtrip(self):
        """Roundtrip must be exact for every kind of input, including data the model
        cannot predict.  Only text is expected to actually shrink; the predictor is
        allowed to expand random bytes (that is what the mode fallback is for)."""
        model = codec.get_model()
        for name, data in (("text", TEXT), ("random", RANDOM), ("zeros", ZEROS),
                           ("compressed", COMPRESSED), ("repeat", REPEAT)):
            with self.subTest(name):
                payload = model.encode(data)
                self.assertEqual(model.decode(payload, len(data)), data)
        self.assertLess(len(model.encode(TEXT)), len(TEXT) // 2)

    def test_lz_match_collapses_repetition(self):
        """The in-chunk match model must turn a repeated log line into a handful of
        bits per *line* -- this is the feature that beats zstd on repetitive logs."""
        model = codec.get_model()
        payload = model.encode(REPEAT)
        self.assertLess(len(payload), len(REPEAT) // 9)   # < 0.9 bit/byte
        # Pathological zero runs are the hybrid fallback's job: the *hybrid* must
        # never expand them, even though the neural model dislikes unseen bytes.
        mode, payload = codec.compress_chunk(b"\x00" * 16384)
        self.assertNotEqual(mode, codec.MODE_NEURAL)
        self.assertLessEqual(len(payload), 16384)

    def test_empty_chunk(self):
        model = codec.get_model()
        self.assertEqual(model.encode(b""), b"")
        self.assertEqual(model.decode(b"", 0), b"")

    def test_numpy_rows_do_not_alias(self):
        """Guard against in-place logit updates mutating the weight tables."""
        model = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="python")
        before = model.t1.copy()
        model.encode(TEXT[:2048])
        self.assertTrue(np.array_equal(before, model.t1))


@unittest.skipUnless(HAVE_MODEL, "neural weights missing")
class TestLzFeatures(unittest.TestCase):
    """`train.precompute_lz` must describe exactly what the codec does at runtime,
    otherwise the trained tables would be applied to different features."""

    def test_vectorised_features_match_scalar_reference(self):
        import train

        rng = np.random.default_rng(3)
        data = (b"2026-01-01T00:00:00Z INFO worker-1 status=ok\n" * 60
                + rng.integers(0, 256, 2000, dtype=np.uint8).tobytes()
                + b"\x00" * 400 + b"abcabcabcabc" * 90)
        rows, buckets = train.precompute_lz(data)

        # `precompute_lz` returns rows aligned with positions 3.. (the model's
        # first prediction is byte 3, which has no LZ feature yet).
        ref_rows, ref_buckets = [0], [0]
        chunk = 16384
        for start in range(0, len(data), chunk):
            seg = data[start:start + chunk]
            tab = [0xFFFF] * codec.LZ_TABLE_SIZE
            for i in range(4, len(seg)):
                h = codec.lz_hash(seg[i - 4], seg[i - 3], seg[i - 2], seg[i - 1])
                p, row, m = tab[h], 0, 0
                if p != 0xFFFF and seg[p - 4:p] == seg[i - 4:i]:
                    m = 4
                    while (m < 7 and p - m - 1 >= 1 and i - m - 1 >= 1
                           and seg[p - m - 1] == seg[i - m - 1]):
                        m += 1
                    row = 1 + seg[p] * 8 + m
                tab[h] = i
                ref_rows.append(row)
                ref_buckets.append(m)
        self.assertEqual(list(rows), ref_rows)
        self.assertEqual(list(buckets), ref_buckets)


class TestFrequencyNormalisation(unittest.TestCase):
    """`normalize_freqs` must always produce exactly 2^16 of mass with every symbol
    >= 1: the coder requires nonzero probabilities and the CDF total must match."""

    def test_exact_and_nonzero(self):
        rng = np.random.default_rng(4)
        cases = [
            np.ones(256, np.int64),
            np.concatenate([[1 << 16], np.ones(255, np.int64)]),
            np.concatenate([[1 << 16], np.full(255, 3, np.int64)]),
            np.concatenate([np.full(128, 1 << 16), np.ones(128, np.int64)]),
        ]
        for _ in range(300):
            k = rng.integers(2, 257)
            f = rng.integers(1, 1 << 16, size=int(k))
            if k < 256:
                pad = rng.integers(1, 4, size=256 - int(k))
                f = np.concatenate([f, pad])
            cases.append(f)
        for f in cases:
            n = codec.normalize_freqs(f)
            self.assertEqual(int(n.sum()), 1 << 16)
            self.assertGreaterEqual(int(n.min()), 1)

    def test_glyph_spread_matches_backend(self):
        if not (codec.neural_available() and codec.native_available()):
            self.skipTest("needs weights + native backend")
        py = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="python")
        rs = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="native")
        rng = np.random.default_rng(9)
        # pathological payloads: long runs, extreme symbol spreads, binary noise
        cases = [b"\x00" * 4096 + bytes(range(256)) * 4,
                 (b"a" + b"\xff" * 31) * 200,
                 rng.integers(0, 256, 8192, dtype=np.uint8).tobytes()]
        for data in cases:
            self.assertEqual(py.encode(data), rs.encode(data))


class TestChunkMode(unittest.TestCase):
    def test_never_expands_on_random_data(self):
        mode, payload = codec.compress_chunk(COMPRESSED)
        self.assertEqual(mode, codec.MODE_RAW)
        self.assertEqual(payload, COMPRESSED)

    def test_hybrid_beats_zstd_on_text(self):
        if not HAVE_MODEL:
            self.skipTest("neural weights missing")
        mode, payload = codec.compress_chunk(TEXT)
        z = codec._ZC.compress(TEXT)
        self.assertLessEqual(len(payload), len(z))
        self.assertIn(mode, (codec.MODE_NEURAL, codec.MODE_ZSTD))

    def test_forced_modes_roundtrip(self):
        for mode in (codec.MODE_RAW, codec.MODE_ZSTD):
            with self.subTest(mode=codec.MODE_NAMES[mode]):
                m, payload = codec.compress_chunk(b"hello world " * 100,
                                                  allowed_modes=(mode,))
                self.assertEqual(m, mode)
                self.assertEqual(codec.decompress_chunk(m, payload, 1200), b"hello world " * 100)


class TestFraming(unittest.TestCase):
    def test_frame_roundtrip(self):
        frame = codec.frame_chunk(3, TEXT, allowed_modes=(codec.MODE_ZSTD,))
        cid, mode, raw_len, payload_len, digest = codec.parse_frame_header(
            frame[:codec.FRAME_HEADER_SIZE])
        self.assertEqual((cid, mode, raw_len), (3, codec.MODE_ZSTD, len(TEXT)))
        self.assertEqual(payload_len, len(frame) - codec.FRAME_HEADER_SIZE)
        self.assertEqual(digest, hashlib.sha256(TEXT).digest())
        self.assertEqual(codec.unframe_chunk(frame), TEXT)

    def test_corruption_is_detected(self):
        frame = bytearray(codec.frame_chunk(0, TEXT, allowed_modes=(codec.MODE_ZSTD,)))
        frame[-1] ^= 0x40
        with self.assertRaises((ValueError, RuntimeError)):
            codec.unframe_chunk(bytes(frame))

    def test_bad_magic(self):
        frame = bytearray(codec.frame_chunk(0, TEXT, allowed_modes=(codec.MODE_RAW,)))
        frame[0] = ord("X")
        with self.assertRaises(ValueError):
            codec.parse_frame_header(bytes(frame[:codec.FRAME_HEADER_SIZE]))


@unittest.skipUnless(HAVE_MODEL, "neural weights missing")
class TestCrossProcessDeterminism(unittest.TestCase):
    """The encoder must be bit-identical in another process (separate PIDs, fresh
    interpreter, different memory layout) -- the failure mode that would corrupt a
    live arithmetic-coded stream if probabilities drifted by one fixed-point step."""

    SCRIPT = (
        "import sys, hashlib; sys.path.insert(0, {root!r});"
        "import codec;"
        "model = codec.get_model();"
        "data = open({path!r}, 'rb').read();"
        "out = model.encode(data) + model.encode(data[:4096]);"
        "print(hashlib.sha256(out).hexdigest())"
    )

    def test_two_processes_agree(self):
        with tempfile.NamedTemporaryFile(delete=False) as fp:
            fp.write(TEXT * 3)
            path = fp.name
        try:
            script = self.SCRIPT.format(root=ROOT, path=path)
            outs = []
            for _ in range(2):
                res = subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                                     capture_output=True, text=True, check=True)
                outs.append(res.stdout.strip())
            self.assertEqual(outs[0], outs[1])

            # ...and the parent can decode what the child produced.
            model = codec.get_model()
            with open(path, "rb") as fp:
                data = fp.read()
            child = subprocess.run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, %r); import codec;"
                 "sys.stdout.buffer.write(codec.get_model().encode("
                 "open(%r,'rb').read()))" % (ROOT, path)],
                cwd=ROOT, capture_output=True, check=True)
            self.assertEqual(model.decode(child.stdout, len(data)), data)
        finally:
            os.unlink(path)


class TestTokenBucket(unittest.TestCase):
    def test_pacing(self):
        sys.path.insert(0, ROOT)
        import net

        bucket = net.TokenBucket(0.8e6, burst_bytes=8 * 1024)  # 0.8 Mbps
        t0 = time.monotonic()
        for _ in range(4):
            bucket.consume(8 * 1024)
        elapsed = time.monotonic() - t0
        # 32 KB at 0.8 Mbps ~= 0.33 s, minus one burst window.
        self.assertGreater(elapsed, 0.15)
        self.assertLess(elapsed, 3.0)


import time  # noqa: E402  (used by TestTokenBucket)

if __name__ == "__main__":
    unittest.main()
