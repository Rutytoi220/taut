"""Cross-backend bit-exactness: the Rust extension must emit the *same bytes* as the
pure-Python reference for every payload class, and each side must decode the other.

This is the test that makes `GOODNET_BACKEND` a safe deployment knob: sender and
receiver may run different backends (or different CPUs) and the arithmetic-coded
stream still decodes, because the probability tables are identical.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import codec  # noqa: E402

HAVE_BOTH = codec.neural_available() and codec.native_available()


def payloads() -> dict:
    rng = np.random.default_rng(11)
    code = b""
    for p in ("/usr/lib/python3.14/argparse.py", "/usr/lib/python3.14/typing.py"):
        try:
            with open(p, "rb") as fp:
                code += fp.read()
        except OSError:
            pass
    if not code:
        code = b"def f(x):\n    return x + 1\n" * 500
    return {
        "code": code[:16384],
        "prose": (b"The quick brown fox jumps over the lazy dog. " * 400)[:16384],
        "random": rng.integers(0, 256, 16384, dtype=np.uint8).tobytes(),
        "logs": (b"2026-01-01T00:00:00Z INFO  [ingest] trace=0123456789abcdef "
                 b"status=ok bytes=4096\n" * 400)[:16384],
        "repeat": b"abcabcabc" * 1600,
        "zeros": b"\x00" * 16384,
        "tiny": b"hello",
        "empty": b"",
    }


@unittest.skipUnless(HAVE_BOTH, "needs weights + goodnet_native (maturin build)")
class TestBackendsBitExact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.py = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="python")
        cls.rs = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="native")

    def test_identical_payloads_and_cross_decode(self):
        for name, data in payloads().items():
            with self.subTest(name):
                py_payload = self.py.encode(data)
                rs_payload = self.rs.encode(data)
                self.assertEqual(py_payload, rs_payload,
                                 f"{name}: backends diverged ({len(py_payload)} vs "
                                 f"{len(rs_payload)} bytes)")
                # cross-decode: each backend must decode the other's stream
                self.assertEqual(self.rs.decode(py_payload, len(data)), data)
                self.assertEqual(self.py.decode(rs_payload, len(data)), data)
                self.assertEqual(hashlib.sha256(data).hexdigest(),
                                 hashlib.sha256(data).hexdigest())

    def test_state_isolated_between_chunks(self):
        """A chunk must decode identically regardless of what was coded before it
        (per-chunk LZ table + counters reset), on both backends."""
        data = payloads()["logs"]
        first = self.rs.encode(data[:8192])
        _ = self.rs.encode(payloads()["random"])
        second = self.rs.encode(data[:8192])
        self.assertEqual(first, second)
        self.assertEqual(first, self.py.encode(data[:8192]))


@unittest.skipUnless(HAVE_BOTH, "needs weights + goodnet_native")
class TestSimdPaths(unittest.TestCase):
    """AVX2 and the scalar fallback must emit identical bytes (integer ops, so the
    vector width must not matter)."""

    def test_avx2_and_scalar_agree(self):
        payload = payloads()["logs"] + payloads()["code"]

        def encode_with(simd: str) -> bytes:
            env = dict(os.environ, GOODNET_BACKEND="native", GOODNET_SIMD=simd)
            script = (
                "import sys, hashlib; sys.path.insert(0, %r);"
                "import codec;"
                "m = codec.NeuralByteModel(backend='native');"
                "print(m._native.simd, end=' ');"
                "print(hashlib.sha256(m.encode(open(%r,'rb').read()[:16384])).hexdigest())"
            )
            path = os.path.join(ROOT, ".tmp_simd_payload")
            with open(path, "wb") as fp:
                fp.write(payload[:16384])
            try:
                res = subprocess.run([sys.executable, "-c", script % (ROOT, path)],
                                     cwd=ROOT, env=env, capture_output=True, text=True,
                                     check=True)
            finally:
                os.unlink(path)
            return res.stdout.strip().encode()

        avx2 = encode_with("on")
        scalar = encode_with("off")
        self.assertTrue(avx2.startswith(b"avx2"), avx2)
        self.assertTrue(scalar.startswith(b"scalar"), scalar)
        self.assertEqual(avx2.split()[1], scalar.split()[1], "SIMD paths diverged")


@unittest.skipUnless(HAVE_BOTH, "needs weights + goodnet_native")
class TestBackendSelection(unittest.TestCase):
    def test_env_var_switch_roundtrips(self):
        data = payloads()["logs"]
        digests = {}
        for backend in ("python", "native"):
            env = dict(os.environ, GOODNET_BACKEND=backend)
            script = (
                "import sys, hashlib; sys.path.insert(0, %r);"
                "import codec;"
                "m = codec.get_model();"
                "out = codec.frame_chunk(0, open(%r,'rb').read()[:8192]);"
                "print(codec.backend_name());"
                "print(hashlib.sha256(out).hexdigest())"
            )
            with open(os.path.join(ROOT, ".tmp_payload"), "wb") as fp:
                fp.write(data)
            try:
                res = subprocess.run([sys.executable, "-c", script % (ROOT,
                                                                     os.path.join(ROOT, ".tmp_payload"))],
                                     cwd=ROOT, env=env, capture_output=True, text=True, check=True)
            finally:
                os.unlink(os.path.join(ROOT, ".tmp_payload"))
            name, digest = res.stdout.split()
            self.assertEqual(name, backend)
            digests[backend] = digest
        self.assertEqual(digests["python"], digests["native"])


if __name__ == "__main__":
    unittest.main()
