"""Deterministic, CPU-only neural lossless codec.

Design (see README.md for the full rationale)
---------------------------------------------
The entropy coder (`constriction`) is a *bit-exact* component: if the encoder and
the decoder disagree about a single probability by one fixed-point step, the whole
chunk is destroyed.  Therefore **no floating point ever enters the probability
computation**.  The probability path is:

    byte context + in-chunk LZ match -> integer hashes -> int8 embedding lookups
      -> int16 logits -> integer exponential LUT -> integer frequencies
      -> float64 frequencies (exact binary fractions)

Every operation above is exact integer arithmetic (or an exact int->float
conversion), so two different CPUs (Alder Lake sender, Skylake receiver) compute
bit-identical probability tables.  `constriction` then quantizes those exact
fractions deterministically.

The predictor is a multi-context embedding bag trained with cross-entropy SGD
(see `train.py`), quantized to int8 at 1/16 nat per unit and shipped in
`weights/neural_ctx.npz`:

    logits = E0 + E1[b(i-1)] + E2[h2(b(i-1),b(i-2))] + E3[h3(b(i-1..i-3))]
             + Liz[1 + follower*8 + len] + Llen[len]      (PAQ-style LZ match)

`Liz`/`Llen` are driven by an in-chunk match tracker (4096-slot offset table over
a 4-byte hash, reset at every chunk boundary).  This is what makes repetitive
logs collapse to a few tenths of a bit per byte while staying perfectly
deterministic and chunk-parallel.

Two interchangeable backends implement the identical integer pipeline:

* `python` -- the reference implementation below (pure numpy/constriction);
* `native` -- the `goodnet_native` Rust extension (pyo3 + the constriction Rust
  crate).  It is bit-identical by construction because both sides quantize with
  the same integer tables and the Rust and Python constriction bindings share a
  coder core (`tests/test_backends.py` proves it).

Select with ``GOODNET_BACKEND=python|native`` (default: native when available).

Chunk independence
------------------
Every chunk is coded with freshly reset model state (including the LZ table), so
chunks can be decoded in parallel in separate processes.
"""

from __future__ import annotations

import hashlib
import os
import struct
from typing import Iterator, Optional, Tuple

import numpy as np
import zstandard as zstd

# constriction 0.5 exposes its submodules as attributes of the compiled extension
# module rather than as importable Python submodules, hence the attribute access.
import constriction

_model = constriction.stream.model
_queue = constriction.stream.queue

Categorical = _model.Categorical
RangeEncoder = _queue.RangeEncoder
RangeDecoder = _queue.RangeDecoder

# --------------------------------------------------------------------------------------
# Wire / chunk format
# --------------------------------------------------------------------------------------
FRAME_MAGIC = b"GNQ1"
# magic, chunk_id, mode, raw_len, payload_len, sha256(raw chunk)
FRAME_HEADER = struct.Struct("<4sIBII32s")
FRAME_HEADER_SIZE = FRAME_HEADER.size  # 49 bytes
MAX_PAYLOAD = 64 << 20

MODE_RAW = 0
MODE_ZSTD = 1
MODE_NEURAL = 2
MODE_NAMES = {MODE_RAW: "raw", MODE_ZSTD: "zstd", MODE_NEURAL: "neural"}

DEFAULT_CHUNK_SIZE = 16 * 1024
ZSTD_LEVEL_FALLBACK = 19          # as required: never expand vs. `zstd -19`
NEURAL_MAX_CHUNK = 256 * 1024     # do not run the slow path on huge inputs


# --------------------------------------------------------------------------------------
# Deterministic integer exponential table
# --------------------------------------------------------------------------------------
LOGIT_UNITS_PER_NAT = 16          # int8 weight unit = 1/16 nat
EXP_LUT_LEN = 4096
# round(exp(-1/16) * 2**20) -- integer constant, no libm involved.
DEFAULT_EXP_STEP_Q20 = 985149
_FREQ_ONE = 1 << 16

_LUT_CACHE: dict = {}


def exp_lut(step_q20: int = DEFAULT_EXP_STEP_Q20) -> Tuple[np.ndarray, np.ndarray]:
    """Return (int freqs, float64 probs) for logit deltas 0..EXP_LUT_LEN-1.

    Built with a pure-integer fixed-point recurrence so the table is identical on
    every platform (no libm `exp`, no float rounding differences).  `step_q20` is
    the temperature knob: ratio = exp(-1/16 / temperature), frozen into the weights
    file as an integer so both sides use exactly the same table.
    """
    cached = _LUT_CACHE.get(step_q20)
    if cached is not None:
        return cached
    freqs = np.empty(EXP_LUT_LEN, dtype=np.int64)
    v = _FREQ_ONE
    for i in range(EXP_LUT_LEN):
        freqs[i] = v if v > 1 else 1
        v = (v * step_q20) >> 20
    probs = freqs.astype(np.float64) / float(_FREQ_ONE)
    _LUT_CACHE[step_q20] = (freqs, probs)
    return freqs, probs


# --------------------------------------------------------------------------------------
# PAQ-style in-chunk LZ match tracker
# --------------------------------------------------------------------------------------
LZ_TABLE_BITS = 12
LZ_TABLE_SIZE = 1 << LZ_TABLE_BITS       # 4096 offset slots
LZ_EMPTY = 0xFFFF                        # uint16 sentinel, as specified
LZ_MIN_LEN = 4                           # 4-byte hash
LZ_MAX_LEN = 7                           # bucket range after verification
LZ_BUCKETS = 8
LZ_ROWS = 1 + 256 * LZ_BUCKETS           # row 0 == "no match" (always zero)

_H2_MUL1 = 0x9E3779B1
_H2_MUL2 = 0x85EBCA6B


def lz_hash(b0: int, b1: int, b2: int, b3: int) -> int:
    """Hash of the last four bytes, folded to `LZ_TABLE_SIZE` slots.

    Kept identical in `codec` (both backends), `train.precompute_lz`, and the Rust
    extension: multiply-xor, then mask.
    """
    return ((b0 * 0xC2B2AE35) ^ (b1 * 0x27D4EB2F)
            ^ (b2 * 0x165667B1) ^ (b3 * 0x9E3779B1)) & (LZ_TABLE_SIZE - 1)


# --------------------------------------------------------------------------------------
# Native backend loading
# --------------------------------------------------------------------------------------
def _load_native():
    try:
        import goodnet_native            # type: ignore
        return goodnet_native
    except Exception:                    # noqa: BLE001 - any import/build problem
        return None


_NATIVE_MOD = None
_NATIVE_PROBED = False


def native_available() -> bool:
    global _NATIVE_MOD, _NATIVE_PROBED
    if not _NATIVE_PROBED:
        _NATIVE_MOD = _load_native()
        _NATIVE_PROBED = True
    return _NATIVE_MOD is not None


def default_backend() -> str:
    env = os.environ.get("GOODNET_BACKEND", "").strip().lower()
    if env == "python":
        return "python"
    if env == "native":
        return "native" if native_available() else "python"
    return "native" if native_available() else "python"


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(_HERE, "weights", "neural_ctx.npz")


class NeuralByteModel:
    """Integer-only multi-context embedding-bag byte predictor + range coder."""

    def __init__(self, weights_path: str = DEFAULT_WEIGHTS, backend: Optional[str] = None):
        with np.load(weights_path) as w:
            self.t0 = np.ascontiguousarray(w["t0"], dtype=np.int16)   # (256,)
            self.t1 = np.ascontiguousarray(w["t1"], dtype=np.int8)    # (256, 256)
            self.t2 = np.ascontiguousarray(w["t2"], dtype=np.int8)    # (n2, 256)
            self.t3 = np.ascontiguousarray(w["t3"], dtype=np.int8)    # (n3, 256)
            self.t_lz = (np.ascontiguousarray(w["t_lz"], dtype=np.int8)
                         if "t_lz" in w else None)                    # (LZ_ROWS, 256)
            self.t_len = (np.ascontiguousarray(w["t_len"], dtype=np.int8)
                          if "t_len" in w else None)                   # (8, 256)
            self.count_lut = np.ascontiguousarray(w["count_lut"], dtype=np.int16)
            self.exp_step_q20 = int(w["exp_step_q20"]) if "exp_step_q20" in w \
                else DEFAULT_EXP_STEP_Q20
            self.count_dtype = np.dtype(w["count_dtype"].item().decode()) \
                if "count_dtype" in w else np.uint8
            self.weights_path = weights_path
        self.n2 = self.t2.shape[0]
        self.n3 = self.t3.shape[0]
        self.n2_mask = self.n2 - 1
        self.n3_mask = self.n3 - 1
        # Powers of two are required for the mask-based hashing.
        assert self.n2 & self.n2_mask == 0 and self.n3 & self.n3_mask == 0
        _, self.prob_lut = exp_lut(self.exp_step_q20)
        self.max_delta = np.int16(EXP_LUT_LEN - 1)
        self.count_max = self.count_lut.shape[0] - 1
        self.count_limit = 8192  # bound per-chunk adaptive state
        assert self.n2 <= self.count_limit

        # Small metadata that survives releasing the numpy tables.
        self.has_lz = self.t_lz is not None
        self.count_lut_max = int(self.count_lut.max())

        self.backend = (backend or default_backend()).lower()
        self._native = None
        if self.backend == "native":
            mod = _load_native()
            if mod is None:
                self.backend = "python"
            else:
                self._native = mod.Model(
                    self.t0.tobytes(), self.t1.tobytes(), self.t2.tobytes(),
                    self.t3.tobytes(),
                    b"" if self.t_lz is None else self.t_lz.tobytes(),
                    b"" if self.t_len is None else self.t_len.tobytes(),
                    self.count_lut.tobytes(), int(self.exp_step_q20),
                    int(self.n2), int(self.n3), str(self.count_dtype),
                    int(self.count_limit),
                )
                # The Rust model owns its own copy of the tables; drop the numpy
                # duplicates so a decoder worker stays lean (~6 MB saved).
                self._release_tables()

    def _release_tables(self) -> None:
        self.t0 = self.t1 = self.t2 = self.t3 = None
        self.t_lz = self.t_len = self.count_lut = None
        self.prob_lut = None

    # -- context hashing (identical on both sides) --------------------------------------
    def _h2(self, b1: int, b2: int) -> int:
        return ((b1 * _H2_MUL1) ^ (b2 * _H2_MUL2)) & self.n2_mask

    def _h3(self, b1: int, b2: int, b3: int) -> int:
        return ((b1 * 0xC2B2AE35) ^ (b2 * 0x27D4EB2F) ^ (b3 * 0x165667B1)) & self.n3_mask

    # -- dispatch ----------------------------------------------------------------------
    def encode(self, data: bytes) -> bytes:
        if self._native is not None:
            return self._native.encode(data)
        return self.encode_python(data)

    def decode(self, payload: bytes, n: int) -> bytes:
        if self._native is not None:
            return self._native.decode(payload, n)
        return self.decode_python(payload, n)

    # -- pure-Python reference backend --------------------------------------------------
    def encode_python(self, data: bytes) -> bytes:
        """Compress one independent chunk (lossless, deterministic)."""
        if self.t1 is None:
            raise RuntimeError("python backend tables were released (native backend active)")
        n = len(data)
        if n == 0:
            return b""
        t1, t2, t3 = self.t1, self.t2, self.t3
        t0, t_lz, t_len = self.t0, self.t_lz, self.t_len
        prob_lut, max_delta = self.prob_lut, self.max_delta
        clut = self.count_lut
        count_max = self.count_max
        counts = np.zeros((self.n2, 256), dtype=np.uint16)
        n2_mask, n3_mask = self.n2_mask, self.n3_mask
        enc = RangeEncoder()
        view = memoryview(data)
        lz_tab = [LZ_EMPTY] * LZ_TABLE_SIZE
        has_lz = t_lz is not None
        b1 = b2 = b3 = 0
        for i in range(n):
            y = view[i]
            h2 = ((b1 * _H2_MUL1) ^ (b2 * _H2_MUL2)) & n2_mask
            h3 = ((b1 * 0xC2B2AE35) ^ (b2 * 0x27D4EB2F) ^ (b3 * 0x165667B1)) & n3_mask
            l = t0 + t1[b1]
            l += t2[h2]
            l += t3[h3]
            if has_lz and i >= LZ_MIN_LEN:
                h = ((view[i - 4] * 0xC2B2AE35) ^ (view[i - 3] * 0x27D4EB2F)
                     ^ (view[i - 2] * 0x165667B1) ^ (view[i - 1] * 0x9E3779B1)) & 4095
                p = lz_tab[h]
                if (p != LZ_EMPTY and view[p - 4] == view[i - 4]
                        and view[p - 3] == view[i - 3]
                        and view[p - 2] == view[i - 2]
                        and view[p - 1] == view[i - 1]):
                    m = LZ_MIN_LEN
                    while (m < LZ_MAX_LEN and p - m - 1 >= 1 and i - m - 1 >= 1
                           and view[p - m - 1] == view[i - m - 1]):
                        m += 1
                    l += t_lz[1 + view[p] * 8 + m]
                    l += t_len[m]
                if i < LZ_EMPTY:
                    lz_tab[h] = i
            row = counts[h2]
            l += clut[row]
            idx = np.subtract(np.int16(l.max()), l)
            np.minimum(idx, max_delta, out=idx)
            enc.encode(y, Categorical(prob_lut[idx], perfect=False))
            if row[y] < count_max:
                row[y] += 1
            b3 = b2
            b2 = b1
            b1 = y
        return enc.get_compressed().tobytes()

    def decode_python(self, payload: bytes, n: int) -> bytes:
        """Decompress `n` symbols from one chunk payload."""
        if self.t1 is None:
            raise RuntimeError("python backend tables were released (native backend active)")
        if n == 0:
            return b""
        comp = np.frombuffer(payload, dtype=np.uint32)
        dec = RangeDecoder(comp)
        t1, t2, t3 = self.t1, self.t2, self.t3
        t0, t_lz, t_len = self.t0, self.t_lz, self.t_len
        prob_lut, max_delta = self.prob_lut, self.max_delta
        clut = self.count_lut
        count_max = self.count_max
        counts = np.zeros((self.n2, 256), dtype=np.uint16)
        n2_mask, n3_mask = self.n2_mask, self.n3_mask
        view = memoryview(bytearray(n))
        lz_tab = [LZ_EMPTY] * LZ_TABLE_SIZE
        has_lz = t_lz is not None
        b1 = b2 = b3 = 0
        for i in range(n):
            h2 = ((b1 * _H2_MUL1) ^ (b2 * _H2_MUL2)) & n2_mask
            h3 = ((b1 * 0xC2B2AE35) ^ (b2 * 0x27D4EB2F) ^ (b3 * 0x165667B1)) & n3_mask
            l = t0 + t1[b1]
            l += t2[h2]
            l += t3[h3]
            if has_lz and i >= LZ_MIN_LEN:
                h = ((view[i - 4] * 0xC2B2AE35) ^ (view[i - 3] * 0x27D4EB2F)
                     ^ (view[i - 2] * 0x165667B1) ^ (view[i - 1] * 0x9E3779B1)) & 4095
                p = lz_tab[h]
                if (p != LZ_EMPTY and view[p - 4] == view[i - 4]
                        and view[p - 3] == view[i - 3]
                        and view[p - 2] == view[i - 2]
                        and view[p - 1] == view[i - 1]):
                    m = LZ_MIN_LEN
                    while (m < LZ_MAX_LEN and p - m - 1 >= 1 and i - m - 1 >= 1
                           and view[p - m - 1] == view[i - m - 1]):
                        m += 1
                    l += t_lz[1 + view[p] * 8 + m]
                    l += t_len[m]
                if i < LZ_EMPTY:
                    lz_tab[h] = i
            row = counts[h2]
            l += clut[row]
            idx = np.subtract(np.int16(l.max()), l)
            np.minimum(idx, max_delta, out=idx)
            y = dec.decode(Categorical(prob_lut[idx], perfect=False))
            view[i] = y
            if row[y] < count_max:
                row[y] += 1
            b3 = b2
            b2 = b1
            b1 = y
        return bytes(view)


# --------------------------------------------------------------------------------------
# Model singleton (per process; used by receiver workers and by the sender)
# --------------------------------------------------------------------------------------
_MODEL: Optional[NeuralByteModel] = None
_MODEL_DISABLED = False


def get_model() -> Optional[NeuralByteModel]:
    global _MODEL, _MODEL_DISABLED
    if _MODEL is None and not _MODEL_DISABLED:
        if not os.path.exists(DEFAULT_WEIGHTS):
            _MODEL_DISABLED = True
            return None
        try:
            _MODEL = NeuralByteModel()
        except Exception:
            _MODEL_DISABLED = True
            return None
    return _MODEL


def neural_available() -> bool:
    return get_model() is not None


_ZC = zstd.ZstdCompressor(level=ZSTD_LEVEL_FALLBACK)
_ZD = zstd.ZstdDecompressor()


def backend_name() -> str:
    model = get_model()
    return "python" if model is None else model.backend


# --------------------------------------------------------------------------------------
# Chunk compression with hybrid fallback
# --------------------------------------------------------------------------------------
def compress_chunk(
    data: bytes,
    allowed_modes: Tuple[int, ...] = (MODE_NEURAL, MODE_ZSTD, MODE_RAW),
    zstd_level: int = ZSTD_LEVEL_FALLBACK,
) -> Tuple[int, bytes]:
    """Compress a chunk with whichever allowed mode yields the fewest bytes.

    Guarantees never to expand by more than the frame header (raw is always a
    candidate), matching the "hybrid bypass" requirement.
    """
    candidates = []
    if MODE_ZSTD in allowed_modes:
        zc = _ZC if zstd_level == ZSTD_LEVEL_FALLBACK else zstd.ZstdCompressor(level=zstd_level)
        candidates.append((MODE_ZSTD, zc.compress(data)))
    if MODE_NEURAL in allowed_modes and len(data) <= NEURAL_MAX_CHUNK:
        model = get_model()
        if model is not None:
            try:
                candidates.append((MODE_NEURAL, model.encode(data)))
            except Exception:
                pass
    candidates.append((MODE_RAW, data))
    mode, payload = min(candidates, key=lambda mp: len(mp[1]))
    return mode, payload


def decompress_chunk(mode: int, payload: bytes, raw_len: int) -> bytes:
    if mode == MODE_RAW:
        out = bytes(payload)
    elif mode == MODE_ZSTD:
        try:
            out = _ZD.decompress(payload, max_output_size=max(raw_len, 1))
        except zstd.ZstdError as exc:
            raise ValueError(f"zstd decompression failed: {exc}") from exc
    elif mode == MODE_NEURAL:
        model = get_model()
        if model is None:
            raise RuntimeError("neural payload received but model weights are unavailable")
        out = model.decode(payload, raw_len)
    else:
        raise ValueError(f"unknown chunk mode {mode}")
    if len(out) != raw_len:
        raise ValueError(f"decoded length mismatch: {len(out)} != {raw_len}")
    return out


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def build_frame(chunk_id: int, mode: int, raw_len: int, payload: bytes,
                digest: Optional[bytes] = None) -> bytes:
    if not 0 <= chunk_id < 1 << 32:
        raise ValueError("chunk_id out of range")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too large")
    hdr = FRAME_HEADER.pack(FRAME_MAGIC, chunk_id, mode, raw_len, len(payload),
                            digest if digest is not None else sha256(payload))
    return hdr + payload


def parse_frame_header(hdr: bytes) -> Tuple[int, int, int, int, bytes]:
    if len(hdr) != FRAME_HEADER_SIZE:
        raise ValueError("short frame header")
    magic, chunk_id, mode, raw_len, payload_len, digest = FRAME_HEADER.unpack(hdr)
    if magic != FRAME_MAGIC:
        raise ValueError(f"bad frame magic {magic!r}")
    if mode not in MODE_NAMES:
        raise ValueError(f"bad mode flag {mode}")
    if payload_len > MAX_PAYLOAD:
        raise ValueError("payload length too large")
    if raw_len > MAX_PAYLOAD:
        raise ValueError("raw length too large")
    return chunk_id, mode, raw_len, payload_len, digest


def frame_chunk(chunk_id: int, data: bytes,
                allowed_modes: Tuple[int, ...] = (MODE_NEURAL, MODE_ZSTD, MODE_RAW),
                zstd_level: int = ZSTD_LEVEL_FALLBACK) -> bytes:
    """Compress + frame a chunk, with the SHA-256 of the *raw* chunk."""
    mode, payload = compress_chunk(data, allowed_modes, zstd_level)
    return build_frame(chunk_id, mode, len(data), payload, sha256(data))


def unframe_chunk(frame: bytes) -> bytes:
    """Parse + verify a complete frame, returning the raw chunk bytes."""
    chunk_id, mode, raw_len, payload_len, digest = parse_frame_header(frame[:FRAME_HEADER_SIZE])
    payload = frame[FRAME_HEADER_SIZE:FRAME_HEADER_SIZE + payload_len]
    if len(payload) != payload_len:
        raise ValueError("truncated frame payload")
    out = decompress_chunk(mode, payload, raw_len)
    if sha256(out) != digest:
        raise ValueError(f"chunk {chunk_id}: SHA-256 mismatch")
    return out


def iter_chunks(fp, chunk_size: int = DEFAULT_CHUNK_SIZE) -> Iterator[bytes]:
    while True:
        buf = fp.read(chunk_size)
        if not buf:
            return
        yield buf
