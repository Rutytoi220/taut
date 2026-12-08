#!/usr/bin/env python3
"""Offline trainer for `weights/neural_ctx.npz`.

Trains the multi-context embedding-bag byte predictor with Adagrad / cross-entropy,
quantizes the weights to int8 (1/16 nat per unit), picks the adaptive-mixing
strength on a held-out split, and writes the weights file consumed by `codec.py`.

Training is *not* part of the runtime determinism story: the trained weights are a
frozen artifact.  Determinism only requires that the integer inference in
`codec.py` is exact, which it is (integer arithmetic only).

Usage:
    python train.py --out weights/neural_ctx.npz [--epochs 10] [--limit 12000000]
"""

from __future__ import annotations

import argparse
import glob
import os
import time

import numpy as np

N1 = 256           # order-1 table rows (all byte values)
N2 = 4096          # order-2 hashed buckets
N3 = 16384         # order-3 hashed buckets
SCALE = 16         # logit units per nat for the int8 weights
COUNT_MAX = 65535  # int16 counters: enough dynamic range to reach ~16 nats of confidence
COUNT_DTYPE = "uint16"
ADAGRAD_EPS = 1e-6
EXP_LUT_LEN = 4096


# ---------------------------------------------------------------- corpus --------
def _read(path: str, cap: int) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read(cap)
    except OSError:
        return b""


def load_corpus(limit: int) -> tuple[bytes, bytes]:
    """Return (code, prose), each source disjoint from the validation slices."""
    code_files = sorted(glob.glob("/usr/lib/python3.14/*.py"))
    code_files += sorted(glob.glob("/usr/lib/python3.14/*/*.py"))
    code = bytearray()
    for f in code_files:
        code += _read(f, 1 << 20)
        if len(code) > limit * 0.72:
            break

    prose = bytearray()
    for root in ("/usr/share/doc", "/usr/share/common-licenses"):
        for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if len(prose) > limit * 0.28:
                break
            if not path.endswith((".txt", ".md", ".rst")):
                continue
            try:
                if os.path.getsize(path) > 400_000:
                    continue
            except OSError:
                continue
            prose += _read(path, 1 << 20)

    return bytes(code), bytes(prose)


# ------------------------------------------------------------------ model ------
def make_hashes(a, b, c, n2: int, n3: int):
    h2 = ((a.astype(np.int64) * 0x9E3779B1) ^ (b.astype(np.int64) * 0x85EBCA6B)) & (n2 - 1)
    h3 = ((a.astype(np.int64) * 0xC2B2AE35) ^ (b.astype(np.int64) * 0x27D4EB2F)
          ^ (c.astype(np.int64) * 0x165667B1)) & (n3 - 1)
    return h2.astype(np.int32), h3.astype(np.int32)


def _grouped(ids: np.ndarray):
    order = np.argsort(ids, kind="stable")
    uniq, starts = np.unique(ids[order], return_index=True)
    return order, uniq, starts


def adagrad_step(table, acc, ids, grads, lr, eps=ADAGRAD_EPS):
    """table[ids] -= lr * g / sqrt(acc[ids] + eps), accumulating duplicate ids."""
    order, uniq, starts = _grouped(ids)
    g = np.add.reduceat(grads[order], starts, axis=0)
    a = np.add.reduceat((grads[order] ** 2), starts, axis=0)
    if acc.ndim == 1:
        acc[uniq] += a
        table[uniq] -= (lr * g / np.sqrt(acc[uniq] + eps)).astype(table.dtype)
    else:
        acc[uniq] += a
        table[uniq] -= (lr * g / np.sqrt(acc[uniq] + eps)).astype(table.dtype)


def train(data: bytes, epochs: int, batch: int, lr: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    t0 = np.zeros(256, np.float32)
    t1 = (rng.standard_normal((N1, 256)) * 0.05).astype(np.float32)
    t2 = (rng.standard_normal((N2, 256)) * 0.05).astype(np.float32)
    t3 = (rng.standard_normal((N3, 256)) * 0.05).astype(np.float32)
    a0, a1, a2, a3 = (np.zeros_like(t) for t in (t0, t1, t2, t3))

    raw = np.frombuffer(data, np.uint8)
    prev1, prev2, prev3 = raw[2:-1], raw[1:-2], raw[0:-3]
    y_all = raw[3:]
    h2_all, h3_all = make_hashes(prev1, prev2, prev3, N2, N3)
    n = len(y_all)
    rows = np.arange(batch)

    for epoch in range(1, epochs + 1):
        t_start = time.time()
        perm = rng.permutation(n // batch * batch)
        loss = 0.0
        for start in range(0, len(perm) - batch + 1, batch):
            sel = perm[start:start + batch]
            a = prev1[sel].astype(np.int32)
            h2, h3 = h2_all[sel], h3_all[sel]
            y = y_all[sel].astype(np.int64)

            logits = t0[None, :] + t1[a] + t2[h2] + t3[h3]
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            p = e / e.sum(axis=1, keepdims=True)
            loss += float(-np.log(p[rows, y]).sum())

            p[rows, y] -= 1.0
            g = p / batch
            gb = g.sum(axis=0)
            a0 += gb * gb
            t0 -= (lr * gb / np.sqrt(a0 + ADAGRAD_EPS)).astype(t0.dtype)
            adagrad_step(t1, a1, a, g, lr)
            adagrad_step(t2, a2, h2, g, lr)
            adagrad_step(t3, a3, h3, g, lr)

        print(f"epoch {epoch}/{epochs}: train bpc {loss / len(perm):.4f} "
              f"({time.time() - t_start:.0f}s)", flush=True)

    return t0, t1, t2, t3


# -------------------------------------------------------------- quantization ---
def quantize(t0, t1, t2, t3):
    """float nats -> integer logit units (1/SCALE nat)."""
    q = lambda t: np.clip(np.rint(t * SCALE), -127, 127).astype(np.int8)
    return (np.clip(np.rint(t0 * SCALE), -4096, 4096).astype(np.int16),
            q(t1), q(t2), q(t3))


def count_lut(mix: float) -> np.ndarray:
    """Adaptive counter contribution: round(SCALE * mix * log2(c+1)) units."""
    c = np.arange(COUNT_MAX + 1, dtype=np.float64)
    return np.rint(SCALE * mix * np.log2(c + 1.0)).astype(np.int16)


def exp_step_q20(temperature: float) -> int:
    """Fixed-point ratio for the integer exponential table (frozen into the npz)."""
    import math
    return int(round(math.exp(-1.0 / (SCALE * temperature)) * (1 << 20)))


def prob_lut(temperature: float, length: int = EXP_LUT_LEN) -> np.ndarray:
    """Mirror of `codec.exp_lut` (integer recurrence), used for offline evaluation."""
    step = exp_step_q20(temperature)
    freqs = np.empty(length, dtype=np.int64)
    v = 1 << 16
    for i in range(length):
        freqs[i] = max(v, 1)
        v = (v * step) >> 20
    return freqs.astype(np.float64) / float(1 << 16)


# --------------------------------------------------------------- evaluation ----
def bpc_batched(data: bytes, tables, lut: np.ndarray, adaptive: bool,
                prob: np.ndarray | None = None) -> float:
    """Bit-rate of the static model, vectorised over 8192-symbol batches.

    Only valid with ``adaptive=False``: the counter model is inherently sequential
    inside a chunk, so tuning uses the real encoder instead (see `main`).
    """
    assert not adaptive, "use the real encoder for adaptive bit-rate measurement"
    t0, t1, t2, t3 = tables
    raw = np.frombuffer(data, np.uint8)
    prev1, prev2, prev3 = raw[2:-1], raw[1:-2], raw[0:-3]
    y_all = raw[3:]
    h2_all, h3_all = make_hashes(prev1, prev2, prev3, N2, N3)

    scale = SCALE if np.issubdtype(np.asarray(t1).dtype, np.integer) else 1.0
    total_bits = 0.0
    counts: dict[int, np.ndarray] = {}
    step = 8192
    for start in range(0, len(y_all), step):
        sl = slice(start, start + step)
        a = prev1[sl].astype(np.int32)
        h2, h3 = h2_all[sl], h3_all[sl]
        y = y_all[sl].astype(np.int64)
        logits = (t0[None, :] + t1[a] + t2[h2] + t3[h3]).astype(np.float32)
        if adaptive:
            for j, key in enumerate(h2.tolist()):
                arr = counts.get(key)
                if arr is None:
                    counts[key] = np.zeros(256, np.int32)
                else:
                    logits[j] += lut[arr]
        if prob is not None:
            # exact integer-path probability table (same LUT the codec uses)
            delta = logits.max(axis=1, keepdims=True) - logits
            idx = np.minimum(delta.astype(np.int64), len(prob) - 1)
            p = prob[idx]
        else:
            logits = logits / scale
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits.astype(np.float64))
            p = e / e.sum(axis=1, keepdims=True)
        p = p / p.sum(axis=1, keepdims=True)
        total_bits += float(-np.log2(p[np.arange(len(y)), y]).sum())
        if adaptive:
            for j, key in enumerate(h2.tolist()):
                arr = counts[key]
                v = y[j]
                if arr[v] < COUNT_MAX:
                    arr[v] += 1
    return total_bits / len(y_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights/neural_ctx.npz")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=10_000_000)
    ap.add_argument("--eval-bytes", type=int, default=150_000)
    ap.add_argument("--mix-only", action="store_true",
                    help="skip training; re-tune (mix, temperature) on existing tables")
    args = ap.parse_args()

    code, prose = load_corpus(args.limit)
    cut_c, cut_p = int(len(code) * 0.88), int(len(prose) * 0.88)
    train_bytes = code[:cut_c] + prose[:cut_p]
    val_code = code[cut_c:cut_c + args.eval_bytes]
    val_prose = prose[cut_p:cut_p + args.eval_bytes]
    print(f"corpus: code {len(code)/1e6:.1f} MB, prose {len(prose)/1e6:.1f} MB  "
          f"(train {len(train_bytes)/1e6:.1f} MB, val {len(val_code)} + {len(val_prose)} B)")

    if args.mix_only:
        with np.load(args.out) as w:
            qtab = (w["t0"], w["t1"], w["t2"], w["t3"])
    else:
        float_tables = train(train_bytes, args.epochs, args.batch, args.lr)
        qtab = quantize(*float_tables)
        p1 = prob_lut(1.0)
        print("\nquantization check (bits/byte, static model only):")
        print(f"  float  code {bpc_batched(val_code, float_tables, count_lut(0), False):.3f}  "
              f"prose {bpc_batched(val_prose, float_tables, count_lut(0), False):.3f}")
    p1 = prob_lut(1.0)
    print(f"  int8   code {bpc_batched(val_code, qtab, count_lut(0), False, p1):.3f}  "
          f"prose {bpc_batched(val_prose, qtab, count_lut(0), False, p1):.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if not args.mix_only:
        # Write the tables first so we can instantiate the real codec model for tuning.
        np.savez_compressed(args.out, t0=qtab[0], t1=qtab[1], t2=qtab[2], t3=qtab[3],
                            count_lut=count_lut(0.0), exp_step_q20=np.int64(exp_step_q20(1.0)),
                            count_dtype=np.bytes_(COUNT_DTYPE))

    import codec
    import zstandard as zstd

    model = codec.NeuralByteModel(args.out)

    # 16 KiB blocks, exactly like the wire format: adaptive state resets per chunk.
    def blocks(data: bytes, n: int = 4) -> list[bytes]:
        step = 16384
        return [data[i * step:(i + 1) * step] for i in range(n) if (i + 1) * step <= len(data)]

    repeat = (b"2026-01-01T00:00:00Z INFO  worker-1 chunk=00042 status=ok\n" * 230)[:16384]
    corpus = {
        "code": blocks(val_code),
        "prose": blocks(val_prose),
        "zeros": [b"\x00" * 16384],
        "repeat": [repeat],
    }

    def measure(chunks) -> float:
        raw = sum(len(c) for c in chunks)
        wire = sum(len(model.encode(c)) for c in chunks)
        return 8.0 * wire / raw

    zc = zstd.ZstdCompressor(level=19)

    print("\n(mix, temperature) sweep via the real encoder, bits/byte on 16 KiB chunks:")
    print(f"  {'mix':>5} {'temp':>5} {'code':>7} {'prose':>7} {'zeros':>7} {'repeat':>7} "
          f"{'zstd':>7}")
    rows = []
    for temp in (1.0, 1.3, 1.7, 2.2):
        for mix in (0.0, 0.5, 0.75, 1.0, 1.5):
            model.prob_lut = prob_lut(temp)
            model.count_lut = count_lut(mix)
            r = {k: measure(v) for k, v in corpus.items()}
            rows.append((mix, temp, r))
            z = 8.0 * sum(len(zc.compress(c)) for c in corpus["code"]) / sum(
                len(c) for c in corpus["code"])
            print(f"  {mix:>5} {temp:>5} {r['code']:>7.3f} {r['prose']:>7.3f} "
                  f"{r['zeros']:>7.3f} {r['repeat']:>7.3f} {z:>7.3f}")

    # The neural path is only ever used on chunks where it beats zstd, so text is
    # the objective; we merely require that the in-chunk adaptive model is not
    # degenerate on deterministic payloads (otherwise it is mis-wired).
    def score(r: dict) -> float:
        # Text bit-rate is the objective (the hybrid only ever picks the neural path
        # when it beats zstd).  The penalty just rules out settings whose in-chunk
        # adaptive model is so weak that deterministic data would blow up.
        penalty = 0.0
        if r["zeros"] > 6.0:
            penalty += 0.5 * (r["zeros"] - 6.0)
        if r["repeat"] > 2.5:
            penalty += 0.5 * (r["repeat"] - 2.5)
        return 0.5 * (r["code"] + r["prose"]) + penalty

    mix, temp, best = min(rows, key=lambda row: score(row[2]))
    print(f"\nselected mix={mix} temperature={temp}  (code {best['code']:.3f}, "
          f"prose {best['prose']:.3f}, zeros {best['zeros']:.3f}, repeat {best['repeat']:.3f})")

    np.savez_compressed(
        args.out, t0=qtab[0], t1=qtab[1], t2=qtab[2], t3=qtab[3],
        count_lut=count_lut(mix), mix=np.float32(mix),
        exp_step_q20=np.int64(exp_step_q20(temp)),
        temperature=np.float32(temp),
        count_dtype=np.bytes_(COUNT_DTYPE),
    )
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
