#!/usr/bin/env python3
"""Offline trainer for `weights/neural_ctx.npz`.

Trains the multi-context embedding-bag byte predictor (orders 0/1/2/3 plus a
PAQ-style in-chunk LZ match feature) with Adagrad / cross-entropy, quantizes the
weights to int8 (1/16 nat per unit), tunes the adaptive-mix + temperature knobs on
a held-out split, and writes the weights consumed by `codec.py`.

Training is *not* part of the runtime determinism story: the trained weights are a
frozen artifact.  Determinism only requires that the integer inference in
`codec.py` is exact, which it is (integer arithmetic only).

Usage:
    python train.py --out weights/neural_ctx.npz [--epochs 10] [--limit 12000000]
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import time

import numpy as np

N1 = 256           # order-1 table rows (all byte values)
N2 = 4096          # order-2 hashed buckets
N3 = 16384         # order-3 hashed buckets
N4 = 8192          # order-4 hashed buckets
NW = 8192          # word / identifier prefix buckets
SCALE = 16         # logit units per nat for the int8 weights
COUNT_MAX = 65535  # int16 counters: enough dynamic range to reach ~16 nats
COUNT_DTYPE = "uint16"
ADAGRAD_EPS = 1e-6
EXP_LUT_LEN = 4096

# LZ match feature (must match codec.py exactly)
LZ_TABLE_BITS = 12
LZ_TABLE_SIZE = 1 << LZ_TABLE_BITS
LZ_EMPTY = 0xFFFF
LZ_MIN_LEN = 4
LZ_MAX_LEN = 7
LZ_ROWS = 1 + 256 * 8   # row 0 == "no match" (always zero, never trained)

# word context (FNV-1a over the current [A-Za-z0-9_] token)
FNV_OFFSET = 0x811C9DC5
FNV_PRIME = 0x01000193


# ---------------------------------------------------------------- corpus --------
def _read(path: str, cap: int) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read(cap)
    except OSError:
        return b""


def synth_logs(size: int, seed: int = 7) -> bytes:
    """Deterministic, realistic repetitive service logs (templates + varying ids)."""
    rng = random.Random(seed)
    levels = ["INFO ", "WARN ", "ERROR", "DEBUG", "TRACE"]
    services = ["api-gateway", "auth-svc", "ingest", "compactor", "scheduler", "metrics"]
    msgs = [
        "request completed method=GET path=/v1/objects/%d status=200 duration_ms=%d",
        "request completed method=POST path=/v1/objects status=201 duration_ms=%d",
        "cache hit key=obj:%08x ttl=%d",
        "cache miss key=obj:%08x backend=redis latency_us=%d",
        "flush batch=%d records=%d bytes=%d elapsed_ms=%d",
        "retrying upstream=%s attempt=%d backoff_ms=%d",
        "connection pool exhausted active=%d idle=%d waiting=%d",
        "compaction finished segment=%08x in_bytes=%d out_bytes=%d ratio=%.3f",
        "checkpoint persisted shard=%d offset=%d lag_ms=%d",
        "gc pause_ms=%d heap_mb=%d reclaimed_mb=%d",
    ]
    trace = (
        "Traceback (most recent call last):\n"
        "  File \"/srv/app/worker.py\", line 214, in process_chunk\n"
        "    result = self.engine.decode(payload)\n"
        "  File \"/srv/app/engine.py\", line 88, in decode\n"
        "    return self._dispatch(frame)\n"
        "ValueError: frame header magic mismatch\n"
    )
    out = bytearray()
    ts = 1770000000.0
    while len(out) < size:
        if rng.random() < 0.02:
            out += trace.encode()          # repeated exception blocks
            ts += 0.25
            continue
        ts += rng.uniform(0.001, 0.4)
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ts))
        micro = rng.randint(0, 999999)
        svc = rng.choice(services)
        level = rng.choice(levels)
        msg = rng.choice(msgs)
        nargs = msg.count("%")
        args = []
        for spec in msg.split("%")[1:]:
            kind = spec[0]
            if kind == "d":
                args.append(rng.randint(0, 65535))
            elif kind == "x":
                args.append(rng.randint(0, 0xFFFFFFFF))
            elif kind == "s":
                args.append(rng.choice(["upstream-a", "upstream-b", "upstream-c"]))
            elif kind == ".":
                args.append(rng.random())
            else:
                args.append(0)
        try:
            body = msg % tuple(args)
        except TypeError:
            body = msg
        out += f"{stamp}.{micro:06d}Z {level} [{svc}] trace={rng.getrandbits(64):016x} {body}\n".encode()
    return bytes(out[:size])


def load_corpus(limit: int) -> tuple[bytes, bytes, bytes]:
    """Return (code, prose, logs), each split later into train/validation."""
    code_files = sorted(glob.glob("/usr/lib/python3.14/*.py"))
    code_files += sorted(glob.glob("/usr/lib/python3.14/*/*.py"))
    code = bytearray()
    for f in code_files:
        code += _read(f, 1 << 20)
        if len(code) > limit * 0.36:
            break

    prose = bytearray()
    for root in ("/usr/share/doc", "/usr/share/common-licenses"):
        for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if len(prose) > limit * 0.20:
                break
            if not path.endswith((".txt", ".md", ".rst")):
                continue
            try:
                if os.path.getsize(path) > 400_000:
                    continue
            except OSError:
                continue
            prose += _read(path, 1 << 20)

    logs = synth_logs(int(limit * 0.44))
    return bytes(code), bytes(prose), logs


# ------------------------------------------------------------------ model ------
def make_hashes(a, b, c, n2: int, n3: int):
    h2 = ((a.astype(np.int64) * 0x9E3779B1) ^ (b.astype(np.int64) * 0x85EBCA6B)) & (n2 - 1)
    h3 = ((a.astype(np.int64) * 0xC2B2AE35) ^ (b.astype(np.int64) * 0x27D4EB2F)
          ^ (c.astype(np.int64) * 0x165667B1)) & (n3 - 1)
    return h2.astype(np.int32), h3.astype(np.int32)


def word_buckets(data: bytes, n_word: int = NW) -> np.ndarray:
    """Word/identifier prefix bucket per position (aligned with ``data[3:]``)."""
    out = np.zeros(len(data), np.int32)
    h = FNV_OFFSET
    mask = n_word - 1
    for i, b in enumerate(data):
        out[i] = h & mask
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFF if (
            b == 95 or 48 <= b <= 57 or 65 <= b <= 90 or 97 <= b <= 122
        ) else FNV_OFFSET
    return out[3:]


def order4_buckets(data: bytes, n4: int = N4) -> np.ndarray:
    """Order-4 hashed context per position (aligned with ``data[3:]``).

    Row 0 is the "no context" row used for positions < 4 and is kept at zero.
    """
    raw = np.frombuffer(data, np.uint8)
    b1 = raw[2:-1].astype(np.int64)
    b2 = raw[1:-2].astype(np.int64)
    b3 = raw[0:-3].astype(np.int64)
    b4 = np.zeros(len(b1), np.int64)
    if len(b1) > 1:
        b4[1:] = raw[0:-4][:len(b1) - 1]
    h = ((b1 * 0x9E3779B1) ^ (b2 * 0x85EBCA6B)
         ^ (b3 * 0xC2B2AE35) ^ (b4 * 0x27D4EB2F)) & (n4 - 1)
    h[0] = 0
    return h.astype(np.int32)


def precompute_lz(data: bytes, chunk_size: int = 16384):
    """Per-position LZ match features, exactly as `codec` computes them.

    Returns ``(lz_row, len_bucket)`` int32 arrays aligned with ``data[3:]`` (the
    positions used by the model: byte ``i`` is predicted from bytes ``< i``).
    ``lz_row == 0`` means "no usable match"; otherwise
    ``lz_row == 1 + follower*8 + match_len``.
    """
    raw = np.frombuffer(data, np.uint8)
    n = len(data)
    lz_row = np.zeros(n, np.int32)
    bucket = np.zeros(n, np.int8)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        seg = raw[start:end]
        L = end - start
        if L <= LZ_MIN_LEN:
            continue
        # 4-byte rolling hash for every position i in [4, L)
        h = ((seg[0:L - 4].astype(np.int64) * 0xC2B2AE35)
             ^ (seg[1:L - 3].astype(np.int64) * 0x27D4EB2F)
             ^ (seg[2:L - 2].astype(np.int64) * 0x165667B1)
             ^ (seg[3:L - 1].astype(np.int64) * 0x9E3779B1)) & (LZ_TABLE_SIZE - 1)
        h = h.astype(np.int64)

        last = [LZ_EMPTY] * LZ_TABLE_SIZE
        pos = np.arange(4, L, dtype=np.int64)
        prev = np.empty(len(pos), dtype=np.int64)
        hl = h.tolist()
        for j, i in enumerate(pos.tolist()):
            prev[j] = last[hl[i - 4]]
            last[hl[i - 4]] = i

        valid = prev != LZ_EMPTY
        p = np.where(valid, prev, 0)
        i = pos
        ok = valid.copy()
        for k in range(4):
            ok &= seg[i - 4 + k] == seg[p - 4 + k]
        mlen = np.where(ok, LZ_MIN_LEN, 0).astype(np.int64)
        for k in range(5, LZ_MAX_LEN + 1):
            step = (mlen == k - 1) & (p - k >= 1) & (i - k >= 1)
            step &= seg[np.clip(i - k, 0, L - 1)] == seg[np.clip(p - k, 0, L - 1)]
            mlen = np.where(step, k, mlen)
        follower = seg[np.clip(p, 0, L - 1)].astype(np.int64)
        rows = np.where(ok, 1 + follower * 8 + mlen, 0)
        lz_row[start + i] = rows.astype(np.int32)
        bucket[start + i] = mlen.astype(np.int8)
    return lz_row[3:], bucket[3:]


def _grouped(ids: np.ndarray):
    order = np.argsort(ids, kind="stable")
    uniq, starts = np.unique(ids[order], return_index=True)
    return order, uniq, starts


def adagrad_step(table, acc, ids, grads, lr, eps=ADAGRAD_EPS):
    """table[ids] -= lr * g / sqrt(acc[ids] + eps), accumulating duplicate ids."""
    order, uniq, starts = _grouped(ids)
    g = np.add.reduceat(grads[order], starts, axis=0)
    a = np.add.reduceat((grads[order] ** 2), starts, axis=0)
    acc[uniq] += a
    table[uniq] -= (lr * g / np.sqrt(acc[uniq] + eps)).astype(table.dtype)


def train(data: bytes, lz_row: np.ndarray, lz_len: np.ndarray,
          h4_all: np.ndarray, w_all: np.ndarray,
          epochs: int, batch: int, lr: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    t0 = np.zeros(256, np.float32)
    t1 = (rng.standard_normal((N1, 256)) * 0.05).astype(np.float32)
    t2 = (rng.standard_normal((N2, 256)) * 0.05).astype(np.float32)
    t3 = (rng.standard_normal((N3, 256)) * 0.05).astype(np.float32)
    t4 = (rng.standard_normal((N4, 256)) * 0.05).astype(np.float32)
    tw = (rng.standard_normal((NW, 256)) * 0.05).astype(np.float32)
    t_lz = np.zeros((LZ_ROWS, 256), np.float32)
    t_ln = np.zeros((8, 256), np.float32)
    a0, a1, a2, a3, a4, aw, alz, aln = (np.zeros_like(t) for t in
                                        (t0, t1, t2, t3, t4, tw, t_lz, t_ln))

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
            lzr, lzb = lz_row[sel], lz_len[sel]
            h4 = h4_all[sel]
            w = w_all[sel]
            y = y_all[sel].astype(np.int64)

            logits = (t0[None, :] + t1[a] + t2[h2] + t3[h3]
                      + t4[h4] + tw[w] + t_lz[lzr] + t_ln[lzb])
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            p = e / e.sum(axis=1, keepdims=True)
            loss += float(-np.log(p[rows, y]).sum())

            p[rows, y] -= 1.0
            g = (p / batch).astype(np.float32)
            gb = g.sum(axis=0)
            a0 += gb * gb
            t0 -= (lr * gb / np.sqrt(a0 + ADAGRAD_EPS)).astype(t0.dtype)
            adagrad_step(t1, a1, a, g, lr)
            adagrad_step(t2, a2, h2, g, lr)
            adagrad_step(t3, a3, h3, g, lr)
            adagrad_step(t4, a4, h4, g, lr)
            adagrad_step(tw, aw, w, g, lr)
            adagrad_step(t_lz, alz, lzr, g, lr)
            adagrad_step(t_ln, aln, lzb, g, lr)
            # Row 0 / bucket 0 mean "no match"/"no order-4 context" and must stay
            # exactly zero so that offline features match the runtime (which skips).
            t_lz[0] = 0.0
            t_ln[0] = 0.0
            t4[0] = 0.0

        print(f"epoch {epoch}/{epochs}: train bpc {loss / len(perm):.4f} "
              f"({time.time() - t_start:.0f}s)  lz-sat {int((np.abs(t_lz) > 4.0).mean()*1000)/10:.1f}%",
              flush=True)

    return t0, t1, t2, t3, t4, tw, t_lz, t_ln


# -------------------------------------------------------------- quantization ---
def quantize(t0, t1, t2, t3, t4, tw, t_lz, t_ln):
    """float nats -> integer logit units (1/SCALE nat)."""
    q = lambda t: np.clip(np.rint(t * SCALE), -127, 127).astype(np.int8)
    return (np.clip(np.rint(t0 * SCALE), -4096, 4096).astype(np.int16),
            q(t1), q(t2), q(t3), q(t4), q(tw), q(t_lz), q(t_ln))


def count_lut(mix: float) -> np.ndarray:
    """Adaptive counter contribution: round(SCALE * mix * log2(c+1)) units."""
    c = np.arange(COUNT_MAX + 1, dtype=np.float64)
    return np.rint(SCALE * mix * np.log2(c + 1.0)).astype(np.int16)


def exp_step_q20(temperature: float) -> int:
    """Fixed-point ratio for the integer exponential table (frozen into the npz)."""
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
def bpc_batched(data: bytes, tables, prob: np.ndarray, lz_row=None, lz_len=None,
                h4_all=None, w_all=None) -> float:
    """Static-model bit-rate (no adaptive counters), vectorised over 8192 symbols."""
    t0, t1, t2, t3 = tables[:4]
    t_lz, t_ln = (tables[6], tables[7]) if len(tables) > 7 else (None, None)
    raw = np.frombuffer(data, np.uint8)
    prev1, prev2, prev3 = raw[2:-1], raw[1:-2], raw[0:-3]
    y_all = raw[3:]
    h2_all, h3_all = make_hashes(prev1, prev2, prev3, N2, N3)

    total_bits = 0.0
    step = 8192
    for start in range(0, len(y_all), step):
        sl = slice(start, start + step)
        a = prev1[sl].astype(np.int32)
        y = y_all[sl].astype(np.int64)
        logits = (t0[None, :] + t1[a] + t2[h2_all[sl]] + t3[h3_all[sl]]
                  + tables[4][h4_all[sl]] + tables[5][w_all[sl]])
        if t_lz is not None and lz_row is not None:
            logits = logits + t_lz[lz_row[sl]] + t_ln[lz_len[sl]]
        if np.issubdtype(np.asarray(t1).dtype, np.floating):
            logits = np.rint(logits * SCALE)      # float tables: nats -> LUT units
        # logits are already in integer LUT units (1/SCALE nat); the prob table is
        # indexed by the *integer* distance from the max, exactly as at runtime.
        logits = logits.astype(np.int32)
        delta = logits.max(axis=1, keepdims=True) - logits
        p = prob[np.minimum(delta, len(prob) - 1)]
        p = p / p.sum(axis=1, keepdims=True)
        total_bits += float(-np.log2(p[np.arange(len(y)), y]).sum())
    return total_bits / len(y_all)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights/neural_ctx.npz")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=12_000_000)
    ap.add_argument("--eval-bytes", type=int, default=120_000)
    ap.add_argument("--mix-only", action="store_true",
                    help="skip training; re-tune (mix, temperature) on existing tables")
    args = ap.parse_args()

    code, prose, logs = load_corpus(args.limit)
    cut = lambda b: int(len(b) * 0.88)
    train_bytes = code[:cut(code)] + prose[:cut(prose)] + logs[:cut(logs)]
    val = {
        "code": code[cut(code):cut(code) + args.eval_bytes],
        "prose": prose[cut(prose):cut(prose) + args.eval_bytes],
        "logs": logs[cut(logs):cut(logs) + args.eval_bytes],
    }
    print(f"corpus: code {len(code)/1e6:.1f} MB, prose {len(prose)/1e6:.1f} MB, "
          f"logs {len(logs)/1e6:.1f} MB (train {len(train_bytes)/1e6:.1f} MB)")

    val_feat = {}
    for k, v in val.items():
        lz_row, lz_len = precompute_lz(v)
        val_feat[k] = (lz_row, lz_len, order4_buckets(v), word_buckets(v))
    p1 = prob_lut(1.0)

    if args.mix_only:
        with np.load(args.out) as w:
            qtab = (w["t0"], w["t1"], w["t2"], w["t3"], w["t4"], w["t_word"],
                    w["t_lz"], w["t_len"])
    else:
        print("precomputing context features ...", flush=True)
        t0 = time.time()
        lz_row, lz_len = precompute_lz(train_bytes)
        h4_all = order4_buckets(train_bytes)
        w_all = word_buckets(train_bytes)
        print(f"  {len(lz_row)} positions in {time.time()-t0:.0f}s, "
              f"match rate {(lz_row > 0).mean()*100:.1f}%")
        float_tables = train(train_bytes, lz_row, lz_len, h4_all, w_all,
                             args.epochs, args.batch, args.lr)
        qtab = quantize(*float_tables)
        print("quantization check (bits/byte, static model only):")
        for k, v in val.items():
            f = val_feat[k]
            print(f"  {k:<6} float {bpc_batched(v, float_tables, p1, *f):.3f}  "
                  f"int8 {bpc_batched(v, qtab, p1, *f):.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if not args.mix_only:
        np.savez_compressed(args.out, t0=qtab[0], t1=qtab[1], t2=qtab[2], t3=qtab[3],
                            t4=qtab[4], t_word=qtab[5], t_lz=qtab[6], t_len=qtab[7],
                            count_lut=count_lut(0.0),
                            exp_step_q20=np.int64(exp_step_q20(1.0)),
                            count_dtype=np.bytes_(COUNT_DTYPE))

    import codec
    import zstandard as zstd

    model = codec.NeuralByteModel(args.out, backend="python")
    corpus = {}
    step = 16384
    for name, data in val.items():
        blocks = [data[i * step:(i + 1) * step] for i in range(4)
                  if (i + 1) * step <= len(data)]
        corpus[name] = blocks
    repeat = (b"2026-01-01T00:00:00Z INFO  worker-1 chunk=00042 status=ok\n" * 230)[:16384]
    corpus["repeat"] = [repeat]

    zc = zstd.ZstdCompressor(level=19)

    def measure(chunks) -> float:
        raw = sum(len(c) for c in chunks)
        wire = sum(len(model.encode(c)) for c in chunks)
        return 8.0 * wire / raw

    print("\n(mix, temperature) sweep via the real encoder, bits/byte on 16 KiB chunks:")
    print(f"  {'mix':>5} {'temp':>5} {'code':>7} {'prose':>7} {'logs':>7} {'repeat':>7} "
          f"{'zstd-logs':>9}")
    rows = []
    z_logs = 8.0 * sum(len(zc.compress(c)) for c in corpus["logs"]) / sum(
        len(c) for c in corpus["logs"])
    for temp in (1.0, 1.3, 1.7, 2.2):
        for mix in (0.0, 0.5, 0.75, 1.0, 1.5):
            model.prob_freqs = codec.exp_lut(exp_step_q20(temp))[0]
            model.count_lut = count_lut(mix)
            r = {k: measure(v) for k, v in corpus.items()}
            rows.append((mix, temp, r))
            print(f"  {mix:>5} {temp:>5} {r['code']:>7.3f} {r['prose']:>7.3f} "
                  f"{r['logs']:>7.3f} {r['repeat']:>7.3f} {z_logs:>9.3f}")

    def score(r: dict) -> float:
        # Weighted towards the structured/plain-text cases, with a hard requirement
        # that repetitive data collapses (the LZ feature must actually work).
        penalty = 0.0
        if r["logs"] > 1.5:                      # must beat zstd on structured logs
            penalty += 2.0 * (r["logs"] - 1.5)
        if r["repeat"] > 1.5:                    # pathological repeats go to zstd
            penalty += 2.0 * (r["repeat"] - 1.5)
        return 0.35 * r["code"] + 0.30 * r["prose"] + 0.35 * r["logs"] + penalty

    mix, temp, best = min(rows, key=lambda row: score(row[2]))
    print(f"\nselected mix={mix} temperature={temp}  (code {best['code']:.3f}, "
          f"prose {best['prose']:.3f}, logs {best['logs']:.3f}, "
          f"repeat {best['repeat']:.3f}, zstd-logs {z_logs:.3f})")

    np.savez_compressed(
        args.out, t0=qtab[0], t1=qtab[1], t2=qtab[2], t3=qtab[3],
        t4=qtab[4], t_word=qtab[5], t_lz=qtab[6], t_len=qtab[7],
        count_lut=count_lut(mix), mix=np.float32(mix),
        exp_step_q20=np.int64(exp_step_q20(temp)),
        temperature=np.float32(temp),
        count_dtype=np.bytes_(COUNT_DTYPE),
    )
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
