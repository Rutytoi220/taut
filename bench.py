#!/usr/bin/env python3
"""Local benchmark: raw vs zstd -19 vs neural arithmetic coding.

Measures real CPU encode/decode throughput on this machine (single core, as the
receiver workers are), then projects wall-clock transfer time at a given wire rate
with 4 receiver workers.  `--receiver-slowdown` rescales the measured throughput to
the target receiver (default 2.0 = Alder Lake P-core -> Skylake i5-6198DU class).

Usage:
    python bench.py                       # synthetic text/code/log payload
    python bench.py --file src.sql --chunk-size 16384 --workers 4
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import time

import zstandard as zstd

import codec


# ------------------------------------------------------------------- payloads ---
def synthetic_payload(size: int) -> bytes:
    """Deterministic mix of prose-like text, code-like text and log lines."""
    rng = random.Random(1234)
    words = ("the of and to in a is that for it as was with be by on not he i this "
             "are or his from at which but have an they you were her she there one all "
             "we can if will would who so no when make time its about new into out see "
             "code data stream chunk model byte tensor encode decode server client").split()
    levels = ("INFO", "WARN", "ERROR", "DEBUG", "TRACE")

    def prose() -> str:
        out = []
        for _ in range(rng.randint(6, 14)):
            out.append(rng.choice(words).capitalize() if not out else rng.choice(words))
        return " ".join(out) + ".\n"

    def logline(ts: float) -> str:
        return (f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(ts))}.{rng.randint(0, 999999):06d}Z "
                f"{rng.choice(levels):5s} [worker-{rng.randint(1, 8)}] "
                f"chunk={rng.randint(0, 65535):05d} bytes={rng.randint(512, 65535):5d} "
                f"ratio={rng.uniform(1.5, 4.5):.2f} {prose().strip()}\n")

    def codepart() -> str:
        return ("def handler(state, chunk_id):\n"
                "    if state is None:\n"
                "        return None\n"
                f"    return state.get({rng.randint(0, 4096)!r}, {rng.random():.6f})\n\n")

    buf = bytearray()
    ts = 1700000000.0
    while len(buf) < size:
        r = rng.random()
        if r < 0.45:
            buf += logline(ts).encode()
            ts += rng.uniform(0.01, 2.0)
        elif r < 0.75:
            buf += prose().encode()
        else:
            buf += codepart().encode()
    return bytes(buf[:size])


def load_payload(args) -> tuple[bytes, str]:
    if args.file:
        with open(args.file, "rb") as fp:
            return fp.read(), os.path.basename(args.file)
    # Prefer real local text when available so results are representative.
    files = sorted(glob.glob("/usr/lib/python3.14/*.py"))[:6]
    if files and not args.synthetic:
        data = bytearray()
        for f in files:
            try:
                data += open(f, "rb").read()
            except OSError:
                pass
            if len(data) >= args.size:
                break
        if len(data) >= args.size // 2:
            return bytes(data[:args.size]), "python-stdlib"
    return synthetic_payload(args.size), "synthetic"


# --------------------------------------------------------------------- timing ---
def chunks_of(data: bytes, chunk_size: int):
    for i in range(0, len(data), chunk_size):
        yield data[i:i + chunk_size]


def bench_codec(name: str, data: bytes, chunk_size: int, compress, decompress) -> dict:
    chunks = list(chunks_of(data, chunk_size))
    # warm up
    compress(chunks[0])

    t0 = time.perf_counter()
    payloads = [compress(c) for c in chunks]
    enc_s = time.perf_counter() - t0

    wire = sum(len(p) for p in payloads)
    t0 = time.perf_counter()
    out = [decompress(p, len(c)) for p, c in zip(payloads, chunks)]
    dec_s = time.perf_counter() - t0

    ok = all(a == b for a, b in zip(out, chunks))
    raw = len(data)
    return {
        "name": name, "raw_bytes": raw, "wire_bytes": wire,
        "ratio": raw / wire if wire else 1.0,
        "enc_mbps": raw / enc_s / 1e6 if enc_s else 0.0,
        "dec_mbps": raw / dec_s / 1e6 if dec_s else 0.0,
        "enc_s": enc_s, "dec_s": dec_s, "chunks": len(chunks),
        "ms_per_chunk": 1000 * enc_s / len(chunks),
        "ok": ok,
    }


def project(row: dict, wire_rate_mbps: float, dec_workers: int,
            enc_workers: int, slowdown: float) -> dict:
    net_s = row["wire_bytes"] * 8 / (wire_rate_mbps * 1e6)
    rx_s = row["dec_s"] * slowdown / dec_workers
    tx_s = row["enc_s"] / enc_workers
    return {
        "net_s": net_s, "rx_s": rx_s, "tx_s": tx_s,
        "wall_s": max(net_s, rx_s, tx_s),
        "bound": "network" if max(net_s, rx_s, tx_s) == net_s else (
            "receiver CPU" if rx_s >= tx_s else "sender CPU"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=None)
    ap.add_argument("--size", type=int, default=1 << 20)
    ap.add_argument("--chunk-size", type=int, default=codec.DEFAULT_CHUNK_SIZE)
    ap.add_argument("--workers", type=int, default=4, help="receiver decode workers")
    ap.add_argument("--encode-workers", type=int, default=4)
    ap.add_argument("--rate-mbps", type=float, default=10.0)
    ap.add_argument("--receiver-slowdown", type=float, default=2.0,
                    help="multiply measured decode time to model the target receiver")
    ap.add_argument("--synthetic", action="store_true", help="force synthetic payload")
    args = ap.parse_args()

    data, label = load_payload(args)
    print(f"payload: {label}  {len(data)} bytes  chunk={args.chunk_size}  "
          f"rate={args.rate_mbps} Mbps  dev_cpu={os.cpu_count()}x  "
          f"rx_slowdown={args.receiver_slowdown}\n")

    zc = zstd.ZstdCompressor(level=19)
    zd = zstd.ZstdDecompressor()

    rows = []
    rows.append(bench_codec("raw", data, args.chunk_size,
                            lambda c: c, lambda p, n: p))
    rows.append(bench_codec("zstd -19", data, args.chunk_size,
                            zc.compress, lambda p, n: zd.decompress(p, max_output_size=n)))

    if not codec.neural_available():
        print("neural weights missing; run `python train.py` first\n")
    else:
        model = codec.get_model()
        rows.append(bench_codec("neural (arith)", data, args.chunk_size,
                                model.encode, model.decode))
        rows.extend(bench_auto(data, args.chunk_size))

    hdr = (f"{'codec':<15} {'wire':>9} {'ratio':>7} {'enc MB/s':>9} {'dec MB/s':>9} "
           f"{'wire@rate':>10} {'rx cpu':>8} {'wall':>8}  bound")
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        pr = project(row, args.rate_mbps, args.workers, args.encode_workers,
                     args.receiver_slowdown)
        print(f"{row['name']:<15} {row['wire_bytes']:>9} {row['ratio']:>7.2f}x "
              f"{row['enc_mbps']:>9.2f} {row['dec_mbps']:>9.2f} "
              f"{pr['net_s']:>9.2f}s {pr['rx_s']:>7.2f}s {pr['wall_s']:>7.2f}s  "
              f"{pr['bound']}{'' if row['ok'] else '  (ROUNDTRIP FAILED)'}")

    print(f"\nper-chunk encode latency (hybrid): ~{rows[-1]['ms_per_chunk']:.1f} ms"
          if codec.neural_available() else "")
    if codec.neural_available():
        mix = rows[-1].get("mix", {})
        total = sum(mix.values()) or 1
        print("hybrid chunk mix by wire bytes: " +
              "  ".join(f"{k}={v} B ({100 * v / total:.0f}%)" for k, v in mix.items()))
    pr = project(rows[-1], args.rate_mbps, args.workers, args.encode_workers,
                 args.receiver_slowdown)
    print(f"total chunks: {rows[0]['chunks']}   "
          f"estimated goodput at {args.rate_mbps} Mbps: "
          f"{len(data) * 8 / 1e6 / pr['wall_s']:.2f} Mbps")


def bench_auto(data: bytes, chunk_size: int) -> list:
    chunks = list(chunks_of(data, chunk_size))
    codec.compress_chunk(chunks[0])
    t0 = time.perf_counter()
    pairs = [codec.compress_chunk(c) for c in chunks]
    enc_s = time.perf_counter() - t0
    wire = sum(len(p) for _, p in pairs)
    t0 = time.perf_counter()
    out = [codec.decompress_chunk(m, p, len(c)) for (m, p), c in zip(pairs, chunks)]
    dec_s = time.perf_counter() - t0
    ok = all(a == b for a, b in zip(out, chunks))
    mix = {codec.MODE_NAMES[m]: 0 for m in codec.MODE_NAMES}
    for m, p in pairs:
        mix[codec.MODE_NAMES[m]] += len(p)
    return [{
        "name": "hybrid auto", "raw_bytes": len(data), "wire_bytes": wire,
        "ratio": len(data) / wire if wire else 1.0,
        "enc_mbps": len(data) / enc_s / 1e6 if enc_s else 0.0,
        "dec_mbps": len(data) / dec_s / 1e6 if dec_s else 0.0,
        "enc_s": enc_s, "dec_s": dec_s, "chunks": len(chunks),
        "ms_per_chunk": 1000 * enc_s / len(chunks), "ok": ok,
        "mix": mix,
    }]


if __name__ == "__main__":
    main()
