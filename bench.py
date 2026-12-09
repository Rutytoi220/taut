#!/usr/bin/env python3
"""Local benchmark: raw vs zstd -19 vs neural vs hybrid, plus backend comparison.

Measures real CPU encode/decode throughput (one core, as each receiver worker is),
projects wall-clock time at a given wire rate with N receiver workers, and -- when
the Rust backend is installed -- verifies that both backends emit byte-identical
payloads while reporting their speed difference.

Usage:
    python bench.py                              # synthetic log mix
    python bench.py --payload logs --size 1000000
    python bench.py --file sample_code.txt
    python bench.py --payload prose --file /path/to/text
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

import zstandard as zstd

import codec
import train


# ------------------------------------------------------------------- payloads ---
def read_local(paths, size: int) -> bytes:
    buf = bytearray()
    for p in paths:
        try:
            buf += open(p, "rb").read()
        except OSError:
            continue
        if len(buf) >= size:
            break
    return bytes(buf[:size])


def build_payload(kind: str, size: int) -> tuple[bytes, str]:
    if kind == "code":
        files = sorted(glob.glob("/usr/lib/python3.14/*.py"))[:40]
        data = read_local(files, size)
    elif kind == "prose":
        files = []
        for root in ("/usr/share/doc", "/usr/share/common-licenses"):
            files += sorted(glob.glob(os.path.join(root, "**", "*.txt"), recursive=True))
        files = [f for f in files if os.path.getsize(f) < 400_000][:80]
        data = read_local(files, size)
    elif kind == "logs":
        data = train.synth_logs(size)
    elif kind == "repeat":
        line = b"2026-01-01T00:00:00.000000Z INFO  [ingest] trace=0123456789abcdef status=ok\n"
        data = line * (size // len(line) + 1)
    else:  # mixed text/code/log
        third = size // 3
        data = (read_local(sorted(glob.glob("/usr/lib/python3.14/*.py")), third)
                + train.synth_logs(third)
                + read_local(sorted(glob.glob("/usr/share/doc/**/*.txt", recursive=True)), third))
    return data[:size], kind


# --------------------------------------------------------------------- timing ---
def chunks_of(data: bytes, chunk_size: int):
    for i in range(0, len(data), chunk_size):
        yield data[i:i + chunk_size]


def bench_codec(name: str, data: bytes, chunk_size: int, compress, decompress) -> dict:
    chunks = list(chunks_of(data, chunk_size))
    compress(chunks[0])                       # warm-up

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
        "ns_per_byte": 1e9 * enc_s / raw if raw else 0.0,
        "ok": ok,
    }


def bench_hybrid(data: bytes, chunk_size: int) -> dict:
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
    return {
        "name": "hybrid auto", "raw_bytes": len(data), "wire_bytes": wire,
        "ratio": len(data) / wire if wire else 1.0,
        "enc_mbps": len(data) / enc_s / 1e6 if enc_s else 0.0,
        "dec_mbps": len(data) / dec_s / 1e6 if dec_s else 0.0,
        "enc_s": enc_s, "dec_s": dec_s, "chunks": len(chunks),
        "ms_per_chunk": 1000 * enc_s / len(chunks), "ok": ok, "mix": mix,
        "ns_per_byte": 1e9 * enc_s / len(data) if data else 0.0,
    }


def project(row: dict, rate_mbps: float, dec_workers: int, enc_workers: int,
            slowdown: float) -> dict:
    net_s = row["wire_bytes"] * 8 / (rate_mbps * 1e6)
    rx_s = row["dec_s"] * slowdown / dec_workers
    tx_s = row["enc_s"] / enc_workers
    wall = max(net_s, rx_s, tx_s)
    return {"net_s": net_s, "rx_s": rx_s, "tx_s": tx_s, "wall_s": wall,
            "bound": "network" if wall == net_s else ("receiver CPU" if rx_s >= tx_s else "sender CPU")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--payload", choices=("mixed", "code", "prose", "logs", "repeat"),
                    default="logs")
    ap.add_argument("--file", default=None)
    ap.add_argument("--size", type=int, default=1 << 20)
    ap.add_argument("--chunk-size", type=int, default=codec.DEFAULT_CHUNK_SIZE)
    ap.add_argument("--workers", type=int, default=4, help="receiver decode workers")
    ap.add_argument("--encode-workers", type=int, default=4)
    ap.add_argument("--rate-mbps", type=float, default=10.0)
    ap.add_argument("--receiver-slowdown", type=float, default=2.0,
                    help="multiply measured decode time to model the target receiver")
    args = ap.parse_args()

    if args.file:
        with open(args.file, "rb") as fp:
            data = fp.read()
        label = os.path.basename(args.file)
    else:
        data, label = build_payload(args.payload, args.size)
    print(f"payload: {label}  {len(data)} bytes  chunk={args.chunk_size}  "
          f"rate={args.rate_mbps} Mbps  rx_slowdown={args.receiver_slowdown}  "
          f"backend={codec.default_backend()}\n")

    zc = zstd.ZstdCompressor(level=19)
    zd = zstd.ZstdDecompressor()

    rows = [bench_codec("raw", data, args.chunk_size, lambda c: c, lambda p, n: p),
            bench_codec("zstd -19", data, args.chunk_size, zc.compress,
                        lambda p, n: zd.decompress(p, max_output_size=n))]

    if codec.neural_available():
        model = codec.get_model()
        rows.append(bench_codec(f"neural ({model.backend})", data, args.chunk_size,
                                model.encode, model.decode))
        rows.append(bench_hybrid(data, args.chunk_size))
    else:
        print("neural weights missing; run `python train.py` first\n")

    hdr = (f"{'codec':<17} {'wire':>9} {'ratio':>7} {'enc MB/s':>9} {'enc ns/B':>8} "
           f"{'dec MB/s':>9} {'wire@rate':>10} {'rx cpu':>8} {'wall':>8}  bound")
    print(hdr)
    print("-" * len(hdr))
    for row in rows:
        pr = project(row, args.rate_mbps, args.workers, args.encode_workers,
                     args.receiver_slowdown)
        print(f"{row['name']:<17} {row['wire_bytes']:>9} {row['ratio']:>7.2f}x "
              f"{row['enc_mbps']:>9.2f} {row['ns_per_byte']:>8.0f} {row['dec_mbps']:>9.2f} "
              f"{pr['net_s']:>9.2f}s {pr['rx_s']:>7.2f}s {pr['wall_s']:>7.2f}s  "
              f"{pr['bound']}{'' if row['ok'] else '  (ROUNDTRIP FAILED)'}")

    if codec.neural_available() and len(rows) > 3:
        mix = rows[-1].get("mix", {})
        total = sum(mix.values()) or 1
        print("\nhybrid chunk mix by wire bytes: " +
              "  ".join(f"{k}={v} B ({100 * v / total:.0f}%)" for k, v in mix.items()))
        pr = project(rows[-1], args.rate_mbps, args.workers, args.encode_workers,
                     args.receiver_slowdown)
        print(f"estimated goodput at {args.rate_mbps} Mbps: "
              f"{len(data) * 8 / 1e6 / pr['wall_s']:.2f} Mbps")

        # Single-core vs 4-worker throughput for the neural path.
        neural = next(r for r in rows if r["name"].startswith("neural"))
        print(f"neural 1 core : {neural['enc_mbps']:.2f} MB/s encode  "
              f"{neural['dec_mbps']:.2f} MB/s decode  "
              f"({neural['ns_per_byte']:.0f} ns/byte)")
        print(f"neural 4 worker (ideal): {4 * neural['enc_mbps']:.2f} MB/s encode  "
              f"{4 * neural['dec_mbps']:.2f} MB/s decode "
              f"= {4 * neural['dec_mbps'] * 8:.0f} Mbps")

    # ------------------------------------------------------------------ backends --
    if codec.native_available() and codec.neural_available():
        print("\nbackend comparison (same chunk, same weights):")
        py = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="python")
        rs = codec.NeuralByteModel(codec.DEFAULT_WEIGHTS, backend="native")
        sample = list(chunks_of(data, args.chunk_size))[:8]
        t0 = time.perf_counter()
        a = [py.encode(c) for c in sample]
        py_enc = sum(len(c) for c in sample) / (time.perf_counter() - t0) / 1e6
        t0 = time.perf_counter()
        b = [rs.encode(c) for c in sample]
        rs_enc = sum(len(c) for c in sample) / (time.perf_counter() - t0) / 1e6
        t0 = time.perf_counter()
        for p, c in zip(a, sample):
            py.decode(p, len(c))
        py_dec = sum(len(c) for c in sample) / (time.perf_counter() - t0) / 1e6
        t0 = time.perf_counter()
        for p, c in zip(b, sample):
            rs.decode(p, len(c))
        rs_dec = sum(len(c) for c in sample) / (time.perf_counter() - t0) / 1e6
        identical = a == b
        print(f"  {'backend':<8} {'enc MB/s':>9} {'dec MB/s':>9}   speedup")
        print(f"  {'python':<8} {py_enc:>9.3f} {py_dec:>9.3f}     1.0x")
        print(f"  {'native':<8} {rs_enc:>9.3f} {rs_dec:>9.3f}   "
              f"{rs_enc / py_enc:.1f}x enc / {rs_dec / py_dec:.1f}x dec")
        print(f"  payloads byte-identical: {identical}")
        print_model_footprint()


def worker_rss(backend: str) -> tuple:
    """Peak and steady RSS of a fresh worker process using `backend`."""
    script = (
        "import sys, resource; sys.path.insert(0, %r);"
        "import codec;"
        "m = codec.NeuralByteModel(backend=%r);"
        "d = (bytes(range(256)) * 64)[:16384];"
        "p = m.encode(d);"
        "assert m.decode(p, len(d)) == d;"
        "peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024;"
        "vm = [int(l.split()[1]) for l in open('/proc/self/status')"
        "      if l.startswith('VmRSS')][0] / 1024;"
        "print(round(peak, 1), round(vm, 1))"
    ) % (os.path.dirname(os.path.abspath(__file__)), backend)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    if out.returncode != 0:
        return (float("nan"), float("nan"))
    peak, vm = out.stdout.split()
    return (float(peak), float(vm))


def print_model_footprint() -> None:
    size = os.path.getsize(codec.DEFAULT_WEIGHTS) / 1e6
    print(f"\nmodel footprint: weights/neural_ctx.npz = {size:.2f} MB")
    for backend in ("native", "python"):
        peak, vm = worker_rss(backend)
        if peak != peak:      # NaN -> backend unavailable
            continue
        print(f"  {backend:<7} worker RSS: {vm:5.1f} MB steady, {peak:5.1f} MB peak")


if __name__ == "__main__":
    main()
