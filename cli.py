#!/usr/bin/env python3
"""Command line interface: `serve`, `send`, plus local `selftest` and `info`."""

from __future__ import annotations

import argparse
import json
import os
import sys

import codec


def _modes(force: str) -> tuple:
    return {
        "auto": (codec.MODE_NEURAL, codec.MODE_ZSTD, codec.MODE_RAW),
        "neural": (codec.MODE_NEURAL,),
        "zstd": (codec.MODE_ZSTD,),
        "raw": (codec.MODE_RAW,),
    }[force]


def cmd_serve(args: argparse.Namespace) -> int:
    import net

    if not codec.neural_available():
        print("[serve] warning: neural weights unavailable; only zstd/raw chunks will decode "
              "neural payloads", file=sys.stderr)
    try:
        net.serve(bind=args.bind, port=args.port, out_dir=args.out_dir,
                  workers=args.workers, once=args.once)
    except KeyboardInterrupt:
        print("\n[serve] interrupted", flush=True)
    return 0


def cmd_send(args: argparse.Namespace) -> int:
    import net

    if args.file and not os.path.isfile(args.file):
        print(f"send: not a file: {args.file}", file=sys.stderr)
        return 2
    if args.dir and not os.path.isdir(args.dir):
        print(f"send: not a directory: {args.dir}", file=sys.stderr)
        return 2

    modes = _modes(args.force_mode)
    if codec.MODE_NEURAL in modes and not codec.neural_available():
        print("send: neural weights missing (run train.py) -> falling back to zstd",
              file=sys.stderr)
        modes = tuple(m for m in modes if m != codec.MODE_NEURAL) or (codec.MODE_RAW,)

    encode_workers = args.workers
    if encode_workers is None:
        encode_workers = 1 if args.force_mode in ("zstd", "raw") else (os.cpu_count() or 1)

    common = dict(
        chunk_size=args.chunk_size,
        rate_limit_mbps=args.rate_limit_mbps,
        window=args.window,
        encode_workers=encode_workers,
        allowed_modes=modes,
        zstd_level=args.zstd_level,
        progress=not args.quiet,
    )
    try:
        if args.dir:
            info = net.send_dir(args.host, args.port, args.dir, **common)
        elif args.stdin:
            info = net.send_stdin(args.host, args.port, args.name, **common)
        else:
            info = net.send_file(args.host, args.port, args.file, **common)
    except (ConnectionError, OSError, ValueError, net.ProtocolError) as exc:
        print(f"send: failed: {exc}", file=sys.stderr)
        return 1

    ratio = info["raw_bytes"] / info["wire_bytes"] if info["wire_bytes"] else 1.0
    print(json.dumps({
        "file": info["filename"],
        "kind": info.get("kind", "file"),
        "extracted": info.get("extracted"),
        "raw_bytes": info["raw_bytes"],
        "wire_bytes": info["wire_bytes"],
        "ratio": round(ratio, 3),
        "chunks": info["chunks"],
        "seconds": round(info["elapsed_s"], 3),
        "goodput_mbps": round(info["mbps"], 3),
        "wire_mbps": round(info["wire_mbps"], 3),
        "verified": info["verified"],
        "backend": info["backend"],
        "remote_path_sha256": info["sha256"],
        "mode_bytes": info["mode_bytes"],
    }, indent=2))
    return 0 if info["verified"] else 1


def cmd_selftest(args: argparse.Namespace) -> int:
    """Roundtrip a local file through the whole codec without any network."""
    with open(args.file, "rb") as fp:
        data = fp.read()

    frames = []
    modes = _modes(args.force_mode)
    offset = 0
    cid = 0
    while offset < len(data):
        chunk = data[offset:offset + args.chunk_size]
        frames.append(codec.frame_chunk(cid, chunk, modes, args.zstd_level))
        offset += len(chunk)
        cid += 1

    out = bytearray()
    for frame in frames:
        out += codec.unframe_chunk(frame)

    ok = bytes(out) == data
    raw = len(data)
    wire = sum(len(f) for f in frames)
    print(json.dumps({
        "chunks": len(frames), "raw_bytes": raw, "wire_bytes": wire,
        "ratio": round(raw / wire, 3) if wire else 1.0, "bit_exact": ok,
        "backend": codec.backend_name(),
    }, indent=2))
    return 0 if ok else 1


def cmd_info(args: argparse.Namespace) -> int:
    model = codec.get_model()
    info = {
        "python": sys.version.split()[0],
        "numpy": __import__("numpy").__version__,
        "zstandard": __import__("zstandard").__version__,
        "constriction": getattr(__import__("constriction"), "__file__", "?"),
        "neural_weights": codec.DEFAULT_WEIGHTS,
        "neural_available": model is not None,
        "native_available": codec.native_available(),
        "backend": codec.default_backend(),
    }
    if model is not None:
        freqs, _ = codec.exp_lut(model.exp_step_q20)
        info.update({
            "n2_table": int(model.n2), "n3_table": int(model.n3),
            "logit_units_per_nat": codec.LOGIT_UNITS_PER_NAT,
            "exp_lut_entries": int(freqs.size),
            "exp_step_q20": int(model.exp_step_q20),
            "adaptive_count_lut_max": model.count_lut_max,
            "lz_match_feature": model.has_lz,
            "lz_table_slots": codec.LZ_TABLE_SIZE,
        })
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lossless neural-compressed file transfer")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the receiver")
    s.add_argument("--bind", default="0.0.0.0")
    s.add_argument("--port", type=int, default=9000)
    s.add_argument("--out-dir", default="./received")
    s.add_argument("--workers", type=int, default=4,
                   help="decode worker processes (2-core receiver: 4 is the sweet spot)")
    s.add_argument("--once", action="store_true", help="accept a single transfer then exit")
    s.set_defaults(func=cmd_serve)

    t = sub.add_parser("send", help="send a file, a directory (as a tar stream) or stdin")
    t.add_argument("--host", required=True)
    t.add_argument("--port", type=int, default=9000)
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help="regular file")
    src.add_argument("--dir", help="directory; streamed as a tar archive on the fly")
    src.add_argument("--stdin", action="store_true",
                     help="read from stdin (requires --name)")
    t.add_argument("--name", default=None,
                   help="remote filename for --stdin (e.g. --name logs.tar)")
    t.add_argument("--rate-limit-mbps", type=float, default=None,
                   help="token-bucket cap on wire bytes (e.g. 10)")
    t.add_argument("--chunk-size", type=int, default=codec.DEFAULT_CHUNK_SIZE)
    t.add_argument("--window", type=int, default=16,
                   help="max unacknowledged chunks in flight")
    t.add_argument("--workers", type=int, default=None,
                   help="sender encode worker processes (default: CPU count)")
    t.add_argument("--force-mode", choices=("auto", "neural", "zstd", "raw"), default="auto")
    t.add_argument("--zstd-level", type=int, default=codec.ZSTD_LEVEL_FALLBACK)
    t.add_argument("--quiet", action="store_true")
    t.set_defaults(func=cmd_send)

    u = sub.add_parser("selftest", help="local encode/decode roundtrip (no network)")
    u.add_argument("--file", required=True)
    u.add_argument("--chunk-size", type=int, default=codec.DEFAULT_CHUNK_SIZE)
    u.add_argument("--force-mode", choices=("auto", "neural", "zstd", "raw"), default="auto")
    u.add_argument("--zstd-level", type=int, default=codec.ZSTD_LEVEL_FALLBACK)
    u.set_defaults(func=cmd_selftest)

    i = sub.add_parser("info", help="show environment / model status")
    i.set_defaults(func=cmd_info)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "stdin", False) and not args.name:
        print("send: --stdin requires --name <filename>", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
