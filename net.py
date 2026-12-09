"""TCP transport: handshake, framing, flow control, rate limiting, parallel decode.

Wire format
-----------
Every connection starts with a fixed 16-byte handshake header::

    [magic 'GNH1'][proto_version u16][flags u16][weights_sha256[:8]]

`flags` bit 0 advertises that the sender uses neural chunks; the receiver then
compares the 8-byte weights digest with its own `weights/neural_ctx.npz` and fails
fast with an actionable message instead of corrupting a stream mid-transfer.

Every message after that is `u32 length | u8 kind | payload`:

* kind 1 = JSON control message (hello, ACKs, completion)
* kind 2 = a codec chunk frame (see `codec.build_frame`)

Flow control / backpressure
---------------------------
The sender keeps at most `window` unacknowledged chunks in flight (a semaphore is
released by the receiver's ACK), and the sender's socket writes block once TCP
buffers fill.  On the receiver, at most `max_inflight` chunks are queued to the
process pool; when the queue is full the reader simply stops reading the socket,
which pushes back through TCP.  No unbounded queues anywhere.

Parallel independent chunking
-----------------------------
Chunks are compressed in `encode_workers` sender processes and decompressed in
`workers` receiver processes, each pinned to a single compute thread.  Chunks are
independent by construction (the codec resets model state per chunk).

Streaming sources
-----------------
`send_dir` pipes an uncompressed tar stream straight from `tarfile` into the chunk
encoder (no temporary archive), and `send_stdin` does the same for a pipe.  Both
stream with unknown length; the receiver verifies the whole-stream SHA-256 and, for
tar streams, extracts into its output directory.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import json
import multiprocessing as mp
import os
import queue
import socket
import struct
import sys
import tarfile
import threading
import time
from collections import deque
from typing import Iterable, Iterator, Optional, Tuple

import codec

MSG_JSON = 1
MSG_FRAME = 2
PROTO_VERSION = 1
MAX_MESSAGE = codec.MAX_PAYLOAD + codec.FRAME_HEADER_SIZE + 4096

HANDSHAKE_MAGIC = b"GNH1"
HANDSHAKE = struct.Struct("<4sHH8s")   # magic, version, flags, weights digest[:8]
HANDSHAKE_SIZE = HANDSHAKE.size
FLAG_NEURAL = 1

_LEN = struct.Struct("<I")


# ------------------------------------------------------------------ framing ----
class ProtocolError(Exception):
    pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return bytes(buf)


def send_message(sock: socket.socket, kind: int, payload: bytes) -> None:
    sock.sendall(_LEN.pack(1 + len(payload)) + bytes((kind,)) + payload)


def send_json(sock: socket.socket, obj: dict) -> None:
    send_message(sock, MSG_JSON, json.dumps(obj, separators=(",", ":")).encode())


def recv_message(sock: socket.socket) -> Tuple[int, bytes]:
    (n,) = _LEN.unpack(_recv_exact(sock, 4))
    if n < 1 or n > MAX_MESSAGE:
        raise ProtocolError(f"bad message length {n}")
    body = _recv_exact(sock, n)
    kind, payload = body[0], body[1:]
    if kind not in (MSG_JSON, MSG_FRAME):
        raise ProtocolError(f"bad message kind {kind}")
    return kind, payload


def _tune_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    except OSError:
        pass


def send_handshake(sock: socket.socket, flags: int) -> None:
    sock.sendall(HANDSHAKE.pack(HANDSHAKE_MAGIC, PROTO_VERSION, flags,
                                codec.weights_digest8()))


def recv_handshake(sock: socket.socket, peer: str) -> Tuple[int, bytes]:
    raw = _recv_exact(sock, HANDSHAKE_SIZE)
    magic, version, flags, digest = HANDSHAKE.unpack(raw)
    if magic != HANDSHAKE_MAGIC:
        raise ProtocolError(f"bad handshake magic {magic!r} from {peer}")
    if version != PROTO_VERSION:
        raise ProtocolError(f"protocol version mismatch: peer {version}, "
                            f"local {PROTO_VERSION}")
    return flags, digest


def _fail(sock: socket.socket, message: str) -> None:
    try:
        send_json(sock, {"type": "error", "message": message})
    except OSError:
        pass


def check_weights(sock: socket.socket, flags: int, digest: bytes, peer: str) -> None:
    """Fail fast when the peer would code neural chunks with different weights."""
    if not flags & FLAG_NEURAL:
        return
    local = codec.weights_digest8()
    if not codec.neural_available():
        _fail(sock, "weights mismatch: the sender uses neural chunks but this receiver "
                    "has no weights/neural_ctx.npz -- copy the file from the sender")
        raise ProtocolError("receiver has no neural weights")
    if digest != local:
        _fail(sock, f"weights mismatch: sender {digest.hex()} vs receiver "
                    f"{local.hex()} -- sync weights/neural_ctx.npz (or retrain) before "
                    f"transferring")
        raise ProtocolError(f"weights digest mismatch ({digest.hex()} != {local.hex()})")


# --------------------------------------------------------------- rate limit ----
class TokenBucket:
    """Byte-oriented token bucket, e.g. 10 Mbps without root `tc` rules."""

    def __init__(self, bits_per_second: Optional[float], burst_bytes: float = 32 * 1024):
        self.rate = (bits_per_second / 8.0) if bits_per_second else None
        self.capacity = float(burst_bytes)
        self.tokens = float(burst_bytes)
        self.updated = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, n: int) -> float:
        """Block until `n` bytes may be sent; returns seconds slept."""
        if self.rate is None:
            return 0.0
        n = min(n, int(self.capacity))
        slept = 0.0
        with self._lock:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
                self.updated = now
                if self.tokens >= n:
                    self.tokens -= n
                    return slept
                need = (n - self.tokens) / self.rate
                time.sleep(min(need, 0.05))   # keep Ctrl-C responsive
                slept += need


# ------------------------------------------------------- process pool setup ----
def _worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _decode_worker(frame: bytes) -> Tuple[bytes, int, int, int]:
    """Verify + decode one chunk frame. Runs in a receiver worker process."""
    chunk_id, mode, raw_len, payload_len, _ = codec.parse_frame_header(
        frame[:codec.FRAME_HEADER_SIZE])
    data = codec.unframe_chunk(frame)            # includes SHA-256 verification
    return data, mode, payload_len, raw_len


def _frame_worker(args: Tuple[int, bytes, Tuple[int, ...], int]) -> Tuple[int, bytes]:
    """Compress + frame one chunk. Runs in a sender worker process."""
    chunk_id, data, allowed_modes, zstd_level = args
    return chunk_id, codec.frame_chunk(chunk_id, data, allowed_modes, zstd_level)


def make_pool(workers: int) -> cf.ProcessPoolExecutor:
    """Worker pool for chunk coding.

    `fork` is deliberate: it is the only start method that does not re-import the
    caller's `__main__` in every worker (spawn/forkserver both do, which breaks when
    the pool is created from a library or a threaded server).  The codec is
    stateless per call, so a forked worker is safe; workers are created before any
    connection threads spin up.  Override with ``GOODNET_START_METHOD``.
    """
    method = os.environ.get("GOODNET_START_METHOD", "fork")
    try:
        ctx = mp.get_context(method)
    except ValueError:                     # pragma: no cover - non-POSIX platforms
        ctx = mp.get_context("spawn")
    return cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                  initializer=_worker_init)


# ------------------------------------------------------------------ sources ----
def file_chunks(path: str, chunk_size: int, digest: Optional[hashlib._Hash] = None):
    with open(path, "rb") as fp:
        cid = 0
        while True:
            buf = fp.read(chunk_size)
            if not buf:
                return
            if digest is not None:
                digest.update(buf)
            yield cid, buf
            cid += 1


def stdin_chunks(chunk_size: int, digest: Optional[hashlib._Hash] = None, source=None):
    fp = source if source is not None else sys.stdin.buffer
    cid = 0
    while True:
        buf = fp.read(chunk_size)
        if not buf:
            return
        if digest is not None:
            digest.update(buf)
        yield cid, buf
        cid += 1


class _TarStream(io.RawIOBase):
    """Write-only stream that re-chunks tar output into a bounded queue."""

    def __init__(self, chunk_size: int, max_queued: int = 8):
        self.chunk_size = chunk_size
        self.q: queue.Queue = queue.Queue(maxsize=max_queued)
        self.buf = bytearray()
        self.error: Optional[BaseException] = None

    # RawIOBase API used by tarfile
    def writable(self) -> bool:
        return True

    def write(self, b) -> int:                       # type: ignore[override]
        self.buf += b
        while len(self.buf) >= self.chunk_size:
            self.q.put(bytes(self.buf[:self.chunk_size]))   # blocks => backpressure
            del self.buf[:self.chunk_size]
        return len(b)

    def close(self) -> None:
        if self.buf:
            self.q.put(bytes(self.buf))
            self.buf.clear()
        super().close()

    def chunks(self, digest: Optional[hashlib._Hash] = None) -> Iterator[Tuple[int, bytes]]:
        cid = 0
        while True:
            buf = self.q.get()
            if buf is None:
                return
            if digest is not None:
                digest.update(buf)
            yield cid, buf
            cid += 1

    def finish(self) -> None:
        self.q.put(None)


def tar_chunks(root: str, chunk_size: int, digest: Optional[hashlib._Hash] = None,
               arcname: Optional[str] = None) -> Iterator[Tuple[int, bytes]]:
    """Stream `root` as a tar archive without touching the disk."""
    stream = _TarStream(chunk_size)
    name = arcname or os.path.basename(os.path.abspath(root))

    def produce() -> None:
        try:
            with tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tar:
                tar.add(root, arcname=name, recursive=True)
        except BaseException as exc:                 # noqa: BLE001
            stream.error = exc
            stream.q.put(None)
        finally:
            stream.finish()

    th = threading.Thread(target=produce, name="tar-producer", daemon=True)
    th.start()
    for item in stream.chunks(digest):
        yield item
    th.join()
    if stream.error is not None:
        raise stream.error


# -------------------------------------------------------------------- sender ---
def _send_chunks(
    sock: socket.socket,
    chunks: Iterable[Tuple[int, bytes]],
    *,
    name: str,
    size: Optional[int],
    kind: str,
    total_chunks: Optional[int],
    file_hash,
    chunk_size: int,
    window: int,
    encode_workers: int,
    allowed_modes: Tuple[int, ...],
    zstd_level: int,
    bucket: TokenBucket,
    progress: bool,
    started: float,
) -> dict:
    from tqdm import tqdm

    send_json(sock, {
        "type": "hello", "version": PROTO_VERSION, "filename": name, "kind": kind,
        "size": size, "chunk_size": chunk_size, "chunks": total_chunks,
        "modes": list(allowed_modes),
    })
    kind_, payload = recv_message(sock)
    hello = json.loads(payload)
    if hello.get("type") != "ready":
        raise ProtocolError(f"server refused session: {hello}")

    failure: list = []
    completion: dict = {}
    draw_done = threading.Event()
    acked = 0
    acked_lock = threading.Lock()
    stop = threading.Event()
    slots = threading.Semaphore(window)
    sent_payload = 0

    def ack_reader() -> None:
        nonlocal acked
        try:
            while True:
                _k, p = recv_message(sock)
                msg = json.loads(p)
                t = msg.get("type")
                if t == "ack":
                    with acked_lock:
                        acked += 1
                    slots.release()
                elif t == "complete":
                    completion.update(msg)
                    return
                elif t == "error":
                    failure.append(msg)
                    return
                else:
                    raise ProtocolError(f"unexpected control message {msg}")
        except Exception as exc:                      # noqa: BLE001
            failure.append({"type": "error", "message": f"ack reader: {exc!r}"})
        finally:
            stop.set()
            draw_done.set()

    reader = threading.Thread(target=ack_reader, name="ack-reader", daemon=True)
    reader.start()

    def abort_if_failed() -> None:
        if failure:
            raise ProtocolError(failure[0].get("message", "transfer failed"))

    def acquire_slot() -> None:
        while not slots.acquire(timeout=0.5):
            abort_if_failed()
            if stop.is_set():
                raise ProtocolError("connection closed by peer")

    # Don't spin up more workers than there are chunks (small files stay fast).
    if total_chunks is not None:
        encode_workers = max(1, min(encode_workers, total_chunks))
    pool: Optional[cf.ProcessPoolExecutor] = None
    if encode_workers > 1:
        pool = make_pool(encode_workers)

    bar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024,
               desc=f"send {name}", disable=not progress, smoothing=0.05)

    def transmit(frame: bytes) -> None:
        nonlocal sent_payload
        acquire_slot()
        bucket.consume(len(frame))
        send_message(sock, MSG_FRAME, frame)
        sent_payload += len(frame)

    n_chunks = 0
    try:
        pending: deque = deque()
        for cid, buf in chunks:
            n_chunks += 1
            if pool is not None:
                pending.append(pool.submit(_frame_worker, (cid, buf, allowed_modes, zstd_level)))
                if len(pending) > window * 2:      # bounded compression pipelining
                    _, frame = pending.popleft().result()
                    abort_if_failed()
                    transmit(frame)
            else:
                transmit(codec.frame_chunk(cid, buf, allowed_modes, zstd_level))
            bar.update(len(buf))
            abort_if_failed()
        while pending:
            _, frame = pending.popleft().result()
            abort_if_failed()
            transmit(frame)
    finally:
        bar.close()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    abort_if_failed()
    send_json(sock, {"type": "done", "chunks": n_chunks,
                     "sha256": file_hash.hexdigest(), "raw_bytes": size})

    if not draw_done.wait(timeout=3600):
        raise ProtocolError("timed out waiting for receiver to finalize")
    abort_if_failed()
    result = completion
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()
    reader.join(timeout=2)

    if result.get("type") != "complete":
        raise ProtocolError(f"server rejected transfer: {result}")

    elapsed = time.monotonic() - started
    raw = result.get("bytes", 0)
    return {
        "filename": name, "raw_bytes": raw, "wire_bytes": sent_payload,
        "chunks": n_chunks, "elapsed_s": elapsed, "kind": kind,
        "mbps": (raw * 8 / 1e6) / elapsed if elapsed else 0.0,
        "wire_mbps": (sent_payload * 8 / 1e6) / elapsed if elapsed else 0.0,
        "sha256": result.get("sha256"),
        "verified": result.get("sha256") == file_hash.hexdigest(),
        "mode_bytes": result.get("mode_bytes", {}),
        "backend": codec.backend_name(),
        "extracted": result.get("extracted"),
    }


def send_file(
    host: str,
    port: int,
    path: str,
    *,
    chunk_size: int = codec.DEFAULT_CHUNK_SIZE,
    rate_limit_mbps: Optional[float] = None,
    window: int = 16,
    encode_workers: int = 4,
    allowed_modes: Tuple[int, ...] = (codec.MODE_NEURAL, codec.MODE_ZSTD, codec.MODE_RAW),
    zstd_level: int = codec.ZSTD_LEVEL_FALLBACK,
    progress: bool = True,
    connect_timeout: float = 15.0,
) -> dict:
    size = os.path.getsize(path)
    total_chunks = max(1, (size + chunk_size - 1) // chunk_size)
    file_hash = hashlib.sha256()
    sock = _connect(host, port, allowed_modes, connect_timeout)
    started = time.monotonic()
    return _send_chunks(
        sock, file_chunks(path, chunk_size, file_hash), name=os.path.basename(path),
        size=size, kind="file", total_chunks=total_chunks, file_hash=file_hash,
        chunk_size=chunk_size, window=window, encode_workers=encode_workers,
        allowed_modes=allowed_modes, zstd_level=zstd_level,
        bucket=TokenBucket(None if not rate_limit_mbps else rate_limit_mbps * 1e6,
                           max(32 * 1024, chunk_size * 2)),
        progress=progress, started=started,
    )


def send_dir(
    host: str,
    port: int,
    path: str,
    *,
    chunk_size: int = codec.DEFAULT_CHUNK_SIZE,
    rate_limit_mbps: Optional[float] = None,
    window: int = 16,
    encode_workers: int = 4,
    allowed_modes: Tuple[int, ...] = (codec.MODE_NEURAL, codec.MODE_ZSTD, codec.MODE_RAW),
    zstd_level: int = codec.ZSTD_LEVEL_FALLBACK,
    progress: bool = True,
    connect_timeout: float = 15.0,
) -> dict:
    """Stream a directory as an (uncompressed) tar stream, no temp file."""
    if not os.path.isdir(path):
        raise ValueError(f"not a directory: {path}")
    name = os.path.basename(os.path.abspath(path)) + ".tar"
    file_hash = hashlib.sha256()
    sock = _connect(host, port, allowed_modes, connect_timeout)
    started = time.monotonic()
    return _send_chunks(
        sock, tar_chunks(path, chunk_size, file_hash), name=name,
        size=None, kind="tar", total_chunks=None, file_hash=file_hash,
        chunk_size=chunk_size, window=window, encode_workers=encode_workers,
        allowed_modes=allowed_modes, zstd_level=zstd_level,
        bucket=TokenBucket(None if not rate_limit_mbps else rate_limit_mbps * 1e6,
                           max(32 * 1024, chunk_size * 2)),
        progress=progress, started=started,
    )


def send_stdin(
    host: str,
    port: int,
    name: str,
    *,
    chunk_size: int = codec.DEFAULT_CHUNK_SIZE,
    rate_limit_mbps: Optional[float] = None,
    window: int = 16,
    encode_workers: int = 4,
    allowed_modes: Tuple[int, ...] = (codec.MODE_NEURAL, codec.MODE_ZSTD, codec.MODE_RAW),
    zstd_level: int = codec.ZSTD_LEVEL_FALLBACK,
    progress: bool = True,
    connect_timeout: float = 15.0,
    source=None,
) -> dict:
    """Stream stdin to the receiver (size unknown; whole-stream SHA-256 verified)."""
    file_hash = hashlib.sha256()
    sock = _connect(host, port, allowed_modes, connect_timeout)
    started = time.monotonic()
    return _send_chunks(
        sock, stdin_chunks(chunk_size, file_hash, source), name=name,
        size=None, kind="stdin", total_chunks=None, file_hash=file_hash,
        chunk_size=chunk_size, window=window, encode_workers=encode_workers,
        allowed_modes=allowed_modes, zstd_level=zstd_level,
        bucket=TokenBucket(None if not rate_limit_mbps else rate_limit_mbps * 1e6,
                           max(32 * 1024, chunk_size * 2)),
        progress=progress, started=started,
    )


def _connect(host: str, port: int, allowed_modes: Tuple[int, ...],
             timeout: float) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(None)
    _tune_socket(sock)
    flags = FLAG_NEURAL if codec.MODE_NEURAL in allowed_modes else 0
    send_handshake(sock, flags)
    return sock


# -------------------------------------------------------------------- server ---
def _safe_name(name: str) -> str:
    name = os.path.basename(name).replace("\x00", "")
    if not name or name in (".", ".."):
        raise ProtocolError("invalid filename")
    return name


def _serve_conn(conn: socket.socket, addr, out_dir: str, pool: cf.ProcessPoolExecutor,
                max_inflight: int) -> dict:
    peer = addr[0] if isinstance(addr, tuple) else str(addr)
    _tune_socket(conn)

    flags, digest = recv_handshake(conn, peer)
    try:
        check_weights(conn, flags, digest, peer)
    except ProtocolError:
        raise

    kind_, payload = recv_message(conn)
    if kind_ != MSG_JSON:
        raise ProtocolError("expected hello")
    hello = json.loads(payload)
    if hello.get("type") != "hello" or hello.get("version") != PROTO_VERSION:
        _fail(conn, "unsupported protocol")
        raise ProtocolError(f"bad hello {hello}")

    name = _safe_name(hello["filename"])
    size = hello.get("size")
    kind = hello.get("kind", "file")
    total_chunks = hello.get("chunks")
    send_json(conn, {"type": "ready", "chunk_size": hello.get("chunk_size"),
                     "workers": pool._max_workers, "backend": codec.backend_name()})

    os.makedirs(out_dir, exist_ok=True)
    part_path = os.path.join(out_dir, name + ".part")
    final_path = os.path.join(out_dir, name if kind != "tar" else name + ".tmp")

    received = 0
    mode_bytes = {"raw": 0, "zstd": 0, "neural": 0}
    wire_bytes = 0
    file_hash = hashlib.sha256()
    inflight: deque = deque()
    t0 = time.monotonic()

    def drain_one(fp) -> None:
        nonlocal received
        chunk_id, fut = inflight.popleft()
        try:
            data, mode, payload_len, _raw_len = fut.result()
        except Exception as exc:                      # noqa: BLE001
            raise ProtocolError(f"chunk {chunk_id} failed verification: {exc!r}") from exc
        fp.write(data)
        file_hash.update(data)
        received += len(data)
        mode_bytes[codec.MODE_NAMES[mode]] += payload_len
        send_json(conn, {"type": "ack", "chunk_id": chunk_id, "mode": mode})

    extracted = None
    try:
        with open(part_path, "wb") as fp:
            next_id = 0
            msg = {}
            try:
                while True:
                    kind_, payload = recv_message(conn)
                    if kind_ == MSG_FRAME:
                        wire_bytes += len(payload)
                        try:
                            fut = pool.submit(_decode_worker, payload)
                        except cf.process.BrokenProcessPool as exc:
                            raise ProtocolError(
                                "decode worker processes crashed (BrokenProcessPool)") from exc
                        inflight.append((next_id, fut))
                        next_id += 1
                        if len(inflight) >= max_inflight:
                            drain_one(fp)
                        continue
                    msg = json.loads(payload)
                    if msg.get("type") == "done":
                        break
                    raise ProtocolError(f"unexpected control message {msg}")
                while inflight:
                    drain_one(fp)
            except Exception as exc:                  # noqa: BLE001
                for _, fut in inflight:
                    fut.cancel()
                _fail(conn, f"chunk decode failed: {exc}")
                raise

        if total_chunks and next_id != total_chunks:
            _fail(conn, f"chunk count mismatch: got {next_id}, expected {total_chunks}")
            raise ProtocolError(f"chunk count mismatch {next_id} != {total_chunks}")
        if size is not None and received != size:
            _fail(conn, f"size mismatch: got {received}, expected {size}")
            raise ProtocolError(f"size mismatch {received} != {size}")

        expected = msg.get("sha256")
        got = file_hash.hexdigest()
        if expected and expected != got:
            _fail(conn, "whole-stream SHA-256 mismatch")
            raise ProtocolError("whole-stream hash mismatch")

        if kind == "tar":
            # The archive already contains the top-level directory; extract into
            # out_dir and let tarfile's "data" filter refuse unsafe paths.
            with tarfile.open(part_path, mode="r:") as tar:
                tar.extractall(path=out_dir, filter="data")
            os.unlink(part_path)
            candidate = os.path.join(out_dir, name[:-4]) if name.endswith(".tar") else out_dir
            extracted = candidate if os.path.isdir(candidate) else out_dir
            final_path = extracted
        else:
            os.replace(part_path, final_path)
    except BaseException:
        try:
            os.unlink(part_path)
        except OSError:
            pass
        raise

    elapsed = time.monotonic() - t0
    send_json(conn, {
        "type": "complete", "path": os.path.abspath(final_path), "bytes": received,
        "sha256": got, "mode_bytes": mode_bytes, "wire_bytes": wire_bytes,
        "elapsed_s": elapsed, "extracted": extracted,
        "mbps": (received * 8 / 1e6) / elapsed if elapsed else 0.0,
    })
    return {"path": final_path, "bytes": received, "sha256": got, "elapsed_s": elapsed,
            "extracted": extracted, "kind": kind}


def serve(
    bind: str = "0.0.0.0",
    port: int = 9000,
    out_dir: str = "./received",
    workers: int = 4,
    max_inflight: Optional[int] = None,
    once: bool = False,
    on_complete=None,
) -> None:
    workers = max(1, int(workers))
    if max_inflight is None:
        max_inflight = workers * 2
    pool = make_pool(workers)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind, port))
    srv.listen(8)
    print(f"[serve] listening on {bind}:{port}  out={os.path.abspath(out_dir)} "
          f"workers={workers} inflight={max_inflight} backend={codec.backend_name()} "
          f"weights={codec.weights_digest8().hex()}", flush=True)

    try:
        while True:
            conn, addr = srv.accept()
            with conn:
                try:
                    info = _serve_conn(conn, addr, out_dir, pool, max_inflight)
                    what = "extracted" if info.get("extracted") else "written"
                    print(f"[serve] {addr[0]}: {what} {info['path']} "
                          f"{info['bytes']} B in {info['elapsed_s']:.2f}s", flush=True)
                    if on_complete:
                        on_complete(info)
                except (ProtocolError, ConnectionError, ValueError, OSError) as exc:
                    print(f"[serve] {addr[0]}: transfer failed: {exc}", flush=True)
            if once:
                break
    finally:
        srv.close()
        pool.shutdown(wait=True)
