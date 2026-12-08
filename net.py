"""TCP transport: framing, flow control, rate limiting, multi-worker decode.

Wire format
-----------
Every message is `u32 length | u8 kind | payload`:

* kind 1 = JSON control message (handshake, ACKs, completion)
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
Each chunk is decoded by a *separate* process, each pinned to a single compute
thread, so 4 workers use up to 4 cores and never share model state.  Chunks are
independent by construction (the codec resets model state per chunk).
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import socket
import struct
import threading
import time
from collections import deque
from typing import Iterator, Optional, Tuple

import codec

MSG_JSON = 1
MSG_FRAME = 2
PROTO_VERSION = 1
MAX_MESSAGE = codec.MAX_PAYLOAD + codec.FRAME_HEADER_SIZE + 4096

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
        # Large socket buffers keep the pipeline full at 10+ Mbps.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
    except OSError:
        pass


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
    # One compute thread per worker: deterministic and avoids oversubscription on
    # a 2-core / 4-thread receiver.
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
    caller's `__main__` in every worker (spawn and forkserver both do, which breaks
    when the pool is created from a library, a test runner or a threaded server).
    The codec is stateless per call, so a forked worker is safe; workers are created
    before any connection threads spin up.
    Override with ``GOODNET_START_METHOD=spawn`` (or `forkserver`) if needed.
    """
    method = os.environ.get("GOODNET_START_METHOD", "fork")
    try:
        ctx = mp.get_context(method)
    except ValueError:                     # pragma: no cover - non-POSIX platforms
        ctx = mp.get_context("spawn")
    return cf.ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                  initializer=_worker_init)


# -------------------------------------------------------------------- sender ---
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
    from tqdm import tqdm

    size = os.path.getsize(path)
    name = os.path.basename(path)
    total_chunks = max(1, (size + chunk_size - 1) // chunk_size)

    sock = socket.create_connection((host, port), timeout=connect_timeout)
    sock.settimeout(None)
    _tune_socket(sock)

    send_json(sock, {
        "type": "hello", "version": PROTO_VERSION, "filename": name,
        "size": size, "chunk_size": chunk_size, "chunks": total_chunks,
        "modes": list(allowed_modes),
    })
    kind, payload = recv_message(sock)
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
    # Keep the burst window small (a couple of chunks) so that a 10 Mbps test
    # actually measures 10 Mbps instead of a one-shot burst.
    bucket = TokenBucket(None if not rate_limit_mbps else rate_limit_mbps * 1e6,
                         max(32 * 1024, chunk_size * 2))

    def ack_reader() -> None:
        """Sole reader of the socket after the handshake: ACKs + final result."""
        nonlocal acked
        try:
            while True:
                k, p = recv_message(sock)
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

    file_hash = hashlib.sha256()
    started = time.monotonic()
    sent_payload = 0

    def abort_if_failed() -> None:
        if failure:
            raise ProtocolError(failure[0].get("message", "transfer failed"))

    def acquire_slot() -> None:
        """Backpressure: at most `window` unacknowledged chunks in flight."""
        while not slots.acquire(timeout=0.5):
            abort_if_failed()
            if stop.is_set():
                raise ProtocolError("connection closed by peer")

    pool: Optional[cf.ProcessPoolExecutor] = None
    if encode_workers > 1:
        pool = make_pool(encode_workers)

    bar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024,
               desc=f"send {name}", disable=not progress, smoothing=0.05)

    def chunks() -> Iterator[Tuple[int, bytes]]:
        with open(path, "rb") as fp:
            for cid in range(total_chunks):
                buf = fp.read(chunk_size)
                if not buf:
                    return
                yield cid, buf

    def transmit(frame: bytes) -> None:
        nonlocal sent_payload
        acquire_slot()
        bucket.consume(len(frame))
        send_message(sock, MSG_FRAME, frame)
        sent_payload += len(frame)

    try:
        pending: deque = deque()
        for cid, buf in chunks():
            file_hash.update(buf)
            if pool is not None:
                pending.append(pool.submit(_frame_worker, (cid, buf, allowed_modes, zstd_level)))
                # Cap compression pipelining so memory stays bounded.
                if len(pending) > window * 2:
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
    send_json(sock, {"type": "done", "chunks": total_chunks,
                     "sha256": file_hash.hexdigest(), "raw_bytes": size})

    if not draw_done.wait(timeout=600):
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
    return {
        "filename": name, "raw_bytes": size, "wire_bytes": sent_payload,
        "chunks": total_chunks, "elapsed_s": elapsed,
        "mbps": (size * 8 / 1e6) / elapsed if elapsed else 0.0,
        "wire_mbps": (sent_payload * 8 / 1e6) / elapsed if elapsed else 0.0,
        "sha256": result.get("sha256"),
        "verified": result.get("sha256") == file_hash.hexdigest(),
        "mode_bytes": result.get("mode_bytes", {}),
        "backend": codec.backend_name(),
    }


# -------------------------------------------------------------------- server ---
def _safe_name(name: str) -> str:
    name = os.path.basename(name).replace("\x00", "")
    if not name or name in (".", ".."):
        raise ProtocolError("invalid filename")
    return name


def _serve_conn(conn: socket.socket, addr, out_dir: str, pool: cf.ProcessPoolExecutor,
                max_inflight: int) -> dict:
    _tune_socket(conn)
    kind, payload = recv_message(conn)
    if kind != MSG_JSON:
        raise ProtocolError("expected hello")
    hello = json.loads(payload)
    if hello.get("type") != "hello" or hello.get("version") != PROTO_VERSION:
        send_json(conn, {"type": "error", "message": "unsupported protocol"})
        raise ProtocolError(f"bad hello {hello}")

    name = _safe_name(hello["filename"])
    size = int(hello["size"])
    total_chunks = int(hello.get("chunks", 0))
    send_json(conn, {"type": "ready", "chunk_size": hello.get("chunk_size"),
                     "workers": pool._max_workers, "backend": codec.backend_name()})

    os.makedirs(out_dir, exist_ok=True)
    part_path = os.path.join(out_dir, name + ".part")
    final_path = os.path.join(out_dir, name)

    received = 0
    mode_bytes = {"raw": 0, "zstd": 0, "neural": 0}
    wire_bytes = 0
    file_hash = hashlib.sha256()
    inflight: deque = deque()
    t0 = time.monotonic()

    def drain_one() -> None:
        nonlocal received
        chunk_id, fut = inflight.popleft()
        try:
            data, mode, payload_len, raw_len = fut.result()
        except Exception as exc:                      # noqa: BLE001
            raise ProtocolError(f"chunk {chunk_id} failed verification: {exc!r}") from exc
        fp.write(data)
        file_hash.update(data)
        received += len(data)
        mode_bytes[codec.MODE_NAMES[mode]] += payload_len
        send_json(conn, {"type": "ack", "chunk_id": chunk_id, "mode": mode})

    try:
        with open(part_path, "wb") as fp:
            next_id = 0
            msg = {}
            try:
                while True:
                    kind, payload = recv_message(conn)
                    if kind == MSG_FRAME:
                        wire_bytes += len(payload)
                        fut = pool.submit(_decode_worker, payload)
                        inflight.append((next_id, fut))
                        next_id += 1
                        if len(inflight) >= max_inflight:
                            drain_one()
                        continue

                    msg = json.loads(payload)
                    if msg.get("type") == "done":
                        break
                    raise ProtocolError(f"unexpected control message {msg}")

                while inflight:
                    drain_one()
            except Exception as exc:                  # noqa: BLE001
                for _, fut in inflight:
                    fut.cancel()
                try:
                    send_json(conn, {"type": "error",
                                     "message": f"chunk decode failed: {exc}"})
                except OSError:
                    pass
                raise

        if total_chunks and next_id != total_chunks:
            send_json(conn, {"type": "error",
                             "message": f"chunk count mismatch: got {next_id}, "
                                        f"expected {total_chunks}"})
            raise ProtocolError(f"chunk count mismatch {next_id} != {total_chunks}")

        if received != size:
            send_json(conn, {"type": "error",
                             "message": f"size mismatch: got {received}, expected {size}"})
            raise ProtocolError(f"size mismatch {received} != {size}")

        expected = msg.get("sha256")
        got = file_hash.hexdigest()
        if expected and expected != got:
            send_json(conn, {"type": "error", "message": "whole-file SHA-256 mismatch"})
            raise ProtocolError("whole-file hash mismatch")
        os.replace(part_path, final_path)
    except BaseException:
        # Never leave a half-written artifact behind.
        try:
            os.unlink(part_path)
        except OSError:
            pass
        raise

    elapsed = time.monotonic() - t0
    send_json(conn, {
        "type": "complete", "path": os.path.abspath(final_path), "bytes": received,
        "sha256": got, "mode_bytes": mode_bytes, "wire_bytes": wire_bytes,
        "elapsed_s": elapsed, "mbps": (received * 8 / 1e6) / elapsed if elapsed else 0.0,
    })
    return {"path": final_path, "bytes": received, "sha256": got, "elapsed_s": elapsed}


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
          f"workers={workers} inflight={max_inflight} backend={codec.backend_name()}",
          flush=True)

    try:
        while True:
            conn, addr = srv.accept()
            with conn:
                try:
                    info = _serve_conn(conn, addr, out_dir, pool, max_inflight)
                    print(f"[serve] {addr[0]}: {info['path']} "
                          f"{info['bytes']} B in {info['elapsed_s']:.2f}s", flush=True)
                    if on_complete:
                        on_complete(info)
                except (ProtocolError, ConnectionError, ValueError) as exc:
                    print(f"[serve] {addr[0]}: transfer failed: {exc}", flush=True)
            if once:
                break
    finally:
        srv.close()
        pool.shutdown(wait=True)
