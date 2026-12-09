"""End-to-end socket test: serve() in a thread, send_file() over loopback."""

from __future__ import annotations

import io
import os
import socket
import sys
import tempfile
import threading
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import codec  # noqa: E402
import net     # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestLoopbackTransfer(unittest.TestCase):
    def test_roundtrip_transfer(self):
        payload = (b"chunk framing test\n" * 3000) + bytes(range(256)) * 20
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "input.bin")
            with open(src, "wb") as fp:
                fp.write(payload)
            out_dir = os.path.join(tmp, "received")
            port = _free_port()
            done = threading.Event()
            result = {}

            def run_server():
                try:
                    net.serve(bind="127.0.0.1", port=port, out_dir=out_dir,
                              workers=2, once=True,
                              on_complete=lambda info: result.update(info))
                finally:
                    done.set()

            th = threading.Thread(target=run_server, daemon=True)
            th.start()

            # Retry until the listener is up (no probe connection: `once=True`
            # would treat a probe as the single transfer).
            info = None
            deadline = time.time() + 10
            while time.time() < deadline:
                try:
                    info = net.send_file("127.0.0.1", port, src, chunk_size=4096,
                                         window=4, encode_workers=1, progress=False,
                                         allowed_modes=(codec.MODE_NEURAL, codec.MODE_ZSTD,
                                                        codec.MODE_RAW))
                    break
                except (ConnectionRefusedError, ConnectionError):
                    time.sleep(0.1)
            self.assertIsNotNone(info, "server never accepted the connection")
            self.assertTrue(info["verified"])
            self.assertEqual(info["raw_bytes"], len(payload))
            self.assertLess(info["wire_bytes"], len(payload))

            dest = os.path.join(out_dir, "input.bin")
            for _ in range(200):
                if os.path.exists(dest):
                    break
                time.sleep(0.05)
            with open(dest, "rb") as fp:
                self.assertEqual(fp.read(), payload)
            done.wait(5)

    def test_rejects_bad_hello(self):
        port = _free_port()
        with tempfile.TemporaryDirectory() as tmp:
            th = threading.Thread(target=net.serve, daemon=True,
                                  kwargs=dict(bind="127.0.0.1", port=port, out_dir=tmp,
                                              workers=1, once=True))
            th.start()
            time.sleep(0.5)
            with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
                net.send_json(s, {"type": "nope"})
                with self.assertRaises((ConnectionError, net.ProtocolError, ValueError)):
                    kind, payload = net.recv_message(s)
                    if kind == net.MSG_JSON:
                        import json
                        msg = json.loads(payload)
                        raise net.ProtocolError(msg.get("message", "bad hello"))


class TestStreamingSources(unittest.TestCase):
    def _serve_once(self, out_dir):
        port = _free_port()
        done = threading.Event()
        result = {}

        def run():
            try:
                net.serve(bind="127.0.0.1", port=port, out_dir=out_dir, workers=2,
                          once=True, on_complete=lambda info: result.update(info))
            finally:
                done.set()

        th = threading.Thread(target=run, daemon=True)
        th.start()
        return port, done, result

    def _retry(self, fn, *a, **kw):
        deadline = time.time() + 10
        while True:
            try:
                return fn(*a, **kw)
            except (ConnectionRefusedError, ConnectionError):
                if time.time() > deadline:
                    raise
                time.sleep(0.1)

    def test_directory_streams_as_tar_and_extracts(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "tree")
            os.makedirs(os.path.join(src, "sub", "deep"))
            files = {
                os.path.join(src, "a.txt"): b"hello world\n" * 500,
                os.path.join(src, "sub", "b.py"): b"print('x')\n" * 400,
                os.path.join(src, "sub", "deep", "c.bin"): bytes(range(256)) * 40,
            }
            for path, blob in files.items():
                with open(path, "wb") as fp:
                    fp.write(blob)

            out_dir = os.path.join(tmp, "received")
            port, done, result = self._serve_once(out_dir)
            info = self._retry(net.send_dir, "127.0.0.1", port, src, chunk_size=8192,
                               encode_workers=1, progress=False)
            self.assertTrue(info["verified"])
            self.assertEqual(info["kind"], "tar")
            done.wait(10)

            extracted = os.path.join(out_dir, "tree")
            self.assertTrue(os.path.isdir(extracted))
            for path, blob in files.items():
                rel = os.path.relpath(path, src)
                with open(os.path.join(extracted, rel), "rb") as fp:
                    self.assertEqual(fp.read(), blob, rel)
            # the temporary archive must not be left behind
            self.assertEqual([f for f in os.listdir(out_dir) if f.endswith(".part")], [])

    def test_stdin_streams(self):
        payload = bytes(range(256)) * 300
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "received")
            port, done, result = self._serve_once(out_dir)
            info = self._retry(net.send_stdin, "127.0.0.1", port, "piped.bin",
                               chunk_size=4096, encode_workers=1, progress=False,
                               source=io.BytesIO(payload))
            self.assertTrue(info["verified"])
            done.wait(10)
            with open(os.path.join(out_dir, "piped.bin"), "rb") as fp:
                self.assertEqual(fp.read(), payload)


class TestHandshake(unittest.TestCase):
    def test_weights_mismatch_fails_fast(self):
        payload = b"weights mismatch probe\n" * 200
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "input.bin")
            with open(src, "wb") as fp:
                fp.write(payload)
            out_dir = os.path.join(tmp, "received")
            port = _free_port()
            th = threading.Thread(target=net.serve, daemon=True,
                                  kwargs=dict(bind="127.0.0.1", port=port,
                                              out_dir=out_dir, workers=1, once=True))
            th.start()

            original = net.send_handshake

            def bogus_handshake(sock, flags):
                sock.sendall(net.HANDSHAKE.pack(net.HANDSHAKE_MAGIC, net.PROTO_VERSION,
                                                flags, b"\x11" * 8))

            net.send_handshake = bogus_handshake
            try:
                with self.assertRaises(net.ProtocolError) as ctx:
                    for _ in range(100):
                        try:
                            net.send_file("127.0.0.1", port, src, chunk_size=4096,
                                          encode_workers=1, progress=False)
                        except (ConnectionRefusedError,):
                            time.sleep(0.05)
                            continue
                        break
            finally:
                net.send_handshake = original
            self.assertIn("weights mismatch", str(ctx.exception))
            self.assertFalse(os.path.exists(os.path.join(out_dir, "input.bin")))


if __name__ == "__main__":
    unittest.main()
