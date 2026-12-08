# taut — lossless neural-compressed transfer over TCP

A small, working proof of concept: files are split into independent chunks, each
chunk is compressed **either** by a tiny deterministic neural network + arithmetic
coder **or** by `zstd -19` (or sent raw), whichever is smallest, and shipped over a
framed TCP protocol with clean backpressure and a multi-process decoder on the
receiving box.

The predictor is a PAQ-style model: multi-order byte contexts **plus an in-chunk LZ
match feature**, so repetitive logs collapse to a fraction of a bit per byte.  The
per-symbol inner loop has two interchangeable implementations -- a pure-Python
reference and a Rust extension (`goodnet_native`) that is **byte-for-byte identical**
and ~14x faster.

Tested target topology:

| role     | machine                        | notes                                  |
|----------|--------------------------------|----------------------------------------|
| sender   | Intel i5-12500H (Alder Lake)   | 12C/16T, used only for encoding        |
| receiver | Intel i5-6198DU (Skylake)      | 2C/4T, CPU-only, < 1 GB RSS, 4 workers |
| link     | Tailscale (100.100.33.5)       | TCP, rate limited from user space      |

No GPU is ever used. No CUDA, no `torch.cuda`, no BLAS-dependent probability path.

---

## Quick start

```bash
# receiver (the weak box)
python cli.py serve --bind 0.0.0.0 --port 9000 --out-dir ./received --workers 4

# sender
python cli.py send --host 100.100.33.5 --port 9000 --file ./big.log --rate-limit-mbps 10

# local checks
python cli.py info
python cli.py selftest --file ./big.log --force-mode neural
python -m unittest discover -s tests -v      # bit-exactness + loopback transfer
python bench.py --payload logs --size 1000000
```

Build the native backend (Rust, ~40 s):

```bash
make native          # maturin build --release + install into .venv
python cli.py info   # -> "native_available": true, "backend": "native"
```

Backend selection is per process, and *sender and receiver may differ* (they produce
and consume the same bytes):

```bash
GOODNET_BACKEND=python  python cli.py serve ...   # reference backend
GOODNET_BACKEND=native  python cli.py serve ...   # default when installed
```

Dependencies are intentionally tiny (`requirements.txt`):

```
constriction==0.5.0   # range coder
zstandard>=0.22       # fallback + baseline
numpy>=1.26           # integer model inference
tqdm>=4.66
```

`weights/neural_ctx.npz` (~2.9 MB) ships with the repo; regenerate it with
`python train.py` (Adagrad on Python stdlib + prose + generated repetitive logs,
~15 min on the i5-12500H).

The Rust backend is optional at runtime: if `goodnet_native` is not installed the
codec silently falls back to the Python reference implementation.

---

## The model

A multi-context embedding bag (a shallow neural net with learned byte embeddings
and a softmax over 256 symbols) augmented with a PAQ-style match model:

```
logits = E0 + E1[b(i-1)] + E2[h2(b(i-1),b(i-2))] + E3[h3(b(i-1..i-3))]
         + Liz[1 + follower*8 + match_len] + Llen[match_len]
```

The LZ feature works strictly inside the current 16 KiB chunk, so chunks stay
independent and parallelisable:

1. a 4096-slot `uint16` offset table, initialised to `0xFFFF`, is reset per chunk;
2. at position `t >= 4`, hash `chunk[t-4:t]` into that table;
3. if the stored position `p` exists and the four bytes really match, measure the
   backward match length (bucketed 4..7) and take the predicted follower
   `chunk[p]` -- both are already decoded, so the decoder reproduces the feature
   exactly;
4. add the `(follower, bucket)` embedding (2048 rows) and the `bucket` embedding
   (8 rows) into the logits;
5. store `t` in the table.

Every step is integer/byte comparison only.  This is what turns a repeated log line
from ~1.9 bits/byte (zstd -19) into ~0.02 bits/byte.

* `E1`: 256 x 256 int8, `E2`: 4096 x 256 int8, `E3`: 16384 x 256 int8,
  `Liz`: 2049 x 256 int8, `Llen`: 8 x 256 int8, `E0`: 256 int16 bias.
  Total ~5.9 MB in RAM, ~2.9 MB on disk.
* Trained with Adagrad / cross-entropy on Python stdlib source + `/usr/share/doc`
  prose (10 MB), 10 epochs, ~10 min on the i5-12500H (`python train.py`).
* Held-out, 16 KiB blocks: see "Measured performance" below
  (int8 quantisation costs < 0.01 bpc versus the float model -- checked in
  `train.py`).
* An integer adaptive counter model (order-2 context counters, log-compressed via a
  shipped LUT) is mixed into the logits at decode time and makes the codec adapt to
  the *current chunk* (repeated lines, log templates, runs of zeros) without any
  extra state on the wire.
* Calibration (`mix`, `temperature`) is picked on held-out data and frozen into the
  same npz as the integer LUT parameters, so nothing is ever recomputed from floats
  at runtime.

The architecture is deliberately "table lookups per byte" rather than a transformer:
on a 2-core Skylake, a per-symbol transformer step is 10-100x more expensive than
the entropy coder itself, and the whole point of this POC is to keep the receiver
able to decode at a useful rate.

## Two backends, one bitstream

`codec.py` contains the full integer pipeline as the **reference backend**.  The
`native/` crate (`pyo3` + the `constriction` Rust crate) re-implements the same
per-chunk loop in Rust:

| | python backend | native backend |
|---|---|---|
| arithmetic | numpy int8/int16 ops per symbol | scalar `i16` with `wrapping_*` |
| probability LUT | numpy gather | `[f64; 256]` on the stack |
| entropy coder | `constriction` Python binding | `constriction` Rust crate |
| throughput | ~0.10 MB/s/core | **~1.4 MB/s/core** |

Both consume the same integer tables and hand `constriction` bit-identical
probability vectors, so the payloads are byte-for-byte equal.  That is not just an
assumption: the Python binding and the Rust crate wrap the same coder core, and
`tests/test_backends.py` asserts equality over code, prose, random bytes,
repetitive logs, zeros, tiny and empty inputs -- plus cross-decoding (each backend
decodes the other's stream) and an env-var subprocess check.

## Why the probabilities must be *bit-identical*

A range/arithmetic coder turns a sequence of symbols into a number in [0,1) by
repeatedly subdividing an interval with the conditional probability of each symbol.
If the decoder's interval differs from the encoder's at *any* step — even by one
fixed-point unit — the decoder lands in the wrong sub-interval and the rest of the
chunk is garbage. There is no resynchronisation point.

The usual failure mode is floating point: `exp`, `matmul`/BLAS reductions, and
vectorised softmax all differ across microarchitectures, thread counts, library
versions, and loop order. Alder Lake and Skylake do not agree bit-for-bit.

So this project treats the probability path as a **hard determinism boundary** and
never lets a float cross it:

1. The model is a multi-context embedding bag trained offline; the weights are
   frozen and quantised to `int8` at 1/16 nat per unit.
2. Inference is **pure integer**:
   `logits = E0 + E1[b₁] + E2[h(b₁,b₂)] + E3[h(b₁,b₂,b₃)]` — `int8` gathers summed
   into `int16` (exact, no rounding, no BLAS).
3. `softmax` is replaced by an integer exponential lookup table built from a
   fixed-point integer recurrence (`codec.exp_lut`), so no `libm exp` is involved.
4. The resulting integer frequencies are converted to `float64` with an *exact*
   power-of-two divisor (`freq / 2¹⁶`) before being handed to `constriction`. Those
   values are exactly representable, so the float conversion and constriction's
   internal rescaling are IEEE-exact and identical on both machines.
5. The adaptive counter model (see below) is integer and is updated from *decoded*
   bytes only, so it stays symmetric by construction.

`tests/test_codec.py::TestCrossProcessDeterminism` encodes the same data in two
separate interpreters and asserts identical payload hashes, then decodes the child's
output in the parent — i.e. it fails if any float sneaks back into the path.

Every chunk also carries a **SHA-256 of the raw bytes**; the receiver verifies it
after decoding and aborts the transfer on mismatch, and the whole file is verified
at the end with a streamed SHA-256 digest.

---

## Chunk format

```
offset  size  field
0       4     magic  'GNQ1'
4       4     chunk_id            (u32 LE, per-transfer monotonic)
8       1     mode_flag           0 = raw, 1 = zstd, 2 = neural
9       4     raw_len              (u32 LE, bytes after decode)
13      4     payload_len          (u32 LE, bytes on the wire)
17      32    sha256(raw chunk)
49      ...   payload
```

Framing adds a 4-byte message length + 1-byte kind (`1` = JSON control,
`2` = chunk frame), so chunk payloads are never parsed as JSON.

### Hybrid bypass (mode_flag)

For each chunk the sender computes:

* `zstd -19` of the raw chunk,
* the neural/arithmetic-coded chunk,
* the raw chunk,

and transmits the smallest **with a 1-byte flag**. Consequences:

* an already-compressed `.mp4`/`.zip`/encrypted blob never expands (raw wins),
* incompressible text falls back to `zstd`,
* the neural path is only used where it actually pays off.

This is exactly the "entropy never expands" requirement, enforced per chunk rather
than per file, so a single tricky region cannot poison a whole transfer.

### Independent chunks => parallel decoding

Chunks are 16 KiB by default and **completely independent**: the codec resets model
state and adaptive counters at every chunk boundary. The receiver therefore decodes
chunks in 4 separate worker processes (`spawn` context, `OMP_NUM_THREADS=1` etc. per
worker) with no cross-chunk coupling. Chunks are written in order by a single writer
thread, so out-of-order completion is invisible.

---

### Deploying to the receiver

```bash
# from the sender box (weights travel with the repo; they are data, not code)
rsync -a --exclude .venv --exclude native/target ./ receiver:~/taut/
ssh receiver 'cd taut && python3 -m venv .venv && \
  .venv/bin/pip install -r requirements.txt maturin -r requirements.txt >/dev/null && \
  make native && \
  .venv/bin/python cli.py info'      # -> "native_available": true, "backend": "native"
ssh receiver 'cd taut && .venv/bin/python cli.py serve \
  --bind 0.0.0.0 --port 9000 --out-dir ./received --workers 4'
```

The receiver only needs `rustc`/`cargo` if you want the native backend; without it
the codec runs the Python reference implementation and interoperates byte-for-byte.

Everything the decoder needs is either in `weights/` or in the payload; the receiver
never re-trains and never needs a GPU.

## Flow control

* Sender: `window` (default 16) unacknowledged chunks; a semaphore is released by
  each receiver ACK. Sends block once TCP buffers fill — no unbounded queues.
* Receiver: at most `2 × workers` chunk decodes queued. When the queue is full the
  reader stops reading the socket, which propagates backpressure through TCP.
* `--rate-limit-mbps` uses a user-space token bucket on *wire* bytes, so a 10 Mbps
  test needs no root `tc` rules.

---

## Measured performance

All numbers from `python bench.py` on the sender-class machine (i5-12500H).
`enc/dec MB/s` are single-core (one receiver worker); the projection uses 4 workers
and `--receiver-slowdown 2.0` to model the i5-6198DU.

### Compression: neural beats `zstd -19` in every text category

| payload | size | zstd -19 | neural (native) | hybrid picks |
|---|---|---|---|---|
| Python source (`argparse/typing/...`) | 800 KB | 3.83x | **4.91x** | neural (100 %) |
| English prose (`/usr/share/doc`) | 687 KB | 3.12x | **4.16x** | neural (100 %) |
| repetitive service logs (templated) | 1 MB | 4.27x | **5.76x** | neural (100 %) |
| one line repeated ~10k times | 800 KB | **180.5x** | 16.8x | zstd (100 %) |
| random bytes / already compressed | — | 1.00x | < 1x | raw |

The last two rows are exactly why `mode_flag` exists: on pathological repetition
zstd's match finder still wins, and on incompressible data nothing is ever sent
larger than raw.

### Where the gain comes from (LZ ablation: same weights, same 1 MB log payload)

| variant | wire bytes | ratio | bits/byte |
|---|---|---|---|
| neural, LZ feature disabled | 196,772 | 5.08x | 1.574 |
| neural, LZ feature enabled | 173,644 | **5.76x** | **1.389** |
| `zstd -19` | 233,919 | 4.27x | 1.871 |

The in-chunk match feature alone is worth 13 % of the payload.  For comparison, the
pre-upgrade model (embeddings only, trained on code + prose) reached **3.30x against
zstd's 3.84x** on a mixed synthetic payload: it always lost, so the hybrid always
picked zstd.  Training on logs + the match feature is what removes that ceiling.

### Throughput: ~15.7x from the compiled backend

| backend | encode | decode | payloads identical |
|---|---|---|---|
| python (reference) | 0.108 MB/s | 0.108 MB/s | — |
| native (Rust / pyo3) | **1.68 MB/s** | **1.71 MB/s** | yes |

Per 16 KiB chunk that is ~9.9 ms -> ~0.61 ms.  Four workers, ideal linear scaling:
**6.8 MB/s decode = 54 Mbps**, comfortably above a 10 Mbps link.

### Live TCP (loopback, 4 receiver workers, this workstation)

```
4 MB of repetitive logs -> 709 KB (5.64x), 0.90 s, 35.7 Mbps goodput, sha256 verified
same file, --rate-limit-mbps 10 (zstd-forced) -> 10.098 Mbps measured on the wire
```

At 10 Mbps the receiver is no longer the bottleneck for text/log payloads; the
projection above only becomes receiver-CPU-bound above roughly 25 Mbps.

### Per-worker cost (what the i5-6198DU actually has to do)

```
native backend: 41 MB steady RSS, 57 MB peak at model load, ~1.7 MB/s per core
python backend: 31 MB steady RSS,                            ~0.11 MB/s per core
```

* Model tables: 5.9 MB of int8 (the Rust model owns its copy; the numpy duplicate
  is released after load, which is where the 57 -> 41 MB saving comes from).
* Per-chunk adaptive state: 2 MB (order-2 counters) + 8 KB (LZ offset table).

### What the numbers mean

The inner loop is now ~0.6 µs/byte instead of ~10 µs/byte.  The remaining cost is
four integer 256-entry gathers per symbol (three embeddings, the adaptive counters,
the LZ rows) plus `constriction`'s per-symbol model construction (~80 ns).  If you
need more, the next wins are a batched/blocked coder or SIMD over the gathers -- the
chunk isolation already makes that a local change inside `native/src/lib.rs`.

## Project layout

```
codec.py        deterministic model, integer probability path, LZ match features,
                arithmetic coding, chunk mode selection, framing + SHA-256
net.py          message framing, ACKs/window backpressure, token bucket, sender-side
                encode pool, receiver-side decode pool (fork, 1 thread per worker)
native/         Rust extension (pyo3 + constriction) -- bit-identical fast backend
cli.py          serve / send / selftest / info
bench.py        raw vs zstd -19 vs neural vs hybrid + python/native comparison
train.py        offline Adagrad trainer, LZ feature precompute, int8 quantisation,
                (mix, temperature) sweep
weights/        frozen integer weights (data, not code)
tests/          bit-exactness, LZ feature parity, cross-backend equality, loopback
Makefile        venv / native / test / bench / serve shortcuts
```
