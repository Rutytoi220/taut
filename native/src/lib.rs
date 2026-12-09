//! `goodnet_native` -- the compiled backend for `codec.py`.
//!
//! A line-by-line port of the integer pipeline in `codec.py`:
//!
//! * multi-context embedding bag: `E0 + E1[b1] + E2[h2] + E3[h3] + E4[h4] + Ew[word]`
//! * PAQ-style in-chunk LZ match features (`Liz`/`Llen`)
//! * integer adaptive counters mixed through the shipped log2 LUT
//! * integer exponential LUT -> **integer frequencies normalised to 2^16**
//! * an **integer CDF** at constriction's 24-bit precision, fed to constriction's
//!   entropy coder without any floating-point arithmetic
//!
//! Bit-exactness with the Python backend is a hard requirement.  The trick that
//! makes it work: `codec.py` normalises the frequency vector so it sums to exactly
//! 2^16, which makes `constriction`'s *float* quantisation in the Python backend
//! exact -- and equal to this integer expression:
//!
//! ```text
//! cdf[i] = (P_i << 8) - ((P_i + 255) >> 8) + i        (P_i = prefix sum, 2^24 total)
//! ```
//!
//! Both backends therefore produce byte-identical payloads (`tests/test_backends.py`).
//!
//! The 256-entry passes (embedding accumulation over eight int8 rows, and the
//! LUT gather) have explicit AVX2 implementations, selected at runtime with
//! `is_x86_feature_detected!`; a scalar path is always available (and can be forced
//! with `GOODNET_SIMD=off` for parity testing).

use constriction::stream::{
    model::DefaultContiguousCategoricalEntropyModel as Cat,
    queue::{RangeDecoder, RangeEncoder},
    Decode, Encode,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const EXP_LUT_LEN: usize = 4096;
const FREQ_ONE: u64 = 1 << 16;
const LZ_TABLE_SIZE: usize = 1 << 12;
const LZ_EMPTY: u16 = 0xFFFF;
const LZ_MIN_LEN: usize = 4;
const LZ_MAX_LEN: usize = 7;
const ZERO_ROW: [i8; 256] = [0i8; 256];

#[inline(always)]
fn unpack_i16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[inline(always)]
fn unpack_i8(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

/// Mirror of `codec.exp_lut`: pure-integer fixed-point recurrence (frequencies).
fn make_freq_lut(step_q20: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(EXP_LUT_LEN);
    let mut v: u64 = 1 << 16;
    for _ in 0..EXP_LUT_LEN {
        out.push((if v > 1 { v } else { 1 }) as u32);
        v = (v * step_q20) >> 20;
    }
    out
}

#[pyclass(module = "goodnet_native")]
pub struct Model {
    t0: Vec<i16>,      // (256,)
    t1: Vec<i8>,       // (256, 256)
    t2: Vec<i8>,       // (n2, 256)
    t3: Vec<i8>,       // (n3, 256)
    t4: Vec<i8>,       // (n4, 256)      empty -> disabled
    t_word: Vec<i8>,   // (nw, 256)      empty -> disabled
    t_lz: Vec<i8>,     // (1 + 256*8, 256)  row 0 == "no match"
    t_len: Vec<i8>,    // (8, 256)
    count_lut: Vec<i16>,
    freq_lut: Vec<u32>,
    n2: usize,
    n2_mask: usize,
    n3_mask: usize,
    n4_mask: usize,
    nw_mask: usize,
    count_max: u16,
    count_limit: usize,
    use_avx2: bool,
}

#[pymethods]
impl Model {
    #[new]
    #[pyo3(signature = (t0, t1, t2, t3, t4, t_word, t_lz, t_len, count_lut,
                        exp_step_q20, n2, n3, n4, n_word, count_dtype, count_limit))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        t0: Vec<u8>,
        t1: Vec<u8>,
        t2: Vec<u8>,
        t3: Vec<u8>,
        t4: Vec<u8>,
        t_word: Vec<u8>,
        t_lz: Vec<u8>,
        t_len: Vec<u8>,
        count_lut: Vec<u8>,
        exp_step_q20: u64,
        n2: usize,
        n3: usize,
        n4: usize,
        n_word: usize,
        count_dtype: &str,
        count_limit: usize,
    ) -> PyResult<Self> {
        let expect = |actual: usize, want: usize, what: &str| -> PyResult<()> {
            if actual != want {
                Err(PyValueError::new_err(format!(
                    "{what}: expected {want} bytes, got {actual}"
                )))
            } else {
                Ok(())
            }
        };
        let pow2 = |n: usize, what: &str| -> PyResult<()> {
            if n == 0 || n & (n - 1) != 0 {
                Err(PyValueError::new_err(format!("{what} must be a power of two")))
            } else {
                Ok(())
            }
        };
        expect(t0.len(), 256 * 2, "t0")?;
        expect(t1.len(), 256 * 256, "t1")?;
        expect(t2.len(), n2 * 256, "t2")?;
        expect(t3.len(), n3 * 256, "t3")?;
        pow2(n2, "n2")?;
        pow2(n3, "n3")?;
        if n4 != 0 {
            pow2(n4, "n4")?;
            expect(t4.len(), n4 * 256, "t4")?;
        }
        if n_word != 0 {
            pow2(n_word, "n_word")?;
            expect(t_word.len(), n_word * 256, "t_word")?;
        }
        if !t_lz.is_empty() {
            expect(t_lz.len(), (1 + 256 * 8) * 256, "t_lz")?;
        }
        if !t_len.is_empty() {
            expect(t_len.len(), 8 * 256, "t_len")?;
        }
        if n2 > count_limit {
            return Err(PyValueError::new_err("n2 must be <= count_limit"));
        }
        let lut = unpack_i16(&count_lut);
        if lut.len() < 2 {
            return Err(PyValueError::new_err("count_lut too short"));
        }
        let cap = if count_dtype == "uint8" { 255u64 } else { 65535u64 };
        let count_max = ((lut.len() as u64 - 1).min(cap)) as u16;

        let use_avx2 = std::env::var("GOODNET_SIMD").map(|v| v != "off").unwrap_or(true)
            && is_x86_feature_detected!("avx2");

        Ok(Model {
            t0: unpack_i16(&t0),
            t1: unpack_i8(&t1),
            t2: unpack_i8(&t2),
            t3: unpack_i8(&t3),
            t4: unpack_i8(&t4),
            t_word: unpack_i8(&t_word),
            t_lz: unpack_i8(&t_lz),
            t_len: unpack_i8(&t_len),
            count_lut: lut,
            freq_lut: make_freq_lut(exp_step_q20),
            n2,
            n2_mask: n2 - 1,
            n3_mask: n3 - 1,
            n4_mask: n4.saturating_sub(1),
            nw_mask: n_word.saturating_sub(1),
            count_max,
            count_limit,
            use_avx2,
        })
    }

    /// Compress one independent chunk (16 KiB blocks on the wire).
    fn encode(&self, data: &[u8]) -> Vec<u8> {
        let n = data.len();
        if n == 0 {
            return Vec::new();
        }
        let has_lz = !self.t_lz.is_empty();
        let mut counts = vec![0u16; self.n2 * 256];
        let mut lz_tab = vec![LZ_EMPTY; LZ_TABLE_SIZE];
        let mut logits = [0i16; 256];
        let mut freqs = [0u32; 256];
        let mut deltas = [0u32; 256];
        let mut enc: RangeEncoder<u32, u64> = RangeEncoder::new();
        let (mut b1, mut b2, mut b3, mut b4) = (0usize, 0usize, 0usize, 0usize);
        let mut word_hash: u32 = 0x811C_9DC5;

        for i in 0..n {
            let y = data[i] as usize;
            let (h2, h3) = self.context(b1, b2, b3);
            let mut rows: [&[i8]; 7] = [&ZERO_ROW; 7];
            rows[0] = &self.t1[b1 * 256..b1 * 256 + 256];
            rows[1] = &self.t2[h2 * 256..h2 * 256 + 256];
            rows[2] = &self.t3[h3 * 256..h3 * 256 + 256];
            if !self.t4.is_empty() && i >= 4 {
                let h4 = ((b1 as u32).wrapping_mul(0x9E37_79B1)
                    ^ (b2 as u32).wrapping_mul(0x85EB_CA6B)
                    ^ (b3 as u32).wrapping_mul(0xC2B2_AE35)
                    ^ (b4 as u32).wrapping_mul(0x27D4_EB2F)) as usize
                    & self.n4_mask;
                rows[3] = &self.t4[h4 * 256..h4 * 256 + 256];
            }
            if !self.t_word.is_empty() {
                let w = (word_hash as usize) & self.nw_mask;
                rows[4] = &self.t_word[w * 256..w * 256 + 256];
            }
            if has_lz && i >= LZ_MIN_LEN {
                // Updates the offset table too (i >= 4 only, like the Python loop).
                self.lz_rows(data, i, &mut lz_tab, &mut rows);
            }

            self.accumulate(&mut logits, &rows);
            self.add_counters(h2, &counts, &mut logits);
            self.quantize(&logits, &mut freqs);
            self.cdf_deltas(&freqs, &mut deltas);

            let model = Cat::from_nonzero_fixed_point_probabilities(&deltas[..], false).unwrap();
            enc.encode_symbol(y, &model).unwrap();

            let slot = &mut counts[h2 * 256 + y];
            if *slot < self.count_max {
                *slot += 1;
            }
            word_hash = fnv_fold(word_hash, y as u8);
            b4 = b3;
            b3 = b2;
            b2 = b1;
            b1 = y;
        }

        let words = enc.into_compressed().unwrap();
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    /// Decompress `n` symbols from one chunk payload.
    fn decode(&self, payload: &[u8], n: usize) -> PyResult<Vec<u8>> {
        if n == 0 {
            return Ok(Vec::new());
        }
        if payload.len() % 4 != 0 {
            return Err(PyValueError::new_err("payload length must be a multiple of 4"));
        }
        let mut words = Vec::with_capacity(payload.len() / 4);
        for c in payload.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        let mut dec: RangeDecoder<u32, u64, _> = RangeDecoder::from_compressed(&words[..])
            .map_err(|e| PyValueError::new_err(format!("bad payload: {e:?}")))?;

        let has_lz = !self.t_lz.is_empty();
        let mut counts = vec![0u16; self.n2 * 256];
        let mut lz_tab = vec![LZ_EMPTY; LZ_TABLE_SIZE];
        let mut logits = [0i16; 256];
        let mut freqs = [0u32; 256];
        let mut deltas = [0u32; 256];
        let mut out = vec![0u8; n];
        let (mut b1, mut b2, mut b3, mut b4) = (0usize, 0usize, 0usize, 0usize);
        let mut word_hash: u32 = 0x811C_9DC5;

        for i in 0..n {
            let (h2, h3) = self.context(b1, b2, b3);
            let mut rows: [&[i8]; 7] = [&ZERO_ROW; 7];
            rows[0] = &self.t1[b1 * 256..b1 * 256 + 256];
            rows[1] = &self.t2[h2 * 256..h2 * 256 + 256];
            rows[2] = &self.t3[h3 * 256..h3 * 256 + 256];
            if !self.t4.is_empty() && i >= 4 {
                let h4 = ((b1 as u32).wrapping_mul(0x9E37_79B1)
                    ^ (b2 as u32).wrapping_mul(0x85EB_CA6B)
                    ^ (b3 as u32).wrapping_mul(0xC2B2_AE35)
                    ^ (b4 as u32).wrapping_mul(0x27D4_EB2F)) as usize
                    & self.n4_mask;
                rows[3] = &self.t4[h4 * 256..h4 * 256 + 256];
            }
            if !self.t_word.is_empty() {
                let w = (word_hash as usize) & self.nw_mask;
                rows[4] = &self.t_word[w * 256..w * 256 + 256];
            }
            if has_lz && i >= LZ_MIN_LEN {
                self.lz_rows(&out, i, &mut lz_tab, &mut rows);
            }

            self.accumulate(&mut logits, &rows);
            self.add_counters(h2, &counts, &mut logits);
            self.quantize(&logits, &mut freqs);
            self.cdf_deltas(&freqs, &mut deltas);

            let model = Cat::from_nonzero_fixed_point_probabilities(&deltas[..], false).unwrap();
            let y = dec
                .decode_symbol(&model)
                .map_err(|e| PyValueError::new_err(format!("decode failed: {e:?}")))?;
            out[i] = y as u8;

            let slot = &mut counts[h2 * 256 + y];
            if *slot < self.count_max {
                *slot += 1;
            }
            word_hash = fnv_fold(word_hash, y as u8);
            b4 = b3;
            b3 = b2;
            b2 = b1;
            b1 = y;
        }
        Ok(out)
    }

    #[getter]
    fn count_limit(&self) -> usize {
        self.count_limit
    }

    #[getter]
    fn backend(&self) -> &'static str {
        "native"
    }

    #[getter]
    fn simd(&self) -> &'static str {
        if self.use_avx2 {
            "avx2"
        } else {
            "scalar"
        }
    }
}

/// FNV-1a over the current `[A-Za-z0-9_]` token, reset on any delimiter.
#[inline(always)]
fn fnv_fold(h: u32, b: u8) -> u32 {
    let is_word = b == b'_'
        || b.is_ascii_digit()
        || b.is_ascii_uppercase()
        || b.is_ascii_lowercase();
    if is_word {
        (h ^ b as u32).wrapping_mul(0x0100_0193)
    } else {
        0x811C_9DC5
    }
}

/// Hash of the last four bytes, folded to the 4096-slot match table.
#[inline(always)]
fn lz_hash(data: &[u8], i: usize) -> usize {
    ((data[i - 4] as u32).wrapping_mul(0xC2B2_AE35)
        ^ (data[i - 3] as u32).wrapping_mul(0x27D4_EB2F)
        ^ (data[i - 2] as u32).wrapping_mul(0x1656_67B1)
        ^ (data[i - 1] as u32).wrapping_mul(0x9E37_79B1)) as usize
        & (LZ_TABLE_SIZE - 1)
}

impl Model {
    #[inline(always)]
    fn context(&self, b1: usize, b2: usize, b3: usize) -> (usize, usize) {
        let h2 = (((b1 as u32).wrapping_mul(0x9E37_79B1))
            ^ ((b2 as u32).wrapping_mul(0x85EB_CA6B))) as usize
            & self.n2_mask;
        let h3 = (((b1 as u32).wrapping_mul(0xC2B2_AE35))
            ^ ((b2 as u32).wrapping_mul(0x27D4_EB2F))
            ^ ((b3 as u32).wrapping_mul(0x1656_67B1))) as usize
            & self.n3_mask;
        (h2, h3)
    }

    /// PAQ-style match feature; fills the two optional int8 rows.
    #[inline(always)]
    fn lz_rows<'a>(&'a self, data: &[u8], i: usize, tab: &mut [u16],
                  rows: &mut [&'a [i8]; 7]) {
        let h = lz_hash(data, i);
        let p = tab[h] as usize;
        if p != LZ_EMPTY as usize
            && data[p - 4] == data[i - 4]
            && data[p - 3] == data[i - 3]
            && data[p - 2] == data[i - 2]
            && data[p - 1] == data[i - 1]
        {
            let mut m = LZ_MIN_LEN;
            while m < LZ_MAX_LEN && p >= m + 2 && i >= m + 2 && data[p - m - 1] == data[i - m - 1]
            {
                m += 1;
            }
            let row = 1 + data[p] as usize * 8 + m;
            rows[5] = &self.t_lz[row * 256..row * 256 + 256];
            rows[6] = &self.t_len[m * 256..m * 256 + 256];
        }
        if i < LZ_EMPTY as usize {
            tab[h] = i as u16;
        }
    }

    /// `E0 + sum(rows)` in exact i16 wrapping arithmetic.
    #[inline(always)]
    fn accumulate(&self, logits: &mut [i16; 256], rows: &[&[i8]; 7]) {
        if self.use_avx2 {
            // SAFETY: `use_avx2` is only true when the CPU reports AVX2.
            unsafe { accumulate_avx2(logits, &self.t0, rows) }
        } else {
            accumulate_scalar(logits, &self.t0, rows)
        }
    }

    /// Adaptive order-2 counters (already log-compressed in `count_lut`).
    #[inline(always)]
    fn add_counters(&self, h2: usize, counts: &[u16], logits: &mut [i16; 256]) {
        let base = h2 * 256;
        for j in 0..256 {
            logits[j] = logits[j].wrapping_add(self.count_lut[counts[base + j] as usize]);
        }
    }

    /// Integer exp LUT: `freq = lut[max(logits) - logits]` (clamped).
    #[inline(always)]
    fn quantize(&self, logits: &[i16; 256], freqs: &mut [u32; 256]) {
        let mut mx = i16::MIN;
        for &v in logits.iter() {
            if v > mx {
                mx = v;
            }
        }
        if self.use_avx2 {
            // SAFETY: `use_avx2` is only true when the CPU reports AVX2.
            unsafe { quantize_avx2(logits, mx, &self.freq_lut, freqs) }
        } else {
            let mx = mx as i32;
            for j in 0..256 {
                let idx = (mx - logits[j] as i32).min(EXP_LUT_LEN as i32 - 1) as usize;
                freqs[j] = self.freq_lut[idx];
            }
        }
    }

    /// Integer normalisation to 2^16 and the 24-bit CDF deltas constriction needs.
    ///
    /// `deltas[i] = cdf[i+1] - cdf[i]` with
    /// `cdf[i] = (P_i << 8) - ((P_i + 255) >> 8) + i`, which is exactly what the
    /// Python backend's float quantisation produces once the probabilities sum to
    /// one (see the module docs).
    #[inline(always)]
    fn cdf_deltas(&self, freqs: &[u32; 256], deltas: &mut [u32; 256]) {
        let mut total: u64 = 0;
        for &f in freqs.iter() {
            total += f as u64;
        }
        let recip: u32 = ((1u64 << 32) / total) as u32;

        let mut norm = [0u32; 256];
        let mut sum: u64;
        let mut argmax = 0usize;
        let mut best = 0u32;
        if self.use_avx2 {
            // SAFETY: `use_avx2` is only true when the CPU reports AVX2.
            sum = unsafe { normalize_avx2(freqs, recip, &mut norm) };
        } else {
            sum = 0;
            for j in 0..256 {
                let mut v = ((freqs[j] as u64 * recip as u64) >> 16) as u32;
                if v == 0 {
                    v = 1;
                }
                norm[j] = v;
                sum += v as u64;
            }
        }
        for j in 0..256 {
            if norm[j] > best {
                best = norm[j];
                argmax = j;
            }
        }

        // Fix the rounding residual (deterministic: the first maximum, matching
        // numpy.argmax in the Python backend).  A negative residual (clamping small
        // symbols to 1 overshot) is taken back from symbols that have room, in index
        // order -- identical to `codec.normalize_freqs`.
        let resid = FREQ_ONE as i64 - sum as i64;
        if resid >= 0 {
            norm[argmax] += resid as u32;
        } else {
            let mut need = (-resid) as u32;
            for j in 0..256 {
                let room = norm[j] - 1;
                let take = room.min(need);
                norm[j] -= take;
                need -= take;
                if need == 0 {
                    break;
                }
            }
        }

        if self.use_avx2 {
            // SAFETY: as above.
            unsafe { cdf_from_norm_avx2(&norm, deltas) }
        } else {
            cdf_from_norm_scalar(&norm, deltas)
        }
    }
}

// ---------------------------------------------------------------- SIMD kernels --
#[inline(always)]
fn accumulate_scalar(logits: &mut [i16; 256], t0: &[i16], rows: &[&[i8]; 7]) {
    for j in 0..256 {
        let mut v = t0[j];
        for r in rows {
            v = v.wrapping_add(r[j] as i16);
        }
        logits[j] = v;
    }
}

/// AVX2: 16 int8 -> 16 int16 per instruction, eight rows accumulated in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_avx2(logits: &mut [i16; 256], t0: &[i16], rows: &[&[i8]; 7]) {
    use std::arch::x86_64::*;
    let mut j = 0usize;
    while j < 256 {
        let mut acc = _mm256_loadu_si256(t0.as_ptr().add(j) as *const __m256i);
        for r in rows {
            let bytes = _mm_loadu_si128(r.as_ptr().add(j) as *const __m128i);
            acc = _mm256_add_epi16(acc, _mm256_cvtepi8_epi16(bytes));
        }
        _mm256_storeu_si256(logits.as_mut_ptr().add(j) as *mut __m256i, acc);
        j += 16;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn accumulate_avx2(logits: &mut [i16; 256], t0: &[i16], rows: &[&[i8]; 7]) {
    accumulate_scalar(logits, t0, rows)
}

/// AVX2: 8 logit deltas + LUT gather per instruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(logits: &[i16; 256], mx: i16, freq_lut: &[u32], freqs: &mut [u32; 256]) {
    use std::arch::x86_64::*;
    let mxv = _mm256_set1_epi32(mx as i32);
    let cap = _mm256_set1_epi32(EXP_LUT_LEN as i32 - 1);
    let base = freq_lut.as_ptr() as *const i32;
    let mut j = 0usize;
    while j < 256 {
        let l16 = _mm_loadu_si128(logits.as_ptr().add(j) as *const __m128i);
        let l32 = _mm256_cvtepi16_epi32(l16);
        let d = _mm256_min_epi32(_mm256_sub_epi32(mxv, l32), cap);
        let g = _mm256_i32gather_epi32(base, d, 4);
        _mm256_storeu_si256(freqs.as_mut_ptr().add(j) as *mut __m256i, g);
        j += 8;
    }
}

/// cdf[i] = (P_i << 8) - ((P_i + 255) >> 8) + i, deltas[i] = cdf[i+1] - cdf[i].
#[inline(always)]
fn cdf_from_norm_scalar(norm: &[u32; 256], deltas: &mut [u32; 256]) {
    let mut p: u32 = 0;
    let mut prev: u32 = 0;
    for j in 0..256 {
        p += norm[j];
        let c = (p << 8) - ((p + 255) >> 8) + (j as u32 + 1);
        deltas[j] = c - prev;
        prev = c;
    }
}

/// AVX2 normalisation: `max(1, (freq * recip) >> 16)`, returning the sum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_avx2(freqs: &[u32; 256], recip: u32, norm: &mut [u32; 256]) -> u64 {
    use std::arch::x86_64::*;
    let rv = _mm256_set1_epi64x(recip as i64);
    let ones = _mm256_set1_epi32(1);
    let mut acc = _mm256_setzero_si256();
    let mut j = 0usize;
    while j < 256 {
        let v = _mm256_loadu_si256(freqs.as_ptr().add(j) as *const __m256i);
        // 32x32 -> 64 multiply for even/odd 32-bit lanes, then shift back to 32 bits.
        let even = _mm256_srli_epi64::<16>(_mm256_mul_epu32(v, rv));
        let odd = _mm256_srli_epi64::<16>(_mm256_mul_epu32(_mm256_srli_epi64::<32>(v), rv));
        let packed = _mm256_blend_epi32::<0b1010_1010>(even, _mm256_slli_epi64::<32>(odd));
        let out = _mm256_max_epu32(packed, ones);
        _mm256_storeu_si256(norm.as_mut_ptr().add(j) as *mut __m256i, out);
        acc = _mm256_add_epi32(acc, out);
        j += 8;
    }
    // horizontal sum of the 8 x u32 accumulators
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256::<1>(acc);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0b01_00_11_10>(s128));
    let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32::<0b00_01_00_01>(s64));
    _mm_cvtsi128_si32(s32) as u32 as u64
}

/// AVX2 CDF: 8-lane prefix sum (Hillis-Steele + 128-bit lane carry) then the
/// fixed-point formula, all exact integer arithmetic.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cdf_from_norm_avx2(norm: &[u32; 256], deltas: &mut [u32; 256]) {
    use std::arch::x86_64::*;
    let mut carry: u32 = 0;          // running total P_j
    let mut last_c: u32 = 0;         // c_{j-1}
    let rot: __m256i = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    let mut j = 0usize;
    while j < 256 {
        let v = _mm256_loadu_si256(norm.as_ptr().add(j) as *const __m256i);
        let mut pfx = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
        pfx = _mm256_add_epi32(pfx, _mm256_slli_si256::<8>(pfx));
        // add the low 128-bit half's total to the high half
        let lo = _mm256_castsi256_si128(pfx);
        let lo_total = _mm_shuffle_epi32::<0b11_11_11_11>(lo);
        let hi = _mm_add_epi32(_mm256_extracti128_si256::<1>(pfx), lo_total);
        pfx = _mm256_inserti128_si256::<1>(pfx, hi);
        // add the running carry (P before this block)
        pfx = _mm256_add_epi32(pfx, _mm256_set1_epi32(carry as i32));

        let idx = _mm256_setr_epi32(j as i32 + 1, j as i32 + 2, j as i32 + 3, j as i32 + 4,
                                    j as i32 + 5, j as i32 + 6, j as i32 + 7, j as i32 + 8);
        let c = _mm256_add_epi32(
            _mm256_sub_epi32(_mm256_slli_epi32::<8>(pfx),
                             _mm256_srli_epi32::<8>(_mm256_add_epi32(pfx, _mm256_set1_epi32(255)))),
            idx,
        );
        // prev lane values: [last_c, c0, c1, ..., c6]
        let perm = _mm256_permutevar8x32_epi32(c, rot);
        let prev = _mm256_blend_epi32::<0b0000_0001>(perm, _mm256_set1_epi32(last_c as i32));
        _mm256_storeu_si256(deltas.as_mut_ptr().add(j) as *mut __m256i,
                            _mm256_sub_epi32(c, prev));

        carry = _mm256_extract_epi32::<7>(pfx) as u32;
        last_c = _mm256_extract_epi32::<7>(c) as u32;
        j += 8;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn normalize_avx2(_freqs: &[u32; 256], _recip: u32, _norm: &mut [u32; 256]) -> u64 {
    unreachable!()
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn cdf_from_norm_avx2(norm: &[u32; 256], deltas: &mut [u32; 256]) {
    cdf_from_norm_scalar(norm, deltas)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn quantize_avx2(logits: &[i16; 256], mx: i16, freq_lut: &[u32], freqs: &mut [u32; 256]) {
    let mx = mx as i32;
    for j in 0..256 {
        let idx = (mx - logits[j] as i32).min(EXP_LUT_LEN as i32 - 1) as usize;
        freqs[j] = freq_lut[idx];
    }
}

#[pymodule]
fn goodnet_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
