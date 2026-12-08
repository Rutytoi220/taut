//! `goodnet_native` -- the compiled backend for `codec.py`.
//!
//! This is a line-by-line port of the integer pipeline in `codec.py`:
//!
//! * multi-context embedding bag: `E0 + E1[b1] + E2[h2] + E3[h3]`
//! * PAQ-style in-chunk LZ match features (`Liz`/`Llen`)
//! * integer adaptive counters mixed through the shipped log2 LUT
//! * integer exponential LUT -> exact `freq / 2^16` float64 probabilities
//! * `constriction`'s range coder (the same crate the Python binding wraps)
//!
//! Bit-exactness with the Python backend is a hard requirement: every arithmetic
//! operation here is `i16` wrapping arithmetic on the same integer tables, and the
//! probability vectors handed to `constriction` are bit-identical, so the produced
//! payloads are byte-for-byte identical (`tests/test_backends.py`).

use constriction::stream::{
    model::DefaultContiguousCategoricalEntropyModel as Cat,
    queue::{RangeDecoder, RangeEncoder},
    Decode, Encode,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const EXP_LUT_LEN: usize = 4096;
const LZ_TABLE_SIZE: usize = 1 << 12;
const LZ_EMPTY: u16 = 0xFFFF;
const LZ_MIN_LEN: usize = 4;
const LZ_MAX_LEN: usize = 7;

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

/// Mirror of `codec.exp_lut`: pure-integer fixed-point recurrence.
fn make_prob_lut(step_q20: u64) -> Vec<f64> {
    let mut out = Vec::with_capacity(EXP_LUT_LEN);
    let mut v: u64 = 1 << 16;
    for _ in 0..EXP_LUT_LEN {
        out.push((if v > 1 { v } else { 1 }) as f64 / 65536.0);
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
    t_lz: Vec<i8>,     // (1 + 256*8, 256)  row 0 == "no match"
    t_len: Vec<i8>,    // (8, 256)
    count_lut: Vec<i16>,
    prob_lut: Vec<f64>,
    n2: usize,
    n2_mask: usize,
    n3_mask: usize,
    count_max: u16,
    count_limit: usize,
}

#[pymethods]
impl Model {
    #[new]
    #[pyo3(signature = (t0, t1, t2, t3, t_lz, t_len, count_lut, exp_step_q20,
                        n2, n3, count_dtype, count_limit))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        t0: Vec<u8>,
        t1: Vec<u8>,
        t2: Vec<u8>,
        t3: Vec<u8>,
        t_lz: Vec<u8>,
        t_len: Vec<u8>,
        count_lut: Vec<u8>,
        exp_step_q20: u64,
        n2: usize,
        n3: usize,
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
        expect(t0.len(), 256 * 2, "t0")?;
        expect(t1.len(), 256 * 256, "t1")?;
        expect(t2.len(), n2 * 256, "t2")?;
        expect(t3.len(), n3 * 256, "t3")?;
        if !t_lz.is_empty() {
            expect(t_lz.len(), (1 + 256 * 8) * 256, "t_lz")?;
        }
        if !t_len.is_empty() {
            expect(t_len.len(), 8 * 256, "t_len")?;
        }
        if n2 == 0 || n2 & (n2 - 1) != 0 {
            return Err(PyValueError::new_err("n2 must be a power of two"));
        }
        if n3 == 0 || n3 & (n3 - 1) != 0 {
            return Err(PyValueError::new_err("n3 must be a power of two"));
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

        Ok(Model {
            t0: unpack_i16(&t0),
            t1: unpack_i8(&t1),
            t2: unpack_i8(&t2),
            t3: unpack_i8(&t3),
            t_lz: unpack_i8(&t_lz),
            t_len: unpack_i8(&t_len),
            count_lut: lut,
            prob_lut: make_prob_lut(exp_step_q20),
            n2,
            n2_mask: n2 - 1,
            n3_mask: n3 - 1,
            count_max,
            count_limit,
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
        let mut probs = [0f64; 256];
        let mut enc: RangeEncoder<u32, u64> = RangeEncoder::new();
        let (mut b1, mut b2, mut b3) = (0usize, 0usize, 0usize);

        for i in 0..n {
            let y = data[i] as usize;
            let (h2, h3) = self.context(b1, b2, b3);

            self.add_static(h2, h3, b1, &mut logits);
            if has_lz && i >= LZ_MIN_LEN {
                self.add_lz(data, i, &mut lz_tab, &mut logits);
            }
            self.add_counters(h2, &counts, &mut logits);
            self.quantize(&logits, &mut probs);

            let model = Cat::from_floating_point_probabilities_fast(&probs[..], None).unwrap();
            enc.encode_symbol(y, &model).unwrap();

            let slot = &mut counts[h2 * 256 + y];
            if *slot < self.count_max {
                *slot += 1;
            }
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
        let mut probs = [0f64; 256];
        let mut out = vec![0u8; n];
        let (mut b1, mut b2, mut b3) = (0usize, 0usize, 0usize);

        for i in 0..n {
            let (h2, h3) = self.context(b1, b2, b3);

            self.add_static(h2, h3, b1, &mut logits);
            if has_lz && i >= LZ_MIN_LEN {
                self.add_lz(&out, i, &mut lz_tab, &mut logits);
            }
            self.add_counters(h2, &counts, &mut logits);
            self.quantize(&logits, &mut probs);

            let model = Cat::from_floating_point_probabilities_fast(&probs[..], None).unwrap();
            let y = dec
                .decode_symbol(&model)
                .map_err(|e| PyValueError::new_err(format!("decode failed: {e:?}")))?;
            out[i] = y as u8;

            let slot = &mut counts[h2 * 256 + y];
            if *slot < self.count_max {
                *slot += 1;
            }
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

    /// `E0 + E1[b1] + E2[h2] + E3[h3]`, exact `i16` wrapping arithmetic.
    #[inline(always)]
    fn add_static(&self, h2: usize, h3: usize, b1: usize, logits: &mut [i16; 256]) {
        let base1 = b1 * 256;
        let base2 = h2 * 256;
        let base3 = h3 * 256;
        for j in 0..256 {
            logits[j] = self.t0[j]
                .wrapping_add(self.t1[base1 + j] as i16)
                .wrapping_add(self.t2[base2 + j] as i16)
                .wrapping_add(self.t3[base3 + j] as i16);
        }
    }

    /// PAQ-style match feature, identical to `codec`'s inline block.
    #[inline(always)]
    fn add_lz(&self, data: &[u8], i: usize, tab: &mut [u16], logits: &mut [i16; 256]) {
        let h = ((data[i - 4] as u32).wrapping_mul(0xC2B2_AE35)
            ^ (data[i - 3] as u32).wrapping_mul(0x27D4_EB2F)
            ^ (data[i - 2] as u32).wrapping_mul(0x1656_67B1)
            ^ (data[i - 1] as u32).wrapping_mul(0x9E37_79B1)) as usize
            & (LZ_TABLE_SIZE - 1);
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
            let base = (1 + data[p] as usize * 8 + m) * 256;
            for j in 0..256 {
                logits[j] = logits[j].wrapping_add(self.t_lz[base + j] as i16);
            }
            let base = m * 256;
            for j in 0..256 {
                logits[j] = logits[j].wrapping_add(self.t_len[base + j] as i16);
            }
        }
        if i < LZ_EMPTY as usize {
            tab[h] = i as u16;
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

    #[inline(always)]
    fn quantize(&self, logits: &[i16; 256], probs: &mut [f64; 256]) {
        let mut mx = logits[0];
        for &v in logits.iter() {
            if v > mx {
                mx = v;
            }
        }
        let mx = mx as i32;
        let cap = EXP_LUT_LEN as i32 - 1;
        for j in 0..256 {
            let idx = (mx - logits[j] as i32).min(cap) as usize;
            probs[j] = self.prob_lut[idx];
        }
    }
}

#[pymodule]
fn goodnet_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Model>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
