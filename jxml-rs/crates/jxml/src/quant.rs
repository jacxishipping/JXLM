//! Weight dequantization for the GGML block formats the OLMoE engine uses.
//!
//! Each format stores blocks of weights with a per-block scale. The
//! dequantizers below follow the reference `ggml` layout of each block.

use crate::gguf::GgmlType;

fn f16(b: u16) -> f32 {
    half_to_f32(b)
}

pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | (((127 - 15 + e + 1) as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn f32le(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Dequantize `n` weights of `ty` from `src` into `dst`.
pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    use GgmlType::*;
    match ty {
        F32 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = f32le(src, i * 4);
            }
        }
        F16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = f16(u16le(src, i * 2));
            }
        }
        Bf16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = bf16(u16le(src, i * 2));
            }
        }
        Q4_0 => deq_q4_0(src, dst),
        Q4K => deq_q4_k(src, dst),
        Q6K => deq_q6_k(src, dst),
        Q8_0 => deq_q8_0(src, dst),
        Q2K => deq_q2_k(src, dst),
        Q3K => deq_q3_k(src, dst),
        Q5K => deq_q5_k(src, dst),
        Q8K => deq_q8_k(src, dst),
        _ => panic!("dequantize: unsupported type {ty:?}"),
    }
}

/// An activation vector quantized to int8 with one scale per 32-value block.
///
/// Reused across every row of a matrix, so a matvec pays for it once and each
/// row then reduces to an integer dot product.
pub struct Q8Vec {
    pub q: Vec<i8>,
    pub d: Vec<f32>,
    /// Sum of the quants over each 16-value half block. The quantized formats
    /// store unsigned values with a zero point, so the dot needs `sum(quants)`
    /// to correct for it; precomputing it here keeps the inner loops pure MACs.
    pub sum16: Vec<i32>,
}

impl Q8Vec {
    pub fn new(x: &[f32]) -> Self {
        let nb = x.len() / 32;
        let mut q = vec![0i8; x.len()];
        let mut d = vec![0f32; nb];
        for b in 0..nb {
            let xb = &x[b * 32..b * 32 + 32];
            let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let dd = amax / 127.0;
            d[b] = dd;
            if dd != 0.0 {
                for (j, &v) in xb.iter().enumerate() {
                    q[b * 32 + j] = (v / dd).round() as i8;
                }
            }
        }
        let sum16 = q.chunks_exact(16).map(|c| c.iter().map(|&v| v as i32).sum()).collect();
        Self { q, d, sum16 }
    }
}

/// Dot of one row of Q4_0 weights with a quantized activation vector.
pub fn dot_q4_0_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: both features were just detected at runtime.
        return unsafe { dot_q4_0_q8_avx2(src, x, n) };
    }
    dot_q4_0_q8_scalar(src, x, n)
}

/// AVX2 path: 32 weights per block in one `vpmaddubsw` + `vpmaddwd` pair.
///
/// # Safety
/// The caller must ensure the CPU supports AVX2 and FMA, and that `src` holds
/// at least `n / 32 * 18` bytes and `x` at least `n` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_q8_avx2(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0f32;
    let mask = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    for bi in 0..n / 32 {
        let dw = f16(u16le(src, bi * 18));
        let q = _mm_loadu_si128(src.as_ptr().add(bi * 18 + 2) as *const __m128i);
        let lo = _mm_and_si128(q, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(q, 4), mask);
        // Interleave as [lo nibbles | hi nibbles] to match the Q4_0 output
        // order: qs[j] is element j, its high nibble is element j + 16.
        let q = _mm256_set_m128i(hi, lo);
        let xq = _mm256_loadu_si256(x.q.as_ptr().add(bi * 32) as *const __m256i);
        // u8 * i8 pairs summed into i16 (no saturation: 15 * 127 * 2 < i16::MAX)
        let p = _mm256_maddubs_epi16(q, xq);
        let s = _mm256_madd_epi16(p, ones);
        // Fold the block scale into a vector accumulator: the horizontal
        // reduction then costs one pass per row instead of one per block.
        let scale = dw * x.d[bi];
        corr -= scale * 8.0 * (x.sum16[bi * 2] + x.sum16[bi * 2 + 1]) as f32;
        acc = _mm256_fmadd_ps(
            _mm256_set1_ps(scale),
            _mm256_cvtepi32_ps(s),
            acc,
        );
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    lanes.iter().sum::<f32>() + corr
}

fn dot_q4_0_q8_scalar(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    // Four accumulators: the per-block scale multiply is a long f32 dependency
    // chain otherwise, and it costs more than the integer work per block.
    let mut acc = [0f32; 4];
    for bi in 0..n / 32 {
        let b = &src[bi * 18..];
        let dw = f16(u16le(b, 0));
        let qs = &b[2..18];
        let x0 = &x.q[bi * 32..bi * 32 + 16];
        let x1 = &x.q[bi * 32 + 16..bi * 32 + 32];
        // Nibbles are unsigned with a zero point of 8; the two halves of the
        // block are independent reductions over contiguous slices.
        let mut lo = 0i32;
        let mut hi = 0i32;
        for j in 0..16 {
            let v = qs[j] as i32;
            lo += x0[j] as i32 * (v & 0x0f);
            hi += x1[j] as i32 * (v >> 4);
        }
        let s = lo + hi - 8 * (x.sum16[bi * 2] + x.sum16[bi * 2 + 1]);
        acc[bi & 3] += dw * x.d[bi] * s as f32;
    }
    acc[0] + acc[1] + acc[2] + acc[3]
}

/// Dot of one row of Q8_0 weights with a quantized activation vector.
pub fn dot_q8_0_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    let mut acc = 0f32;
    for bi in 0..n / 32 {
        let b = &src[bi * 34..];
        let dw = f16(u16le(b, 0));
        let qs = &b[2..34];
        let xq = &x.q[bi * 32..bi * 32 + 32];
        let mut s = 0i32;
        for j in 0..32 {
            s += xq[j] as i32 * qs[j] as i8 as i32;
        }
        acc += dw * x.d[bi] * s as f32;
    }
    acc
}

/// Dot of one row of Q6K weights with a quantized activation vector.
pub fn dot_q6_k_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    const BS: usize = 256;
    let mut acc = 0f32;
    for bi in 0..n / BS {
        let b = &src[bi * 210..];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let scales = &b[192..208];
        let d = f16(u16le(b, 208));
        let xq = &x.q[bi * BS..bi * BS + BS];
        let xd = &x.d[bi * 8..bi * 8 + 8];
        let mut s = 0f32;
        for h in 0..2 {
            let o = h * 128;
            let qlh = &ql[h * 64..h * 64 + 64];
            let qhh = &qh[h * 32..h * 32 + 32];
            let sc = &scales[h * 8..h * 8 + 8];
            // The eight sub-block scales are constant over 16 consecutive
            // elements, so hoist them out and keep the inner loop integer.
            for is in 0..2 {
                let s1 = (sc[is] as i8) as f32 * xd[h * 4];
                let s2 = (sc[is + 2] as i8) as f32 * xd[h * 4 + 1];
                let s3 = (sc[is + 4] as i8) as f32 * xd[h * 4 + 2];
                let s4 = (sc[is + 6] as i8) as f32 * xd[h * 4 + 3];
                let (mut a1, mut a2, mut a3, mut a4) = (0i32, 0i32, 0i32, 0i32);
                for l in is * 16..is * 16 + 16 {
                    let qhv = qhh[l] as u32;
                    let q1 = ((qlh[l] & 0xf) as i32) | (((qhv & 3) << 4) as i32);
                    let q2 = ((qlh[l + 32] & 0xf) as i32) | ((((qhv >> 2) & 3) << 4) as i32);
                    let q3 = ((qlh[l] >> 4) as i32) | ((((qhv >> 4) & 3) << 4) as i32);
                    let q4 = ((qlh[l + 32] >> 4) as i32) | ((((qhv >> 6) & 3) << 4) as i32);
                    a1 += q1 * xq[o + l] as i32;
                    a2 += q2 * xq[o + l + 32] as i32;
                    a3 += q3 * xq[o + l + 64] as i32;
                    a4 += q4 * xq[o + l + 96] as i32;
                }
                // 6-bit quants are unsigned with a zero point of 32.
                let b = bi * 16 + h * 8 + is;
                s += s1 * (a1 - 32 * x.sum16[b]) as f32
                    + s2 * (a2 - 32 * x.sum16[b + 2]) as f32
                    + s3 * (a3 - 32 * x.sum16[b + 4]) as f32
                    + s4 * (a4 - 32 * x.sum16[b + 6]) as f32;
            }
        }
        acc += d * s;
    }
    acc
}

/// Dot of one row of Q2_K weights with a quantized activation vector.
pub fn dot_q2_k_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    const BS: usize = 256;
    let mut acc = 0f32;
    for bi in 0..n / BS {
        let b = &src[bi * 84..];
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16(u16le(b, 80));
        let dmin = f16(u16le(b, 82));
        let xq = &x.q[bi * BS..bi * BS + BS];
        let xs = &x.sum16[bi * 16..bi * 16 + 16];
        let xd = &x.d[bi * 8..bi * 8 + 8];
        let mut s = 0f32;
        for g in 0..16 {
            let dl = d * (scales[g] & 0x0f) as f32;
            let ml = dmin * (scales[g] >> 4) as f32;
            let mut a = 0i32;
            for j in 0..16 {
                let i = g * 16 + j;
                let sh = (i >> 5) & 3;
                let q = ((qs[(i >> 7) * 32 + (i & 31)] >> (2 * sh)) & 3) as i32;
                a += q * xq[i] as i32;
            }
            // 2-bit quants are unsigned: the min is subtracted once per value.
            s += xd[g >> 1] * (dl * a as f32 - ml * xs[g] as f32);
        }
        acc += s;
    }
    acc
}

/// Dot of one row of Q3_K weights with a quantized activation vector.
pub fn dot_q3_k_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    const BS: usize = 256;
    let mut acc = 0f32;
    for bi in 0..n / BS {
        let b = &src[bi * 110..];
        let hm = &b[0..32];
        let qs = &b[32..96];
        let sc = &b[96..108];
        let d = f16(u16le(b, 108));
        let xq = &x.q[bi * BS..bi * BS + BS];
        let xs = &x.sum16[bi * 16..bi * 16 + 16];
        let xd = &x.d[bi * 8..bi * 8 + 8];
        let mut s = 0f32;
        for g in 0..16 {
            let lo = if g < 8 { sc[g] & 0x0f } else { sc[g - 8] >> 4 };
            let hi = (sc[8 + (g & 3)] >> (2 * (g >> 2))) & 3;
            let sg = ((lo | (hi << 4)) as i32 - 32) as f32;
            let mut a = 0i32;
            for j in 0..16 {
                let i = g * 16 + j;
                let sh = (i >> 5) & 3;
                let ql = ((qs[(i >> 7) * 32 + (i & 31)] >> (2 * sh)) & 3) as i32;
                let hb = ((hm[i & 31] >> (i >> 5)) & 1) as i32;
                // the mask inverts the top bit, so the 3-bit value has a
                // zero point of 4
                a += (ql | (hb << 2)) * xq[i] as i32;
            }
            s += xd[g >> 1] * sg * (a - 4 * xs[g]) as f32;
        }
        acc += d * s;
    }
    acc
}

/// Dot of one row of Q4_K weights with a quantized activation vector.
pub fn dot_q4_k_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    const BS: usize = 256;
    let mut acc = 0f32;
    for bi in 0..n / BS {
        let b = &src[bi * 144..];
        let d = f16(u16le(b, 0));
        let dmin = f16(u16le(b, 2));
        let scales = &b[4..16];
        let qs = &b[16..144];
        let xq = &x.q[bi * BS..bi * BS + BS];
        let xs = &x.sum16[bi * 16..bi * 16 + 16];
        let xd = &x.d[bi * 8..bi * 8 + 8];
        let mut s = 0f32;
        for p in 0..4 {
            let q = &qs[p * 32..p * 32 + 32];
            let (s0, m0) = q4_k_scale_min(scales, p * 2);
            let (s1, m1) = q4_k_scale_min(scales, p * 2 + 1);
            let d0 = d * s0 as f32 * xd[p * 2];
            let d1 = d * s1 as f32 * xd[p * 2 + 1];
            let n0 = dmin * m0 as f32 * xd[p * 2];
            let n1 = dmin * m1 as f32 * xd[p * 2 + 1];
            let (mut a0, mut a1) = (0i32, 0i32);
            for l in 0..32 {
                let v = q[l];
                a0 += (v & 0x0f) as i32 * xq[p * 64 + l] as i32;
                a1 += (v >> 4) as i32 * xq[p * 64 + 32 + l] as i32;
            }
            let i = p * 4;
            s += d0 * a0 as f32 - n0 * (xs[i] + xs[i + 1]) as f32;
            s += d1 * a1 as f32 - n1 * (xs[i + 2] + xs[i + 3]) as f32;
        }
        acc += s;
    }
    acc
}

/// Dot of one row of Q5_K weights with a quantized activation vector.
pub fn dot_q5_k_q8(src: &[u8], x: &Q8Vec, n: usize) -> f32 {
    const BS: usize = 256;
    let mut acc = 0f32;
    for bi in 0..n / BS {
        let b = &src[bi * 176..];
        let d = f16(u16le(b, 0));
        let dmin = f16(u16le(b, 2));
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        let xq = &x.q[bi * BS..bi * BS + BS];
        let xs = &x.sum16[bi * 16..bi * 16 + 16];
        let xd = &x.d[bi * 8..bi * 8 + 8];
        let mut s = 0f32;
        for g in 0..8 {
            let (sg, mg) = q4_k_scale_min(scales, g);
            let dg = d * sg as f32 * xd[g];
            let ng = dmin * mg as f32 * xd[g];
            let q = &qs[(g >> 1) * 32..(g >> 1) * 32 + 32];
            let sh = (g & 1) * 4;
            let mut a = 0i32;
            for j in 0..32 {
                let hi = ((qh[j] >> g) & 1) << 4;
                let v = ((q[j] >> sh) & 0x0f) | hi;
                a += v as i32 * xq[g * 32 + j] as i32;
            }
            s += dg * a as f32 - ng * (xs[g * 2] + xs[g * 2 + 1]) as f32;
        }
        acc += s;
    }
    acc
}

/// Dot product of one f32 vector with `n` weights of `ty` stored at `src`.
///
/// Computes the same value as dequantizing then calling `dot`, without
/// materializing the f32 weights.
pub fn dot_quant(ty: GgmlType, src: &[u8], x: &[f32], n: usize) -> f32 {
    use GgmlType::*;
    match ty {
        Q4_0 => dot_q4_0(src, x, n),
        Q6K => dot_q6_k(src, x, n),
        Q8_0 => dot_q8_0(src, x, n),
        _ => {
            let mut buf = vec![0f32; n];
            dequantize(ty, &src[..ty.row_bytes(n)], &mut buf);
            crate::model::dot(&buf, x)
        }
    }
}

fn dot_q4_0(src: &[u8], x: &[f32], n: usize) -> f32 {
    let mut acc = 0f32;
    for (bi, xb) in x.chunks_exact(32).enumerate().take(n / 32) {
        let b = &src[bi * 18..];
        let d = f16(u16le(b, 0));
        let qs = &b[2..18];
        let mut s = 0f32;
        for j in 0..16 {
            let v = qs[j];
            s += xb[j] * (((v & 0x0f) as i8) as f32 - 8.0);
            s += xb[j + 16] * (((v >> 4) as i8) as f32 - 8.0);
        }
        acc += d * s;
    }
    acc
}

fn dot_q8_0(src: &[u8], x: &[f32], n: usize) -> f32 {
    let mut acc = 0f32;
    for (bi, xb) in x.chunks_exact(32).enumerate().take(n / 32) {
        let b = &src[bi * 34..];
        let d = f16(u16le(b, 0));
        let qs = &b[2..34];
        let mut s = 0f32;
        for j in 0..32 {
            s += xb[j] * (qs[j] as i8) as f32;
        }
        acc += d * s;
    }
    acc
}

fn dot_q6_k(src: &[u8], x: &[f32], n: usize) -> f32 {
    const BS: usize = 256;
    let mut acc = 0f32;
    for bi in 0..n / BS {
        let b = &src[bi * 210..];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let scales = &b[192..];
        let xb = &x[bi * BS..bi * BS + BS];
        let mut s = 0f32;
        for h in 0..2 {
            let o = h * 128;
            let ql = &ql[h * 64..h * 64 + 64];
            let qh = &qh[h * 32..h * 32 + 32];
            let sc = &scales[h * 8..h * 8 + 8];
            for l in 0..32 {
                let is = l / 16;
                let qh_v = qh[l] as u32;
                let q1 = (((ql[l] & 0xf) as u32) | ((qh_v & 3) << 4)) as i32 - 32;
                let q2 = (((ql[l + 32] & 0xf) as u32) | (((qh_v >> 2) & 3) << 4)) as i32 - 32;
                let q3 = (((ql[l] >> 4) as u32) | (((qh_v >> 4) & 3) << 4)) as i32 - 32;
                let q4 = (((ql[l + 32] >> 4) as u32) | (((qh_v >> 6) & 3) << 4)) as i32 - 32;
                s += (sc[is] as i8) as f32 * q1 as f32 * xb[o + l]
                    + (sc[is + 2] as i8) as f32 * q2 as f32 * xb[o + l + 32]
                    + (sc[is + 4] as i8) as f32 * q3 as f32 * xb[o + l + 64]
                    + (sc[is + 6] as i8) as f32 * q4 as f32 * xb[o + l + 96];
            }
        }
        acc += f16(u16le(b, 208)) * s;
    }
    acc
}

fn deq_q4_0(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 32;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 18..];
        let d = f16(u16le(b, 0));
        let qs = &b[2..18];
        for j in 0..16 {
            let v = qs[j];
            out[j] = d * (((v & 0x0f) as i8) as f32 - 8.0);
            out[j + 16] = d * (((v >> 4) as i8) as f32 - 8.0);
        }
    }
}

fn deq_q8_0(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 32;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 34..];
        let d = f16(u16le(b, 0));
        let qs = &b[2..34];
        for j in 0..32 {
            out[j] = d * (qs[j] as i8) as f32;
        }
    }
}

/// Unpack the 6-bit scale and minimum of Q4_K/Q5_K sub-block `g` (0..8).
///
/// The 12 scale bytes hold eight 6-bit scales then eight 6-bit minima, with
/// the top 4 bits of each packed into the last four bytes.
fn q4_k_scale_min(scales: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (scales[g] & 0x3f, scales[g + 4] & 0x3f)
    } else {
        (
            (scales[g + 4] & 0xf) | ((scales[g - 4] >> 2) & 0x30),
            (scales[g + 4] >> 4) | ((scales[g] >> 2) & 0x30),
        )
    }
}

fn deq_q4_k(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 256;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 144..];
        let d = f16(u16le(b, 0));
        let dmin = f16(u16le(b, 2));
        let scales = &b[4..16];
        let qs = &b[16..144];
        for p in 0..4 {
            let q = &qs[p * 32..p * 32 + 32];
            let (s0, m0) = q4_k_scale_min(scales, p * 2);
            let (s1, m1) = q4_k_scale_min(scales, p * 2 + 1);
            let d0 = d * s0 as f32;
            let d1 = d * s1 as f32;
            let n0 = dmin * m0 as f32;
            let n1 = dmin * m1 as f32;
            for l in 0..32 {
                out[p * 64 + l] = d0 * (q[l] & 0x0f) as f32 - n0;
                out[p * 64 + 32 + l] = d1 * (q[l] >> 4) as f32 - n1;
            }
        }
    }
}

fn deq_q6_k(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 256;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 210..];
        let ql = &b[0..128];
        let qh = &b[128..192];
        let scales = &b[192..208];
        let d = f16(u16le(b, 208));
        for h in 0..2 {
            let o = h * 128;
            let ql = &ql[h * 64..h * 64 + 64];
            let qh = &qh[h * 32..h * 32 + 32];
            let sc = &scales[h * 8..h * 8 + 8];
            for l in 0..32 {
                let is = l / 16;
                let qh_v = qh[l] as u32;
                let q1 = (((ql[l] & 0xf) as u32) | ((qh_v & 3) << 4)) as i32 - 32;
                let q2 = (((ql[l + 32] & 0xf) as u32) | (((qh_v >> 2) & 3) << 4)) as i32 - 32;
                let q3 = (((ql[l] >> 4) as u32) | (((qh_v >> 4) & 3) << 4)) as i32 - 32;
                let q4 = (((ql[l + 32] >> 4) as u32) | (((qh_v >> 6) & 3) << 4)) as i32 - 32;
                let s1 = d * (sc[is] as i8) as f32;
                let s2 = d * (sc[is + 2] as i8) as f32;
                let s3 = d * (sc[is + 4] as i8) as f32;
                let s4 = d * (sc[is + 6] as i8) as f32;
                out[o + l] = s1 * q1 as f32;
                out[o + l + 32] = s2 * q2 as f32;
                out[o + l + 64] = s3 * q3 as f32;
                out[o + l + 96] = s4 * q4 as f32;
            }
        }
    }
}

fn deq_q2_k(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 256;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 84..];
        let scales = &b[0..16];
        let qs = &b[16..80];
        let d = f16(u16le(b, 80));
        let dmin = f16(u16le(b, 82));
        for i in 0..BS {
            // 32-value sub-blocks of 2 bits, packed low bits first
            let c = i >> 7;
            let sh = (i >> 5) & 3;
            let j = i & 31;
            let q = (qs[c * 32 + j] >> (2 * sh)) & 3;
            // each sub-block has its own 4-bit scale and 4-bit min
            let g = i >> 4;
            let s = (scales[g] & 0x0f) as f32;
            let m = (scales[g] >> 4) as f32;
            out[i] = d * s * q as f32 - dmin * m;
        }
    }
}

fn deq_q3_k(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 256;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 110..];
        let hm = &b[0..32];
        let qs = &b[32..96];
        let sc = &b[96..108];
        let d = f16(u16le(b, 108));
        for i in 0..BS {
            let c = i >> 7;
            let sh = (i >> 5) & 3;
            let j = i & 31;
            let ql = (qs[c * 32 + j] >> (2 * sh)) & 3;
            let hb = (hm[i & 31] >> (i >> 5)) & 1;
            // 6-bit scale, offset by 32; the high bit is inverted in the mask
            let g = i >> 4;
            let lo = if g < 8 {
                sc[g] & 0x0f
            } else {
                sc[g - 8] >> 4
            };
            let hi = (sc[8 + (g & 3)] >> (2 * (g >> 2))) & 3;
            let s = ((lo | (hi << 4)) as i32 - 32) as f32;
            out[i] = d * s * (ql as i32 - (((hb ^ 1) as i32) << 2)) as f32;
        }
    }
}

fn deq_q5_k(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 256;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 176..];
        let d = f16(u16le(b, 0));
        let dmin = f16(u16le(b, 2));
        let scales = &b[4..16];
        let qh = &b[16..48];
        let qs = &b[48..176];
        for g in 0..8 {
            let (s, m) = q4_k_scale_min(scales, g);
            let dg = d * s as f32;
            let mg = dmin * m as f32;
            let q = &qs[(g >> 1) * 32..(g >> 1) * 32 + 32];
            let sh = (g & 1) * 4;
            for j in 0..32 {
                // the 5th bit of each quant lives in qh, one bit per sub-block
                let hi = ((qh[j] >> g) & 1) << 4;
                let v = ((q[j] >> sh) & 0x0f) | hi;
                out[g * 32 + j] = dg * v as f32 - mg;
            }
        }
    }
}

fn deq_q8_k(src: &[u8], dst: &mut [f32]) {
    const BS: usize = 256;
    for (bi, out) in dst.chunks_mut(BS).enumerate() {
        let b = &src[bi * 292..];
        let d = f32le(b, 0);
        for (i, o) in out.iter_mut().enumerate() {
            *o = d * (b[4 + i] as i8) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_conversions() {
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(half_to_f32(0xc000), -2.0);
        assert_eq!(half_to_f32(0x0000), 0.0);
        assert_eq!(bf16(0x3f80), 1.0);
    }

    #[test]
    fn q8_0_roundtrip() {
        // one block: d = 0.5, quants 0..31 as i8
        let mut src = vec![0u8; 34];
        src[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5 in f16
        for j in 0..32 {
            src[2 + j] = (j as i8) as u8;
        }
        let mut dst = [0f32; 32];
        dequantize(GgmlType::Q8_0, &src, &mut dst);
        for j in 0..32 {
            assert_eq!(dst[j], 0.5 * j as f32);
        }
    }

    #[test]
    fn q6_k_layout() {
        // One block where every 6-bit quant is 0 -> value -32 * scale.
        let mut src = vec![0u8; 210];
        src[208..210].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
        for i in 0..16 {
            src[192 + i] = 2; // every scale = 2
        }
        let mut dst = [0f32; 256];
        dequantize(GgmlType::Q6K, &src, &mut dst);
        for v in dst.iter() {
            assert_eq!(*v, -64.0);
        }

        // A single low nibble of 1 in the first byte -> quant 1 -> -31 * 2.
        src[0] = 1;
        dequantize(GgmlType::Q6K, &src, &mut dst);
        assert_eq!(dst[0], -62.0);
        assert_eq!(dst[1], -64.0);
        // ql[32] feeds output index 32.
        src[0] = 0;
        src[32] = 1;
        dequantize(GgmlType::Q6K, &src, &mut dst);
        assert_eq!(dst[32], -62.0);
        assert_eq!(dst[0], -64.0);
    }

    #[test]
    fn quantized_dot_matches_dequantized_dot() {
        // The fused int8 dot must agree with dequantize-then-dot for every
        // format that has a fused path, otherwise block indexing drifted.
        let x: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.37).sin()).collect();
        let xq = Q8Vec::new(&x);
        let mut pseudo = 0x1234_5678u32;
        let mut rand_byte = move || {
            pseudo ^= pseudo << 13;
            pseudo ^= pseudo >> 17;
            pseudo ^= pseudo << 5;
            (pseudo >> 3) as u8
        };
        for ty in [
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q6K,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
        ] {
            let n = 512;
            let bytes = ty.row_bytes(n);
            let mut src: Vec<u8> = (0..bytes).map(|_| rand_byte()).collect();
            // Random bytes would make the f16 block scales NaN/Inf; overwrite
            // them with finite values so the comparison is meaningful.
            let (bsz, doffs) = match ty {
                GgmlType::Q4_0 => (18, vec![0]),
                GgmlType::Q8_0 => (34, vec![0]),
                GgmlType::Q6K => (210, vec![208]),
                GgmlType::Q2K => (84, vec![80, 82]),
                GgmlType::Q3K => (110, vec![108]),
                GgmlType::Q4K => (144, vec![0, 2]),
                GgmlType::Q5K => (176, vec![0, 2]),
                _ => unreachable!(),
            };
            for blk in src.chunks_exact_mut(bsz) {
                for &doff in &doffs {
                    blk[doff..doff + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                }
            }
            let mut ref_w = vec![0f32; n];
            dequantize(ty, &src, &mut ref_w);
            let expected = crate::model::dot(&ref_w, &x);
            let got = match ty {
                GgmlType::Q4_0 => super::dot_q4_0_q8(&src, &xq, n),
                GgmlType::Q8_0 => super::dot_q8_0_q8(&src, &xq, n),
                GgmlType::Q6K => super::dot_q6_k_q8(&src, &xq, n),
                GgmlType::Q2K => super::dot_q2_k_q8(&src, &xq, n),
                GgmlType::Q3K => super::dot_q3_k_q8(&src, &xq, n),
                GgmlType::Q4K => super::dot_q4_k_q8(&src, &xq, n),
                GgmlType::Q5K => super::dot_q5_k_q8(&src, &xq, n),
                _ => unreachable!(),
            };
            // Only the activations are rounded to int8, so the error is bounded
            // by the magnitude of the terms, not by the (cancelling) result.
            let magnitude: f32 = ref_w.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            assert!(
                (got - expected).abs() <= 0.01 * magnitude.max(1.0),
                "{ty:?}: fused dot {got} != {expected} (|terms| = {magnitude})"
            );
        }
    }

    #[test]
    fn q2_k_layout() {
        // 256 quants of 2 bits with a 4-bit scale and 4-bit min per 16 values.
        let mut src = vec![0u8; 84];
        src[80..82].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        src[82..84].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
        // sub-block g: scale g % 16, min 1
        for g in 0..16 {
            src[g] = ((g as u8) & 0x0f) | (1 << 4);
        }
        // every 2-bit quant: the low bits of the byte index
        for i in 0..64 {
            src[16 + i] = [0b11_10_01_00u8, 0b01_00_11_10][i & 1];
        }
        let mut dst = [0f32; 256];
        dequantize(GgmlType::Q2K, &src, &mut dst);
        for i in 0..256 {
            let c = i >> 7;
            let sh = (i >> 5) & 3;
            let q = ((src[16 + c * 32 + (i & 31)] >> (2 * sh)) & 3) as f32;
            let g = i >> 4;
            let expect = 1.0 * (g as f32) * q - 0.5;
            assert_eq!(dst[i], expect, "index {i}");
        }
    }

    #[test]
    fn q3_k_layout() {
        // 6-bit scales stored offset by 32, with an inverted high-bit mask.
        let mut src = vec![0u8; 110];
        src[108..110].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        // scales: low nibbles in bytes 0..8, high nibbles 8..12, high 2 bits 96..104
        for g in 0..16 {
            let s = (g as i32 + 1) as u8; // 1..16
            let v = s + 32;
            let lo = v & 0x0f;
            let hi = (v >> 4) & 3;
            if g < 8 {
                src[96 + g] = (src[96 + g] & 0xf0) | lo;
            } else {
                src[96 + (g - 8)] = (src[96 + (g - 8)] & 0x0f) | (lo << 4);
            }
            src[104 + (g & 3)] |= hi << (2 * (g >> 2));
        }
        src[0..32].fill(0xff); // every high bit set -> no -4 offset
        for i in 32..96 {
            src[i] = 0x55; // quants 1,1,1,1
        }
        let mut dst = [0f32; 256];
        dequantize(GgmlType::Q3K, &src, &mut dst);
        for i in 0..256 {
            let g = i >> 4;
            let expect = (g as f32 + 1.0) * 1.0;
            assert_eq!(dst[i], expect, "index {i}");
        }
        // Clearing a mask bit subtracts 4 from the quant of the 16 values that
        // share that hmask byte and bit.
        src[0] = 0xfe;
        dequantize(GgmlType::Q3K, &src, &mut dst);
        assert_eq!(dst[0], 1.0 * (1.0 - 4.0));
        assert_eq!(dst[16], 2.0); // hm[16] is untouched
        assert_eq!(dst[32], 3.0); // bit 1 of hm[0] is still set
    }

    #[test]
    fn q5_k_layout() {
        // Like Q4_K but with a 5th bit per quant in the 32 bytes after scales.
        let mut src = vec![0u8; 176];
        src[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
        src[2..4].copy_from_slice(&0x3c00u16.to_le_bytes()); // dmin = 1
        for i in 4..12 {
            src[i] = 0; // every scale = 0
        }
        src[4] = 1; // sub-block 0 scale = 1
        src[8] = 2; // sub-block 0 min = 2
        // sub-block 0 quants: low nibble 3 from qs, high bit 1 from qh bit 0
        src[48] = 0x03;
        src[16] = 0x01;
        let mut dst = [0f32; 256];
        dequantize(GgmlType::Q5K, &src, &mut dst);
        assert_eq!(dst[0], 1.0 * ((3 | 16) as f32) - 2.0);
        assert_eq!(dst[1], 0.0 - 2.0);
    }

    #[test]
    fn q8_k_layout() {
        let mut src = vec![0u8; 292];
        src[0..4].copy_from_slice(&0.5f32.to_le_bytes());
        for i in 0..256 {
            src[4 + i] = (i as i8) as u8;
        }
        let mut dst = [0f32; 256];
        dequantize(GgmlType::Q8K, &src, &mut dst);
        for i in 0..256 {
            assert_eq!(dst[i], 0.5 * (i as i8) as f32);
        }
    }

    #[test]
    fn matches_upstream_c_dequantizers() {
        // Golden output from colibri-src/c/ggml_quants.h's gq_blk_* on one
        // pseudo-random block per type, so a layout drift fails here.
        use crate::quant_ref_data::*;

        fn bits(s: &str) -> Vec<f32> {
            s.as_bytes()
                .chunks(8)
                .map(|c| {
                    let h = std::str::from_utf8(c).unwrap();
                    f32::from_bits(u32::from_str_radix(h, 16).unwrap())
                })
                .collect()
        }
        fn block(s: &str) -> Vec<u8> {
            s.as_bytes()
                .chunks(2)
                .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
                .collect()
        }

        let cases = [
            (GgmlType::Q2K, Q2K_BLOCK, Q2K_FLOATS),
            (GgmlType::Q3K, Q3K_BLOCK, Q3K_FLOATS),
            (GgmlType::Q4K, Q4K_BLOCK, Q4K_FLOATS),
            (GgmlType::Q5K, Q5K_BLOCK, Q5K_FLOATS),
            (GgmlType::Q6K, Q6K_BLOCK, Q6K_FLOATS),
        ];
        for (t, src, want) in cases {
            let src = block(src);
            let want = bits(want);
            let mut got = [0f32; 256];
            dequantize(t, &src, &mut got);
            for i in 0..256 {
                let tol = 1e-6 * want[i].abs().max(1.0);
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "{t:?} index {i}: got {}, want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }

    #[test]
    fn q4_k_layout() {
        // d = 1, dmin = 0, every scale = 1, all quants 1 -> every weight is 1.
        let mut src = vec![0u8; 144];
        src[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for i in 4..16 {
            src[i] = 1;
        }
        for i in 16..144 {
            src[i] = 0x11;
        }
        let mut dst = [0f32; 256];
        dequantize(GgmlType::Q4K, &src, &mut dst);
        for v in dst.iter() {
            assert_eq!(*v, 1.0);
        }

        // With dmin = 1 the sub-block minimum is subtracted: subs 0..3 have
        // min = scales[4..8] & 0x3f = 1, subs 4..7 have min = scales[8..12] >> 4 = 0.
        src[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
        dequantize(GgmlType::Q4K, &src, &mut dst);
        assert_eq!(dst[0], 0.0);
        assert_eq!(dst[96], 0.0);
        assert_eq!(dst[128], 1.0);
        assert_eq!(dst[224], 1.0);

        // d = 1, dmin = 0: the output is the sub-block scale, including the 2
        // high bits packed into the low scale bytes (s[g-4] for g >= 4).
        src[2..4].copy_from_slice(&[0, 0]);
        for i in 4..16 {
            src[i] = 0;
        }
        src[12] = 0x05; // g=4 low nibble
        src[4] = 0x40; // g=4 high bits: (0x40 >> 2) & 0x30 = 16
        dequantize(GgmlType::Q4K, &src, &mut dst);
        assert_eq!(dst[128], 21.0);

        // d = 0, dmin = 1: the output is the negated sub-block minimum.
        src[0..2].copy_from_slice(&[0, 0]);
        src[2..4].copy_from_slice(&0x3c00u16.to_le_bytes());
        src[4] = 0;
        src[12] = 0;
        src[8] = 0x40; // g=4 high bits: (0x40 >> 2) & 0x30 = 16
        dequantize(GgmlType::Q4K, &src, &mut dst);
        assert_eq!(dst[128], -16.0);
    }
}

    #[test]
    #[ignore = "micro-benchmark, run with --ignored --nocapture"]
    fn bench_int8_vs_f32_dot() {
        use std::time::Instant;
        let mut pseudo = 0x1234_5678u32;
        let mut rand_byte = move || {
            pseudo ^= pseudo << 13;
            pseudo ^= pseudo >> 17;
            pseudo ^= pseudo << 5;
            (pseudo & 0xff) as u8
        };
        for ty in [
            GgmlType::Q4_0,
            GgmlType::Q6K,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
        ] {
            let n = 4096;
            let bytes = ty.row_bytes(n);
            let mut src: Vec<u8> = (0..bytes).map(|_| rand_byte()).collect();
            let (bsz, doffs) = match ty {
                GgmlType::Q4_0 => (18, vec![0]),
                GgmlType::Q6K => (210, vec![208]),
                GgmlType::Q2K => (84, vec![80, 82]),
                GgmlType::Q3K => (110, vec![108]),
                GgmlType::Q4K => (144, vec![0, 2]),
                GgmlType::Q5K => (176, vec![0, 2]),
                _ => unreachable!(),
            };
            for blk in src.chunks_exact_mut(bsz) {
                for &doff in &doffs {
                    blk[doff..doff + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin()).collect();
            let xq = Q8Vec::new(&x);
            let mut w = vec![0f32; n];
            dequantize(ty, &src, &mut w);
            let iters = 2000;
            let t0 = Instant::now();
            let mut acc = 0f32;
            for _ in 0..iters {
                acc += dot_quant(ty, &src, &x, n);
            }
            let f32ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            let t1 = Instant::now();
            for _ in 0..iters {
                acc += match ty {
                    GgmlType::Q4_0 => dot_q4_0_q8(&src, &xq, n),
                    GgmlType::Q6K => dot_q6_k_q8(&src, &xq, n),
                    GgmlType::Q2K => dot_q2_k_q8(&src, &xq, n),
                    GgmlType::Q3K => dot_q3_k_q8(&src, &xq, n),
                    GgmlType::Q4K => dot_q4_k_q8(&src, &xq, n),
                    GgmlType::Q5K => dot_q5_k_q8(&src, &xq, n),
                    _ => unreachable!(),
                };
            }
            let i8ns = t1.elapsed().as_nanos() as f64 / iters as f64;
            println!(
                "{ty:?}: f32 {f32ns:.0} ns, int8 {i8ns:.0} ns, speedup {:.2}x (acc {acc})",
                f32ns / i8ns
            );
        }
    }
