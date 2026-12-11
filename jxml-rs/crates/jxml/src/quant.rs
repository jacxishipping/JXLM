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
        for l in 0..128 {
            let is = l / 16;
            let q1 = ((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 64] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 64] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            s += f16(u16le(scales, is)) * (q1 as f32 * xb[l]
                + q2 as f32 * xb[l + 32]
                + q3 as f32 * xb[l + 64]
                + q4 as f32 * xb[l + 96]);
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
            let (s0, m0) = if p * 2 < 4 {
                (scales[p * 2] & 0x3f, scales[p * 2 + 4] & 0x3f)
            } else {
                (
                    (scales[p * 2 + 4] & 0xf) | ((scales[p * 2 - 4] >> 2) & 0x30),
                    (scales[p * 2 + 4] >> 4) | ((scales[p * 2] >> 6) & 0x3),
                )
            };
            let j = p * 2 + 1;
            let (s1, m1) = if j < 4 {
                (scales[j] & 0x3f, scales[j + 4] & 0x3f)
            } else {
                (
                    (scales[j + 4] & 0xf) | ((scales[j - 4] >> 2) & 0x30),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) & 0x3),
                )
            };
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
        for ty in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q6K] {
            let n = 512;
            let bytes = ty.row_bytes(n);
            let mut src: Vec<u8> = (0..bytes).map(|_| rand_byte()).collect();
            // Random bytes would make the f16 block scales NaN/Inf; overwrite
            // them with finite values so the comparison is meaningful.
            let (bsz, doff) = match ty {
                GgmlType::Q4_0 => (18, 0),
                GgmlType::Q8_0 => (34, 0),
                _ => (210, 208),
            };
            for blk in src.chunks_exact_mut(bsz) {
                blk[doff..doff + 2].copy_from_slice(&0x3000u16.to_le_bytes());
            }
            let mut ref_w = vec![0f32; n];
            dequantize(ty, &src, &mut ref_w);
            let expected = crate::model::dot(&ref_w, &x);
            let got = match ty {
                GgmlType::Q4_0 => super::dot_q4_0_q8(&src, &xq, n),
                GgmlType::Q8_0 => super::dot_q8_0_q8(&src, &xq, n),
                GgmlType::Q6K => super::dot_q6_k_q8(&src, &xq, n),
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
    }
}
