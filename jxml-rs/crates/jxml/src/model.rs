//! OLMoE model definition: a sparse mixture-of-experts transformer.
//!
//! Per layer (OLMoE-1B-7B):
//!   h = x + attn(rmsnorm(x))
//!   h = h + moe(rmsnorm(h))
//! where moe routes each token to the top-k of N experts (softmax over all
//! logits, weights renormalized over the selected k, as OLMoE's
//! `norm_topk_prob` does) and adds an optional shared FFN output.
//!
//! Attention follows the upstream OLMoE reference (`olmoe.c`): q/k are
//! RMS-normalized over the
//! whole hidden vector with per-layer weights, then rotated per head in the
//! half-split (GPT-NeoX / HF `rotate_half`) layout.

use crate::expert_store::{ExpertKey, ExpertKind, ExpertRef, ExpertStore, PlaneLoc};
use crate::gguf::{GgmlType, GgufFile, MetaValue};
use crate::quant::{
    dequantize, dot_q2_k_q8, dot_q3_k_q8, dot_q4_0_q8, dot_q4_k_q8, dot_q5_k_q8, dot_q6_k_q8,
    dot_q8_0_q8, dot_quant, Q8Vec,
};
use std::io;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct MoeConfig {
    /// `general.architecture` of the GGUF ("olmoe", "qwen3", ...)
    pub arch: String,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// attention head width; not always `n_embd / n_head` (Qwen3 uses 128)
    pub head_dim: usize,
    /// number of experts per layer; 0 in a dense model
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// expert FFN width (MoE layers)
    pub n_ff_exp: usize,
    /// dense/shared FFN width (`feed_forward_length`)
    pub n_ff_shared: usize,
    pub vocab_size: usize,
    pub n_ctx: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// renormalize the top-K routing probabilities to sum to 1
    /// (`norm_topk_prob`; false for OLMoE)
    pub norm_topk: bool,
}

/// Architectures whose GGUF layout this engine knows how to read.
///
/// All of them follow the llama.cpp tensor naming (`blk.N.attn_q.weight`,
/// `blk.N.ffn_gate_exps.weight`, ...), so the loader is shared and only the
/// per-architecture details differ.
const SUPPORTED_ARCHS: &[&str] = &["olmoe", "qwen3", "qwen3moe"];

impl MoeConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// True when the layers route through experts.
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0
    }

    /// Rope pairing convention of an architecture's GGUF.
    ///
    /// The Llama-style converters permute q/k rows, which makes ggml's
    /// interleaved rope the right one; OLMoE GGUFs keep the HF layout.
    pub fn rope_layout(arch: &str) -> RopeLayout {
        match arch {
            "olmoe" => RopeLayout::HalfSplit,
            _ => RopeLayout::Interleaved,
        }
    }

    pub fn from_gguf(g: &GgufFile) -> io::Result<Self> {
        let get_u = |k: &str| -> io::Result<usize> {
            g.get_meta(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, format!("missing metadata {k}"))
                })
        };
        let arch = g
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if !SUPPORTED_ARCHS.contains(&arch.as_str()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported architecture '{arch}' (supported: {})",
                    SUPPORTED_ARCHS.join(", ")
                ),
            ));
        }
        let p = |k: &str| format!("{arch}.{k}");
        let n_embd = get_u(&p("embedding_length"))?;
        let n_head = get_u(&p("attention.head_count"))?;
        let n_expert = get_u(&p("expert_count")).unwrap_or(0);
        let n_ff = get_u(&p("feed_forward_length"))?;
        Ok(Self {
            arch: arch.clone(),
            n_embd,
            n_layer: get_u(&p("block_count"))?,
            n_head,
            n_head_kv: get_u(&p("attention.head_count_kv")).unwrap_or(n_head),
            head_dim: get_u(&p("attention.key_length")).unwrap_or(n_embd / n_head),
            n_expert,
            n_expert_used: get_u(&p("expert_used_count")).unwrap_or(0),
            n_ff_exp: get_u(&p("expert_feed_forward_length")).unwrap_or(n_ff),
            n_ff_shared: n_ff,
            vocab_size: g
                .get_meta("tokenizer.ggml.tokens")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0),
            n_ctx: get_u(&p("context_length")).unwrap_or(2048),
            rms_eps: g
                .get_meta(&p("attention.layer_norm_rms_epsilon"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1e-5),
            rope_theta: g
                .get_meta(&p("rope.freq_base"))
                .and_then(|v| v.as_f32())
                .unwrap_or(10_000.0),
            norm_topk: matches!(
                g.get_meta(&p("expert_weights_norm"))
                    .or_else(|| g.get_meta("norm_topk_prob")),
                Some(MetaValue::Bool(true)) | Some(MetaValue::U32(1))
            ),
        })
    }
}

/// One dense matrix, dequantized to f32, row-major [rows, cols].
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    /// y = x * W^T  (x: [cols], y: [rows])
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        use rayon::prelude::*;
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        let cols = self.cols;
        if self.rows < PAR_MIN_ROWS {
            for (r, out) in y.iter_mut().enumerate() {
                *out = dot(&self.data[r * cols..(r + 1) * cols], x);
            }
            return;
        }
        y.par_iter_mut().enumerate().for_each(|(r, out)| {
            *out = dot(&self.data[r * cols..(r + 1) * cols], x);
        });
    }

    /// Y = X * W^T for a batch: X [batch, cols] → Y [batch, rows].
    pub fn matmul(&self, xs: &[f32], ys: &mut [f32], batch: usize) {
        let cols = self.cols;
        let rows = self.rows;
        if batch == 1 {
            self.matvec(&xs[..cols], &mut ys[..rows]);
            return;
        }
        for b in 0..batch {
            let x = &xs[b * cols..(b + 1) * cols];
            for r in 0..rows {
                ys[b * rows + r] = dot(&self.data[r * cols..(r + 1) * cols], x);
            }
        }
    }
}

/// Below this many rows a matvec is cheaper to run on one thread than to fork.
const PAR_MIN_ROWS: usize = 64;

/// One matrix kept in its GGML block format, row-major [rows, cols].
///
/// Expert weights are large and read once per token, so they stay quantized:
/// the matvec dots straight against the blocks instead of expanding them.
pub struct QMat {
    pub rows: usize,
    pub cols: usize,
    pub ty: GgmlType,
    pub data: Vec<u8>,
    row_bytes: usize,
}

impl QMat {
    pub fn new(rows: usize, cols: usize, ty: GgmlType, data: Vec<u8>) -> Self {
        let row_bytes = ty.row_bytes(cols);
        Self {
            rows,
            cols,
            ty,
            data,
            row_bytes,
        }
    }

    /// y = x * W^T  (x: [cols], y: [rows])
    ///
    /// The activation is quantized once, then every row is an integer dot
    /// product against the stored blocks.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        use rayon::prelude::*;
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        let row = self.row_bytes;
        let xq = Q8Vec::new(x);
        let rowdot = |r: usize, out: &mut f32| {
            let src = &self.data[r * row..];
            *out = match self.ty {
                GgmlType::Q4_0 => dot_q4_0_q8(src, &xq, self.cols),
                GgmlType::Q8_0 => dot_q8_0_q8(src, &xq, self.cols),
                GgmlType::Q6K => dot_q6_k_q8(src, &xq, self.cols),
                GgmlType::Q2K => dot_q2_k_q8(src, &xq, self.cols),
                GgmlType::Q3K => dot_q3_k_q8(src, &xq, self.cols),
                GgmlType::Q4K => dot_q4_k_q8(src, &xq, self.cols),
                GgmlType::Q5K => dot_q5_k_q8(src, &xq, self.cols),
                _ => dot_quant(self.ty, src, x, self.cols),
            };
        };
        if self.rows < PAR_MIN_ROWS {
            for (r, out) in y.iter_mut().enumerate() {
                rowdot(r, out);
            }
            return;
        }
        y.par_iter_mut()
            .enumerate()
            .for_each(|(r, out)| rowdot(r, out));
    }

    /// Y = X * W^T for a batch of activations:
    /// X is [batch, cols], Y is [batch, rows].
    ///
    /// Rows are the parallel axis so each weight row is read once and reused
    /// across the batch. The dot products come out row-major ([rows, batch]),
    /// so the result is transposed on the way back.
    pub fn matmul(&self, xs: &[f32], ys: &mut [f32], batch: usize) {
        use rayon::prelude::*;
        let cols = self.cols;
        let rows = self.rows;
        assert_eq!(xs.len(), batch * cols);
        assert_eq!(ys.len(), batch * rows);
        if batch == 1 {
            self.matvec(&xs[..cols], &mut ys[..rows]);
            return;
        }
        let row = self.row_bytes;
        let xq: Vec<Q8Vec> = (0..batch)
            .map(|b| Q8Vec::new(&xs[b * cols..(b + 1) * cols]))
            .collect();
        let mut tmp = vec![0f32; rows * batch];
        tmp.par_chunks_mut(batch).enumerate().for_each(|(r, out)| {
            let src = &self.data[r * row..];
            for (b, o) in out.iter_mut().enumerate() {
                *o = match self.ty {
                    GgmlType::Q4_0 => dot_q4_0_q8(src, &xq[b], cols),
                    GgmlType::Q8_0 => dot_q8_0_q8(src, &xq[b], cols),
                    GgmlType::Q6K => dot_q6_k_q8(src, &xq[b], cols),
                    GgmlType::Q2K => dot_q2_k_q8(src, &xq[b], cols),
                    GgmlType::Q3K => dot_q3_k_q8(src, &xq[b], cols),
                    GgmlType::Q4K => dot_q4_k_q8(src, &xq[b], cols),
                    GgmlType::Q5K => dot_q5_k_q8(src, &xq[b], cols),
                    _ => dot_quant(self.ty, src, &xs[b * cols..(b + 1) * cols], cols),
                };
            }
        });
        for (r, row) in tmp.chunks_exact(batch).enumerate() {
            for (b, &v) in row.iter().enumerate() {
                ys[b * rows + r] = v;
            }
        }
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum0 = 0f32;
    let mut sum1 = 0f32;
    let mut sum2 = 0f32;
    let mut sum3 = 0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let j = i * 4;
        sum0 = a[j].mul_add(b[j], sum0);
        sum1 = a[j + 1].mul_add(b[j + 1], sum1);
        sum2 = a[j + 2].mul_add(b[j + 2], sum2);
        sum3 = a[j + 3].mul_add(b[j + 3], sum3);
    }
    let mut sum = (sum0 + sum1) + (sum2 + sum3);
    for i in chunks * 4..a.len() {
        sum = a[i].mul_add(b[i], sum);
    }
    sum
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &g)| v * scale * g).collect()
}

/// Apply an optional q/k RMS-norm weight in place, before rope.
///
/// `x` is [n_head, head_dim]. A weight of one head's width is shared by every
/// head (Qwen3); one covering the whole vector normalizes it at once (OLMoE).
pub fn qk_norm(x: &mut [f32], w: &[f32], n_head: usize, eps: f32) {
    let hd = x.len() / n_head;
    if w.len() == hd {
        for h in 0..n_head {
            let n = rmsnorm(&x[h * hd..(h + 1) * hd], w, eps);
            x[h * hd..(h + 1) * hd].copy_from_slice(&n);
        }
    } else {
        let n = rmsnorm(x, w, eps);
        x.copy_from_slice(&n);
    }
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// How rope pairs up the dimensions inside a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Rotate (i, i + dim/2): HF `rotate_half`, used by OLMoE and the other
    /// GGUFs whose q/k rows are stored unpermuted.
    HalfSplit,
    /// Rotate (2i, 2i+1): ggml's "normal" rope, used by the Llama/Qwen-style
    /// GGUFs whose converter permuted q/k to interleave the halves.
    Interleaved,
}

/// Rotary position embedding tables.
pub struct Rope {
    dim: usize,
    inv_freq: Vec<f32>,
    layout: RopeLayout,
}

impl Rope {
    pub fn new(dim: usize, theta: f32, layout: RopeLayout) -> Self {
        let inv_freq = (0..dim / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
            .collect();
        Self {
            dim,
            inv_freq,
            layout,
        }
    }

    /// Apply rope in place to `x` [n_head, dim] at position `pos`.
    pub fn apply(&self, x: &mut [f32], n_head: usize, pos: usize) {
        let d = self.dim;
        let h2 = d / 2;
        for h in 0..n_head {
            let base = h * d;
            for i in 0..h2 {
                let (s, c) = (self.inv_freq[i] * pos as f32).sin_cos();
                let (lo, hi) = match self.layout {
                    RopeLayout::HalfSplit => (base + i, base + i + h2),
                    RopeLayout::Interleaved => (base + 2 * i, base + 2 * i + 1),
                };
                let a = x[lo];
                let b = x[hi];
                x[lo] = a * c - b * s;
                x[hi] = b * c + a * s;
            }
        }
    }
}

/// Where an FFN matrix lives: held in memory, or fetched from the expert
/// store on demand.
pub enum Weights {
    Resident(QMat),
    Streamed(ExpertRef),
}

impl Weights {
    pub fn rows(&self) -> usize {
        match self {
            Weights::Resident(m) => m.rows,
            Weights::Streamed(r) => r.rows(),
        }
    }

    /// Run `f` on the matrix, loading it first when it is streamed.
    fn with<R>(&self, f: impl FnOnce(&QMat) -> R) -> io::Result<R> {
        match self {
            Weights::Resident(m) => Ok(f(m)),
            Weights::Streamed(r) => {
                let m = r.acquire()?;
                Ok(f(&m))
            }
        }
    }
}

pub struct Ffn {
    pub gate: Weights,
    pub up: Weights,
    pub down: Weights,
}

impl Ffn {
    pub fn forward(&self, x: &[f32], out: &mut [f32]) -> io::Result<()> {
        let n_ff = self.gate.rows();
        let mut g = vec![0f32; n_ff];
        let mut u = vec![0f32; n_ff];
        self.gate.with(|m| m.matvec(x, &mut g))?;
        self.up.with(|m| m.matvec(x, &mut u))?;
        for i in 0..n_ff {
            g[i] = silu(g[i]) * u[i];
        }
        self.down.with(|m| m.matvec(&g, out))
    }

    /// Batched forward: X is [batch, n_embd], OUT is [batch, n_embd].
    pub fn forward_batch(&self, xs: &[f32], out: &mut [f32], batch: usize) -> io::Result<()> {
        let n_ff = self.gate.rows();
        let n_embd = self.down.rows();
        let mut g = vec![0f32; batch * n_ff];
        let mut u = vec![0f32; batch * n_ff];
        self.gate.with(|m| m.matmul(xs, &mut g, batch))?;
        self.up.with(|m| m.matmul(xs, &mut u, batch))?;
        for i in 0..batch * n_ff {
            g[i] = silu(g[i]) * u[i];
        }
        self.down.with(|m| m.matmul(&g, out, batch))?;
        debug_assert_eq!(out.len(), batch * n_embd);
        Ok(())
    }
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wo: QMat,
    /// attention biases (Qwen3 has them, OLMoE does not)
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// per-layer q/k RMS-norm weights, applied before rope (optional).
    /// Length `head_dim` normalizes each head, length `n_embd`/`kv_dim`
    /// the whole vector (OLMoE).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    /// router of a MoE layer (absent in a dense layer)
    pub router: Option<QMat>,
    pub experts: Vec<Ffn>,
    /// shared expert FFN (absent in models without one)
    pub shared: Option<Ffn>,
    /// plain FFN of a dense layer (absent in a MoE layer)
    pub dense: Option<Ffn>,
}

pub struct MoeModel {
    pub cfg: MoeConfig,
    pub token_embd: Mat,
    pub layers: Vec<Layer>,
    pub output_norm: Vec<f32>,
    pub output: QMat,
    pub rope: Rope,
    /// KV cache per layer: (k, v), each [n_ctx, kv_dim]
    pub kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// number of positions already in the cache
    pub pos: usize,
    /// expert streaming store, when expert weights are not resident
    pub store: Option<Arc<ExpertStore>>,
}

/// How a model's weights are held in memory.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadOptions {
    /// MiB of expert planes to cache when streaming them from disk.
    /// `None` keeps every expert resident.
    pub expert_cache_mb: Option<usize>,
    /// Rope pairing convention; `None` uses the architecture's default.
    pub rope_layout: Option<RopeLayout>,
}

fn load_tensor_f32(g: &GgufFile, name: &str) -> io::Result<(Vec<u64>, Vec<f32>)> {
    let (info, raw) = g.read_tensor_raw(name)?;
    let n = info.nelements() as usize;
    let mut data = vec![0f32; n];
    dequantize(info.ggml_type, &raw, &mut data);
    Ok((info.dims, data))
}

fn load_mat(g: &GgufFile, name: &str) -> io::Result<Mat> {
    let (dims, data) = load_tensor_f32(g, name)?;
    if dims.len() != 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected 2 dims, got {}", dims.len()),
        ));
    }
    // GGUF dims are (fastest-first): dims[0] = row length, dims[1] = rows.
    Ok(Mat {
        rows: dims[1] as usize,
        cols: dims[0] as usize,
        data,
    })
}

/// Load a 2-D tensor as a `QMat`, keeping its storage format.
fn load_qmat(g: &GgufFile, name: &str) -> io::Result<QMat> {
    let (info, raw) = g.read_tensor_raw(name)?;
    if info.dims.len() != 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: expected 2 dims, got {}", info.dims.len()),
        ));
    }
    let cols = info.dims[0] as usize;
    Ok(QMat {
        rows: info.dims[1] as usize,
        cols,
        ty: info.ggml_type,
        data: raw,
        row_bytes: info.ggml_type.row_bytes(cols),
    })
}

/// Load a 3-D expert tensor `[n_embd, n_ff, n_expert]` as one `QMat` per expert.
fn load_experts(
    g: &GgufFile,
    name: &str,
    n_expert: usize,
    n_embd: usize,
    n_ff: usize,
) -> io::Result<Vec<QMat>> {
    let (info, raw) = g.read_tensor_raw(name)?;
    let dims = &info.dims;
    if dims != &vec![n_embd as u64, n_ff as u64, n_expert as u64] {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: dims {dims:?} != [{n_embd}, {n_ff}, {n_expert}]"),
        ));
    }
    let row_bytes = info.ggml_type.row_bytes(n_embd);
    let plane = row_bytes * n_ff;
    Ok((0..n_expert)
        .map(|e| QMat {
            rows: n_ff,
            cols: n_embd,
            ty: info.ggml_type,
            data: raw[e * plane..(e + 1) * plane].to_vec(),
            row_bytes,
        })
        .collect())
}

/// Describe a 3-D expert tensor `[cols, rows, n_expert]` as one streamed plane
/// per expert, without reading any weights yet.
#[allow(clippy::too_many_arguments)]
fn stream_experts(
    g: &GgufFile,
    name: &str,
    kind: ExpertKind,
    layer: usize,
    store: &Arc<ExpertStore>,
    n_expert: usize,
    cols: usize,
    rows: usize,
) -> io::Result<Vec<Weights>> {
    let info = g
        .tensor(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("tensor {name}")))?;
    let dims = &info.dims;
    let want = [cols as u64, rows as u64, n_expert as u64];
    if dims.as_slice() != want {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: dims {dims:?} != {want:?}"),
        ));
    }
    let row_bytes = info.ggml_type.row_bytes(cols);
    let plane = (row_bytes * rows) as u64;
    let base = g.data_start + info.offset;
    Ok((0..n_expert)
        .map(|e| {
            let loc = PlaneLoc {
                offset: base + e as u64 * plane,
                rows,
                cols,
                ty: info.ggml_type,
                row_bytes,
            };
            let key = ExpertKey {
                layer,
                kind,
                expert: e,
            };
            Weights::Streamed(ExpertRef::new(store.clone(), key, loc))
        })
        .collect())
}

impl MoeModel {
    pub fn load(path: impl AsRef<std::path::Path>) -> io::Result<Self> {
        Self::load_with(path, LoadOptions::default())
    }

    pub fn load_with(path: impl AsRef<std::path::Path>, opts: LoadOptions) -> io::Result<Self> {
        let path = path.as_ref();
        let g = GgufFile::open(path)?;
        let cfg = MoeConfig::from_gguf(&g)?;
        let store = match opts.expert_cache_mb {
            Some(mb) => Some(Arc::new(ExpertStore::open(path, mb)?)),
            None => None,
        };
        let token_embd = load_mat(&g, "token_embd.weight")?;
        if token_embd.rows != cfg.vocab_size || token_embd.cols != cfg.n_embd {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "token_embd is {}x{}, expected {}x{}",
                    token_embd.rows, token_embd.cols, cfg.vocab_size, cfg.n_embd
                ),
            ));
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = |n: &str| format!("blk.{l}.{n}");
            let experts: Vec<Ffn> = if !cfg.is_moe() {
                Vec::new()
            } else {
                match &store {
                    Some(store) => {
                        let gates = stream_experts(
                            &g,
                            &p("ffn_gate_exps.weight"),
                            ExpertKind::Gate,
                            l,
                            store,
                            cfg.n_expert,
                            cfg.n_embd,
                            cfg.n_ff_exp,
                        )?;
                        let ups = stream_experts(
                            &g,
                            &p("ffn_up_exps.weight"),
                            ExpertKind::Up,
                            l,
                            store,
                            cfg.n_expert,
                            cfg.n_embd,
                            cfg.n_ff_exp,
                        )?;
                        let downs = stream_experts(
                            &g,
                            &p("ffn_down_exps.weight"),
                            ExpertKind::Down,
                            l,
                            store,
                            cfg.n_expert,
                            cfg.n_ff_exp,
                            cfg.n_embd,
                        )?;
                        gates
                            .into_iter()
                            .zip(ups)
                            .zip(downs)
                            .map(|((gate, up), down)| Ffn { gate, up, down })
                            .collect()
                    }
                    None => {
                        let gates = load_experts(
                            &g,
                            &p("ffn_gate_exps.weight"),
                            cfg.n_expert,
                            cfg.n_embd,
                            cfg.n_ff_exp,
                        )?;
                        let ups = load_experts(
                            &g,
                            &p("ffn_up_exps.weight"),
                            cfg.n_expert,
                            cfg.n_embd,
                            cfg.n_ff_exp,
                        )?;
                        let downs = load_experts(
                            &g,
                            &p("ffn_down_exps.weight"),
                            cfg.n_expert,
                            cfg.n_ff_exp,
                            cfg.n_embd,
                        )?;
                        gates
                            .into_iter()
                            .zip(ups)
                            .zip(downs)
                            .map(|((gate, up), down)| Ffn {
                                gate: Weights::Resident(gate),
                                up: Weights::Resident(up),
                                down: Weights::Resident(down),
                            })
                            .collect()
                    }
                }
            };
            let optional_vec = |name: &str| -> io::Result<Option<Vec<f32>>> {
                if g.tensor(&p(name)).is_none() {
                    return Ok(None);
                }
                Ok(Some(load_tensor_f32(&g, &p(name))?.1))
            };
            // `ffn_gate/up/down` is the whole FFN of a dense layer and the
            // shared expert of a MoE layer.
            let plain = if g.tensor(&p("ffn_gate.weight")).is_some() {
                Some(Ffn {
                    gate: Weights::Resident(load_qmat(&g, &p("ffn_gate.weight"))?),
                    up: Weights::Resident(load_qmat(&g, &p("ffn_up.weight"))?),
                    down: Weights::Resident(load_qmat(&g, &p("ffn_down.weight"))?),
                })
            } else {
                None
            };
            let (shared, dense) = if cfg.is_moe() {
                (plain, None)
            } else {
                (None, plain)
            };
            let router = if g.tensor(&p("ffn_gate_inp.weight")).is_some() {
                Some(load_qmat(&g, &p("ffn_gate_inp.weight"))?)
            } else {
                None
            };
            if cfg.is_moe() && router.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("layer {l}: expert_count is set but ffn_gate_inp is missing"),
                ));
            }
            if !cfg.is_moe() && dense.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("layer {l}: neither experts nor a dense FFN"),
                ));
            }
            layers.push(Layer {
                attn_norm: load_tensor_f32(&g, &p("attn_norm.weight"))?.1,
                wq: load_qmat(&g, &p("attn_q.weight"))?,
                wk: load_qmat(&g, &p("attn_k.weight"))?,
                wv: load_qmat(&g, &p("attn_v.weight"))?,
                wo: load_qmat(&g, &p("attn_output.weight"))?,
                q_bias: optional_vec("attn_q.bias")?,
                k_bias: optional_vec("attn_k.bias")?,
                v_bias: optional_vec("attn_v.bias")?,
                q_norm: optional_vec("attn_q_norm.weight")?,
                k_norm: optional_vec("attn_k_norm.weight")?,
                ffn_norm: load_tensor_f32(&g, &p("ffn_norm.weight"))?.1,
                router,
                experts,
                shared,
                dense,
            });
        }
        let kv_dim = cfg.n_head_kv * cfg.head_dim();
        let kv = (0..cfg.n_layer)
            .map(|_| {
                (
                    vec![0f32; cfg.n_ctx * kv_dim],
                    vec![0f32; cfg.n_ctx * kv_dim],
                )
            })
            .collect();
        let rope_layout = opts
            .rope_layout
            .unwrap_or_else(|| MoeConfig::rope_layout(&cfg.arch));
        // Tied embeddings: the output projection is the token embedding.
        let output = if g.tensor("output.weight").is_some() {
            load_qmat(&g, "output.weight")?
        } else {
            let data = token_embd
                .data
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            QMat::new(token_embd.rows, token_embd.cols, GgmlType::F32, data)
        };
        Ok(Self {
            rope: Rope::new(cfg.head_dim(), cfg.rope_theta, rope_layout),
            token_embd,
            layers,
            output_norm: load_tensor_f32(&g, "output_norm.weight")?.1,
            output,
            kv,
            cfg,
            pos: 0,
            store,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Run one token through the model at the current position and return
    /// the vocabulary logits. Advances the position.
    pub fn forward(&mut self, token: u32) -> io::Result<Vec<f32>> {
        let logits = self.forward_tokens(&[token])?;
        Ok(logits)
    }

    /// Run a batch of tokens (a prompt) through the model and return the
    /// logits of the last one. Advances the position by the batch length.
    ///
    /// Attention is still per position (each one only sees the positions
    /// before it), but every weight matrix is applied once to the whole
    /// batch, so the weights are read a single time instead of per token.
    pub fn forward_tokens(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let batch = tokens.len();
        assert!(batch > 0, "empty token batch");
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let hd = cfg.head_dim();
        let kv_dim = n_head_kv * hd;
        let pos0 = self.pos;
        assert!(
            pos0 + batch <= cfg.n_ctx,
            "context overflow: {} >= {}",
            pos0 + batch,
            cfg.n_ctx
        );
        let group = n_head / n_head_kv;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut x = vec![0f32; batch * n_embd];
        for (b, &t) in tokens.iter().enumerate() {
            let t = t as usize;
            x[b * n_embd..(b + 1) * n_embd]
                .copy_from_slice(&self.token_embd.data[t * n_embd..(t + 1) * n_embd]);
        }

        let mut h = vec![0f32; batch * n_embd];
        let mut q = vec![0f32; batch * n_embd];
        let mut k = vec![0f32; batch * kv_dim];
        let mut v = vec![0f32; batch * kv_dim];

        for (li, layer) in self.layers.iter().enumerate() {
            // --- attention ---
            for b in 0..batch {
                let hb = rmsnorm(
                    &x[b * n_embd..(b + 1) * n_embd],
                    &layer.attn_norm,
                    cfg.rms_eps,
                );
                h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
            }
            layer.wq.matmul(&h, &mut q, batch);
            layer.wk.matmul(&h, &mut k, batch);
            layer.wv.matmul(&h, &mut v, batch);
            for b in 0..batch {
                if let Some(bias) = &layer.q_bias {
                    for (qi, &bi) in q[b * n_embd..(b + 1) * n_embd].iter_mut().zip(bias) {
                        *qi += bi;
                    }
                }
                if let Some(bias) = &layer.k_bias {
                    for (ki, &bi) in k[b * kv_dim..(b + 1) * kv_dim].iter_mut().zip(bias) {
                        *ki += bi;
                    }
                }
                if let Some(bias) = &layer.v_bias {
                    for (vi, &bi) in v[b * kv_dim..(b + 1) * kv_dim].iter_mut().zip(bias) {
                        *vi += bi;
                    }
                }
            }
            // qk-norm over each row, then rope per head at its own position
            for b in 0..batch {
                let pos = pos0 + b;
                let qb = &mut q[b * n_embd..(b + 1) * n_embd];
                if let Some(w) = &layer.q_norm {
                    qk_norm(qb, w, n_head, cfg.rms_eps);
                }
                self.rope.apply(qb, n_head, pos);
                let kb = &mut k[b * kv_dim..(b + 1) * kv_dim];
                if let Some(w) = &layer.k_norm {
                    qk_norm(kb, w, n_head_kv, cfg.rms_eps);
                }
                self.rope.apply(kb, n_head_kv, pos);
            }

            let (kcache, vcache) = &mut self.kv[li];
            for b in 0..batch {
                let p = pos0 + b;
                kcache[p * kv_dim..(p + 1) * kv_dim]
                    .copy_from_slice(&k[b * kv_dim..(b + 1) * kv_dim]);
                vcache[p * kv_dim..(p + 1) * kv_dim]
                    .copy_from_slice(&v[b * kv_dim..(b + 1) * kv_dim]);
            }

            let mut attn = vec![0f32; batch * n_embd];
            {
                use rayon::prelude::*;
                attn.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
                    let b = i / n_head;
                    let hh = i % n_head;
                    let kvh = hh / group;
                    let qh = &q[i * hd..(i + 1) * hd];
                    let n_pos = pos0 + b + 1;
                    let mut scores = vec![0f32; n_pos];
                    for (tt, s) in scores.iter_mut().enumerate() {
                        let kt = &kcache[tt * kv_dim + kvh * hd..tt * kv_dim + (kvh + 1) * hd];
                        *s = dot(qh, kt) * scale;
                    }
                    softmax(&mut scores);
                    out.fill(0.0);
                    for (tt, &w) in scores.iter().enumerate() {
                        let vt = &vcache[tt * kv_dim + kvh * hd..tt * kv_dim + (kvh + 1) * hd];
                        for j in 0..hd {
                            out[j] += w * vt[j];
                        }
                    }
                });
            }
            let mut attn_out = vec![0f32; batch * n_embd];
            layer.wo.matmul(&attn, &mut attn_out, batch);
            for i in 0..batch * n_embd {
                x[i] += attn_out[i];
            }

            // --- FFN (dense or mixture of experts) ---
            for b in 0..batch {
                let hb = rmsnorm(
                    &x[b * n_embd..(b + 1) * n_embd],
                    &layer.ffn_norm,
                    cfg.rms_eps,
                );
                h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
            }
            let mut ffn_out = vec![0f32; batch * n_embd];
            if let Some(router) = &layer.router {
                // Route every position, then run each expert once over all the
                // positions that picked it: one pass over its weights instead
                // of one per token.
                let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.n_expert];
                for b in 0..batch {
                    let hb = &h[b * n_embd..(b + 1) * n_embd];
                    let mut logits = vec![0f32; cfg.n_expert];
                    router.matvec(hb, &mut logits);
                    softmax(&mut logits);
                    let mut order: Vec<usize> = (0..cfg.n_expert).collect();
                    order.sort_unstable_by(|&a, &c| logits[c].total_cmp(&logits[a]));
                    let top = &order[..cfg.n_expert_used];
                    let wsum: f32 = if cfg.norm_topk {
                        top.iter().map(|&e| logits[e]).sum()
                    } else {
                        1.0
                    };
                    for &e in top {
                        groups[e].push((b, logits[e] / wsum));
                    }
                }
                let parts: Vec<Vec<f32>> = {
                    use rayon::prelude::*;
                    groups
                        .par_iter()
                        .enumerate()
                        .map(|(e, g)| {
                            let m = g.len();
                            if m == 0 {
                                return Ok(Vec::new());
                            }
                            let mut xs = vec![0f32; m * n_embd];
                            for (i, &(b, _)) in g.iter().enumerate() {
                                xs[i * n_embd..(i + 1) * n_embd]
                                    .copy_from_slice(&h[b * n_embd..(b + 1) * n_embd]);
                            }
                            let mut ys = vec![0f32; m * n_embd];
                            layer.experts[e].forward_batch(&xs, &mut ys, m)?;
                            Ok(ys)
                        })
                        .collect::<io::Result<Vec<_>>>()?
                };
                for (e, g) in groups.iter().enumerate() {
                    let ys = &parts[e];
                    for (i, &(b, w)) in g.iter().enumerate() {
                        let out = &mut ffn_out[b * n_embd..(b + 1) * n_embd];
                        for j in 0..n_embd {
                            out[j] += w * ys[i * n_embd + j];
                        }
                    }
                }
                if let Some(shared) = &layer.shared {
                    let mut e_out = vec![0f32; batch * n_embd];
                    shared.forward_batch(&h, &mut e_out, batch)?;
                    for i in 0..batch * n_embd {
                        ffn_out[i] += e_out[i];
                    }
                }
            } else if let Some(dense) = &layer.dense {
                dense.forward_batch(&h, &mut ffn_out, batch)?;
            }
            for i in 0..batch * n_embd {
                x[i] += ffn_out[i];
            }
        }

        let last = &x[(batch - 1) * n_embd..];
        let h = rmsnorm(last, &self.output_norm, cfg.rms_eps);
        let mut logits = vec![0f32; self.output.rows];
        self.output.matvec(&h, &mut logits);
        self.pos += batch;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_matmul_matches_matvec() {
        let mut pseudo = 0x9e37_79b9u32;
        let mut rand_byte = move || {
            pseudo ^= pseudo << 13;
            pseudo ^= pseudo >> 17;
            pseudo ^= pseudo << 5;
            (pseudo >> 3) as u8
        };
        let rows = 8;
        let cols = 256;
        for ty in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K] {
            let bytes = ty.row_bytes(cols) * rows;
            let mut data: Vec<u8> = (0..bytes).map(|_| rand_byte()).collect();
            // Keep the f16 block scales finite (0.125) so both paths stay in range.
            let (bsz, doffs) = match ty {
                GgmlType::Q4_0 => (18, vec![0]),
                GgmlType::Q8_0 => (34, vec![0]),
                GgmlType::Q6K => (210, vec![208]),
                GgmlType::Q4K => (144, vec![0, 2]),
                _ => unreachable!(),
            };
            for blk in data.chunks_exact_mut(bsz) {
                for &d in &doffs {
                    blk[d..d + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                }
            }
            let m = QMat::new(rows, cols, ty, data);
            let batch = 3;
            let xs: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.11).cos())
                .collect();
            let mut batched = vec![0f32; batch * rows];
            m.matmul(&xs, &mut batched, batch);
            for b in 0..batch {
                let mut single = vec![0f32; rows];
                m.matvec(&xs[b * cols..(b + 1) * cols], &mut single);
                for r in 0..rows {
                    let (got, want) = (batched[b * rows + r], single[r]);
                    assert!(
                        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "{ty:?}: batch[{b}][{r}] = {got} != {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_forward_matches_sequential() {
        // A tiny random OLMoE-shaped model: running a prompt as one batch must
        // give the same logits and KV cache as feeding it token by token.
        let (n_embd, n_head, n_layer, n_expert, n_used, n_ff, vocab, ctx) =
            (64, 4, 2, 4, 2, 32, 48, 32);
        let cfg = MoeConfig {
            arch: "olmoe".to_string(),
            n_embd,
            n_layer,
            n_head,
            n_head_kv: n_head,
            head_dim: n_embd / n_head,
            n_expert,
            n_expert_used: n_used,
            n_ff_exp: n_ff,
            n_ff_shared: n_ff,
            vocab_size: vocab,
            n_ctx: ctx,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            norm_topk: false,
        };
        // Built twice from the same seed, so both runs see identical weights
        // (QMat is not Clone) while every layer and expert still differs from
        // its neighbours: a mistake in the batch ordering shows up.
        fn rnd(state: &mut u32) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 17;
            *state ^= *state << 5;
            (*state >> 8) as f32 / 16_777_216.0 - 0.5
        }
        fn vec_of(state: &mut u32, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| rnd(state) * scale).collect()
        }
        fn f32_mat(state: &mut u32, rows: usize, cols: usize, scale: f32) -> QMat {
            let bytes = vec_of(state, rows * cols, scale)
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect();
            QMat::new(rows, cols, GgmlType::F32, bytes)
        }
        let build = || {
            let mut state = 0x2545_f491u32;
            let s = &mut state;
            MoeModel {
                cfg: cfg.clone(),
                token_embd: Mat {
                    rows: vocab,
                    cols: n_embd,
                    data: vec_of(s, vocab * n_embd, 0.3),
                },
                layers: (0..n_layer)
                    .map(|_| Layer {
                        attn_norm: vec_of(s, n_embd, 0.2).iter().map(|x| 1.0 + x).collect(),
                        wq: f32_mat(s, n_embd, n_embd, 0.2),
                        wk: f32_mat(s, n_embd, n_embd, 0.2),
                        wv: f32_mat(s, n_embd, n_embd, 0.2),
                        wo: f32_mat(s, n_embd, n_embd, 0.2),
                        q_bias: None,
                        k_bias: None,
                        v_bias: None,
                        q_norm: None,
                        k_norm: None,
                        ffn_norm: vec_of(s, n_embd, 0.2).iter().map(|x| 1.0 + x).collect(),
                        router: Some(f32_mat(s, n_expert, n_embd, 0.5)),
                        dense: None,
                        experts: (0..n_expert)
                            .map(|_| Ffn {
                                gate: Weights::Resident(f32_mat(s, n_ff, n_embd, 0.2)),
                                up: Weights::Resident(f32_mat(s, n_ff, n_embd, 0.2)),
                                down: Weights::Resident(f32_mat(s, n_embd, n_ff, 0.2)),
                            })
                            .collect(),
                        shared: None,
                    })
                    .collect(),
                output_norm: vec_of(s, n_embd, 0.2).iter().map(|x| 1.0 + x).collect(),
                output: f32_mat(s, vocab, n_embd, 0.3),
                rope: Rope::new(n_embd / n_head, cfg.rope_theta, RopeLayout::HalfSplit),
                kv: (0..n_layer)
                    .map(|_| (vec![0.0; ctx * n_embd], vec![0.0; ctx * n_embd]))
                    .collect(),
                pos: 0,
                store: None,
            }
        };
        let tokens = [3u32, 17, 5, 42, 8];
        let mut sequential = build();
        let mut want = Vec::new();
        for &t in &tokens {
            want = sequential.forward(t).unwrap();
        }
        let mut batched = build();
        let got = batched.forward_tokens(&tokens).unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-3 * b.abs().max(1.0), "{a} != {b}");
        }
        assert_eq!(sequential.pos, batched.pos);
        for (l, ((ks, vs), (kb, vb))) in sequential.kv.iter().zip(&batched.kv).enumerate() {
            for (a, b) in ks.iter().zip(kb) {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "layer {l} k cache differs: {a} != {b}"
                );
            }
            for (a, b) in vs.iter().zip(vb) {
                assert!(
                    (a - b).abs() <= 1e-4,
                    "layer {l} v cache differs: {a} != {b}"
                );
            }
        }
    }

    #[test]
    fn rope_layouts_pair_the_right_dimensions() {
        let theta = 10_000.0;
        let orig = [1.0f32, 2.0, 3.0, 4.0];
        for layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            let rope = Rope::new(4, theta, layout);
            // position 0 leaves the vector untouched
            let mut x = orig;
            rope.apply(&mut x, 1, 0);
            assert_eq!(x, orig, "{layout:?}");
            // a rotation preserves the norm of each pair
            let mut y = orig;
            rope.apply(&mut y, 1, 7);
            let pairs = match layout {
                RopeLayout::HalfSplit => [(0, 2), (1, 3)],
                RopeLayout::Interleaved => [(0, 1), (2, 3)],
            };
            for (i, j) in pairs {
                let before = orig[i] * orig[i] + orig[j] * orig[j];
                let after = y[i] * y[i] + y[j] * y[j];
                assert!((before - after).abs() < 1e-5, "{layout:?} pair ({i},{j})");
            }
            // and rotates the pair the layout says it does, with the frequency
            // of that pair's index (inv_freq[0] is 1.0 for the first pair)
            let (s, c) = 7.0f32.sin_cos();
            let (i, j) = pairs[0];
            assert!(
                (y[i] - (orig[i] * c - orig[j] * s)).abs() < 1e-6,
                "{layout:?}"
            );
            assert!(
                (y[j] - (orig[j] * c + orig[i] * s)).abs() < 1e-6,
                "{layout:?}"
            );
        }
        // the two layouts act on different dimensions
        let mut half = orig;
        let mut inter = orig;
        Rope::new(4, theta, RopeLayout::HalfSplit).apply(&mut half, 1, 3);
        Rope::new(4, theta, RopeLayout::Interleaved).apply(&mut inter, 1, 3);
        assert_ne!(half, inter);
        // every head is rotated around its own dimensions
        let rope = Rope::new(4, theta, RopeLayout::Interleaved);
        let mut two_heads = [orig[0], orig[1], orig[2], orig[3], 0.0, 0.0, 0.0, 0.0];
        rope.apply(&mut two_heads, 2, 5);
        assert_eq!(two_heads[4..], [0.0; 4]);
    }

    #[test]
    fn qk_norm_normalizes_per_head_or_whole_vector() {
        let x = [3.0f32, 0.0, 0.0, 1.0, 0.0, 4.0, 0.0, 2.0];
        // a weight of head_dim is shared by every head
        let mut per_head = x;
        qk_norm(&mut per_head, &[1.0; 4], 2, 0.0);
        for h in 0..2 {
            let ss: f32 = per_head[h * 4..(h + 1) * 4].iter().map(|v| v * v).sum();
            assert!((ss - 4.0).abs() < 1e-5, "head {h} has norm² {ss}");
        }
        // a weight of the whole vector normalizes it in one go
        let mut whole = x;
        qk_norm(&mut whole, &[1.0; 8], 2, 0.0);
        let ss: f32 = whole.iter().map(|v| v * v).sum();
        assert!((ss - 8.0).abs() < 1e-5);
        assert_ne!(per_head, whole);
        // the weight scales the normalized value
        let mut scaled = x;
        qk_norm(&mut scaled, &[2.0; 4], 2, 0.0);
        for (a, b) in scaled.iter().zip(&per_head) {
            assert!((a - 2.0 * b).abs() < 1e-5);
        }
    }

    /// A tiny dense Qwen3-style model: attention biases, per-head qk-norm,
    /// interleaved rope, a plain FFN and tied embeddings (no `output.weight`).
    struct DenseFixture {
        n_embd: usize,
        n_head: usize,
        hd: usize,
        n_ff: usize,
        vocab: usize,
        eps: f32,
        theta: f32,
        embd: Vec<f32>,
        attn_norm: Vec<f32>,
        wq: Vec<f32>,
        bq: Vec<f32>,
        wk: Vec<f32>,
        bk: Vec<f32>,
        wv: Vec<f32>,
        bv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        wg: Vec<f32>,
        wu: Vec<f32>,
        wd: Vec<f32>,
        out_norm: Vec<f32>,
    }

    fn matvec(w: &[f32], x: &[f32], rows: usize) -> Vec<f32> {
        (0..rows)
            .map(|r| dot(&w[r * x.len()..(r + 1) * x.len()], x))
            .collect()
    }

    fn head_rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let scale = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(&v, &g)| v * scale * g).collect()
    }

    /// ggml's "normal" rope: pairs (2i, 2i+1), as the Qwen converter leaves them.
    fn rope_normal(x: &mut [f32], pos: usize, theta: f32) {
        let hd = x.len();
        for i in 0..hd / 2 {
            let inv = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
            let (s, c) = (inv * pos as f32).sin_cos();
            let (a, b) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = a * c - b * s;
            x[2 * i + 1] = b * c + a * s;
        }
    }

    impl DenseFixture {
        fn new() -> Self {
            let (n_embd, n_head, hd, n_ff, vocab) = (8usize, 2usize, 4usize, 12usize, 6usize);
            let mut s = 0x1234_5678u32;
            let state = &mut s;
            let take = |state: &mut u32, n: usize, scale: f32| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        *state ^= *state << 13;
                        *state ^= *state >> 17;
                        *state ^= *state << 5;
                        ((*state >> 8) as f32 / 16_777_216.0 - 0.5) * scale
                    })
                    .collect()
            };
            let unit = |state: &mut u32, n: usize| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        *state ^= *state << 13;
                        *state ^= *state >> 17;
                        *state ^= *state << 5;
                        1.0 + (*state >> 8) as f32 / 16_777_216.0 * 0.5
                    })
                    .collect()
            };
            Self {
                n_embd,
                n_head,
                hd,
                n_ff,
                vocab,
                eps: 1e-5,
                theta: 10_000.0,
                embd: take(state, vocab * n_embd, 0.4),
                attn_norm: unit(state, n_embd),
                wq: take(state, n_embd * n_embd, 0.4),
                bq: take(state, n_embd, 0.2),
                wk: take(state, n_embd * n_embd, 0.4),
                bk: take(state, n_embd, 0.2),
                wv: take(state, n_embd * n_embd, 0.4),
                bv: take(state, n_embd, 0.2),
                wo: take(state, n_embd * n_embd, 0.4),
                q_norm: unit(state, hd),
                k_norm: unit(state, hd),
                ffn_norm: unit(state, n_embd),
                wg: take(state, n_ff * n_embd, 0.4),
                wu: take(state, n_ff * n_embd, 0.4),
                wd: take(state, n_embd * n_ff, 0.4),
                out_norm: unit(state, n_embd),
            }
        }

        /// Naive single-token-at-a-time causal forward, written from the maths
        /// rather than from `forward_tokens`.
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (n_embd, n_head, hd, n_ff, eps) =
                (self.n_embd, self.n_head, self.hd, self.n_ff, self.eps);
            let mut keys: Vec<Vec<f32>> = Vec::new();
            let mut vals: Vec<Vec<f32>> = Vec::new();
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| self.embd[t as usize * n_embd..(t as usize + 1) * n_embd].to_vec())
                .collect();
            for (pos, cur) in x.iter_mut().enumerate() {
                let h = rmsnorm(cur, &self.attn_norm, eps);
                let mut q = matvec(&self.wq, &h, n_embd);
                let mut k = matvec(&self.wk, &h, n_embd);
                let mut v = matvec(&self.wv, &h, n_embd);
                for (o, b) in [
                    (q.as_mut_slice(), &self.bq),
                    (k.as_mut_slice(), &self.bk),
                    (v.as_mut_slice(), &self.bv),
                ] {
                    for (o, b) in o.iter_mut().zip(b) {
                        *o += b;
                    }
                }
                for hh in 0..n_head {
                    let s = hh * hd..(hh + 1) * hd;
                    let qn = head_rmsnorm(&q[s.clone()], &self.q_norm, eps);
                    q[s.clone()].copy_from_slice(&qn);
                    let kn = head_rmsnorm(&k[s.clone()], &self.k_norm, eps);
                    k[s.clone()].copy_from_slice(&kn);
                    rope_normal(&mut q[s.clone()], pos, self.theta);
                    rope_normal(&mut k[s.clone()], pos, self.theta);
                }
                keys.push(k);
                vals.push(v);
                let mut attn = vec![0f32; n_embd];
                for hh in 0..n_head {
                    let qh = &q[hh * hd..(hh + 1) * hd];
                    let mut scores: Vec<f32> = (0..=pos)
                        .map(|t| dot(qh, &keys[t][hh * hd..(hh + 1) * hd]) / (hd as f32).sqrt())
                        .collect();
                    softmax(&mut scores);
                    for (t, w) in scores.iter().enumerate() {
                        for j in 0..hd {
                            attn[hh * hd + j] += w * vals[t][hh * hd + j];
                        }
                    }
                }
                let o = matvec(&self.wo, &attn, n_embd);
                for (xi, oi) in cur.iter_mut().zip(&o) {
                    *xi += oi;
                }
                let h2 = rmsnorm(cur, &self.ffn_norm, eps);
                let g = matvec(&self.wg, &h2, n_ff);
                let u = matvec(&self.wu, &h2, n_ff);
                let gu: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                let d = matvec(&self.wd, &gu, n_embd);
                for (xi, di) in cur.iter_mut().zip(&d) {
                    *xi += di;
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, eps);
            matvec(&self.embd, &h, self.vocab)
        }

        /// Write the model as a GGUF, with no `output.weight` (tied embeddings).
        fn write_gguf(&self, path: &std::path::Path) {
            use MetaValue::*;
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", String("qwen3".into())),
                ("qwen3.embedding_length", U32(self.n_embd as u32)),
                ("qwen3.block_count", U32(1)),
                ("qwen3.attention.head_count", U32(self.n_head as u32)),
                ("qwen3.attention.head_count_kv", U32(self.n_head as u32)),
                ("qwen3.attention.key_length", U32(self.hd as u32)),
                ("qwen3.feed_forward_length", U32(self.n_ff as u32)),
                ("qwen3.context_length", U32(16)),
                ("qwen3.attention.layer_norm_rms_epsilon", F32(self.eps)),
                ("qwen3.rope.freq_base", F32(self.theta)),
                (
                    "tokenizer.ggml.tokens",
                    Array((0..self.vocab).map(|i| String(format!("t{i}"))).collect()),
                ),
            ];
            let (e, hd, ff, v) = (self.n_embd, self.hd, self.n_ff, self.vocab);
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = vec![
                ("token_embd.weight", vec![e as u64, v as u64], &self.embd),
                ("blk.0.attn_norm.weight", vec![e as u64], &self.attn_norm),
                ("blk.0.attn_q.weight", vec![e as u64, e as u64], &self.wq),
                ("blk.0.attn_q.bias", vec![e as u64], &self.bq),
                ("blk.0.attn_k.weight", vec![e as u64, e as u64], &self.wk),
                ("blk.0.attn_k.bias", vec![e as u64], &self.bk),
                ("blk.0.attn_v.weight", vec![e as u64, e as u64], &self.wv),
                ("blk.0.attn_v.bias", vec![e as u64], &self.bv),
                (
                    "blk.0.attn_output.weight",
                    vec![e as u64, e as u64],
                    &self.wo,
                ),
                ("blk.0.attn_q_norm.weight", vec![hd as u64], &self.q_norm),
                ("blk.0.attn_k_norm.weight", vec![hd as u64], &self.k_norm),
                ("blk.0.ffn_norm.weight", vec![e as u64], &self.ffn_norm),
                ("blk.0.ffn_gate.weight", vec![e as u64, ff as u64], &self.wg),
                ("blk.0.ffn_up.weight", vec![e as u64, ff as u64], &self.wu),
                ("blk.0.ffn_down.weight", vec![ff as u64, e as u64], &self.wd),
                ("output_norm.weight", vec![e as u64], &self.out_norm),
            ];
            write_gguf(path, &meta, &tensors);
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    /// Minimal GGUF writer: F32 tensors, string arrays, 32-byte alignment.
    fn write_gguf(
        path: &std::path::Path,
        meta: &[(&str, MetaValue)],
        tensors: &[(&str, Vec<u64>, &[f32])],
    ) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (key, value) in meta {
            push_str(&mut buf, key);
            match value {
                MetaValue::U32(v) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                MetaValue::F32(v) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                MetaValue::String(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, s);
                }
                MetaValue::Array(a) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes()); // element type: string
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for e in a {
                        if let MetaValue::String(s) = e {
                            push_str(&mut buf, s);
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        let mut offset = 0u64;
        for (name, dims, data) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += (data.len() * 4).div_ceil(32) as u64 * 32;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for (_, _, data) in tensors {
            for v in data.iter() {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    #[test]
    fn dense_qwen3_gguf_matches_a_reference_forward() {
        let fixture = DenseFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-qwen3-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeConfig, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let tokens = [5u32, 1, 4];
            let logits = model.forward_tokens(&tokens)?;
            Ok((model.cfg.clone(), logits))
        })();
        std::fs::remove_file(&path).ok();
        let (cfg, logits) = result.unwrap();

        assert_eq!(cfg.arch, "qwen3");
        assert_eq!(cfg.head_dim, fixture.hd);
        assert!(!cfg.is_moe());
        assert_eq!(MoeConfig::rope_layout(&cfg.arch), RopeLayout::Interleaved);

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }
}
