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
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shared: usize,
    pub vocab_size: usize,
    pub n_ctx: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// renormalize the top-K routing probabilities to sum to 1
    /// (`norm_topk_prob`; false for OLMoE)
    pub norm_topk: bool,
}

impl MoeConfig {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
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
        if arch != "olmoe" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("expected architecture 'olmoe', got '{arch}'"),
            ));
        }
        let p = |k: &str| format!("{arch}.{k}");
        let n_embd = get_u(&p("embedding_length"))?;
        let n_head = get_u(&p("attention.head_count"))?;
        Ok(Self {
            n_embd,
            n_layer: get_u(&p("block_count"))?,
            n_head,
            n_head_kv: get_u(&p("attention.head_count_kv")).unwrap_or(n_head),
            n_expert: get_u(&p("expert_count"))?,
            n_expert_used: get_u(&p("expert_used_count"))?,
            n_ff_exp: get_u(&p("expert_feed_forward_length"))
                .or_else(|_| get_u(&p("feed_forward_length")))?,
            n_ff_shared: get_u(&p("feed_forward_length"))?,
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

/// Rotary position embedding tables.
pub struct Rope {
    dim: usize,
    inv_freq: Vec<f32>,
}

impl Rope {
    pub fn new(dim: usize, theta: f32) -> Self {
        let inv_freq = (0..dim / 2)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
            .collect();
        Self { dim, inv_freq }
    }

    /// Apply rope in place to `x` [n_head, dim] at position `pos`.
    ///
    /// Rotates the pair (i, i + dim/2) of each head, the layout OLMoE was
    /// trained with (HF `rotate_half`, as in upstream `rope_head`).
    pub fn apply(&self, x: &mut [f32], n_head: usize, pos: usize) {
        let d = self.dim;
        let h2 = d / 2;
        for h in 0..n_head {
            let base = h * d;
            for i in 0..h2 {
                let (s, c) = (self.inv_freq[i] * pos as f32).sin_cos();
                let a = x[base + i];
                let b = x[base + i + h2];
                x[base + i] = a * c - b * s;
                x[base + i + h2] = b * c + a * s;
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
    /// per-layer q/k RMS-norm weights, applied before rope (optional)
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub router: QMat,
    pub experts: Vec<Ffn>,
    /// shared expert FFN (absent in models without one)
    pub shared: Option<Ffn>,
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
            let experts: Vec<Ffn> = match &store {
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
            };
            let optional_vec = |name: &str| -> io::Result<Option<Vec<f32>>> {
                if g.tensor(&p(name)).is_none() {
                    return Ok(None);
                }
                Ok(Some(load_tensor_f32(&g, &p(name))?.1))
            };
            let shared = if g.tensor(&p("ffn_gate.weight")).is_some() {
                Some(Ffn {
                    gate: Weights::Resident(load_qmat(&g, &p("ffn_gate.weight"))?),
                    up: Weights::Resident(load_qmat(&g, &p("ffn_up.weight"))?),
                    down: Weights::Resident(load_qmat(&g, &p("ffn_down.weight"))?),
                })
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: load_tensor_f32(&g, &p("attn_norm.weight"))?.1,
                wq: load_qmat(&g, &p("attn_q.weight"))?,
                wk: load_qmat(&g, &p("attn_k.weight"))?,
                wv: load_qmat(&g, &p("attn_v.weight"))?,
                wo: load_qmat(&g, &p("attn_output.weight"))?,
                q_norm: optional_vec("attn_q_norm.weight")?,
                k_norm: optional_vec("attn_k_norm.weight")?,
                ffn_norm: load_tensor_f32(&g, &p("ffn_norm.weight"))?.1,
                router: load_qmat(&g, &p("ffn_gate_inp.weight"))?,
                experts,
                shared,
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
        Ok(Self {
            rope: Rope::new(cfg.head_dim(), cfg.rope_theta),
            token_embd,
            layers,
            output_norm: load_tensor_f32(&g, "output_norm.weight")?.1,
            output: load_qmat(&g, "output.weight")?,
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
            // qk-norm over each row, then rope per head at its own position
            for b in 0..batch {
                let pos = pos0 + b;
                let qb = &mut q[b * n_embd..(b + 1) * n_embd];
                if let Some(w) = &layer.q_norm {
                    let n = rmsnorm(qb, w, cfg.rms_eps);
                    qb.copy_from_slice(&n);
                }
                self.rope.apply(qb, n_head, pos);
                let kb = &mut k[b * kv_dim..(b + 1) * kv_dim];
                if let Some(w) = &layer.k_norm {
                    let n = rmsnorm(kb, w, cfg.rms_eps);
                    kb.copy_from_slice(&n);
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

            // --- MoE ---
            for b in 0..batch {
                let hb = rmsnorm(
                    &x[b * n_embd..(b + 1) * n_embd],
                    &layer.ffn_norm,
                    cfg.rms_eps,
                );
                h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
            }
            let mut moe_out = vec![0f32; batch * n_embd];
            {
                // Route every position, then run each expert once over all the
                // positions that picked it: one pass over its weights instead
                // of one per token.
                let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.n_expert];
                for b in 0..batch {
                    let hb = &h[b * n_embd..(b + 1) * n_embd];
                    let mut logits = vec![0f32; cfg.n_expert];
                    layer.router.matvec(hb, &mut logits);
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
                        let out = &mut moe_out[b * n_embd..(b + 1) * n_embd];
                        for j in 0..n_embd {
                            out[j] += w * ys[i * n_embd + j];
                        }
                    }
                }
                if let Some(shared) = &layer.shared {
                    let mut e_out = vec![0f32; batch * n_embd];
                    shared.forward_batch(&h, &mut e_out, batch)?;
                    for i in 0..batch * n_embd {
                        moe_out[i] += e_out[i];
                    }
                }
            }
            for i in 0..batch * n_embd {
                x[i] += moe_out[i];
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
            n_embd,
            n_layer,
            n_head,
            n_head_kv: n_head,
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
                        q_norm: None,
                        k_norm: None,
                        ffn_norm: vec_of(s, n_embd, 0.2).iter().map(|x| 1.0 + x).collect(),
                        router: f32_mat(s, n_expert, n_embd, 0.5),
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
                rope: Rope::new(n_embd / n_head, cfg.rope_theta),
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
}
