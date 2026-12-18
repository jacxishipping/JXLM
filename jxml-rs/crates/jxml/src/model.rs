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
    /// value width per head (`attention.value_length`); 0 when the model
    /// keeps it equal to `head_dim`
    pub v_head_dim: usize,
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
    /// epsilon of the weightless post-norms (`post_norm_epsilon`); equals
    /// `rms_eps` when the file has none
    pub post_eps: f32,
    pub rope_theta: f32,
    /// renormalize the top-K routing probabilities to sum to 1
    /// (`norm_topk_prob`; false for OLMoE)
    pub norm_topk: bool,
    /// route with a sigmoid over the router logits instead of a softmax
    /// (`expert_gating_func` 2; Flint and Muse Spark)
    pub router_sigmoid: bool,
    /// logits are multiplied by this before sampling (`logit_scale`)
    pub logit_scale: f32,
    /// logits are capped to `softcap * tanh(x / softcap)` when non-zero
    /// (`final_logit_softcapping`)
    pub logit_softcap: f32,
    /// routed expert outputs are scaled by this before the shared expert is
    /// added (`expert_weights_scale`)
    pub routed_scale: f32,
    /// the router logits are multiplied by this before the gating function
    /// (Muse Spark's `output_multiplier`, which also scales the logits)
    pub router_scale: f32,
    /// RMS-normalise the token embedding without a weight (Muse Spark)
    pub embed_norm: bool,
    /// DeltaNet key heads (`ssm.group_count`) of the Qwen3.5/3.6 linear layers
    pub dn_k_heads: usize,
    /// DeltaNet value heads (`ssm.time_step_rank`)
    pub dn_v_heads: usize,
    /// DeltaNet key width per head (`ssm.state_size`)
    pub dn_k_dim: usize,
    /// DeltaNet value width per head (`ssm.inner_size / ssm.time_step_rank`)
    pub dn_v_dim: usize,
    /// DeltaNet depthwise convolution taps (`ssm.conv_kernel`)
    pub dn_conv_k: usize,
    /// every `full_attention_interval`-th Qwen3.5/3.6 layer is full attention
    /// (`full_attention_interval`, default 4)
    pub full_attention_interval: usize,
    /// Kimi-K3 KDA heads and per-head width (`linear_attn.head_count`,
    /// `linear_attn.head_dim`)
    pub kda_heads: usize,
    pub kda_hd: usize,
    /// KDA depthwise convolution taps (`linear_attn.conv_kernel`)
    pub kda_conv_k: usize,
    /// lower bound of the KDA decay gate (`linear_attn.gate_lower_bound`)
    pub gate_lb: f32,
    /// layers per Kimi-K3 AttnRes block (`attn_res_block_size`)
    pub res_bs: usize,
    /// SiTU-GLU bounds `(beta, linear_beta)` of the Kimi-K3 experts
    pub situ: Option<(f32, f32)>,
    /// Inkling's learned relative-position bias: width of the per-head
    /// mixing vector and the number of distances the layer banks cover
    /// (`relative_bias_dim`, `relative_bias_extent`)
    pub d_rel: usize,
    pub rel_extent: usize,
    /// Inkling's log-length scaling: past `log_floor` positions the score
    /// scale of a global layer grows by `log_alpha * ln(pos / log_floor)`
    pub log_floor: f32,
    pub log_alpha: f32,
    /// Inkling's depthwise short-convolution width (`sconv_kernel_size`)
    pub sconv_k: usize,
    /// Inkling divides the final hidden vector by this before the output
    /// projection (`logits_mup_width_multiplier`)
    pub mup: f32,
    /// shared experts per MoE layer (`expert_shared_count`)
    pub n_shared: usize,
    /// Inkling's routing: the shared experts' gate rows sit after the routed
    /// ones in the router, and every weight (routed and shared) is
    /// renormalised together, including `expert_weights_scale`
    pub inkling: bool,
    /// Inkling-2 (`inkling2`, `inkling2_loop`): Inkling's stack with block
    /// attention residuals, L2-clipped q/k instead of RMSNorm, a sink logit
    /// and a loop that reruns a middle band of layers from its own input
    pub inkling2: bool,
    /// The loop's passes over weight layers `loop_start..loop_end`
    /// (`num_loops` / `loop.count`); 1 without a loop
    pub loop_passes: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    /// Rank of the loop's per-site message gates (`loop.gate_rank`)
    pub loop_rank: usize,
    /// Layers as they run: `n_layer + (loop_passes - 1) * (loop_end - loop_start)`.
    /// Every state layer keeps its own KV cache and convolution state.
    pub n_state: usize,
    /// The file's per-layer arrays run in application order, the loop's
    /// passes one after the other (`inkling2`, whose `block_count` counts
    /// the passes), rather than in the checkpoint's layer order
    pub app_order: bool,
    /// L2 clip thresholds of the query/key rows and of the per-head
    /// relative-bias vector (`qk_clip_threshold`, `rel_clip_threshold`)
    pub qk_clip: f32,
    pub rel_clip: f32,
    /// Layers per block of Inkling-2's attention residuals
    /// (`attn_res.block_size`): at a block's first layer the stream restarts
    /// from the attention output and the block keeps its input
    pub res_block: usize,
    /// Inkling-2's expert softcaps `(gate, up)` (`mlp_gate_softcap`,
    /// `mlp_up_softcap`), which replace SwiGLU
    pub gate_cap: f32,
    pub up_cap: f32,
    /// GLM-5.3's mHC: residual streams carried through every sub-layer, each
    /// site mixing them with a learned map (`hc_mult`)
    pub hc_mult: usize,
    /// Sinkhorn iterations of the mHC combination matrix (`hc_iters`)
    pub hc_iters: usize,
    /// epsilon of the mHC Sinkhorn normalisation (`hc_eps`)
    pub hc_eps: f32,
    /// GLM-5.3's clamped SwiGLU: the gate is capped at this and the up path
    /// clamped to its symmetric range; 0 disables the clamp (`swiglu_limit`)
    pub swiglu_limit: f32,
    /// GLM-5.3's sparse indexer of a full-attention layer: pools kept per
    /// query and expanded to positions (`index_topk`)
    pub index_topk: usize,
    /// indexer heads and their width (`index_nh`, `index_hd`)
    pub index_nh: usize,
    pub index_hd: usize,
    /// positions per pooled indexer entry, and whether a tail pool of
    /// leftovers is appended (`index_kpool`, `index_kpool_tail`)
    pub index_kpool: usize,
    pub index_kpool_tail: bool,
    /// GLM-5.3 (`glm5-next`): mHC residual streams, alternating KDA and MLA
    /// layers, a sparse indexer on the full ones, NoPE attention
    pub glm53: bool,
}

/// Architectures whose GGUF layout this engine knows how to read and run.
///
/// All of them follow the llama.cpp tensor naming (`blk.N.attn_q.weight`,
/// `blk.N.ffn_gate_exps.weight`, ...), so the loader is shared and only the
/// per-architecture details differ.
const SUPPORTED_ARCHS: &[&str] = &[
    "glm-dsa",
    "glm5-next",
    "flint",
    "inkling",
    "inkling2",
    "inkling2_loop",
    "kimi-k3",
    "lfm3",
    "mimo2",
    "mistral-large4",
    "muse-spark",
    "olmoe",
    "qwen3",
    "qwen35",
    "qwen35moe",
    "qwen3moe",
];

/// Architectures upstream colibri handles that JXML cannot run yet, with the
/// mechanism each one needs. They are refused by name instead of failing on a
/// missing tensor.
fn unsupported_reason(arch: &str) -> Option<&'static str> {
    Some(match arch {
        "deepseek4" | "deepseek41" => "MLA attention with a sparse indexer",
        "qwen4exp" | "qwen4moe" => "hybrid linear attention, PLE and MTP heads",
        "qwenimage" => "it is a diffusion image model, not a text LLM",
        _ => return None,
    })
}

impl MoeConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Width of one value head: `attention.value_length` when the file
    /// states it, else the key width.
    pub fn v_head_dim(&self) -> usize {
        if self.v_head_dim == 0 {
            self.head_dim
        } else {
            self.v_head_dim
        }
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
            // LFM3 rotates the pairs (j, j + head_dim/2) on a prefix of the
            // head only, which is the HF layout; Muse Spark stores
            // llama.cpp-permuted rotary rows, which the loader un-permutes.
            // Qwen3.5/3.6 (qwen35.c rope_head_partial) also rotates (j, j + d/2)
            "olmoe" | "lfm3" | "muse-spark" | "qwen35" | "qwen35moe" | "kimi-k3" | "mimo2" => {
                RopeLayout::HalfSplit
            }
            _ => RopeLayout::Interleaved,
        }
    }

    /// The checkpoint layer state layer `v` runs: past `n_layer` the loop's
    /// layers repeat in order (colibri's `ink_wl`).
    pub fn weight_layer(&self, v: usize) -> usize {
        if v < self.n_layer || self.loop_passes <= 1 {
            v.min(self.n_layer.saturating_sub(1))
        } else {
            self.loop_start + (v - self.n_layer) % (self.loop_end - self.loop_start)
        }
    }

    /// The state layer weight layer `layer` runs on in pass `pass`
    /// (colibri's `ink_sl`).
    pub fn state_layer(&self, pass: usize, layer: usize) -> usize {
        if pass == 0 || self.loop_passes <= 1 {
            layer
        } else {
            self.n_layer + (pass - 1) * (self.loop_end - self.loop_start) + (layer - self.loop_start)
        }
    }

    /// Index of checkpoint layer `l` in a per-layer array written in
    /// application order.
    pub fn app_index(&self, l: usize) -> usize {
        if self.app_order && self.loop_passes > 1 && l >= self.loop_end {
            l + (self.loop_passes - 1) * (self.loop_end - self.loop_start)
        } else {
            l
        }
    }

    /// Entry `l` of a per-layer array that may run in application order
    /// (length `n_state`) or in checkpoint order (length `n_layer`).
    pub fn per_layer_at<T: Copy>(&self, arr: &[T], l: usize) -> Option<T> {
        if arr.len() > self.n_layer {
            arr.get(self.app_index(l)).copied()
        } else {
            arr.get(l).copied()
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
        // Head geometry is sometimes stored per layer (MiMo-V2's hybrid
        // stack has a different width for full and sliding layers); the
        // model-wide value is then the widest layer.
        let get_um = |k: &str| -> io::Result<usize> {
            match g.get_meta(k) {
                Some(MetaValue::Array(a)) => a
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .max()
                    .map(|v| v as usize)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("empty metadata {k}"))
                    }),
                _ => get_u(k),
            }
        };
        let arch = g
            .get_meta("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if !SUPPORTED_ARCHS.contains(&arch.as_str()) {
            let detail = match unsupported_reason(&arch) {
                Some(reason) => format!(": {reason}"),
                None => String::new(),
            };
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "unsupported architecture '{arch}'{detail} (supported: {})",
                    SUPPORTED_ARCHS.join(", ")
                ),
            ));
        }
        let p = |k: &str| format!("{arch}.{k}");
        let meta_u = |k: &str| {
            g.get_meta(&p(k))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        // a number the writer may have stored as a float or an integer
        let meta_f = |k: &str| {
            g.get_meta(&p(k))
                .and_then(|v| v.as_f32().or_else(|| v.as_u64().map(|u| u as f32)))
        };
        // Inkling-2 shipped two generations of metadata names; the loop's
        // keys differ between the two GGUF layouts too
        let first_u = |keys: &[&str]| keys.iter().find_map(|k| meta_u(k));
        let first_f = |keys: &[&str]| keys.iter().find_map(|k| meta_f(k));
        // Inkling: a no-rope hybrid stack with a learned relative-position
        // bias, short convolutions around the sub-layers and shared experts
        let inkling2 = arch == "inkling2" || arch == "inkling2_loop";
        let inkling = arch == "inkling" || inkling2;
        // `block_count` counts the layers as they run in the `inkling2`
        // layout and the checkpoint's layers in the `inkling2_loop` one;
        // the loop's passes repeat `loop_start..loop_end`
        let blocks = get_u(&p("block_count"))?;
        let loop_passes = if inkling2 {
            first_u(&["num_loops", "loop.count"]).unwrap_or(1)
        } else {
            1
        };
        let (loop_start, loop_end) = if inkling2 && loop_passes > 1 {
            (
                first_u(&["loop.core_start", "loop.start"]).unwrap_or(0),
                first_u(&["loop.core_end", "loop.end"]).unwrap_or(0),
            )
        } else {
            (0, 0)
        };
        let loop_rank = if inkling2 && loop_passes > 1 {
            first_u(&["loop.gate_rank"]).unwrap_or(0)
        } else {
            0
        };
        let loop_extra = if loop_passes > 1 {
            (loop_passes - 1) * (loop_end - loop_start)
        } else {
            0
        };
        let (n_layer, n_state) = if !inkling2 {
            (blocks, blocks)
        } else if arch == "inkling2" {
            (blocks.saturating_sub(loop_extra), blocks)
        } else {
            (blocks, blocks + loop_extra)
        };
        let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
        if n_layer == 0 || n_state < n_layer {
            return Err(bad(format!(
                "Inkling-2: block_count {blocks} with {loop_passes} passes over {loop_start}..{loop_end}"
            )));
        }
        if loop_passes > 1
            && (!(1..=16).contains(&loop_passes)
                || loop_start == 0
                || loop_start >= loop_end
                || loop_end > n_layer
                || !(1..=4096).contains(&loop_rank))
        {
            return Err(bad(format!(
                "Inkling-2 loop: {loop_passes} passes over layers {loop_start}..{loop_end} of {n_layer}, gate rank {loop_rank}"
            )));
        }
        let n_embd = get_u(&p("embedding_length"))?;
        let n_head = get_um(&p("attention.head_count"))?;
        let n_expert = get_u(&p("expert_count")).unwrap_or(0);
        let n_ff = get_u(&p("feed_forward_length"))?;
        let rms_eps = g
            .get_meta(&p("attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let logit_scale = g
            .get_meta(&p("logit_scale"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1.0);
        let muse = arch == "muse-spark";
        let qwen35 = arch == "qwen35" || arch == "qwen35moe";
        // Kimi-K3's router is always a sigmoid top-k with renormalised weights
        let kimi = arch == "kimi-k3";
        // GLM-5.3: mHC residual streams, KDA and MLA layers, a sparse indexer
        let glm53 = arch == "glm5-next";
        // DeltaNet widths, only present in the Qwen3.5/3.6 hybrid files
        let dn_v_heads = get_u(&p("ssm.time_step_rank")).unwrap_or(0);
        let dn_inner = get_u(&p("ssm.inner_size")).unwrap_or(0);
        Ok(Self {
            arch: arch.clone(),
            n_embd,
            n_layer,
            n_head,
            // LFM3 stores one kv-head count per layer, 0 on its convolution
            // layers; every attention layer shares the same count
            n_head_kv: match g.get_meta(&p("attention.head_count_kv")) {
                Some(MetaValue::Array(a)) => a
                    .iter()
                    .filter_map(|v| v.as_u64())
                    .filter(|&v| v > 0)
                    .max()
                    .unwrap_or(n_head as u64) as usize,
                Some(v) => v.as_u64().unwrap_or(n_head as u64) as usize,
                None => n_head,
            },
            head_dim: get_um(&p("attention.key_length")).unwrap_or(n_embd / n_head),
            v_head_dim: get_um(&p("attention.value_length")).unwrap_or(0),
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
            rms_eps,
            post_eps: g
                .get_meta(&p("post_norm_epsilon"))
                .and_then(|v| v.as_f32())
                .unwrap_or(rms_eps),
            rope_theta: g
                .get_meta(&p("rope.freq_base"))
                .and_then(|v| v.as_f32())
                .unwrap_or(10_000.0),
            norm_topk: kimi
                || inkling
                || glm53
                || matches!(
                    g.get_meta(&p("expert_weights_norm"))
                        .or_else(|| g.get_meta("norm_topk_prob")),
                    Some(MetaValue::Bool(true)) | Some(MetaValue::U32(1))
                ),
            router_sigmoid: kimi
                || inkling
                || glm53
                || g.get_meta(&p("expert_gating_func"))
                    .and_then(|v| v.as_u64())
                    .is_some_and(|v| v == 2),
            logit_scale,
            logit_softcap: g
                .get_meta(&p("final_logit_softcapping"))
                .and_then(|v| v.as_f32())
                .unwrap_or(0.0),
            routed_scale: g
                .get_meta(&p("expert_weights_scale"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0),
            // Muse Spark scales its router logits by the same multiplier it
            // applies to the output logits
            router_scale: if muse { logit_scale } else { 1.0 },
            embed_norm: muse || inkling,
            dn_k_heads: get_u(&p("ssm.group_count")).unwrap_or(0),
            dn_v_heads,
            dn_k_dim: get_u(&p("ssm.state_size")).unwrap_or(0),
            dn_v_dim: dn_inner.checked_div(dn_v_heads).unwrap_or(0),
            dn_conv_k: get_u(&p("ssm.conv_kernel")).unwrap_or(0),
            full_attention_interval: if qwen35 {
                get_u(&p("full_attention_interval")).unwrap_or(4)
            } else {
                0
            },
            kda_heads: get_u(&p("linear_attn.head_count")).unwrap_or(0),
            kda_hd: get_u(&p("linear_attn.head_dim")).unwrap_or(0),
            kda_conv_k: get_u(&p("linear_attn.conv_kernel")).unwrap_or(0),
            gate_lb: g
                .get_meta(&p("linear_attn.gate_lower_bound"))
                .and_then(|v| v.as_f32())
                .unwrap_or(-5.0),
            res_bs: first_u(&["attn_res_block_size", "attn_res.block_size"]).unwrap_or(0),
            situ: match (
                first_f(&["activation_situ_beta", "mlp_gate_softcap"]),
                first_f(&["activation_situ_linear_beta", "mlp_up_softcap"]),
            ) {
                (Some(a), Some(b)) => Some((a, b)),
                _ => None,
            },
            d_rel: first_u(&[
                "attention.relative_bias_dim",
                "d_rel",
                "attention.relative_length",
            ])
            .unwrap_or(0),
            rel_extent: first_u(&[
                "attention.relative_bias_extent",
                "rel_extent",
                "attention.relative_extent",
            ])
            .unwrap_or(0),
            log_floor: first_f(&["log_scaling_n_floor", "attention.log_scale_floor"])
                .unwrap_or(0.0),
            log_alpha: first_f(&["log_scaling_alpha", "attention.log_scale_alpha"])
                .unwrap_or(0.0),
            sconv_k: first_u(&[
                "sconv_kernel_size",
                "shortconv_kernel",
                "shortconv.l_cache",
            ])
            .unwrap_or(0),
            mup: g
                .get_meta(&p("logits_mup_width_multiplier"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0),
            n_shared: get_u(&p("expert_shared_count")).unwrap_or(0),
            inkling,
            inkling2,
            loop_passes,
            loop_start,
            loop_end,
            loop_rank,
            n_state,
            app_order: arch == "inkling2",
            qk_clip: first_f(&[
                "qk_l2_clip_threshold",
                "qk_clip_threshold",
                "attention.qk_clip",
            ])
            .unwrap_or(22.627416997969522),
            rel_clip: first_f(&[
                "rel_l2_clip_threshold",
                "rel_clip_threshold",
                "attention.relative_clip",
            ])
            .unwrap_or(8.0),
            res_block: first_u(&["n_layers_per_attn_res_block", "attn_res.block_size"]).unwrap_or(1),
            gate_cap: first_f(&["mlp_gate_softcap", "activation.situ_beta"]).unwrap_or(4.0),
            up_cap: first_f(&["mlp_up_softcap", "activation.situ_linear_beta"]).unwrap_or(25.0),
            hc_mult: get_u(&p("hc_mult")).unwrap_or(1),
            hc_iters: get_u(&p("hc_iters")).unwrap_or(0),
            hc_eps: g
                .get_meta(&p("hc_eps"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1e-6),
            swiglu_limit: g
                .get_meta(&p("swiglu_limit"))
                .and_then(|v| v.as_f32())
                .unwrap_or(0.0),
            index_topk: get_u(&p("index_topk")).unwrap_or(0),
            index_nh: get_u(&p("index_nh")).unwrap_or(0),
            index_hd: get_u(&p("index_hd")).unwrap_or(0),
            index_kpool: get_u(&p("index_kpool")).unwrap_or(0),
            index_kpool_tail: matches!(
                g.get_meta(&p("index_kpool_tail")),
                Some(MetaValue::Bool(true))
            ),
            glm53,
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

    /// A view of rows `start..end`, for splitting a fused projection
    /// (`[Q|K|V]` in one tensor) into its parts.
    pub fn rows_range(&self, start: usize, end: usize) -> QMat {
        assert!(start <= end && end <= self.rows);
        QMat {
            rows: end - start,
            cols: self.cols,
            ty: self.ty,
            data: self.data[start * self.row_bytes..end * self.row_bytes].to_vec(),
            row_bytes: self.row_bytes,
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

/// RMS-norm without a weight: `x / rms(x)`.
pub fn rmsnorm_plain(x: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().map(|&v| v * scale).collect()
}

/// RMS-norm of a scaled vector: `x * s / rms(x * s)`.
pub fn rmsnorm_scaled(x: &[f32], s: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0f32;
    for (&v, &g) in x.iter().zip(s) {
        let y = v * g;
        ss += y * y;
    }
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(s).map(|(&v, &g)| v * g * scale).collect()
}

/// The norm some families put on a sublayer's output before its residual.
#[derive(Debug, Clone)]
pub enum PostNorm {
    /// plain RMSNorm, no weight (Muse Spark's attention output)
    Plain,
    /// RMSNorm of the output scaled by the weight (Muse Spark's FFN output)
    Scaled(Vec<f32>),
    /// RMSNorm times the weight (Flint)
    Weighted(Vec<f32>),
}

impl PostNorm {
    fn apply(&self, xs: &mut [f32], batch: usize, n: usize, cfg: &MoeConfig) {
        for b in 0..batch {
            let row = &xs[b * n..(b + 1) * n];
            let r = match self {
                PostNorm::Plain => rmsnorm_plain(row, cfg.post_eps),
                PostNorm::Scaled(w) => rmsnorm_scaled(row, w, cfg.post_eps),
                PostNorm::Weighted(w) => rmsnorm(row, w, cfg.rms_eps),
            };
            xs[b * n..(b + 1) * n].copy_from_slice(&r);
        }
    }
}

/// Apply an optional [`PostNorm`] to every row of a batch in place.
fn post_norm(xs: &mut [f32], norm: Option<&PostNorm>, batch: usize, n: usize, cfg: &MoeConfig) {
    let Some(norm) = norm else { return };
    norm.apply(xs, batch, n, cfg);
}

/// Add a sublayer's output back to the residual stream, either plainly
/// (`x += out`) or through a gate (`x = alpha * x + beta * out`).
fn add_residual(x: &mut [f32], out: &[f32], gate: Option<&(Vec<f32>, Vec<f32>)>, n: usize) {
    let Some((alpha, beta)) = gate else {
        for (a, b) in x.iter_mut().zip(out) {
            *a += b;
        }
        return;
    };
    for (row, o) in x.chunks_mut(n).zip(out.chunks(n)) {
        for d in 0..n {
            row[d] = alpha[d] * row[d] + beta[d] * o[d];
        }
    }
}

/// Ring widths of Inkling's four short convolutions around a layer's
/// sub-layers, as cumulative offsets into `MoeModel::conv`: keys, values,
/// attention output, MLP output, then the total.
fn ink_conv_offsets(layer: &Layer, n_embd: usize) -> [usize; 5] {
    let (kvk, kvv) = layer.attn_geom.map_or((n_embd, n_embd), |a| {
        (a.n_head_kv * a.head_dim, a.n_head_kv * a.v_head_dim)
    });
    let ring = |c: &Option<Vec<f32>>, w: usize| c.as_ref().map_or(0, |t| t.len().saturating_sub(w));
    let wk = ring(&layer.k_conv, kvk);
    let wv = ring(&layer.v_conv, kvv);
    let wa = ring(&layer.attn_conv, n_embd);
    let wm = ring(&layer.mlp_conv, n_embd);
    [0, wk, wk + wv, wk + wv + wa, wk + wv + wa + wm]
}

/// A depthwise short convolution over `rows` positions of `chans` channels,
/// each channel with its own `taps`, carrying `ring` (the last `k-1` inputs,
/// oldest first) across calls:
/// `out[t] = sum_j taps[j] * [ring, seq][t+j] + seq[t]`.
fn sconv_rows(seq: &mut [f32], chans: usize, taps: &[f32], ring: &mut [f32], rows: usize) {
    let k = taps.len() / chans;
    let w = k - 1;
    for ch in 0..chans {
        let tp = &taps[ch * k..(ch + 1) * k];
        let rg = &mut ring[ch * w..(ch + 1) * w];
        for t in 0..rows {
            let x = seq[t * chans + ch];
            let mut acc = tp[w] * x;
            for (j, &old) in rg.iter().enumerate() {
                acc += tp[j] * old;
            }
            if w > 0 {
                rg.copy_within(1..w, 0);
                rg[w - 1] = x;
            }
            seq[t * chans + ch] = acc + x;
        }
    }
}

/// A weightless RMS-norm row (`x / rms(x)`), Inkling-2's normalization of the
/// values and of the block states a residual mix reads.
pub fn ink2_unorm(x: &[f32], eps: f32) -> Vec<f32> {
    rmsnorm_plain(x, eps)
}

/// Inkling-2's L2 clip of one vector: scale it elementwise by `scale` (when
/// given), then shrink it to an L2 norm of at most `thr`.
pub fn ink2_l2clip(x: &mut [f32], scale: Option<&[f32]>, thr: f32) {
    if let Some(s) = scale {
        for (v, &g) in x.iter_mut().zip(s) {
            *v *= g;
        }
    }
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let f = thr / (ss.sqrt() + 1e-6);
    if f < 1.0 {
        for v in x.iter_mut() {
            *v *= f;
        }
    }
}

/// A global layer's dynamic key/value convolution over `rows` positions of
/// `chans` channels, `hd` channels per KV head:
/// `out[t] = (sum_lag col[t-lag] * (stat[lag][ch] + dyn[t][h*K + lag]) + col[t]) / sqrt(2K+1)`,
/// `stat` in convolution order `[K, chans]`, `dyn` `[rows, chans/hd * K]` and
/// `ring` the last `K-1` inputs per channel, oldest first.
pub fn dsconv_rows(
    seq: &mut [f32],
    chans: usize,
    hd: usize,
    stat: &[f32],
    dyn_w: &[f32],
    ring: &mut [f32],
    rows: usize,
    k: usize,
) {
    let p = k - 1;
    let sc = ((2 * k + 1) as f32).sqrt();
    let kv = chans / hd;
    let mut col = vec![0f32; p + rows];
    for ch in 0..chans {
        let h = ch / hd;
        col[..p].copy_from_slice(&ring[ch * p..(ch + 1) * p]);
        for t in 0..rows {
            col[p + t] = seq[t * chans + ch];
        }
        for t in 0..rows {
            let dw = &dyn_w[t * kv * k + h * k..t * kv * k + (h + 1) * k];
            let mut acc = 0f32;
            for lag in 0..k {
                acc += col[p + t - lag] * (stat[lag * chans + ch] + dw[lag]);
            }
            seq[t * chans + ch] = (acc + col[p + t]) / sc;
        }
        ring[ch * p..(ch + 1) * p].copy_from_slice(&col[rows..rows + p]);
    }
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

/// Undo llama.cpp's rotary permutation on a q/k projection, in place.
///
/// The converter interleaves each head's rotary pairs, so the stored row
/// `j*half + i` of a head holds the element meant for `2*i + j`; HF-layout
/// rope needs them swapped back. Only whole rows move, so this works on a
/// quantized matrix too.
fn unpermute_rope_rows(m: &mut QMat, heads: usize, hd: usize) -> io::Result<()> {
    if m.rows != heads * hd || !hd.is_multiple_of(2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "cannot un-permute rope on {} rows for {heads} heads of {hd}",
                m.rows
            ),
        ));
    }
    let (rb, half) = (m.row_bytes, hd / 2);
    let mut tmp = vec![0u8; hd * rb];
    for h in 0..heads {
        tmp.copy_from_slice(&m.data[h * hd * rb..(h + 1) * hd * rb]);
        for d in 0..hd {
            let src = 2 * (d % half) + d / half;
            let dst = h * hd + d;
            m.data[dst * rb..(dst + 1) * rb].copy_from_slice(&tmp[src * rb..(src + 1) * rb]);
        }
    }
    Ok(())
}

/// The same un-permutation on a per-head norm vector.
fn unpermute_rope_vec(w: &mut [f32]) -> io::Result<()> {
    let hd = w.len();
    if !hd.is_multiple_of(2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("cannot un-permute rope on a {hd}-wide norm"),
        ));
    }
    let half = hd / 2;
    let tmp = w.to_vec();
    for d in 0..hd {
        w[d] = tmp[2 * (d % half) + d / half];
    }
    Ok(())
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

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiTU-GLU activation of Kimi-K3's experts: a bounded SiLU gate times a
/// bounded linear branch, `b1*tanh(g/b1)*sigmoid(g) * b2*tanh(u/b2)`.
pub fn situ_gate(g: f32, u: f32, b1: f32, b2: f32) -> f32 {
    b1 * (g / b1).tanh() * sigmoid(g) * b2 * (u / b2).tanh()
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
///
/// `dim` is the rotated width: it may be shorter than the head (partial
/// rotary, `rope.dimension_count`), in which case only the first `dim`
/// elements of every head are rotated.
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

    /// YaRN-scaled rope (`rope.scaling.type` "yarn"): the slowest pairs keep
    /// their spacing, the fastest ones are stretched by `factor`, with a ramp
    /// between `beta_fast` and `beta_slow` (transformers'
    /// `_compute_yarn_parameters`, truncate on).
    pub fn yarn(
        dim: usize,
        theta: f32,
        factor: f32,
        orig_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
        layout: RopeLayout,
    ) -> Self {
        // the correction range comes from the rotation each pair covers, in
        // context-length units; f64 keeps the floor/ceil on the same side of
        // the boundary as the reference
        let corr = |rot: f32| {
            (dim as f64 * (orig_ctx as f64 / (rot as f64 * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * (theta as f64).ln())
        };
        let low = corr(beta_fast).floor().max(0.0) as f32;
        let mut high = corr(beta_slow).ceil().min(dim as f64 - 1.0) as f32;
        if low == high {
            high += 0.001;
        }
        let inv_freq = (0..dim / 2)
            .map(|i| {
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let pos = theta.powf((2 * i) as f32 / dim as f32);
                let extra = 1.0 - ramp;
                (1.0 / (factor * pos)) * (1.0 - extra) + (1.0 / pos) * extra
            })
            .collect();
        Self {
            dim,
            inv_freq,
            layout,
        }
    }

    /// Divide each pair's frequency by a learned factor, one entry per pair
    /// (mistral-large4's `rope_freqs.weight`, which holds exp(-alpha)).
    pub fn scale_freqs(&mut self, factors: &[f32]) {
        for (f, s) in self.inv_freq.iter_mut().zip(factors) {
            *f /= s;
        }
    }

    /// Rotated width, in elements per head.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Apply rope in place to `x` [n_head, head_dim] at position `pos`.
    pub fn apply(&self, x: &mut [f32], n_head: usize, head_dim: usize, pos: usize) {
        self.apply_at(x, n_head, head_dim, pos, 0);
    }

    /// Apply rope to the `dim`-wide slice that starts `offset` elements into
    /// every head. MLA rotates the tail of a query head, after the
    /// non-rotated part, and a standalone key vector.
    pub fn apply_at(
        &self,
        x: &mut [f32],
        n_head: usize,
        head_dim: usize,
        pos: usize,
        offset: usize,
    ) {
        let h2 = self.dim / 2;
        for h in 0..n_head {
            let base = h * head_dim + offset;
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
        self.forward_batch_act(xs, out, batch, None)
    }

    /// Like `forward_batch`, with SiTU-GLU `(beta, linear_beta)` instead of
    /// SwiGLU when `situ` is set (Kimi-K3).
    pub fn forward_batch_act(
        &self,
        xs: &[f32],
        out: &mut [f32],
        batch: usize,
        situ: Option<(f32, f32)>,
    ) -> io::Result<()> {
        match situ {
            Some((b1, b2)) => {
                self.forward_batch_with(xs, out, batch, |g, u| situ_gate(g, u, b1, b2))
            }
            None => self.forward_batch_with(xs, out, batch, |g, u| silu(g) * u),
        }
    }

    /// Like `forward_batch_act`, with a routed expert's global factors
    /// `(gate, up, down)`: the stored rows are divided by them, so gate and
    /// up are multiplied back before the activation and down after
    /// (Inkling's quantized experts).
    pub fn forward_batch_scaled(
        &self,
        xs: &[f32],
        out: &mut [f32],
        batch: usize,
        situ: Option<(f32, f32)>,
        (gs, us, ds): (f32, f32, f32),
    ) -> io::Result<()> {
        let act = move |g: f32, u: f32| match situ {
            Some((b1, b2)) => situ_gate(gs * g, us * u, b1, b2),
            None => silu(gs * g) * (us * u),
        };
        self.forward_batch_with(xs, out, batch, act)?;
        if ds != 1.0 {
            for o in out.iter_mut() {
                *o *= ds;
            }
        }
        Ok(())
    }

    /// Like `forward_batch`, with GLM-5.3's clamped SwiGLU: the gate is
    /// capped from above and the up-projection is clamped to ±`limit`
    /// (neither has a floor).
    pub fn forward_batch_clamped(
        &self,
        xs: &[f32],
        out: &mut [f32],
        batch: usize,
        limit: f32,
    ) -> io::Result<()> {
        self.forward_batch_with(xs, out, batch, |g, u| {
            silu(g.min(limit)) * u.clamp(-limit, limit)
        })
    }

    fn forward_batch_with(
        &self,
        xs: &[f32],
        out: &mut [f32],
        batch: usize,
        act: impl Fn(f32, f32) -> f32,
    ) -> io::Result<()> {
        let n_ff = self.gate.rows();
        let n_embd = self.down.rows();
        let mut g = vec![0f32; batch * n_ff];
        let mut u = vec![0f32; batch * n_ff];
        self.gate.with(|m| m.matmul(xs, &mut g, batch))?;
        self.up.with(|m| m.matmul(xs, &mut u, batch))?;
        for i in 0..batch * n_ff {
            g[i] = act(g[i], u[i]);
        }
        self.down.with(|m| m.matmul(&g, out, batch))?;
        debug_assert_eq!(out.len(), batch * n_embd);
        Ok(())
    }
}

/// Low-rank attention that keeps one shared KV latent instead of per-head keys
/// and values (MLA, as in glm-dsa and mistral-large4).
///
/// The query goes through a down/up projection (`q_a` then `q_b`) when the
/// model has one, the key and value share the `kv_a` projection of width
/// `kv_lora + qk_rope`, and `k_b`/`v_b` expand the latent per head. Attention
/// runs on the latent: `k_b` is absorbed into the query, `v_b` into the
/// context, which costs `O(T * kv_lora)` per head instead of
/// `O(T * H * head_dim)`.
pub struct Mla {
    pub q_a: Option<QMat>,
    pub q_a_norm: Option<Vec<f32>>,
    pub q_b: QMat,
    /// producer of the latent; absent in a layer that reads another layer's
    /// cache (`attention.kv_source_map`)
    pub kv_a: Option<QMat>,
    pub kv_a_norm: Option<Vec<f32>>,
    /// [n_head * qk_nope, kv_lora] f32, rows grouped by head
    pub k_b: Vec<f32>,
    /// [n_head * v_head, kv_lora] f32, rows grouped by head
    pub v_b: Vec<f32>,
    /// [n_embd, n_head * v_head]
    pub o: QMat,
    pub qk_nope: usize,
    /// rotated width of this layer's key: 0 on a NoPE layer, whose whole key
    /// is unrotated
    pub qk_rope: usize,
    pub kv_lora: usize,
    pub v_head: usize,
    /// per-head query scale `s * ln(pos + 1) + b` applied after rope
    /// (mistral-large4's SSMax)
    pub ssmax: Option<(Vec<f32>, Vec<f32>)>,
    /// layer whose latent and roped key this one reads instead of computing
    /// its own (mistral-large4's shared KV)
    pub kv_source: Option<usize>,
    /// per-channel output gate over the expanded context `[n_head * v_head,
    /// n_embd]` (Kimi-K3)
    pub gate: Option<QMat>,
    /// rope over `qk_rope`, applied to the tail of each query head and to the
    /// whole shared key; `None` on a NoPE layer
    pub rope: Option<Rope>,
}

/// LFM3's short gated convolution, which replaces attention on some layers.
///
/// `in_proj` produces three vectors per position (b, c, x), a depthwise
/// causal convolution of width `k` mixes `b*x` over the last `k` positions,
/// the result is gated by `c`, and `out_proj` maps it back to the model width.
pub struct ShortConv {
    pub in_proj: QMat,
    /// [n_embd, k] convolution taps, row-major, F32
    pub taps: Vec<f32>,
    pub k: usize,
    pub out_proj: QMat,
}

/// Qwen3.5/3.6's Gated DeltaNet, which replaces attention on its linear
/// layers: a depthwise short convolution, then a gated delta-rule recurrence
/// over a per-head state matrix.
pub struct DeltaNet {
    /// [2*k_heads*k_dim + v_heads*v_dim, n_embd] query, key and value together
    pub qkv: QMat,
    /// [v_heads*v_dim, n_embd] gate of the output (`in_proj_z`)
    pub z: QMat,
    /// [v_heads, n_embd] delta scale, before the sigmoid (`in_proj_b`)
    pub b: QMat,
    /// [v_heads, n_embd] decay logits, before the softplus (`in_proj_a`)
    pub a: QMat,
    /// [conv_dim, conv_k] depthwise convolution taps, row-major, F32
    pub conv: Vec<f32>,
    /// [v_heads] softplus offset of the decay
    pub dt_bias: Vec<f32>,
    /// [v_heads] decay magnitude, already negative
    pub a_log: Vec<f32>,
    /// [v_dim] weight of the RMSNorm on each head's readout
    pub norm: Vec<f32>,
    /// [n_embd, v_heads*v_dim]
    pub out: QMat,
}

/// Kimi-K3's KDA (Kimi delta attention), a gated delta-rule linear attention
/// with a per-channel decay and a short convolution on q, k and v.
pub struct Kda {
    /// [n_heads*head_dim, n_embd] query, key, value and output gate
    pub q: QMat,
    pub k: QMat,
    pub v: QMat,
    /// output gate: [n_heads*head_dim, n_embd], or the down-projection of a
    /// low-rank gate (GLM-5.3's `g_a`)
    pub g: QMat,
    /// up-projection of a low-rank output gate: [n_heads*head_dim, head_dim]
    /// applied to `g`'s output (GLM-5.3's `g_b`); absent when `g` is dense
    pub g_b: Option<QMat>,
    /// [n_embd, n_heads*head_dim]
    pub o: QMat,
    /// [n_heads*head_dim, conv_k] depthwise convolution taps of q, k and v
    pub conv_q: Vec<f32>,
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    /// [head_dim, n_embd] decay down-projection (`f_a`)
    pub f_a: QMat,
    /// [n_heads*head_dim, head_dim] decay up-projection (`f_b`)
    pub f_b: QMat,
    /// [n_heads, n_embd] delta scale, before the sigmoid
    pub beta: QMat,
    /// [n_heads*head_dim] softplus offset of the decay
    pub dt: Vec<f32>,
    /// [n_heads] decay magnitude, positive (`A = -ssm_a = exp(A_log)`)
    pub a: Vec<f32>,
    /// [head_dim] weight of the gated RMSNorm on each head's readout
    pub norm: Vec<f32>,
}

/// GLM-5.3's mHC site: the learned map that mixes `hc` residual streams into
/// a `(2 + hc) * hc` vector of stream weights, a pre-team of `hc` copies, a
/// post-team of `hc` deltas and an `hc x hc` combination matrix, plus a bias
/// and three per-part scales.
pub struct HcMix {
    /// [(2 + hc) * hc, hc * n_embd]
    pub f: Mat,
    /// [(2 + hc) * hc]
    pub base: Vec<f32>,
    /// [3] scales of the pre, post and combination parts
    pub scale: [f32; 3],
}

/// GLM-5.3's sparse indexer of a full-attention layer: it scores pooled
/// blocks of the cached keys against a query and keeps the best pools, so
/// attention only visits the positions they expand to.
pub struct GlmIndexer {
    /// [index_nh * index_hd, q_lora] queries, from the normalized q_a
    pub wq: QMat,
    /// [index_hd, n_embd] keys
    pub wk: QMat,
    /// [index_nh, n_embd] per-head weights, scaled by index_nh^-0.5 at use
    pub wp: QMat,
    /// [index_hd, n_embd] pooling logits
    pub gate: QMat,
    /// [index_hd] weight and bias of the layer norm on the keys
    pub k_norm_w: Vec<f32>,
    pub k_norm_b: Vec<f32>,
    /// [index_kpool * index_hd] per-position bias inside a pool
    pub ape: Vec<f32>,
}

/// Per-layer attention geometry of a hybrid stack whose sliding-window and
/// full layers are shaped differently (MiMo-V2): head counts, key and value
/// widths, and the scale applied to the values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnGeom {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub v_scale: f32,
    /// scale of the query-key dot before the softmax; 0 means the usual
    /// `1/sqrt(head_dim)` (Inkling normalizes q and k per head and uses
    /// `1/head_dim`)
    pub score_scale: f32,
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
    /// per-expert selection bias added to the router scores before top-k
    /// (glm-dsa's `exp_probs_b`): it ranks experts, it does not weight them
    pub router_bias: Option<Vec<f32>>,
    pub experts: Vec<Ffn>,
    /// shared expert FFN (absent in models without one)
    pub shared: Option<Ffn>,
    /// plain FFN of a dense layer (absent in a MoE layer)
    pub dense: Option<Ffn>,
    /// this layer's rope; `None` is a layer without rotary embeddings
    /// (Flint's `rope_pattern`, Muse Spark's full-attention layers)
    pub rope: Option<Rope>,
    /// sliding-attention window, in positions; `None` sees the whole past
    pub window: Option<usize>,
    /// one attention-sink logit per query head, added to the softmax's
    /// denominator without contributing a value (Flint)
    pub sinks: Option<Vec<f32>>,
    /// `attn_q` carries a per-head output gate after the query:
    /// `attn_out *= sigmoid(gate)` (Qwen3.5)
    pub attn_gate: bool,
    /// norm of the attention output, applied before its residual
    pub post_attn_norm: Option<PostNorm>,
    /// norm of the FFN output, applied before its residual
    pub post_ffn_norm: Option<PostNorm>,
    /// sigmoid gate of the shared expert (hidden -> 1)
    pub shared_gate: Option<QMat>,
    /// MLA attention; `wq`/`wk`/`wv`/`wo` are unused placeholders when set
    pub mla: Option<Mla>,
    /// short convolution instead of attention; `wq`/`wk`/`wv`/`wo` are
    /// unused placeholders and the layer neither rotates nor caches KV
    pub shortconv: Option<ShortConv>,
    /// DeltaNet recurrence instead of attention (Qwen3.5/3.6)
    pub deltanet: Option<DeltaNet>,
    /// KDA recurrence instead of attention (Kimi-K3)
    pub kda: Option<Kda>,
    /// AttnRes score vector of the attention block (Kimi-K3): the layer input
    /// is a softmax mix of the finished block prefixes and the running sum
    pub attn_sw: Option<Vec<f32>>,
    /// AttnRes score vector of the FFN block (Kimi-K3)
    pub mlp_sw: Option<Vec<f32>>,
    /// sigmoid gate of the attention output: [n_head, n_embd], one scalar
    /// per head broadcast over its width (LFM3), or
    /// [n_head * head_dim, n_embd], elementwise over the concatenated heads
    /// (Muse Spark)
    pub head_gate: Option<QMat>,
    /// weightless per-head RMSNorm of the attention output, before the gate
    /// (Muse Spark)
    pub attn_out_norm: bool,
    /// gates of the attention residual `(alpha, beta)`:
    /// `x = alpha * x + beta * attn` (Muse Spark)
    pub attn_resid: Option<(Vec<f32>, Vec<f32>)>,
    /// gates of the FFN residual (Muse Spark)
    pub ffn_resid: Option<(Vec<f32>, Vec<f32>)>,
    /// low-rank projections around the experts (Muse Spark)
    pub latent: Option<LatentMoe>,
    /// this layer's attention shape when it differs from the model-wide one
    /// (MiMo-V2); `wq`/`wk`/`wv` are the row slices of a fused qkv and the
    /// KV cache rows are sized by it
    pub attn_geom: Option<AttnGeom>,
    /// Inkling's relative-position bias: a per-layer bank `[d_rel, ext]` of
    /// learned logits per backward distance, mixed per head by `rel_proj`
    pub rel_bank: Option<Vec<f32>>,
    /// [n_head * d_rel, n_embd]
    pub rel_proj: Option<QMat>,
    /// Inkling's depthwise short convolutions: on the key and value
    /// projections, on the attention output and on the MLP output
    pub k_conv: Option<Vec<f32>>,
    pub v_conv: Option<Vec<f32>>,
    pub attn_conv: Option<Vec<f32>>,
    pub mlp_conv: Option<Vec<f32>>,
    /// scale of the dense MLP's output (`mlp.global_scale`)
    pub dense_scale: f32,
    /// scale of the routed and shared expert weights
    /// (`mlp.gate.global_scale`)
    pub router_gscale: f32,
    /// shared experts that are normalized together with the routed ones
    /// (Inkling)
    pub shared_experts: Vec<Ffn>,
    /// GLM-5.3's mHC mix of the attention site
    pub hc_attn: Option<HcMix>,
    /// GLM-5.3's mHC mix of the FFN site
    pub hc_ffn: Option<HcMix>,
    /// GLM-5.3's sparse indexer, on the full-attention layers
    pub indexer: Option<GlmIndexer>,
    /// Inkling-2's per-head sink logit: [n_head, n_embd] projection of the
    /// layer input, an extra softmax slot with no value
    pub sink_proj: Option<QMat>,
    /// Inkling-2's L2 clip scales: [n_head, head_dim] of the queries and
    /// [n_head, d_rel] of the relative-bias mix, applied before the vector is
    /// shrunk to the model-wide threshold
    pub q_clip: Vec<f32>,
    pub r_clip: Vec<f32>,
    /// Inkling-2's attention output gate: [n_head*head_dim, n_embd], applied
    /// as `sigmoid(gate)` (a separate tensor from the query)
    pub gate_proj: Option<QMat>,
    /// Inkling-2's input norms of q, k and v, on the global layers only
    pub q_in_norm: Option<Vec<f32>>,
    pub k_in_norm: Option<Vec<f32>>,
    pub v_in_norm: Option<Vec<f32>>,
    /// Inkling-2's block attention residuals: the queries that mix the
    /// finished blocks into the attention input ([nq*n_embd], nq = 1 on a
    /// local layer and 3 on a global one) and into the MLP input ([n_embd])
    pub attn_res_q: Option<Vec<f32>>,
    pub mlp_res_q: Option<Vec<f32>>,
    /// Inkling-2's dynamic K/V short convolutions: [n_head_kv*k, n_embd]
    /// projections of the layer input that add per-position taps to the
    /// static ones on the global layers
    pub k_dyn: Option<QMat>,
    pub v_dyn: Option<QMat>,
    /// scales of the dynamic taps: the folded GGUF stores them divided by
    /// sqrt(2K+1) like the static ones
    pub k_dyn_scale: f32,
    pub v_dyn_scale: f32,
    /// Inkling-2's loop controllers, per site (attention, k, v, MLP):
    /// down [rank, 2*n_embd], forget [n_embd, rank] and gain [n_embd, rank]
    pub loop_ctrl: Vec<(QMat, QMat, QMat)>,
    /// per-expert global scales the GGUF leaves out of the expert weights
    pub expert_scales: Option<ExpertScales>,
}

/// A routed expert's global scale, one number an expert and a matrix
/// (`ffn_*_exps.scale`): the quantized experts are stored divided by it, so
/// gate and up are multiplied back before the activation and down after.
pub struct ExpertScales {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Latent mixture of experts: the experts read a projection of the layer
/// input rather than the input itself, and their outputs are projected back
/// up (Muse Spark, Kimi-K3).
pub struct LatentMoe {
    /// [latent, n_embd]
    pub down: QMat,
    /// [n_embd, latent]
    pub up: QMat,
    /// norm in front of the experts, applied with `rms_eps` (Muse Spark)
    pub pre_norm: Option<Vec<f32>>,
    /// norm of every expert's output, scaled first and applied with
    /// `post_eps` (Muse Spark; absent in Kimi-K3)
    pub post_norm: Option<Vec<f32>>,
    /// norm of the summed expert output, before the up-projection
    /// (Kimi-K3's `routed_expert_norm`)
    pub sum_norm: Option<Vec<f32>>,
}

pub struct MoeModel {
    pub cfg: MoeConfig,
    pub token_embd: Mat,
    pub layers: Vec<Layer>,
    /// weight of the embedding RMS-norm, when the model has one (Inkling);
    /// `embed_norm` without it is the weightless norm (Muse Spark)
    pub embed_norm_w: Option<Vec<f32>>,
    pub output_norm: Vec<f32>,
    pub output: QMat,
    /// KV cache per layer: (k, v), each [n_ctx, kv_dim]
    pub kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// number of positions already in the cache
    pub pos: usize,
    /// short-convolution state per layer: [n_embd, k - 1] ring per channel,
    /// oldest first, empty on layers without one; for Kimi-K3's KDA the three
    /// [n_heads*head_dim, conv_k - 1] rings of q, k and v back to back
    pub conv: Vec<Vec<f32>>,
    /// DeltaNet state per layer: [v_heads * k_dim * v_dim], the `[k_dim,
    /// v_dim]` matrix of every value head, or [n_heads * head_dim *
    /// head_dim] for Kimi-K3's KDA, empty on other layers
    pub dn_rec: Vec<Vec<f32>>,
    /// GLM-5.3's indexer state per layer: (pooled keys, pooling logits), each
    /// [n_ctx, index_hd], empty on other layers
    pub index_state: Vec<(Vec<f32>, Vec<f32>)>,
    /// AttnRes score vector of the output block (Kimi-K3)
    pub out_sw: Option<Vec<f32>>,
    /// Inkling-2's output-block attention-residual query, [n_embd]
    /// (`output_res_query.weight`, or `output_res_score.weight` in the
    /// generation that named it a score)
    pub out_res_q: Option<Vec<f32>>,
    /// Inkling-2's cross-pass message queries of the loop layers,
    /// [n_loop_layers * 4 * n_embd] in site order (q, k, v, MLP) per layer
    pub loop_msg_q: Vec<f32>,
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
    load_expert_rows(g, name, n_expert, n_embd, n_ff, n_ff, 0)
}

/// `load_experts` over rows `row_offset..row_offset + n_ff` of each expert's
/// `n_ff_total` rows, for a tensor that fuses two matrices an expert
/// (Inkling-2's gate|up plane).
fn load_expert_rows(
    g: &GgufFile,
    name: &str,
    n_expert: usize,
    n_embd: usize,
    n_ff: usize,
    n_ff_total: usize,
    row_offset: usize,
) -> io::Result<Vec<QMat>> {
    let (info, raw) = g.read_tensor_raw(name)?;
    let dims = &info.dims;
    if dims != &vec![n_embd as u64, n_ff_total as u64, n_expert as u64] {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: dims {dims:?} != [{n_embd}, {n_ff_total}, {n_expert}]"),
        ));
    }
    let row_bytes = info.ggml_type.row_bytes(n_embd);
    let plane = row_bytes * n_ff_total;
    let start = row_offset * row_bytes;
    Ok((0..n_expert)
        .map(|e| QMat {
            rows: n_ff,
            cols: n_embd,
            ty: info.ggml_type,
            data: raw[e * plane + start..e * plane + start + n_ff * row_bytes].to_vec(),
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
    stream_expert_rows(
        g, name, kind, layer, store, n_expert, cols, rows, rows, 0,
    )
}

/// `stream_experts` over rows `row_offset..row_offset + rows` of each
/// expert's `rows_total` rows: two matrices of one fused tensor are separate
/// keys over the same bytes, so each is paged in on its own.
#[allow(clippy::too_many_arguments)]
fn stream_expert_rows(
    g: &GgufFile,
    name: &str,
    kind: ExpertKind,
    layer: usize,
    store: &Arc<ExpertStore>,
    n_expert: usize,
    cols: usize,
    rows: usize,
    rows_total: usize,
    row_offset: usize,
) -> io::Result<Vec<Weights>> {
    let info = g
        .tensor(name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("tensor {name}")))?;
    let dims = &info.dims;
    let want = [cols as u64, rows_total as u64, n_expert as u64];
    if dims.as_slice() != want {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name}: dims {dims:?} != {want:?}"),
        ));
    }
    let row_bytes = info.ggml_type.row_bytes(cols);
    let plane = (row_bytes * rows_total) as u64;
    let base = g.data_start + info.offset + (row_offset * row_bytes) as u64;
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

/// A metadata number that is either one value for every layer or one per
/// layer (`attention.sliding_window`, `rope.dimension_count`).
fn per_layer_usize(g: &GgufFile, key: &str, n_layer: usize) -> Option<Vec<usize>> {
    match g.get_meta(key)? {
        MetaValue::Array(a) => Some(a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect()),
        v => v.as_u64().map(|u| vec![u as usize; n_layer]),
    }
}

/// A per-layer flag array (`attention.sliding_window_pattern`,
/// `attention.rope_pattern`); a lone `true` applies to every layer.
fn per_layer_bool(g: &GgufFile, key: &str, n_layer: usize) -> Option<Vec<bool>> {
    let flag =
        |v: &MetaValue| matches!(v, MetaValue::Bool(true)) || v.as_u64().is_some_and(|u| u != 0);
    match g.get_meta(key)? {
        MetaValue::Array(a) => Some(a.iter().map(flag).collect()),
        v => flag(v).then(|| vec![true; n_layer]),
    }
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
        let rope_layout = opts
            .rope_layout
            .unwrap_or_else(|| MoeConfig::rope_layout(&cfg.arch));
        // Per-layer attention shape: hybrid models (Flint, LFM3, Muse Spark)
        // slide, drop rope or rotate a different width on some layers only.
        let mp = |k: &str| format!("{}.{k}", cfg.arch);
        let sliding = per_layer_bool(&g, &mp("attention.sliding_window_pattern"), cfg.n_layer);
        let windows = per_layer_usize(&g, &mp("attention.sliding_window"), cfg.n_layer);
        let rope_pattern = per_layer_bool(&g, &mp("attention.rope_pattern"), cfg.n_layer);
        let rope_dims = per_layer_usize(&g, &mp("rope.dimension_count"), cfg.n_layer);
        // a layer may read another layer's KV latent instead of its own
        // (mistral-large4's shared KV); the source is always earlier
        let kv_source_map = per_layer_usize(&g, &mp("attention.kv_source_map"), cfg.n_layer);
        let theta_swa = g
            .get_meta(&mp("rope.freq_base_swa"))
            .and_then(|v| v.as_f32());
        // RoPE frequencies: YaRN scaling (`rope.scaling.*`) and a learned
        // factor per pair (`rope_freqs.weight`, exp(-alpha)).
        let yarn = if g
            .get_meta(&mp("rope.scaling.type"))
            .and_then(|v| v.as_str())
            == Some("yarn")
        {
            let factor = g
                .get_meta(&mp("rope.scaling.factor"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0);
            let orig = g
                .get_meta(&mp("rope.scaling.original_context_length"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let beta_fast = g
                .get_meta(&mp("rope.scaling.yarn_beta_fast"))
                .and_then(|v| v.as_f32())
                .unwrap_or(32.0);
            let beta_slow = g
                .get_meta(&mp("rope.scaling.yarn_beta_slow"))
                .and_then(|v| v.as_f32())
                .unwrap_or(1.0);
            (factor > 1.0 && orig > 0).then_some((factor, orig, beta_fast, beta_slow))
        } else {
            None
        };
        let rope_freqs = if g.tensor("rope_freqs.weight").is_some() {
            Some(load_tensor_f32(&g, "rope_freqs.weight")?.1)
        } else {
            None
        };
        // `learned` applies the file's rope_freqs factors. LFM3 stores them
        // for its full-attention layers only: on a sliding layer the same
        // tensor would zero out half the head, so it is skipped there.
        let make_rope = |dim: usize, theta: f32, learned: bool| -> Rope {
            let mut r = match yarn {
                Some((factor, orig, beta_fast, beta_slow)) => {
                    Rope::yarn(dim, theta, factor, orig, beta_fast, beta_slow, rope_layout)
                }
                None => Rope::new(dim, theta, rope_layout),
            };
            if let Some(f) = rope_freqs
                .as_ref()
                .filter(|f| learned && f.len() * 2 == dim)
            {
                r.scale_freqs(f);
            }
            r
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        // A trailing NextN/MTP block is trained for speculative decoding, not
        // part of the trunk, and colibri drops it when the file holds it.
        let n_layer = if cfg.n_layer > 1
            && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer - 1))
                .is_some()
        {
            cfg.n_layer - 1
        } else {
            cfg.n_layer
        };
        for l in 0..n_layer {
            let p = |n: &str| format!("blk.{l}.{n}");
            let has_router = g.tensor(&p("ffn_gate_inp.weight")).is_some();
            // Inkling-2's GGUFs fuse an expert's gate and up rows into one
            // tensor, gate first, and store the experts divided by a global
            // scale an expert (`ffn_*_exps.scale`).
            let merged = g.tensor(&p("ffn_gate_up_exps.weight")).is_some();
            let has_experts = merged || g.tensor(&p("ffn_gate_exps.weight")).is_some();
            if has_router != has_experts {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "layer {l}: ffn_gate_inp and the expert tensors must come together \
                         (router {}, experts {})",
                        has_router, has_experts
                    ),
                ));
            }
            // (tensor, rows an expert, first row of the half)
            let gate_src = if merged {
                ("ffn_gate_up_exps.weight", 2 * cfg.n_ff_exp, 0)
            } else {
                ("ffn_gate_exps.weight", cfg.n_ff_exp, 0)
            };
            let up_src = if merged {
                ("ffn_gate_up_exps.weight", 2 * cfg.n_ff_exp, cfg.n_ff_exp)
            } else {
                ("ffn_up_exps.weight", cfg.n_ff_exp, 0)
            };
            // Muse Spark's experts run on a projected latent, so their
            // input and output width is the latent's, not the model's.
            let latent_down = if g.tensor(&p("ffn_latent_down.weight")).is_some() {
                let m = load_qmat(&g, &p("ffn_latent_down.weight"))?;
                if m.cols != cfg.n_embd {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: ffn_latent_down is {}x{}, expected [latent, {}]",
                            m.rows, m.cols, cfg.n_embd
                        ),
                    ));
                }
                Some(m)
            } else {
                None
            };
            let expert_width = latent_down.as_ref().map_or(cfg.n_embd, |m| m.rows);
            let experts: Vec<Ffn> = if has_experts {
                match &store {
                    Some(store) => {
                        let gates = stream_expert_rows(
                            &g,
                            &p(gate_src.0),
                            ExpertKind::Gate,
                            l,
                            store,
                            cfg.n_expert,
                            expert_width,
                            cfg.n_ff_exp,
                            gate_src.1,
                            gate_src.2,
                        )?;
                        let ups = stream_expert_rows(
                            &g,
                            &p(up_src.0),
                            ExpertKind::Up,
                            l,
                            store,
                            cfg.n_expert,
                            expert_width,
                            cfg.n_ff_exp,
                            up_src.1,
                            up_src.2,
                        )?;
                        let downs = stream_experts(
                            &g,
                            &p("ffn_down_exps.weight"),
                            ExpertKind::Down,
                            l,
                            store,
                            cfg.n_expert,
                            cfg.n_ff_exp,
                            expert_width,
                        )?;
                        gates
                            .into_iter()
                            .zip(ups)
                            .zip(downs)
                            .map(|((gate, up), down)| Ffn { gate, up, down })
                            .collect()
                    }
                    None => {
                        let gates = load_expert_rows(
                            &g,
                            &p(gate_src.0),
                            cfg.n_expert,
                            expert_width,
                            cfg.n_ff_exp,
                            gate_src.1,
                            gate_src.2,
                        )?;
                        let ups = load_expert_rows(
                            &g,
                            &p(up_src.0),
                            cfg.n_expert,
                            expert_width,
                            cfg.n_ff_exp,
                            up_src.1,
                            up_src.2,
                        )?;
                        let downs = load_experts(
                            &g,
                            &p("ffn_down_exps.weight"),
                            cfg.n_expert,
                            cfg.n_ff_exp,
                            expert_width,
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
            } else {
                Vec::new()
            };
            let optional_vec = |name: &str| -> io::Result<Option<Vec<f32>>> {
                if g.tensor(&p(name)).is_none() {
                    return Ok(None);
                }
                Ok(Some(load_tensor_f32(&g, &p(name))?.1))
            };
            // The routed experts' global scales, which their quantized rows
            // lack: a fused gate|up tensor carries one tensor for both.
            let expert_scales = if !has_experts {
                None
            } else {
                let first = |names: &[&str]| -> io::Result<Option<Vec<f32>>> {
                    for n in names {
                        if let Some(v) = optional_vec(n)? {
                            return Ok(Some(v));
                        }
                    }
                    Ok(None)
                };
                let gate = first(&["ffn_gate_up_exps.scale", "ffn_gate_exps.scale"])?;
                let up = first(&["ffn_gate_up_exps.scale", "ffn_up_exps.scale"])?;
                let down = first(&["ffn_down_exps.scale"])?;
                let check = |v: Option<Vec<f32>>, what: &str| -> io::Result<Vec<f32>> {
                    match v {
                        Some(v) if v.len() == cfg.n_expert => Ok(v),
                        Some(v) => Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: {what}_exps.scale has {} entries, expected {}",
                                v.len(),
                                cfg.n_expert
                            ),
                        )),
                        None => Ok(vec![1.0; cfg.n_expert]),
                    }
                };
                if gate.is_none() && up.is_none() && down.is_none() {
                    None
                } else {
                    Some(ExpertScales {
                        gate: check(gate, "gate")?,
                        up: check(up, "up")?,
                        down: check(down, "down")?,
                    })
                }
            };
            let ffn_named = |gate: &str, up: &str, down: &str| -> io::Result<Option<Ffn>> {
                if g.tensor(&p(gate)).is_none() {
                    return Ok(None);
                }
                Ok(Some(Ffn {
                    gate: Weights::Resident(load_qmat(&g, &p(gate))?),
                    up: Weights::Resident(load_qmat(&g, &p(up))?),
                    down: Weights::Resident(load_qmat(&g, &p(down))?),
                }))
            };
            let ffn = |prefix: &str| -> io::Result<Option<Ffn>> {
                ffn_named(
                    &format!("{prefix}_gate.weight"),
                    &format!("{prefix}_up.weight"),
                    &format!("{prefix}_down.weight"),
                )
            };
            // `ffn_gate/up/down` is the whole FFN of a dense layer;
            // `ffn_*_shexp` is the shared expert, which some families store
            // under the plain name instead.
            let plain = ffn("ffn")?;
            // the shared expert is `ffn_shexp_*` in most families and
            // `ffn_*_shexp` in mistral-large4
            let shexp = match ffn("ffn_shexp")? {
                Some(s) => Some(s),
                None => ffn_named(
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                )?,
            };
            let (shared, dense) = if has_router {
                // a model with several shared experts (Inkling) splits them
                // out instead of keeping one stacked FFN
                let s = if cfg.n_shared > 1 {
                    None
                } else {
                    shexp.or(plain)
                };
                (s, None)
            } else {
                (None, plain)
            };
            let router = if has_router {
                Some(load_qmat(&g, &p("ffn_gate_inp.weight"))?)
            } else {
                None
            };
            // glm-dsa's exp_probs_b: a per-expert bias that ranks the experts
            // for top-k without weighting them
            let router_bias = if has_router && g.tensor(&p("exp_probs_b.bias")).is_some() {
                let (_, b) = load_tensor_f32(&g, &p("exp_probs_b.bias"))?;
                if b.len() != cfg.n_expert {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: exp_probs_b has {} entries, expected {}",
                            b.len(),
                            cfg.n_expert
                        ),
                    ));
                }
                Some(b)
            } else {
                None
            };
            // Inkling's per-layer output scale: the dense MLP's or the
            // router's, applied to the experts' weights
            let gscale = match optional_vec("ffn_gscale.weight")? {
                Some(v) => v.first().copied().unwrap_or(1.0),
                None => 1.0,
            };
            let (dense_scale, router_gscale) = if has_router {
                (1.0, gscale)
            } else {
                (gscale, 1.0)
            };
            // Inkling's shared experts are normalized together with the
            // routed ones, and the file stacks them along a third dimension:
            // gate/up are [n_embd, n_ff, ns] and down is [n_ff, n_embd, ns].
            // A single shared expert is already `shared` above, so splitting
            // only starts at two.
            let mut shared_experts = Vec::new();
            if has_router && cfg.n_shared > 1 && g.tensor(&p("ffn_gate_shexp.weight")).is_some() {
                let sg = load_mat(&g, &p("ffn_gate_shexp.weight"))?;
                let su = load_mat(&g, &p("ffn_up_shexp.weight"))?;
                let sd = load_mat(&g, &p("ffn_down_shexp.weight"))?;
                let w = cfg.n_ff_exp;
                if sg.rows != cfg.n_shared * w
                    || sg.cols != cfg.n_embd
                    || sd.rows != cfg.n_shared * cfg.n_embd
                    || sd.cols != w
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: shared experts are {}x{}/{}, expected [{}, {}] \
                             and [{}, {w}] for {} of them",
                            sg.rows,
                            sg.cols,
                            sd.rows,
                            cfg.n_shared * w,
                            cfg.n_embd,
                            cfg.n_shared * cfg.n_embd,
                            cfg.n_shared
                        ),
                    ));
                }
                let rows = |m: &Mat, r0: usize, n: usize| -> QMat {
                    let data = m.data[r0 * m.cols..(r0 + n) * m.cols]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect();
                    QMat::new(n, m.cols, GgmlType::F32, data)
                };
                for j in 0..cfg.n_shared {
                    shared_experts.push(Ffn {
                        gate: Weights::Resident(rows(&sg, j * w, w)),
                        up: Weights::Resident(rows(&su, j * w, w)),
                        down: Weights::Resident(rows(&sd, j * cfg.n_embd, cfg.n_embd)),
                    });
                }
            }
            // a hidden layer always has an FFN; only the last of a model with
            // a Multi-Token-Prediction head (mistral-large4) can be FFN-free,
            // since that head is the only thing it carries
            if !has_router && dense.is_none() && l + 1 != n_layer {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("layer {l}: neither experts nor a dense FFN"),
                ));
            }
            // LFM3 alternates short-convolution and attention layers, and
            // says which is which only through the tensors it stores.
            let is_conv = g.tensor(&p("attn_q.weight")).is_none()
                && (g.tensor(&p("shortconv.in_proj.weight")).is_some()
                    || g.tensor(&p("conv.in_proj.weight")).is_some());
            // Qwen3.5/3.6 alternates full attention with Gated DeltaNet
            // layers, which store their query, key and value fused.
            let is_deltanet = g.tensor(&p("attn_qkv.weight")).is_some()
                && (g.tensor(&p("ssm_conv1d.weight")).is_some() || g.tensor(&p("ssm_a")).is_some());
            // Kimi-K3's KDA layers convolve their query, key and value.
            let is_kda = g.tensor(&p("attn_q_conv1d.weight")).is_some()
                || g.tensor(&p("ssm_conv1d_q.weight")).is_some();
            // MiMo-V2 is a hybrid stack whose sliding-window and full layers
            // differ in head count, kv heads, key and value width, and value
            // scale: each layer carries its own geometry, and its qkv comes
            // as one fused `[Q|K|V]` projection. Inkling is a hybrid stack
            // too, and scales its scores by `1/head_dim` instead of the usual
            // `1/sqrt(head_dim)` since it normalizes q and k per head.
            let per_layer_geom = cfg.arch == "mimo2" || cfg.inkling;
            let attn_geom = if per_layer_geom && !is_conv && !is_deltanet {
                let pl = |key: &str, dflt: usize| {
                    per_layer_usize(&g, &mp(key), cfg.n_layer)
                        .and_then(|v| cfg.per_layer_at(&v, l))
                        .filter(|&v| v > 0)
                        .unwrap_or(dflt)
                };
                let hd_l = pl("attention.key_length", cfg.head_dim());
                Some(AttnGeom {
                    n_head: pl("attention.head_count", cfg.n_head),
                    n_head_kv: pl("attention.head_count_kv", cfg.n_head_kv),
                    head_dim: hd_l,
                    v_head_dim: pl("attention.value_length", cfg.v_head_dim()),
                    v_scale: g
                        .get_meta(&mp("attention.value_scale"))
                        .and_then(|v| v.as_f32())
                        .unwrap_or(1.0),
                    score_scale: if cfg.arch == "inkling" {
                        1.0 / hd_l as f32
                    } else {
                        0.0
                    },
                })
            } else {
                None
            };
            let n_head_l = attn_geom.map_or(cfg.n_head, |a| a.n_head);
            let head_dim_l = attn_geom.map_or(cfg.head_dim(), |a| a.head_dim);
            // Per-layer attention variants.
            let sliding_layer = sliding
                .as_ref()
                .and_then(|s| cfg.per_layer_at(s, l))
                .unwrap_or(windows.is_some());
            let window_at = windows.as_ref().and_then(|w| cfg.per_layer_at(w, l));
            let window = if sliding_layer {
                window_at.filter(|&w| w > 0)
            } else {
                None
            };
            // Inkling's learned relative-position bias covers the window on
            // a sliding layer and the model-wide extent on a global one. The
            // bank holds one logit per backward distance and mixing column,
            // and `rel_proj` mixes it into one bias per head and distance.
            let rel_ext = match window_at {
                Some(w) if sliding_layer && w > 0 => w,
                _ => cfg.rel_extent,
            };
            let rel_bank =
                if cfg.d_rel > 0 && rel_ext > 0 && g.tensor(&p("attn_rel_proj.weight")).is_some() {
                    let m = load_mat(&g, &p("attn_rel_proj.weight"))?;
                    if m.rows != cfg.d_rel || m.cols != rel_ext {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: attn_rel_proj is {}x{}, expected [{}, {rel_ext}]",
                                m.rows, m.cols, cfg.d_rel
                            ),
                        ));
                    }
                    Some(m.data)
                } else if cfg.d_rel > 0
                    && rel_ext > 0
                    && g.tensor(&p("attn_rel_bias.weight")).is_some()
                {
                    // A later GGUF stores the bank transposed, [ext, d_rel].
                    let m = load_mat(&g, &p("attn_rel_bias.weight"))?;
                    if m.rows != rel_ext || m.cols != cfg.d_rel {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: attn_rel_bias is {}x{}, expected [{rel_ext}, {}]",
                                m.rows, m.cols, cfg.d_rel
                            ),
                        ));
                    }
                    let mut t = vec![0f32; m.data.len()];
                    for a in 0..rel_ext {
                        for b in 0..cfg.d_rel {
                            t[b * rel_ext + a] = m.data[a * cfg.d_rel + b];
                        }
                    }
                    Some(t)
                } else {
                    None
                };
            let rel_proj = if g.tensor(&p("attn_r.weight")).is_some() {
                Some(load_qmat(&g, &p("attn_r.weight"))?)
            } else if g.tensor(&p("attn_rel.weight")).is_some() {
                Some(load_qmat(&g, &p("attn_rel.weight"))?)
            } else {
                None
            };
            // The short convolutions around the sub-layers (Inkling). A GGUF
            // folds Inkling-2's into the taps (residual and 1/sqrt(K+1)
            // included, a global layer's static taps with 1/sqrt(2K+1)), and
            // a later generation keeps them unfolded but stores a global
            // layer's static taps in convolution order, [chans, K]. JXML
            // holds a local layer's taps as [chans, K] with index j tapping
            // lag K-1-j (what `sconv_rows` reads) and a global layer's
            // static ones as [K, chans] lag-major (what `dsconv_rows`
            // reads).
            let kv_dim_l = attn_geom.map_or(cfg.n_head_kv * cfg.head_dim(), |a| {
                a.n_head_kv * a.head_dim
            });
            let mut k_dyn_scale = 1.0f32;
            let mut v_dyn_scale = 1.0f32;
            let (k_conv, v_conv, attn_conv, mlp_conv) = if cfg.inkling2 {
                let k = cfg.sconv_k;
                let any = ["shortconv_k.weight", "attn_k_conv.weight", "shortconv_attn.weight"]
                    .iter()
                    .any(|n| g.tensor(&p(n)).is_some());
                if any && k == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("layer {l}: short convolutions without a width"),
                    ));
                }
                let sq = ((k + 1) as f32).sqrt();
                let sq2 = ((2 * k + 1) as f32).sqrt();
                // [chans, K] convolution order -> [K, chans] lag-major
                let reorder = |w: &[f32], chans: usize| -> Vec<f32> {
                    let mut o = vec![0f32; w.len()];
                    for ch in 0..chans {
                        for j in 0..k {
                            o[j * chans + ch] = w[ch * k + (k - 1 - j)];
                        }
                    }
                    o
                };
                let unfold = |w: &[f32]| -> Vec<f32> {
                    w.iter()
                        .enumerate()
                        .map(|(i, &v)| v * sq - if i % k + 1 == k { 1.0 } else { 0.0 })
                        .collect()
                };
                if g.tensor(&p("shortconv_attn.weight")).is_some() {
                    // the folded generation: the dynamic taps are folded too
                    if !sliding_layer {
                        k_dyn_scale = sq2;
                        v_dyn_scale = sq2;
                    }
                    let kv = |name: &str| -> io::Result<Option<Vec<f32>>> {
                        Ok(optional_vec(name)?.map(|w| {
                            if sliding_layer {
                                unfold(&w)
                            } else {
                                // unfold lag-major: reorder, then the residual
                                // falls on lag 0
                                let mut o = reorder(&w, kv_dim_l);
                                for v in o.iter_mut() {
                                    *v *= sq2;
                                }
                                for v in o.iter_mut().take(kv_dim_l) {
                                    *v -= 1.0;
                                }
                                o
                            }
                        }))
                    };
                    (
                        kv("shortconv_k.weight")?,
                        kv("shortconv_v.weight")?,
                        optional_vec("shortconv_attn.weight")?.map(|w| unfold(&w)),
                        optional_vec("shortconv_mlp.weight")?.map(|w| unfold(&w)),
                    )
                } else {
                    // the later generation: taps as the checkpoint has them
                    let st = |name: &str| -> io::Result<Option<Vec<f32>>> {
                        Ok(optional_vec(name)?.map(|w| {
                            if sliding_layer {
                                w
                            } else {
                                reorder(&w, kv_dim_l)
                            }
                        }))
                    };
                    (
                        st("attn_k_conv.weight")?,
                        st("attn_v_conv.weight")?,
                        optional_vec("attn_post_conv.weight")?,
                        optional_vec("ffn_post_conv.weight")?,
                    )
                }
            } else {
                (
                    optional_vec("shortconv_k.weight")?,
                    optional_vec("shortconv_v.weight")?,
                    optional_vec("shortconv_attn.weight")?,
                    optional_vec("shortconv_mlp.weight")?,
                )
            };
            // Inkling-2's extras: input norms (global layers), the dynamic
            // key/value taps of a global layer's convolutions, the L2 clip
            // scales, the per-token sink projection, and the block-residual
            // queries of the attention and the MLP.
            let q_in_norm = optional_vec("attn_q_in_norm.weight")?
                .or(optional_vec("attn_q_inp_norm.weight")?);
            let k_in_norm = optional_vec("attn_k_in_norm.weight")?
                .or(optional_vec("attn_k_inp_norm.weight")?);
            let v_in_norm = optional_vec("attn_v_in_norm.weight")?
                .or(optional_vec("attn_v_inp_norm.weight")?);
            let opt_qmat = |name: &str| -> io::Result<Option<QMat>> {
                if g.tensor(&p(name)).is_some() {
                    Ok(Some(load_qmat(&g, &p(name))?))
                } else {
                    Ok(None)
                }
            };
            let sink_proj = opt_qmat("attn_sink_proj.weight")?;
            let q_clip = optional_vec("attn_q_clip.weight")?.unwrap_or_default();
            let r_clip = match optional_vec("attn_r_clip.weight")? {
                Some(w) => w,
                None => optional_vec("attn_rel_clip.weight")?.unwrap_or_default(),
            };
            let k_dyn = match opt_qmat("attn_k_conv_proj.weight")? {
                Some(w) => Some(w),
                None => opt_qmat("shortconv_k_dyn.weight")?,
            };
            let v_dyn = match opt_qmat("attn_v_conv_proj.weight")? {
                Some(w) => Some(w),
                None => opt_qmat("shortconv_v_dyn.weight")?,
            };
            // Inkling-2's loop controllers, one (down, forget, gain) per
            // message site: attention, k, v and MLP. The later GGUF names
            // them after the site, the earlier one after what they gate.
            let mut loop_ctrl = Vec::new();
            if cfg.inkling2 {
                for (site, what) in [
                    ("loop_q_ctrl_", "loop_attn_"),
                    ("loop_k_ctrl_", "loop_k_"),
                    ("loop_v_ctrl_", "loop_v_"),
                    ("loop_ffn_ctrl_", "loop_mlp_"),
                ] {
                    let part = |name: &str| -> io::Result<Option<QMat>> {
                        match opt_qmat(&format!("{site}{name}.weight"))? {
                            Some(w) => Ok(Some(w)),
                            None => opt_qmat(&format!("{what}{name}.weight")),
                        }
                    };
                    if let (Some(d), Some(f), Some(gain)) =
                        (part("down")?, part("forget")?, part("gain")?)
                    {
                        if d.cols != 2 * cfg.n_embd
                            || f.rows != cfg.n_embd
                            || gain.rows != cfg.n_embd
                            || f.cols != d.rows
                            || gain.cols != d.rows
                        {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "layer {l}: {site}* is down {}x{}, forget {}x{}, gain {}x{}",
                                    d.rows, d.cols, f.rows, f.cols, gain.rows, gain.cols
                                ),
                            ));
                        }
                        loop_ctrl.push((d, f, gain));
                    }
                }
            }
            let attn_res_q = match optional_vec("attn_res_query.weight")? {
                Some(q) => Some(q),
                None => optional_vec("attn_res_score.weight")?,
            };
            let mlp_res_q = match optional_vec("ffn_res_query.weight")? {
                Some(q) => Some(q),
                None => optional_vec("ffn_res_score.weight")?,
            };
            let gate_proj = if cfg.inkling2 {
                opt_qmat("attn_gate.weight")?
            } else {
                None
            };
            // Muse Spark's full-attention layers are NoPE (their
            // layer_rope_theta is 0), which the file expresses only through
            // the sliding pattern.
            let rotary = if cfg.arch == "muse-spark" {
                sliding_layer
            } else if cfg.inkling || cfg.glm53 {
                // positions come from the learned relative bias (Inkling) or
                // from nothing at all: GLM-5.3 is NoPE
                false
            } else {
                rope_pattern
                    .as_ref()
                    .and_then(|r| cfg.per_layer_at(r, l))
                    .unwrap_or(true)
            };
            let rope_dim = rope_dims
                .as_ref()
                .and_then(|d| cfg.per_layer_at(d, l))
                .unwrap_or(head_dim_l)
                .min(head_dim_l)
                & !1;
            let theta = if sliding_layer {
                theta_swa.unwrap_or(cfg.rope_theta)
            } else {
                cfg.rope_theta
            };
            let learned = !sliding_layer || theta_swa.is_none();
            let rope = (!is_conv && !is_kda && rotary && rope_dim >= 2)
                .then(|| make_rope(rope_dim, theta, learned));
            // MLA stores one shared KV latent instead of per-head k/v, so it
            // replaces the whole plain attention block. A layer that reads
            // another layer's latent has no kv_a of its own but is still MLA.
            let kv_src = kv_source_map
                .as_ref()
                .and_then(|m| cfg.per_layer_at(m, l))
                .filter(|&s| s != l);
            if let Some(s) = kv_src {
                if s >= l {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: attention.kv_source_map reads layer {s}, \
                             which is not an earlier layer"
                        ),
                    ));
                }
            }
            let mla = if g.tensor(&p("attn_kv_a_mqa.weight")).is_some() || kv_src.is_some() {
                let meta_usize = |key: &str| -> io::Result<usize> {
                    g.get_meta(&mp(key))
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("MLA layer {l} needs {}.{key}", cfg.arch),
                            )
                        })
                };
                let kv_lora = meta_usize("attention.kv_lora_rank")?;
                // a NoPE layer has no rotary part at all: its whole key is
                // the unrotated one, and the query head stays as wide
                let qk_rope = if rotary {
                    meta_usize("rope.dimension_count")?
                } else {
                    0
                };
                // key_length_mla is the whole MLA key width, the unrotated part
                // plus the rotated one
                let qk_head = meta_usize("attention.key_length_mla")?;
                let qk_nope = qk_head.checked_sub(qk_rope).filter(|&n| n > 0).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "{}.attention.key_length_mla ({qk_head}) must exceed rope.dimension_count ({qk_rope})",
                            cfg.arch
                        ),
                    )
                })?;
                let v_head = meta_usize("attention.value_length_mla")?;
                let (kv_a, kv_a_norm) = if kv_src.is_none() {
                    let kv_a = load_qmat(&g, &p("attn_kv_a_mqa.weight"))?;
                    if kv_a.rows != kv_lora + qk_rope || kv_a.cols != cfg.n_embd {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: attn_kv_a_mqa is {}x{}, expected {}x{}",
                                kv_a.rows,
                                kv_a.cols,
                                kv_lora + qk_rope,
                                cfg.n_embd
                            ),
                        ));
                    }
                    (
                        Some(kv_a),
                        Some(load_tensor_f32(&g, &p("attn_kv_a_norm.weight"))?.1),
                    )
                } else {
                    (None, None)
                };
                let q_a = if g.tensor(&p("attn_q_a.weight")).is_some() {
                    Some(load_qmat(&g, &p("attn_q_a.weight"))?)
                } else {
                    None
                };
                // The absorbed attention reads single rows of k_b/v_b and
                // columns of v_b, so those two are held dequantized.
                let q_b = load_qmat(&g, &p("attn_q_b.weight"))?;
                // Kimi-K3 and GLM-5.3 store k_b as [head][kv_lora][nope],
                // while the absorbed query reads [head][nope][kv_lora] rows:
                // transpose.
                let kimi = cfg.arch == "kimi-k3";
                let k_transposed = kimi || cfg.glm53;
                let k_b = if k_transposed {
                    let raw = load_mat(&g, &p("attn_k_b.weight"))?;
                    if (raw.rows, raw.cols) != (cfg.n_head * kv_lora, qk_nope) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: attn_k_b is {}x{}, expected {}x{}",
                                raw.rows,
                                raw.cols,
                                cfg.n_head * kv_lora,
                                qk_nope
                            ),
                        ));
                    }
                    let mut data = vec![0f32; raw.rows * raw.cols];
                    for hh in 0..cfg.n_head {
                        for r in 0..kv_lora {
                            for d in 0..qk_nope {
                                data[(hh * qk_nope + d) * kv_lora + r] =
                                    raw.data[(hh * kv_lora + r) * qk_nope + d];
                            }
                        }
                    }
                    Mat {
                        rows: cfg.n_head * qk_nope,
                        cols: kv_lora,
                        data,
                    }
                } else {
                    load_mat(&g, &p("attn_k_b.weight"))?
                };
                let v_b = load_mat(&g, &p("attn_v_b.weight"))?;
                let o = load_qmat(&g, &p("attn_output.weight"))?;
                let expect = |what: &str, rows: usize, cols: usize, got: (usize, usize)| {
                    if got == (rows, cols) {
                        return Ok(());
                    }
                    Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: {what} is {}x{}, expected {rows}x{cols}",
                            got.0, got.1
                        ),
                    ))
                };
                expect(
                    "attn_q_b",
                    cfg.n_head * (qk_nope + qk_rope),
                    q_a.as_ref().map_or(cfg.n_embd, |q| q.rows),
                    (q_b.rows, q_b.cols),
                )?;
                expect(
                    "attn_k_b",
                    cfg.n_head * qk_nope,
                    kv_lora,
                    (k_b.rows, k_b.cols),
                )?;
                expect(
                    "attn_v_b",
                    cfg.n_head * v_head,
                    kv_lora,
                    (v_b.rows, v_b.cols),
                )?;
                expect(
                    "attn_output",
                    cfg.n_embd,
                    cfg.n_head * v_head,
                    (o.rows, o.cols),
                )?;
                // per-head query scale, applied after rope (mistral-large4)
                let ssmax = match (
                    g.tensor(&p("attn_ssmax.weight")),
                    g.tensor(&p("attn_ssmax.bias")),
                ) {
                    (Some(_), Some(_)) => {
                        let s = load_tensor_f32(&g, &p("attn_ssmax.weight"))?.1;
                        let b = load_tensor_f32(&g, &p("attn_ssmax.bias"))?.1;
                        if s.len() != cfg.n_head || b.len() != cfg.n_head {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "layer {l}: attn_ssmax has {}/{} entries, expected {}",
                                    s.len(),
                                    b.len(),
                                    cfg.n_head
                                ),
                            ));
                        }
                        Some((s, b))
                    }
                    (None, None) => None,
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("layer {l}: attn_ssmax needs both weight and bias"),
                        ))
                    }
                };
                // Kimi-K3's MLA rotates nothing: its roped key half is
                // copied unrotated into the cache.
                let gate = if g.tensor(&p("attn_gate.weight")).is_some() {
                    let gate = load_qmat(&g, &p("attn_gate.weight"))?;
                    expect(
                        "attn_gate",
                        cfg.n_head * v_head,
                        cfg.n_embd,
                        (gate.rows, gate.cols),
                    )?;
                    Some(gate)
                } else {
                    None
                };
                Some(Mla {
                    q_a,
                    q_a_norm: optional_vec("attn_q_a_norm.weight")?,
                    q_b,
                    kv_a,
                    kv_a_norm,
                    k_b: k_b.data,
                    v_b: v_b.data,
                    o,
                    gate,
                    qk_nope,
                    qk_rope,
                    kv_lora,
                    v_head,
                    ssmax,
                    kv_source: kv_src,
                    rope: (qk_rope >= 2 && !kimi)
                        .then(|| make_rope(qk_rope, cfg.rope_theta, learned)),
                })
            } else {
                None
            };
            // A shared-KV layer reads its source's cached rows as they are,
            // so the two must agree on the roped key width.
            if let (Some(src), Some(m)) = (kv_src, &mla) {
                let src_mla = layers
                    .get(src)
                    .and_then(|l: &Layer| l.mla.as_ref())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: attention.kv_source_map reads layer {src}, \
                                 which is not an MLA layer"
                            ),
                        )
                    })?;
                if m.qk_rope > 0 && src_mla.qk_rope != m.qk_rope {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: reads layer {src}'s KV cache, but their roped keys are {} and {} wide",
                            src_mla.qk_rope, m.qk_rope
                        ),
                    ));
                }
            }
            // An MLA layer has no plain q/k/v/output projections: its
            // attention lives in the `Mla` above, so the slots get stubs.
            let stub = || QMat::new(1, 1, GgmlType::F32, vec![0u8; 4]);
            let (mut wq, mut wk, wv, wo) = if mla.is_some() || is_conv || is_deltanet {
                (stub(), stub(), stub(), stub())
            } else if attn_geom.is_some() && g.tensor(&p("attn_qkv.weight")).is_some() {
                // MiMo-V2 fuses q, k and v into one tensor; Inkling also has
                // per-layer geometry but keeps them apart
                let ag = attn_geom.unwrap();
                let qkv = load_qmat(&g, &p("attn_qkv.weight"))?;
                let (q, k) = (ag.n_head * ag.head_dim, ag.n_head_kv * ag.head_dim);
                let v = ag.n_head_kv * ag.v_head_dim;
                if (qkv.rows, qkv.cols) != (q + k + v, cfg.n_embd) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: attn_qkv is {}x{}, expected {}x{}",
                            qkv.rows,
                            qkv.cols,
                            q + k + v,
                            cfg.n_embd
                        ),
                    ));
                }
                (
                    qkv.rows_range(0, q),
                    qkv.rows_range(q, q + k),
                    qkv.rows_range(q + k, q + k + v),
                    load_qmat(&g, &p("attn_output.weight"))?,
                )
            } else {
                (
                    load_qmat(&g, &p("attn_q.weight"))?,
                    load_qmat(&g, &p("attn_k.weight"))?,
                    load_qmat(&g, &p("attn_v.weight"))?,
                    load_qmat(&g, &p("attn_output.weight"))?,
                )
            };
            // Muse Spark stores its rotary rows in llama.cpp's permuted
            // order: swap them back so the HF-layout rope pairs
            // (j, j + head_dim/2).
            if cfg.arch == "muse-spark" && mla.is_none() && !is_conv && !is_deltanet {
                unpermute_rope_rows(&mut wq, cfg.n_head, cfg.head_dim())?;
                unpermute_rope_rows(&mut wk, cfg.n_head_kv, cfg.head_dim())?;
            }
            // Kimi-K3's linear layers size their queries by the KDA heads,
            // not the attention heads
            let q_rows = if is_kda {
                cfg.kda_heads * cfg.kda_hd
            } else {
                n_head_l * head_dim_l
            };
            let attn_gate = mla.is_none() && !is_deltanet && wq.rows == 2 * q_rows;
            if mla.is_none() && !is_conv && !is_deltanet && wq.rows != q_rows && !attn_gate {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "layer {l}: attn_q is {} rows, expected {} (or twice that with an output gate)",
                        wq.rows,
                        n_head_l * head_dim_l
                    ),
                ));
            }
            let sinks = optional_vec("attn_sinks.weight")?;
            if let Some(s) = &sinks {
                if s.len() != n_head_l {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: {} attention sinks for {} heads",
                            s.len(),
                            n_head_l
                        ),
                    ));
                }
            }
            let mut q_norm = optional_vec("attn_q_norm.weight")?;
            let mut k_norm = optional_vec("attn_k_norm.weight")?;
            if cfg.arch == "muse-spark" {
                // the norm vectors are permuted like the rows they scale
                if let Some(w) = &mut q_norm {
                    unpermute_rope_vec(w)?;
                }
                if let Some(w) = &mut k_norm {
                    unpermute_rope_vec(w)?;
                }
            }
            if attn_gate {
                if let Some(w) = &q_norm {
                    if w.len() != cfg.head_dim() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: gated attention needs a per-head q-norm of {} \
                                 weights, got {}",
                                cfg.head_dim(),
                                w.len()
                            ),
                        ));
                    }
                }
            }
            let shortconv = if is_conv {
                // the HF converter may keep the `conv.` prefix instead of
                // llama.cpp's `shortconv.`
                let sc_name = |n: &str| -> String {
                    let short = p(&format!("shortconv.{n}"));
                    if g.tensor(&short).is_some() {
                        short
                    } else {
                        p(&format!("conv.{n}"))
                    }
                };
                let bad = |what: &str, got: (usize, usize), want: (usize, usize)| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: {what} is {}x{}, expected {}x{}",
                            got.0, got.1, want.0, want.1
                        ),
                    )
                };
                let in_proj = load_qmat(&g, &sc_name("in_proj.weight"))?;
                if (in_proj.rows, in_proj.cols) != (3 * cfg.n_embd, cfg.n_embd) {
                    return Err(bad(
                        "shortconv.in_proj",
                        (in_proj.rows, in_proj.cols),
                        (3 * cfg.n_embd, cfg.n_embd),
                    ));
                }
                let out_proj = load_qmat(&g, &sc_name("out_proj.weight"))?;
                if (out_proj.rows, out_proj.cols) != (cfg.n_embd, cfg.n_embd) {
                    return Err(bad(
                        "shortconv.out_proj",
                        (out_proj.rows, out_proj.cols),
                        (cfg.n_embd, cfg.n_embd),
                    ));
                }
                let (dims, taps) = load_tensor_f32(&g, &sc_name("conv.weight"))?;
                if dims.len() != 2 || dims[1] as usize != cfg.n_embd {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: shortconv.conv has dims {dims:?}, expected [{}, {}]",
                            dims.first().copied().unwrap_or(0),
                            cfg.n_embd
                        ),
                    ));
                }
                let k = dims[0] as usize;
                if !(2..=64).contains(&k) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("layer {l}: shortconv width {k} is outside 2..=64"),
                    ));
                }
                Some(ShortConv {
                    in_proj,
                    taps,
                    k,
                    out_proj,
                })
            } else {
                None
            };
            let deltanet = if is_deltanet {
                let kv = cfg.dn_k_heads * cfg.dn_k_dim;
                let vv = cfg.dn_v_heads * cfg.dn_v_dim;
                let conv_dim = 2 * kv + vv;
                let missing =
                    |name: &str| io::Error::new(io::ErrorKind::NotFound, format!("tensor {name}"));
                let bad = |what: &str, got: (usize, usize), want: (usize, usize)| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: {what} is {}x{}, expected {}x{}",
                            got.0, got.1, want.0, want.1
                        ),
                    )
                };
                if kv == 0 || vv == 0 || cfg.dn_conv_k == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("layer {l}: DeltaNet layer in a file without the ssm.* widths"),
                    ));
                }
                // Ollama's converter names the decay offset `ssm_dt`
                let opt_name = |a: &str, b: &str| -> Option<String> {
                    if g.tensor(&p(a)).is_some() {
                        Some(p(a))
                    } else if g.tensor(&p(b)).is_some() {
                        Some(p(b))
                    } else {
                        None
                    }
                };
                let qkv = load_qmat(&g, &p("attn_qkv.weight"))?;
                if (qkv.rows, qkv.cols) != (conv_dim, cfg.n_embd) {
                    return Err(bad(
                        "attn_qkv",
                        (qkv.rows, qkv.cols),
                        (conv_dim, cfg.n_embd),
                    ));
                }
                let z_name = opt_name("attn_gate.weight", "ssm_gate.weight")
                    .ok_or_else(|| missing(&p("ssm_gate.weight")))?;
                let z = load_qmat(&g, &z_name)?;
                if (z.rows, z.cols) != (vv, cfg.n_embd) {
                    return Err(bad("ssm_gate", (z.rows, z.cols), (vv, cfg.n_embd)));
                }
                let b = load_qmat(&g, &p("ssm_beta.weight"))?;
                if (b.rows, b.cols) != (cfg.dn_v_heads, cfg.n_embd) {
                    return Err(bad(
                        "ssm_beta",
                        (b.rows, b.cols),
                        (cfg.dn_v_heads, cfg.n_embd),
                    ));
                }
                let a = load_qmat(&g, &p("ssm_alpha.weight"))?;
                if (a.rows, a.cols) != (cfg.dn_v_heads, cfg.n_embd) {
                    return Err(bad(
                        "ssm_alpha",
                        (a.rows, a.cols),
                        (cfg.dn_v_heads, cfg.n_embd),
                    ));
                }
                let out = load_qmat(&g, &p("ssm_out.weight"))?;
                if (out.rows, out.cols) != (cfg.n_embd, vv) {
                    return Err(bad("ssm_out", (out.rows, out.cols), (cfg.n_embd, vv)));
                }
                // the convolution is stored [conv_dim, conv_k]
                let (dims, conv) = load_tensor_f32(&g, &p("ssm_conv1d.weight"))?;
                if dims.len() != 2
                    || dims[0] as usize != cfg.dn_conv_k
                    || dims[1] as usize != conv_dim
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: ssm_conv1d has dims {dims:?}, expected [{}, {conv_dim}]",
                            cfg.dn_conv_k
                        ),
                    ));
                }
                let dt_name =
                    opt_name("ssm_dt.bias", "ssm_dt").ok_or_else(|| missing(&p("ssm_dt.bias")))?;
                let dt_bias = load_tensor_f32(&g, &dt_name)?.1;
                let a_log = load_tensor_f32(&g, &p("ssm_a"))?.1;
                if dt_bias.len() != cfg.dn_v_heads || a_log.len() != cfg.dn_v_heads {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: DeltaNet has {} dt biases and {} decays for {} heads",
                            dt_bias.len(),
                            a_log.len(),
                            cfg.dn_v_heads
                        ),
                    ));
                }
                let norm = load_tensor_f32(&g, &p("ssm_norm.weight"))?.1;
                if norm.len() != cfg.dn_v_dim {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: ssm_norm has {} weights, expected {}",
                            norm.len(),
                            cfg.dn_v_dim
                        ),
                    ));
                }
                Some(DeltaNet {
                    qkv,
                    z,
                    b,
                    a,
                    conv,
                    dt_bias,
                    a_log,
                    norm,
                    out,
                })
            } else {
                None
            };
            // Kimi-K3's KDA: a gated delta rule with per-channel decay over a
            // convolved query, key and value.
            let kda = if is_kda {
                let hd = cfg.kda_hd;
                let nh = cfg.kda_heads;
                let width = nh * hd;
                let k = cfg.kda_conv_k;
                if hd == 0 || nh == 0 || k == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("layer {l}: KDA layer in a file without linear_attn_config"),
                    ));
                }
                let proj = |name: &str, rows: usize, cols: usize| -> io::Result<QMat> {
                    let w = load_qmat(&g, &p(name))?;
                    if (w.rows, w.cols) != (rows, cols) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: {name} is {}x{}, expected {rows}x{cols}",
                                w.rows, w.cols
                            ),
                        ));
                    }
                    Ok(w)
                };
                let q = proj("attn_q.weight", width, cfg.n_embd)?;
                let k_w = proj("attn_k.weight", width, cfg.n_embd)?;
                let v_w = proj("attn_v.weight", width, cfg.n_embd)?;
                // the KDA output gate is `attn_g` here and `ssm_g` in the
                // GGUF name map colibri uses; GLM-5.3 splits it into a
                // down-projection `ssm_g_a` and an up-projection `ssm_g_b`
                let g_name = if g.tensor(&p("attn_g.weight")).is_some() {
                    "attn_g.weight"
                } else if g.tensor(&p("ssm_g_a.weight")).is_some() {
                    "ssm_g_a.weight"
                } else {
                    "ssm_g.weight"
                };
                let g_rows = if g_name == "ssm_g_a.weight" {
                    hd
                } else {
                    width
                };
                let g_w = proj(g_name, g_rows, cfg.n_embd)?;
                let g_b = if g_name == "ssm_g_a.weight" {
                    Some(proj("ssm_g_b.weight", width, hd)?)
                } else {
                    None
                };
                let o = proj("attn_output.weight", cfg.n_embd, width)?;
                let f_a = proj("ssm_f_a.weight", hd, cfg.n_embd)?;
                let f_b = proj("ssm_f_b.weight", width, hd)?;
                let beta = proj("ssm_beta.weight", nh, cfg.n_embd)?;
                let taps = |name: &str| -> io::Result<Vec<f32>> {
                    let w = load_tensor_f32(&g, &p(name))?.1;
                    if w.len() != width * k {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: {name} has {} values, expected {}",
                                w.len(),
                                width * k
                            ),
                        ));
                    }
                    Ok(w)
                };
                // `ssm_conv1d_{q,k,v}` is the name map's form
                let tap = |a: &str, b: &str| -> io::Result<Vec<f32>> {
                    taps(if g.tensor(&p(a)).is_some() { a } else { b })
                };
                let conv_q = tap("attn_q_conv1d.weight", "ssm_conv1d_q.weight")?;
                let conv_k = tap("attn_k_conv1d.weight", "ssm_conv1d_k.weight")?;
                let conv_v = tap("attn_v_conv1d.weight", "ssm_conv1d_v.weight")?;
                let dt = load_tensor_f32(&g, &p("ssm_dt.bias"))?.1;
                if dt.len() != width {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: ssm_dt has {} values, expected {width}",
                            dt.len()
                        ),
                    ));
                }
                // a GGUF stores -exp(A_log) per head; a checkpoint stores
                // A_log as [head_dim] zero-padded per head
                let a = if g.tensor(&p("ssm_a")).is_some() {
                    let sa = load_tensor_f32(&g, &p("ssm_a"))?.1;
                    if sa.len() != nh {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("layer {l}: ssm_a has {} values, expected {nh}", sa.len()),
                        ));
                    }
                    sa.iter().map(|&s| -s).collect::<Vec<f32>>()
                } else {
                    let al = load_tensor_f32(&g, &p("ssm_a_log"))?.1;
                    if al.len() < nh {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("layer {l}: A_log has {} values, expected {nh}", al.len()),
                        ));
                    }
                    al[..nh].iter().map(|&x| x.exp()).collect::<Vec<f32>>()
                };
                let norm = load_tensor_f32(&g, &p("ssm_norm.weight"))?.1;
                if norm.len() != hd {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: ssm_norm has {} weights, expected {hd}",
                            norm.len()
                        ),
                    ));
                }
                Some(Kda {
                    q,
                    k: k_w,
                    v: v_w,
                    g: g_w,
                    g_b,
                    o,
                    conv_q,
                    conv_k,
                    conv_v,
                    f_a,
                    f_b,
                    beta,
                    dt,
                    a,
                    norm,
                })
            } else {
                None
            };
            // a score weight is `norm * proj`, which a GGUF stores as one
            // vector and a checkpoint as the two factors
            let res_score =
                |gguf: &str, hf: Option<&str>, n: usize| -> io::Result<Option<Vec<f32>>> {
                    // GGUF names are global here, so one is also tried as the
                    // `blk.N.` tensor
                    let found = optional_vec(gguf)?.or(optional_vec(&p(gguf))?);
                    if let Some(v) = found {
                        if v.len() != n {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("layer {l}: {gguf} has {} values, expected {n}", v.len()),
                            ));
                        }
                        return Ok(Some(v));
                    }
                    match hf {
                        Some(hf) => {
                            let rn = optional_vec(&format!("{hf}_norm.weight"))?;
                            let rp = optional_vec(&format!("{hf}_proj.weight"))?;
                            match (rn, rp) {
                                (Some(a), Some(b)) if a.len() == n && b.len() == n => {
                                    Ok(Some(a.iter().zip(&b).map(|(x, y)| x * y).collect()))
                                }
                                (None, None) => Ok(None),
                                _ => Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("layer {l}: {hf} needs norm and proj of {n} values"),
                                )),
                            }
                        }
                        None => Ok(None),
                    }
                };
            // an MLA layer's gate lives in its `Mla` (it multiplies the
            // expanded context, not the query)
            let head_gate = if is_conv
                || is_deltanet
                || mla.is_some()
                || cfg.inkling2
                || g.tensor(&p("attn_gate.weight")).is_none()
            {
                None
            } else {
                let gate = load_qmat(&g, &p("attn_gate.weight"))?;
                // one scalar per head, or one weight per attention channel
                if (gate.rows != cfg.n_head && gate.rows != cfg.n_head * cfg.head_dim())
                    || gate.cols != cfg.n_embd
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: attn_gate is {}x{}, expected {}x{} or {}x{}",
                            gate.rows,
                            gate.cols,
                            cfg.n_head,
                            cfg.n_embd,
                            cfg.n_head * cfg.head_dim(),
                            cfg.n_embd
                        ),
                    ));
                }
                Some(gate)
            };
            // Muse Spark's residual gates: `x = alpha * x + beta * branch`
            let resid = |name: &str| -> io::Result<Option<(Vec<f32>, Vec<f32>)>> {
                let a = optional_vec(&format!("{name}_alpha.weight"))?;
                let b = optional_vec(&format!("{name}_beta.weight"))?;
                match (a, b) {
                    (None, None) => Ok(None),
                    (Some(a), Some(b)) if a.len() == cfg.n_embd && b.len() == cfg.n_embd => {
                        Ok(Some((a, b)))
                    }
                    _ => Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "layer {l}: {name} needs alpha and beta of {} values",
                            cfg.n_embd
                        ),
                    )),
                }
            };
            // an AttnRes score weight: the GGUF stores norm*proj as one
            // vector, a checkpoint the two factors separately
            let attn_sw = res_score(
                "attn_res_score.weight",
                Some("self_attention_res"),
                cfg.n_embd,
            )?;
            let mlp_sw = res_score("ffn_res_score.weight", Some("mlp_res"), cfg.n_embd)?;
            if cfg.res_bs > 0 && (attn_sw.is_none() || mlp_sw.is_none()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("layer {l}: AttnRes needs attn_res_score and ffn_res_score"),
                ));
            }
            let latent = match latent_down {
                Some(down) => {
                    let width = down.rows;
                    let up = load_qmat(&g, &p("ffn_latent_up.weight"))?;
                    if (up.rows, up.cols) != (cfg.n_embd, width) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "layer {l}: ffn_latent_up is {}x{}, expected {}x{}",
                                up.rows, up.cols, cfg.n_embd, width
                            ),
                        ));
                    }
                    let norm = |n: &str| -> io::Result<Vec<f32>> {
                        let w = load_tensor_f32(&g, &p(n))?.1;
                        if w.len() != width {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("layer {l}: {n} has {} values, expected {width}", w.len()),
                            ));
                        }
                        Ok(w)
                    };
                    // Muse Spark norms before and after the experts, Kimi-K3
                    // after their sum; each is optional, so one loader
                    // covers both
                    let opt = |n: &str| -> io::Result<Option<Vec<f32>>> {
                        if g.tensor(&p(n)).is_some() {
                            norm(n).map(Some)
                        } else {
                            Ok(None)
                        }
                    };
                    Some(LatentMoe {
                        down,
                        up,
                        pre_norm: opt("ffn_pre_exp_norm.weight")?,
                        post_norm: opt("ffn_post_exp_norm.weight")?,
                        sum_norm: opt("ffn_routed_norm.weight")?,
                    })
                }
                None => None,
            };
            // GLM-5.3's mHC mixes and sparse indexer, per layer
            let hc = |site: &str| -> io::Result<Option<HcMix>> {
                if cfg.hc_mult <= 1 {
                    return Ok(None);
                }
                let f = load_mat(&g, &p(&format!("hc_{site}_fn.weight")))?;
                let base = load_tensor_f32(&g, &p(&format!("hc_{site}_base.weight")))?.1;
                let scale = load_tensor_f32(&g, &p(&format!("hc_{site}_scale.weight")))?.1;
                Ok(Some(HcMix {
                    f,
                    base,
                    scale: [scale[0], scale[1], scale[2]],
                }))
            };
            let hc_attn = hc("attn")?;
            let hc_ffn = hc("ffn")?;
            let indexer = if mla.is_none() || !cfg.glm53 {
                None
            } else {
                Some(GlmIndexer {
                    wq: load_qmat(&g, &p("indexer.attn_q_b.weight"))?,
                    wk: load_qmat(&g, &p("indexer.attn_k.weight"))?,
                    wp: load_qmat(&g, &p("indexer.proj.weight"))?,
                    gate: load_qmat(&g, &p("indexer_compressor_gate.weight"))?,
                    k_norm_w: load_tensor_f32(&g, &p("indexer.k_norm.weight"))?.1,
                    k_norm_b: load_tensor_f32(&g, &p("indexer.k_norm.bias"))?.1,
                    ape: load_tensor_f32(&g, &p("indexer_compressor_ape.weight"))?.1,
                })
            };
            layers.push(Layer {
                attn_norm: load_tensor_f32(&g, &p("attn_norm.weight"))?.1,
                wq,
                wk,
                wv,
                wo,
                q_bias: optional_vec("attn_q.bias")?,
                k_bias: optional_vec("attn_k.bias")?,
                v_bias: optional_vec("attn_v.bias")?,
                q_norm,
                k_norm,
                ffn_norm: load_tensor_f32(&g, &p("ffn_norm.weight"))?.1,
                router,
                router_bias,
                experts,
                shared,
                dense,
                rope,
                window,
                sinks,
                attn_gate,
                // llama.cpp names these after the sub-layer they follow,
                // colibri's other converters after the position in the block
                post_attn_norm: if cfg.arch == "muse-spark" {
                    Some(PostNorm::Plain)
                } else {
                    optional_vec("attn_post_norm.weight")?
                        .or(optional_vec("post_attention_norm.weight")?)
                        .map(PostNorm::Weighted)
                },
                post_ffn_norm: match optional_vec("ffn_post_norm.weight")?
                    .or(optional_vec("post_ffw_norm.weight")?)
                {
                    // Muse Spark scales the FFN output before its norm
                    Some(w) if cfg.arch == "muse-spark" => Some(PostNorm::Scaled(w)),
                    Some(w) => Some(PostNorm::Weighted(w)),
                    None => None,
                },
                shared_gate: if g.tensor(&p("ffn_gate_inp_shexp.weight")).is_some() {
                    Some(load_qmat(&g, &p("ffn_gate_inp_shexp.weight"))?)
                } else {
                    None
                },
                mla,
                shortconv,
                deltanet,
                kda,
                attn_sw,
                mlp_sw,
                head_gate,
                attn_out_norm: cfg.arch == "muse-spark",
                attn_resid: resid("attn_resid")?,
                ffn_resid: resid("ffn_resid")?,
                latent,
                attn_geom,
                rel_bank,
                rel_proj,
                k_conv,
                v_conv,
                attn_conv,
                mlp_conv,
                sink_proj,
                q_clip,
                r_clip,
                gate_proj,
                q_in_norm,
                k_in_norm,
                v_in_norm,
                attn_res_q,
                mlp_res_q,
                k_dyn,
                v_dyn,
                k_dyn_scale,
                v_dyn_scale,
                loop_ctrl,
                expert_scales,
                dense_scale,
                router_gscale,
                shared_experts,
                hc_attn,
                hc_ffn,
                indexer,
            });
        }
        // A looped model runs some layers several times, each pass with its
        // own caches: state layer `v` has the shape of weight layer
        // `weight_layer(v)`.
        let n_state = if cfg.inkling2 {
            cfg.n_state
        } else {
            layers.len()
        };
        let wl = |v: usize| cfg.weight_layer(v).min(layers.len().saturating_sub(1));
        // An MLA layer caches a shared latent plus the roped key instead of
        // per-head keys and values, so each layer is sized on its own.
        let kv: Vec<(Vec<f32>, Vec<f32>)> = (0..n_state)
            .map(|v| {
                let l = &layers[wl(v)];
                match &l.mla {
                    Some(m) => (
                        vec![0f32; cfg.n_ctx * m.kv_lora],
                        vec![0f32; cfg.n_ctx * m.qk_rope],
                    ),
                    // a convolution layer keeps a short ring per channel
                    // instead of a KV cache
                    None if l.shortconv.is_some() => (Vec::new(), Vec::new()),
                    // so does a DeltaNet or KDA layer, whose recurrent state
                    // lives in `dn_rec`
                    None if l.deltanet.is_some() || l.kda.is_some() => (Vec::new(), Vec::new()),
                    None => {
                        // a hybrid layer may keep narrower keys or values
                        // than the model-wide geometry (MiMo)
                        let (kdim, vdim) = l.attn_geom.map_or(
                            (
                                cfg.n_head_kv * cfg.head_dim(),
                                cfg.n_head_kv * cfg.head_dim(),
                            ),
                            |a| (a.n_head_kv * a.head_dim, a.n_head_kv * a.v_head_dim),
                        );
                        (vec![0f32; cfg.n_ctx * kdim], vec![0f32; cfg.n_ctx * vdim])
                    }
                }
            })
            .collect();
        let mut conv: Vec<Vec<f32>> = (0..n_state)
            .map(|v| {
                let l = &layers[wl(v)];
                match &l.shortconv {
                    Some(s) => vec![0f32; cfg.n_embd * (s.k - 1)],
                    // an Inkling layer keeps one ring per short convolution
                    None => vec![0f32; ink_conv_offsets(l, cfg.n_embd)[4]],
                }
            })
            .collect();
        // DeltaNet layers keep a [k_dim, v_dim] state per value head plus the
        // ring of their depthwise convolution; KDA layers keep a [hd, hd]
        // state per head plus three convolution rings.
        let mut dn_rec = Vec::with_capacity(n_state);
        for v in 0..n_state {
            let layer = &layers[wl(v)];
            if let Some(d) = &layer.deltanet {
                dn_rec.push(vec![0f32; cfg.dn_v_heads * cfg.dn_k_dim * cfg.dn_v_dim]);
                let conv_dim = d.qkv.rows;
                conv[v] = vec![0f32; conv_dim * (cfg.dn_conv_k - 1)];
            } else if layer.kda.is_some() {
                let width = cfg.kda_heads * cfg.kda_hd;
                dn_rec.push(vec![0f32; cfg.kda_heads * cfg.kda_hd * cfg.kda_hd]);
                conv[v] = vec![0f32; 3 * width * cfg.kda_conv_k];
            } else {
                dn_rec.push(Vec::new());
            }
        }
        // GLM-5.3's indexer keeps the normalized key and the gate logit of
        // every position, next to the latent in the KV cache.
        let index_state: Vec<(Vec<f32>, Vec<f32>)> = (0..n_state)
            .map(|v| match &layers[wl(v)].indexer {
                Some(_) => (
                    vec![0f32; cfg.n_ctx * cfg.index_hd],
                    vec![0f32; cfg.n_ctx * cfg.index_hd],
                ),
                None => (Vec::new(), Vec::new()),
            })
            .collect();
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
            token_embd,
            layers,
            output_norm: load_tensor_f32(&g, "output_norm.weight")?.1,
            // Inkling RMS-normalizes its token embeddings with a weight
            embed_norm_w: match g.tensor("embed_norm.weight") {
                Some(_) => Some(load_tensor_f32(&g, "embed_norm.weight")?.1),
                None => None,
            },
            output,
            kv,
            pos: 0,
            conv,
            dn_rec,
            index_state,
            out_sw: match g.tensor("output_res_score.weight") {
                Some(_) => Some(load_tensor_f32(&g, "output_res_score.weight")?.1),
                None => None,
            },
            out_res_q: if cfg.inkling2 {
                if g.tensor("output_res_query.weight").is_some() {
                    Some(load_tensor_f32(&g, "output_res_query.weight")?.1)
                } else if g.tensor("output_res_score.weight").is_some() {
                    Some(load_tensor_f32(&g, "output_res_score.weight")?.1)
                } else {
                    None
                }
            } else {
                None
            },
            loop_msg_q: match g.tensor("loop_msg_query.weight") {
                Some(_) => load_tensor_f32(&g, "loop_msg_query.weight")?.1,
                None => Vec::new(),
            },
            store,
            cfg,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for c in &mut self.conv {
            c.fill(0.0);
        }
        for r in &mut self.dn_rec {
            r.fill(0.0);
        }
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
        // GLM-5.3 runs its own stack: mHC residual streams around every
        // sub-layer, a KDA or sparse-MLA attention, a clamped-SwiGLU MoE and
        // no final scaling of the logits
        if self.cfg.glm53 {
            return self.forward_glm53(tokens);
        }
        // Inkling-2 runs its own stack too: block attention residuals, a
        // weight-shared layer loop with cross-pass messages and dynamic K/V
        // short convolutions
        if self.cfg.inkling2 {
            return self.forward_inkling2(tokens);
        }
        let n_embd = self.cfg.n_embd;
        let n_head = self.cfg.n_head;
        let n_head_kv = self.cfg.n_head_kv;
        let hd = self.cfg.head_dim();
        let kv_dim = n_head_kv * hd;
        let pos0 = self.pos;
        assert!(
            pos0 + batch <= self.cfg.n_ctx,
            "context overflow: {} >= {}",
            pos0 + batch,
            self.cfg.n_ctx
        );

        let mut x = vec![0f32; batch * n_embd];
        for (b, &t) in tokens.iter().enumerate() {
            let t = t as usize;
            x[b * n_embd..(b + 1) * n_embd]
                .copy_from_slice(&self.token_embd.data[t * n_embd..(t + 1) * n_embd]);
        }
        // Muse Spark RMS-normalizes the embedding, without a weight;
        // Inkling with one (embed_norm_w)
        if self.cfg.embed_norm {
            for b in 0..batch {
                let r = match &self.embed_norm_w {
                    Some(w) => rmsnorm(&x[b * n_embd..(b + 1) * n_embd], w, self.cfg.rms_eps),
                    None => rmsnorm_plain(&x[b * n_embd..(b + 1) * n_embd], self.cfg.rms_eps),
                };
                x[b * n_embd..(b + 1) * n_embd].copy_from_slice(&r);
            }
        }

        let mut h = vec![0f32; batch * n_embd];
        // q holds n_head blocks of `q_head_dim` = head_dim, or twice that when
        // each head carries an output gate next to its query. A hybrid stack
        // (MiMo) sizes its layers differently, so the buffers take the widest.
        let widest = |f: &dyn Fn(AttnGeom) -> usize, dflt: usize| {
            self.layers
                .iter()
                .filter_map(|l| l.attn_geom)
                .map(f)
                .max()
                .unwrap_or(0)
                .max(dflt)
        };
        let max_q = widest(&|g| g.n_head * g.head_dim * 2, n_embd * 2);
        let max_k = widest(&|g| g.n_head_kv * g.head_dim, kv_dim);
        let max_v = widest(&|g| g.n_head_kv * g.v_head_dim, kv_dim);
        let mut q = vec![0f32; batch * max_q];
        let mut k = vec![0f32; batch * max_k];
        let mut v = vec![0f32; batch * max_v];
        // Kimi-K3's AttnRes keeps one prefix snapshot per block boundary and
        // mixes them into each sub-layer's input instead of a plain residual
        // add. The snapshots and the live count are per forward call.
        let res_bs = self.cfg.res_bs;
        let nbmax = if res_bs > 0 {
            self.layers.len().div_ceil(res_bs)
        } else {
            0
        };
        let stride = nbmax.max(1) * n_embd;
        let mut bres = vec![0f32; batch * stride];
        let mut nb = 0usize;

        for (li, layer) in self.layers.iter().enumerate() {
            let rms_eps = self.cfg.rms_eps;
            if let Some(sw) = &layer.attn_sw {
                let snap = res_bs > 0 && li % res_bs == 0;
                if snap && nb >= nbmax {
                    break;
                }
                let mut inp = vec![0f32; batch * n_embd];
                for b in 0..batch {
                    let p = &x[b * n_embd..(b + 1) * n_embd];
                    let row = &mut inp[b * n_embd..(b + 1) * n_embd];
                    if nb > 0 {
                        let pref = &bres[b * stride..b * stride + nb * n_embd];
                        row.copy_from_slice(&res_mix(p, pref, nb, sw, rms_eps));
                    } else {
                        row.copy_from_slice(p);
                    }
                }
                if snap {
                    for b in 0..batch {
                        let off = b * stride + nb * n_embd;
                        bres[off..off + n_embd].copy_from_slice(&x[b * n_embd..(b + 1) * n_embd]);
                    }
                }
                // the boundary layer starts a fresh prefix from its own
                // attention output; the others accumulate onto the running one
                let have_prefix = !snap;
                if snap {
                    nb += 1;
                }
                for b in 0..batch {
                    let hb = rmsnorm(
                        &inp[b * n_embd..(b + 1) * n_embd],
                        &layer.attn_norm,
                        rms_eps,
                    );
                    h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
                }
                let mut att = vec![0f32; batch * n_embd];
                if let Some(kd) = &layer.kda {
                    kda_forward(
                        &self.cfg,
                        kd,
                        &mut self.dn_rec[li],
                        &mut self.conv[li],
                        &h,
                        &mut att,
                        batch,
                    );
                } else if let Some(m) = &layer.mla {
                    mla_forward(&self.cfg, &mut self.kv[li], m, &h, &mut att, batch, pos0);
                }
                for b in 0..batch {
                    let p = &mut x[b * n_embd..(b + 1) * n_embd];
                    let a = &att[b * n_embd..(b + 1) * n_embd];
                    if have_prefix {
                        for (pj, aj) in p.iter_mut().zip(a) {
                            *pj += aj;
                        }
                    } else {
                        p.copy_from_slice(a);
                    }
                }
                for b in 0..batch {
                    let p = &x[b * n_embd..(b + 1) * n_embd];
                    let pref = &bres[b * stride..b * stride + nb * n_embd];
                    let mix = match layer.mlp_sw.as_deref() {
                        Some(w) => res_mix(p, pref, nb, w, rms_eps),
                        None => p.to_vec(),
                    };
                    let hb = rmsnorm(&mix, &layer.ffn_norm, rms_eps);
                    h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
                }
                let mlp = self.ffn_body(layer, &h, batch)?;
                for (xj, mj) in x.iter_mut().zip(&mlp) {
                    *xj += mj;
                }
                continue;
            }
            // --- attention ---
            for b in 0..batch {
                let hb = rmsnorm(&x[b * n_embd..(b + 1) * n_embd], &layer.attn_norm, rms_eps);
                h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
            }
            if let Some(sc) = &layer.shortconv {
                let d = n_embd;
                let mut bcx = vec![0f32; batch * 3 * d];
                sc.in_proj.matmul(&h, &mut bcx, batch);
                let w = sc.k - 1;
                let ring = &mut self.conv[li];
                let mut y = vec![0f32; batch * d];
                for ch in 0..d {
                    let taps = &sc.taps[ch * sc.k..(ch + 1) * sc.k];
                    let rg = &mut ring[ch * w..(ch + 1) * w];
                    for b in 0..batch {
                        let r = &bcx[b * 3 * d..(b + 1) * 3 * d];
                        // the convolution mixes the gate-input product over
                        // the last k positions, the current one included
                        let bx = r[ch] * r[2 * d + ch];
                        let mut acc = taps[w] * bx;
                        for (j, &old) in rg.iter().enumerate() {
                            acc += taps[j] * old;
                        }
                        rg.copy_within(1..w, 0);
                        rg[w - 1] = bx;
                        y[b * d + ch] = r[d + ch] * acc;
                    }
                }
                let mut out = vec![0f32; batch * d];
                sc.out_proj.matmul(&y, &mut out, batch);
                post_norm(&mut out, layer.post_attn_norm.as_ref(), batch, d, &self.cfg);
                add_residual(&mut x, &out, layer.attn_resid.as_ref(), d);
                self.forward_ffn_layer(layer, &mut x, batch)?;
                continue;
            }
            if let Some(dn) = &layer.deltanet {
                let mut out = vec![0f32; batch * n_embd];
                deltanet_forward(
                    &self.cfg,
                    dn,
                    &mut self.dn_rec[li],
                    &mut self.conv[li],
                    &h,
                    &mut out,
                    batch,
                );
                post_norm(
                    &mut out,
                    layer.post_attn_norm.as_ref(),
                    batch,
                    n_embd,
                    &self.cfg,
                );
                add_residual(&mut x, &out, layer.attn_resid.as_ref(), n_embd);
                self.forward_ffn_layer(layer, &mut x, batch)?;
                continue;
            }
            if let Some(m) = &layer.mla {
                // a shared-KV layer reads another layer's latent and roped
                // key: its source is always earlier, so this forward pass has
                // already written the rows for these positions
                if let Some(src) = m.kv_source {
                    let (before, rest) = self.kv.split_at_mut(li);
                    let (dl, dr) = &mut rest[0];
                    let (sl, sr) = &before[src];
                    let lo = pos0 * m.kv_lora;
                    dl[lo..lo + batch * m.kv_lora].copy_from_slice(&sl[lo..lo + batch * m.kv_lora]);
                    if m.qk_rope > 0 {
                        let lo = pos0 * m.qk_rope;
                        dr[lo..lo + batch * m.qk_rope]
                            .copy_from_slice(&sr[lo..lo + batch * m.qk_rope]);
                    }
                }
                mla_forward(&self.cfg, &mut self.kv[li], m, &h, &mut x, batch, pos0);
                self.forward_ffn_layer(layer, &mut x, batch)?;
                continue;
            }
            // this layer's attention shape: a hybrid stack (MiMo) sizes its
            // sliding-window and full layers differently
            let (ag_nh, ag_nkv, ag_hd, ag_vd, ag_vs, ag_ss) = match layer.attn_geom {
                Some(g) => (
                    g.n_head,
                    g.n_head_kv,
                    g.head_dim,
                    g.v_head_dim,
                    g.v_scale,
                    g.score_scale,
                ),
                None => (n_head, n_head_kv, hd, self.cfg.v_head_dim(), 1.0, 0.0),
            };
            let ag_kv = ag_nkv * ag_hd;
            let ag_vdim = ag_nkv * ag_vd;
            let ag_group = ag_nh / ag_nkv;
            // Inkling normalizes q and k per head, so it scales the scores by
            // 1/head_dim instead of the usual 1/sqrt(head_dim)
            let ag_scale = if ag_ss != 0.0 {
                ag_ss
            } else {
                1.0 / (ag_hd as f32).sqrt()
            };
            let q_head_dim = if layer.attn_gate { ag_hd * 2 } else { ag_hd };
            let q_dim = ag_nh * q_head_dim;
            layer.wq.matmul(&h, &mut q[..batch * q_dim], batch);
            layer.wk.matmul(&h, &mut k[..batch * ag_kv], batch);
            layer.wv.matmul(&h, &mut v[..batch * ag_vdim], batch);
            // Inkling's short convolutions on the raw key and value
            // projections, before their per-head norm
            if layer.k_conv.is_some() || layer.v_conv.is_some() {
                let off = ink_conv_offsets(layer, n_embd);
                let ring = &mut self.conv[li];
                let (rk, rest) = ring.split_at_mut(off[1]);
                let (rv, _) = rest.split_at_mut(off[2] - off[1]);
                if let Some(taps) = &layer.k_conv {
                    sconv_rows(&mut k[..batch * ag_kv], ag_kv, taps, rk, batch);
                }
                if let Some(taps) = &layer.v_conv {
                    sconv_rows(&mut v[..batch * ag_vdim], ag_vdim, taps, rv, batch);
                }
            }
            // MiMo scales the values before they are cached
            if ag_vs != 1.0 {
                for x in v[..batch * ag_vdim].iter_mut() {
                    *x *= ag_vs;
                }
            }
            for b in 0..batch {
                if let Some(bias) = &layer.q_bias {
                    for (qi, &bi) in q[b * q_dim..(b + 1) * q_dim].iter_mut().zip(bias) {
                        *qi += bi;
                    }
                }
                if let Some(bias) = &layer.k_bias {
                    for (ki, &bi) in k[b * ag_kv..(b + 1) * ag_kv].iter_mut().zip(bias) {
                        *ki += bi;
                    }
                }
                if let Some(bias) = &layer.v_bias {
                    for (vi, &bi) in v[b * ag_vdim..(b + 1) * ag_vdim].iter_mut().zip(bias) {
                        *vi += bi;
                    }
                }
            }
            // qk-norm over each row, then rope per head at its own position
            for b in 0..batch {
                let pos = pos0 + b;
                let qb = &mut q[b * q_dim..(b + 1) * q_dim];
                let kb = &mut k[b * ag_kv..(b + 1) * ag_kv];
                if let Some(w) = &layer.q_norm {
                    if layer.attn_gate {
                        // the norm covers the query half only, head by head
                        for hh in 0..ag_nh {
                            let s = &mut qb[hh * q_head_dim..hh * q_head_dim + ag_hd];
                            qk_norm(s, w, 1, self.cfg.rms_eps);
                        }
                    } else {
                        qk_norm(qb, w, ag_nh, self.cfg.rms_eps);
                    }
                }
                if let Some(w) = &layer.k_norm {
                    qk_norm(kb, w, ag_nkv, self.cfg.rms_eps);
                }
                if let Some(rope) = &layer.rope {
                    // the gate half of a head is never rotated
                    rope.apply(qb, ag_nh, q_head_dim, pos);
                    rope.apply(kb, ag_nkv, ag_hd, pos);
                }
            }

            let (kcache, vcache) = &mut self.kv[li];
            for b in 0..batch {
                let p = pos0 + b;
                kcache[p * ag_kv..(p + 1) * ag_kv].copy_from_slice(&k[b * ag_kv..(b + 1) * ag_kv]);
                vcache[p * ag_vdim..(p + 1) * ag_vdim]
                    .copy_from_slice(&v[b * ag_vdim..(b + 1) * ag_vdim]);
            }

            let mut attn = vec![0f32; batch * ag_nh * ag_vd];
            let window = layer.window;
            let sinks = layer.sinks.as_deref();
            let attn_gate = layer.attn_gate;
            // Inkling's per-head relative-position bias: the bank is mixed by
            // the head's row of the projection of the layer input
            let rel_rr = match (&layer.rel_proj, &layer.rel_bank) {
                (Some(rp), Some(_)) if self.cfg.d_rel > 0 => {
                    let mut rr = vec![0f32; batch * rp.rows];
                    rp.matmul(&h, &mut rr, batch);
                    Some(rr)
                }
                _ => None,
            };
            let rel_ext = layer
                .rel_bank
                .as_ref()
                .map_or(0, |b| b.len() / self.cfg.d_rel.max(1));
            let (log_floor, log_alpha) = (self.cfg.log_floor, self.cfg.log_alpha);
            let d_rel = self.cfg.d_rel;
            {
                use rayon::prelude::*;
                attn.par_chunks_mut(ag_vd).enumerate().for_each(|(i, out)| {
                    let b = i / ag_nh;
                    let hh = i % ag_nh;
                    let kvh = hh / ag_group;
                    let qbase = (b * ag_nh + hh) * q_head_dim;
                    let qh = &q[qbase..qbase + ag_hd];
                    let n_pos = pos0 + b + 1;
                    // a sliding layer sees only its last `window` positions
                    let lo = window.map_or(0, |w| n_pos.saturating_sub(w));
                    let n_att = n_pos - lo;
                    let qpos = pos0 + b;
                    // the bank's bias per backward distance for this head
                    let mut rl: Vec<f32> = Vec::new();
                    if let (Some(rr), Some(bank)) = (&rel_rr, &layer.rel_bank) {
                        let nd = n_pos.min(rel_ext);
                        rl.resize(nd, 0.0);
                        let r0 = (b * ag_nh + hh) * d_rel;
                        let rv = &rr[r0..r0 + d_rel];
                        for (e, r) in rl.iter_mut().enumerate() {
                            let mut a = 0f32;
                            for (d, &rv_d) in rv.iter().enumerate() {
                                a += rv_d * bank[d * rel_ext + e];
                            }
                            *r = a;
                        }
                    }
                    // Inkling's log-length scaling, on a global layer only:
                    // double division and log, then an f32 multiply
                    let tau = if window.is_none() && log_floor > 0.0 {
                        let en = (qpos + 1) as f64 / log_floor as f64;
                        if en > 1.0 {
                            1.0 + log_alpha * (en.ln() as f32)
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    // the sink occupies one extra score slot: softmax then adds
                    // exp(sink) to the denominator without a value to weight
                    let sink = sinks.map(|s| s[hh]);
                    let mut scores = vec![0f32; n_att + usize::from(sink.is_some())];
                    for (k, s) in scores[..n_att].iter_mut().enumerate() {
                        let tt = lo + k;
                        let kt = &kcache[tt * ag_kv + kvh * ag_hd..tt * ag_kv + (kvh + 1) * ag_hd];
                        let dist = qpos - tt;
                        let bias = if dist < rl.len() { rl[dist] } else { 0.0 };
                        *s = tau * (dot(qh, kt) * ag_scale + bias);
                    }
                    if let Some(s) = sink {
                        scores[n_att] = s;
                    }
                    softmax(&mut scores);
                    out.fill(0.0);
                    for (k, &w) in scores[..n_att].iter().enumerate() {
                        let tt = lo + k;
                        let vt =
                            &vcache[tt * ag_vdim + kvh * ag_vd..tt * ag_vdim + (kvh + 1) * ag_vd];
                        for j in 0..ag_vd {
                            out[j] += w * vt[j];
                        }
                    }
                    if attn_gate {
                        for j in 0..ag_hd {
                            out[j] *= sigmoid(q[qbase + ag_hd + j]);
                        }
                    }
                });
            }
            // Muse Spark normalizes each head's context without a weight
            if layer.attn_out_norm {
                for row in attn.chunks_mut(ag_vd) {
                    let n = rmsnorm_plain(row, self.cfg.rms_eps);
                    row.copy_from_slice(&n);
                }
            }
            // LFM3 gates each head's output by a scalar read off the layer
            // input (one projection to n_head values, sigmoid, broadcast);
            // Muse Spark gates every attention channel of the output.
            if let Some(gate) = &layer.head_gate {
                let mut g = vec![0f32; batch * gate.rows];
                gate.matmul(&h, &mut g, batch);
                if gate.rows == ag_nh {
                    for i in 0..batch * ag_nh {
                        let g = sigmoid(g[i]);
                        for v in &mut attn[i * ag_vd..(i + 1) * ag_vd] {
                            *v *= g;
                        }
                    }
                } else {
                    for b in 0..batch {
                        let row = &mut attn[b * n_embd..(b + 1) * n_embd];
                        for (v, &g) in row.iter_mut().zip(&g[b * n_embd..(b + 1) * n_embd]) {
                            *v *= sigmoid(g);
                        }
                    }
                }
            }
            let mut attn_out = vec![0f32; batch * n_embd];
            layer.wo.matmul(&attn, &mut attn_out, batch);
            // Inkling's short convolution on the attention output
            if let Some(taps) = &layer.attn_conv {
                let off = ink_conv_offsets(layer, n_embd);
                sconv_rows(
                    &mut attn_out,
                    n_embd,
                    taps,
                    &mut self.conv[li][off[2]..off[3]],
                    batch,
                );
            }
            post_norm(
                &mut attn_out,
                layer.post_attn_norm.as_ref(),
                batch,
                n_embd,
                &self.cfg,
            );
            add_residual(&mut x, &attn_out, layer.attn_resid.as_ref(), n_embd);

            // --- FFN (dense or mixture of experts) ---
            if let Some(taps) = &layer.mlp_conv {
                let mut hh = vec![0f32; batch * n_embd];
                for b in 0..batch {
                    let hb = rmsnorm(
                        &x[b * n_embd..(b + 1) * n_embd],
                        &layer.ffn_norm,
                        self.cfg.rms_eps,
                    );
                    hh[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
                }
                let mut ffn_out = self.ffn_body(layer, &hh, batch)?;
                // Inkling's short convolution on the MLP output
                let off = ink_conv_offsets(layer, n_embd);
                sconv_rows(
                    &mut ffn_out,
                    n_embd,
                    taps,
                    &mut self.conv[li][off[3]..off[4]],
                    batch,
                );
                post_norm(
                    &mut ffn_out,
                    layer.post_ffn_norm.as_ref(),
                    batch,
                    n_embd,
                    &self.cfg,
                );
                add_residual(&mut x, &ffn_out, layer.ffn_resid.as_ref(), n_embd);
            } else {
                self.forward_ffn_layer(layer, &mut x, batch)?;
            }
        }

        let mut last = x[(batch - 1) * n_embd..].to_vec();
        if let Some(sw) = &self.out_sw {
            let b = batch - 1;
            let pref = &bres[b * stride..b * stride + nb * n_embd];
            last = res_mix(&last, pref, nb, sw, self.cfg.rms_eps);
        }
        let mut h = rmsnorm(&last, &self.output_norm, self.cfg.rms_eps);
        // Inkling's muP: the final width multiplier divides the hidden vector
        if self.cfg.mup != 1.0 {
            for v in &mut h {
                *v /= self.cfg.mup;
            }
        }
        let mut logits = vec![0f32; self.output.rows];
        self.output.matvec(&h, &mut logits);
        if self.cfg.logit_scale != 1.0 {
            for l in &mut logits {
                *l *= self.cfg.logit_scale;
            }
        }
        if self.cfg.logit_softcap > 0.0 {
            // Gemma-style cap: keeps the tail of the distribution finite
            let cap = self.cfg.logit_softcap;
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        self.pos += batch;
        Ok(logits)
    }

    /// GLM-5.3's stack: the embedding is replicated into `hc_mult` residual
    /// streams, every sub-layer (attention, then FFN) enters through an mHC
    /// site that collapses the streams, runs the block on the collapsed row
    /// and writes the result back into the streams, and the streams are
    /// averaged at the end before the final norm and the head.
    fn forward_glm53(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let d = cfg.n_embd;
        let hc = cfg.hc_mult.max(1);
        let hc_iters = cfg.hc_iters;
        let hc_eps = cfg.hc_eps;
        let eps = cfg.rms_eps;
        let pos0 = self.pos;
        assert!(
            pos0 + n <= cfg.n_ctx,
            "context exhausted: {} positions of {}",
            pos0 + n,
            cfg.n_ctx
        );
        let mut streams = vec![0f32; n * hc * d];
        for (b, &t) in tokens.iter().enumerate() {
            assert!(
                (t as usize) < cfg.vocab_size,
                "token outside the vocabulary"
            );
            let row = &self.token_embd.data[t as usize * d..(t as usize + 1) * d];
            for s in 0..hc {
                streams[(b * hc + s) * d..(b * hc + s + 1) * d].copy_from_slice(row);
            }
        }
        let mut next = vec![0f32; n * hc * d];
        let mut collapsed = vec![0f32; n * d];
        let mut normed = vec![0f32; n * d];
        let mut branch = vec![0f32; n * d];
        let mut post = vec![0f32; n * hc];
        let mut comb = vec![0f32; n * hc * hc];
        for (li, layer) in self.layers.iter().enumerate() {
            // two sites per layer: attention first, then the FFN
            for site in 0..2 {
                let mix = match site {
                    0 => layer.hc_attn.as_ref(),
                    _ => layer.hc_ffn.as_ref(),
                };
                for t in 0..n {
                    let (lo, hi) = (t * hc * d, (t + 1) * hc * d);
                    let (plo, phi) = (t * hc, (t + 1) * hc);
                    let (clo, chi) = (t * hc * hc, (t + 1) * hc * hc);
                    match mix {
                        Some(mx) => hc_pre(
                            &mut collapsed[t * d..(t + 1) * d],
                            &mut post[plo..phi],
                            &mut comb[clo..chi],
                            &streams[lo..hi],
                            mx,
                            hc,
                            d,
                            hc_iters,
                            eps,
                            hc_eps,
                        ),
                        // no mix (hc_mult == 1): the single stream passes
                        // through and the post site is a plain residual add
                        None => {
                            collapsed[t * d..(t + 1) * d].copy_from_slice(&streams[lo..lo + d]);
                            post[plo] = 1.0;
                            comb[clo] = 1.0;
                        }
                    }
                }
                let norm_w = match site {
                    0 => &layer.attn_norm,
                    _ => &layer.ffn_norm,
                };
                for t in 0..n {
                    let r = rmsnorm(&collapsed[t * d..(t + 1) * d], norm_w, eps);
                    normed[t * d..(t + 1) * d].copy_from_slice(&r);
                }
                branch.fill(0.0);
                if site == 0 {
                    if let Some(kd) = &layer.kda {
                        kda_forward(
                            &self.cfg,
                            kd,
                            &mut self.dn_rec[li],
                            &mut self.conv[li],
                            &normed,
                            &mut branch,
                            n,
                        );
                    } else if let Some(m) = &layer.mla {
                        glm_mla_forward(
                            &self.cfg,
                            &mut self.kv[li],
                            m,
                            layer.indexer.as_ref(),
                            &mut self.index_state[li],
                            &normed,
                            &mut branch,
                            n,
                            pos0,
                        );
                    }
                } else {
                    branch.copy_from_slice(&self.ffn_body(layer, &normed, n)?);
                }
                for t in 0..n {
                    let (lo, hi) = (t * hc * d, (t + 1) * hc * d);
                    let (plo, phi) = (t * hc, (t + 1) * hc);
                    let (clo, chi) = (t * hc * hc, (t + 1) * hc * hc);
                    hc_post(
                        &mut next[lo..hi],
                        &branch[t * d..(t + 1) * d],
                        &streams[lo..hi],
                        &post[plo..phi],
                        &comb[clo..chi],
                        hc,
                        d,
                    );
                }
                std::mem::swap(&mut streams, &mut next);
            }
        }
        // the streams close with an unweighted mean
        let mut x = vec![0f32; n * d];
        for t in 0..n {
            for j in 0..d {
                let mut sum = 0f32;
                for s in 0..hc {
                    sum += streams[(t * hc + s) * d + j];
                }
                x[t * d + j] = sum / hc as f32;
            }
        }
        let h = rmsnorm(&x[(n - 1) * d..], &self.output_norm, eps);
        let mut logits = vec![0f32; self.output.rows];
        self.output.matvec(&h, &mut logits);
        self.pos += n;
        Ok(logits)
    }

    /// Inkling-2's forward: block attention residuals around every sub-layer,
    /// a weight-shared layer loop whose later passes are steered by cross-pass
    /// messages, and K/V short convolutions that turn dynamic on global
    /// layers. Layers are indexed by weight (`li`), while the cache, the
    /// convolutions and the block states belong to the state layer
    /// `cfg.state_layer(pass, li)`.
    fn forward_inkling2(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let d = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let rows = tokens.len();
        assert!(rows > 0, "empty token batch");
        let pos0 = self.pos;
        assert!(
            pos0 + rows <= self.cfg.n_ctx,
            "context overflow: {} >= {}",
            pos0 + rows,
            self.cfg.n_ctx
        );
        let mut x = vec![0f32; rows * d];
        for (b, &t) in tokens.iter().enumerate() {
            let t = t as usize;
            x[b * d..(b + 1) * d].copy_from_slice(&self.token_embd.data[t * d..(t + 1) * d]);
        }
        // the embedding norm, only when the checkpoint carries its weight
        if let Some(w) = &self.embed_norm_w {
            for b in 0..rows {
                let r = rmsnorm(&x[b * d..(b + 1) * d], w, eps);
                x[b * d..(b + 1) * d].copy_from_slice(&r);
            }
        }

        let layers = self.layers.len();
        let passes = self.cfg.loop_passes.max(1);
        let looping = passes > 1;
        let ls = if looping { self.cfg.loop_start.min(layers) } else { layers };
        let le = if looping { self.cfg.loop_end.clamp(ls, layers) } else { layers };

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for i in 0..ls {
            self.ink2_layer(i, i, &mut x, &mut blocks, None, rows, pos0)?;
        }
        let pre = x.clone();
        let pre_b = blocks.len();
        let mut xprev = Vec::new();
        for p in 0..passes {
            let mut prevb: Vec<Vec<f32>> = Vec::new();
            if p > 0 {
                // the states the previous pass left behind, minus the one the
                // pass started from, read against that pass's output
                prevb = blocks.split_off(pre_b);
                if !prevb.is_empty() {
                    prevb.remove(0);
                }
                xprev = std::mem::replace(&mut x, pre.clone());
            }
            for i in ls..le {
                let mut msg: Option<Vec<Vec<f32>>> = None;
                if p > 0 {
                    let base = (i - ls) * 4 * d;
                    if self.loop_msg_q.len() >= base + 4 * d {
                        let qs = &self.loop_msg_q[base..base + 4 * d];
                        let mut mbuf: Vec<Vec<f32>> = vec![Vec::new(); 4];
                        ink2_attn_res(qs, 4, &prevb, prevb.len(), &xprev, d, rows, &mut mbuf);
                        msg = Some(mbuf);
                    }
                }
                let v = self.cfg.state_layer(p, i);
                self.ink2_layer(i, v, &mut x, &mut blocks, msg.as_deref(), rows, pos0)?;
            }
        }
        for i in le..layers {
            self.ink2_layer(i, i, &mut x, &mut blocks, None, rows, pos0)?;
        }
        if let Some(oq) = &self.out_res_q {
            let mut outs = vec![Vec::new()];
            ink2_attn_res(oq, 1, &blocks, blocks.len(), &x, d, rows, &mut outs);
            x = std::mem::take(&mut outs[0]);
        }

        let last = x[(rows - 1) * d..].to_vec();
        let mut h = rmsnorm(&last, &self.output_norm, eps);
        if self.cfg.mup != 1.0 {
            for v in &mut h {
                *v /= self.cfg.mup;
            }
        }
        let mut logits = vec![0f32; self.output.rows];
        self.output.matvec(&h, &mut logits);
        if self.cfg.logit_scale != 1.0 {
            for l in &mut logits {
                *l *= self.cfg.logit_scale;
            }
        }
        if self.cfg.logit_softcap > 0.0 {
            let cap = self.cfg.logit_softcap;
            for l in &mut logits {
                *l = cap * (*l / cap).tanh();
            }
        }
        self.pos += rows;
        Ok(logits)
    }

    /// One Inkling-2 layer: the block attention residual, the cross-pass
    /// message gates, attention, the block bookkeeping and the MLP, each
    /// sub-layer wrapped in its own residual mix.
    fn ink2_layer(
        &mut self,
        li: usize,
        v: usize,
        x: &mut [f32],
        blocks: &mut Vec<Vec<f32>>,
        msg: Option<&[Vec<f32>]>,
        rows: usize,
        pos0: usize,
    ) -> io::Result<()> {
        let d = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let kk = self.cfg.sconv_k;
        let n = rows * d;
        let blk = self.cfg.res_block.max(1);
        let local = self.layers[li].window.is_some();

        // the attention input: this stream mixed with the block states
        let mut iq = x.to_vec();
        let mut ik = x.to_vec();
        let mut iv = x.to_vec();
        if let Some(aq) = &self.layers[li].attn_res_q {
            let nq = aq.len() / d;
            let mut outs: Vec<Vec<f32>> = vec![Vec::new(); nq];
            ink2_attn_res(aq, nq, blocks, blocks.len(), x, d, rows, &mut outs);
            iq = std::mem::take(&mut outs[0]);
            if local {
                ik = iq.clone();
                iv = iq.clone();
            } else {
                if nq > 1 {
                    ik = std::mem::take(&mut outs[1]);
                }
                if nq > 2 {
                    iv = std::mem::take(&mut outs[2]);
                }
            }
        }
        // a later pass: each input is blended with its cross-pass message
        if let Some(msg) = msg {
            let ctrl = &self.layers[li].loop_ctrl;
            if let (Some((w, f, g)), Some(m)) = (ctrl.get(1), msg.get(1)) {
                let mut nk = vec![0f32; n];
                ink2_loop_gate(w, f, g, &ik, m, &mut nk, rows, eps);
                ik = nk;
            }
            if let (Some((w, f, g)), Some(m)) = (ctrl.get(2), msg.get(2)) {
                let mut nv = vec![0f32; n];
                ink2_loop_gate(w, f, g, &iv, m, &mut nv, rows, eps);
                iv = nv;
            }
            if let (Some((w, f, g)), Some(m)) = (ctrl.get(0), msg.get(0)) {
                let mut nq = vec![0f32; n];
                ink2_loop_gate(w, f, g, &iq, m, &mut nq, rows, eps);
                iq = nq;
            }
        }
        // the input norms: one weight on a sliding layer's first pass, the
        // q/k/v ones on a global layer or a later pass
        let mut nq = vec![0f32; n];
        let mut nk = vec![0f32; n];
        let mut nv = vec![0f32; n];
        {
            let layer = &self.layers[li];
            if local && msg.is_none() {
                for s in 0..rows {
                    let r = rmsnorm(&iq[s * d..(s + 1) * d], &layer.attn_norm, eps);
                    nq[s * d..(s + 1) * d].copy_from_slice(&r);
                }
                nk.copy_from_slice(&nq);
                nv.copy_from_slice(&nq);
            } else {
                let gq = if local {
                    &layer.attn_norm
                } else {
                    layer.q_in_norm.as_ref().unwrap_or(&layer.attn_norm)
                };
                let gk = if local {
                    &layer.attn_norm
                } else {
                    layer.k_in_norm.as_ref().unwrap_or(&layer.attn_norm)
                };
                let gv = if local {
                    &layer.attn_norm
                } else {
                    layer.v_in_norm.as_ref().unwrap_or(&layer.attn_norm)
                };
                for s in 0..rows {
                    let r = rmsnorm(&iq[s * d..(s + 1) * d], gq, eps);
                    nq[s * d..(s + 1) * d].copy_from_slice(&r);
                    let r = rmsnorm(&ik[s * d..(s + 1) * d], gk, eps);
                    nk[s * d..(s + 1) * d].copy_from_slice(&r);
                    let r = rmsnorm(&iv[s * d..(s + 1) * d], gv, eps);
                    nv[s * d..(s + 1) * d].copy_from_slice(&r);
                }
            }
        }

        let mut a = vec![0f32; n];
        self.ink2_attention(li, v, &nq, &nk, &nv, rows, pos0, &mut a)?;
        // the attention-output convolution
        if self.layers[li].attn_conv.is_some() {
            let sc = ((kk + 1) as f32).sqrt();
            let layer = &self.layers[li];
            let off = ink_conv_offsets(layer, d);
            let taps = layer.attn_conv.as_deref().unwrap();
            sconv_rows(&mut a, d, taps, &mut self.conv[v][off[2]..off[3]], rows);
            for j in a.iter_mut() {
                *j /= sc;
            }
        }
        // the first layer of a block starts a new block state; the rest add
        // their attention output onto the running stream
        let mut res = vec![0f32; n];
        if li % blk == 0 {
            blocks.push(x.to_vec());
            res.copy_from_slice(&a);
        } else {
            for j in 0..n {
                res[j] = x[j] + a[j];
            }
        }

        // the MLP input: the block mix of the residual stream, then its message
        let mut mo = res.clone();
        if let Some(mq) = &self.layers[li].mlp_res_q {
            let mut outs = vec![Vec::new()];
            ink2_attn_res(mq, 1, blocks, blocks.len(), &res, d, rows, &mut outs);
            mo = std::mem::take(&mut outs[0]);
        }
        if let Some(msg) = msg {
            if let (Some((w, f, g)), Some(m)) = (self.layers[li].loop_ctrl.get(3), msg.get(3)) {
                let mut gated = vec![0f32; n];
                ink2_loop_gate(w, f, g, &mo, m, &mut gated, rows, eps);
                mo = gated;
            }
        }
        let mut hn = vec![0f32; n];
        {
            let layer = &self.layers[li];
            for s in 0..rows {
                let r = rmsnorm(&mo[s * d..(s + 1) * d], &layer.ffn_norm, eps);
                hn[s * d..(s + 1) * d].copy_from_slice(&r);
            }
        }
        let mut mo = self.ffn_body(&self.layers[li], &hn, rows)?;
        // the MLP-output convolution, then the residual add
        if self.layers[li].mlp_conv.is_some() {
            let sc = ((kk + 1) as f32).sqrt();
            let layer = &self.layers[li];
            let off = ink_conv_offsets(layer, d);
            let taps = layer.mlp_conv.as_deref().unwrap();
            sconv_rows(&mut mo, d, taps, &mut self.conv[v][off[3]..off[4]], rows);
            for j in mo.iter_mut() {
                *j /= sc;
            }
        }
        for j in 0..n {
            x[j] = res[j] + mo[j];
        }
        Ok(())
    }

    /// Inkling-2's attention: the q, k and v projections of three inputs, the
    /// K/V short convolutions (static on a sliding layer, static plus dynamic
    /// on a global one), the L2 clips, the value norm, the sink-logit softmax
    /// over the window with the relative-position bias and the log-length
    /// scale, the sigmoid output gate and `wo`.
    #[allow(clippy::too_many_arguments)]
    fn ink2_attention(
        &mut self,
        li: usize,
        v: usize,
        xq: &[f32],
        xk: &[f32],
        xv: &[f32],
        rows: usize,
        pos0: usize,
        out: &mut [f32],
    ) -> io::Result<()> {
        let d = self.cfg.n_embd;
        let eps = self.cfg.rms_eps;
        let (qk_clip, rel_clip) = (self.cfg.qk_clip, self.cfg.rel_clip);
        let dr = self.cfg.d_rel;
        let kk = self.cfg.sconv_k;
        let (log_floor, log_alpha) = (self.cfg.log_floor, self.cfg.log_alpha);
        let (nh, nkv, hd, vhd) = match self.layers[li].attn_geom {
            Some(g) => (g.n_head, g.n_head_kv, g.head_dim, g.v_head_dim),
            None => (
                self.cfg.n_head,
                self.cfg.n_head_kv,
                self.cfg.head_dim(),
                self.cfg.v_head_dim(),
            ),
        };
        let group = (nh / nkv.max(1)).max(1);
        let qdim = nh * hd;
        let kdim = nkv * hd;
        let vdim = nkv * vhd;
        let local = self.layers[li].window.is_some();
        let ext = self
            .layers
            .get(li)
            .and_then(|l| l.rel_bank.as_ref())
            .map_or(0, |b| b.len() / dr.max(1));

        let mut q = vec![0f32; rows * qdim];
        let mut k = vec![0f32; rows * kdim];
        let mut vv = vec![0f32; rows * vdim];
        let mut rr = vec![0f32; rows * nh * dr];
        let mut sk = vec![0f32; rows * nh];
        let mut gt: Option<Vec<f32>> = None;
        {
            let layer = &self.layers[li];
            layer.wq.matmul(xq, &mut q, rows);
            layer.wk.matmul(xk, &mut k, rows);
            layer.wv.matmul(xv, &mut vv, rows);
            if let Some(rp) = &layer.rel_proj {
                rp.matmul(xq, &mut rr, rows);
            }
            if let Some(gp) = &layer.gate_proj {
                let mut g = vec![0f32; rows * qdim];
                gp.matmul(xq, &mut g, rows);
                gt = Some(g);
            }
            if let Some(sp) = &layer.sink_proj {
                sp.matmul(xq, &mut sk, rows);
            }
        }

        // the K/V short convolutions
        {
            let layer = &self.layers[li];
            let off = ink_conv_offsets(layer, d);
            let ring = &mut self.conv[v];
            let (rk, rest) = ring.split_at_mut(off[1]);
            let (rv, _) = rest.split_at_mut(off[2] - off[1]);
            if local {
                if let Some(taps) = &layer.k_conv {
                    sconv_rows(&mut k, kdim, taps, rk, rows);
                }
                if let Some(taps) = &layer.v_conv {
                    sconv_rows(&mut vv, vdim, taps, rv, rows);
                }
                let sc = ((kk + 1) as f32).sqrt();
                for j in k.iter_mut().chain(vv.iter_mut()) {
                    *j /= sc;
                }
            } else {
                let mut dk = vec![0f32; rows * kdim * kk];
                let mut dv = vec![0f32; rows * vdim * kk];
                if let Some(w) = &layer.k_dyn {
                    w.matmul(xk, &mut dk, rows);
                }
                if let Some(w) = &layer.v_dyn {
                    w.matmul(xv, &mut dv, rows);
                }
                for j in dk.iter_mut() {
                    *j *= layer.k_dyn_scale;
                }
                for j in dv.iter_mut() {
                    *j *= layer.v_dyn_scale;
                }
                if let Some(stat) = &layer.k_conv {
                    dsconv_rows(&mut k, kdim, hd, stat, &dk, rk, rows, kk);
                }
                if let Some(stat) = &layer.v_conv {
                    dsconv_rows(&mut vv, vdim, vhd, stat, &dv, rv, rows, kk);
                }
            }
        }

        // the L2 clips (with their per-head scales) and the value norm
        {
            let layer = &self.layers[li];
            let qc = if layer.q_clip.is_empty() {
                None
            } else {
                Some(&layer.q_clip[..])
            };
            let rc = if layer.r_clip.is_empty() {
                None
            } else {
                Some(&layer.r_clip[..])
            };
            for s in 0..rows {
                for h in 0..nh {
                    let qs = &mut q[s * qdim + h * hd..s * qdim + (h + 1) * hd];
                    ink2_l2clip(qs, qc.map(|c| &c[h * hd..(h + 1) * hd]), qk_clip);
                    if dr > 0 {
                        let rs = &mut rr[s * nh * dr + h * dr..(s * nh + h + 1) * dr];
                        ink2_l2clip(rs, rc.map(|c| &c[h * dr..(h + 1) * dr]), rel_clip);
                    }
                }
                for h in 0..nkv {
                    ink2_l2clip(&mut k[s * kdim + h * hd..s * kdim + (h + 1) * hd], None, qk_clip);
                    let lo = s * vdim + h * vhd;
                    let u = ink2_unorm(&vv[lo..lo + vhd], eps);
                    vv[lo..lo + vhd].copy_from_slice(&u);
                }
            }
        }
        for s in 0..rows {
            let p = pos0 + s;
            self.kv[v].0[p * kdim..(p + 1) * kdim].copy_from_slice(&k[s * kdim..(s + 1) * kdim]);
            self.kv[v].1[p * vdim..(p + 1) * vdim]
                .copy_from_slice(&vv[s * vdim..(s + 1) * vdim]);
        }

        let mut ctx = vec![0f32; rows * qdim];
        let scale = 1.0 / (hd as f32).sqrt();
        let window = self.layers[li].window;
        let bank = self.layers[li].rel_bank.as_deref();
        let kcache = &self.kv[v].0;
        let vcache = &self.kv[v].1;
        {
            use rayon::prelude::*;
            ctx.par_chunks_mut(qdim.max(1)).enumerate().for_each(|(s, cr)| {
                let qpos = pos0 + s;
                let t0 = match window {
                    Some(w) if qpos + 1 > w => qpos + 1 - w,
                    _ => 0,
                };
                let tb = pos0.max(t0);
                let n_att = qpos - t0 + 1;
                let tau = if window.is_some() || log_floor == 0.0 {
                    1.0
                } else {
                    let en = (qpos + 1) as f32 / log_floor;
                    if en > 1.0 {
                        1.0 + log_alpha * en.ln()
                    } else {
                        1.0
                    }
                };
                let mut sc = vec![0f32; n_att];
                for h in 0..nh {
                    let g = h / group;
                    let qv = &q[s * qdim + h * hd..s * qdim + (h + 1) * hd];
                    let mut rl = vec![0f32; ext];
                    if let Some(bank) = bank {
                        let rv = &rr[s * nh * dr + h * dr..(s * nh + h + 1) * dr];
                        for (e, r) in rl.iter_mut().enumerate() {
                            let mut acc = 0f32;
                            for (dd, &rvd) in rv.iter().enumerate() {
                                acc += rvd * bank[dd * ext + e];
                            }
                            *r = acc;
                        }
                    }
                    let sink = sk[s * nh + h];
                    let mut mx = sink;
                    for t in t0..=qpos {
                        let o = t * kdim + g * hd;
                        let kr = if t < tb {
                            &kcache[o..o + hd]
                        } else {
                            &k[(t - pos0) * kdim + g * hd..(t - pos0) * kdim + g * hd + hd]
                        };
                        let mut dt = 0f32;
                        for dd in 0..hd {
                            dt += qv[dd] * kr[dd];
                        }
                        let dist = qpos - t;
                        let lg = tau * (dt * scale + if dist < ext { rl[dist] } else { 0.0 });
                        sc[t - t0] = lg;
                        if lg > mx {
                            mx = lg;
                        }
                    }
                    let mut den = (sink - mx).exp();
                    for j in 0..n_att {
                        sc[j] = (sc[j] - mx).exp();
                        den += sc[j];
                    }
                    let cx = &mut cr[h * hd..(h + 1) * hd];
                    for j in 0..n_att {
                        let t = t0 + j;
                        let a = sc[j] / den;
                        let o = t * vdim + g * vhd;
                        let vr = if t < tb {
                            &vcache[o..o + vhd]
                        } else {
                            &vv[(t - pos0) * vdim + g * vhd..(t - pos0) * vdim + g * vhd + vhd]
                        };
                        for dd in 0..vhd.min(hd) {
                            cx[dd] += a * vr[dd];
                        }
                    }
                    if let Some(gate) = &gt {
                        for dd in 0..hd {
                            cx[dd] *= sigmoid(gate[s * qdim + h * hd + dd]);
                        }
                    }
                }
            });
        }
        self.layers[li].wo.matmul(&ctx, out, rows);
        Ok(())
    }

    /// The FFN half of a layer: norm, dense or routed experts, the shared
    /// expert, the optional post-norm and the residual add into `x`.
    fn forward_ffn_layer(&self, layer: &Layer, x: &mut [f32], batch: usize) -> io::Result<()> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let mut h = vec![0f32; batch * n_embd];
        for b in 0..batch {
            let hb = rmsnorm(
                &x[b * n_embd..(b + 1) * n_embd],
                &layer.ffn_norm,
                cfg.rms_eps,
            );
            h[b * n_embd..(b + 1) * n_embd].copy_from_slice(&hb);
        }
        let mut ffn_out = self.ffn_body(layer, &h, batch)?;
        post_norm(
            &mut ffn_out,
            layer.post_ffn_norm.as_ref(),
            batch,
            n_embd,
            cfg,
        );
        add_residual(x, &ffn_out, layer.ffn_resid.as_ref(), n_embd);
        Ok(())
    }

    /// Run one feed-forward block with this model's activation: GLM-5.3's
    /// clamped SwiGLU when `swiglu_limit` is set, else `activation`.
    fn ffn_act(&self, f: &Ffn, xs: &[f32], out: &mut [f32], batch: usize) -> io::Result<()> {
        if self.cfg.swiglu_limit > 0.0 {
            f.forward_batch_clamped(xs, out, batch, self.cfg.swiglu_limit)
        } else {
            f.forward_batch_act(xs, out, batch, self.activation())
        }
    }

    /// The experts' activation parameters: Inkling-2's softcapped SwiGLU,
    /// whose caps default as colibri's when the file omits them, SiTU-GLU
    /// when the file sets it (Kimi-K3), plain SwiGLU otherwise.
    fn activation(&self) -> Option<(f32, f32)> {
        if self.cfg.inkling2 {
            Some((self.cfg.gate_cap, self.cfg.up_cap))
        } else {
            self.cfg.situ
        }
    }

    /// One routed expert's FFN, with its global scales when the file has
    /// them.
    fn expert_act(
        &self,
        layer: &Layer,
        e: usize,
        xs: &[f32],
        out: &mut [f32],
        batch: usize,
    ) -> io::Result<()> {
        match &layer.expert_scales {
            Some(s) => layer.experts[e].forward_batch_scaled(
                xs,
                out,
                batch,
                self.activation(),
                (s.gate[e], s.up[e], s.down[e]),
            ),
            None => self.ffn_act(&layer.experts[e], xs, out, batch),
        }
    }

    /// The FFN itself on the already-normed input `h`: the routed experts
    /// (with the shared ones) or the dense MLP. The post-norm and the
    /// residual stay with the caller, so Kimi-K3's AttnRes can mix before
    /// adding.
    fn ffn_body(&self, layer: &Layer, h: &[f32], batch: usize) -> io::Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n_embd = cfg.n_embd;
        let mut ffn_out = vec![0f32; batch * n_embd];
        if let Some(router) = &layer.router {
            // Muse Spark runs its experts on a projected latent; the router
            // itself still reads the layer's normed input, and the experts
            // read the latent.
            let lat = match &layer.latent {
                Some(l) => {
                    let n = l.down.rows;
                    let mut buf = vec![0f32; batch * n];
                    l.down.matmul(h, &mut buf, batch);
                    if let Some(pn) = &l.pre_norm {
                        for b in 0..batch {
                            let r = rmsnorm(&buf[b * n..(b + 1) * n], pn, cfg.rms_eps);
                            buf[b * n..(b + 1) * n].copy_from_slice(&r);
                        }
                    }
                    Some(buf)
                }
                None => None,
            };
            let inp: &[f32] = lat.as_deref().unwrap_or(h);
            let width = inp.len() / batch;
            // Route every position, then run each expert once over all the
            // positions that picked it: one pass over its weights instead
            // of one per token.
            let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cfg.n_expert];
            // Inkling puts the shared experts' gate rows after the routed
            // ones in the router, and normalizes the top-k routed weights
            // together with the shared ones
            let ns = layer.shared_experts.len();
            // GLM-5.3's shared experts are not gated by the router: they run
            // unweighted beside the routed ones, whose weights are
            // renormalised over the top-k alone
            let gated_shared = ns > 0 && !cfg.glm53;
            let et = cfg.n_expert + if gated_shared { ns } else { 0 };
            let mut shared_w = vec![0f32; batch * ns];
            for b in 0..batch {
                let mut logits = vec![0f32; et];
                router.matvec(&h[b * n_embd..(b + 1) * n_embd], &mut logits);
                if cfg.router_sigmoid {
                    // sigmoid scores pick the experts, then the top-k
                    // weights are renormalised like softmax ones; Muse
                    // Spark scales the logits by its output multiplier
                    for s in &mut logits {
                        *s = sigmoid(*s * cfg.router_scale);
                    }
                } else {
                    softmax(&mut logits);
                }
                let mut order: Vec<usize> = (0..cfg.n_expert).collect();
                // the selection bias ranks the experts (sigmoid routers only,
                // as upstream), while the weights stay the plain scores
                let bias = layer.router_bias.as_ref().filter(|_| cfg.router_sigmoid);
                // ties go to the lower index, as the reference's strict `>`
                // scan does
                order.sort_unstable_by(|&a, &c| {
                    let ka = logits[a] + bias.map_or(0.0, |b| b[a]);
                    let kc = logits[c] + bias.map_or(0.0, |b| b[c]);
                    kc.total_cmp(&ka).then(a.cmp(&c))
                });
                let top = &order[..cfg.n_expert_used];
                let wsum: f32 = if gated_shared {
                    top.iter().map(|&e| logits[e]).sum::<f32>()
                        + logits[cfg.n_expert..].iter().sum::<f32>()
                } else if cfg.norm_topk {
                    top.iter().map(|&e| logits[e]).sum()
                } else {
                    1.0
                };
                // `expert_weights_scale` scales the routed contribution
                // after renormalisation (mistral-large4); Inkling's gate
                // global scale rides along with it
                // Inkling's `expert_weights_scale` is `route_scale`, applied
                // to the already normalised weights
                let wscale = if cfg.inkling {
                    layer.router_gscale / wsum
                } else {
                    cfg.routed_scale * layer.router_gscale / wsum
                };
                let rscale = if cfg.inkling { cfg.routed_scale } else { 1.0 };
                for &e in top {
                    groups[e].push((b, rscale * wscale * logits[e]));
                }
                for j in 0..ns {
                    shared_w[b * ns + j] = if gated_shared {
                        rscale * wscale * logits[cfg.n_expert + j]
                    } else {
                        1.0
                    };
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
                        let mut xs = vec![0f32; m * width];
                        for (i, &(b, _)) in g.iter().enumerate() {
                            xs[i * width..(i + 1) * width]
                                .copy_from_slice(&inp[b * width..(b + 1) * width]);
                        }
                        let mut ys = vec![0f32; m * width];
                        self.expert_act(layer, e, &xs, &mut ys, m)?;
                        // Muse Spark normalizes every expert's output
                        // before it joins the weighted sum
                        if let Some(l) = &layer.latent {
                            if let Some(pn) = &l.post_norm {
                                for r in 0..m {
                                    let y = &mut ys[r * width..(r + 1) * width];
                                    let n = rmsnorm_scaled(y, pn, cfg.post_eps);
                                    y.copy_from_slice(&n);
                                }
                            }
                        }
                        Ok(ys)
                    })
                    .collect::<io::Result<Vec<_>>>()?
            };
            let mut acc = vec![0f32; batch * width];
            for (e, g) in groups.iter().enumerate() {
                let ys = &parts[e];
                for (i, &(b, w)) in g.iter().enumerate() {
                    let out = &mut acc[b * width..(b + 1) * width];
                    for j in 0..width {
                        out[j] += w * ys[i * width + j];
                    }
                }
            }
            match &layer.latent {
                Some(l) => {
                    // Kimi-K3 normalizes the summed expert output before
                    // projecting it back up
                    if let Some(sn) = &l.sum_norm {
                        for b in 0..batch {
                            let r = rmsnorm(&acc[b * width..(b + 1) * width], sn, cfg.rms_eps);
                            acc[b * width..(b + 1) * width].copy_from_slice(&r);
                        }
                    }
                    l.up.matmul(&acc, &mut ffn_out, batch)
                }
                None => ffn_out.copy_from_slice(&acc),
            }
            // Inkling's shared experts each carry their own normalized weight
            for (j, se) in layer.shared_experts.iter().enumerate() {
                let mut e_out = vec![0f32; batch * n_embd];
                self.ffn_act(se, h, &mut e_out, batch)?;
                for b in 0..batch {
                    let w = shared_w[b * ns + j];
                    for d in 0..n_embd {
                        ffn_out[b * n_embd + d] += w * e_out[b * n_embd + d];
                    }
                }
            }
            if let Some(shared) = &layer.shared {
                let mut e_out = vec![0f32; batch * n_embd];
                self.ffn_act(shared, h, &mut e_out, batch)?;
                for b in 0..batch {
                    // a gated shared expert scales by sigmoid(gate(h));
                    // without a gate weight it contributes as is
                    let g = match &layer.shared_gate {
                        Some(gate) => {
                            let mut s = [0f32; 1];
                            gate.matvec(&h[b * n_embd..(b + 1) * n_embd], &mut s);
                            sigmoid(s[0])
                        }
                        None => 1.0,
                    };
                    for j in 0..n_embd {
                        ffn_out[b * n_embd + j] += g * e_out[b * n_embd + j];
                    }
                }
            }
        } else if let Some(dense) = &layer.dense {
            self.ffn_act(dense, h, &mut ffn_out, batch)?;
            // Inkling scales its dense MLP's output (mlp.global_scale)
            if layer.dense_scale != 1.0 {
                for v in &mut ffn_out {
                    *v *= layer.dense_scale;
                }
            }
        }
        Ok(ffn_out)
    }
}

/// The DeltaNet half of a Qwen3.5/3.6 linear layer, written into `out`.
///
/// Every position runs a depthwise short convolution, then a gated delta-rule
/// update of a per-head `[k_dim, v_dim]` state: the state decays, the key
/// reads it, the error against the value is written back, and the query reads
/// the result. Positions are sequential because the state carries across
/// them, and across calls.
fn deltanet_forward(
    cfg: &MoeConfig,
    d: &DeltaNet,
    rec: &mut [f32],
    ring: &mut [f32],
    h: &[f32],
    out: &mut [f32],
    batch: usize,
) {
    let n_embd = cfg.n_embd;
    let (kdim, vdim) = (cfg.dn_k_dim, cfg.dn_v_dim);
    let (vh, vk, convk) = (cfg.dn_v_heads, cfg.dn_k_heads, cfg.dn_conv_k);
    let key_dim_tot = vk * kdim;
    let value_dim = vh * vdim;
    let conv_dim = 2 * key_dim_tot + value_dim;
    let scale = 1.0 / (kdim as f32).sqrt();
    let eps = cfg.rms_eps;
    let w = convk - 1;
    let softplus = |z: f32| if z > 20.0 { z } else { z.exp().ln_1p() };
    let mut qkv = vec![0f32; conv_dim];
    let mut z = vec![0f32; value_dim];
    let mut bb = vec![0f32; vh];
    let mut aa = vec![0f32; vh];
    let mut cv = vec![0f32; conv_dim];
    let mut qh = vec![0f32; kdim];
    let mut kh = vec![0f32; kdim];
    let mut kvv = vec![0f32; vdim];
    let mut dl = vec![0f32; vdim];
    let mut ov = vec![0f32; vdim];
    let mut outr = vec![0f32; value_dim];
    for b in 0..batch {
        let hb = &h[b * n_embd..(b + 1) * n_embd];
        d.qkv.matvec(hb, &mut qkv);
        d.z.matvec(hb, &mut z);
        d.b.matvec(hb, &mut bb);
        d.a.matvec(hb, &mut aa);
        // causal depthwise convolution with a carried ring, then silu
        for cc in 0..conv_dim {
            let taps = &d.conv[cc * convk..(cc + 1) * convk];
            let rg = &mut ring[cc * w..(cc + 1) * w];
            let mut acc = 0f32;
            for (kk, &old) in rg.iter().enumerate() {
                acc += taps[kk] * old;
            }
            acc += taps[w] * qkv[cc];
            cv[cc] = acc / (1.0 + (-acc).exp());
            if w > 0 {
                rg.copy_within(1..w, 0);
                rg[w - 1] = qkv[cc];
            }
        }
        let q_in = &cv[..key_dim_tot];
        let k_in = &cv[key_dim_tot..2 * key_dim_tot];
        let v_in = &cv[2 * key_dim_tot..];
        for hh in 0..vh {
            // GGUF tiles the value heads: head h reads key head h % k_heads
            let vk_idx = hh % vk;
            qh.copy_from_slice(&q_in[vk_idx * kdim..(vk_idx + 1) * kdim]);
            kh.copy_from_slice(&k_in[vk_idx * kdim..(vk_idx + 1) * kdim]);
            // per-head l2 norm with eps inside the root; the query is scaled
            let mut sq = 1e-6f64;
            for &v in qh.iter() {
                sq += (v as f64) * (v as f64);
            }
            let nq = sq.sqrt();
            for v in qh.iter_mut() {
                *v = ((*v as f64) / nq * scale as f64) as f32;
            }
            let mut sk = 1e-6f64;
            for &v in kh.iter() {
                sk += (v as f64) * (v as f64);
            }
            let nk = sk.sqrt();
            for v in kh.iter_mut() {
                *v = (*v as f64 / nk) as f32;
            }
            let beta = 1.0 / (1.0 + (-bb[hh]).exp());
            // ssm_a stores A itself in a GGUF, not A_log
            let g = d.a_log[hh] * softplus(aa[hh] + d.dt_bias[hh]);
            let egh = g.exp();
            let sh = &mut rec[hh * kdim * vdim..(hh + 1) * kdim * vdim];
            for s in sh.iter_mut() {
                *s *= egh;
            }
            kvv.iter_mut().for_each(|v| *v = 0.0);
            for kk in 0..kdim {
                let kkd = kh[kk];
                let sr = &sh[kk * vdim..(kk + 1) * vdim];
                for vv in 0..vdim {
                    kvv[vv] += kkd * sr[vv];
                }
            }
            let vd = &v_in[hh * vdim..(hh + 1) * vdim];
            for vv in 0..vdim {
                dl[vv] = (vd[vv] - kvv[vv]) * beta;
            }
            for kk in 0..kdim {
                let kkd = kh[kk];
                let sr = &mut sh[kk * vdim..(kk + 1) * vdim];
                for vv in 0..vdim {
                    sr[vv] += kkd * dl[vv];
                }
            }
            ov.iter_mut().for_each(|v| *v = 0.0);
            for kk in 0..kdim {
                let qkd = qh[kk];
                let sr = &sh[kk * vdim..(kk + 1) * vdim];
                for vv in 0..vdim {
                    ov[vv] += qkd * sr[vv];
                }
            }
            // gated RMSNorm: plain weight, then the silu of the gate (z is in
            // the numerator, it is not a sigmoid)
            let mut ms = 0f64;
            for &v in ov.iter() {
                ms += (v as f64) * (v as f64);
            }
            let rr = 1.0 / (((ms / vdim as f64) as f32) + eps).sqrt();
            for vv in 0..vdim {
                let zr = z[hh * vdim + vv];
                let val = ov[vv] * rr * d.norm[vv];
                outr[hh * vdim + vv] = val * zr / (1.0 + (-zr).exp());
            }
        }
        d.out.matvec(&outr, &mut out[b * n_embd..(b + 1) * n_embd]);
    }
}

/// Inkling-2's block attention residual: each of the `nq` queries takes a
/// softmax over the `nb` block states plus the partial stream, every state
/// RMS-normalized without a weight and scored `dot(q, n) / sqrt(D)`; each
/// output is the weighted sum of the normalized states.
///
/// Every state and output is `[rows, d]`, and each row mixes its own states.
fn ink2_attn_res(
    qs: &[f32],
    nq: usize,
    blocks: &[Vec<f32>],
    nb: usize,
    partial: &[f32],
    d: usize,
    rows: usize,
    outs: &mut [Vec<f32>],
) {
    let n = nb + 1;
    let scale = 1.0 / (d as f32).sqrt();
    let mut nrm = vec![0f32; n * rows * d];
    for b in 0..n {
        let src = if b < nb { &blocks[b][..] } else { partial };
        for s in 0..rows {
            let r = ink2_unorm(&src[s * d..(s + 1) * d], 1e-6);
            nrm[(b * rows + s) * d..(b * rows + s + 1) * d].copy_from_slice(&r);
        }
    }
    for j in 0..nq {
        let o = &mut outs[j];
        o.clear();
        o.resize(rows * d, 0.0);
        for s in 0..rows {
            let q = &qs[j * d..(j + 1) * d];
            let mut w = vec![0f32; n];
            for b in 0..n {
                let st = &nrm[(b * rows + s) * d..(b * rows + s + 1) * d];
                w[b] = q.iter().zip(st).map(|(&x, &y)| x * y).sum::<f32>() * scale;
            }
            softmax(&mut w);
            for b in 0..n {
                let st = &nrm[(b * rows + s) * d..(b * rows + s + 1) * d];
                for i in 0..d {
                    o[s * d + i] += w[b] * st[i];
                }
            }
        }
    }
}

/// Inkling-2's loop message gate: `out = (1 - tanh(F z)) h + tanh(G z) m`
/// with `z = W [unorm(h); unorm(m)]`, `W` `[rank, 2D]`, `F`/`G` `[D, rank]`.
/// `h`, `msg` and `out` are `[rows, D]`.
fn ink2_loop_gate(
    w: &QMat,
    f: &QMat,
    g: &QMat,
    h: &[f32],
    msg: &[f32],
    out: &mut [f32],
    rows: usize,
    eps: f32,
) {
    let d = w.cols / 2;
    let rank = w.rows;
    let mut fz = vec![0f32; d];
    let mut gz = vec![0f32; d];
    for s in 0..rows {
        let (h, m) = (&h[s * d..(s + 1) * d], &msg[s * d..(s + 1) * d]);
        let mut hn = ink2_unorm(h, eps);
        hn.extend_from_slice(&ink2_unorm(m, eps));
        let mut z = vec![0f32; rank];
        w.matvec(&hn, &mut z);
        f.matvec(&z, &mut fz);
        g.matvec(&z, &mut gz);
        for i in 0..d {
            out[s * d + i] = (1.0 - fz[i].tanh()) * h[i] + gz[i].tanh() * m[i];
        }
    }
}

/// Kimi-K3's AttnRes mix: a softmax over the block prefixes seen so far plus
/// the current one, each scored by `dot(v, sw) / sqrt(mean(v^2) + eps)`.
///
/// `bres` holds the `nb` stored prefixes, `D` values each, and `sw` the
/// learned score weight of this sub-layer.
fn res_mix(prefix: &[f32], bres: &[f32], nb: usize, sw: &[f32], eps: f32) -> Vec<f32> {
    let d = prefix.len();
    let val = |e: usize| -> &[f32] {
        if e < nb {
            &bres[e * d..(e + 1) * d]
        } else {
            prefix
        }
    };
    let mut sc = vec![0f32; nb + 1];
    for (e, s) in sc.iter_mut().enumerate() {
        let v = val(e);
        let mut ms = 0f64;
        let mut dot = 0f64;
        for i in 0..d {
            let x = v[i] as f64;
            ms += x * x;
            dot += x * sw[i] as f64;
        }
        *s = (dot / (ms / d as f64 + eps as f64).sqrt()) as f32;
    }
    softmax(&mut sc);
    let mut out = vec![0f32; d];
    for (e, &s) in sc.iter().enumerate() {
        let v = val(e);
        for i in 0..d {
            out[i] += s * v[i];
        }
    }
    out
}

/// The KDA half of a Kimi-K3 layer: a depthwise short convolution on q, k and
/// v, then a gated delta-rule recurrence with a per-channel decay, then a
/// gated RMSNorm on each head's readout.
///
/// `rec` is the `[heads, head_dim, head_dim]` state and `ring` the
/// `[3][heads*head_dim][conv_k]` convolution windows.
fn kda_forward(
    cfg: &MoeConfig,
    d: &Kda,
    rec: &mut [f32],
    ring: &mut [f32],
    h: &[f32],
    out: &mut [f32],
    batch: usize,
) {
    let n_embd = cfg.n_embd;
    let hd = cfg.kda_hd;
    let nh = cfg.kda_heads;
    let k = cfg.kda_conv_k;
    let width = nh * hd;
    let qscale = 1.0 / (hd as f32).sqrt();
    let mut q = vec![0f32; batch * width];
    let mut kx = vec![0f32; batch * width];
    let mut v = vec![0f32; batch * width];
    let mut gp = vec![0f32; batch * width];
    d.q.matmul(h, &mut q, batch);
    d.k.matmul(h, &mut kx, batch);
    d.v.matmul(h, &mut v, batch);
    // the output gate is either one dense projection or a low-rank pair
    match &d.g_b {
        Some(g_b) => {
            let mut low = vec![0f32; batch * d.g.rows];
            d.g.matmul(h, &mut low, batch);
            g_b.matmul(&low, &mut gp, batch);
        }
        None => d.g.matmul(h, &mut gp, batch),
    }
    let mut t1 = vec![0f32; batch * hd];
    d.f_a.matmul(h, &mut t1, batch);
    let mut graw = vec![0f32; batch * width];
    d.f_b.matmul(&t1, &mut graw, batch);
    let mut braw = vec![0f32; batch * nh];
    d.beta.matmul(h, &mut braw, batch);
    let mut on = vec![0f32; batch * width];
    let mut qn = vec![0f32; hd];
    let mut kn = vec![0f32; hd];
    let mut alpha = vec![0f32; hd];
    let mut ks = vec![0f32; hd];
    let mut vt = vec![0f32; hd];
    let mut oh = vec![0f32; hd];
    for b in 0..batch {
        let base = b * width;
        // the convolution is causal and depthwise: shift each channel's
        // window, append the fresh projection, dot with the taps, then silu
        for (w, (taps, vec)) in [
            (&d.conv_q, &mut q),
            (&d.conv_k, &mut kx),
            (&d.conv_v, &mut v),
        ]
        .into_iter()
        .enumerate()
        {
            for dd in 0..width {
                let win = &mut ring[(w * width + dd) * k..(w * width + dd + 1) * k];
                win.rotate_left(1);
                win[k - 1] = vec[base + dd];
                let mut acc = 0f32;
                for j in 0..k {
                    acc += taps[dd * k + j] * win[j];
                }
                vec[base + dd] = silu(acc);
            }
        }
        for hh in 0..nh {
            let o = base + hh * hd;
            let (mut sq, mut sk) = (0f32, 0f32);
            for i in 0..hd {
                sq += q[o + i] * q[o + i];
                sk += kx[o + i] * kx[o + i];
            }
            sq = 1.0 / (sq + 1e-6).sqrt();
            sk = 1.0 / (sk + 1e-6).sqrt();
            for i in 0..hd {
                qn[i] = q[o + i] * sq * qscale;
                kn[i] = kx[o + i] * sk;
            }
            // per-channel decay: a bounded sigmoid of the state's magnitude
            for i in 0..hd {
                // dt is per channel, so it is indexed by the head's offset
                // rather than the batch-absolute one
                let z = graw[o + i] + d.dt[hh * hd + i];
                alpha[i] = (cfg.gate_lb * sigmoid(d.a[hh] * z)).exp();
            }
            let beta = sigmoid(braw[b * nh + hh]);
            let s = &mut rec[hh * hd * hd..(hh + 1) * hd * hd];
            ks.fill(0.0);
            for i in 0..hd {
                let row = &mut s[i * hd..(i + 1) * hd];
                let (al, kv) = (alpha[i], kn[i]);
                for (j, r) in row.iter_mut().enumerate() {
                    *r *= al;
                    ks[j] += kv * *r;
                }
            }
            for j in 0..hd {
                vt[j] = (v[o + j] - ks[j]) * beta;
            }
            oh.fill(0.0);
            for i in 0..hd {
                let row = &mut s[i * hd..(i + 1) * hd];
                let (kv, qq) = (kn[i], qn[i]);
                for (j, r) in row.iter_mut().enumerate() {
                    *r += kv * vt[j];
                    oh[j] += qq * *r;
                }
            }
            let mut ms = 0f64;
            for &x in oh.iter() {
                ms += (x as f64) * (x as f64);
            }
            let r = 1.0 / (((ms / hd as f64) as f32) + cfg.rms_eps).sqrt();
            for j in 0..hd {
                on[o + j] = oh[j] * r * d.norm[j] * sigmoid(gp[o + j]);
            }
        }
    }
    d.o.matmul(&on, out, batch);
    debug_assert_eq!(out.len(), batch * n_embd);
}

/// The attention half of an MLA layer, added into `x`.
///
/// The KV cache holds the compressed latent (normalised `kv_a` output of
/// width `kv_lora`) and the roped key (the `qk_rope` tail, shared by every
/// head). Attention absorbs `k_b` into the query and `v_b` into the
/// context, so each head costs `O(T * kv_lora)` instead of
/// `O(T * head_dim)`.
fn mla_forward(
    cfg: &MoeConfig,
    kv: &mut (Vec<f32>, Vec<f32>),
    m: &Mla,
    h: &[f32],
    x: &mut [f32],
    batch: usize,
    pos0: usize,
) {
    let n_embd = cfg.n_embd;
    let n_head = cfg.n_head;
    let (nope, n_rope, kv_lora, v_head) = (m.qk_nope, m.qk_rope, m.kv_lora, m.v_head);
    let scale = 1.0 / ((nope + n_rope) as f32).sqrt();
    // query: down-project (optional), norm, up-project
    let q_rank = m.q_a.as_ref().map_or(n_embd, |q| q.rows);
    let mut qr = vec![0f32; batch * q_rank];
    match &m.q_a {
        Some(q_a) => q_a.matmul(h, &mut qr, batch),
        None => qr.copy_from_slice(h),
    }
    if let Some(w) = &m.q_a_norm {
        for b in 0..batch {
            let row = rmsnorm(&qr[b * q_rank..(b + 1) * q_rank], w, cfg.rms_eps);
            qr[b * q_rank..(b + 1) * q_rank].copy_from_slice(&row);
        }
    }
    let q_dim = n_head * (nope + n_rope);
    let mut q = vec![0f32; batch * q_dim];
    m.q_b.matmul(&qr, &mut q, batch);
    for b in 0..batch {
        let pos = pos0 + b;
        let qb = &mut q[b * q_dim..(b + 1) * q_dim];
        // a NoPE layer has no rotary part at all (`m.rope` is None)
        if let Some(rope) = &m.rope {
            rope.apply_at(qb, n_head, nope + n_rope, pos, nope);
        }
        // SSMax: a per-head scale that grows with the position
        if let Some((s, bias)) = &m.ssmax {
            let lp = (pos as f32 + 1.0).ln();
            for hh in 0..n_head {
                let g = s[hh] * lp + bias[hh];
                for v in &mut qb[hh * (nope + n_rope)..(hh + 1) * (nope + n_rope)] {
                    *v *= g;
                }
            }
        }
    }

    // key/value latent, shared by all heads; a layer that reads another
    // layer's cache (`kv_source`) has already had its rows copied in
    if let (Some(kv_a), Some(kv_a_norm)) = (&m.kv_a, &m.kv_a_norm) {
        let comp_dim = kv_lora + n_rope;
        let mut comp = vec![0f32; batch * comp_dim];
        kv_a.matmul(h, &mut comp, batch);
        let (latent, roped) = kv;
        for b in 0..batch {
            let pos = pos0 + b;
            let c = &comp[b * comp_dim..(b + 1) * comp_dim];
            let l = rmsnorm(&c[..kv_lora], kv_a_norm, cfg.rms_eps);
            latent[pos * kv_lora..(pos + 1) * kv_lora].copy_from_slice(&l);
            if n_rope > 0 {
                let mut r = c[kv_lora..].to_vec();
                if let Some(rope) = &m.rope {
                    rope.apply_at(&mut r, 1, n_rope, pos, 0);
                }
                roped[pos * n_rope..(pos + 1) * n_rope].copy_from_slice(&r);
            }
        }
    }

    let (latent, roped) = &*kv;
    let mut attn = vec![0f32; batch * n_head * v_head];
    {
        use rayon::prelude::*;
        attn.par_chunks_mut(v_head)
            .enumerate()
            .for_each(|(i, out)| {
                let b = i / n_head;
                let hh = i % n_head;
                let qb = &q[(b * n_head + hh) * (nope + n_rope)..][..nope + n_rope];
                // absorb: the non-roped query projected into the latent
                let mut qabs = vec![0f32; kv_lora];
                for d in 0..nope {
                    let qd = qb[d];
                    if qd == 0.0 {
                        continue;
                    }
                    let row = &m.k_b[(hh * nope + d) * kv_lora..][..kv_lora];
                    for (a, &w) in qabs.iter_mut().zip(row) {
                        *a += qd * w;
                    }
                }
                let q_rope = &qb[nope..];
                let n_pos = pos0 + b + 1;
                let mut scores = vec![0f32; n_pos];
                for (tt, s) in scores.iter_mut().enumerate() {
                    let lt = &latent[tt * kv_lora..(tt + 1) * kv_lora];
                    let rt = &roped[tt * n_rope..(tt + 1) * n_rope];
                    *s = (dot(&qabs, lt) + dot(q_rope, rt)) * scale;
                }
                softmax(&mut scores);
                // weighted latent, then expand it with v_b
                let mut clat = vec![0f32; kv_lora];
                for (tt, &w) in scores.iter().enumerate() {
                    let lt = &latent[tt * kv_lora..(tt + 1) * kv_lora];
                    for (c, &l) in clat.iter_mut().zip(lt) {
                        *c += w * l;
                    }
                }
                for (j, o) in out.iter_mut().enumerate() {
                    let row = &m.v_b[(hh * v_head + j) * kv_lora..][..kv_lora];
                    *o = dot(row, &clat);
                }
            });
    }
    // a per-head output gate: sigmoid of a projection of the layer input,
    // applied to the expanded context before the output projection
    if let Some(g) = &m.gate {
        let mut gv = vec![0f32; batch * n_head * v_head];
        g.matmul(h, &mut gv, batch);
        for (a, &gv) in attn.iter_mut().zip(&gv) {
            *a *= sigmoid(gv);
        }
    }
    let mut attn_out = vec![0f32; batch * n_embd];
    m.o.matmul(&attn, &mut attn_out, batch);
    for i in 0..batch * n_embd {
        x[i] += attn_out[i];
    }
}

/// Layer normalization with a bias: subtract the mean, scale by the inverse
/// standard deviation and apply the weight and bias. GLM-5.3's indexer
/// normalizes its keys this way, with an epsilon of its own.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inverse = 1.0 / (variance + eps).sqrt();
    x.iter()
        .zip(w)
        .zip(b)
        .map(|((&v, &w), &b)| (v - mean) * inverse * w + b)
        .collect()
}

/// GLM-5.3's mHC sigmoid, written the way the reference does it: the sign
/// picks the form so the exponential never overflows.
fn hc_sigmoid(value: f32) -> f32 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let growth = value.exp();
        growth / (1.0 + growth)
    }
}

/// Split the mix logits of an mHC site into the pre and post stream weights
/// and the `hc x hc` combination matrix, projected onto the doubly
/// stochastic manifold by Sinkhorn normalization.
#[allow(clippy::too_many_arguments)]
fn hc_split_sinkhorn(
    pre: &mut [f32],
    post: &mut [f32],
    comb: &mut [f32],
    mixes: &[f32],
    scale: &[f32; 3],
    base: &[f32],
    hc: usize,
    iterations: usize,
    eps: f32,
) {
    for i in 0..hc {
        pre[i] = hc_sigmoid(mixes[i] * scale[0] + base[i]) + eps;
        post[i] = 2.0 * hc_sigmoid(mixes[hc + i] * scale[1] + base[hc + i]);
    }
    for row in 0..hc {
        let mut maximum = f32::NEG_INFINITY;
        for column in 0..hc {
            let index = 2 * hc + row * hc + column;
            let value = mixes[index] * scale[2] + base[index];
            comb[row * hc + column] = value;
            if value > maximum {
                maximum = value;
            }
        }
        let mut sum = 0f32;
        for column in 0..hc {
            let value = (comb[row * hc + column] - maximum).exp();
            comb[row * hc + column] = value;
            sum += value;
        }
        for column in 0..hc {
            comb[row * hc + column] = comb[row * hc + column] / sum + eps;
        }
    }
    // the reference normalizes the columns once before the iterations, and
    // each iteration then does a row pass and a column pass
    let mut sums = vec![0f32; hc];
    for (column, sum) in sums.iter_mut().enumerate() {
        *sum = (0..hc).map(|row| comb[row * hc + column]).sum();
    }
    for row in 0..hc {
        for column in 0..hc {
            comb[row * hc + column] /= sums[column] + eps;
        }
    }
    for _iteration in 1..iterations {
        for (row, sum) in sums.iter_mut().enumerate() {
            *sum = (0..hc).map(|column| comb[row * hc + column]).sum();
        }
        for row in 0..hc {
            for column in 0..hc {
                comb[row * hc + column] /= sums[row] + eps;
            }
        }
        for (column, sum) in sums.iter_mut().enumerate() {
            *sum = (0..hc).map(|row| comb[row * hc + column]).sum();
        }
        for row in 0..hc {
            for column in 0..hc {
                comb[row * hc + column] /= sums[column] + eps;
            }
        }
    }
}

/// Entering a GLM-5.3 mHC site: rescale the flattened streams by their RMS,
/// map them to `(2 + hc) * hc` mix logits, split those, and collapse the
/// streams into `output` with the pre weights. `post` and `comb` are handed
/// back for the matching [`hc_post`].
#[allow(clippy::too_many_arguments)]
fn hc_pre(
    output: &mut [f32],
    post: &mut [f32],
    comb: &mut [f32],
    input: &[f32],
    mix: &HcMix,
    hc: usize,
    dimension: usize,
    iterations: usize,
    norm_eps: f32,
    hc_eps: f32,
) {
    let flattened = hc * dimension;
    let mean_square = input.iter().map(|v| v * v).sum::<f32>();
    let inverse_rms = 1.0 / (mean_square / flattened as f32 + norm_eps).sqrt();
    let mix_count = (2 + hc) * hc;
    let mut mixes = vec![0f32; mix_count];
    for (row, m) in mixes.iter_mut().enumerate() {
        let weights = &mix.f.data[row * flattened..(row + 1) * flattened];
        *m = dot(weights, input) * inverse_rms;
    }
    let mut pre = vec![0f32; hc];
    hc_split_sinkhorn(
        &mut pre, post, comb, &mixes, &mix.scale, &mix.base, hc, iterations, hc_eps,
    );
    for (column, o) in output.iter_mut().enumerate() {
        let mut sum = 0f32;
        for (copy, &p) in pre.iter().enumerate() {
            sum += p * input[copy * dimension + column];
        }
        *o = sum;
    }
}

/// Leaving a GLM-5.3 mHC site: mix the residual streams through `comb` and
/// add the block's output where `post` says it goes.
fn hc_post(
    output: &mut [f32],
    branch: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    hc: usize,
    dimension: usize,
) {
    for destination in 0..hc {
        for column in 0..dimension {
            let mut value = 0f32;
            for source in 0..hc {
                value += comb[source * hc + destination] * residual[source * dimension + column];
            }
            value += post[destination] * branch[column];
            output[destination * dimension + column] = value;
        }
    }
}

/// Width of one GLM-5.3 indexer row: `topk` expanded positions, plus the
/// `pool - 1` tail slots when the tail pool is enabled.
fn glm_index_width(topk: usize, pool: usize, with_tail: bool) -> usize {
    if with_tail {
        topk + pool - 1
    } else {
        topk
    }
}

/// GLM-5.3's sparse indexer: pool the cached keys `pool` at a time with a
/// softmax over per-position logits, score every complete pool against each
/// query head (a ReLU on the dot, scaled by `dim^-0.5` and the head weight),
/// and keep the best `topk / pool` pools per query, expanded back to
/// positions. A tail pool of the positions that do not fill a whole pool is
/// appended when `with_tail` is set. Unselected slots stay -1.
///
/// `queries` holds rows `q_from..q_to` (indexed from `q_from`), while `keys`,
/// `gates` and `head_w` cover the whole `sequence` seen so far.
#[allow(clippy::too_many_arguments)]
fn glm_index_select(
    out: &mut [i32],
    queries: &[f32],
    keys: &[f32],
    gates: &[f32],
    head_w: &[f32],
    ape: &[f32],
    sequence: usize,
    q_from: usize,
    q_to: usize,
    heads: usize,
    dim: usize,
    pool: usize,
    topk: usize,
    with_tail: bool,
) {
    let width = glm_index_width(topk, pool, with_tail);
    let pools = sequence.div_ceil(pool);
    let wanted = topk / pool;
    let mut pooled = vec![0f32; pools * dim];
    let mut scores = vec![0f32; pools];
    let mut complete = vec![false; pools];
    let mut taken = vec![false; pools];
    for p in 0..pools {
        let start = p * pool;
        complete[p] = start + pool <= sequence;
        if !complete[p] {
            continue;
        }
        for d in 0..dim {
            let mut maximum = f32::NEG_INFINITY;
            for j in 0..pool {
                let logit = gates[(start + j) * dim + d] + ape[j * dim + d];
                if logit > maximum {
                    maximum = logit;
                }
            }
            let mut total = 0f32;
            for j in 0..pool {
                total += (gates[(start + j) * dim + d] + ape[j * dim + d] - maximum).exp();
            }
            let mut mixed = 0f32;
            for j in 0..pool {
                let weight =
                    (gates[(start + j) * dim + d] + ape[j * dim + d] - maximum).exp() / total;
                mixed += weight * keys[(start + j) * dim + d];
            }
            pooled[p * dim + d] = mixed;
        }
    }
    let scale = 1.0 / (dim as f32).sqrt();
    for q in q_from..q_to {
        let row = &mut out[(q - q_from) * width..(q - q_from + 1) * width];
        row.fill(-1);
        for p in 0..pools {
            // a pool is visible only once it is complete and entirely
            // behind the query
            if !complete[p] || (p + 1) * pool - 1 > q {
                scores[p] = f32::NEG_INFINITY;
                continue;
            }
            let mut score = 0f32;
            for h in 0..heads {
                let query = &queries[((q - q_from) * heads + h) * dim..][..dim];
                let dot = dot(query, &pooled[p * dim..(p + 1) * dim]);
                if dot > 0.0 {
                    score += head_w[(q - q_from) * heads + h] * dot * scale;
                }
            }
            scores[p] = score;
        }
        for rank in 0..wanted {
            let mut best = usize::MAX;
            for p in 0..pools {
                if taken[p] || scores[p] == f32::NEG_INFINITY {
                    continue;
                }
                if best == usize::MAX || scores[p] > scores[best] {
                    best = p;
                }
            }
            if best == usize::MAX {
                break;
            }
            taken[best] = true;
            for j in 0..pool {
                row[rank * pool + j] = (best * pool + j) as i32;
            }
        }
        taken.fill(false);
        if with_tail {
            // every position before the query is valid, so the tail is what
            // the last incomplete pool holds
            let visible = q + 1;
            let tail = visible % pool;
            let tail_start = visible - tail;
            for j in 0..tail.min(pool - 1) {
                row[topk + j] = (tail_start + j) as i32;
            }
        }
    }
}

/// GLM-5.3's full-attention layer: MLA over the latent cache, restricted to
/// the positions the sparse indexer selected, with no rotary part, no
/// softmax sink and no output gate. `out` is overwritten.
#[allow(clippy::too_many_arguments)]
fn glm_mla_forward(
    cfg: &MoeConfig,
    kv: &mut (Vec<f32>, Vec<f32>),
    m: &Mla,
    indexer: Option<&GlmIndexer>,
    index_state: &mut (Vec<f32>, Vec<f32>),
    h: &[f32],
    out: &mut [f32],
    batch: usize,
    pos0: usize,
) {
    let n_embd = cfg.n_embd;
    let n_head = cfg.n_head;
    let (nope, kv_lora, v_head) = (m.qk_nope, m.kv_lora, m.v_head);
    let seen = pos0 + batch;
    // query: down-project (optional), norm, up-project
    let q_rank = m.q_a.as_ref().map_or(n_embd, |q| q.rows);
    let mut qr = vec![0f32; batch * q_rank];
    match &m.q_a {
        Some(q_a) => q_a.matmul(h, &mut qr, batch),
        None => qr.copy_from_slice(h),
    }
    if let Some(w) = &m.q_a_norm {
        for b in 0..batch {
            let row = rmsnorm(&qr[b * q_rank..(b + 1) * q_rank], w, cfg.rms_eps);
            qr[b * q_rank..(b + 1) * q_rank].copy_from_slice(&row);
        }
    }
    let mut queries = vec![0f32; batch * n_head * nope];
    m.q_b.matmul(&qr, &mut queries, batch);
    // key/value latent; a NoPE layer has no roped half at all
    if let (Some(kv_a), Some(kv_a_norm)) = (&m.kv_a, &m.kv_a_norm) {
        let mut comp = vec![0f32; batch * kv_lora];
        kv_a.matmul(h, &mut comp, batch);
        let latent = &mut kv.0;
        for b in 0..batch {
            let pos = pos0 + b;
            let l = rmsnorm(
                &comp[b * kv_lora..(b + 1) * kv_lora],
                kv_a_norm,
                cfg.rms_eps,
            );
            latent[pos * kv_lora..(pos + 1) * kv_lora].copy_from_slice(&l);
        }
    }
    let latent = &kv.0;
    // absorb k_b into the query: one latent-wide vector per token and head
    let mut absorbed = vec![0f32; batch * n_head * kv_lora];
    for b in 0..batch {
        for hh in 0..n_head {
            let qb = &queries[(b * n_head + hh) * nope..][..nope];
            let ab = &mut absorbed[(b * n_head + hh) * kv_lora..][..kv_lora];
            for (d, &qd) in qb.iter().enumerate() {
                if qd == 0.0 {
                    continue;
                }
                let row = &m.k_b[(hh * nope + d) * kv_lora..][..kv_lora];
                for (a, &w) in ab.iter_mut().zip(row) {
                    *a += qd * w;
                }
            }
        }
    }
    // the indexer's queries come from the normalized q_a, its keys from the
    // hidden with a layer norm (bias included), its gate logits and per-head
    // weights from the hidden as well
    let mut width = seen;
    let mut selected = vec![0i32; batch * width];
    if let Some(idx) = indexer {
        let (ih, id) = (cfg.index_nh, cfg.index_hd);
        let pool = cfg.index_kpool.max(1);
        width = glm_index_width(cfg.index_topk, pool, cfg.index_kpool_tail);
        selected = vec![0i32; batch * width];
        let (ikeys, igates) = index_state;
        let mut iq = vec![0f32; batch * ih * id];
        idx.wq.matmul(&qr, &mut iq, batch);
        idx.wk.matmul(h, &mut ikeys[pos0 * id..seen * id], batch);
        for b in 0..batch {
            let pos = pos0 + b;
            let k = layer_norm(
                &ikeys[pos * id..(pos + 1) * id],
                &idx.k_norm_w,
                &idx.k_norm_b,
                1e-5,
            );
            ikeys[pos * id..(pos + 1) * id].copy_from_slice(&k);
        }
        idx.gate.matmul(h, &mut igates[pos0 * id..seen * id], batch);
        let mut head_w = vec![0f32; batch * ih];
        idx.wp.matmul(h, &mut head_w, batch);
        let head_scale = 1.0 / (ih as f32).sqrt();
        for w in &mut head_w {
            *w *= head_scale;
        }
        glm_index_select(
            &mut selected,
            &iq,
            ikeys,
            igates,
            &head_w,
            &idx.ape,
            seen,
            pos0,
            seen,
            ih,
            id,
            pool,
            cfg.index_topk,
            cfg.index_kpool_tail,
        );
    } else {
        // no indexer: every position up to the query itself is visible
        width = seen;
        selected = vec![0i32; batch * width];
        for b in 0..batch {
            for i in 0..=pos0 + b {
                selected[b * width + i] = i as i32;
            }
        }
    }
    // attention in the latent space, over the selected positions only
    let mut pooled = vec![0f32; batch * n_head * kv_lora];
    let mut attended = vec![false; batch * n_head];
    let mut score = vec![0f32; width];
    let scale = 1.0 / (nope as f32).sqrt();
    for b in 0..batch {
        let chosen = &selected[b * width..(b + 1) * width];
        for hh in 0..n_head {
            let q = &absorbed[(b * n_head + hh) * kv_lora..][..kv_lora];
            let pool = &mut pooled[(b * n_head + hh) * kv_lora..][..kv_lora];
            let mut top = f32::NEG_INFINITY;
            let mut used = 0;
            for &at in chosen {
                if at < 0 || at as usize >= seen {
                    continue;
                }
                let c_j = &latent[at as usize * kv_lora..][..kv_lora];
                score[used] = dot(q, c_j) * scale;
                if score[used] > top {
                    top = score[used];
                }
                used += 1;
            }
            attended[b * n_head + hh] = used > 0;
            if used == 0 {
                continue;
            }
            // the reference accumulates the softmax denominator in double
            let mut total = 0f64;
            for s in &mut score[..used] {
                *s = (*s - top).exp();
                total += *s as f64;
            }
            let mut slot = 0;
            for &at in chosen {
                if at < 0 || at as usize >= seen {
                    continue;
                }
                let weight = (score[slot] as f64 / total) as f32;
                slot += 1;
                let c_j = &latent[at as usize * kv_lora..][..kv_lora];
                for (p, &c) in pool.iter_mut().zip(c_j) {
                    *p += weight * c;
                }
            }
        }
    }
    let mut context = vec![0f32; batch * n_head * v_head];
    for b in 0..batch {
        for hh in 0..n_head {
            if !attended[b * n_head + hh] {
                continue;
            }
            let p = &pooled[(b * n_head + hh) * kv_lora..][..kv_lora];
            let c = &mut context[(b * n_head + hh) * v_head..][..v_head];
            for (j, o) in c.iter_mut().enumerate() {
                let row = &m.v_b[(hh * v_head + j) * kv_lora..][..kv_lora];
                *o = dot(row, p);
            }
        }
    }
    m.o.matmul(&context, out, batch);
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
            v_head_dim: 0,
            n_expert,
            n_expert_used: n_used,
            n_ff_exp: n_ff,
            n_ff_shared: n_ff,
            vocab_size: vocab,
            n_ctx: ctx,
            rms_eps: 1e-5,
            post_eps: 1e-5,
            rope_theta: 10_000.0,
            norm_topk: false,
            router_sigmoid: false,
            router_scale: 1.0,
            logit_scale: 1.0,
            logit_softcap: 0.0,
            routed_scale: 1.0,
            embed_norm: false,
            dn_k_heads: 0,
            dn_v_heads: 0,
            dn_k_dim: 0,
            dn_v_dim: 0,
            dn_conv_k: 0,
            full_attention_interval: 0,
            kda_heads: 0,
            kda_hd: 0,
            kda_conv_k: 0,
            gate_lb: -5.0,
            res_bs: 0,
            situ: None,
            d_rel: 0,
            rel_extent: 0,
            log_floor: 0.0,
            log_alpha: 0.0,
            sconv_k: 0,
            mup: 1.0,
            n_shared: 0,
            inkling: false,
            inkling2: false,
            loop_passes: 1,
            loop_start: 0,
            loop_end: 0,
            loop_rank: 0,
            n_state: n_layer,
            app_order: false,
            qk_clip: 0.0,
            rel_clip: 0.0,
            res_block: 1,
            gate_cap: 4.0,
            up_cap: 25.0,
            hc_mult: 1,
            hc_iters: 0,
            hc_eps: 1e-6,
            swiglu_limit: 0.0,
            index_topk: 0,
            index_nh: 0,
            index_hd: 0,
            index_kpool: 0,
            index_kpool_tail: false,
            glm53: false,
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
                        attn_geom: None,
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
                        router_bias: None,
                        dense: None,
                        experts: (0..n_expert)
                            .map(|_| Ffn {
                                gate: Weights::Resident(f32_mat(s, n_ff, n_embd, 0.2)),
                                up: Weights::Resident(f32_mat(s, n_ff, n_embd, 0.2)),
                                down: Weights::Resident(f32_mat(s, n_embd, n_ff, 0.2)),
                            })
                            .collect(),
                        shared: None,
                        rope: Some(Rope::new(
                            n_embd / n_head,
                            cfg.rope_theta,
                            RopeLayout::HalfSplit,
                        )),
                        window: None,
                        sinks: None,
                        attn_gate: false,
                        post_attn_norm: None,
                        post_ffn_norm: None,
                        shared_gate: None,
                        mla: None,
                        shortconv: None,
                        head_gate: None,
                        attn_out_norm: false,
                        attn_resid: None,
                        ffn_resid: None,
                        latent: None,
                        deltanet: None,
                        kda: None,
                        attn_sw: None,
                        mlp_sw: None,
                        rel_bank: None,
                        rel_proj: None,
                        k_conv: None,
                        v_conv: None,
                        attn_conv: None,
                        mlp_conv: None,
                        sink_proj: None,
                        q_clip: Vec::new(),
                        r_clip: Vec::new(),
                        gate_proj: None,
                        q_in_norm: None,
                        k_in_norm: None,
                        v_in_norm: None,
                        attn_res_q: None,
                        mlp_res_q: None,
                        k_dyn: None,
                        v_dyn: None,
                        k_dyn_scale: 1.0,
                        v_dyn_scale: 1.0,
                        loop_ctrl: Vec::new(),
                        expert_scales: None,
                        dense_scale: 1.0,
                        router_gscale: 1.0,
                        shared_experts: Vec::new(),
                        hc_attn: None,
                        hc_ffn: None,
                        indexer: None,
                    })
                    .collect(),
                output_norm: vec_of(s, n_embd, 0.2).iter().map(|x| 1.0 + x).collect(),
                output: f32_mat(s, vocab, n_embd, 0.3),
                kv: (0..n_layer)
                    .map(|_| (vec![0.0; ctx * n_embd], vec![0.0; ctx * n_embd]))
                    .collect(),
                conv: (0..n_layer).map(|_| Vec::new()).collect(),
                dn_rec: (0..n_layer).map(|_| Vec::new()).collect(),
                index_state: (0..n_layer).map(|_| (Vec::new(), Vec::new())).collect(),
                out_sw: None,
                out_res_q: None,
                loop_msg_q: Vec::new(),
                embed_norm_w: None,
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
            rope.apply(&mut x, 1, 4, 0);
            assert_eq!(x, orig, "{layout:?}");
            // a rotation preserves the norm of each pair
            let mut y = orig;
            rope.apply(&mut y, 1, 4, 7);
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
        Rope::new(4, theta, RopeLayout::HalfSplit).apply(&mut half, 1, 4, 3);
        Rope::new(4, theta, RopeLayout::Interleaved).apply(&mut inter, 1, 4, 3);
        assert_ne!(half, inter);
        // every head is rotated around its own dimensions
        let rope = Rope::new(4, theta, RopeLayout::Interleaved);
        let mut two_heads = [orig[0], orig[1], orig[2], orig[3], 0.0, 0.0, 0.0, 0.0];
        rope.apply(&mut two_heads, 2, 4, 5);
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
                MetaValue::Bool(v) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(*v as u8);
                }
                MetaValue::Array(a) => {
                    // the element type is carried once, before the elements
                    let elem_ty = match a.first() {
                        Some(MetaValue::String(_)) => 8u32,
                        Some(MetaValue::U32(_)) => 4,
                        Some(MetaValue::Bool(_)) => 7,
                        other => panic!("unsupported array element {other:?}"),
                    };
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&elem_ty.to_le_bytes());
                    buf.extend_from_slice(&(a.len() as u64).to_le_bytes());
                    for e in a {
                        match e {
                            MetaValue::String(s) => push_str(&mut buf, s),
                            MetaValue::U32(v) => buf.extend_from_slice(&v.to_le_bytes()),
                            MetaValue::Bool(v) => buf.push(*v as u8),
                            other => panic!("unsupported array element {other:?}"),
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

    /// Seeded xorshift, so every fixture weight is reproducible.
    struct Lcg(u32);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / 16_777_216.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| (self.next() - 0.5) * scale).collect()
        }

        fn unit(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| 1.0 + self.next() * 0.5).collect()
        }
    }

    /// ggml's "normal" rope over the first `dim` elements of a head.
    fn rope_normal_dim(x: &mut [f32], pos: usize, theta: f32, dim: usize) {
        for i in 0..dim / 2 {
            let inv = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
            let (s, c) = (inv * pos as f32).sin_cos();
            let (a, b) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = a * c - b * s;
            x[2 * i + 1] = b * c + a * s;
        }
    }

    /// One layer of the Flint fixture.
    struct FlintLayer {
        window: Option<usize>,
        rope_dim: usize,
        theta: f32,
        attn_norm: Vec<f32>,
        /// [2*head_dim, n_embd]: query and output gate per head
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        sinks: Vec<f32>,
        ffn_norm: Vec<f32>,
        dense: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        router: Option<Vec<f32>>,
        experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        shared: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        shared_gate: Option<Vec<f32>>,
        post_attn: Option<Vec<f32>>,
        post_ffn: Option<Vec<f32>>,
    }

    /// A tiny Flint-style model: a leading dense layer that slides with a
    /// partial rope and a shorter theta, a full-attention MoE layer with a
    /// gated shared expert and sandwich norms, gated attention on both,
    /// attention sinks, sigmoid routing, and logit scale plus softcap.
    struct FlintFixture {
        n_embd: usize,
        n_head: usize,
        hd: usize,
        n_expert: usize,
        n_used: usize,
        n_ff_exp: usize,
        n_ff_shared: usize,
        vocab: usize,
        window: usize,
        eps: f32,
        logit_scale: f32,
        softcap: f32,
        router_bias: Vec<f32>,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<FlintLayer>,
    }

    impl FlintFixture {
        fn new() -> Self {
            let (n_embd, n_head, hd) = (8usize, 2usize, 4usize);
            let (n_expert, n_used) = (3usize, 2usize);
            let (n_ff_exp, n_ff_shared, vocab, window) = (6usize, 8usize, 6usize, 2usize);
            let mut r = Lcg(0x0bad_c0de);
            let mut layers = Vec::new();
            for l in 0..2 {
                let moe = l == 1;
                layers.push(FlintLayer {
                    window: (l == 0).then_some(window),
                    rope_dim: if l == 0 { 2 } else { hd },
                    theta: if l == 0 { 1_000.0 } else { 10_000.0 },
                    attn_norm: r.unit(n_embd),
                    wq: r.vec(2 * n_embd * n_embd, 0.4),
                    wk: r.vec(n_embd * n_embd, 0.4),
                    wv: r.vec(n_embd * n_embd, 0.4),
                    wo: r.vec(n_embd * n_embd, 0.4),
                    q_norm: r.unit(hd),
                    k_norm: r.unit(hd),
                    sinks: r.vec(n_head, 0.4),
                    ffn_norm: r.unit(n_embd),
                    dense: (!moe).then(|| {
                        (
                            r.vec(n_ff_shared * n_embd, 0.4),
                            r.vec(n_ff_shared * n_embd, 0.4),
                            r.vec(n_embd * n_ff_shared, 0.4),
                        )
                    }),
                    router: moe.then(|| r.vec(n_expert * n_embd, 0.5)),
                    experts: if moe {
                        (0..n_expert)
                            .map(|_| {
                                (
                                    r.vec(n_ff_exp * n_embd, 0.4),
                                    r.vec(n_ff_exp * n_embd, 0.4),
                                    r.vec(n_embd * n_ff_exp, 0.4),
                                )
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                    shared: moe.then(|| {
                        (
                            r.vec(n_ff_shared * n_embd, 0.4),
                            r.vec(n_ff_shared * n_embd, 0.4),
                            r.vec(n_embd * n_ff_shared, 0.4),
                        )
                    }),
                    shared_gate: moe.then(|| r.vec(n_embd, 0.4)),
                    post_attn: moe.then(|| r.unit(n_embd)),
                    post_ffn: moe.then(|| r.unit(n_embd)),
                });
            }
            Self {
                n_embd,
                n_head,
                hd,
                n_expert,
                n_used,
                n_ff_exp,
                n_ff_shared,
                vocab,
                window,
                eps: 1e-5,
                logit_scale: 1.25,
                softcap: 5.0,
                router_bias: vec![0.0; n_expert],
                embd: r.vec(vocab * n_embd, 0.4),
                out_norm: r.unit(n_embd),
                layers,
            }
        }

        /// Naive single-token-at-a-time causal forward written from the maths,
        /// not from `forward_tokens`.
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, n_head, hd, n_expert, n_used) = (
                self.n_embd,
                self.n_head,
                self.hd,
                self.n_expert,
                self.n_used,
            );
            let (ff_exp, ff_shared, eps) = (self.n_ff_exp, self.n_ff_shared, self.eps);
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| self.embd[t as usize * e..(t as usize + 1) * e].to_vec())
                .collect();
            for layer in &self.layers {
                let mut keys: Vec<Vec<f32>> = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                for (pos, cur) in x.iter_mut().enumerate() {
                    // --- gated attention ---
                    let h = rmsnorm(cur, &layer.attn_norm, eps);
                    let qg = matvec(&layer.wq, &h, n_head * hd * 2);
                    let mut k = matvec(&layer.wk, &h, n_head * hd);
                    let v = matvec(&layer.wv, &h, n_head * hd);
                    let mut q = vec![0f32; n_head * hd];
                    let mut gate = vec![0f32; n_head * hd];
                    for hh in 0..n_head {
                        let s = hh * hd;
                        let qh =
                            head_rmsnorm(&qg[hh * 2 * hd..hh * 2 * hd + hd], &layer.q_norm, eps);
                        q[s..s + hd].copy_from_slice(&qh);
                        gate[s..s + hd].copy_from_slice(&qg[hh * 2 * hd + hd..(hh + 1) * 2 * hd]);
                        let kn = head_rmsnorm(&k[s..s + hd], &layer.k_norm, eps);
                        k[s..s + hd].copy_from_slice(&kn);
                    }
                    for hh in 0..n_head {
                        let s = hh * hd;
                        rope_normal_dim(&mut q[s..s + hd], pos, layer.theta, layer.rope_dim);
                        rope_normal_dim(&mut k[s..s + hd], pos, layer.theta, layer.rope_dim);
                    }
                    keys.push(k);
                    vals.push(v);
                    let lo = match layer.window {
                        Some(w) => (pos + 1).saturating_sub(w),
                        None => 0,
                    };
                    let mut attn = vec![0f32; n_head * hd];
                    for hh in 0..n_head {
                        let qh = &q[hh * hd..(hh + 1) * hd];
                        let mut scores: Vec<f32> = (lo..=pos)
                            .map(|t| dot(qh, &keys[t][hh * hd..(hh + 1) * hd]) / (hd as f32).sqrt())
                            .collect();
                        // the sink only enters the softmax denominator
                        scores.push(layer.sinks[hh]);
                        softmax(&mut scores);
                        for (i, t) in (lo..=pos).enumerate() {
                            for j in 0..hd {
                                attn[hh * hd + j] += scores[i] * vals[t][hh * hd + j];
                            }
                        }
                    }
                    for (a, g) in attn.iter_mut().zip(&gate) {
                        *a *= sigmoid(*g);
                    }
                    let o = matvec(&layer.wo, &attn, e);
                    let o = match &layer.post_attn {
                        Some(w) => rmsnorm(&o, w, eps),
                        None => o,
                    };
                    for (xi, oi) in cur.iter_mut().zip(&o) {
                        *xi += oi;
                    }

                    // --- dense or mixture-of-experts FFN ---
                    let h2 = rmsnorm(cur, &layer.ffn_norm, eps);
                    let mut ff = match &layer.dense {
                        Some((wg, wu, wd)) => {
                            let g = matvec(wg, &h2, ff_shared);
                            let u = matvec(wu, &h2, ff_shared);
                            let gu: Vec<f32> =
                                g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                            matvec(wd, &gu, e)
                        }
                        None => {
                            let scores: Vec<f32> =
                                matvec(layer.router.as_ref().unwrap(), &h2, n_expert)
                                    .iter()
                                    .map(|&s| sigmoid(s))
                                    .collect();
                            let mut order: Vec<usize> = (0..n_expert).collect();
                            // the bias only ranks, the weights stay the scores
                            let rank = |i: usize| scores[i] + self.router_bias[i];
                            order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
                            let top = &order[..n_used];
                            let wsum: f32 = top.iter().map(|&i| scores[i]).sum();
                            let mut moe = vec![0f32; e];
                            for &i in top {
                                let (wg, wu, wd) = &layer.experts[i];
                                let g = matvec(wg, &h2, ff_exp);
                                let u = matvec(wu, &h2, ff_exp);
                                let gu: Vec<f32> =
                                    g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                                let d = matvec(wd, &gu, e);
                                for (m, d) in moe.iter_mut().zip(d) {
                                    *m += scores[i] / wsum * d;
                                }
                            }
                            if let Some((wg, wu, wd)) = &layer.shared {
                                let g = matvec(wg, &h2, ff_shared);
                                let u = matvec(wu, &h2, ff_shared);
                                let gu: Vec<f32> =
                                    g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                                let d = matvec(wd, &gu, e);
                                let sw = match &layer.shared_gate {
                                    Some(w) => sigmoid(matvec(w, &h2, 1)[0]),
                                    None => 1.0,
                                };
                                for (m, d) in moe.iter_mut().zip(d) {
                                    *m += sw * d;
                                }
                            }
                            moe
                        }
                    };
                    if let Some(w) = &layer.post_ffn {
                        ff = rmsnorm(&ff, w, eps);
                    }
                    for (xi, f) in cur.iter_mut().zip(&ff) {
                        *xi += f;
                    }
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, eps);
            let mut logits = matvec(&self.embd, &h, self.vocab);
            for l in &mut logits {
                *l *= self.logit_scale;
                if self.softcap > 0.0 {
                    *l = self.softcap * (*l / self.softcap).tanh();
                }
            }
            logits
        }

        fn write_gguf(&self, path: &std::path::Path) {
            use MetaValue::*;
            let e = self.n_embd;
            let hd = self.hd;
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", String("flint".into())),
                ("flint.embedding_length", U32(e as u32)),
                ("flint.block_count", U32(self.layers.len() as u32)),
                ("flint.attention.head_count", U32(self.n_head as u32)),
                ("flint.attention.head_count_kv", U32(self.n_head as u32)),
                ("flint.attention.key_length", U32(hd as u32)),
                ("flint.feed_forward_length", U32(self.n_ff_shared as u32)),
                ("flint.expert_count", U32(self.n_expert as u32)),
                ("flint.expert_used_count", U32(self.n_used as u32)),
                (
                    "flint.expert_feed_forward_length",
                    U32(self.n_ff_exp as u32),
                ),
                ("flint.context_length", U32(16)),
                ("flint.attention.layer_norm_rms_epsilon", F32(self.eps)),
                ("flint.rope.freq_base", F32(10_000.0)),
                ("flint.rope.freq_base_swa", F32(1_000.0)),
                (
                    "flint.rope.dimension_count",
                    Array(vec![U32(2), U32(hd as u32)]),
                ),
                ("flint.attention.sliding_window", U32(self.window as u32)),
                (
                    "flint.attention.sliding_window_pattern",
                    Array(vec![Bool(true), Bool(false)]),
                ),
                (
                    "flint.attention.rope_pattern",
                    Array(vec![Bool(true), Bool(true)]),
                ),
                ("flint.expert_gating_func", U32(2)),
                ("flint.expert_weights_norm", Bool(true)),
                ("flint.final_logit_softcapping", F32(self.softcap)),
                ("flint.logit_scale", F32(self.logit_scale)),
                (
                    "tokenizer.ggml.tokens",
                    Array((0..self.vocab).map(|i| String(format!("t{i}"))).collect()),
                ),
            ];
            let (l0, l1) = (&self.layers[0], &self.layers[1]);
            let (d0g, d0u, d0d) = l0.dense.as_ref().unwrap();
            let (s1g, s1u, s1d) = l1.shared.as_ref().unwrap();
            let (router, sg) = (
                l1.router.as_ref().unwrap(),
                l1.shared_gate.as_ref().unwrap(),
            );
            let (pa, pf) = (
                l1.post_attn.as_ref().unwrap(),
                l1.post_ffn.as_ref().unwrap(),
            );
            let (mut eg, mut eu, mut ed) = (Vec::new(), Vec::new(), Vec::new());
            for (g, u, d) in &l1.experts {
                eg.extend_from_slice(g);
                eu.extend_from_slice(u);
                ed.extend_from_slice(d);
            }
            let (ffe, ffs, ne) = (
                self.n_ff_exp as u64,
                self.n_ff_shared as u64,
                self.n_expert as u64,
            );
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = vec![
                (
                    "token_embd.weight",
                    vec![e as u64, self.vocab as u64],
                    &self.embd,
                ),
                ("output_norm.weight", vec![e as u64], &self.out_norm),
                ("blk.0.attn_norm.weight", vec![e as u64], &l0.attn_norm),
                ("blk.0.attn_q.weight", vec![e as u64, 2 * e as u64], &l0.wq),
                ("blk.0.attn_k.weight", vec![e as u64, e as u64], &l0.wk),
                ("blk.0.attn_v.weight", vec![e as u64, e as u64], &l0.wv),
                ("blk.0.attn_output.weight", vec![e as u64, e as u64], &l0.wo),
                ("blk.0.attn_q_norm.weight", vec![hd as u64], &l0.q_norm),
                ("blk.0.attn_k_norm.weight", vec![hd as u64], &l0.k_norm),
                (
                    "blk.0.attn_sinks.weight",
                    vec![self.n_head as u64],
                    &l0.sinks,
                ),
                ("blk.0.ffn_norm.weight", vec![e as u64], &l0.ffn_norm),
                ("blk.0.ffn_gate.weight", vec![e as u64, ffs], d0g),
                ("blk.0.ffn_up.weight", vec![e as u64, ffs], d0u),
                ("blk.0.ffn_down.weight", vec![ffs, e as u64], d0d),
                ("blk.1.attn_norm.weight", vec![e as u64], &l1.attn_norm),
                ("blk.1.attn_q.weight", vec![e as u64, 2 * e as u64], &l1.wq),
                ("blk.1.attn_k.weight", vec![e as u64, e as u64], &l1.wk),
                ("blk.1.attn_v.weight", vec![e as u64, e as u64], &l1.wv),
                ("blk.1.attn_output.weight", vec![e as u64, e as u64], &l1.wo),
                ("blk.1.attn_q_norm.weight", vec![hd as u64], &l1.q_norm),
                ("blk.1.attn_k_norm.weight", vec![hd as u64], &l1.k_norm),
                (
                    "blk.1.attn_sinks.weight",
                    vec![self.n_head as u64],
                    &l1.sinks,
                ),
                ("blk.1.attn_post_norm.weight", vec![e as u64], pa),
                ("blk.1.ffn_norm.weight", vec![e as u64], &l1.ffn_norm),
                ("blk.1.ffn_post_norm.weight", vec![e as u64], pf),
                ("blk.1.ffn_gate_inp.weight", vec![e as u64, ne], router),
                ("blk.1.exp_probs_b.bias", vec![ne], &self.router_bias),
                ("blk.1.ffn_gate_exps.weight", vec![e as u64, ffe, ne], &eg),
                ("blk.1.ffn_up_exps.weight", vec![e as u64, ffe, ne], &eu),
                ("blk.1.ffn_down_exps.weight", vec![ffe, e as u64, ne], &ed),
                ("blk.1.ffn_shexp_gate.weight", vec![e as u64, ffs], s1g),
                ("blk.1.ffn_shexp_up.weight", vec![e as u64, ffs], s1u),
                ("blk.1.ffn_shexp_down.weight", vec![ffs, e as u64], s1d),
                ("blk.1.ffn_gate_inp_shexp.weight", vec![e as u64, 1], sg),
            ];
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn flint_gguf_matches_a_reference_forward() {
        let fixture = FlintFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-flint-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4, 2])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();
        let cfg = &model.cfg;

        assert_eq!(cfg.arch, "flint");
        assert!(cfg.is_moe() && cfg.router_sigmoid && cfg.norm_topk);
        assert_eq!(cfg.logit_scale, fixture.logit_scale);
        assert_eq!(cfg.logit_softcap, fixture.softcap);
        assert_eq!(MoeConfig::rope_layout(&cfg.arch), RopeLayout::Interleaved);

        // the per-layer variants are picked up layer by layer
        let (l0, l1) = (&model.layers[0], &model.layers[1]);
        assert_eq!(l0.window, Some(fixture.window));
        assert_eq!(l1.window, None);
        assert_eq!(l0.rope.as_ref().unwrap().dim(), 2);
        assert_eq!(l1.rope.as_ref().unwrap().dim(), fixture.hd);
        assert!(l0.attn_gate && l1.attn_gate);
        assert!(l0.sinks.is_some() && l1.sinks.is_some());
        assert!(l0.router.is_none() && l0.dense.is_some() && l0.shared.is_none());
        assert!(l1.router.is_some() && l1.experts.len() == fixture.n_expert);
        assert!(l1.shared.is_some() && l1.shared_gate.is_some());
        assert!(l0.post_attn_norm.is_none() && l1.post_attn_norm.is_some());
        assert!(l0.post_ffn_norm.is_none() && l1.post_ffn_norm.is_some());

        let want = fixture.forward(&[5, 1, 4, 2]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }

        // A nonzero selection bias re-ranks the experts; the reference applies
        // the same rule, so the outputs must still agree exactly (and the
        // weights must stay the plain scores, as the reference weights them).
        let mut flipped = 0;
        for e in 0..fixture.n_expert {
            let mut bias = vec![0.0; fixture.n_expert];
            bias[e] = 1000.0;
            let mut biased = FlintFixture::new();
            biased.router_bias = bias.clone();
            let path =
                std::env::temp_dir().join(format!("jxml-flint-bias-{}.gguf", std::process::id()));
            biased.write_gguf(&path);
            let loaded = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
                let mut model = MoeModel::load(&path)?;
                let logits = model.forward_tokens(&[5, 1, 4, 2])?;
                Ok((model, logits))
            })();
            std::fs::remove_file(&path).ok();
            let (model, got) = loaded.unwrap();
            assert_eq!(model.layers[1].router_bias.as_deref(), Some(&bias[..]));
            if got.iter().zip(&logits).any(|(a, b)| (a - b).abs() > 1e-3) {
                flipped += 1;
            }
            let want = biased.forward(&[5, 1, 4, 2]);
            for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                    "bias {bias:?}, logit {i}: {a} != {b}"
                );
            }
        }
        // the expert that would otherwise be left out must be forced in
        assert!(flipped >= 1, "no bias changed the selection");
    }

    /// A one-layer MLA model: compressed KV latent, query LoRA, absorbed
    /// attention, dense FFN.
    struct MlaFixture {
        n_embd: usize,
        n_head: usize,
        nope: usize,
        rope: usize,
        kv_lora: usize,
        v_head: usize,
        q_rank: usize,
        n_ff: usize,
        vocab: usize,
        eps: f32,
        theta: f32,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        attn_norm: Vec<f32>,
        q_a: Vec<f32>,
        q_a_norm: Vec<f32>,
        q_b: Vec<f32>,
        kv_a: Vec<f32>,
        kv_a_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        o: Vec<f32>,
        ffn_norm: Vec<f32>,
        ffn_gate: Vec<f32>,
        ffn_up: Vec<f32>,
        ffn_down: Vec<f32>,
        /// Write a second block holding only NextN/MTP weights, as a
        /// speculative-decoding model's file does.
        mtp: bool,
    }

    impl MlaFixture {
        fn new() -> Self {
            let (n_embd, n_head, nope, rope, kv_lora, v_head, q_rank) = (8, 2, 2, 2, 4, 2, 6);
            let (n_ff, vocab) = (12, 6);
            let mut r = Lcg(0x51a7_3c21);
            Self {
                n_embd,
                n_head,
                nope,
                rope,
                kv_lora,
                v_head,
                q_rank,
                n_ff,
                vocab,
                eps: 1e-5,
                theta: 10_000.0,
                embd: r.vec(vocab * n_embd, 0.5),
                out_norm: r.unit(n_embd),
                attn_norm: r.unit(n_embd),
                q_a: r.vec(q_rank * n_embd, 0.4),
                q_a_norm: r.unit(q_rank),
                q_b: r.vec(n_head * (nope + rope) * q_rank, 0.4),
                kv_a: r.vec((kv_lora + rope) * n_embd, 0.4),
                kv_a_norm: r.unit(kv_lora),
                k_b: r.vec(n_head * nope * kv_lora, 0.4),
                v_b: r.vec(n_head * v_head * kv_lora, 0.4),
                o: r.vec(n_embd * n_head * v_head, 0.4),
                ffn_norm: r.unit(n_embd),
                ffn_gate: r.vec(n_ff * n_embd, 0.4),
                ffn_up: r.vec(n_ff * n_embd, 0.4),
                ffn_down: r.vec(n_embd * n_ff, 0.4),
                mtp: false,
            }
        }

        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, eps) = (self.n_embd, self.eps);
            let hd = self.nope + self.rope;
            let scale = 1.0 / (hd as f32).sqrt();
            let mut lat: Vec<Vec<f32>> = Vec::new();
            let mut rot: Vec<Vec<f32>> = Vec::new();
            let mut last = vec![0f32; e];
            for (pos, &t) in tokens.iter().enumerate() {
                let mut x = self.embd[t as usize * e..(t as usize + 1) * e].to_vec();

                // --- MLA attention ---
                let h = rmsnorm(&x, &self.attn_norm, eps);
                let qr = rmsnorm(&matvec(&self.q_a, &h, self.q_rank), &self.q_a_norm, eps);
                let mut q = matvec(&self.q_b, &qr, self.n_head * hd);
                for hh in 0..self.n_head {
                    let tail = &mut q[hh * hd + self.nope..(hh + 1) * hd];
                    rope_normal(tail, pos, self.theta);
                }
                let comp = matvec(&self.kv_a, &h, self.kv_lora + self.rope);
                lat.push(rmsnorm(&comp[..self.kv_lora], &self.kv_a_norm, eps));
                let mut r = comp[self.kv_lora..].to_vec();
                rope_normal(&mut r, pos, self.theta);
                rot.push(r);

                let mut attn = vec![0f32; self.n_head * self.v_head];
                for hh in 0..self.n_head {
                    let qn = &q[hh * hd..hh * hd + self.nope];
                    let qr = &q[hh * hd + self.nope..(hh + 1) * hd];
                    let qabs: Vec<f32> = (0..self.kv_lora)
                        .map(|a| {
                            (0..self.nope)
                                .map(|d| qn[d] * self.k_b[(hh * self.nope + d) * self.kv_lora + a])
                                .sum()
                        })
                        .collect();
                    let mut scores: Vec<f32> = (0..=pos)
                        .map(|tt| (dot(&qabs, &lat[tt]) + dot(qr, &rot[tt])) * scale)
                        .collect();
                    softmax(&mut scores);
                    let mut clat = vec![0f32; self.kv_lora];
                    for (tt, &w) in scores.iter().enumerate() {
                        for (c, &l) in clat.iter_mut().zip(&lat[tt]) {
                            *c += w * l;
                        }
                    }
                    for j in 0..self.v_head {
                        let row = (hh * self.v_head + j) * self.kv_lora;
                        attn[hh * self.v_head + j] = dot(&self.v_b[row..][..self.kv_lora], &clat);
                    }
                }
                let o = matvec(&self.o, &attn, e);
                for (xi, oi) in x.iter_mut().zip(&o) {
                    *xi += oi;
                }

                // --- dense FFN ---
                let h2 = rmsnorm(&x, &self.ffn_norm, eps);
                let g = matvec(&self.ffn_gate, &h2, self.n_ff);
                let u = matvec(&self.ffn_up, &h2, self.n_ff);
                let gu: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                let ff = matvec(&self.ffn_down, &gu, e);
                for (xi, fi) in x.iter_mut().zip(&ff) {
                    *xi += fi;
                }
                last = x;
            }
            let h = rmsnorm(&last, &self.out_norm, eps);
            matvec(&self.embd, &h, self.vocab)
        }

        fn write_gguf(&self, path: &std::path::Path) {
            use MetaValue::*;
            let (e, hd) = (self.n_embd, self.nope + self.rope);
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", String("glm-dsa".into())),
                ("glm-dsa.embedding_length", U32(e as u32)),
                ("glm-dsa.block_count", U32(if self.mtp { 2 } else { 1 })),
                ("glm-dsa.attention.head_count", U32(self.n_head as u32)),
                ("glm-dsa.attention.head_count_kv", U32(self.n_head as u32)),
                ("glm-dsa.attention.key_length", U32(hd as u32)),
                ("glm-dsa.feed_forward_length", U32(self.n_ff as u32)),
                ("glm-dsa.context_length", U32(16)),
                ("glm-dsa.attention.layer_norm_rms_epsilon", F32(self.eps)),
                ("glm-dsa.rope.freq_base", F32(self.theta)),
                ("glm-dsa.rope.dimension_count", U32(self.rope as u32)),
                ("glm-dsa.attention.q_lora_rank", U32(self.q_rank as u32)),
                ("glm-dsa.attention.kv_lora_rank", U32(self.kv_lora as u32)),
                (
                    "glm-dsa.attention.key_length_mla",
                    U32((self.nope + self.rope) as u32),
                ),
                (
                    "glm-dsa.attention.value_length_mla",
                    U32(self.v_head as u32),
                ),
                (
                    "tokenizer.ggml.tokens",
                    Array((0..self.vocab).map(|i| String(format!("t{i}"))).collect()),
                ),
            ];
            let (e, q, nope, rope, kvl, vh, nh) = (
                e as u64,
                self.q_rank as u64,
                self.nope as u64,
                self.rope as u64,
                self.kv_lora as u64,
                self.v_head as u64,
                self.n_head as u64,
            );
            let ff = self.n_ff as u64;
            let mut tensors: Vec<(&str, Vec<u64>, &[f32])> = vec![
                ("token_embd.weight", vec![e, self.vocab as u64], &self.embd),
                ("output_norm.weight", vec![e], &self.out_norm),
                ("blk.0.attn_norm.weight", vec![e], &self.attn_norm),
                ("blk.0.attn_q_a.weight", vec![e, q], &self.q_a),
                ("blk.0.attn_q_a_norm.weight", vec![q], &self.q_a_norm),
                (
                    "blk.0.attn_q_b.weight",
                    vec![q, nh * (nope + rope)],
                    &self.q_b,
                ),
                (
                    "blk.0.attn_kv_a_mqa.weight",
                    vec![e, kvl + rope],
                    &self.kv_a,
                ),
                ("blk.0.attn_kv_a_norm.weight", vec![kvl], &self.kv_a_norm),
                ("blk.0.attn_k_b.weight", vec![kvl, nh * nope], &self.k_b),
                ("blk.0.attn_v_b.weight", vec![kvl, nh * vh], &self.v_b),
                ("blk.0.attn_output.weight", vec![nh * vh, e], &self.o),
                ("blk.0.ffn_norm.weight", vec![e], &self.ffn_norm),
                ("blk.0.ffn_gate.weight", vec![e, ff], &self.ffn_gate),
                ("blk.0.ffn_up.weight", vec![e, ff], &self.ffn_up),
                ("blk.0.ffn_down.weight", vec![ff, e], &self.ffn_down),
            ];
            if self.mtp {
                tensors.push(("blk.1.nextn.eh_proj.weight", vec![e, q], &self.q_a));
            }
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn mla_gguf_matches_a_reference_forward() {
        let fixture = MlaFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-mla-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        assert_eq!(model.cfg.arch, "glm-dsa");
        let mla = model.layers[0].mla.as_ref().expect("an MLA layer");
        assert_eq!(mla.kv_lora, fixture.kv_lora);
        assert_eq!(mla.qk_nope, fixture.nope);
        assert_eq!(mla.qk_rope, fixture.rope);
        assert!(mla.q_a.is_some() && mla.q_a_norm.is_some());
        // the cache holds the latent and the shared roped key, not per-head k/v
        assert_eq!(model.kv[0].0.len(), model.cfg.n_ctx * fixture.kv_lora);
        assert_eq!(model.kv[0].1.len(), model.cfg.n_ctx * fixture.rope);

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    #[test]
    fn mla_nextn_block_is_not_a_layer() {
        let mut fixture = MlaFixture::new();
        fixture.mtp = true;
        let path = std::env::temp_dir().join(format!("jxml-mla-mtp-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        // the NextN block is trained for speculative decoding: it is dropped,
        // not run as a trunk layer
        assert_eq!(model.cfg.n_layer, 2);
        assert_eq!(model.layers.len(), 1);
        assert_eq!(model.kv.len(), 1);
        let want = MlaFixture::new().forward(&[5, 1, 4]);
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    /// One layer of the mistral-large4 fixture.
    struct MistralLayer {
        /// the layer rotates its query/key tail (`attention.rope_pattern`)
        rotary: bool,
        /// the layer reads an earlier layer's KV latent
        shared: bool,
        attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        q_a: Vec<f32>,
        q_a_norm: Vec<f32>,
        q_b: Vec<f32>,
        /// empty on the reader: `attn_kv_a_mqa`/`attn_kv_a_norm` only exist on
        /// the layer that produces the latent
        kv_a: Vec<f32>,
        kv_a_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        o: Vec<f32>,
        /// `attn_ssmax.weight` and `.bias`
        ssmax: (Vec<f32>, Vec<f32>),
        router: Vec<f32>,
        experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        shared_expert: (Vec<f32>, Vec<f32>, Vec<f32>),
    }

    /// A tiny mistral-large4 model: MLA with SSMax, a NoPE layer that reads
    /// the previous layer's KV latent, YaRN rope with learned per-pair
    /// frequencies, and a scaled MoE FFN with a shared expert.
    struct MistralFixture {
        n_embd: usize,
        n_head: usize,
        nope: usize,
        rope: usize,
        kv_lora: usize,
        v_head: usize,
        q_rank: usize,
        n_ff: usize,
        n_expert: usize,
        n_used: usize,
        vocab: usize,
        eps: f32,
        theta: f32,
        /// `rope.scaling`: factor, original context, beta_fast, beta_slow
        yarn: (f32, usize, f32, f32),
        /// `rope_freqs.weight`, one learned factor per rope pair
        freqs: Vec<f32>,
        routed_scale: f32,
        /// `final_logit_softcapping`: logits are `c * tanh(z / c)`
        softcap: f32,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<MistralLayer>,
    }

    impl MistralFixture {
        fn new() -> Self {
            let (n_embd, n_head, nope, rope, kv_lora, v_head, q_rank) = (8, 2, 2, 4, 4, 2, 6);
            let (n_ff, n_expert, n_used, vocab) = (6, 3, 2, 6);
            let mut r = Lcg(0x7a11_9c4d);
            let mut layers = Vec::new();
            for l in 0..2 {
                let kv = l == 0;
                // a NoPE layer keeps the whole key width, just unrotated
                let nope_l = if kv { nope } else { nope + rope };
                layers.push(MistralLayer {
                    rotary: kv,
                    shared: !kv,
                    attn_norm: r.unit(n_embd),
                    ffn_norm: r.unit(n_embd),
                    q_a: r.vec(q_rank * n_embd, 0.4),
                    q_a_norm: r.unit(q_rank),
                    q_b: r.vec(n_head * (nope + rope) * q_rank, 0.4),
                    kv_a: if kv {
                        r.vec((kv_lora + rope) * n_embd, 0.4)
                    } else {
                        Vec::new()
                    },
                    kv_a_norm: if kv { r.unit(kv_lora) } else { Vec::new() },
                    k_b: r.vec(n_head * nope_l * kv_lora, 0.4),
                    v_b: r.vec(n_head * v_head * kv_lora, 0.4),
                    o: r.vec(n_embd * n_head * v_head, 0.4),
                    ssmax: (
                        (0..n_head).map(|_| 0.5 + r.next()).collect(),
                        (0..n_head).map(|_| (r.next() - 0.5) * 0.4).collect(),
                    ),
                    router: r.vec(n_expert * n_embd, 0.5),
                    experts: (0..n_expert)
                        .map(|_| {
                            (
                                r.vec(n_ff * n_embd, 0.4),
                                r.vec(n_ff * n_embd, 0.4),
                                r.vec(n_embd * n_ff, 0.4),
                            )
                        })
                        .collect(),
                    shared_expert: (
                        r.vec(n_ff * n_embd, 0.4),
                        r.vec(n_ff * n_embd, 0.4),
                        r.vec(n_embd * n_ff, 0.4),
                    ),
                });
            }
            Self {
                n_embd,
                n_head,
                nope,
                rope,
                kv_lora,
                v_head,
                q_rank,
                n_ff,
                n_expert,
                n_used,
                vocab,
                eps: 1e-5,
                theta: 10_000.0,
                // the correction range then covers pair 0 only, so the ramp
                // leaves pair 0 unscaled and stretches pair 1 by the factor
                yarn: (4.0, 16, 32.0, 1.0),
                freqs: vec![1.25, 0.8],
                routed_scale: 2.5,
                softcap: 5.0,
                embd: r.vec(vocab * n_embd, 0.5),
                out_norm: r.unit(n_embd),
                layers,
            }
        }

        /// YaRN-scaled frequencies divided by the learned factors, computed
        /// in f64 like transformers' `_compute_yarn_parameters`.
        fn inv_freqs(&self) -> Vec<f32> {
            let (factor, orig, beta_fast, beta_slow) = self.yarn;
            let dim = self.rope;
            let theta = self.theta as f64;
            let corr = |rot: f64| {
                (dim as f64 * (orig as f64 / (rot * 2.0 * std::f64::consts::PI)).ln())
                    / (2.0 * theta.ln())
            };
            let low = corr(beta_fast as f64).floor().max(0.0);
            let mut high = corr(beta_slow as f64).ceil().min(dim as f64 - 1.0);
            if low == high {
                high += 0.001;
            }
            (0..dim / 2)
                .map(|i| {
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let pos = theta.powf((2 * i) as f64 / dim as f64);
                    let inv = (1.0 / (factor as f64 * pos)) * ramp + (1.0 / pos) * (1.0 - ramp);
                    (inv / self.freqs[i] as f64) as f32
                })
                .collect()
        }

        /// Interleaved rope over a whole slice, at these frequencies.
        fn apply_rope(&self, x: &mut [f32], pos: usize) {
            for (i, inv) in self.inv_freqs().iter().enumerate() {
                let (s, c) = (inv * pos as f32).sin_cos();
                let (a, b) = (x[2 * i], x[2 * i + 1]);
                x[2 * i] = a * c - b * s;
                x[2 * i + 1] = b * c + a * s;
            }
        }

        /// Naive single-token-at-a-time causal forward written from the
        /// maths, not from `forward_tokens`.
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, n_head, nope, rope, kv_lora, v_head) = (
                self.n_embd,
                self.n_head,
                self.nope,
                self.rope,
                self.kv_lora,
                self.v_head,
            );
            let (n_ff, n_expert, n_used, eps) = (self.n_ff, self.n_expert, self.n_used, self.eps);
            let hd = nope + rope;
            // the scale covers the whole key width, rotated or not
            let scale = 1.0 / (hd as f32).sqrt();
            // per layer, the latent and roped key of every position so far
            let mut lats: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.layers.len()];
            let mut rots: Vec<Vec<Vec<f32>>> = vec![Vec::new(); self.layers.len()];
            let mut last = vec![0f32; e];
            for (pos, &t) in tokens.iter().enumerate() {
                let mut x = self.embd[t as usize * e..(t as usize + 1) * e].to_vec();
                for (li, layer) in self.layers.iter().enumerate() {
                    // --- MLA attention: SSMax, optional rope, shared KV ---
                    let h = rmsnorm(&x, &layer.attn_norm, eps);
                    let qr = rmsnorm(&matvec(&layer.q_a, &h, self.q_rank), &layer.q_a_norm, eps);
                    let mut q = matvec(&layer.q_b, &qr, n_head * hd);
                    for hh in 0..n_head {
                        let head = &mut q[hh * hd..(hh + 1) * hd];
                        // a NoPE layer leaves its whole query head unrotated
                        if layer.rotary {
                            self.apply_rope(&mut head[nope..], pos);
                        }
                        // SSMax, after rope: a per-head scale growing with pos
                        let g = layer.ssmax.0[hh] * (pos as f32 + 1.0).ln() + layer.ssmax.1[hh];
                        for v in head.iter_mut() {
                            *v *= g;
                        }
                    }
                    if !layer.shared {
                        let comp = matvec(&layer.kv_a, &h, kv_lora + rope);
                        lats[li].push(rmsnorm(&comp[..kv_lora], &layer.kv_a_norm, eps));
                        let mut r = comp[kv_lora..].to_vec();
                        self.apply_rope(&mut r, pos);
                        rots[li].push(r);
                    }
                    // the reader owns no kv_a: it sees exactly the source
                    // layer's rows (`attention.kv_source_map` is [0, 0])
                    let src = if layer.shared { 0 } else { li };
                    if layer.shared {
                        let (lat, rot) = (lats[src][pos].clone(), rots[src][pos].clone());
                        lats[li].push(lat);
                        rots[li].push(rot);
                    }
                    let mut attn = vec![0f32; n_head * v_head];
                    // the absorbed key width: the full head on a NoPE layer,
                    // whose k_b covers the unrotated tail too
                    let nope_l = if layer.rotary { nope } else { nope + rope };
                    for hh in 0..n_head {
                        let qh = &q[hh * hd..(hh + 1) * hd];
                        let qabs: Vec<f32> = (0..kv_lora)
                            .map(|a| {
                                (0..nope_l)
                                    .map(|d| qh[d] * layer.k_b[(hh * nope_l + d) * kv_lora + a])
                                    .sum()
                            })
                            .collect();
                        // a NoPE layer's key is entirely absorbed: `k_b`
                        // spans its full head and there is no rope term
                        let qrot: &[f32] = if layer.rotary { &qh[nope..] } else { &[] };
                        let mut scores: Vec<f32> = (0..=pos)
                            .map(|tt| {
                                let r = if qrot.is_empty() {
                                    0.0
                                } else {
                                    dot(qrot, &rots[src][tt])
                                };
                                (dot(&qabs, &lats[src][tt]) + r) * scale
                            })
                            .collect();
                        softmax(&mut scores);
                        let mut clat = vec![0f32; kv_lora];
                        for (tt, &w) in scores.iter().enumerate() {
                            for (c, &l) in clat.iter_mut().zip(&lats[src][tt]) {
                                *c += w * l;
                            }
                        }
                        for j in 0..v_head {
                            let row = (hh * v_head + j) * kv_lora;
                            attn[hh * v_head + j] = dot(&layer.v_b[row..][..kv_lora], &clat);
                        }
                    }
                    let o = matvec(&layer.o, &attn, e);
                    for (xi, oi) in x.iter_mut().zip(&o) {
                        *xi += oi;
                    }

                    // --- MoE FFN: softmax router, top-k renormalised, the
                    // routed sum scaled, plus the always-on shared expert ---
                    let h2 = rmsnorm(&x, &layer.ffn_norm, eps);
                    let mut scores = matvec(&layer.router, &h2, n_expert);
                    softmax(&mut scores);
                    let mut order: Vec<usize> = (0..n_expert).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                    let top = &order[..n_used];
                    let wsum: f32 = top.iter().map(|&i| scores[i]).sum();
                    let mut ff = vec![0f32; e];
                    for &i in top {
                        let (wg, wu, wd) = &layer.experts[i];
                        let g = matvec(wg, &h2, n_ff);
                        let u = matvec(wu, &h2, n_ff);
                        let gu: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                        let d = matvec(wd, &gu, e);
                        for (o, d) in ff.iter_mut().zip(d) {
                            *o += self.routed_scale * scores[i] / wsum * d;
                        }
                    }
                    let (wg, wu, wd) = &layer.shared_expert;
                    let g = matvec(wg, &h2, n_ff);
                    let u = matvec(wu, &h2, n_ff);
                    let gu: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                    let d = matvec(wd, &gu, e);
                    for (o, d) in ff.iter_mut().zip(d) {
                        *o += d;
                    }
                    for (xi, fi) in x.iter_mut().zip(&ff) {
                        *xi += fi;
                    }
                }
                last = x;
            }
            let h = rmsnorm(&last, &self.out_norm, eps);
            let mut z = matvec(&self.embd, &h, self.vocab);
            for l in &mut z {
                *l = self.softcap * (*l / self.softcap).tanh();
            }
            z
        }

        fn write_gguf(&self, path: &std::path::Path) {
            use MetaValue::*;
            let arch = "mistral-large4";
            let (e, nh, nope, rope, kvl, vh, q) = (
                self.n_embd,
                self.n_head,
                self.nope,
                self.rope,
                self.kv_lora,
                self.v_head,
                self.q_rank,
            );
            let (ff, ne, nu, vocab) = (self.n_ff, self.n_expert, self.n_used, self.vocab);
            let (factor, orig, bf, bs) = self.yarn;
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", String(arch.into())),
                ("mistral-large4.embedding_length", U32(e as u32)),
                ("mistral-large4.block_count", U32(self.layers.len() as u32)),
                ("mistral-large4.attention.head_count", U32(nh as u32)),
                ("mistral-large4.attention.head_count_kv", U32(nh as u32)),
                // the whole MLA key: latent plus rope
                (
                    "mistral-large4.attention.key_length",
                    U32((kvl + rope) as u32),
                ),
                ("mistral-large4.attention.value_length", U32(kvl as u32)),
                ("mistral-large4.feed_forward_length", U32(ff as u32)),
                ("mistral-large4.expert_count", U32(ne as u32)),
                ("mistral-large4.expert_used_count", U32(nu as u32)),
                ("mistral-large4.expert_feed_forward_length", U32(ff as u32)),
                (
                    "mistral-large4.expert_weights_scale",
                    F32(self.routed_scale),
                ),
                ("mistral-large4.expert_weights_norm", Bool(true)),
                ("mistral-large4.context_length", U32(16)),
                (
                    "mistral-large4.attention.layer_norm_rms_epsilon",
                    F32(self.eps),
                ),
                ("mistral-large4.attention.layer_norm_epsilon", F32(self.eps)),
                ("mistral-large4.final_logit_softcapping", F32(self.softcap)),
                ("mistral-large4.rope.freq_base", F32(self.theta)),
                ("mistral-large4.rope.dimension_count", U32(rope as u32)),
                ("mistral-large4.rope.scaling.type", String("yarn".into())),
                ("mistral-large4.rope.scaling.factor", F32(factor)),
                (
                    "mistral-large4.rope.scaling.original_context_length",
                    U32(orig as u32),
                ),
                ("mistral-large4.rope.scaling.yarn_beta_fast", F32(bf)),
                ("mistral-large4.rope.scaling.yarn_beta_slow", F32(bs)),
                (
                    "mistral-large4.attention.key_length_mla",
                    U32((nope + rope) as u32),
                ),
                ("mistral-large4.attention.value_length_mla", U32(vh as u32)),
                ("mistral-large4.attention.kv_lora_rank", U32(kvl as u32)),
                // every fourth layer is NoPE; here layer 1 is
                (
                    "mistral-large4.attention.rope_pattern",
                    Array(vec![Bool(true), Bool(false)]),
                ),
                // layer 1 reads layer 0's latent
                (
                    "mistral-large4.attention.kv_source_map",
                    Array(vec![U32(0), U32(0)]),
                ),
                (
                    "tokenizer.ggml.tokens",
                    Array((0..vocab).map(|i| String(format!("t{i}"))).collect()),
                ),
            ];
            // owned first, so the tensor table can borrow the names
            let mut t: Vec<(std::string::String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![e as u64, vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![e as u64],
                    self.out_norm.clone(),
                ),
                (
                    "rope_freqs.weight".into(),
                    vec![(rope / 2) as u64],
                    self.freqs.clone(),
                ),
            ];
            for (l, layer) in self.layers.iter().enumerate() {
                let mut push = |name: std::string::String, dims: Vec<u64>, data: &[f32]| {
                    t.push((format!("blk.{l}.{name}"), dims, data.to_vec()))
                };
                push("attn_norm.weight".into(), vec![e as u64], &layer.attn_norm);
                push(
                    "attn_q_a.weight".into(),
                    vec![e as u64, q as u64],
                    &layer.q_a,
                );
                push(
                    "attn_q_a_norm.weight".into(),
                    vec![q as u64],
                    &layer.q_a_norm,
                );
                push(
                    "attn_q_b.weight".into(),
                    vec![q as u64, (nh * (nope + rope)) as u64],
                    &layer.q_b,
                );
                if !layer.shared {
                    push(
                        "attn_kv_a_mqa.weight".into(),
                        vec![e as u64, (kvl + rope) as u64],
                        &layer.kv_a,
                    );
                    push(
                        "attn_kv_a_norm.weight".into(),
                        vec![kvl as u64],
                        &layer.kv_a_norm,
                    );
                }
                push(
                    "attn_k_b.weight".into(),
                    vec![
                        kvl as u64,
                        (nh * if layer.shared { nope + rope } else { nope }) as u64,
                    ],
                    &layer.k_b,
                );
                push(
                    "attn_v_b.weight".into(),
                    vec![kvl as u64, (nh * vh) as u64],
                    &layer.v_b,
                );
                push(
                    "attn_output.weight".into(),
                    vec![(nh * vh) as u64, e as u64],
                    &layer.o,
                );
                push("attn_ssmax.weight".into(), vec![nh as u64], &layer.ssmax.0);
                push("attn_ssmax.bias".into(), vec![nh as u64], &layer.ssmax.1);
                push("ffn_norm.weight".into(), vec![e as u64], &layer.ffn_norm);
                push(
                    "ffn_gate_inp.weight".into(),
                    vec![e as u64, ne as u64],
                    &layer.router,
                );
                let gates: Vec<&[f32]> =
                    layer.experts.iter().map(|(g, _, _)| g.as_slice()).collect();
                let ups: Vec<&[f32]> = layer.experts.iter().map(|(_, u, _)| u.as_slice()).collect();
                let downs: Vec<&[f32]> =
                    layer.experts.iter().map(|(_, _, d)| d.as_slice()).collect();
                // one 3-D tensor per expert kind: [cols, rows, n_expert]
                let cat = |parts: &[&[f32]]| -> Vec<f32> { parts.concat() };
                push(
                    "ffn_gate_exps.weight".into(),
                    vec![e as u64, ff as u64, ne as u64],
                    &cat(&gates),
                );
                push(
                    "ffn_up_exps.weight".into(),
                    vec![e as u64, ff as u64, ne as u64],
                    &cat(&ups),
                );
                push(
                    "ffn_down_exps.weight".into(),
                    vec![ff as u64, e as u64, ne as u64],
                    &cat(&downs),
                );
                let (sg, su, sd) = &layer.shared_expert;
                push(
                    "ffn_gate_shexp.weight".into(),
                    vec![e as u64, ff as u64],
                    sg,
                );
                push("ffn_up_shexp.weight".into(), vec![e as u64, ff as u64], su);
                push(
                    "ffn_down_shexp.weight".into(),
                    vec![ff as u64, e as u64],
                    sd,
                );
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = t
                .iter()
                .map(|(n, d, v)| (n.as_str(), d.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn mistral_large4_gguf_matches_a_reference_forward() {
        let fixture = MistralFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-mistral-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        assert_eq!(model.cfg.arch, "mistral-large4");
        assert_eq!(model.cfg.routed_scale, fixture.routed_scale);
        let m0 = model.layers[0].mla.as_ref().expect("an MLA layer");
        let m1 = model.layers[1].mla.as_ref().expect("a shared-KV MLA layer");
        assert_eq!((m0.qk_nope, m0.qk_rope), (fixture.nope, fixture.rope));
        assert!(m0.rope.is_some());
        // the NoPE layer keeps the whole key unrotated
        assert_eq!((m1.qk_nope, m1.qk_rope), (fixture.nope + fixture.rope, 0));
        assert!(m1.rope.is_none());
        // the reader owns no kv_a and reads the earlier layer's cache
        assert_eq!(m1.kv_source, Some(0));
        assert!(m1.kv_a.is_none() && m1.kv_a_norm.is_none());
        assert_eq!(m1.ssmax.as_ref().unwrap(), &fixture.layers[1].ssmax);
        // a NoPE reader caches no roped key
        assert_eq!(model.kv[0].1.len(), model.cfg.n_ctx * fixture.rope);
        assert!(model.kv[1].1.is_empty());
        assert_eq!(model.kv[1].0.len(), model.cfg.n_ctx * fixture.kv_lora);

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    /// The simplest mistral-large4 model: one rotary MLA layer, a scaled MoE
    /// FFN with a shared expert, YaRN rope and learned frequencies.
    #[test]
    fn mistral_large4_single_layer_matches_a_reference_forward() {
        let mut fixture = MistralFixture::new();
        fixture.layers.truncate(1);
        fixture.layers[0].shared = false;
        fixture.layers[0].rotary = true;
        // no YaRN, no learned factors: plain rope is easier to isolate
        fixture.freqs = vec![1.0; fixture.rope / 2];
        fixture.yarn = (1.0, 16, 1.0, 1.0);
        let dir = std::env::temp_dir().join(format!(
            "jxml-mistral-nope-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        fixture.write_gguf(&path);
        let mut model = MoeModel::load(&path).unwrap();
        assert_eq!(model.cfg.n_layer, 1);
        let logits = model.forward_tokens(&[5, 1, 4]).unwrap();
        let want = fixture.forward(&[5, 1, 4]);
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    /// LFM3's rotation: the pairs (j, j + hd/2) of the first `nrot`
    /// frequencies rotate, the rest stay put (`rope_head_zt`).
    fn lfm3_rope(x: &mut [f32], pos: usize, theta: f32, nrot: usize) {
        let hd = x.len();
        for j in 0..nrot.min(hd / 2) {
            let inv = theta.powf(-2.0 * j as f32 / hd as f32);
            let (s, c) = (pos as f32 * inv).sin_cos();
            let (a, b) = (x[j], x[j + hd / 2]);
            x[j] = a * c - b * s;
            x[j + hd / 2] = b * c + a * s;
        }
    }

    struct Lfm3Layer {
        sliding: bool,
        /// in_proj [3D, D], taps [D, k], out_proj [D, D] on convolution layers
        conv: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        attn_norm: Vec<f32>,
        post_attn: Vec<f32>,
        ffn_norm: Vec<f32>,
        post_ffn: Vec<f32>,
        fg: Vec<f32>,
        fu: Vec<f32>,
        fd: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        gate: Vec<f32>,
    }

    struct Lfm3Fixture {
        n_embd: usize,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        n_ff: usize,
        vocab: usize,
        window: usize,
        k: usize,
        eps: f32,
        theta: f32,
        theta_swa: f32,
        /// the full layers' rotated frequencies: the exact-1.0 prefix of
        /// `rope_freqs.weight`
        rot_full: usize,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<Lfm3Layer>,
    }

    impl Lfm3Fixture {
        /// Three layers: a short convolution, a sliding attention and a full
        /// attention one.
        fn new() -> Self {
            let (n_embd, n_head, n_kv, hd) = (8usize, 2usize, 1usize, 4usize);
            let (n_ff, vocab, window, k) = (8usize, 6usize, 2usize, 3usize);
            let mut r = Lcg(0x1f3_a3b);
            let mut layers = Vec::new();
            for l in 0..3 {
                let conv = l == 0;
                layers.push(Lfm3Layer {
                    sliding: l == 1,
                    conv: conv.then(|| {
                        (
                            r.vec(3 * n_embd * n_embd, 0.4),
                            r.vec(n_embd * k, 0.4),
                            r.vec(n_embd * n_embd, 0.4),
                        )
                    }),
                    attn_norm: r.unit(n_embd),
                    post_attn: r.unit(n_embd),
                    ffn_norm: r.unit(n_embd),
                    post_ffn: r.unit(n_embd),
                    fg: r.vec(n_ff * n_embd, 0.4),
                    fu: r.vec(n_ff * n_embd, 0.4),
                    fd: r.vec(n_embd * n_ff, 0.4),
                    wq: if conv {
                        Vec::new()
                    } else {
                        r.vec(n_head * hd * n_embd, 0.4)
                    },
                    wk: if conv {
                        Vec::new()
                    } else {
                        r.vec(n_kv * hd * n_embd, 0.4)
                    },
                    wv: if conv {
                        Vec::new()
                    } else {
                        r.vec(n_kv * hd * n_embd, 0.4)
                    },
                    wo: if conv {
                        Vec::new()
                    } else {
                        r.vec(n_embd * n_head * hd, 0.4)
                    },
                    q_norm: if conv { Vec::new() } else { r.unit(hd) },
                    k_norm: if conv { Vec::new() } else { r.unit(hd) },
                    gate: if conv {
                        Vec::new()
                    } else {
                        r.vec(n_head * n_embd, 0.4)
                    },
                });
            }
            Self {
                n_embd,
                n_head,
                n_kv,
                hd,
                n_ff,
                vocab,
                window,
                k,
                eps: 1e-5,
                theta: 10_000.0,
                theta_swa: 1_000.0,
                rot_full: 1,
                embd: r.vec(vocab * n_embd, 0.4),
                out_norm: r.unit(n_embd),
                layers,
            }
        }

        /// Naive single-token-at-a-time causal forward written from the maths,
        /// not from `forward_tokens`.
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, n_head, n_kv, hd) = (self.n_embd, self.n_head, self.n_kv, self.hd);
            let (n_ff, eps, k) = (self.n_ff, self.eps, self.k);
            let rep = n_head / n_kv;
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| self.embd[t as usize * e..(t as usize + 1) * e].to_vec())
                .collect();
            for layer in &self.layers {
                let mut keys: Vec<Vec<f32>> = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                // the convolution's last k-1 gate-input products per channel
                let mut ring = vec![vec![0f32; k - 1]; e];
                for (pos, cur) in x.iter_mut().enumerate() {
                    let h = rmsnorm(cur, &layer.attn_norm, eps);
                    let a = if let Some((in_proj, taps, out_proj)) = &layer.conv {
                        let bcx = matvec(in_proj, &h, 3 * e);
                        let mut y = vec![0f32; e];
                        for ch in 0..e {
                            let bx = bcx[ch] * bcx[2 * e + ch];
                            let mut acc = taps[ch * k + k - 1] * bx;
                            for (j, old) in ring[ch].iter().enumerate() {
                                acc += taps[ch * k + j] * old;
                            }
                            ring[ch].rotate_left(1);
                            ring[ch][k - 2] = bx;
                            y[ch] = bcx[e + ch] * acc;
                        }
                        matvec(out_proj, &y, e)
                    } else {
                        let mut q = matvec(&layer.wq, &h, n_head * hd);
                        let mut kb = matvec(&layer.wk, &h, n_kv * hd);
                        let v = matvec(&layer.wv, &h, n_kv * hd);
                        for hh in 0..n_head {
                            let s = hh * hd;
                            let qh = head_rmsnorm(&q[s..s + hd], &layer.q_norm, eps);
                            q[s..s + hd].copy_from_slice(&qh);
                        }
                        for hh in 0..n_kv {
                            let s = hh * hd;
                            let kh = head_rmsnorm(&kb[s..s + hd], &layer.k_norm, eps);
                            kb[s..s + hd].copy_from_slice(&kh);
                        }
                        // the sliding layers rotate the whole head at their
                        // own theta; the full ones only the first
                        // `rot_full` frequencies of `rope_freqs.weight`
                        let (theta, nrot) = if layer.sliding {
                            (self.theta_swa, hd / 2)
                        } else {
                            (self.theta, self.rot_full)
                        };
                        for hh in 0..n_head {
                            lfm3_rope(&mut q[hh * hd..(hh + 1) * hd], pos, theta, nrot);
                        }
                        for hh in 0..n_kv {
                            lfm3_rope(&mut kb[hh * hd..(hh + 1) * hd], pos, theta, nrot);
                        }
                        keys.push(kb);
                        vals.push(v);
                        let lo = if layer.sliding {
                            (pos + 1).saturating_sub(self.window)
                        } else {
                            0
                        };
                        let gate = matvec(&layer.gate, &h, n_head);
                        let mut attn = vec![0f32; n_head * hd];
                        for hh in 0..n_head {
                            let qh = &q[hh * hd..(hh + 1) * hd];
                            let kvh = hh / rep;
                            let mut scores: Vec<f32> = (lo..=pos)
                                .map(|t| {
                                    dot(qh, &keys[t][kvh * hd..(kvh + 1) * hd]) / (hd as f32).sqrt()
                                })
                                .collect();
                            softmax(&mut scores);
                            for (i, t) in (lo..=pos).enumerate() {
                                for j in 0..hd {
                                    attn[hh * hd + j] += scores[i] * vals[t][kvh * hd + j];
                                }
                            }
                            let g = sigmoid(gate[hh]);
                            for v in &mut attn[hh * hd..(hh + 1) * hd] {
                                *v *= g;
                            }
                        }
                        matvec(&layer.wo, &attn, e)
                    };
                    let a = rmsnorm(&a, &layer.post_attn, eps);
                    for (xi, ai) in cur.iter_mut().zip(&a) {
                        *xi += ai;
                    }
                    let f = rmsnorm(cur, &layer.ffn_norm, eps);
                    let g = matvec(&layer.fg, &f, n_ff);
                    let u = matvec(&layer.fu, &f, n_ff);
                    let gu: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                    let m = matvec(&layer.fd, &gu, e);
                    let m = rmsnorm(&m, &layer.post_ffn, eps);
                    for (xi, mi) in cur.iter_mut().zip(&m) {
                        *xi += mi;
                    }
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, eps);
            matvec(&self.embd, &h, self.vocab)
        }

        fn write_gguf(&self, path: &std::path::Path) {
            use MetaValue::*;
            let (e, hd, n_head, n_kv, n_ff, k) = (
                self.n_embd,
                self.hd,
                self.n_head,
                self.n_kv,
                self.n_ff,
                self.k,
            );
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", String("lfm3".into())),
                ("lfm3.block_count", U32(self.layers.len() as u32)),
                ("lfm3.context_length", U32(16)),
                ("lfm3.embedding_length", U32(e as u32)),
                ("lfm3.feed_forward_length", U32(n_ff as u32)),
                ("lfm3.attention.head_count", U32(n_head as u32)),
                ("lfm3.attention.key_length", U32(hd as u32)),
                ("lfm3.attention.value_length", U32(hd as u32)),
                ("lfm3.rope.dimension_count", U32(hd as u32)),
                ("lfm3.attention.sliding_window", U32(self.window as u32)),
                ("lfm3.shortconv.l_cache", U32(k as u32)),
                (
                    "lfm3.attention.head_count_kv",
                    Array(
                        self.layers
                            .iter()
                            .map(|l| U32(if l.conv.is_some() { 0 } else { n_kv as u32 }))
                            .collect(),
                    ),
                ),
                ("lfm3.rope.freq_base", F32(self.theta)),
                ("lfm3.rope.freq_base_swa", F32(self.theta_swa)),
                ("lfm3.attention.layer_norm_rms_epsilon", F32(self.eps)),
                (
                    "lfm3.attention.sliding_window_pattern",
                    Array(self.layers.iter().map(|l| Bool(l.sliding)).collect()),
                ),
                ("tokenizer.ggml.pre", String("lfm2".into())),
                (
                    "tokenizer.ggml.tokens",
                    Array((0..self.vocab).map(|i| String(format!("t{i}"))).collect()),
                ),
            ];
            let mut owned: Vec<(std::string::String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![e as u64, self.vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![e as u64],
                    self.out_norm.clone(),
                ),
                (
                    // the full layers' partial rotation: exact 1.0 for the
                    // frequencies that rotate, a huge factor for the rest
                    "rope_freqs.weight".into(),
                    vec![(hd / 2) as u64],
                    (0..hd / 2)
                        .map(|i| if i < self.rot_full { 1.0 } else { 1e30 })
                        .collect(),
                ),
            ];
            for (l, layer) in self.layers.iter().enumerate() {
                let p = format!("blk.{l}.");
                let mut push = |name: std::string::String, dims: Vec<u64>, data: &[f32]| {
                    owned.push((format!("{p}{name}"), dims, data.to_vec()));
                };
                push("attn_norm.weight".into(), vec![e as u64], &layer.attn_norm);
                push(
                    "post_attention_norm.weight".into(),
                    vec![e as u64],
                    &layer.post_attn,
                );
                push("ffn_norm.weight".into(), vec![e as u64], &layer.ffn_norm);
                push(
                    "post_ffw_norm.weight".into(),
                    vec![e as u64],
                    &layer.post_ffn,
                );
                push(
                    "ffn_gate.weight".into(),
                    vec![e as u64, n_ff as u64],
                    &layer.fg,
                );
                push(
                    "ffn_up.weight".into(),
                    vec![e as u64, n_ff as u64],
                    &layer.fu,
                );
                push(
                    "ffn_down.weight".into(),
                    vec![n_ff as u64, e as u64],
                    &layer.fd,
                );
                if let Some((in_proj, taps, out_proj)) = &layer.conv {
                    push(
                        "shortconv.in_proj.weight".into(),
                        vec![e as u64, 3 * e as u64],
                        in_proj,
                    );
                    push(
                        "shortconv.conv.weight".into(),
                        vec![k as u64, e as u64],
                        taps,
                    );
                    push(
                        "shortconv.out_proj.weight".into(),
                        vec![e as u64, e as u64],
                        out_proj,
                    );
                } else {
                    push(
                        "attn_q.weight".into(),
                        vec![e as u64, (n_head * hd) as u64],
                        &layer.wq,
                    );
                    push(
                        "attn_k.weight".into(),
                        vec![e as u64, (n_kv * hd) as u64],
                        &layer.wk,
                    );
                    push(
                        "attn_v.weight".into(),
                        vec![e as u64, (n_kv * hd) as u64],
                        &layer.wv,
                    );
                    push(
                        "attn_output.weight".into(),
                        vec![(n_head * hd) as u64, e as u64],
                        &layer.wo,
                    );
                    push("attn_q_norm.weight".into(), vec![hd as u64], &layer.q_norm);
                    push("attn_k_norm.weight".into(), vec![hd as u64], &layer.k_norm);
                    push(
                        "attn_gate.weight".into(),
                        vec![e as u64, n_head as u64],
                        &layer.gate,
                    );
                }
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, d, v)| (n.as_str(), d.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn lfm3_gguf_matches_a_reference_forward() {
        let fixture = Lfm3Fixture::new();
        let path = std::env::temp_dir().join(format!("jxml-lfm3-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        assert_eq!(model.cfg.arch, "lfm3");
        // the per-layer KV-head array's maximum, not the convolution layers' 0
        assert_eq!(model.cfg.n_head_kv, fixture.n_kv);
        // a convolution layer keeps a ring per channel instead of a KV cache
        assert!(model.layers[0].shortconv.is_some());
        assert!(model.kv[0].0.is_empty() && model.kv[0].1.is_empty());
        assert_eq!(model.conv[0].len(), fixture.n_embd * (fixture.k - 1));
        assert!(model.layers[1].shortconv.is_none());
        assert!(model.conv[1].is_empty());
        // the sliding layer sees a window, the full one the whole past
        assert_eq!(model.layers[1].window, Some(fixture.window));
        assert_eq!(model.layers[2].window, None);
        assert!(model.layers[1].head_gate.is_some());

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    /// Muse Spark's residual gate: the GGUF holds `alpha` and `beta`
    /// directly, so the reference derives them from a random parameter the
    /// way the model does (`w / temperature`, then sigmoid and sqrt).
    fn muse_resid(r: &mut Lcg, n: usize) -> (Vec<f32>, Vec<f32>) {
        let temperature = 0.3;
        let w: Vec<f32> = (0..n)
            .map(|_| (r.next() - 0.5) * 2.0 / temperature)
            .collect();
        let beta: Vec<f32> = w.iter().map(|&x| sigmoid(x)).collect();
        let alpha = w
            .iter()
            .zip(&beta)
            .map(|(&x, &b)| (sigmoid(-x) * (1.0 + b)).max(1e-3).sqrt())
            .collect();
        (alpha, beta)
    }

    /// The stored order of Muse Spark's rotary rows: within each head,
    /// `stored[2 * b + a] = source[a * half + b]`, which the loader inverts.
    fn rotary_permute(src: &[f32], heads: usize, hd: usize, row: usize) -> Vec<f32> {
        let half = hd / 2;
        let mut out = vec![0f32; src.len()];
        for h in 0..heads {
            for b in 0..half {
                for a in 0..2 {
                    let dst = (h * hd + 2 * b + a) * row;
                    let s = (h * hd + a * half + b) * row;
                    out[dst..dst + row].copy_from_slice(&src[s..s + row]);
                }
            }
        }
        out
    }

    /// One layer of the Muse Spark fixture, in checkpoint order.
    struct MuseLayer {
        sliding: bool,
        attn_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        gate: Vec<f32>,
        attn_alpha: Vec<f32>,
        attn_beta: Vec<f32>,
        ffn_norm: Vec<f32>,
        router: Vec<f32>,
        router_bias: Vec<f32>,
        latent_down: Vec<f32>,
        pre_norm: Vec<f32>,
        exp_gate: Vec<f32>,
        exp_up: Vec<f32>,
        exp_down: Vec<f32>,
        post_norm: Vec<f32>,
        latent_up: Vec<f32>,
        post_ffw: Vec<f32>,
        ffn_alpha: Vec<f32>,
        ffn_beta: Vec<f32>,
    }

    struct MuseFixture {
        n_embd: usize,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        n_ff: usize,
        n_expert: usize,
        topk: usize,
        latent: usize,
        n_ff_shared: usize,
        vocab: usize,
        window: usize,
        eps: f32,
        post_eps: f32,
        theta: f32,
        logit_scale: f32,
        softcap: f32,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<MuseLayer>,
    }

    impl MuseFixture {
        fn new() -> Self {
            let (e, n_head, n_kv, hd) = (8, 2, 1, 4);
            let (n_ff, n_expert, topk, latent, vocab, window) = (4, 4, 2, 6, 6, 2);
            let mut r = Lcg(0x5eed_1234);
            let mut layers = Vec::new();
            for l in 0..4 {
                let (attn_alpha, attn_beta) = muse_resid(&mut r, e);
                let (ffn_alpha, ffn_beta) = muse_resid(&mut r, e);
                layers.push(MuseLayer {
                    // layer 1 is the full-attention (NoPE) one
                    sliding: l % 4 != 1,
                    attn_norm: r.unit(e),
                    wq: r.vec(n_head * hd * e, 0.8),
                    wk: r.vec(n_kv * hd * e, 0.8),
                    wv: r.vec(n_kv * hd * e, 0.8),
                    wo: r.vec(e * n_head * hd, 0.8),
                    q_norm: r.unit(hd),
                    k_norm: r.unit(hd),
                    gate: r.vec(n_head * hd * e, 0.8),
                    attn_alpha,
                    attn_beta,
                    ffn_norm: r.unit(e),
                    router: r.vec(n_expert * e, 0.8),
                    router_bias: r.vec(n_expert, 0.4),
                    latent_down: r.vec(latent * e, 0.8),
                    pre_norm: r.unit(latent),
                    exp_gate: r.vec(n_expert * n_ff * latent, 0.8),
                    exp_up: r.vec(n_expert * n_ff * latent, 0.8),
                    exp_down: r.vec(n_expert * latent * n_ff, 0.8),
                    post_norm: r.unit(latent),
                    latent_up: r.vec(e * latent, 0.8),
                    post_ffw: r.unit(e),
                    ffn_alpha,
                    ffn_beta,
                });
            }
            MuseFixture {
                n_embd: e,
                n_head,
                n_kv,
                hd,
                n_ff,
                n_expert,
                topk,
                latent,
                n_ff_shared: 4 * e,
                vocab,
                window,
                eps: 1e-5,
                post_eps: 1e-8,
                theta: 10_000.0,
                logit_scale: 1.0 / (e as f32 / 16.0).sqrt(),
                softcap: 20.0,
                embd: r.vec(vocab * e, 1.0),
                out_norm: r.unit(e),
                layers,
            }
        }

        /// The routed experts at the layer's latent width.
        fn moe(&self, layer: &MuseLayer, h: &[f32]) -> Vec<f32> {
            let (lat, n_ff) = (self.latent, self.n_ff);
            let mut scores = matvec(&layer.router, h, self.n_expert);
            for s in &mut scores {
                *s = sigmoid(*s * self.logit_scale);
            }
            // the selection bias ranks the experts, it does not weight them
            let mut order: Vec<usize> = (0..self.n_expert).collect();
            order.sort_by(|&a, &b| {
                (scores[b] + layer.router_bias[b]).total_cmp(&(scores[a] + layer.router_bias[a]))
            });
            let chosen = &order[..self.topk];
            let wsum: f32 = chosen.iter().map(|&i| scores[i]).sum();
            let lat_in = rmsnorm(
                &matvec(&layer.latent_down, h, lat),
                &layer.pre_norm,
                self.eps,
            );
            let mut out = vec![0f32; lat];
            for &i in chosen {
                let w = scores[i] / wsum;
                let g = matvec(
                    &layer.exp_gate[i * n_ff * lat..(i + 1) * n_ff * lat],
                    &lat_in,
                    n_ff,
                );
                let u = matvec(
                    &layer.exp_up[i * n_ff * lat..(i + 1) * n_ff * lat],
                    &lat_in,
                    n_ff,
                );
                let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                let y = matvec(
                    &layer.exp_down[i * lat * n_ff..(i + 1) * lat * n_ff],
                    &a,
                    lat,
                );
                let y = rmsnorm_scaled(&y, &layer.post_norm, self.post_eps);
                for (o, y) in out.iter_mut().zip(&y) {
                    *o += w * y;
                }
            }
            matvec(&layer.latent_up, &out, self.n_embd)
        }

        /// Muse Spark's text forward, written from the maths (upstream
        /// `MuseRef` in `make_muse_tiny.py`), with a growing KV cache.
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, n_head, n_kv, hd) = (self.n_embd, self.n_head, self.n_kv, self.hd);
            let rep = n_head / n_kv;
            let eps = self.eps;
            // the embedding is normalised without a weight
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| rmsnorm_plain(&self.embd[t as usize * e..(t as usize + 1) * e], eps))
                .collect();
            for layer in &self.layers {
                let mut keys: Vec<Vec<f32>> = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                for (pos, cur) in x.iter_mut().enumerate() {
                    let h = rmsnorm(cur, &layer.attn_norm, eps);
                    let mut q = matvec(&layer.wq, &h, n_head * hd);
                    let mut kb = matvec(&layer.wk, &h, n_kv * hd);
                    let vb = matvec(&layer.wv, &h, n_kv * hd);
                    for hh in 0..n_head {
                        let s = hh * hd;
                        let n = head_rmsnorm(&q[s..s + hd], &layer.q_norm, eps);
                        q[s..s + hd].copy_from_slice(&n);
                    }
                    for hh in 0..n_kv {
                        let s = hh * hd;
                        let n = head_rmsnorm(&kb[s..s + hd], &layer.k_norm, eps);
                        kb[s..s + hd].copy_from_slice(&n);
                    }
                    // a full-attention layer is NoPE: no rotation at all
                    if layer.sliding {
                        for hh in 0..n_head {
                            lfm3_rope(&mut q[hh * hd..(hh + 1) * hd], pos, self.theta, hd / 2);
                        }
                        for hh in 0..n_kv {
                            lfm3_rope(&mut kb[hh * hd..(hh + 1) * hd], pos, self.theta, hd / 2);
                        }
                    }
                    keys.push(kb);
                    vals.push(vb);
                    let lo = if layer.sliding {
                        (pos + 1).saturating_sub(self.window)
                    } else {
                        0
                    };
                    let gate = matvec(&layer.gate, &h, n_head * hd);
                    let mut attn = vec![0f32; n_head * hd];
                    for hh in 0..n_head {
                        let kvh = hh / rep;
                        let mut scores: Vec<f32> = (lo..=pos)
                            .map(|t| {
                                dot(
                                    &q[hh * hd..(hh + 1) * hd],
                                    &keys[t][kvh * hd..(kvh + 1) * hd],
                                ) / (hd as f32).sqrt()
                            })
                            .collect();
                        softmax(&mut scores);
                        for (i, t) in (lo..=pos).enumerate() {
                            for j in 0..hd {
                                attn[hh * hd + j] += scores[i] * vals[t][kvh * hd + j];
                            }
                        }
                    }
                    // the per-head output norm has no weight
                    for hh in 0..n_head {
                        let s = hh * hd;
                        let n = rmsnorm_plain(&attn[s..s + hd], eps);
                        attn[s..s + hd].copy_from_slice(&n);
                    }
                    for (v, g) in attn.iter_mut().zip(&gate) {
                        *v *= sigmoid(*g);
                    }
                    let a = matvec(&layer.wo, &attn, e);
                    // the branch norm has no weight either, at `post_eps`
                    let a = rmsnorm_plain(&a, self.post_eps);
                    for (i, (xi, ai)) in cur.iter_mut().zip(&a).enumerate() {
                        *xi = layer.attn_alpha[i] * *xi + layer.attn_beta[i] * ai;
                    }
                    let f = rmsnorm(cur, &layer.ffn_norm, eps);
                    let f = self.moe(layer, &f);
                    let f = rmsnorm_scaled(&f, &layer.post_ffw, self.post_eps);
                    for (i, (xi, fi)) in cur.iter_mut().zip(&f).enumerate() {
                        *xi = layer.ffn_alpha[i] * *xi + layer.ffn_beta[i] * fi;
                    }
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, eps);
            let mut logits = matvec(&self.embd, &h, self.vocab);
            for l in &mut logits {
                *l *= self.logit_scale;
                *l = self.softcap * (*l / self.softcap).tanh();
            }
            logits
        }

        fn write_gguf(&self, path: &std::path::Path) {
            let (e, n_head, n_kv, hd) = (self.n_embd, self.n_head, self.n_kv, self.hd);
            let (n_ff, n_expert, latent, vocab) =
                (self.n_ff, self.n_expert, self.latent, self.vocab);
            let meta: Vec<(&str, MetaValue)> = vec![
                (
                    "general.architecture",
                    MetaValue::String("muse-spark".into()),
                ),
                (
                    "muse-spark.block_count",
                    MetaValue::U32(self.layers.len() as u32),
                ),
                ("muse-spark.context_length", MetaValue::U32(16)),
                ("muse-spark.embedding_length", MetaValue::U32(e as u32)),
                (
                    "muse-spark.feed_forward_length",
                    MetaValue::U32(self.n_ff_shared as u32),
                ),
                (
                    "muse-spark.expert_feed_forward_length",
                    MetaValue::U32(n_ff as u32),
                ),
                (
                    "muse-spark.attention.head_count",
                    MetaValue::U32(n_head as u32),
                ),
                (
                    "muse-spark.attention.head_count_kv",
                    MetaValue::U32(n_kv as u32),
                ),
                ("muse-spark.attention.key_length", MetaValue::U32(hd as u32)),
                (
                    "muse-spark.attention.value_length",
                    MetaValue::U32(hd as u32),
                ),
                (
                    "muse-spark.attention.sliding_window",
                    MetaValue::U32(self.window as u32),
                ),
                (
                    "muse-spark.attention.sliding_window_pattern",
                    MetaValue::Array(
                        self.layers
                            .iter()
                            .map(|l| MetaValue::Bool(l.sliding))
                            .collect(),
                    ),
                ),
                ("muse-spark.expert_count", MetaValue::U32(n_expert as u32)),
                (
                    "muse-spark.expert_used_count",
                    MetaValue::U32(self.topk as u32),
                ),
                ("muse-spark.moe_latent_size", MetaValue::U32(latent as u32)),
                ("muse-spark.expert_gating_func", MetaValue::U32(2)),
                ("muse-spark.rope.freq_base", MetaValue::F32(self.theta)),
                ("muse-spark.rope.freq_base_swa", MetaValue::F32(self.theta)),
                (
                    "muse-spark.attention.layer_norm_rms_epsilon",
                    MetaValue::F32(self.eps),
                ),
                (
                    "muse-spark.post_norm_epsilon",
                    MetaValue::F32(self.post_eps),
                ),
                ("muse-spark.logit_scale", MetaValue::F32(self.logit_scale)),
                (
                    "muse-spark.final_logit_softcapping",
                    MetaValue::F32(self.softcap),
                ),
                ("muse-spark.expert_weights_scale", MetaValue::F32(1.0)),
                ("muse-spark.expert_weights_norm", MetaValue::Bool(true)),
                ("tokenizer.ggml.model", MetaValue::String("gpt2".into())),
                ("tokenizer.ggml.pre", MetaValue::String("gpt-4o".into())),
                (
                    "tokenizer.ggml.tokens",
                    MetaValue::Array(
                        (0..vocab)
                            .map(|i| MetaValue::String(format!("t{i}")))
                            .collect(),
                    ),
                ),
            ];
            let mut owned: Vec<(std::string::String, Vec<u64>, Vec<f32>)> = Vec::new();
            let mut push = |name: std::string::String, dims: Vec<u64>, data: &[f32]| {
                owned.push((name, dims, data.to_vec()));
            };
            push(
                "token_embd.weight".into(),
                vec![e as u64, vocab as u64],
                &self.embd,
            );
            push("output_norm.weight".into(), vec![e as u64], &self.out_norm);
            push(
                "output.weight".into(),
                vec![e as u64, vocab as u64],
                &self.embd,
            );
            for (l, layer) in self.layers.iter().enumerate() {
                let p = |n: &str| format!("blk.{l}.{n}");
                push(p("attn_norm.weight"), vec![e as u64], &layer.attn_norm);
                // the rotary rows and the norms that scale them go in the
                // permuted order the loader inverts
                push(
                    p("attn_q.weight"),
                    vec![e as u64, (n_head * hd) as u64],
                    &rotary_permute(&layer.wq, n_head, hd, e),
                );
                push(
                    p("attn_k.weight"),
                    vec![e as u64, (n_kv * hd) as u64],
                    &rotary_permute(&layer.wk, n_kv, hd, e),
                );
                push(
                    p("attn_v.weight"),
                    vec![e as u64, (n_kv * hd) as u64],
                    &layer.wv,
                );
                push(
                    p("attn_output.weight"),
                    vec![(n_head * hd) as u64, e as u64],
                    &layer.wo,
                );
                push(
                    p("attn_q_norm.weight"),
                    vec![hd as u64],
                    &rotary_permute(&layer.q_norm, 1, hd, 1),
                );
                push(
                    p("attn_k_norm.weight"),
                    vec![hd as u64],
                    &rotary_permute(&layer.k_norm, 1, hd, 1),
                );
                push(
                    p("attn_gate.weight"),
                    vec![e as u64, (n_head * hd) as u64],
                    &layer.gate,
                );
                push(
                    p("attn_resid_alpha.weight"),
                    vec![e as u64],
                    &layer.attn_alpha,
                );
                push(
                    p("attn_resid_beta.weight"),
                    vec![e as u64],
                    &layer.attn_beta,
                );
                push(p("ffn_norm.weight"), vec![e as u64], &layer.ffn_norm);
                push(
                    p("ffn_gate_inp.weight"),
                    vec![e as u64, n_expert as u64],
                    &layer.router,
                );
                push(
                    p("exp_probs_b.bias"),
                    vec![n_expert as u64],
                    &layer.router_bias,
                );
                push(
                    p("ffn_latent_down.weight"),
                    vec![e as u64, latent as u64],
                    &layer.latent_down,
                );
                push(
                    p("ffn_pre_exp_norm.weight"),
                    vec![latent as u64],
                    &layer.pre_norm,
                );
                push(
                    p("ffn_gate_exps.weight"),
                    vec![latent as u64, n_ff as u64, n_expert as u64],
                    &layer.exp_gate,
                );
                push(
                    p("ffn_up_exps.weight"),
                    vec![latent as u64, n_ff as u64, n_expert as u64],
                    &layer.exp_up,
                );
                push(
                    p("ffn_down_exps.weight"),
                    vec![n_ff as u64, latent as u64, n_expert as u64],
                    &layer.exp_down,
                );
                push(
                    p("ffn_post_exp_norm.weight"),
                    vec![latent as u64],
                    &layer.post_norm,
                );
                push(
                    p("ffn_latent_up.weight"),
                    vec![latent as u64, e as u64],
                    &layer.latent_up,
                );
                push(p("post_ffw_norm.weight"), vec![e as u64], &layer.post_ffw);
                push(
                    p("ffn_resid_alpha.weight"),
                    vec![e as u64],
                    &layer.ffn_alpha,
                );
                push(p("ffn_resid_beta.weight"), vec![e as u64], &layer.ffn_beta);
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, d, v)| (n.as_str(), d.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn muse_gguf_matches_a_reference_forward() {
        let fixture = MuseFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-muse-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        assert_eq!(model.cfg.arch, "muse-spark");
        assert_eq!(model.cfg.n_expert_used, fixture.topk);
        assert_eq!(MoeConfig::rope_layout("muse-spark"), RopeLayout::HalfSplit);
        // a sliding layer rotates in a window, the full-attention one is NoPE
        assert!(model.layers[0].rope.is_some());
        assert_eq!(model.layers[0].window, Some(fixture.window));
        assert!(model.layers[1].rope.is_none());
        assert_eq!(model.layers[1].window, None);
        assert!(model.layers[0].attn_out_norm);
        // the router reads the normed input, the experts the latent
        assert_eq!(
            model.layers[0].router.as_ref().unwrap().cols,
            fixture.n_embd
        );
        let latent = model.layers[0].latent.as_ref().unwrap();
        assert_eq!(latent.down.rows, fixture.latent);
        assert_eq!(latent.up.cols, fixture.latent);
        assert_eq!(latent.pre_norm.as_ref().map(Vec::len), Some(fixture.latent));
        assert_eq!(
            latent.post_norm.as_ref().map(Vec::len),
            Some(fixture.latent)
        );

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    /// One layer of the Qwen3.5/3.6 fixture: either a Gated DeltaNet linear
    /// layer or a gated-attention one, both feeding a routed mixture of
    /// experts with a gated shared expert.
    struct Qwen36Layer {
        deltanet: bool,
        attn_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        qkv: Vec<f32>,
        z: Vec<f32>,
        beta_w: Vec<f32>,
        alpha_w: Vec<f32>,
        conv: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_a: Vec<f32>,
        dn_norm: Vec<f32>,
        dn_out: Vec<f32>,
        ffn_norm: Vec<f32>,
        router: Vec<f32>,
        shared_gate: Vec<f32>,
        exp_gate: Vec<f32>,
        exp_up: Vec<f32>,
        exp_down: Vec<f32>,
        sh_gate: Vec<f32>,
        sh_up: Vec<f32>,
        sh_down: Vec<f32>,
    }

    /// A tiny hybrid Qwen3.5/3.6: one DeltaNet layer and one gated-attention
    /// layer, each followed by a mixture of experts and a gated shared
    /// expert. `forward` is a naive per-token reference of the C engine.
    struct Qwen36Fixture {
        n_embd: usize,
        n_head: usize,
        n_kv: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
        dn_k_heads: usize,
        dn_v_heads: usize,
        dn_k_dim: usize,
        dn_v_dim: usize,
        conv_k: usize,
        n_ff: usize,
        n_ff_shared: usize,
        n_expert: usize,
        topk: usize,
        vocab: usize,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<Qwen36Layer>,
    }

    impl Qwen36Fixture {
        fn new() -> Self {
            let (n_embd, n_head, n_kv, hd, rope_dim) = (8usize, 2usize, 1usize, 4usize, 2usize);
            let (dn_k_heads, dn_v_heads, dn_k_dim, dn_v_dim, conv_k) =
                (1usize, 2usize, 2usize, 2usize, 3usize);
            let (n_ff, n_ff_shared, n_expert, topk, vocab) =
                (4usize, 3usize, 4usize, 2usize, 6usize);
            let key = dn_k_heads * dn_k_dim;
            let val = dn_v_heads * dn_v_dim;
            let conv_dim = 2 * key + val;
            let mut r = Lcg(0x1357_9bdf);
            let embd = r.vec(vocab * n_embd, 1.0);
            let out_norm = r.unit(n_embd);
            let mut layers = Vec::new();
            for deltanet in [true, false] {
                let mut l = Qwen36Layer {
                    deltanet,
                    attn_norm: r.unit(n_embd),
                    wq: Vec::new(),
                    wk: Vec::new(),
                    wv: Vec::new(),
                    wo: Vec::new(),
                    q_norm: Vec::new(),
                    k_norm: Vec::new(),
                    qkv: Vec::new(),
                    z: Vec::new(),
                    beta_w: Vec::new(),
                    alpha_w: Vec::new(),
                    conv: Vec::new(),
                    dt_bias: Vec::new(),
                    ssm_a: Vec::new(),
                    dn_norm: Vec::new(),
                    dn_out: Vec::new(),
                    ffn_norm: r.unit(n_embd),
                    router: r.vec(n_expert * n_embd, 0.5),
                    shared_gate: r.vec(n_embd, 0.5),
                    exp_gate: r.vec(n_expert * n_ff * n_embd, 0.6),
                    exp_up: r.vec(n_expert * n_ff * n_embd, 0.6),
                    exp_down: r.vec(n_expert * n_embd * n_ff, 0.6),
                    sh_gate: r.vec(n_ff_shared * n_embd, 0.6),
                    sh_up: r.vec(n_ff_shared * n_embd, 0.6),
                    sh_down: r.vec(n_embd * n_ff_shared, 0.6),
                };
                if deltanet {
                    l.qkv = r.vec(conv_dim * n_embd, 0.6);
                    l.z = r.vec(val * n_embd, 0.6);
                    l.beta_w = r.vec(dn_v_heads * n_embd, 0.6);
                    l.alpha_w = r.vec(dn_v_heads * n_embd, 0.6);
                    l.conv = r.vec(conv_dim * conv_k, 0.8);
                    l.dt_bias = r.vec(dn_v_heads, 0.4);
                    // a GGUF stores `A` itself, negative for a decaying state
                    l.ssm_a = (0..dn_v_heads).map(|_| -0.5 - r.next()).collect();
                    l.dn_norm = r.unit(dn_v_dim);
                    l.dn_out = r.vec(n_embd * val, 0.6);
                } else {
                    l.wq = r.vec(n_head * 2 * hd * n_embd, 0.6);
                    l.wk = r.vec(n_kv * hd * n_embd, 0.6);
                    l.wv = r.vec(n_kv * hd * n_embd, 0.6);
                    l.wo = r.vec(n_embd * n_head * hd, 0.6);
                    l.q_norm = r.unit(hd);
                    l.k_norm = r.unit(hd);
                }
                layers.push(l);
            }
            Self {
                n_embd,
                n_head,
                n_kv,
                hd,
                rope_dim,
                theta: 10_000.0,
                eps: 1e-5,
                dn_k_heads,
                dn_v_heads,
                dn_k_dim,
                dn_v_dim,
                conv_k,
                n_ff,
                n_ff_shared,
                n_expert,
                topk,
                vocab,
                embd,
                out_norm,
                layers,
            }
        }

        fn key_dim(&self) -> usize {
            self.dn_k_heads * self.dn_k_dim
        }

        fn value_dim(&self) -> usize {
            self.dn_v_heads * self.dn_v_dim
        }

        fn conv_dim(&self) -> usize {
            2 * self.key_dim() + self.value_dim()
        }

        /// ggml's half-split rotation of the first `rope_dim` elements of a
        /// head: pair `i` with `i + dim/2` at frequency `theta^(-2i/dim)`.
        fn rope_half(&self, x: &mut [f32], pos: usize) {
            let d = self.rope_dim;
            for i in 0..d / 2 {
                let inv = self.theta.powf(-2.0 * i as f32 / d as f32);
                let (s, c) = (inv * pos as f32).sin_cos();
                let (a, b) = (x[i], x[i + d / 2]);
                x[i] = a * c - b * s;
                x[i + d / 2] = b * c + a * s;
            }
        }

        /// L2 normalization with the epsilon inside the square root.
        fn l2(x: &mut [f32], eps: f64) {
            let sum: f64 = eps + x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
            let n = sum.sqrt();
            for v in x.iter_mut() {
                *v = (*v as f64 / n) as f32;
            }
        }

        fn softplus(z: f32) -> f32 {
            if z > 20.0 {
                z
            } else {
                z.exp().ln_1p()
            }
        }

        /// One DeltaNet step: convolution, gated delta rule, gated norm.
        fn deltanet(
            &self,
            l: &Qwen36Layer,
            rec: &mut [f32],
            ring: &mut [f32],
            h: &[f32],
        ) -> Vec<f32> {
            let e = self.n_embd;
            let (kdim, vdim) = (self.dn_k_dim, self.dn_v_dim);
            let (vh, vk, convk) = (self.dn_v_heads, self.dn_k_heads, self.conv_k);
            let key = self.key_dim();
            let val = self.value_dim();
            let conv_dim = self.conv_dim();
            let scale = 1.0 / (kdim as f32).sqrt();
            let qkv = matvec(&l.qkv, h, conv_dim);
            let z = matvec(&l.z, h, val);
            let b = matvec(&l.beta_w, h, vh);
            let a = matvec(&l.alpha_w, h, vh);
            let w = convk - 1;
            let mut cv = vec![0f32; conv_dim];
            for cc in 0..conv_dim {
                let taps = &l.conv[cc * convk..(cc + 1) * convk];
                let mut acc = taps[w] * qkv[cc];
                for kk in 0..w {
                    acc += taps[kk] * ring[cc * w + kk];
                }
                cv[cc] = acc / (1.0 + (-acc).exp());
                if w > 0 {
                    ring.copy_within(cc * w + 1..(cc + 1) * w, cc * w);
                    ring[cc * w + w - 1] = qkv[cc];
                }
            }
            let mut outr = vec![0f32; val];
            for hh in 0..vh {
                let vk_idx = hh % vk;
                let mut q = cv[vk_idx * kdim..(vk_idx + 1) * kdim].to_vec();
                let mut k = cv[key + vk_idx * kdim..key + (vk_idx + 1) * kdim].to_vec();
                Self::l2(&mut q, 1e-6);
                for v in q.iter_mut() {
                    *v *= scale;
                }
                Self::l2(&mut k, 1e-6);
                let beta = sigmoid(b[hh]);
                let g = l.ssm_a[hh] * Self::softplus(a[hh] + l.dt_bias[hh]);
                let sh = &mut rec[hh * kdim * vdim..(hh + 1) * kdim * vdim];
                for s in sh.iter_mut() {
                    *s *= g.exp();
                }
                let mut kvv = vec![0f32; vdim];
                for kk in 0..kdim {
                    for vv in 0..vdim {
                        kvv[vv] += k[kk] * sh[kk * vdim + vv];
                    }
                }
                let vd = &cv[2 * key + hh * vdim..2 * key + (hh + 1) * vdim];
                let delta: Vec<f32> = (0..vdim).map(|vv| (vd[vv] - kvv[vv]) * beta).collect();
                for kk in 0..kdim {
                    for vv in 0..vdim {
                        sh[kk * vdim + vv] += k[kk] * delta[vv];
                    }
                }
                let mut o = vec![0f32; vdim];
                for kk in 0..kdim {
                    for vv in 0..vdim {
                        o[vv] += q[kk] * sh[kk * vdim + vv];
                    }
                }
                let ms: f32 = o.iter().map(|v| v * v).sum::<f32>() / vdim as f32;
                let rr = 1.0 / (ms + self.eps).sqrt();
                for vv in 0..vdim {
                    let zr = z[hh * vdim + vv];
                    outr[hh * vdim + vv] = o[vv] * rr * l.dn_norm[vv] * (zr / (1.0 + (-zr).exp()));
                }
            }
            matvec(&l.dn_out, &outr, e)
        }

        /// The routed experts plus the gated shared expert of one layer.
        fn moe(&self, l: &Qwen36Layer, h: &[f32]) -> Vec<f32> {
            let (e, ff) = (self.n_embd, self.n_ff);
            let mut logits = matvec(&l.router, h, self.n_expert);
            softmax(&mut logits);
            let mut order: Vec<usize> = (0..self.n_expert).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
            let top = &order[..self.topk];
            let wsum: f32 = top.iter().map(|&x| logits[x]).sum();
            let mut out = vec![0f32; e];
            for &x in top {
                let g = &l.exp_gate[x * ff * e..(x + 1) * ff * e];
                let u = &l.exp_up[x * ff * e..(x + 1) * ff * e];
                let d = &l.exp_down[x * e * ff..(x + 1) * e * ff];
                let gg = matvec(g, h, ff);
                let uu = matvec(u, h, ff);
                let act: Vec<f32> = gg.iter().zip(&uu).map(|(&a, &b)| silu(a) * b).collect();
                let y = matvec(d, &act, e);
                let w = logits[x] / wsum;
                for (o, &y) in out.iter_mut().zip(&y) {
                    *o += w * y;
                }
            }
            let sg = matvec(&l.sh_gate, h, self.n_ff_shared);
            let su = matvec(&l.sh_up, h, self.n_ff_shared);
            let act: Vec<f32> = sg.iter().zip(&su).map(|(&a, &b)| silu(a) * b).collect();
            let sy = matvec(&l.sh_down, &act, e);
            let gate = sigmoid(matvec(&l.shared_gate, h, 1)[0]);
            for (o, &y) in out.iter_mut().zip(&sy) {
                *o += gate * y;
            }
            out
        }

        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, hd, n_head, n_kv) = (self.n_embd, self.hd, self.n_head, self.n_kv);
            let kv_dim = n_kv * hd;
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| {
                    let t = t as usize;
                    self.embd[t * e..(t + 1) * e].to_vec()
                })
                .collect();
            for l in &self.layers {
                let mut keys: Vec<Vec<f32>> = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                let mut rec = vec![0f32; self.dn_v_heads * self.dn_k_dim * self.dn_v_dim];
                let mut ring = vec![0f32; self.conv_dim() * (self.conv_k - 1)];
                for (pos, cur) in x.iter_mut().enumerate() {
                    let h = rmsnorm(cur, &l.attn_norm, self.eps);
                    let a = if l.deltanet {
                        self.deltanet(l, &mut rec, &mut ring, &h)
                    } else {
                        let mut q = matvec(&l.wq, &h, n_head * 2 * hd);
                        let mut k = matvec(&l.wk, &h, kv_dim);
                        let v = matvec(&l.wv, &h, kv_dim);
                        for hh in 0..n_head {
                            let b = hh * 2 * hd;
                            let n = rmsnorm(&q[b..b + hd], &l.q_norm, self.eps);
                            q[b..b + hd].copy_from_slice(&n);
                            self.rope_half(&mut q[b..b + hd], pos);
                        }
                        for hh in 0..n_kv {
                            let b = hh * hd;
                            let n = rmsnorm(&k[b..b + hd], &l.k_norm, self.eps);
                            k[b..b + hd].copy_from_slice(&n);
                            self.rope_half(&mut k[b..b + hd], pos);
                        }
                        keys.push(k);
                        vals.push(v);
                        let group = n_head / n_kv;
                        let scale = 1.0 / (hd as f32).sqrt();
                        let mut ctx = vec![0f32; n_head * hd];
                        for hh in 0..n_head {
                            let kvh = hh / group;
                            let qh = &q[hh * 2 * hd..hh * 2 * hd + hd];
                            let mut scores: Vec<f32> = keys
                                .iter()
                                .map(|k| dot(qh, &k[kvh * hd..(kvh + 1) * hd]) * scale)
                                .collect();
                            softmax(&mut scores);
                            let out = &mut ctx[hh * hd..(hh + 1) * hd];
                            for (t, &w) in scores.iter().enumerate() {
                                let vt = &vals[t][kvh * hd..(kvh + 1) * hd];
                                for j in 0..hd {
                                    out[j] += w * vt[j];
                                }
                            }
                            for j in 0..hd {
                                out[j] *= sigmoid(q[hh * 2 * hd + hd + j]);
                            }
                        }
                        matvec(&l.wo, &ctx, e)
                    };
                    for (xi, ai) in cur.iter_mut().zip(&a) {
                        *xi += ai;
                    }
                    let f = rmsnorm(cur, &l.ffn_norm, self.eps);
                    let f = self.moe(l, &f);
                    for (xi, fi) in cur.iter_mut().zip(&f) {
                        *xi += fi;
                    }
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, self.eps);
            matvec(&self.embd, &h, self.vocab)
        }

        fn write_gguf(&self, path: &std::path::Path) {
            let (e, hd, n_head, n_kv) = (self.n_embd, self.hd, self.n_head, self.n_kv);
            let (n_ff, ffs, n_expert) = (self.n_ff, self.n_ff_shared, self.n_expert);
            let (val, convk) = (self.value_dim(), self.conv_k);
            let conv_dim = self.conv_dim();
            let meta: Vec<(&str, MetaValue)> = vec![
                (
                    "general.architecture",
                    MetaValue::String("qwen35moe".into()),
                ),
                (
                    "qwen35moe.block_count",
                    MetaValue::U32(self.layers.len() as u32),
                ),
                ("qwen35moe.context_length", MetaValue::U32(16)),
                ("qwen35moe.embedding_length", MetaValue::U32(e as u32)),
                ("qwen35moe.feed_forward_length", MetaValue::U32(ffs as u32)),
                (
                    "qwen35moe.expert_feed_forward_length",
                    MetaValue::U32(n_ff as u32),
                ),
                (
                    "qwen35moe.expert_shared_feed_forward_length",
                    MetaValue::U32(ffs as u32),
                ),
                ("qwen35moe.expert_count", MetaValue::U32(n_expert as u32)),
                (
                    "qwen35moe.expert_used_count",
                    MetaValue::U32(self.topk as u32),
                ),
                ("qwen35moe.expert_weights_norm", MetaValue::Bool(true)),
                (
                    "qwen35moe.attention.head_count",
                    MetaValue::U32(n_head as u32),
                ),
                (
                    "qwen35moe.attention.head_count_kv",
                    MetaValue::U32(n_kv as u32),
                ),
                ("qwen35moe.attention.key_length", MetaValue::U32(hd as u32)),
                (
                    "qwen35moe.attention.value_length",
                    MetaValue::U32(hd as u32),
                ),
                (
                    "qwen35moe.attention.layer_norm_rms_epsilon",
                    MetaValue::F32(self.eps),
                ),
                (
                    "qwen35moe.rope.dimension_count",
                    MetaValue::U32(self.rope_dim as u32),
                ),
                ("qwen35moe.rope.freq_base", MetaValue::F32(self.theta)),
                (
                    "qwen35moe.ssm.group_count",
                    MetaValue::U32(self.dn_k_heads as u32),
                ),
                (
                    "qwen35moe.ssm.time_step_rank",
                    MetaValue::U32(self.dn_v_heads as u32),
                ),
                (
                    "qwen35moe.ssm.state_size",
                    MetaValue::U32(self.dn_k_dim as u32),
                ),
                ("qwen35moe.ssm.inner_size", MetaValue::U32(val as u32)),
                ("qwen35moe.ssm.conv_kernel", MetaValue::U32(convk as u32)),
                ("qwen35moe.full_attention_interval", MetaValue::U32(4)),
                (
                    "tokenizer.ggml.tokens",
                    MetaValue::Array(
                        (0..self.vocab)
                            .map(|i| MetaValue::String(format!("t{i}")))
                            .collect(),
                    ),
                ),
            ];
            let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![e as u64, self.vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![e as u64],
                    self.out_norm.clone(),
                ),
            ];
            for (i, l) in self.layers.iter().enumerate() {
                let p = |n: &str| format!("blk.{i}.{n}");
                owned.push((p("attn_norm.weight"), vec![e as u64], l.attn_norm.clone()));
                if l.deltanet {
                    owned.push((
                        p("attn_qkv.weight"),
                        vec![e as u64, conv_dim as u64],
                        l.qkv.clone(),
                    ));
                    owned.push((
                        p("ssm_gate.weight"),
                        vec![e as u64, val as u64],
                        l.z.clone(),
                    ));
                    owned.push((
                        p("ssm_beta.weight"),
                        vec![e as u64, self.dn_v_heads as u64],
                        l.beta_w.clone(),
                    ));
                    owned.push((
                        p("ssm_alpha.weight"),
                        vec![e as u64, self.dn_v_heads as u64],
                        l.alpha_w.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d.weight"),
                        vec![convk as u64, conv_dim as u64],
                        l.conv.clone(),
                    ));
                    owned.push((
                        p("ssm_dt.bias"),
                        vec![self.dn_v_heads as u64],
                        l.dt_bias.clone(),
                    ));
                    owned.push((p("ssm_a"), vec![self.dn_v_heads as u64], l.ssm_a.clone()));
                    owned.push((
                        p("ssm_norm.weight"),
                        vec![self.dn_v_dim as u64],
                        l.dn_norm.clone(),
                    ));
                    owned.push((
                        p("ssm_out.weight"),
                        vec![val as u64, e as u64],
                        l.dn_out.clone(),
                    ));
                } else {
                    owned.push((
                        p("attn_q.weight"),
                        vec![e as u64, (n_head * 2 * hd) as u64],
                        l.wq.clone(),
                    ));
                    owned.push((
                        p("attn_k.weight"),
                        vec![e as u64, (n_kv * hd) as u64],
                        l.wk.clone(),
                    ));
                    owned.push((
                        p("attn_v.weight"),
                        vec![e as u64, (n_kv * hd) as u64],
                        l.wv.clone(),
                    ));
                    owned.push((
                        p("attn_output.weight"),
                        vec![(n_head * hd) as u64, e as u64],
                        l.wo.clone(),
                    ));
                    owned.push((p("attn_q_norm.weight"), vec![hd as u64], l.q_norm.clone()));
                    owned.push((p("attn_k_norm.weight"), vec![hd as u64], l.k_norm.clone()));
                }
                owned.push((p("ffn_norm.weight"), vec![e as u64], l.ffn_norm.clone()));
                owned.push((
                    p("ffn_gate_inp.weight"),
                    vec![e as u64, n_expert as u64],
                    l.router.clone(),
                ));
                owned.push((
                    p("ffn_gate_inp_shexp.weight"),
                    vec![e as u64, 1],
                    l.shared_gate.clone(),
                ));
                owned.push((
                    p("ffn_gate_exps.weight"),
                    vec![e as u64, n_ff as u64, n_expert as u64],
                    l.exp_gate.clone(),
                ));
                owned.push((
                    p("ffn_up_exps.weight"),
                    vec![e as u64, n_ff as u64, n_expert as u64],
                    l.exp_up.clone(),
                ));
                owned.push((
                    p("ffn_down_exps.weight"),
                    vec![n_ff as u64, e as u64, n_expert as u64],
                    l.exp_down.clone(),
                ));
                owned.push((
                    p("ffn_shexp_gate.weight"),
                    vec![e as u64, ffs as u64],
                    l.sh_gate.clone(),
                ));
                owned.push((
                    p("ffn_shexp_up.weight"),
                    vec![e as u64, ffs as u64],
                    l.sh_up.clone(),
                ));
                owned.push((
                    p("ffn_shexp_down.weight"),
                    vec![ffs as u64, e as u64],
                    l.sh_down.clone(),
                ));
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, d, v)| (n.as_str(), d.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn qwen36_gguf_matches_a_reference_forward() {
        let fixture = Qwen36Fixture::new();
        let path = std::env::temp_dir().join(format!("jxml-qwen36-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        assert_eq!(model.cfg.arch, "qwen35moe");
        assert_eq!(MoeConfig::rope_layout("qwen35moe"), RopeLayout::HalfSplit);
        assert_eq!(model.cfg.dn_k_heads, fixture.dn_k_heads);
        assert_eq!(model.cfg.dn_v_heads, fixture.dn_v_heads);
        assert_eq!(model.cfg.dn_k_dim, fixture.dn_k_dim);
        assert_eq!(model.cfg.dn_v_dim, fixture.dn_v_dim);
        assert_eq!(model.cfg.dn_conv_k, fixture.conv_k);
        assert!(model.layers[0].deltanet.is_some());
        assert!(model.layers[1].deltanet.is_none());
        assert_eq!(
            model.dn_rec[0].len(),
            fixture.dn_v_heads * fixture.dn_k_dim * fixture.dn_v_dim
        );
        assert_eq!(model.dn_rec[1].len(), 0);
        assert_eq!(
            model.conv[0].len(),
            fixture.conv_dim() * (fixture.conv_k - 1)
        );

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }
    /// One layer of the Kimi-K3 fixture: a KDA (linear) layer or an MLA one,
    /// both feeding a latent MoE, with AttnRes score weights.
    struct KimiLayer {
        mla: bool,
        attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        attn_sw: Vec<f32>,
        mlp_sw: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wg: Vec<f32>,
        wo: Vec<f32>,
        conv_q: Vec<f32>,
        conv_k: Vec<f32>,
        conv_v: Vec<f32>,
        f_a: Vec<f32>,
        f_b: Vec<f32>,
        beta_w: Vec<f32>,
        dt: Vec<f32>,
        ssm_a: Vec<f32>,
        kda_norm: Vec<f32>,
        q_a: Vec<f32>,
        q_a_norm: Vec<f32>,
        q_b: Vec<f32>,
        kv_a: Vec<f32>,
        kv_a_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        mla_o: Vec<f32>,
        mla_gate: Vec<f32>,
        router: Vec<f32>,
        router_bias: Vec<f32>,
        lat_down: Vec<f32>,
        lat_up: Vec<f32>,
        lat_norm: Vec<f32>,
        exp_gate: Vec<f32>,
        exp_up: Vec<f32>,
        exp_down: Vec<f32>,
        sh_gate: Vec<f32>,
        sh_up: Vec<f32>,
        sh_down: Vec<f32>,
    }

    /// A tiny Kimi-K3: one KDA layer, one MLA layer, AttnRes blocks of two
    /// layers, latent MoE with one shared expert everywhere.
    struct KimiFixture {
        e: usize,
        vocab: usize,
        n_layer: usize,
        nh: usize,
        hd: usize,
        k: usize,
        heads: usize,
        nope: usize,
        nrope: usize,
        vh: usize,
        kvl: usize,
        ql: usize,
        res_bs: usize,
        n_expert: usize,
        topk: usize,
        n_ff: usize,
        latent: usize,
        sh_ff: usize,
        b1: f32,
        b2: f32,
        gate_lb: f32,
        eps: f32,
        theta: f32,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        out_sw: Vec<f32>,
        layers: Vec<KimiLayer>,
    }

    impl KimiFixture {
        fn new() -> Self {
            let mut r = Lcg(0x2b17_9e4d);
            let (e, vocab, n_layer) = (8, 6, 2);
            let (nh, hd, k) = (2, 2, 2);
            let (heads, nope, nrope, vh, kvl, ql) = (2, 2, 2, 2, 2, 4);
            let (res_bs, n_expert, topk, n_ff, latent, sh_ff) = (2, 4, 2, 3, 3, 4);
            let width = nh * hd;
            let layers = (0..n_layer)
                .map(|li| KimiLayer {
                    mla: li % 2 == 1,
                    attn_norm: r.unit(e),
                    ffn_norm: r.unit(e),
                    attn_sw: r.vec(e, 1.0),
                    mlp_sw: r.vec(e, 1.0),
                    wq: r.vec(width * e, 1.0),
                    wk: r.vec(width * e, 1.0),
                    wv: r.vec(width * e, 1.0),
                    wg: r.vec(width * e, 1.0),
                    wo: r.vec(e * width, 1.0),
                    conv_q: r.vec(width * k, 1.0),
                    conv_k: r.vec(width * k, 1.0),
                    conv_v: r.vec(width * k, 1.0),
                    f_a: r.vec(hd * e, 1.0),
                    f_b: r.vec(width * hd, 1.0),
                    beta_w: r.vec(nh * e, 1.0),
                    dt: r.vec(width, 1.0),
                    // negative, as in a real GGUF where ssm_a = -A
                    ssm_a: r.vec(nh, 1.0).iter().map(|v| -v.abs() - 0.1).collect(),
                    kda_norm: r.unit(hd),
                    q_a: r.vec(ql * e, 1.0),
                    q_a_norm: r.unit(ql),
                    q_b: r.vec(heads * (nope + nrope) * ql, 1.0),
                    kv_a: r.vec((kvl + nrope) * e, 1.0),
                    kv_a_norm: r.unit(kvl),
                    k_b: r.vec(heads * kvl * nope, 1.0),
                    v_b: r.vec(heads * vh * kvl, 1.0),
                    mla_o: r.vec(e * heads * vh, 1.0),
                    mla_gate: r.vec(heads * vh * e, 1.0),
                    router: r.vec(n_expert * e, 1.0),
                    router_bias: r.vec(n_expert, 0.5),
                    lat_down: r.vec(latent * e, 1.0),
                    lat_up: r.vec(e * latent, 1.0),
                    lat_norm: r.unit(latent),
                    exp_gate: r.vec(n_expert * n_ff * latent, 1.0),
                    exp_up: r.vec(n_expert * n_ff * latent, 1.0),
                    exp_down: r.vec(n_expert * latent * n_ff, 1.0),
                    sh_gate: r.vec(sh_ff * e, 1.0),
                    sh_up: r.vec(sh_ff * e, 1.0),
                    sh_down: r.vec(e * sh_ff, 1.0),
                })
                .collect();
            KimiFixture {
                e,
                vocab,
                n_layer,
                nh,
                hd,
                k,
                heads,
                nope,
                nrope,
                vh,
                kvl,
                ql,
                res_bs,
                n_expert,
                topk,
                n_ff,
                latent,
                sh_ff,
                b1: 2.0,
                b2: 1.5,
                gate_lb: -5.0,
                eps: 1e-5,
                theta: 10_000.0,
                embd: r.vec(vocab * e, 1.0),
                out_norm: r.unit(e),
                out_sw: r.vec(e, 1.0),
                layers,
            }
        }

        /// AttnRes: softmax over the stored prefixes plus the live one, each
        /// scored by `dot(v, sw) / sqrt(mean(v^2) + eps)`.
        fn mix(&self, prefix: &[f32], bres: &[f32], nb: usize, sw: &[f32]) -> Vec<f32> {
            let d = prefix.len();
            let cand = |e: usize| -> &[f32] {
                if e < nb {
                    &bres[e * d..(e + 1) * d]
                } else {
                    prefix
                }
            };
            let mut sc = vec![0f32; nb + 1];
            for (e, s) in sc.iter_mut().enumerate() {
                let v = cand(e);
                let mut ms = 0f64;
                let mut dp = 0f64;
                for i in 0..d {
                    let x = v[i] as f64;
                    ms += x * x;
                    dp += x * sw[i] as f64;
                }
                *s = (dp / (ms / d as f64 + self.eps as f64).sqrt()) as f32;
            }
            softmax(&mut sc);
            let mut out = vec![0f32; d];
            for (e, &s) in sc.iter().enumerate() {
                let v = cand(e);
                for i in 0..d {
                    out[i] += s * v[i];
                }
            }
            out
        }

        #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
        fn kda(
            &self,
            l: &KimiLayer,
            rec: &mut [f32],
            rq: &mut [f32],
            rk: &mut [f32],
            rv: &mut [f32],
            h: &[f32],
        ) -> Vec<f32> {
            let (hd, nh, k) = (self.hd, self.nh, self.k);
            let width = nh * hd;
            let mut q = matvec(&l.wq, h, width);
            let mut kx = matvec(&l.wk, h, width);
            let mut v = matvec(&l.wv, h, width);
            let gp = matvec(&l.wg, h, width);
            let t1 = matvec(&l.f_a, h, hd);
            let graw = matvec(&l.f_b, &t1, width);
            let braw = matvec(&l.beta_w, h, nh);
            let conv = |taps: &[f32], vec: &mut [f32], ring: &mut [f32]| {
                for d in 0..width {
                    let win = &mut ring[d * k..(d + 1) * k];
                    win.rotate_left(1);
                    win[k - 1] = vec[d];
                    let mut acc = 0f32;
                    for j in 0..k {
                        acc += taps[d * k + j] * win[j];
                    }
                    vec[d] = silu(acc);
                }
            };
            conv(&l.conv_q, &mut q, rq);
            conv(&l.conv_k, &mut kx, rk);
            conv(&l.conv_v, &mut v, rv);
            let qscale = 1.0 / (hd as f32).sqrt();
            let mut on = vec![0f32; width];
            for hh in 0..nh {
                let o = hh * hd;
                let (mut sq, mut sk) = (0f32, 0f32);
                for i in 0..hd {
                    sq += q[o + i] * q[o + i];
                    sk += kx[o + i] * kx[o + i];
                }
                sq = 1.0 / (sq + 1e-6).sqrt();
                sk = 1.0 / (sk + 1e-6).sqrt();
                let qn: Vec<f32> = (0..hd).map(|i| q[o + i] * sq * qscale).collect();
                let kn: Vec<f32> = (0..hd).map(|i| kx[o + i] * sk).collect();
                let alpha: Vec<f32> = (0..hd)
                    .map(|i| {
                        // GGUF stores ssm_a = -A, and the decay uses A
                        (self.gate_lb * sigmoid(-l.ssm_a[hh] * (graw[o + i] + l.dt[o + i]))).exp()
                    })
                    .collect();
                let beta = sigmoid(braw[hh]);
                let s = &mut rec[hh * hd * hd..(hh + 1) * hd * hd];
                let mut ks = vec![0f32; hd];
                for i in 0..hd {
                    for j in 0..hd {
                        s[i * hd + j] *= alpha[i];
                        ks[j] += kn[i] * s[i * hd + j];
                    }
                }
                let vt: Vec<f32> = (0..hd).map(|j| (v[o + j] - ks[j]) * beta).collect();
                let mut oh = vec![0f32; hd];
                for i in 0..hd {
                    for j in 0..hd {
                        s[i * hd + j] += kn[i] * vt[j];
                        oh[j] += qn[i] * s[i * hd + j];
                    }
                }
                let ms: f64 = oh.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let rr = 1.0 / (((ms / hd as f64) as f32) + self.eps).sqrt();
                for j in 0..hd {
                    on[o + j] = oh[j] * rr * l.kda_norm[j] * sigmoid(gp[o + j]);
                }
            }
            matvec(&l.wo, &on, self.e)
        }

        #[allow(clippy::needless_range_loop)]
        fn mla(
            &self,
            l: &KimiLayer,
            kv: &mut (Vec<f32>, Vec<f32>),
            h: &[f32],
            pos: usize,
        ) -> Vec<f32> {
            let (heads, nope, nrope, vh, kvl) =
                (self.heads, self.nope, self.nrope, self.vh, self.kvl);
            let qk_head = nope + nrope;
            let scale = 1.0 / (qk_head as f32).sqrt();
            let qr = rmsnorm(&matvec(&l.q_a, h, self.ql), &l.q_a_norm, self.eps);
            let q = matvec(&l.q_b, &qr, heads * qk_head);
            let comp = matvec(&l.kv_a, h, kvl + nrope);
            let lat = rmsnorm(&comp[..kvl], &l.kv_a_norm, self.eps);
            kv.0[pos * kvl..(pos + 1) * kvl].copy_from_slice(&lat);
            kv.1[pos * nrope..(pos + 1) * nrope].copy_from_slice(&comp[kvl..]);
            let gv = matvec(&l.mla_gate, h, heads * vh);
            let mut attn = vec![0f32; heads * vh];
            for hh in 0..heads {
                let qb = &q[hh * qk_head..(hh + 1) * qk_head];
                let mut qabs = vec![0f32; kvl];
                for d in 0..nope {
                    for r in 0..kvl {
                        qabs[r] += qb[d] * l.k_b[(hh * kvl + r) * nope + d];
                    }
                }
                let qrope = &qb[nope..];
                let mut scores = vec![0f32; pos + 1];
                for (t, s) in scores.iter_mut().enumerate() {
                    let lt = &kv.0[t * kvl..(t + 1) * kvl];
                    let rt = &kv.1[t * nrope..(t + 1) * nrope];
                    *s = (dot(&qabs, lt) + dot(qrope, rt)) * scale;
                }
                softmax(&mut scores);
                let mut clat = vec![0f32; kvl];
                for (t, &w) in scores.iter().enumerate() {
                    for c in 0..kvl {
                        clat[c] += w * kv.0[t * kvl + c];
                    }
                }
                for j in 0..vh {
                    let row = &l.v_b[(hh * vh + j) * kvl..(hh * vh + j + 1) * kvl];
                    attn[hh * vh + j] = dot(row, &clat) * sigmoid(gv[hh * vh + j]);
                }
            }
            matvec(&l.mla_o, &attn, self.e)
        }

        #[allow(clippy::needless_range_loop)]
        fn moe(&self, l: &KimiLayer, h: &[f32]) -> Vec<f32> {
            let mut logits = matvec(&l.router, h, self.n_expert);
            for s in logits.iter_mut() {
                *s = sigmoid(*s);
            }
            let mut order: Vec<usize> = (0..self.n_expert).collect();
            order.sort_unstable_by(|&a, &c| {
                (logits[c] + l.router_bias[c]).total_cmp(&(logits[a] + l.router_bias[a]))
            });
            let top = &order[..self.topk];
            let wsum: f32 = top.iter().map(|&e| logits[e]).sum();
            let z = matvec(&l.lat_down, h, self.latent);
            let mut u = vec![0f32; self.latent];
            for &e in top {
                let gate = matvec(
                    &l.exp_gate[e * self.n_ff * self.latent..(e + 1) * self.n_ff * self.latent],
                    &z,
                    self.n_ff,
                );
                let up = matvec(
                    &l.exp_up[e * self.n_ff * self.latent..(e + 1) * self.n_ff * self.latent],
                    &z,
                    self.n_ff,
                );
                let act: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &x)| situ_gate(g, x, self.b1, self.b2))
                    .collect();
                let down = matvec(
                    &l.exp_down[e * self.latent * self.n_ff..(e + 1) * self.latent * self.n_ff],
                    &act,
                    self.latent,
                );
                for j in 0..self.latent {
                    u[j] += logits[e] / wsum * down[j];
                }
            }
            let un = rmsnorm(&u, &l.lat_norm, self.eps);
            let mut out = matvec(&l.lat_up, &un, self.e);
            let sg = matvec(&l.sh_gate, h, self.sh_ff);
            let su = matvec(&l.sh_up, h, self.sh_ff);
            let sact: Vec<f32> = sg
                .iter()
                .zip(&su)
                .map(|(&g, &x)| situ_gate(g, x, self.b1, self.b2))
                .collect();
            let sd = matvec(&l.sh_down, &sact, self.e);
            for (o, &s) in out.iter_mut().zip(&sd) {
                *o += s;
            }
            out
        }

        #[allow(clippy::needless_range_loop)]
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let d = self.e;
            let batch = tokens.len();
            let n_ctx = 16;
            let nbmax = self.n_layer.div_ceil(self.res_bs);
            let stride = nbmax * d;
            let mut bres = vec![0f32; batch * stride];
            let mut nb = 0usize;
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| self.embd[t as usize * d..(t as usize + 1) * d].to_vec())
                .collect();
            let mut kv: Vec<(Vec<f32>, Vec<f32>)> = self
                .layers
                .iter()
                .map(|l| {
                    if l.mla {
                        (vec![0f32; n_ctx * self.kvl], vec![0f32; n_ctx * self.nrope])
                    } else {
                        (Vec::new(), Vec::new())
                    }
                })
                .collect();
            let mut rec: Vec<Vec<f32>> = self
                .layers
                .iter()
                .map(|l| {
                    if l.mla {
                        Vec::new()
                    } else {
                        vec![0f32; self.nh * self.hd * self.hd]
                    }
                })
                .collect();
            let mut ring: Vec<[Vec<f32>; 3]> = self
                .layers
                .iter()
                .map(|l| {
                    if l.mla {
                        [Vec::new(), Vec::new(), Vec::new()]
                    } else {
                        let n = self.nh * self.hd * self.k;
                        [vec![0f32; n], vec![0f32; n], vec![0f32; n]]
                    }
                })
                .collect();
            for (li, l) in self.layers.iter().enumerate() {
                let snap = li % self.res_bs == 0;
                let mut inp = vec![vec![0f32; d]; batch];
                for b in 0..batch {
                    inp[b] = if nb > 0 {
                        self.mix(
                            &x[b],
                            &bres[b * stride..b * stride + nb * d],
                            nb,
                            &l.attn_sw,
                        )
                    } else {
                        x[b].clone()
                    };
                    if snap {
                        bres[b * stride + nb * d..b * stride + (nb + 1) * d].copy_from_slice(&x[b]);
                    }
                }
                let have_prefix = !snap;
                if snap {
                    nb += 1;
                }
                for b in 0..batch {
                    let nrm = rmsnorm(&inp[b], &l.attn_norm, self.eps);
                    let att = if l.mla {
                        self.mla(l, &mut kv[li], &nrm, b)
                    } else {
                        let [rq, rk, rv] = &mut ring[li];
                        self.kda(l, &mut rec[li], rq, rk, rv, &nrm)
                    };
                    if have_prefix {
                        for (xi, &a) in x[b].iter_mut().zip(&att) {
                            *xi += a;
                        }
                    } else {
                        x[b].copy_from_slice(&att);
                    }
                }
                for b in 0..batch {
                    let mix =
                        self.mix(&x[b], &bres[b * stride..b * stride + nb * d], nb, &l.mlp_sw);
                    let nrm = rmsnorm(&mix, &l.ffn_norm, self.eps);
                    let mlp = self.moe(l, &nrm);
                    for (xi, &m) in x[b].iter_mut().zip(&mlp) {
                        *xi += m;
                    }
                }
            }
            let last = batch - 1;
            let mix = self.mix(
                &x[last],
                &bres[last * stride..last * stride + nb * d],
                nb,
                &self.out_sw,
            );
            let h = rmsnorm(&mix, &self.out_norm, self.eps);
            matvec(&self.embd, &h, self.vocab)
        }

        fn write_gguf(&self, path: &std::path::Path) {
            let (e, vocab) = (self.e, self.vocab);
            let (nh, hd, k) = (self.nh, self.hd, self.k);
            let width = nh * hd;
            let (heads, nope, nrope, vh, kvl, ql) = (
                self.heads, self.nope, self.nrope, self.vh, self.kvl, self.ql,
            );
            let qk_head = nope + nrope;
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", MetaValue::String("kimi-k3".into())),
                ("kimi-k3.context_length", MetaValue::U32(16)),
                ("kimi-k3.embedding_length", MetaValue::U32(e as u32)),
                ("kimi-k3.block_count", MetaValue::U32(self.n_layer as u32)),
                (
                    "kimi-k3.feed_forward_length",
                    MetaValue::U32(self.sh_ff as u32),
                ),
                ("kimi-k3.expert_count", MetaValue::U32(self.n_expert as u32)),
                (
                    "kimi-k3.expert_used_count",
                    MetaValue::U32(self.topk as u32),
                ),
                (
                    "kimi-k3.expert_feed_forward_length",
                    MetaValue::U32(self.n_ff as u32),
                ),
                ("kimi-k3.attention.head_count", MetaValue::U32(heads as u32)),
                (
                    "kimi-k3.attention.key_length",
                    MetaValue::U32(qk_head as u32),
                ),
                (
                    "kimi-k3.attention.key_length_mla",
                    MetaValue::U32(qk_head as u32),
                ),
                (
                    "kimi-k3.attention.value_length_mla",
                    MetaValue::U32(vh as u32),
                ),
                ("kimi-k3.attention.kv_lora_rank", MetaValue::U32(kvl as u32)),
                ("kimi-k3.rope.dimension_count", MetaValue::U32(nrope as u32)),
                ("kimi-k3.rope.freq_base", MetaValue::F32(self.theta)),
                (
                    "kimi-k3.attention.layer_norm_rms_epsilon",
                    MetaValue::F32(self.eps),
                ),
                ("kimi-k3.linear_attn.head_count", MetaValue::U32(nh as u32)),
                ("kimi-k3.linear_attn.head_dim", MetaValue::U32(hd as u32)),
                ("kimi-k3.linear_attn.conv_kernel", MetaValue::U32(k as u32)),
                (
                    "kimi-k3.linear_attn.gate_lower_bound",
                    MetaValue::F32(self.gate_lb),
                ),
                (
                    "kimi-k3.attn_res_block_size",
                    MetaValue::U32(self.res_bs as u32),
                ),
                ("kimi-k3.activation_situ_beta", MetaValue::F32(self.b1)),
                (
                    "kimi-k3.activation_situ_linear_beta",
                    MetaValue::F32(self.b2),
                ),
                (
                    "tokenizer.ggml.tokens",
                    MetaValue::Array(
                        (0..vocab)
                            .map(|i| MetaValue::String(format!("t{i}")))
                            .collect(),
                    ),
                ),
            ];
            let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![e as u64, vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![e as u64],
                    self.out_norm.clone(),
                ),
                (
                    "output_res_score.weight".into(),
                    vec![e as u64],
                    self.out_sw.clone(),
                ),
            ];
            for (i, l) in self.layers.iter().enumerate() {
                let p = |n: &str| format!("blk.{i}.{n}");
                owned.push((p("attn_norm.weight"), vec![e as u64], l.attn_norm.clone()));
                owned.push((p("ffn_norm.weight"), vec![e as u64], l.ffn_norm.clone()));
                owned.push((
                    p("attn_res_score.weight"),
                    vec![e as u64],
                    l.attn_sw.clone(),
                ));
                owned.push((p("ffn_res_score.weight"), vec![e as u64], l.mlp_sw.clone()));
                if l.mla {
                    owned.push((
                        p("attn_q_a.weight"),
                        vec![e as u64, ql as u64],
                        l.q_a.clone(),
                    ));
                    owned.push((
                        p("attn_q_a_norm.weight"),
                        vec![ql as u64],
                        l.q_a_norm.clone(),
                    ));
                    owned.push((
                        p("attn_q_b.weight"),
                        vec![ql as u64, (heads * qk_head) as u64],
                        l.q_b.clone(),
                    ));
                    owned.push((
                        p("attn_kv_a_mqa.weight"),
                        vec![e as u64, (kvl + nrope) as u64],
                        l.kv_a.clone(),
                    ));
                    owned.push((
                        p("attn_kv_a_norm.weight"),
                        vec![kvl as u64],
                        l.kv_a_norm.clone(),
                    ));
                    owned.push((
                        p("attn_k_b.weight"),
                        vec![nope as u64, (heads * kvl) as u64],
                        l.k_b.clone(),
                    ));
                    owned.push((
                        p("attn_v_b.weight"),
                        vec![kvl as u64, (heads * vh) as u64],
                        l.v_b.clone(),
                    ));
                    owned.push((
                        p("attn_output.weight"),
                        vec![(heads * vh) as u64, e as u64],
                        l.mla_o.clone(),
                    ));
                    owned.push((
                        p("attn_gate.weight"),
                        vec![e as u64, (heads * vh) as u64],
                        l.mla_gate.clone(),
                    ));
                } else {
                    owned.push((
                        p("attn_q.weight"),
                        vec![e as u64, width as u64],
                        l.wq.clone(),
                    ));
                    owned.push((
                        p("attn_k.weight"),
                        vec![e as u64, width as u64],
                        l.wk.clone(),
                    ));
                    owned.push((
                        p("attn_v.weight"),
                        vec![e as u64, width as u64],
                        l.wv.clone(),
                    ));
                    owned.push((
                        p("ssm_g.weight"),
                        vec![e as u64, width as u64],
                        l.wg.clone(),
                    ));
                    owned.push((
                        p("attn_output.weight"),
                        vec![width as u64, e as u64],
                        l.wo.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d_q.weight"),
                        vec![k as u64, width as u64],
                        l.conv_q.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d_k.weight"),
                        vec![k as u64, width as u64],
                        l.conv_k.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d_v.weight"),
                        vec![k as u64, width as u64],
                        l.conv_v.clone(),
                    ));
                    owned.push((
                        p("ssm_f_a.weight"),
                        vec![e as u64, hd as u64],
                        l.f_a.clone(),
                    ));
                    owned.push((
                        p("ssm_f_b.weight"),
                        vec![hd as u64, width as u64],
                        l.f_b.clone(),
                    ));
                    owned.push((
                        p("ssm_beta.weight"),
                        vec![e as u64, nh as u64],
                        l.beta_w.clone(),
                    ));
                    owned.push((p("ssm_dt.bias"), vec![width as u64], l.dt.clone()));
                    owned.push((p("ssm_a"), vec![nh as u64], l.ssm_a.clone()));
                    owned.push((p("ssm_norm.weight"), vec![hd as u64], l.kda_norm.clone()));
                }
                owned.push((
                    p("ffn_gate_inp.weight"),
                    vec![e as u64, self.n_expert as u64],
                    l.router.clone(),
                ));
                owned.push((
                    p("exp_probs_b.bias"),
                    vec![self.n_expert as u64],
                    l.router_bias.clone(),
                ));
                owned.push((
                    p("ffn_latent_down.weight"),
                    vec![e as u64, self.latent as u64],
                    l.lat_down.clone(),
                ));
                owned.push((
                    p("ffn_latent_up.weight"),
                    vec![self.latent as u64, e as u64],
                    l.lat_up.clone(),
                ));
                owned.push((
                    p("ffn_routed_norm.weight"),
                    vec![self.latent as u64],
                    l.lat_norm.clone(),
                ));
                owned.push((
                    p("ffn_gate_exps.weight"),
                    vec![self.latent as u64, self.n_ff as u64, self.n_expert as u64],
                    l.exp_gate.clone(),
                ));
                owned.push((
                    p("ffn_up_exps.weight"),
                    vec![self.latent as u64, self.n_ff as u64, self.n_expert as u64],
                    l.exp_up.clone(),
                ));
                owned.push((
                    p("ffn_down_exps.weight"),
                    vec![self.n_ff as u64, self.latent as u64, self.n_expert as u64],
                    l.exp_down.clone(),
                ));
                owned.push((
                    p("ffn_gate_shexp.weight"),
                    vec![e as u64, self.sh_ff as u64],
                    l.sh_gate.clone(),
                ));
                owned.push((
                    p("ffn_up_shexp.weight"),
                    vec![e as u64, self.sh_ff as u64],
                    l.sh_up.clone(),
                ));
                owned.push((
                    p("ffn_down_shexp.weight"),
                    vec![self.sh_ff as u64, e as u64],
                    l.sh_down.clone(),
                ));
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, d, v)| (n.as_str(), d.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn kimi_k3_gguf_matches_a_reference_forward() {
        let fixture = KimiFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-kimi-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();

        assert_eq!(model.cfg.arch, "kimi-k3");
        assert_eq!(MoeConfig::rope_layout("kimi-k3"), RopeLayout::HalfSplit);
        assert_eq!(model.cfg.kda_heads, fixture.nh);
        assert_eq!(model.cfg.kda_hd, fixture.hd);
        assert_eq!(model.cfg.kda_conv_k, fixture.k);
        assert_eq!(model.cfg.res_bs, fixture.res_bs);
        assert_eq!(model.cfg.gate_lb, fixture.gate_lb);
        assert_eq!(model.cfg.situ, Some((fixture.b1, fixture.b2)));
        assert!(model.cfg.is_moe());
        assert!(model.layers[0].kda.is_some());
        assert!(model.layers[0].mla.is_none());
        assert!(model.layers[1].mla.is_some());
        assert!(model.layers[1].mla.as_ref().unwrap().gate.is_some());
        assert!(model.out_sw.is_some());
        assert!(model.kv[0].0.is_empty());
        assert_eq!(model.kv[1].0.len(), 16 * fixture.kvl);
        assert_eq!(model.dn_rec[0].len(), fixture.nh * fixture.hd * fixture.hd);
        assert_eq!(model.dn_rec[1].len(), 0);
        assert_eq!(model.conv[0].len(), 3 * fixture.nh * fixture.hd * fixture.k);
        assert_eq!(model.conv[1].len(), 0);

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    /// MiMo's rotate-half rope: pairs `(i, i + dim/2)` over the first `dim`
    /// elements of a head.
    fn rope_half_dim(x: &mut [f32], pos: usize, theta: f32, dim: usize) {
        let half = dim / 2;
        for i in 0..half {
            let inv = 1.0 / theta.powf((2 * i) as f32 / dim as f32);
            let (s, c) = (inv * pos as f32).sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }

    /// One attention geometry of the MiMo fixture: MiMo's full and sliding
    /// layers are shaped differently, so each kind carries its own head
    /// counts, widths, rope length, theta, window and sinks.
    struct MimoKind {
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        v_dim: usize,
        rope_dim: usize,
        theta: f32,
        window: Option<usize>,
        sinks: Option<Vec<f32>>,
    }

    struct MimoLayer {
        kind: usize,
        attn_norm: Vec<f32>,
        /// fused `[Q|K|V]` projection: `heads*hd + kv*hd + kv*vd` rows, `n_embd` wide
        qkv: Vec<f32>,
        wo: Vec<f32>,
        ffn_norm: Vec<f32>,
        /// dense FFN (gate, up, down) of a non-MoE layer
        dense: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        router: Option<Vec<f32>>,
        bias: Vec<f32>,
        experts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    }

    /// A tiny MiMo-V2: a hybrid stack whose full layers have fewer, wider heads
    /// with sinks, while its sliding layer has more, narrower heads, one kv head
    /// and a window. Every qkv is fused, the first layer is dense and the rest
    /// route with a sigmoid gate, a selection bias, top-k renormalization and a
    /// routed scale.
    struct MimoFixture {
        n_embd: usize,
        vocab: usize,
        n_expert: usize,
        topk: usize,
        ff_exp: usize,
        ff_dense: usize,
        eps: f32,
        v_scale: f32,
        route_scale: f32,
        kinds: Vec<MimoKind>,
        pattern: Vec<usize>,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<MimoLayer>,
    }

    impl MimoFixture {
        fn new() -> Self {
            let (n_embd, vocab) = (16usize, 8usize);
            let (n_expert, topk) = (3usize, 2usize);
            let (ff_exp, ff_dense) = (6usize, 8usize);
            let mut r = Lcg(0x5eed_11a6);
            let kinds = vec![
                // full attention: two wide heads, a long rope, sinks
                MimoKind {
                    heads: 2,
                    kv_heads: 2,
                    head_dim: 4,
                    v_dim: 4,
                    rope_dim: 4,
                    theta: 10_000.0,
                    window: None,
                    sinks: Some(r.vec(2, 0.4)),
                },
                // sliding window: four narrow heads over one kv head
                MimoKind {
                    heads: 4,
                    kv_heads: 1,
                    head_dim: 4,
                    v_dim: 2,
                    rope_dim: 2,
                    theta: 1_000.0,
                    window: Some(2),
                    sinks: None,
                },
            ];
            let pattern = vec![0usize, 1, 0];
            let mut layers = Vec::new();
            for (l, &kind) in pattern.iter().enumerate() {
                let k = &kinds[kind];
                let q = k.heads * k.head_dim;
                let kd = k.kv_heads * k.head_dim;
                let v = k.kv_heads * k.v_dim;
                let moe = l > 0;
                layers.push(MimoLayer {
                    kind,
                    attn_norm: r.unit(n_embd),
                    qkv: r.vec((q + kd + v) * n_embd, 0.4),
                    wo: r.vec(n_embd * k.heads * k.v_dim, 0.4),
                    ffn_norm: r.unit(n_embd),
                    dense: (!moe).then(|| {
                        (
                            r.vec(ff_dense * n_embd, 0.4),
                            r.vec(ff_dense * n_embd, 0.4),
                            r.vec(n_embd * ff_dense, 0.4),
                        )
                    }),
                    router: moe.then(|| r.vec(n_expert * n_embd, 0.5)),
                    bias: if moe {
                        r.vec(n_expert, 0.4)
                    } else {
                        Vec::new()
                    },
                    experts: if moe {
                        (0..n_expert)
                            .map(|_| {
                                (
                                    r.vec(ff_exp * n_embd, 0.4),
                                    r.vec(ff_exp * n_embd, 0.4),
                                    r.vec(n_embd * ff_exp, 0.4),
                                )
                            })
                            .collect()
                    } else {
                        Vec::new()
                    },
                });
            }
            Self {
                n_embd,
                vocab,
                n_expert,
                topk,
                ff_exp,
                ff_dense,
                eps: 1e-5,
                v_scale: 0.5,
                route_scale: 2.5,
                kinds,
                pattern,
                embd: r.vec(vocab * n_embd, 0.4),
                out_norm: r.unit(n_embd),
                layers,
            }
        }

        /// Naive single-token forward written from `mimo.c`'s maths.
        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (e, eps) = (self.n_embd, self.eps);
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| self.embd[t as usize * e..(t as usize + 1) * e].to_vec())
                .collect();
            for layer in &self.layers {
                let k = &self.kinds[layer.kind];
                let (nh, nkv, hd, vd) = (k.heads, k.kv_heads, k.head_dim, k.v_dim);
                let (group, q_dim, kv_dim, v_dim) = (nh / nkv, nh * hd, nkv * hd, nkv * vd);
                let mut keys: Vec<Vec<f32>> = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                for (pos, cur) in x.iter_mut().enumerate() {
                    let h = rmsnorm(cur, &layer.attn_norm, eps);
                    let qkv = matvec(&layer.qkv, &h, q_dim + kv_dim + v_dim);
                    let mut q = qkv[..q_dim].to_vec();
                    let mut kk = qkv[q_dim..q_dim + kv_dim].to_vec();
                    let mut v = qkv[q_dim + kv_dim..].to_vec();
                    for hh in 0..nh {
                        rope_half_dim(&mut q[hh * hd..(hh + 1) * hd], pos, k.theta, k.rope_dim);
                    }
                    for hh in 0..nkv {
                        rope_half_dim(&mut kk[hh * hd..(hh + 1) * hd], pos, k.theta, k.rope_dim);
                    }
                    for vi in &mut v {
                        *vi *= self.v_scale;
                    }
                    keys.push(kk);
                    vals.push(v);
                    let n_pos = pos + 1;
                    let lo = k.window.map_or(0, |w| n_pos.saturating_sub(w));
                    let mut attn = vec![0f32; nh * vd];
                    for hh in 0..nh {
                        let kvh = hh / group;
                        let qh = &q[hh * hd..(hh + 1) * hd];
                        let mut scores: Vec<f32> = (lo..n_pos)
                            .map(|t| {
                                dot(qh, &keys[t][kvh * hd..(kvh + 1) * hd]) / (hd as f32).sqrt()
                            })
                            .collect();
                        // the sink only enters the softmax denominator
                        if let Some(s) = &k.sinks {
                            scores.push(s[hh]);
                        }
                        softmax(&mut scores);
                        for (i, t) in (lo..n_pos).enumerate() {
                            for j in 0..vd {
                                attn[hh * vd + j] += scores[i] * vals[t][kvh * vd + j];
                            }
                        }
                    }
                    let o = matvec(&layer.wo, &attn, e);
                    for (xi, oi) in cur.iter_mut().zip(&o) {
                        *xi += oi;
                    }

                    let h2 = rmsnorm(cur, &layer.ffn_norm, eps);
                    let ff = match &layer.dense {
                        Some((wg, wu, wd)) => {
                            let g = matvec(wg, &h2, self.ff_dense);
                            let u = matvec(wu, &h2, self.ff_dense);
                            let gu: Vec<f32> =
                                g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                            matvec(wd, &gu, e)
                        }
                        None => {
                            let scores: Vec<f32> =
                                matvec(layer.router.as_ref().unwrap(), &h2, self.n_expert)
                                    .iter()
                                    .map(|&s| sigmoid(s))
                                    .collect();
                            // the bias only ranks the experts, the weights
                            // stay the raw scores
                            let rank = |i: usize| scores[i] + layer.bias[i];
                            let mut order: Vec<usize> = (0..self.n_expert).collect();
                            order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
                            let top = &order[..self.topk];
                            let wsum: f32 = top.iter().map(|&i| scores[i]).sum();
                            let mut moe = vec![0f32; e];
                            for &i in top {
                                let (wg, wu, wd) = &layer.experts[i];
                                let g = matvec(wg, &h2, self.ff_exp);
                                let u = matvec(wu, &h2, self.ff_exp);
                                let gu: Vec<f32> =
                                    g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                                let w = self.route_scale * scores[i] / wsum;
                                for (m, d) in moe.iter_mut().zip(matvec(wd, &gu, e)) {
                                    *m += w * d;
                                }
                            }
                            moe
                        }
                    };
                    for (xi, f) in cur.iter_mut().zip(&ff) {
                        *xi += f;
                    }
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, eps);
            matvec(&self.embd, &h, self.vocab)
        }

        /// Write the model as a GGUF, with no `output.weight` (tied embeddings).
        fn write_gguf(&self, path: &std::path::Path) {
            use MetaValue::{Array, Bool, String as MString, F32, U32};
            let e = self.n_embd;
            let per_layer = |f: &dyn Fn(&MimoKind) -> MetaValue| {
                Array(self.pattern.iter().map(|&k| f(&self.kinds[k])).collect())
            };
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", MString("mimo2".into())),
                ("mimo2.context_length", U32(16)),
                ("mimo2.embedding_length", U32(e as u32)),
                ("mimo2.block_count", U32(self.layers.len() as u32)),
                ("mimo2.feed_forward_length", U32(self.ff_dense as u32)),
                ("mimo2.expert_feed_forward_length", U32(self.ff_exp as u32)),
                ("mimo2.expert_count", U32(self.n_expert as u32)),
                ("mimo2.expert_used_count", U32(self.topk as u32)),
                (
                    "mimo2.attention.head_count",
                    per_layer(&|k| U32(k.heads as u32)),
                ),
                (
                    "mimo2.attention.head_count_kv",
                    per_layer(&|k| U32(k.kv_heads as u32)),
                ),
                (
                    "mimo2.attention.key_length",
                    per_layer(&|k| U32(k.head_dim as u32)),
                ),
                (
                    "mimo2.attention.value_length",
                    per_layer(&|k| U32(k.v_dim as u32)),
                ),
                ("mimo2.attention.value_scale", F32(self.v_scale)),
                ("mimo2.attention.layer_norm_rms_epsilon", F32(self.eps)),
                (
                    "mimo2.attention.sliding_window",
                    per_layer(&|k| U32(k.window.unwrap_or(0) as u32)),
                ),
                (
                    "mimo2.attention.sliding_window_pattern",
                    per_layer(&|k| Bool(k.window.is_some())),
                ),
                (
                    "mimo2.rope.dimension_count",
                    per_layer(&|k| U32(k.rope_dim as u32)),
                ),
                ("mimo2.rope.freq_base", F32(10_000.0)),
                ("mimo2.rope.freq_base_swa", F32(1_000.0)),
                ("mimo2.expert_gating_func", U32(2)),
                ("mimo2.expert_weights_norm", Bool(true)),
                ("mimo2.expert_weights_scale", F32(self.route_scale)),
                (
                    "tokenizer.ggml.tokens",
                    Array((0..self.vocab).map(|i| MString(format!("t{i}"))).collect()),
                ),
            ];
            let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![e as u64, self.vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![e as u64],
                    self.out_norm.clone(),
                ),
            ];
            for (l, layer) in self.layers.iter().enumerate() {
                let k = &self.kinds[layer.kind];
                let p = |n: &str| format!("blk.{l}.{n}");
                let q = (k.heads * k.head_dim) as u64;
                let kd = (k.kv_heads * k.head_dim) as u64;
                let v = (k.kv_heads * k.v_dim) as u64;
                owned.push((
                    p("attn_norm.weight"),
                    vec![e as u64],
                    layer.attn_norm.clone(),
                ));
                owned.push((
                    p("attn_qkv.weight"),
                    vec![e as u64, q + kd + v],
                    layer.qkv.clone(),
                ));
                owned.push((
                    p("attn_output.weight"),
                    vec![k.heads as u64 * k.v_dim as u64, e as u64],
                    layer.wo.clone(),
                ));
                if let Some(s) = &k.sinks {
                    owned.push((p("attn_sinks.weight"), vec![k.heads as u64], s.clone()));
                }
                owned.push((p("ffn_norm.weight"), vec![e as u64], layer.ffn_norm.clone()));
                match &layer.dense {
                    Some((wg, wu, wd)) => {
                        owned.push((
                            p("ffn_gate.weight"),
                            vec![e as u64, self.ff_dense as u64],
                            wg.clone(),
                        ));
                        owned.push((
                            p("ffn_up.weight"),
                            vec![e as u64, self.ff_dense as u64],
                            wu.clone(),
                        ));
                        owned.push((
                            p("ffn_down.weight"),
                            vec![self.ff_dense as u64, e as u64],
                            wd.clone(),
                        ));
                    }
                    None => {
                        let (ne, fe) = (self.n_expert, self.ff_exp);
                        owned.push((
                            p("ffn_gate_inp.weight"),
                            vec![e as u64, ne as u64],
                            layer.router.clone().unwrap(),
                        ));
                        owned.push((p("exp_probs_b.bias"), vec![ne as u64], layer.bias.clone()));
                        let mut eg = Vec::with_capacity(ne * fe * e);
                        let mut eu = Vec::with_capacity(ne * fe * e);
                        let mut ed = Vec::with_capacity(ne * e * fe);
                        for (wg, wu, wd) in &layer.experts {
                            eg.extend_from_slice(wg);
                            eu.extend_from_slice(wu);
                            ed.extend_from_slice(wd);
                        }
                        owned.push((
                            p("ffn_gate_exps.weight"),
                            vec![e as u64, fe as u64, ne as u64],
                            eg,
                        ));
                        owned.push((
                            p("ffn_up_exps.weight"),
                            vec![e as u64, fe as u64, ne as u64],
                            eu,
                        ));
                        owned.push((
                            p("ffn_down_exps.weight"),
                            vec![fe as u64, e as u64, ne as u64],
                            ed,
                        ));
                    }
                }
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, d, v)| (n.as_str(), d.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    #[test]
    fn mimo2_gguf_matches_a_reference_forward() {
        let fixture = MimoFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-mimo2-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4, 2])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();
        let cfg = &model.cfg;

        assert_eq!(cfg.arch, "mimo2");
        assert_eq!(MoeConfig::rope_layout("mimo2"), RopeLayout::HalfSplit);
        assert_eq!(cfg.v_head_dim, 4);
        assert!(cfg.is_moe() && cfg.router_sigmoid && cfg.norm_topk);
        assert_eq!(cfg.routed_scale, fixture.route_scale);

        // each layer carries its own geometry: the full layers have two heads
        // with sinks, the sliding one four narrow heads inside a window
        let full = &fixture.kinds[0];
        let win = &fixture.kinds[1];
        let geom = |k: &MimoKind| {
            Some(AttnGeom {
                n_head: k.heads,
                n_head_kv: k.kv_heads,
                head_dim: k.head_dim,
                v_head_dim: k.v_dim,
                v_scale: fixture.v_scale,
                score_scale: 0.0,
            })
        };
        let (l0, l1, l2) = (&model.layers[0], &model.layers[1], &model.layers[2]);
        assert_eq!(l0.attn_geom, geom(full));
        assert_eq!(l1.attn_geom, geom(win));
        assert_eq!(l2.attn_geom, geom(full));
        assert_eq!(l0.window, None);
        assert_eq!(l1.window, win.window);
        assert_eq!(l0.rope.as_ref().unwrap().dim(), full.rope_dim);
        assert_eq!(l1.rope.as_ref().unwrap().dim(), win.rope_dim);
        assert!(l0.sinks.is_some() && l1.sinks.is_none());
        assert!(l0.router.is_none() && l0.dense.is_some());
        assert!(l1.router.is_some() && l2.router.is_some());
        // the fused qkv was split, and each layer's KV cache has its width
        assert_eq!(l1.wq.rows, win.heads * win.head_dim);
        assert_eq!(l1.wk.rows, win.kv_heads * win.head_dim);
        assert_eq!(l1.wv.rows, win.kv_heads * win.v_dim);
        assert_eq!(l1.wo.cols, win.heads * win.v_dim);
        assert_eq!(model.kv[0].0.len(), 16 * full.kv_heads * full.head_dim);
        assert_eq!(model.kv[0].1.len(), 16 * full.kv_heads * full.v_dim);
        assert_eq!(model.kv[1].0.len(), 16 * win.kv_heads * win.head_dim);
        assert_eq!(model.kv[1].1.len(), 16 * win.kv_heads * win.v_dim);

        let want = fixture.forward(&[5, 1, 4, 2]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    // ---- Inkling ----

    /// The reference short convolution: the C `sconv_apply`, scratch buffer
    /// and all, so in-place writes cannot corrupt later positions of a batch.
    fn sconv_ref(
        seq: &mut [f32],
        chans: usize,
        k: usize,
        taps: &[f32],
        state: &mut [f32],
        rows: usize,
    ) {
        let p = k - 1;
        for ch in 0..chans {
            // the raw inputs: the ring's history, then this batch
            let mut col = vec![0f32; p + rows];
            col[..p].copy_from_slice(&state[ch * p..(ch + 1) * p]);
            for t in 0..rows {
                col[p + t] = seq[t * chans + ch];
            }
            for t in 0..rows {
                let mut acc = 0f32;
                for j in 0..k {
                    acc += taps[ch * k + j] * col[t + j];
                }
                // the last tap is the current input, so the residual is
                // `col[p + t]`
                seq[t * chans + ch] = acc + col[p + t];
            }
            state[ch * p..(ch + 1) * p].copy_from_slice(&col[rows..rows + p]);
        }
    }

    type InkExpert = (Vec<f32>, Vec<f32>, Vec<f32>);

    struct InkLayer {
        sliding: bool,
        kv: usize,
        ext: usize,
        moe: bool,
        gscale: Option<f32>,
        attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        wr: Vec<f32>,
        qn: Vec<f32>,
        kn: Vec<f32>,
        bank: Vec<f32>,
        ck: Vec<f32>,
        cv: Vec<f32>,
        ca: Vec<f32>,
        cm: Vec<f32>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        router: Vec<f32>,
        bias: Vec<f32>,
        shexp: Vec<InkExpert>,
        experts: Vec<InkExpert>,
    }

    struct InkFixture {
        n_embd: usize,
        vocab: usize,
        heads: usize,
        head_dim: usize,
        d_rel: usize,
        rel_extent: usize,
        window: usize,
        conv_k: usize,
        n_expert: usize,
        topk: usize,
        n_shared: usize,
        ff_exp: usize,
        ff_dense: usize,
        mup: f32,
        route_scale: f32,
        log_floor: f32,
        log_alpha: f32,
        eps: f32,
        embd: Vec<f32>,
        emb_norm: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<InkLayer>,
    }

    impl InkFixture {
        fn new() -> InkFixture {
            let (n_embd, vocab) = (8, 6);
            let (heads, head_dim) = (2, 4);
            let (d_rel, rel_extent, window, conv_k) = (2, 4, 3, 3);
            let (n_expert, topk, n_shared) = (3, 2, 2);
            let (ff_exp, ff_dense) = (4, 5);
            let (mup, route_scale) = (2.0, 2.0);
            let (log_floor, log_alpha) = (2.0, 0.5);
            let eps = 1e-5;
            let mut r = Lcg(0x1c1e_0007);
            let qdim = heads * head_dim;
            let embd = r.vec(vocab * n_embd, 0.5);
            let emb_norm = r.unit(n_embd);
            let out_norm = r.unit(n_embd);
            // (sliding, kv heads, MoE): the hybrid stack interleaves a
            // sliding layer, a global one, then another sliding one
            let kinds = [(true, 1, false), (false, 1, true), (true, 2, true)];
            let mut layers = Vec::new();
            for (li, &(sliding, kv, moe)) in kinds.iter().enumerate() {
                let ext = if sliding {
                    window.min(rel_extent)
                } else {
                    rel_extent
                };
                let kvdim = kv * head_dim;
                let mut se: Vec<InkExpert> = Vec::new();
                let mut ex: Vec<InkExpert> = Vec::new();
                let (mut router, mut bias) = (Vec::new(), Vec::new());
                if moe {
                    router = r.vec((n_expert + n_shared) * n_embd, 0.5);
                    bias = r.vec(n_expert, 0.6);
                    for _ in 0..n_shared {
                        se.push((
                            r.vec(ff_exp * n_embd, 0.5),
                            r.vec(ff_exp * n_embd, 0.5),
                            r.vec(n_embd * ff_exp, 0.5),
                        ));
                    }
                    for _ in 0..n_expert {
                        ex.push((
                            r.vec(ff_exp * n_embd, 0.5),
                            r.vec(ff_exp * n_embd, 0.5),
                            r.vec(n_embd * ff_exp, 0.5),
                        ));
                    }
                }
                let (gate, up, down) = if moe {
                    (Vec::new(), Vec::new(), Vec::new())
                } else {
                    (
                        r.vec(ff_dense * n_embd, 0.5),
                        r.vec(ff_dense * n_embd, 0.5),
                        r.vec(n_embd * ff_dense, 0.5),
                    )
                };
                layers.push(InkLayer {
                    sliding,
                    kv,
                    ext,
                    moe,
                    // the dense layer's global scale is `dense_scale`, a MoE
                    // layer's is `router_gscale`; the last layer has none
                    gscale: match li {
                        0 => Some(1.5),
                        1 => Some(1.25),
                        _ => None,
                    },
                    attn_norm: r.unit(n_embd),
                    ffn_norm: r.unit(n_embd),
                    wq: r.vec(qdim * n_embd, 0.5),
                    wk: r.vec(kvdim * n_embd, 0.5),
                    wv: r.vec(kvdim * n_embd, 0.5),
                    wo: r.vec(n_embd * qdim, 0.5),
                    wr: r.vec(heads * d_rel * n_embd, 0.5),
                    qn: r.unit(head_dim),
                    kn: r.unit(head_dim),
                    bank: r.vec(d_rel * ext, 0.5),
                    ck: r.vec(kvdim * conv_k, 0.5),
                    cv: r.vec(kvdim * conv_k, 0.5),
                    ca: r.vec(n_embd * conv_k, 0.5),
                    cm: r.vec(n_embd * conv_k, 0.5),
                    gate,
                    up,
                    down,
                    router,
                    bias,
                    shexp: se,
                    experts: ex,
                });
            }
            InkFixture {
                n_embd,
                vocab,
                heads,
                head_dim,
                d_rel,
                rel_extent,
                window,
                conv_k,
                n_expert,
                topk,
                n_shared,
                ff_exp,
                ff_dense,
                mup,
                route_scale,
                log_floor,
                log_alpha,
                eps,
                embd,
                emb_norm,
                out_norm,
                layers,
            }
        }

        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (d, hd, nh, dr, eps) =
                (self.n_embd, self.head_dim, self.heads, self.d_rel, self.eps);
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| {
                    let t = t as usize;
                    rmsnorm(&self.embd[t * d..(t + 1) * d], &self.emb_norm, eps)
                })
                .collect();
            for layer in &self.layers {
                let nkv = layer.kv;
                let group = nh / nkv;
                let kvdim = nkv * hd;
                let p = self.conv_k - 1;
                let mut sk = vec![0f32; kvdim * p];
                let mut sv = vec![0f32; kvdim * p];
                let mut sa = vec![0f32; d * p];
                let mut sm = vec![0f32; d * p];
                let mut keys: Vec<Vec<f32>> = Vec::new();
                let mut vals: Vec<Vec<f32>> = Vec::new();
                for (pos, xp) in x.iter_mut().enumerate() {
                    let n_pos = pos + 1;
                    let h = rmsnorm(xp, &layer.attn_norm, eps);
                    let mut q = matvec(&layer.wq, &h, nh * hd);
                    let mut k = matvec(&layer.wk, &h, kvdim);
                    let mut v = matvec(&layer.wv, &h, kvdim);
                    let rv = matvec(&layer.wr, &h, nh * dr);
                    sconv_ref(&mut k, kvdim, self.conv_k, &layer.ck, &mut sk, 1);
                    sconv_ref(&mut v, kvdim, self.conv_k, &layer.cv, &mut sv, 1);
                    for hh in 0..nh {
                        let n = head_rmsnorm(&q[hh * hd..(hh + 1) * hd], &layer.qn, eps);
                        q[hh * hd..(hh + 1) * hd].copy_from_slice(&n);
                    }
                    for hh in 0..nkv {
                        let n = head_rmsnorm(&k[hh * hd..(hh + 1) * hd], &layer.kn, eps);
                        k[hh * hd..(hh + 1) * hd].copy_from_slice(&n);
                    }
                    keys.push(k);
                    vals.push(v);
                    // a sliding layer sees only its last `window` positions
                    let lo = if layer.sliding {
                        n_pos.saturating_sub(self.window)
                    } else {
                        0
                    };
                    // log-length scaling, on global layers only
                    let tau = if !layer.sliding && self.log_floor > 0.0 {
                        let en = n_pos as f64 / self.log_floor as f64;
                        if en > 1.0 {
                            1.0 + self.log_alpha * (en.ln() as f32)
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    let mut attn = vec![0f32; nh * hd];
                    for hh in 0..nh {
                        let kvh = hh / group;
                        let qh = &q[hh * hd..(hh + 1) * hd];
                        let nd = n_pos.min(layer.ext);
                        // the bias for each backward distance, mixed from the
                        // bank by this head's projection row
                        let rl: Vec<f32> = (0..nd)
                            .map(|e| {
                                (0..dr)
                                    .map(|i| rv[hh * dr + i] * layer.bank[i * layer.ext + e])
                                    .sum::<f32>()
                            })
                            .collect();
                        let mut scores: Vec<f32> = (lo..n_pos)
                            .map(|tt| {
                                let dist = pos - tt;
                                let bias = if dist < rl.len() { rl[dist] } else { 0.0 };
                                tau * (dot(qh, &keys[tt][kvh * hd..(kvh + 1) * hd])
                                    * (1.0 / hd as f32)
                                    + bias)
                            })
                            .collect();
                        softmax(&mut scores);
                        for (i, tt) in (lo..n_pos).enumerate() {
                            for j in 0..hd {
                                attn[hh * hd + j] += scores[i] * vals[tt][kvh * hd + j];
                            }
                        }
                    }
                    let mut o = matvec(&layer.wo, &attn, d);
                    sconv_ref(&mut o, d, self.conv_k, &layer.ca, &mut sa, 1);
                    for (xi, oi) in xp.iter_mut().zip(&o) {
                        *xi += oi;
                    }
                    let h2 = rmsnorm(xp, &layer.ffn_norm, eps);
                    let mut ff = if layer.moe {
                        let et = self.n_expert + self.n_shared;
                        let mut logits = vec![0f32; et];
                        for e in 0..et {
                            logits[e] = sigmoid(dot(&layer.router[e * d..(e + 1) * d], &h2));
                        }
                        // the bias ranks the routed experts only, and ties go
                        // to the lower index
                        let rank = |i: usize| logits[i] + layer.bias[i];
                        let mut order: Vec<usize> = (0..self.n_expert).collect();
                        order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)).then(a.cmp(&b)));
                        let mut sum = 0f32;
                        for &e in &order[..self.topk] {
                            sum += logits[e];
                        }
                        for j in 0..self.n_shared {
                            sum += logits[self.n_expert + j];
                        }
                        let gs = layer.gscale.unwrap_or(1.0);
                        let mut out = vec![0f32; d];
                        let swiglu = |w: &InkExpert, h: &[f32]| {
                            let g = matvec(&w.0, h, self.ff_exp);
                            let u = matvec(&w.1, h, self.ff_exp);
                            let gu: Vec<f32> =
                                g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                            matvec(&w.2, &gu, d)
                        };
                        for &e in &order[..self.topk] {
                            let w = self.route_scale * gs / sum * logits[e];
                            for (m, v) in out.iter_mut().zip(swiglu(&layer.experts[e], &h2)) {
                                *m += w * v;
                            }
                        }
                        for j in 0..self.n_shared {
                            let w = self.route_scale * gs / sum * logits[self.n_expert + j];
                            for (m, v) in out.iter_mut().zip(swiglu(&layer.shexp[j], &h2)) {
                                *m += w * v;
                            }
                        }
                        out
                    } else {
                        let g = matvec(&layer.gate, &h2, self.ff_dense);
                        let u = matvec(&layer.up, &h2, self.ff_dense);
                        let gu: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| silu(g) * u).collect();
                        let mut o = matvec(&layer.down, &gu, d);
                        if let Some(s) = layer.gscale {
                            for v in &mut o {
                                *v *= s;
                            }
                        }
                        o
                    };
                    sconv_ref(&mut ff, d, self.conv_k, &layer.cm, &mut sm, 1);
                    for (xi, f) in xp.iter_mut().zip(&ff) {
                        *xi += f;
                    }
                }
            }
            let h = rmsnorm(x.last().unwrap(), &self.out_norm, eps);
            // the logits are divided by the width multiplier before the head
            let h: Vec<f32> = h.iter().map(|v| v / self.mup).collect();
            matvec(&self.embd, &h, self.vocab)
        }

        fn write_gguf(&self, path: &std::path::Path) {
            let (d, hd, nh, dr) = (self.n_embd, self.head_dim, self.heads, self.d_rel);
            let n = self.layers.len();
            let per_layer = |f: &dyn Fn(&InkLayer) -> MetaValue| {
                MetaValue::Array(self.layers.iter().map(f).collect())
            };
            let meta: Vec<(&str, MetaValue)> = vec![
                ("general.architecture", MetaValue::String("inkling".into())),
                ("inkling.context_length", MetaValue::U32(16)),
                ("inkling.embedding_length", MetaValue::U32(d as u32)),
                ("inkling.block_count", MetaValue::U32(n as u32)),
                (
                    "inkling.feed_forward_length",
                    MetaValue::U32(self.ff_dense as u32),
                ),
                (
                    "inkling.expert_feed_forward_length",
                    MetaValue::U32(self.ff_exp as u32),
                ),
                ("inkling.expert_count", MetaValue::U32(self.n_expert as u32)),
                (
                    "inkling.expert_used_count",
                    MetaValue::U32(self.topk as u32),
                ),
                (
                    "inkling.expert_shared_count",
                    MetaValue::U32(self.n_shared as u32),
                ),
                (
                    "inkling.expert_weights_scale",
                    MetaValue::F32(self.route_scale),
                ),
                (
                    "inkling.attention.head_count",
                    per_layer(&|_| MetaValue::U32(nh as u32)),
                ),
                (
                    "inkling.attention.head_count_kv",
                    per_layer(&|l| MetaValue::U32(l.kv as u32)),
                ),
                (
                    "inkling.attention.key_length",
                    per_layer(&|_| MetaValue::U32(hd as u32)),
                ),
                (
                    "inkling.attention.value_length",
                    per_layer(&|_| MetaValue::U32(hd as u32)),
                ),
                (
                    "inkling.attention.layer_norm_rms_epsilon",
                    MetaValue::F32(self.eps),
                ),
                (
                    "inkling.attention.sliding_window",
                    per_layer(&|l| MetaValue::U32(if l.sliding { self.window as u32 } else { 0 })),
                ),
                (
                    "inkling.attention.sliding_window_pattern",
                    per_layer(&|l| MetaValue::Bool(l.sliding)),
                ),
                (
                    "inkling.attention.relative_bias_dim",
                    MetaValue::U32(dr as u32),
                ),
                (
                    "inkling.attention.relative_bias_extent",
                    MetaValue::U32(self.rel_extent as u32),
                ),
                (
                    "inkling.log_scaling_n_floor",
                    MetaValue::F32(self.log_floor),
                ),
                ("inkling.log_scaling_alpha", MetaValue::F32(self.log_alpha)),
                (
                    "inkling.sconv_kernel_size",
                    MetaValue::U32(self.conv_k as u32),
                ),
                (
                    "inkling.logits_mup_width_multiplier",
                    MetaValue::F32(self.mup),
                ),
                (
                    "tokenizer.ggml.tokens",
                    MetaValue::Array(
                        (0..self.vocab)
                            .map(|i| MetaValue::String(format!("t{i}")))
                            .collect(),
                    ),
                ),
            ];
            let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![d as u64, self.vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "embed_norm.weight".into(),
                    vec![d as u64],
                    self.emb_norm.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![d as u64],
                    self.out_norm.clone(),
                ),
            ];
            for (li, l) in self.layers.iter().enumerate() {
                let p = |s: &str| format!("blk.{li}.{s}");
                let kvdim = l.kv * hd;
                owned.push((p("attn_norm.weight"), vec![d as u64], l.attn_norm.clone()));
                owned.push((p("ffn_norm.weight"), vec![d as u64], l.ffn_norm.clone()));
                owned.push((
                    p("attn_q.weight"),
                    vec![d as u64, (nh * hd) as u64],
                    l.wq.clone(),
                ));
                owned.push((
                    p("attn_k.weight"),
                    vec![d as u64, kvdim as u64],
                    l.wk.clone(),
                ));
                owned.push((
                    p("attn_v.weight"),
                    vec![d as u64, kvdim as u64],
                    l.wv.clone(),
                ));
                owned.push((
                    p("attn_output.weight"),
                    vec![(nh * hd) as u64, d as u64],
                    l.wo.clone(),
                ));
                owned.push((
                    p("attn_r.weight"),
                    vec![d as u64, (nh * dr) as u64],
                    l.wr.clone(),
                ));
                owned.push((
                    p("attn_rel_proj.weight"),
                    vec![l.ext as u64, dr as u64],
                    l.bank.clone(),
                ));
                owned.push((p("attn_q_norm.weight"), vec![hd as u64], l.qn.clone()));
                owned.push((p("attn_k_norm.weight"), vec![hd as u64], l.kn.clone()));
                owned.push((
                    p("shortconv_k.weight"),
                    vec![(kvdim * self.conv_k) as u64],
                    l.ck.clone(),
                ));
                owned.push((
                    p("shortconv_v.weight"),
                    vec![(kvdim * self.conv_k) as u64],
                    l.cv.clone(),
                ));
                owned.push((
                    p("shortconv_attn.weight"),
                    vec![(d * self.conv_k) as u64],
                    l.ca.clone(),
                ));
                owned.push((
                    p("shortconv_mlp.weight"),
                    vec![(d * self.conv_k) as u64],
                    l.cm.clone(),
                ));
                if let Some(gs) = l.gscale {
                    owned.push((p("ffn_gscale.weight"), vec![1], vec![gs]));
                }
                if l.moe {
                    let (ns, w) = (self.n_shared, self.ff_exp);
                    owned.push((
                        p("ffn_gate_inp.weight"),
                        vec![d as u64, (self.n_expert + ns) as u64],
                        l.router.clone(),
                    ));
                    owned.push((
                        p("exp_probs_b.bias"),
                        vec![self.n_expert as u64],
                        l.bias.clone(),
                    ));
                    let (mut eg, mut eu, mut ed) = (Vec::new(), Vec::new(), Vec::new());
                    for (g, u, dn) in &l.experts {
                        eg.extend_from_slice(g);
                        eu.extend_from_slice(u);
                        ed.extend_from_slice(dn);
                    }
                    let ne = self.n_expert as u64;
                    owned.push((p("ffn_gate_exps.weight"), vec![d as u64, w as u64, ne], eg));
                    owned.push((p("ffn_up_exps.weight"), vec![d as u64, w as u64, ne], eu));
                    owned.push((p("ffn_down_exps.weight"), vec![w as u64, d as u64, ne], ed));
                    let (mut sg, mut su, mut sd) = (Vec::new(), Vec::new(), Vec::new());
                    for (g, u, dn) in &l.shexp {
                        sg.extend_from_slice(g);
                        su.extend_from_slice(u);
                        sd.extend_from_slice(dn);
                    }
                    owned.push((
                        p("ffn_gate_shexp.weight"),
                        vec![d as u64, (ns * w) as u64],
                        sg,
                    ));
                    owned.push((
                        p("ffn_up_shexp.weight"),
                        vec![d as u64, (ns * w) as u64],
                        su,
                    ));
                    owned.push((
                        p("ffn_down_shexp.weight"),
                        vec![w as u64, (ns * d) as u64],
                        sd,
                    ));
                } else {
                    owned.push((
                        p("ffn_gate.weight"),
                        vec![d as u64, self.ff_dense as u64],
                        l.gate.clone(),
                    ));
                    owned.push((
                        p("ffn_up.weight"),
                        vec![d as u64, self.ff_dense as u64],
                        l.up.clone(),
                    ));
                    owned.push((
                        p("ffn_down.weight"),
                        vec![self.ff_dense as u64, d as u64],
                        l.down.clone(),
                    ));
                }
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, dims, v)| (n.as_str(), dims.clone(), v.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    /// GLM-5.3 (glm5-next): a KDA layer and an MLA layer with the sparse
    /// indexer, both wrapped in mHC, with clamped SwiGLU and unweighted
    /// shared experts.
    struct GlmMix {
        f: Vec<f32>,
        base: Vec<f32>,
        scale: [f32; 3],
    }

    struct GlmLayer {
        kda: bool,
        attn_norm: Vec<f32>,
        ffn_norm: Vec<f32>,
        hc_attn: GlmMix,
        hc_ffn: GlmMix,
        // KDA
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        ga: Vec<f32>,
        gb: Vec<f32>,
        wo: Vec<f32>,
        fa: Vec<f32>,
        fb: Vec<f32>,
        beta: Vec<f32>,
        conv_q: Vec<f32>,
        conv_k: Vec<f32>,
        conv_v: Vec<f32>,
        dt: Vec<f32>,
        ssm_a: Vec<f32>,
        onorm: Vec<f32>,
        // MLA and its indexer
        q_a: Vec<f32>,
        q_a_norm: Vec<f32>,
        q_b: Vec<f32>,
        kv_a: Vec<f32>,
        kv_a_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        mla_o: Vec<f32>,
        iwq: Vec<f32>,
        iwk: Vec<f32>,
        iwp: Vec<f32>,
        ikn_w: Vec<f32>,
        ikn_b: Vec<f32>,
        iape: Vec<f32>,
        ikpg: Vec<f32>,
        // FFN
        router: Vec<f32>,
        rbias: Vec<f32>,
        sh_gate: Vec<f32>,
        sh_up: Vec<f32>,
        sh_down: Vec<f32>,
        exp_gate: Vec<f32>,
        exp_up: Vec<f32>,
        exp_down: Vec<f32>,
    }

    /// A tiny looping Inkling-2 model: five blocks, two passes over blocks 2..5,
    /// sliding-window attention on the odd layers, short convolutions whose
    /// K/V taps turn dynamic on global layers, block attention residuals and
    /// per-site loop controllers. Its reference forward works one row at a
    /// time and keeps the convolution rings per state layer.
    struct Inkling2Fixture {
        d: usize,
        vocab: usize,
        nh: usize,
        hd: usize,
        kvh: usize,
        dr: usize,
        ext: usize,
        k: usize,
        window: usize,
        qk_clip: f32,
        rel_clip: f32,
        block: usize,
        loop_start: usize,
        loop_end: usize,
        passes: usize,
        log_floor: f32,
        log_alpha: f32,
        eps: f32,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        out_w: Vec<f32>,
        out_q: Vec<f32>,
        loop_q: Vec<f32>,
        layers: Vec<Ink2Layer>,
    }

    struct Ink2Layer {
        local: bool,
        bank_bias: bool,
        in_ln: Vec<f32>,
        q_in: Vec<f32>,
        k_in: Vec<f32>,
        v_in: Vec<f32>,
        post_ln: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wr: Vec<f32>,
        wo: Vec<f32>,
        ag: Vec<f32>,
        sink: Vec<f32>,
        q_clip: Vec<f32>,
        r_clip: Vec<f32>,
        bank: Vec<f32>,
        aq: Vec<f32>,
        mq: Vec<f32>,
        k_taps: Vec<f32>,
        v_taps: Vec<f32>,
        k_dyn: Vec<f32>,
        v_dyn: Vec<f32>,
        a_taps: Vec<f32>,
        m_taps: Vec<f32>,
        ctrl: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    /// The row-wise half of Inkling-2's numeric helpers, written
    /// independently of the engine's flat implementations.
    struct I2;

    impl I2 {
        fn unorm(x: &[f32], eps: f32) -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let r = 1.0 / (ms + eps).sqrt();
            x.iter().map(|v| v * r).collect()
        }

        fn clip(x: &mut [f32], scale: Option<f32>, thr: f32) {
            if let Some(s) = scale {
                for v in x.iter_mut() {
                    *v *= s;
                }
            }
            let n = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            let f = thr / (n + 1e-6);
            if f < 1.0 {
                for v in x.iter_mut() {
                    *v *= f;
                }
            }
        }

        /// One causal short convolution `(w*x + x)` over each channel, with
        /// the tap index `j` reading lag `K-1-j` and lagged rows coming from
        /// the ring buffer (which is advanced afterwards).
        fn conv(x: &[f32], chans: usize, taps: &[f32], ring: &mut [f32]) -> Vec<Vec<f32>> {
            let k = taps.len() / chans;
            let p = k - 1;
            let rows = x.len() / chans;
            let mut out = Vec::with_capacity(rows);
            for s in 0..rows {
                let mut row = vec![0.0; chans];
                for c in 0..chans {
                    let mut acc = 0.0;
                    for j in 0..k {
                        let lag = k - 1 - j;
                        let src = if lag == 0 {
                            x[s * chans + c]
                        } else if s >= lag {
                            x[(s - lag) * chans + c]
                        } else {
                            ring[c * p + (p - (lag - s))]
                        };
                        acc += taps[c * k + j] * src;
                    }
                    row[c] = acc + x[s * chans + c];
                }
                out.push(row);
            }
            I2::advance_ring(x, chans, ring, rows);
            out
        }

        /// The global K/V convolution: taps are lag-major (`stat[lag*chans+c]`)
        /// plus a per-row dynamic part, and the result is scaled by
        /// `1/sqrt(2K+1)`.
        fn dsconv(
            x: &[f32],
            chans: usize,
            stat: &[f32],
            dyn_w: &[Vec<f32>],
            ring: &mut [f32],
            k: usize,
        ) -> Vec<Vec<f32>> {
            let p = k - 1;
            let sc = ((2 * k + 1) as f32).sqrt();
            let rows = x.len() / chans;
            let mut out = Vec::with_capacity(rows);
            for s in 0..rows {
                let mut row = vec![0.0; chans];
                for c in 0..chans {
                    let mut acc = 0.0;
                    for lag in 0..k {
                        let src = if lag == 0 {
                            x[s * chans + c]
                        } else if s >= lag {
                            x[(s - lag) * chans + c]
                        } else {
                            ring[c * p + (p - (lag - s))]
                        };
                        acc += (stat[lag * chans + c] + dyn_w[s][lag * chans + c]) * src;
                    }
                    row[c] = (acc + x[s * chans + c]) / sc;
                }
                out.push(row);
            }
            I2::advance_ring(x, chans, ring, rows);
            out
        }

        fn advance_ring(x: &[f32], chans: usize, ring: &mut [f32], rows: usize) {
            let p = ring.len() / chans;
            if p == 0 {
                return;
            }
            let old = ring.to_vec();
            for c in 0..chans {
                for j in 0..p {
                    let idx = rows + j;
                    ring[c * p + j] = if idx >= p {
                        x[(idx - p) * chans + c]
                    } else {
                        old[c * p + idx]
                    };
                }
            }
        }

        fn flat(rows: Vec<Vec<f32>>) -> Vec<f32> {
            rows.concat()
        }
    }

    /// Short-conv taps: constant across lags when `repeat` (so the loader's
    /// lag-major reorder cannot change them), else one value per tap.
    fn conv_taps(lc: &mut Lcg, chans: usize, k: usize, repeat: bool) -> Vec<f32> {
        if repeat {
            let base = lc.vec(chans, 0.4);
            (0..k).flat_map(|_| base.iter().cloned()).collect()
        } else {
            lc.vec(chans * k, 0.4)
        }
    }

    /// The global convolution's static taps in the reference's lag-major
    /// order, read from the channel-major storage of `conv_taps`.
    fn lag_major(taps: &[f32], chans: usize, k: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(chans * k);
        for lag in 0..k {
            for c in 0..chans {
                out.push(taps[c * k + (k - 1 - lag)]);
            }
        }
        out
    }

    impl Inkling2Fixture {
        fn new(seed: u32) -> Self {
            let (d, vocab, nh, hd, kvh, dr, ext, k, window) = (8, 16, 2, 4, 1, 2, 3, 2, 3);
            let n_layer = 5;
            let mut lc = Lcg(seed);
            let norms = |n: usize, lc: &mut Lcg| lc.unit(n);
            let mat = |o: usize, i: usize, lc: &mut Lcg| lc.vec(o * i, 0.6);
            let qdim = nh * hd;
            let kvdim = kvh * hd;
            let mut layers = Vec::new();
            for li in 0..n_layer {
                let local = li % 2 == 0;
                let bank_bias = li % 2 == 0;
                let ctrl = (2..n_layer).contains(&li);
                // the loop layers carry no attention mix, so their loop gates
                // see the same vector at both inputs
                let aq_n = if li >= 2 { 0 } else if local { 1 } else { 3 };
                let l = Ink2Layer {
                    local,
                    bank_bias,
                    in_ln: norms(d, &mut lc),
                    q_in: norms(d, &mut lc),
                    k_in: norms(d, &mut lc),
                    v_in: norms(d, &mut lc),
                    post_ln: norms(d, &mut lc),
                    wq: mat(qdim, d, &mut lc),
                    wk: mat(kvdim, d, &mut lc),
                    wv: mat(kvdim, d, &mut lc),
                    wr: mat(nh * dr, d, &mut lc),
                    wo: mat(d, qdim, &mut lc),
                    ag: if li == 1 {
                        mat(qdim, d, &mut lc)
                    } else {
                        Vec::new()
                    },
                    sink: if li == 1 { lc.vec(nh * d, 0.5) } else { Vec::new() },
                    // constant within a head: the reference broadcasts the
                    // head's first entry, as colibri does
                    q_clip: if li == 1 {
                        (0..nh)
                            .flat_map(|h| vec![0.5 + 0.25 * h as f32; hd])
                            .collect()
                    } else {
                        Vec::new()
                    },
                    r_clip: if li == 1 {
                        (0..nh)
                            .flat_map(|h| vec![0.4 + 0.3 * h as f32; dr])
                            .collect()
                    } else {
                        Vec::new()
                    },
                    bank: if bank_bias {
                        lc.vec(ext * dr, 0.5)
                    } else {
                        lc.vec(dr * ext, 0.5)
                    },
                    aq: mat(aq_n * d, d, &mut lc),
                    mq: if li == 2 {
                        Vec::new()
                    } else {
                        mat(d, d, &mut lc)
                    },
                    // global static taps repeat across lags, so the loader's
                    // lag-major reorder cannot change them; the dynamic taps
                    // stay zero (how a checkpoint pre-scales them is not the
                    // reference's business)
                    k_taps: conv_taps(&mut lc, kvdim, k, li % 2 == 1),
                    v_taps: conv_taps(&mut lc, kvdim, k, li % 2 == 1),
                    k_dyn: if li % 2 == 1 {
                        vec![0.0; kvdim * k * d]
                    } else {
                        Vec::new()
                    },
                    v_dyn: if li % 2 == 1 {
                        vec![0.0; kvdim * k * d]
                    } else {
                        Vec::new()
                    },
                    a_taps: lc.vec(d * k, 0.4),
                    m_taps: lc.vec(d * k, 0.4),
                    ctrl: if ctrl {
                        let rank = 2;
                        vec![(
                            mat(rank, 2 * d, &mut lc),
                            mat(d, rank, &mut lc),
                            mat(d, rank, &mut lc),
                        )]
                    } else {
                        Vec::new()
                    },
                    gate: mat(4, d, &mut lc),
                    up: mat(4, d, &mut lc),
                    down: mat(d, 4, &mut lc),
                };
                layers.push(l);
            }
            let n_loop = (2..n_layer).count();
            Self {
                d,
                vocab,
                nh,
                hd,
                kvh,
                dr,
                ext,
                k,
                window,
                qk_clip: 1.5,
                rel_clip: 0.8,
                block: 2,
                loop_start: 2,
                loop_end: n_layer,
                passes: 2,
                log_floor: 1.0,
                log_alpha: 0.3,
                eps: 1e-6,
                embd: lc.vec(vocab * d, 1.0),
                out_norm: norms(d, &mut lc),
                out_w: mat(vocab, d, &mut lc),
                out_q: mat(d, d, &mut lc),
                loop_q: mat(n_loop * 4 * d, d, &mut lc),
                layers,
            }
        }

        fn n_layer(&self) -> usize {
            self.layers.len()
        }

        fn qdim(&self) -> usize {
            self.nh * self.hd
        }

        fn kvdim(&self) -> usize {
            self.kvh * self.hd
        }

        /// The cache slot (and convolution ring) a layer uses in a pass.
        fn state_layer(&self, pass: usize, l: usize) -> usize {
            if pass == 0 {
                l
            } else {
                self.n_layer()
                    + (pass - 1) * (self.loop_end - self.loop_start) + (l - self.loop_start)
            }
        }

        fn n_state(&self) -> usize {
            self.n_layer() + (self.passes - 1) * (self.loop_end - self.loop_start)
        }

        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let d = self.d;
            let rows = tokens.len();
            let mut x: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| self.embd[t as usize * d..(t as usize + 1) * d].to_vec())
                .collect();
            let mut rings: Vec<[Vec<f32>; 4]> = (0..self.n_state())
                .map(|_| {
                    [
                        vec![0.0; self.kvdim() * (self.k - 1)],
                        vec![0.0; self.kvdim() * (self.k - 1)],
                        vec![0.0; d * (self.k - 1)],
                        vec![0.0; d * (self.k - 1)],
                    ]
                })
                .collect();
            let mut blocks: Vec<Vec<f32>> = Vec::new();
            let ls = self.loop_start;
            let le = self.loop_end;
            for i in 0..ls {
                self.layer(i, i, &mut x, &mut blocks, None, &mut rings);
            }
            let pre = x.clone();
            let pre_b = blocks.len();
            let mut xprev: Vec<Vec<f32>> = Vec::new();
            for p in 0..self.passes {
                let mut prevb: Vec<Vec<f32>> = Vec::new();
                if p > 0 {
                    prevb = blocks.split_off(pre_b);
                    if !prevb.is_empty() {
                        prevb.remove(0);
                    }
                    xprev = std::mem::replace(&mut x, pre.clone());
                }
                for i in ls..le {
                    let msg = if p > 0 {
                        let base = (i - ls) * 4 * d;
                        let qs = &self.loop_q[base..base + 4 * d];
                        Some(self.attn_res(qs, 4, &prevb, &xprev))
                    } else {
                        None
                    };
                    let v = self.state_layer(p, i);
                    self.layer(i, v, &mut x, &mut blocks, msg.as_deref(), &mut rings);
                }
            }
            for i in le..self.n_layer() {
                self.layer(i, i, &mut x, &mut blocks, None, &mut rings);
            }
            let fin = self.attn_res(&self.out_q, 1, &blocks, &x);
            x = rows_split(&fin[0], d);
            let last = &x[rows - 1];
            let h = rmsnorm(last, &self.out_norm, self.eps);
            matvec(&self.out_w, &h, self.vocab)
        }

        fn layer(
            &self,
            li: usize,
            v: usize,
            x: &mut Vec<Vec<f32>>,
            blocks: &mut Vec<Vec<f32>>,
            msg: Option<&[Vec<f32>]>,
            rings: &mut Vec<[Vec<f32>; 4]>,
        ) {
            let l = &self.layers[li];
            let d = self.d;
            let mut iq = x.clone();
            let mut ik = x.clone();
            let mut iv = x.clone();
            if !l.aq.is_empty() {
                let nq = l.aq.len() / d;
                let outs = self.attn_res(&l.aq, nq, blocks, x);
                iq = rows_split(&outs[0], d);
                if l.local {
                    ik = iq.clone();
                    iv = iq.clone();
                } else {
                    ik = rows_split(&outs[1], d);
                    iv = rows_split(&outs[2], d);
                }
            }
            if let Some(m) = msg {
                // the loop layers carry no attention mix, so each gate sees
                // the layer input on both sides, and each site reads its own
                // vector
                if let Some(c) = l.ctrl.get(1) {
                    ik = rows_split(&self.loop_gate(&I2::flat(ik.clone()), &m[1], c), d);
                }
                if let Some(c) = l.ctrl.get(2) {
                    iv = rows_split(&self.loop_gate(&I2::flat(iv.clone()), &m[2], c), d);
                }
                if let Some(c) = l.ctrl.get(0) {
                    iq = rows_split(&self.loop_gate(&I2::flat(iq.clone()), &m[0], c), d);
                }
            }
            let (gq, gk, gv) = if l.local {
                (&l.in_ln, &l.in_ln, &l.in_ln)
            } else {
                (&l.q_in, &l.k_in, &l.v_in)
            };
            let nq: Vec<Vec<f32>> = iq
                .iter()
                .map(|r| rmsnorm(r, gq, self.eps))
                .collect();
            let nk: Vec<Vec<f32>> = ik.iter().map(|r| rmsnorm(r, gk, self.eps)).collect();
            let nv: Vec<Vec<f32>> = iv.iter().map(|r| rmsnorm(r, gv, self.eps)).collect();
            let att = self.attention(li, v, &nq, &nk, &nv, rings);
            let sq = ((self.k + 1) as f32).sqrt();
            let mut a = I2::flat(I2::conv(&I2::flat(att), d, &l.a_taps, &mut rings[v][2]));
            for w in a.iter_mut() {
                *w /= sq;
            }
            let res: Vec<f32> = if li % self.block == 0 {
                blocks.push(x.concat());
                a
            } else {
                x.concat().iter().zip(&a).map(|(p, q)| p + q).collect()
            };
            let res_rows = rows_split(&res, d);
            let mo = if l.mq.is_empty() {
                res.clone()
            } else {
                self.attn_res(&l.mq, 1, blocks, &res_rows)[0].clone()
            };
            let mo = match msg {
                Some(m) => match l.ctrl.get(3) {
                    Some(c) => self.loop_gate(&mo, &m[3], c),
                    None => mo,
                },
                None => mo,
            };
            let nq: Vec<Vec<f32>> = mo.chunks(d).map(|r| rmsnorm(r, &l.post_ln, self.eps)).collect();
            let mut ml = I2::flat(self.mlp(l, &nq));
            ml = I2::flat(I2::conv(&ml, d, &l.m_taps, &mut rings[v][3]));
            for w in ml.iter_mut() {
                *w /= sq;
            }
            *x = rows_split(&res.iter().zip(&ml).map(|(p, q)| p + q).collect::<Vec<f32>>(), d);
        }

        #[allow(clippy::too_many_arguments)]
        fn attention(
            &self,
            li: usize,
            v: usize,
            xq: &[Vec<f32>],
            xk: &[Vec<f32>],
            xv: &[Vec<f32>],
            rings: &mut Vec<[Vec<f32>; 4]>,
        ) -> Vec<Vec<f32>> {
            let l = &self.layers[li];
            let (d, nh, hd, dr, ext) = (self.d, self.nh, self.hd, self.dr, self.ext);
            let qdim = nh * hd;
            let kvdim = self.kvdim();
            let rows = xq.len();
            let mut qraw: Vec<Vec<f32>> = xq.iter().map(|r| matvec(&l.wq, r, qdim)).collect();
            let kraw: Vec<Vec<f32>> = xk.iter().map(|r| matvec(&l.wk, r, kvdim)).collect();
            let vraw: Vec<Vec<f32>> = xv.iter().map(|r| matvec(&l.wv, r, kvdim)).collect();
            let mut rraw: Vec<Vec<f32>> = xq.iter().map(|r| matvec(&l.wr, r, nh * dr)).collect();
            let kflat = I2::flat(kraw);
            let vflat = I2::flat(vraw);
            let (mut kk, mut vv) = if l.local {
                let sq = ((self.k + 1) as f32).sqrt();
                let mut kk = I2::flat(I2::conv(&kflat, kvdim, &l.k_taps, &mut rings[v][0]));
                let mut vv = I2::flat(I2::conv(&vflat, kvdim, &l.v_taps, &mut rings[v][1]));
                for w in kk.iter_mut().chain(vv.iter_mut()) {
                    *w /= sq;
                }
                (kk, vv)
            } else {
                // A folded GGUF's global taps are unfolded like the loader
                // does: `st[lag] = g[lag] * sqrt(2K+1) - (lag == 0)`, and the
                // dynamic projection is scaled by the same factor.
                let sq2 = ((2 * self.k + 1) as f32).sqrt();
                let mut stat_k = lag_major(&l.k_taps, kvdim, self.k);
                let mut stat_v = lag_major(&l.v_taps, kvdim, self.k);
                for w in stat_k.iter_mut().chain(stat_v.iter_mut()) {
                    *w *= sq2;
                }
                for c in 0..kvdim {
                    stat_k[c] -= 1.0;
                    stat_v[c] -= 1.0;
                }
                let dyn_w: Vec<Vec<f32>> =
                    (0..rows).map(|_| vec![0.0; kvdim * self.k]).collect();
                (
                    I2::flat(I2::dsconv(&kflat, kvdim, &stat_k, &dyn_w, &mut rings[v][0], self.k)),
                    I2::flat(I2::dsconv(&vflat, kvdim, &stat_v, &dyn_w, &mut rings[v][1], self.k)),
                )
            };
            for s in 0..rows {
                for h in 0..nh {
                    let qs = if l.q_clip.is_empty() { None } else { Some(l.q_clip[h * hd]) };
                    I2::clip(&mut qraw[s][h * hd..(h + 1) * hd], qs, self.qk_clip);
                    let rs = if l.r_clip.is_empty() { None } else { Some(l.r_clip[h * dr]) };
                    I2::clip(&mut rraw[s][h * dr..(h + 1) * dr], rs, self.rel_clip);
                }
                for kh in 0..self.kvh {
                    let lo = s * kvdim + kh * hd;
                    I2::clip(&mut kk[lo..lo + hd], None, self.qk_clip);
                    let u = I2::unorm(&vv[lo..lo + hd], self.eps);
                    vv[lo..lo + hd].copy_from_slice(&u);
                }
            }
            let mut outs: Vec<Vec<f32>> = vec![vec![0.0; qdim]; rows];
            let scale = 1.0 / (hd as f32).sqrt();
            let group = nh / self.kvh;
            for s in 0..rows {
                let pos = s;
                // causal window of a sliding layer; a global layer sees all
                let t0 = if l.local && pos + 1 > self.window {
                    pos + 1 - self.window
                } else {
                    0
                };
                let tau = if l.local || self.log_floor == 0.0 {
                    1.0
                } else {
                    let en = (pos + 1) as f32 / self.log_floor;
                    if en > 1.0 {
                        1.0 + self.log_alpha * en.ln()
                    } else {
                        1.0
                    }
                };
                let sk = if l.sink.is_empty() {
                    Vec::new()
                } else {
                    matvec(&l.sink, &xq[s], nh)
                };
                let mut cx = vec![0.0; qdim];
                for h in 0..nh {
                    let kh = h / group;
                    let qh = &qraw[s][h * hd..(h + 1) * hd];
                    let mut scores = Vec::with_capacity(pos - t0 + 1);
                    for t in t0..=pos {
                        let dotv = dot(qh, &kk[t * kvdim + kh * hd..t * kvdim + (kh + 1) * hd]);
                        let dist = pos - t;
                        let rel = if dist < ext {
                            let mut acc = 0.0;
                            for dd in 0..dr {
                                acc += rraw[s][h * dr + dd] * l.bank[dd * ext + dist];
                            }
                            acc
                        } else {
                            0.0
                        };
                        scores.push(tau * (dotv * scale + rel));
                    }
                    let sink = if sk.is_empty() { 0.0 } else { sk[h] };
                    let mx = scores.iter().cloned().fold(sink, f32::max);
                    let mut den = (sink - mx).exp();
                    for sc in &scores {
                        den += (sc - mx).exp();
                    }
                    for (j, t) in (t0..=pos).enumerate() {
                        let w = (scores[j] - mx).exp() / den;
                        for dd in 0..hd {
                            cx[h * hd + dd] += w * vv[t * kvdim + kh * hd + dd];
                        }
                    }
                }
                if !l.ag.is_empty() {
                    let gt = matvec(&l.ag, &xq[s], qdim);
                    for j in 0..qdim {
                        cx[j] *= sigmoid(gt[j]);
                    }
                }
                outs[s] = matvec(&l.wo, &cx, d);
            }
            outs
        }

        /// The block attention residual: softmax over `nq` queries of the
        /// normalized block states (and the current state), each output a
        /// weighted mix of them.
        fn attn_res(&self, aq: &[f32], nq: usize, blocks: &[Vec<f32>], x: &[Vec<f32>]) -> Vec<Vec<f32>> {
            let d = self.d;
            let rows = x.len();
            // one flat [rows, d] output per query
            let mut outs = vec![vec![0.0; rows * d]; nq];
            let inv = 1.0 / (d as f32).sqrt();
            for s in 0..rows {
                let mut cand: Vec<Vec<f32>> = blocks
                    .iter()
                    .map(|b| I2::unorm(&b[s * d..(s + 1) * d], self.eps))
                    .collect();
                cand.push(I2::unorm(&x[s], self.eps));
                for i in 0..nq {
                    let q = &aq[i * d..(i + 1) * d];
                    let mut sc: Vec<f32> = cand.iter().map(|c| dot(q, c) * inv).collect();
                    softmax(&mut sc);
                    for (j, w) in sc.iter().enumerate() {
                        for dd in 0..d {
                            outs[i][s * d + dd] += w * cand[j][dd];
                        }
                    }
                }
            }
            outs
        }

        /// One loop-controller gate, per row: `h` and `msg` mixed by a
        /// rank-limited forget/gain pair, both normalized to form `z`.
        fn loop_gate(&self, h: &[f32], msg: &[f32], ctrl: &(Vec<f32>, Vec<f32>, Vec<f32>)) -> Vec<f32> {
            let d = self.d;
            let rows = h.len() / d;
            let (w, f, g) = ctrl;
            let rank = f.len() / d;
            let mut out = vec![0.0; h.len()];
            for s in 0..rows {
                let hr = &h[s * d..(s + 1) * d];
                let mr = &msg[s * d..(s + 1) * d];
                let mut cat = I2::unorm(hr, self.eps);
                cat.extend(I2::unorm(mr, self.eps));
                let z = matvec(w, &cat, rank);
                let fz = matvec(f, &z, d);
                let gz = matvec(g, &z, d);
                for i in 0..d {
                    out[s * d + i] = (1.0 - fz[i].tanh()) * hr[i] + gz[i].tanh() * mr[i];
                }
            }
            out
        }

        fn mlp(&self, l: &Ink2Layer, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
            let d = self.d;
            let ff = l.gate.len() / d;
            x.iter()
                .map(|xr| {
                    let g = matvec(&l.gate, xr, ff);
                    let u = matvec(&l.up, xr, ff);
                    let act: Vec<f32> = (0..ff).map(|i| situ_gate(g[i], u[i], 4.0, 25.0)).collect();
                    matvec(&l.down, &act, d)
                })
                .collect()
        }

        fn write_gguf(&self, path: &std::path::Path) {
            let d = self.d;
            let nl = self.n_layer();
            let qdim = self.qdim();
            let kvdim = self.kvdim();
            let a = "inkling2_loop";
            let ak = |s: &str| format!("{a}.{s}");
            let k_blocks = ak("block_count");
            let k_ctx = ak("context_length");
            let k_embd = ak("embedding_length");
            let k_ff = ak("feed_forward_length");
            let k_nh = ak("attention.head_count");
            let k_nkv = ak("attention.head_count_kv");
            let k_kl = ak("attention.key_length");
            let k_vl = ak("attention.value_length");
            let k_eps = ak("attention.layer_norm_rms_epsilon");
            let k_rbase = ak("rope.freq_base");
            let k_rdim = ak("rope.dimension_count");
            let k_rbd = ak("attention.relative_bias_dim");
            let k_rbe = ak("attention.relative_bias_extent");
            let k_sw = ak("attention.sliding_window");
            let k_swp = ak("attention.sliding_window_pattern");
            let k_conv = ak("sconv_kernel_size");
            let k_blk = ak("n_layers_per_attn_res_block");
            let k_qk = ak("qk_l2_clip_threshold");
            let k_rel = ak("rel_l2_clip_threshold");
            let k_gcap = ak("mlp_gate_softcap");
            let k_ucap = ak("mlp_up_softcap");
            let k_loops = ak("num_loops");
            let k_ls = ak("loop.core_start");
            let k_le = ak("loop.core_end");
            let k_lr = ak("loop.gate_rank");
            let k_lf = ak("log_scaling_n_floor");
            let k_la = ak("log_scaling_alpha");
            let u32s = |v: &[u32]| MetaValue::Array(v.iter().map(|&z| MetaValue::U32(z)).collect());
            let meta = vec![
                ("general.architecture", MetaValue::String(a.into())),
                (&k_blocks[..], MetaValue::U32(nl as u32)),
                (&k_ctx[..], MetaValue::U32(64)),
                (&k_embd[..], MetaValue::U32(d as u32)),
                (&k_ff[..], MetaValue::U32(4)),
                (&k_nh[..], MetaValue::U32(self.nh as u32)),
                (&k_nkv[..], u32s(&vec![self.kvh as u32; nl])),
                (&k_kl[..], MetaValue::U32(self.hd as u32)),
                (&k_vl[..], MetaValue::U32(self.hd as u32)),
                (&k_eps[..], MetaValue::F32(self.eps)),
                (&k_rbase[..], MetaValue::F32(10000.0)),
                (&k_rdim[..], MetaValue::U32(2)),
                (&k_rbd[..], MetaValue::U32(self.dr as u32)),
                (&k_rbe[..], MetaValue::U32(self.ext as u32)),
                (&k_sw[..], u32s(&(0..nl).map(|li| if li % 2 == 0 { self.window as u32 } else { 0 }).collect::<Vec<_>>())),
                (&k_swp[..], MetaValue::Array((0..nl).map(|li| MetaValue::Bool(li % 2 == 0)).collect())),
                (&k_conv[..], MetaValue::U32(self.k as u32)),
                (&k_blk[..], MetaValue::U32(self.block as u32)),
                (&k_qk[..], MetaValue::F32(self.qk_clip)),
                (&k_rel[..], MetaValue::F32(self.rel_clip)),
                (&k_gcap[..], MetaValue::F32(4.0)),
                (&k_ucap[..], MetaValue::F32(25.0)),
                (&k_loops[..], MetaValue::U32(self.passes as u32)),
                (&k_ls[..], MetaValue::U32(self.loop_start as u32)),
                (&k_le[..], MetaValue::U32(self.loop_end as u32)),
                (&k_lr[..], MetaValue::U32(2)),
                (&k_lf[..], MetaValue::F32(self.log_floor)),
                (&k_la[..], MetaValue::F32(self.log_alpha)),
                (
                    "tokenizer.ggml.tokens",
                    MetaValue::Array(
                        (0..self.vocab)
                            .map(|i| MetaValue::String(format!("t{i}")))
                            .collect(),
                    ),
                ),
            ];
            let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
                ("token_embd.weight".into(), vec![d as u64, self.vocab as u64], self.embd.clone()),
                ("output_norm.weight".into(), vec![d as u64], self.out_norm.clone()),
                ("output.weight".into(), vec![d as u64, self.vocab as u64], self.out_w.clone()),
                ("output_res_query.weight".into(), vec![d as u64, d as u64], self.out_q.clone()),
                (
                    "loop_msg_query.weight".into(),
                    vec![d as u64, (self.loop_q.len() / d) as u64],
                    self.loop_q.clone(),
                ),
            ];
            for (li, l) in self.layers.iter().enumerate() {
                let p = |s: &str| format!("blk.{li}.{s}");
                owned.push((p("attn_norm.weight"), vec![d as u64], l.in_ln.clone()));
                owned.push((p("ffn_norm.weight"), vec![d as u64], l.post_ln.clone()));
                owned.push((p("attn_q.weight"), vec![d as u64, qdim as u64], l.wq.clone()));
                owned.push((p("attn_k.weight"), vec![d as u64, kvdim as u64], l.wk.clone()));
                owned.push((p("attn_v.weight"), vec![d as u64, kvdim as u64], l.wv.clone()));
                owned.push((p("attn_r.weight"), vec![d as u64, (self.nh * self.dr) as u64], l.wr.clone()));
                owned.push((p("attn_output.weight"), vec![qdim as u64, d as u64], l.wo.clone()));
                if !l.ag.is_empty() {
                    owned.push((p("attn_gate.weight"), vec![d as u64, qdim as u64], l.ag.clone()));
                }
                if !l.sink.is_empty() {
                    owned.push((p("attn_sink_proj.weight"), vec![d as u64, self.nh as u64], l.sink.clone()));
                }
                if !l.q_clip.is_empty() {
                    owned.push((p("attn_q_clip.weight"), vec![qdim as u64], l.q_clip.clone()));
                }
                if !l.r_clip.is_empty() {
                    owned.push((p("attn_r_clip.weight"), vec![(self.nh * self.dr) as u64], l.r_clip.clone()));
                }
                if l.bank_bias {
                    // [ext, dr] on disk, the loader transposes it to bank[dd*ext + e]
                    let mut t = Vec::with_capacity(self.ext * self.dr);
                    for e in 0..self.ext {
                        for dd in 0..self.dr {
                            t.push(l.bank[dd * self.ext + e]);
                        }
                    }
                    owned.push((p("attn_rel_bias.weight"), vec![self.dr as u64, self.ext as u64], t));
                } else {
                    owned.push((p("attn_rel_proj.weight"), vec![self.ext as u64, self.dr as u64], l.bank.clone()));
                }
                if !l.aq.is_empty() {
                    let nq = l.aq.len() / d;
                    owned.push((p("attn_res_query.weight"), vec![d as u64, (nq * d) as u64], l.aq.clone()));
                }
                if !l.mq.is_empty() {
                    owned.push((p("ffn_res_query.weight"), vec![d as u64, d as u64], l.mq.clone()));
                }
                if !l.local {
                    owned.push((p("attn_q_in_norm.weight"), vec![d as u64], l.q_in.clone()));
                    owned.push((p("attn_k_in_norm.weight"), vec![d as u64], l.k_in.clone()));
                    owned.push((p("attn_v_in_norm.weight"), vec![d as u64], l.v_in.clone()));
                }
                // A local layer's GGUF taps are folded: residual and
                // 1/sqrt(K+1) live in them, and the loader unfolds them back
                // to the plain kernel. A global layer's static taps are the
                // plain kernel, which the loader reorders lag-major.
                let sq = ((self.k + 1) as f32).sqrt();
                let fold = |taps: &[f32]| -> Vec<f32> {
                    let mut o: Vec<f32> = taps.iter().map(|v| v / sq).collect();
                    for ch in 0..taps.len() / self.k {
                        o[ch * self.k + (self.k - 1)] += 1.0 / sq;
                    }
                    o
                };
                let kv_taps = |taps: &[f32], local: bool| if local { fold(taps) } else { taps.to_vec() };
                owned.push((p("shortconv_k.weight"), vec![self.k as u64, kvdim as u64], kv_taps(&l.k_taps, l.local)));
                owned.push((p("shortconv_v.weight"), vec![self.k as u64, kvdim as u64], kv_taps(&l.v_taps, l.local)));
                if !l.k_dyn.is_empty() {
                    owned.push((p("shortconv_k_dyn.weight"), vec![d as u64, (kvdim * self.k) as u64], l.k_dyn.clone()));
                    owned.push((p("shortconv_v_dyn.weight"), vec![d as u64, (kvdim * self.k) as u64], l.v_dyn.clone()));
                }
                owned.push((p("shortconv_attn.weight"), vec![self.k as u64, d as u64], fold(&l.a_taps)));
                owned.push((p("shortconv_mlp.weight"), vec![self.k as u64, d as u64], fold(&l.m_taps)));
                for (c, (w, f, g)) in l.ctrl.iter().enumerate() {
                    let names = ["q", "k", "v", "ffn"];
                    let nm = names[c];
                    owned.push((p(&format!("loop_{nm}_ctrl_down.weight")), vec![(2 * d) as u64, 2], w.clone()));
                    owned.push((p(&format!("loop_{nm}_ctrl_forget.weight")), vec![2, d as u64], f.clone()));
                    owned.push((p(&format!("loop_{nm}_ctrl_gain.weight")), vec![2, d as u64], g.clone()));
                }
                let ff = l.gate.len() / d;
                owned.push((p("ffn_gate.weight"), vec![d as u64, ff as u64], l.gate.clone()));
                owned.push((p("ffn_up.weight"), vec![d as u64, ff as u64], l.up.clone()));
                owned.push((p("ffn_down.weight"), vec![ff as u64, d as u64], l.down.clone()));
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(n, dm, dt)| (n.as_str(), dm.clone(), dt.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    fn rows_split(x: &[f32], d: usize) -> Vec<Vec<f32>> {
        x.chunks(d).map(|r| r.to_vec()).collect()
    }

    struct GlmFixture {
        e: usize,
        vocab: usize,
        n_layer: usize,
        hc: usize,
        hc_iters: usize,
        hc_eps: f32,
        nh: usize,
        hd: usize,
        k: usize,
        heads: usize,
        nope: usize,
        vh: usize,
        kvl: usize,
        ql: usize,
        ih: usize,
        id: usize,
        topk_index: usize,
        kpool: usize,
        tail: bool,
        n_expert: usize,
        topk: usize,
        n_ff: usize,
        n_shared: usize,
        route_scale: f32,
        swiglu_limit: f32,
        gate_lb: f32,
        eps: f32,
        embd: Vec<f32>,
        out_norm: Vec<f32>,
        layers: Vec<GlmLayer>,
    }

    impl GlmFixture {
        fn new() -> Self {
            let mut r = Lcg(0x6d1c_2f45);
            let (e, vocab, n_layer) = (8, 6, 2);
            let (nh, hd, k) = (2, 2, 2);
            let (heads, nope, vh, kvl, ql) = (2, 4, 2, 3, 4);
            let (ih, id, topk_index, kpool) = (2, 2, 4, 2);
            let (n_expert, topk, n_ff, n_shared) = (3, 2, 4, 2);
            let (hc, hc_iters, hc_eps) = (2, 2, 1e-6);
            let width = nh * hd;
            let mix_count = (2 + hc) * hc;
            let layers = (0..n_layer)
                .map(|li| {
                    let kda = li == 0;
                    let mix = |r: &mut Lcg| GlmMix {
                        f: r.vec(mix_count * hc * e, 0.5),
                        base: r.vec(mix_count, 0.5),
                        scale: [1.0 + r.next(), 1.0 + r.next(), 1.0 + r.next()],
                    };
                    let hc_attn = mix(&mut r);
                    let hc_ffn = mix(&mut r);
                    GlmLayer {
                        kda,
                        attn_norm: r.unit(e),
                        ffn_norm: r.unit(e),
                        hc_attn,
                        hc_ffn,
                        wq: if kda {
                            r.vec(width * e, 1.0)
                        } else {
                            Vec::new()
                        },
                        wk: if kda {
                            r.vec(width * e, 1.0)
                        } else {
                            Vec::new()
                        },
                        wv: if kda {
                            r.vec(width * e, 1.0)
                        } else {
                            Vec::new()
                        },
                        ga: if kda { r.vec(hd * e, 1.0) } else { Vec::new() },
                        gb: if kda {
                            r.vec(width * hd, 1.0)
                        } else {
                            Vec::new()
                        },
                        wo: if kda {
                            r.vec(e * width, 1.0)
                        } else {
                            Vec::new()
                        },
                        fa: if kda { r.vec(hd * e, 1.0) } else { Vec::new() },
                        fb: if kda {
                            r.vec(width * hd, 1.0)
                        } else {
                            Vec::new()
                        },
                        beta: if kda { r.vec(nh * e, 1.0) } else { Vec::new() },
                        conv_q: if kda {
                            r.vec(width * k, 1.0)
                        } else {
                            Vec::new()
                        },
                        conv_k: if kda {
                            r.vec(width * k, 1.0)
                        } else {
                            Vec::new()
                        },
                        conv_v: if kda {
                            r.vec(width * k, 1.0)
                        } else {
                            Vec::new()
                        },
                        dt: if kda { r.vec(width, 1.0) } else { Vec::new() },
                        // a real file stores -exp(A_log)
                        ssm_a: if kda {
                            r.vec(nh, 1.0).iter().map(|v| -v.abs() - 0.1).collect()
                        } else {
                            Vec::new()
                        },
                        onorm: if kda { r.unit(hd) } else { Vec::new() },
                        q_a: if kda { Vec::new() } else { r.vec(ql * e, 1.0) },
                        q_a_norm: if kda { Vec::new() } else { r.unit(ql) },
                        q_b: if kda {
                            Vec::new()
                        } else {
                            r.vec(heads * nope * ql, 1.0)
                        },
                        kv_a: if kda { Vec::new() } else { r.vec(kvl * e, 1.0) },
                        kv_a_norm: if kda { Vec::new() } else { r.unit(kvl) },
                        k_b: if kda {
                            Vec::new()
                        } else {
                            r.vec(heads * kvl * nope, 1.0)
                        },
                        v_b: if kda {
                            Vec::new()
                        } else {
                            r.vec(heads * vh * kvl, 1.0)
                        },
                        mla_o: if kda {
                            Vec::new()
                        } else {
                            r.vec(e * heads * vh, 1.0)
                        },
                        iwq: if kda {
                            Vec::new()
                        } else {
                            r.vec(ih * id * ql, 1.0)
                        },
                        iwk: if kda { Vec::new() } else { r.vec(id * e, 1.0) },
                        iwp: if kda { Vec::new() } else { r.vec(ih * e, 1.0) },
                        ikn_w: if kda { Vec::new() } else { r.unit(id) },
                        ikn_b: if kda { Vec::new() } else { r.vec(id, 0.5) },
                        iape: if kda {
                            Vec::new()
                        } else {
                            r.vec(kpool * id, 0.5)
                        },
                        ikpg: if kda { Vec::new() } else { r.vec(id * e, 1.0) },
                        router: r.vec(n_expert * e, 1.0),
                        rbias: r.vec(n_expert, 0.5),
                        sh_gate: r.vec(n_shared * n_ff * e, 1.0),
                        sh_up: r.vec(n_shared * n_ff * e, 1.0),
                        sh_down: r.vec(n_shared * e * n_ff, 1.0),
                        exp_gate: r.vec(n_expert * n_ff * e, 1.0),
                        exp_up: r.vec(n_expert * n_ff * e, 1.0),
                        exp_down: r.vec(n_expert * e * n_ff, 1.0),
                    }
                })
                .collect();
            Self {
                e,
                vocab,
                n_layer,
                hc,
                hc_iters,
                hc_eps,
                nh,
                hd,
                k,
                heads,
                nope,
                vh,
                kvl,
                ql,
                ih,
                id,
                topk_index,
                kpool,
                tail: true,
                n_expert,
                topk,
                n_ff,
                n_shared,
                route_scale: 2.0,
                swiglu_limit: 2.0,
                gate_lb: -5.0,
                eps: 1e-5,
                embd: r.vec(vocab * e, 0.5),
                out_norm: r.unit(e),
                layers,
            }
        }
    }

    impl GlmFixture {
        /// The mHC split: the pre and post stream weights and the `hc x hc`
        /// combination matrix, Sinkhorn-normalized.
        fn split_sinkhorn(&self, mixes: &[f32], mix: &GlmMix) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let (hc, eps) = (self.hc, self.hc_eps);
            let mut pre = vec![0f32; hc];
            let mut post = vec![0f32; hc];
            let mut comb = vec![0f32; hc * hc];
            for i in 0..hc {
                pre[i] = sigmoid(mixes[i] * mix.scale[0] + mix.base[i]) + eps;
                post[i] = 2.0 * sigmoid(mixes[hc + i] * mix.scale[1] + mix.base[hc + i]);
            }
            for row in 0..hc {
                let mut maximum = f32::NEG_INFINITY;
                for column in 0..hc {
                    let index = 2 * hc + row * hc + column;
                    comb[row * hc + column] = mixes[index] * mix.scale[2] + mix.base[index];
                    maximum = maximum.max(comb[row * hc + column]);
                }
                let mut sum = 0f32;
                for column in 0..hc {
                    let value = (comb[row * hc + column] - maximum).exp();
                    comb[row * hc + column] = value;
                    sum += value;
                }
                for column in 0..hc {
                    comb[row * hc + column] = comb[row * hc + column] / sum + eps;
                }
            }
            // one column pass before the iterations, then a row pass and a
            // column pass each time
            for column in 0..hc {
                let sum: f32 = (0..hc).map(|row| comb[row * hc + column]).sum();
                for row in 0..hc {
                    comb[row * hc + column] /= sum + eps;
                }
            }
            for _ in 1..self.hc_iters {
                for row in 0..hc {
                    let sum: f32 = (0..hc).map(|column| comb[row * hc + column]).sum();
                    for column in 0..hc {
                        comb[row * hc + column] /= sum + eps;
                    }
                }
                for column in 0..hc {
                    let sum: f32 = (0..hc).map(|row| comb[row * hc + column]).sum();
                    for row in 0..hc {
                        comb[row * hc + column] /= sum + eps;
                    }
                }
            }
            (pre, post, comb)
        }

        fn hc_enter(&self, input: &[Vec<f32>], mix: &GlmMix) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let (hc, d) = (self.hc, self.e);
            let flat: Vec<f32> = input.iter().flatten().copied().collect();
            let mean_square: f32 = flat.iter().map(|v| v * v).sum();
            let inverse_rms = 1.0 / (mean_square / flat.len() as f32 + self.eps).sqrt();
            let mut mixes = vec![0f32; (2 + hc) * hc];
            for (row, m) in mixes.iter_mut().enumerate() {
                *m = dot(&mix.f[row * flat.len()..(row + 1) * flat.len()], &flat) * inverse_rms;
            }
            let (pre, post, comb) = self.split_sinkhorn(&mixes, mix);
            let mut out = vec![0f32; d];
            for (column, o) in out.iter_mut().enumerate() {
                for (copy, &p) in pre.iter().enumerate() {
                    *o += p * input[copy][column];
                }
            }
            (out, post, comb)
        }

        fn hc_exit(
            &self,
            residual: &[Vec<f32>],
            branch: &[f32],
            post: &[f32],
            comb: &[f32],
        ) -> Vec<Vec<f32>> {
            let (hc, d) = (self.hc, self.e);
            (0..hc)
                .map(|destination| {
                    let mut out = vec![0f32; d];
                    for (column, o) in out.iter_mut().enumerate() {
                        for source in 0..hc {
                            *o += comb[source * hc + destination] * residual[source][column];
                        }
                        *o += post[destination] * branch[column];
                    }
                    out
                })
                .collect()
        }

        fn kda(
            &self,
            l: &GlmLayer,
            rec: &mut [f32],
            ring: &mut [Vec<f32>; 3],
            h: &[f32],
        ) -> Vec<f32> {
            let (hd, nh, k) = (self.hd, self.nh, self.k);
            let width = nh * hd;
            let mut q = matvec(&l.wq, h, width);
            let mut kx = matvec(&l.wk, h, width);
            let mut v = matvec(&l.wv, h, width);
            let low = matvec(&l.ga, h, hd);
            let gate = matvec(&l.gb, &low, width);
            let low = matvec(&l.fa, h, hd);
            let decay = matvec(&l.fb, &low, width);
            let braw = matvec(&l.beta, h, nh);
            let conv = |taps: &[f32], vec: &mut [f32], ring: &mut [f32]| {
                for d in 0..width {
                    let win = &mut ring[d * k..(d + 1) * k];
                    win.rotate_left(1);
                    win[k - 1] = vec[d];
                    let mut acc = 0f32;
                    for j in 0..k {
                        acc += taps[d * k + j] * win[j];
                    }
                    vec[d] = silu(acc);
                }
            };
            let [rq, rk, rv] = ring;
            conv(&l.conv_q, &mut q, rq);
            conv(&l.conv_k, &mut kx, rk);
            conv(&l.conv_v, &mut v, rv);
            let qscale = 1.0 / (hd as f32).sqrt();
            let mut on = vec![0f32; width];
            for hh in 0..nh {
                let o = hh * hd;
                let (mut sq, mut sk) = (0f32, 0f32);
                for i in 0..hd {
                    sq += q[o + i] * q[o + i];
                    sk += kx[o + i] * kx[o + i];
                }
                sq = 1.0 / (sq + 1e-6).sqrt();
                sk = 1.0 / (sk + 1e-6).sqrt();
                let qn: Vec<f32> = (0..hd).map(|i| q[o + i] * sq * qscale).collect();
                let kn: Vec<f32> = (0..hd).map(|i| kx[o + i] * sk).collect();
                let alpha: Vec<f32> = (0..hd)
                    .map(|i| {
                        // the file stores ssm_a = -A, and the decay uses A
                        (self.gate_lb * sigmoid(-l.ssm_a[hh] * (decay[o + i] + l.dt[o + i]))).exp()
                    })
                    .collect();
                let beta = sigmoid(braw[hh]);
                let s = &mut rec[hh * hd * hd..(hh + 1) * hd * hd];
                let mut ks = vec![0f32; hd];
                for i in 0..hd {
                    for j in 0..hd {
                        s[i * hd + j] *= alpha[i];
                        ks[j] += kn[i] * s[i * hd + j];
                    }
                }
                let vt: Vec<f32> = (0..hd).map(|j| (v[o + j] - ks[j]) * beta).collect();
                let mut oh = vec![0f32; hd];
                for i in 0..hd {
                    for j in 0..hd {
                        s[i * hd + j] += kn[i] * vt[j];
                        oh[j] += qn[i] * s[i * hd + j];
                    }
                }
                let ms: f32 = oh.iter().map(|x| x * x).sum();
                let rr = 1.0 / (ms / hd as f32 + self.eps).sqrt();
                for j in 0..hd {
                    on[o + j] = oh[j] * rr * l.onorm[j] * sigmoid(gate[o + j]);
                }
            }
            matvec(&l.wo, &on, self.e)
        }

        /// The sparse indexer for one query: pool the keys, score every pool
        /// that ends before the query, keep the best ones and append the tail
        /// pool. Unselected slots are -1.
        fn index_select(
            &self,
            iq: &[f32],
            head_w: &[f32],
            keys: &[f32],
            gates: &[f32],
            ape: &[f32],
            query: usize,
        ) -> Vec<i32> {
            let (ih, id, pool, topk) = (self.ih, self.id, self.kpool, self.topk_index);
            let width = if self.tail { topk + pool - 1 } else { topk };
            let sequence = query + 1;
            let pools = sequence.div_ceil(pool);
            let mut row = vec![-1i32; width];
            let mut pooled = vec![0f32; pools * id];
            for p in 0..pools {
                let start = p * pool;
                if start + pool > sequence {
                    continue;
                }
                for d in 0..id {
                    let logit = |j: usize| gates[(start + j) * id + d] + ape[j * id + d];
                    let maximum = (0..pool).fold(f32::NEG_INFINITY, |m, j| m.max(logit(j)));
                    let total: f32 = (0..pool).map(|j| (logit(j) - maximum).exp()).sum();
                    let mut mixed = 0f32;
                    for j in 0..pool {
                        mixed += (logit(j) - maximum).exp() / total * keys[(start + j) * id + d];
                    }
                    pooled[p * id + d] = mixed;
                }
            }
            let scale = 1.0 / (id as f32).sqrt();
            let mut scores = vec![f32::NEG_INFINITY; pools];
            for (p, score) in scores.iter_mut().enumerate() {
                if (p + 1) * pool - 1 > query {
                    continue;
                }
                let mut value = 0f32;
                for hh in 0..ih {
                    let d0 = dot(&iq[hh * id..(hh + 1) * id], &pooled[p * id..(p + 1) * id]);
                    if d0 > 0.0 {
                        value += head_w[hh] * d0 * scale;
                    }
                }
                *score = value;
            }
            let mut taken = vec![false; pools];
            for rank in 0..topk / pool {
                let mut best = usize::MAX;
                for p in 0..pools {
                    if taken[p] || scores[p] == f32::NEG_INFINITY {
                        continue;
                    }
                    if best == usize::MAX || scores[p] > scores[best] {
                        best = p;
                    }
                }
                if best == usize::MAX {
                    break;
                }
                taken[best] = true;
                for j in 0..pool {
                    row[rank * pool + j] = (best * pool + j) as i32;
                }
            }
            if self.tail {
                let tail = sequence % pool;
                let tail_start = sequence - tail;
                for j in 0..tail.min(pool - 1) {
                    row[topk + j] = (tail_start + j) as i32;
                }
            }
            row
        }

        #[allow(clippy::too_many_arguments)]
        fn mla(
            &self,
            l: &GlmLayer,
            latent: &mut [f32],
            keys: &mut [f32],
            gates: &mut [f32],
            h: &[f32],
            pos: usize,
        ) -> Vec<f32> {
            let (heads, nope, vh, kvl, ih, id) =
                (self.heads, self.nope, self.vh, self.kvl, self.ih, self.id);
            let qr = rmsnorm(&matvec(&l.q_a, h, self.ql), &l.q_a_norm, self.eps);
            let iq = matvec(&l.iwq, &qr, ih * id);
            let q = matvec(&l.q_b, &qr, heads * nope);
            let lat = rmsnorm(&matvec(&l.kv_a, h, kvl), &l.kv_a_norm, self.eps);
            latent[pos * kvl..(pos + 1) * kvl].copy_from_slice(&lat);
            // the indexer's key is layer-normalized with its own epsilon
            let raw = matvec(&l.iwk, h, id);
            let mean = raw.iter().sum::<f32>() / id as f32;
            let variance = raw.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
            let inverse = 1.0 / (variance + 1e-5).sqrt();
            for (d, k) in raw.iter().enumerate() {
                keys[pos * id + d] = (k - mean) * inverse * l.ikn_w[d] + l.ikn_b[d];
            }
            let gate_row = matvec(&l.ikpg, h, id);
            gates[pos * id..(pos + 1) * id].copy_from_slice(&gate_row);
            let head_w: Vec<f32> = matvec(&l.iwp, h, ih)
                .iter()
                .map(|v| v / (ih as f32).sqrt())
                .collect();
            let selected = self.index_select(&iq, &head_w, keys, gates, &l.iape, pos);
            let seen = pos + 1;
            let scale = 1.0 / (nope as f32).sqrt();
            let mut context = vec![0f32; heads * vh];
            for hh in 0..heads {
                let mut qa = vec![0f32; kvl];
                for d in 0..nope {
                    for r in 0..kvl {
                        qa[r] += q[hh * nope + d] * l.k_b[(hh * kvl + r) * nope + d];
                    }
                }
                let mut scores = vec![0f32; selected.len()];
                let mut used = 0;
                let mut top = f32::NEG_INFINITY;
                for &at in &selected {
                    if at < 0 || at as usize >= seen {
                        continue;
                    }
                    let at = at as usize;
                    scores[used] = dot(&qa, &latent[at * kvl..(at + 1) * kvl]) * scale;
                    top = top.max(scores[used]);
                    used += 1;
                }
                if used == 0 {
                    continue;
                }
                let mut total = 0f64;
                for s in scores[..used].iter_mut() {
                    *s = (*s - top).exp();
                    total += *s as f64;
                }
                let mut pooled = vec![0f32; kvl];
                let mut slot = 0;
                for &at in &selected {
                    if at < 0 || at as usize >= seen {
                        continue;
                    }
                    let weight = (scores[slot] as f64 / total) as f32;
                    slot += 1;
                    for (c, p) in pooled.iter_mut().enumerate() {
                        *p += weight * latent[at as usize * kvl + c];
                    }
                }
                for j in 0..vh {
                    let row = &l.v_b[(hh * vh + j) * kvl..(hh * vh + j + 1) * kvl];
                    context[hh * vh + j] = dot(row, &pooled);
                }
            }
            matvec(&l.mla_o, &context, self.e)
        }

        fn ffn(&self, l: &GlmLayer, h: &[f32]) -> Vec<f32> {
            let (e, nff, ns, limit) = (self.e, self.n_ff, self.n_shared, self.swiglu_limit);
            let act = |g: f32, u: f32| silu(g.min(limit)) * u.clamp(-limit, limit);
            let logits: Vec<f32> = matvec(&l.router, h, self.n_expert)
                .iter()
                .map(|v| sigmoid(*v))
                .collect();
            let mut order: Vec<usize> = (0..self.n_expert).collect();
            order.sort_unstable_by(|&a, &b| {
                (logits[b] + l.rbias[b]).total_cmp(&(logits[a] + l.rbias[a]))
            });
            let chosen = &order[..self.topk];
            let wsum: f32 = chosen.iter().map(|&x| logits[x]).sum();
            let mut out = vec![0f32; e];
            for &x in chosen {
                let gate = matvec(&l.exp_gate[x * nff * e..(x + 1) * nff * e], h, nff);
                let up = matvec(&l.exp_up[x * nff * e..(x + 1) * nff * e], h, nff);
                let mid: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| act(g, u)).collect();
                let down = matvec(&l.exp_down[x * e * nff..(x + 1) * e * nff], &mid, e);
                let w = self.route_scale * logits[x] / wsum;
                for (o, d) in out.iter_mut().zip(&down) {
                    *o += w * d;
                }
            }
            // the shared experts run unweighted, each one its own FFN
            for j in 0..ns {
                let gate = matvec(&l.sh_gate[j * nff * e..(j + 1) * nff * e], h, nff);
                let up = matvec(&l.sh_up[j * nff * e..(j + 1) * nff * e], h, nff);
                let mid: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| act(g, u)).collect();
                let down = matvec(&l.sh_down[j * e * nff..(j + 1) * e * nff], &mid, e);
                for (o, d) in out.iter_mut().zip(&down) {
                    *o += d;
                }
            }
            out
        }

        fn forward(&self, tokens: &[u32]) -> Vec<f32> {
            let (d, hc) = (self.e, self.hc);
            let n_ctx = 16;
            let mut x: Vec<Vec<Vec<f32>>> = tokens
                .iter()
                .map(|&t| {
                    let row = self.embd[t as usize * d..(t as usize + 1) * d].to_vec();
                    vec![row; hc]
                })
                .collect();
            let mut latent: Vec<Vec<f32>> = self
                .layers
                .iter()
                .map(|l| {
                    if l.kda {
                        Vec::new()
                    } else {
                        vec![0f32; n_ctx * self.kvl]
                    }
                })
                .collect();
            let mut keys: Vec<Vec<f32>> = self
                .layers
                .iter()
                .map(|l| {
                    if l.kda {
                        Vec::new()
                    } else {
                        vec![0f32; n_ctx * self.id]
                    }
                })
                .collect();
            let mut gates: Vec<Vec<f32>> = self
                .layers
                .iter()
                .map(|l| {
                    if l.kda {
                        Vec::new()
                    } else {
                        vec![0f32; n_ctx * self.id]
                    }
                })
                .collect();
            let mut rec: Vec<Vec<f32>> = self
                .layers
                .iter()
                .map(|l| {
                    if l.kda {
                        vec![0f32; self.nh * self.hd * self.hd]
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            let mut rings: Vec<[Vec<f32>; 3]> = self
                .layers
                .iter()
                .map(|l| {
                    let n = self.nh * self.hd * self.k;
                    if l.kda {
                        [vec![0f32; n], vec![0f32; n], vec![0f32; n]]
                    } else {
                        [Vec::new(), Vec::new(), Vec::new()]
                    }
                })
                .collect();
            for (li, l) in self.layers.iter().enumerate() {
                for (b, row) in x.iter_mut().enumerate() {
                    let (collapsed, post, comb) = self.hc_enter(row, &l.hc_attn);
                    let normed = rmsnorm(&collapsed, &l.attn_norm, self.eps);
                    let branch = if l.kda {
                        self.kda(l, &mut rec[li], &mut rings[li], &normed)
                    } else {
                        self.mla(
                            l,
                            &mut latent[li],
                            &mut keys[li],
                            &mut gates[li],
                            &normed,
                            b,
                        )
                    };
                    *row = self.hc_exit(row, &branch, &post, &comb);
                }
                for row in x.iter_mut() {
                    let (collapsed, post, comb) = self.hc_enter(row, &l.hc_ffn);
                    let normed = rmsnorm(&collapsed, &l.ffn_norm, self.eps);
                    let branch = self.ffn(l, &normed);
                    *row = self.hc_exit(row, &branch, &post, &comb);
                }
            }
            // the streams collapse by an unweighted mean, then the head
            // projects the last row
            let last = &x[tokens.len() - 1];
            let mut mean = vec![0f32; d];
            for stream in last {
                for (m, &v) in mean.iter_mut().zip(stream) {
                    *m += v / hc as f32;
                }
            }
            let normed = rmsnorm(&mean, &self.out_norm, self.eps);
            matvec(&self.embd, &normed, self.vocab)
        }
    }

    impl GlmFixture {
        fn write_gguf(&self, path: &std::path::Path) {
            let (e, hc, nh, hd, k) = (self.e, self.hc, self.nh, self.hd, self.k);
            let (heads, nope, vh, kvl, ql) = (self.heads, self.nope, self.vh, self.kvl, self.ql);
            let (ih, id, kpool, topk) = (self.ih, self.id, self.kpool, self.topk_index);
            let (n_ff, n_shared, n_expert) = (self.n_ff, self.n_shared, self.n_expert);
            let width = nh * hd;
            let mix_count = (2 + hc) * hc;
            let meta: Vec<(&str, MetaValue)> = vec![
                (
                    "general.architecture",
                    MetaValue::String("glm5-next".into()),
                ),
                ("glm5-next.context_length", MetaValue::U32(16)),
                ("glm5-next.embedding_length", MetaValue::U32(e as u32)),
                ("glm5-next.block_count", MetaValue::U32(self.n_layer as u32)),
                ("glm5-next.feed_forward_length", MetaValue::U32(n_ff as u32)),
                (
                    "glm5-next.expert_feed_forward_length",
                    MetaValue::U32(n_ff as u32),
                ),
                ("glm5-next.expert_count", MetaValue::U32(n_expert as u32)),
                (
                    "glm5-next.expert_used_count",
                    MetaValue::U32(self.topk as u32),
                ),
                (
                    "glm5-next.expert_shared_count",
                    MetaValue::U32(n_shared as u32),
                ),
                (
                    "glm5-next.expert_weights_scale",
                    MetaValue::F32(self.route_scale),
                ),
                ("glm5-next.attention.head_count", MetaValue::U32(nh as u32)),
                (
                    "glm5-next.attention.key_length",
                    MetaValue::U32(nope as u32),
                ),
                (
                    "glm5-next.attention.value_length",
                    MetaValue::U32(vh as u32),
                ),
                (
                    "glm5-next.attention.layer_norm_rms_epsilon",
                    MetaValue::F32(self.eps),
                ),
                (
                    "glm5-next.attention.kv_lora_rank",
                    MetaValue::U32(kvl as u32),
                ),
                (
                    "glm5-next.attention.key_length_mla",
                    MetaValue::U32(nope as u32),
                ),
                (
                    "glm5-next.attention.value_length_mla",
                    MetaValue::U32(vh as u32),
                ),
                (
                    "glm5-next.linear_attn.head_count",
                    MetaValue::U32(nh as u32),
                ),
                ("glm5-next.linear_attn.head_dim", MetaValue::U32(hd as u32)),
                (
                    "glm5-next.linear_attn.conv_kernel",
                    MetaValue::U32(k as u32),
                ),
                (
                    "glm5-next.linear_attn.gate_lower_bound",
                    MetaValue::F32(self.gate_lb),
                ),
                ("glm5-next.hc_mult", MetaValue::U32(hc as u32)),
                ("glm5-next.hc_iters", MetaValue::U32(self.hc_iters as u32)),
                ("glm5-next.hc_eps", MetaValue::F32(self.hc_eps)),
                ("glm5-next.swiglu_limit", MetaValue::F32(self.swiglu_limit)),
                ("glm5-next.index_topk", MetaValue::U32(topk as u32)),
                ("glm5-next.index_nh", MetaValue::U32(ih as u32)),
                ("glm5-next.index_hd", MetaValue::U32(id as u32)),
                ("glm5-next.index_kpool", MetaValue::U32(kpool as u32)),
                ("glm5-next.index_kpool_tail", MetaValue::Bool(self.tail)),
                (
                    "tokenizer.ggml.tokens",
                    MetaValue::Array(
                        (0..self.vocab)
                            .map(|i| MetaValue::String(format!("t{i}")))
                            .collect(),
                    ),
                ),
            ];
            let mut owned: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
                (
                    "token_embd.weight".into(),
                    vec![e as u64, self.vocab as u64],
                    self.embd.clone(),
                ),
                (
                    "output_norm.weight".into(),
                    vec![e as u64],
                    self.out_norm.clone(),
                ),
            ];
            for (li, l) in self.layers.iter().enumerate() {
                let p = |s: &str| format!("blk.{li}.{s}");
                owned.push((p("attn_norm.weight"), vec![e as u64], l.attn_norm.clone()));
                owned.push((p("ffn_norm.weight"), vec![e as u64], l.ffn_norm.clone()));
                for (site, mix) in [("attn", &l.hc_attn), ("ffn", &l.hc_ffn)] {
                    owned.push((
                        p(&format!("hc_{site}_fn.weight")),
                        vec![mix_count as u64, (hc * e) as u64],
                        mix.f.clone(),
                    ));
                    owned.push((
                        p(&format!("hc_{site}_base.weight")),
                        vec![mix_count as u64],
                        mix.base.clone(),
                    ));
                    owned.push((
                        p(&format!("hc_{site}_scale.weight")),
                        vec![3],
                        mix.scale.to_vec(),
                    ));
                }
                if l.kda {
                    owned.push((
                        p("attn_q.weight"),
                        vec![e as u64, width as u64],
                        l.wq.clone(),
                    ));
                    owned.push((
                        p("attn_k.weight"),
                        vec![e as u64, width as u64],
                        l.wk.clone(),
                    ));
                    owned.push((
                        p("attn_v.weight"),
                        vec![e as u64, width as u64],
                        l.wv.clone(),
                    ));
                    owned.push((p("ssm_g_a.weight"), vec![e as u64, hd as u64], l.ga.clone()));
                    owned.push((
                        p("ssm_g_b.weight"),
                        vec![hd as u64, width as u64],
                        l.gb.clone(),
                    ));
                    owned.push((
                        p("attn_output.weight"),
                        vec![width as u64, e as u64],
                        l.wo.clone(),
                    ));
                    owned.push((p("ssm_f_a.weight"), vec![e as u64, hd as u64], l.fa.clone()));
                    owned.push((
                        p("ssm_f_b.weight"),
                        vec![hd as u64, width as u64],
                        l.fb.clone(),
                    ));
                    owned.push((
                        p("ssm_beta.weight"),
                        vec![e as u64, nh as u64],
                        l.beta.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d_q.weight"),
                        vec![k as u64, width as u64],
                        l.conv_q.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d_k.weight"),
                        vec![k as u64, width as u64],
                        l.conv_k.clone(),
                    ));
                    owned.push((
                        p("ssm_conv1d_v.weight"),
                        vec![k as u64, width as u64],
                        l.conv_v.clone(),
                    ));
                    owned.push((p("ssm_dt.bias"), vec![width as u64], l.dt.clone()));
                    owned.push((p("ssm_a"), vec![nh as u64], l.ssm_a.clone()));
                    owned.push((p("ssm_norm.weight"), vec![hd as u64], l.onorm.clone()));
                } else {
                    owned.push((
                        p("attn_q_a.weight"),
                        vec![e as u64, ql as u64],
                        l.q_a.clone(),
                    ));
                    owned.push((
                        p("attn_q_a_norm.weight"),
                        vec![ql as u64],
                        l.q_a_norm.clone(),
                    ));
                    owned.push((
                        p("attn_q_b.weight"),
                        vec![ql as u64, (heads * nope) as u64],
                        l.q_b.clone(),
                    ));
                    owned.push((
                        p("attn_kv_a_mqa.weight"),
                        vec![e as u64, kvl as u64],
                        l.kv_a.clone(),
                    ));
                    owned.push((
                        p("attn_kv_a_norm.weight"),
                        vec![kvl as u64],
                        l.kv_a_norm.clone(),
                    ));
                    owned.push((
                        p("attn_k_b.weight"),
                        vec![nope as u64, (heads * kvl) as u64],
                        l.k_b.clone(),
                    ));
                    owned.push((
                        p("attn_v_b.weight"),
                        vec![kvl as u64, (heads * vh) as u64],
                        l.v_b.clone(),
                    ));
                    owned.push((
                        p("attn_output.weight"),
                        vec![(heads * vh) as u64, e as u64],
                        l.mla_o.clone(),
                    ));
                    owned.push((
                        p("indexer.attn_q_b.weight"),
                        vec![ql as u64, (ih * id) as u64],
                        l.iwq.clone(),
                    ));
                    owned.push((
                        p("indexer.attn_k.weight"),
                        vec![e as u64, id as u64],
                        l.iwk.clone(),
                    ));
                    owned.push((
                        p("indexer.proj.weight"),
                        vec![e as u64, ih as u64],
                        l.iwp.clone(),
                    ));
                    owned.push((p("indexer.k_norm.weight"), vec![id as u64], l.ikn_w.clone()));
                    owned.push((p("indexer.k_norm.bias"), vec![id as u64], l.ikn_b.clone()));
                    owned.push((
                        p("indexer_compressor_ape.weight"),
                        vec![(kpool * id) as u64],
                        l.iape.clone(),
                    ));
                    owned.push((
                        p("indexer_compressor_gate.weight"),
                        vec![e as u64, id as u64],
                        l.ikpg.clone(),
                    ));
                }
                owned.push((
                    p("ffn_gate_inp.weight"),
                    vec![e as u64, n_expert as u64],
                    l.router.clone(),
                ));
                owned.push((
                    p("exp_probs_b.bias"),
                    vec![n_expert as u64],
                    l.rbias.clone(),
                ));
                // [n_embd, n_ff, n_expert]: expert-major, then row, then column
                for (name, src) in [("ffn_gate_exps", &l.exp_gate), ("ffn_up_exps", &l.exp_up)] {
                    let mut packed = Vec::new();
                    for x in 0..n_expert {
                        for f in 0..n_ff {
                            for i in 0..e {
                                packed.push(src[x * n_ff * e + f * e + i]);
                            }
                        }
                    }
                    owned.push((
                        p(&format!("{name}.weight")),
                        vec![e as u64, n_ff as u64, n_expert as u64],
                        packed,
                    ));
                }
                // [n_ff, n_embd, n_expert]
                let mut packed = Vec::new();
                for x in 0..n_expert {
                    for i in 0..e {
                        for f in 0..n_ff {
                            packed.push(l.exp_down[x * e * n_ff + i * n_ff + f]);
                        }
                    }
                }
                owned.push((
                    p("ffn_down_exps.weight"),
                    vec![n_ff as u64, e as u64, n_expert as u64],
                    packed,
                ));
                owned.push((
                    p("ffn_gate_shexp.weight"),
                    vec![e as u64, (n_shared * n_ff) as u64],
                    l.sh_gate.clone(),
                ));
                owned.push((
                    p("ffn_up_shexp.weight"),
                    vec![e as u64, (n_shared * n_ff) as u64],
                    l.sh_up.clone(),
                ));
                owned.push((
                    p("ffn_down_shexp.weight"),
                    vec![n_ff as u64, (n_shared * e) as u64],
                    l.sh_down.clone(),
                ));
            }
            let tensors: Vec<(&str, Vec<u64>, &[f32])> = owned
                .iter()
                .map(|(name, dims, data)| (name.as_str(), dims.clone(), data.as_slice()))
                .collect();
            write_gguf(path, &meta, &tensors);
        }
    }

    /// What the GLM-5.3 end-to-end test pulls out of a loaded fixture: the
    /// config, the batched logits, per-position logits, and the shared-expert
    /// and indexer facts it asserts on.
    type GlmLoaded = (MoeConfig, Vec<f32>, Vec<Vec<f32>>, usize, bool, bool);

    #[test]
    fn glm53_gguf_matches_a_reference_forward() {
        let fixture = GlmFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-glm53-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<GlmLoaded> {
            let mut model = MoeModel::load(&path)?;
            let tokens = [5u32, 1, 4];
            let logits = model.forward_tokens(&tokens)?;
            // decode one token at a time too: every position then has to
            // match, which the batched pass alone does not check (only its
            // last row reaches the head)
            let mut stepwise = MoeModel::load(&path)?;
            let mut per_position = Vec::new();
            for b in 0..tokens.len() {
                per_position.push(stepwise.forward_tokens(&tokens[b..=b])?);
            }
            Ok((
                model.cfg.clone(),
                logits,
                per_position,
                model.layers[1].shared_experts.len(),
                model.layers[1].indexer.is_some(),
                model.layers[0].indexer.is_some(),
            ))
        })();
        std::fs::remove_file(&path).ok();
        let (cfg, logits, per_position, shared, indexer_mla, indexer_kda) = result.unwrap();

        assert_eq!(cfg.arch, "glm5-next");
        assert!(cfg.glm53 && cfg.router_sigmoid && cfg.norm_topk);
        assert_eq!(cfg.hc_mult, fixture.hc);
        assert_eq!(cfg.n_shared, fixture.n_shared);
        assert_eq!(cfg.swiglu_limit, fixture.swiglu_limit);
        // the shared experts go through the multi-expert path, and only the
        // MLA layer carries an indexer
        assert_eq!(shared, fixture.n_shared);
        assert!(indexer_mla);
        assert!(!indexer_kda);

        let want = fixture.forward(&[5, 1, 4]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }

        let tokens = [5u32, 1, 4];
        for (b, got) in per_position.iter().enumerate() {
            let want = fixture.forward(&tokens[..=b]);
            for (i, (a, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "position {b} logit {i}: {a} != {w}"
                );
            }
        }
    }

    #[test]
    fn inkling_gguf_matches_a_reference_forward() {
        let fixture = InkFixture::new();
        let path = std::env::temp_dir().join(format!("jxml-inkling-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[5, 1, 4, 2])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();
        let cfg = &model.cfg;

        assert_eq!(cfg.arch, "inkling");
        assert!(cfg.inkling && cfg.router_sigmoid && cfg.norm_topk && cfg.embed_norm);
        assert!(cfg.is_moe());
        assert_eq!(cfg.d_rel, fixture.d_rel);
        assert_eq!(cfg.rel_extent, fixture.rel_extent);
        assert_eq!(cfg.sconv_k, fixture.conv_k);
        assert_eq!(cfg.mup, fixture.mup);
        assert_eq!(cfg.n_shared, fixture.n_shared);
        assert_eq!(cfg.routed_scale, fixture.route_scale);
        assert_eq!(cfg.log_floor, fixture.log_floor);

        let (l0, l1, l2) = (&model.layers[0], &model.layers[1], &model.layers[2]);
        // interleaved sliding and global layers, and no rope anywhere
        assert_eq!(l0.window, Some(fixture.window));
        assert_eq!(l1.window, None);
        assert_eq!(l2.window, Some(fixture.window));
        assert!(l0.rope.is_none() && l1.rope.is_none() && l2.rope.is_none());
        // the score scale is 1/head_dim, not 1/sqrt(head_dim)
        assert_eq!(
            l0.attn_geom.unwrap().score_scale,
            1.0 / fixture.head_dim as f32
        );
        // the bias bank covers the window on sliding layers and the whole
        // extent on global ones
        assert_eq!(
            l0.rel_bank.as_ref().unwrap().len(),
            fixture.d_rel * fixture.window
        );
        assert_eq!(
            l1.rel_bank.as_ref().unwrap().len(),
            fixture.d_rel * fixture.rel_extent
        );
        assert_eq!(
            l2.rel_bank.as_ref().unwrap().len(),
            fixture.d_rel * fixture.window
        );
        assert!(l0.rel_proj.is_some() && l0.k_conv.is_some() && l0.attn_conv.is_some());
        assert!(l0.dense.is_some() && l0.router.is_none());
        assert!(l1.router.is_some() && l2.router.is_some());
        assert_eq!(l1.shared_experts.len(), fixture.n_shared);
        // each layer's KV cache is as wide as its own kv heads
        assert_eq!(model.kv[0].0.len(), 16 * fixture.head_dim);
        assert_eq!(model.kv[1].0.len(), 16 * fixture.head_dim);
        assert_eq!(model.kv[2].0.len(), 16 * 2 * fixture.head_dim);

        let want = fixture.forward(&[5, 1, 4, 2]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }

    #[test]
    fn inkling2_gguf_matches_a_reference_forward() {
        let fixture = Inkling2Fixture::new(7);
        let path =
            std::env::temp_dir().join(format!("jxml-inkling2-{}.gguf", std::process::id()));
        fixture.write_gguf(&path);
        let result = (|| -> std::io::Result<(MoeModel, Vec<f32>)> {
            let mut model = MoeModel::load(&path)?;
            let logits = model.forward_tokens(&[3, 7, 1, 9])?;
            Ok((model, logits))
        })();
        std::fs::remove_file(&path).ok();
        let (model, logits) = result.unwrap();
        let cfg = &model.cfg;

        assert_eq!(cfg.arch, "inkling2_loop");
        assert!(cfg.inkling2);
        assert_eq!(model.layers.len(), 5);
        // three looped layers rerun once on top of the five weight layers
        assert_eq!(cfg.n_state, 8);
        assert_eq!(cfg.loop_passes, fixture.passes);
        assert_eq!(
            (cfg.loop_start, cfg.loop_end),
            (fixture.loop_start, fixture.loop_end)
        );
        assert_eq!(cfg.loop_rank, 2);
        assert_eq!(cfg.res_block, fixture.block);
        assert_eq!(cfg.sconv_k, fixture.k);
        assert_eq!(cfg.d_rel, fixture.dr);
        assert_eq!(cfg.rel_extent, fixture.ext);
        assert_eq!(cfg.qk_clip, fixture.qk_clip);
        assert_eq!(cfg.rel_clip, fixture.rel_clip);
        assert_eq!(cfg.log_floor, fixture.log_floor);
        assert_eq!(cfg.log_alpha, fixture.log_alpha);
        for (l, want) in model
            .layers
            .iter()
            .zip([Some(fixture.window), None, Some(fixture.window), None, Some(fixture.window)])
        {
            assert_eq!(l.window, want);
        }
        // only the loop band carries loop controllers
        assert!(model.layers[0].loop_ctrl.is_empty() && model.layers[1].loop_ctrl.is_empty());
        assert!(model.layers.iter().skip(2).all(|l| !l.loop_ctrl.is_empty()));

        let want = fixture.forward(&[3, 7, 1, 9]);
        assert_eq!(logits.len(), want.len());
        for (i, (a, b)) in logits.iter().zip(&want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "logit {i}: {a} != {b}"
            );
        }
    }
}
