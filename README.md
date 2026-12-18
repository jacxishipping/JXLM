# JXML

A Mixture-of-Experts inference engine in Rust, ported from
[JustVugg/colibri](https://github.com/JustVugg/colibri)'s C/CUDA core.

It loads GGUF weights, runs sparse expert routing on the CPU, and generates
text with a BPE tokenizer and a sampler. No Python, no runtime, one binary.

## Status

| Area | State |
| --- | --- |
| GGUF parsing | done |
| Quantized types | `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` |
| Fused int8 dots | `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` |
| Sparse expert inference | done, with optional expert streaming from disk |
| Tokenizer / sampler | done |
| Architectures | OLMoE (validated on real weights), Qwen3, Qwen3-MoE, Qwen3.5/3.6, Flint, GLM-DSA (MLA), GLM-5.3 (mHC + sparse MLA/indexer + KDA), Mistral-Large4, LFM3, Muse Spark, Kimi K3 (AttnRes + KDA + MLA), MiMo-V2, Inkling and Inkling-2 (looped; tested on synthetic GGUFs) |
| Batched prefill | done, with expert-grouped MoE |
| GPU backends | not yet |

Verified end to end on OLMoE-1B-7B-Instruct (Q4_0) at roughly 11 tok/s on an
8-core CPU.

Upstream colibri's other families (DeepSeek-V4,
Qwen4, Qwen-Image) load with a clear
refusal naming the mechanism JXML has not ported yet (DeltaNet, the sparse
indexer, looped layers, and so on) instead of misinterpreting their weights.

GLM-DSA runs on its MLA attention (compressed KV latent, query LoRA, absorbed
scores) with dense attention: the DSA indexer is not ported, so long contexts
attend every position instead of the selected top-k, which is exact but
slower. A trailing NextN/MTP block is dropped, as it is in colibri: it is
trained for speculative decoding, not part of the trunk.

Mistral-Large4 builds on that MLA path with YaRN scaling multiplied by learned
rope frequencies, interleaved rope pairs, every fourth layer unrotated (NoPE,
key width still `nope + rope`), layers that reuse an earlier layer's KV latent
through `kv_source_map`, per-head SSMax score scaling, and a shared expert
stored as `ffn_*_shexp`. Its tokenizer is Tekken: the o200k-derived
pretokenizer (number runs in groups of three, Unicode general categories for
the letter classes) with merge-free encoding of whole pieces.

LFM3 mixes two layer kinds in one stack: attention layers and short
convolution layers, decided per layer by which tensors the file carries. A
convolution layer runs a causal depthwise conv of width `shortconv.l_cache`
over `in_proj(x) * x` kept in a rolling ring, gated by a third projection, then
`out_proj`: no KV cache, no rope. Attention layers use per-head q/k RMSNorm, a
per-head sigmoid gate on the output, and two rope settings: sliding layers
rotate half their head dim at the sliding-window theta over the last
`sliding_window` tokens, while full layers rotate only as far as
`rope_freqs.weight` is exactly 1 at the full theta, so the layers above that
point attend with no position information.

Muse Spark is a dense MoE with a latent bottleneck: the experts run at
`moe_latent_size` width between `ffn_latent_down` and `ffn_latent_up`, the
router reads the normed layer input while the experts read the down-projected
latent, and each expert output is renormalised at `post_norm_epsilon` before
being summed. Its gating is a sigmoid router scaled by `logit_scale` with an
optional selection bias, every residual is a learned per-channel gate
(`alpha * x + beta * branch`) instead of a plain add, the attention output gets
a weightless per-head RMSNorm and an elementwise head gate, and layers
alternate sliding-window attention (rope at the sliding theta) with full
attention that has no rope at all. Its q/k rows are stored rope-interleaved and
are un-permuted to HF order at load.

Qwen3.5/3.6 is a hybrid stack: most layers are Gated DeltaNet linear
attention and every `full_attention_interval`-th layer is gated full
attention. A DeltaNet layer projects to a fused q/k/v (`attn_qkv`), a gate
(`ssm_gate`), beta and a decay (`ssm_beta`, `ssm_alpha`), runs a causal
depthwise conv of `ssm.conv_kernel` over the q/k/v stream, then a per-head
delta rule on a `[head_k_dim, head_v_dim]` state: decay the state by
`exp(ssm_a * softplus(alpha + dt))`, write `(v - k.S) * sigmoid(beta)` along
k, read with q (q and k are L2-normalised with the eps inside the root, q
scaled by `1/sqrt(k_dim)`), and finish with a gated RMSNorm (`silu` of the
gate) before `ssm_out`. Its state and conv ring are carried across tokens;
no KV cache and no rope. Attention layers store `[query | gate]` per head,
apply per-head q/k RMSNorm over the query half, partial HalfSplit rope, and
multiply the attention output by `sigmoid(gate)`.

Kimi K3 mixes KDA linear-attention layers with MLA layers under AttnRes.
AttnRes replaces the plain residual stream: every `attn_res_block_size`
layers the current hidden state is snapshotted as a new residual prefix, and
each sub-layer input is a softmax mix over the stored prefixes plus the
running one (scores are `dot / sqrt(mean square + eps)`, the mix is a weighted
sum), with a separate score vector for attention, the MLP and the output. A
KDA layer is a gated delta rule with a per-channel decay
`exp(gate_lower_bound * sigmoid(A * (g + dt)))` (`A = -ssm_a`), a causal
depthwise short conv, L2-normalised q/k (q scaled by `1/sqrt(head_dim)`) and a
gated head norm before `o_proj`; its state and conv ring persist across
tokens. MLA layers reuse the absorbed-latent path and add a sigmoid output
gate over the expanded context. The experts and the dense FFN use SiTU-GLU
(`b1*tanh(g/b1)*sigmoid(g)` times `b2*tanh(u/b2)`), the MoE keeps the routed
experts at a latent width with a routed norm before `up`, and the shared
experts run at full width.

MiMo-V2 is a hybrid stack whose sliding-window and full-attention layers
differ in geometry, not just in rope: head count, kv heads, key width, value
width and even the presence of an attention sink are per layer, and each
layer's query, key and value come fused in one `attn_qkv` projection that is
split by rows at load. Full layers keep a sink logit in the softmax
denominator only, sliding layers mask to the last `sliding_window` tokens,
keys and queries rotate partially (`rope_dim` of `head_dim`, half-split pairs)
at the sliding or full theta, and values are scaled by
`attention_value_scale` before caching. The MoE is a sigmoid router with an
`e_score_correction_bias` that ranks experts for top-k without weighting them,
optional top-k renormalisation and a routed scale; the dense layers are
plain SwiGLU.

Inkling has no rotary positions at all: attention is plain GQA whose scores
carry a learned relative-position bias, mixed per layer from a
`[d_rel, extent]` bank by a `[heads * d_rel, hidden]` projection, where the
extent is the sliding window on sliding layers and the full
`relative_bias_extent` on global ones. Global layers also apply a
log-length scale `1 + alpha * ln((pos + 1) / floor)` once the position
passes the floor. Every sub-layer output passes through its own depthwise
short convolution (kernel `sconv_kernel_size`, one ring of raw inputs per
channel, residual added inside), so key, value, attention and MLP each keep
convolution state. The MoE ranks experts by `sigmoid(logit) + bias` and
normalises the routed and shared weights together, the logits are divided by
`logits_mup_width_multiplier`, and the embedding is RMS-normalised after
lookup.

Inkling-2 adds looped layers on top of that: the layers in
`[loop_start, loop_end)` run `loop_passes` times, each pass with its own
key/value and convolution state, and from the second pass every loop layer
mixes in four messages (query, key, value, MLP) read from the previous pass's
block states, gated by a learned down/filter/gain combination of the stream
and the message.

GLM-5.3 (`glm5-next`) alternates two attention kinds under hyper-connections
(mHC): layers flagged full run sparse MLA with a DSA indexer, the rest run KDA
(kimi-style delta attention with a causal depthwise short convolution and a
low-rank output gate). MLA is NoPE, uses the compressed KV latent with absorbed
scores, and selects top-k pooled key blocks per query by a layer-normed
indexer whose per-pool key is a softmax mix of `gates + ape`; a pool is only
visible once it lies entirely behind the query. mHC keeps `hc_mult` residual
streams per token, splitting attention and FFN into a Sinkhorn-normalised
`pre`/`post`/`comb` mix, and the streams close with an unweighted mean. The MoE
uses a sigmoid router with a corrected top-k and a clamped SwiGLU
(`swiglu_limit` on both the gate and the up projection), and `n_shared` counts
shared experts whose weights are summed unscaled rather than routed.

## Building

```sh
cd jxml-rs
cargo build --release
```

The release profile enables thin LTO and, through `.cargo/config.toml`,
`target-cpu=native`, so build on the machine you intend to run on.

## Running

```sh
jxml <model.gguf> [options]
```

| Option | Meaning |
| --- | --- |
| `-p`, `--prompt <TEXT>` | prompt to continue |
| `--temp <F>` | sampling temperature, `0` = greedy (default `0.8`) |
| `--top-k <N>` | keep the N best tokens, `0` = all (default `40`) |
| `--top-p <F>` | nucleus sampling threshold (default `0.9`) |
| `-n`, `--max-tokens <N>` | tokens to generate (default `256`) |
| `--seed <N>` | sampling seed |
| `--expert-cache <MB>` | stream experts from disk through an MB-sized LRU cache instead of keeping them all resident |
| `--rope-layout <L>` | rope pairing: `auto` (per architecture), `half` or `interleaved` |
| `--info` | print the GGUF metadata and tensor list, then exit |

`--expert-cache` trades speed for memory: it is how a model larger than RAM
still runs.

`--rope-layout` exists because GGUFs disagree on how rope pairs the
dimensions inside a head. `auto` picks the layout each architecture is known
to need (half-split for OLMoE, interleaved for the Llama/Qwen family); override
it if a model's output looks scrambled.

Example:

```sh
jxml models/OLMoE-1B-7B-0125-Instruct-Q4_0.gguf -p "The capital of France is" -n 40 --seed 1
```

## Testing

```sh
cd jxml-rs
cargo test --release
```

The suite covers GGUF parsing, tokenizer round-trips, sampling, every
dequantizer and every fused dot. Two kinds of check deserve a note:

- **Differential tests against the upstream C.** `src/quant_ref_data.rs` holds
  golden block bytes and the f32 values the original C code produces for them,
  so a dequantizer that drifts from the reference fails immediately.
- **Fused vs. dequantized dots.** Each int8 path is compared against
  dequantize-then-`f32` dot on the same random blocks, which is what catches
  block-index and zero-point mistakes.

There is also an ignored micro-benchmark comparing the fused int8 dots with the
f32 fallback:

```sh
cargo test --release -p jxml bench_int8_vs_f32_dot -- --ignored --nocapture
```

## Layout

```
jxml-rs/
  crates/jxml/
    src/
      gguf.rs          GGUF container parsing
      quant.rs         block formats, dequantizers, fused dots, kernel tests
      quant_ref_data.rs golden data from the upstream C (test only)
      model.rs         tensors, MoE routing, attention, forward pass
      expert_store.rs  expert streaming with an LRU cache
      tokenizer.rs     BPE tokenizer
      sample.rs        sampler and RNG
      main.rs          CLI
```

## License

Apache-2.0.
