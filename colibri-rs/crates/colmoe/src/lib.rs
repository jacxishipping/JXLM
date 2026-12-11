//! A Rust implementation of a sparse mixture-of-experts inference engine,
//! ported from colibri's OLMoE core: GGUF loading, quantized weights, BPE
//! tokenization, the transformer forward pass and sampling.

pub mod gguf;
pub mod model;
pub mod quant;
pub mod sample;
pub mod tokenizer;
