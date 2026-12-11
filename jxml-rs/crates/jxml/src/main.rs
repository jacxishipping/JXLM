//! `jxml`: load an OLMoE GGUF and generate text with it.

use jxml::gguf::{GgufFile, MetaValue};
use jxml::model::{LoadOptions, MoeModel, RopeLayout};
use jxml::sample::{sample, Rng, SampleParams};
use jxml::tokenizer::{BpeConfig, PretokenType, Tokenizer};
use std::io::{self, Write};
use std::time::Instant;

const USAGE: &str = "\
jxml - MoE inference engine

usage: jxml <model.gguf> [options]

options:
  -p, --prompt <TEXT>     prompt to continue (default: empty)
      --temp <F>         sampling temperature, 0 = greedy (default 0.8)
      --top-k <N>        keep the N best tokens, 0 = all (default 40)
      --top-p <F>        nucleus sampling threshold (default 0.9)
  -n, --max-tokens <N>   tokens to generate (default 256)
      --seed <N>         sampling seed (default 0x5eed)
      --expert-cache <MB>  stream experts from disk through an MB-sized cache
                           instead of keeping them all resident
      --rope-layout <L>  rope pairing: auto (architecture default), half or
                           interleaved
      --info             print the GGUF's metadata and tensors, then exit
  -h, --help             show this help";

struct Args {
    model: String,
    prompt: String,
    params: SampleParams,
    max_tokens: usize,
    seed: u64,
    expert_cache_mb: Option<usize>,
    rope_layout: Option<RopeLayout>,
    info: bool,
}

impl Args {
    fn parse() -> Result<Option<Self>, String> {
        let mut a = Self {
            model: String::new(),
            prompt: String::new(),
            params: SampleParams::default(),
            max_tokens: 256,
            seed: 0x5eed,
            expert_cache_mb: None,
            rope_layout: None,
            info: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            macro_rules! value {
                () => {
                    it.next().ok_or_else(|| format!("{arg} needs a value"))?
                };
            }
            match arg.as_str() {
                "-m" | "--model" => a.model = value!(),
                "-p" | "--prompt" => a.prompt = value!(),
                "--temp" | "--temperature" => {
                    a.params.temperature = value!().parse().map_err(|e| format!("--temp: {e}"))?
                }
                "--top-k" => {
                    a.params.top_k = value!().parse().map_err(|e| format!("--top-k: {e}"))?
                }
                "--top-p" => {
                    a.params.top_p = value!().parse().map_err(|e| format!("--top-p: {e}"))?
                }
                "-n" | "--max-tokens" => {
                    a.max_tokens = value!().parse().map_err(|e| format!("--max-tokens: {e}"))?
                }
                "--seed" => a.seed = value!().parse().map_err(|e| format!("--seed: {e}"))?,
                "--expert-cache" => {
                    a.expert_cache_mb = Some(
                        value!()
                            .parse()
                            .map_err(|e| format!("--expert-cache: {e}"))?,
                    )
                }
                "--rope-layout" => {
                    a.rope_layout = match value!().as_str() {
                        "auto" => None,
                        "half" => Some(RopeLayout::HalfSplit),
                        "interleaved" => Some(RopeLayout::Interleaved),
                        other => return Err(format!("--rope-layout: unknown value {other}")),
                    }
                }
                "--info" => a.info = true,
                "-h" | "--help" => {
                    println!("{USAGE}");
                    return Ok(None);
                }
                s if s.starts_with('-') => return Err(format!("unknown option {s}\n\n{USAGE}")),
                s if a.model.is_empty() => a.model = s.to_string(),
                s => return Err(format!("unexpected argument {s}")),
            }
        }
        if a.model.is_empty() {
            return Err(format!("no model given\n\n{USAGE}"));
        }
        Ok(Some(a))
    }
}

/// Build the BPE tokenizer from a GGUF's `tokenizer.ggml.*` metadata.
fn load_tokenizer(g: &GgufFile) -> io::Result<Tokenizer> {
    let invalid = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let tokens: Vec<Vec<u8>> = g
        .get_meta("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| invalid("missing tokenizer.ggml.tokens"))?
        .iter()
        .map(|v| v.as_str().unwrap_or("").as_bytes().to_vec())
        .collect();
    let merges: Vec<(Vec<u8>, Vec<u8>)> = g
        .get_meta("tokenizer.ggml.merges")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|m| m.as_str())
                // GGUF stores each merge as "left right"; byte-level pieces
                // never contain a literal space, so the first one separates.
                .filter_map(|s| {
                    // The split point is a char boundary (an ASCII space), so
                    // split_at is safe where slicing is flagged by clippy.
                    s.find(' ').map(|p| {
                        let (l, r) = s.split_at(p);
                        (l.as_bytes().to_vec(), r.as_bytes()[1..].to_vec())
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let mut specials = Vec::new();
    if let Some(types) = g
        .get_meta("tokenizer.ggml.token_type")
        .and_then(|v| v.as_array())
    {
        for (i, t) in types.iter().enumerate() {
            // 3 = CONTROL, 4 = USER_DEFINED
            if matches!(t.as_u64(), Some(3) | Some(4)) {
                if let Some(tok) = tokens.get(i) {
                    specials.push((String::from_utf8_lossy(tok).into_owned(), i as u32));
                }
            }
        }
    }
    let mut config = BpeConfig::default();
    // `tokenizer.ggml.pre` names the pretokenizer family. Tekken is Mistral's
    // o200k-derived one; its tokenizer.json sets `ignore_merges`.
    let pre = g
        .get_meta("tokenizer.ggml.pre")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if pre.starts_with("tekken") {
        config.pretokenizer = PretokenType::Tekken;
        config.ignore_merges = true;
    }
    let mut tok = Tokenizer::new(&tokens, &merges, &specials, config);
    let id = |k: &str| g.get_meta(k).and_then(|v| v.as_u64()).map(|v| v as u32);
    tok.bos = id("tokenizer.ggml.bos_token_id");
    tok.eos = id("tokenizer.ggml.eos_token_id");
    tok.padding = id("tokenizer.ggml.padding_token_id");
    tok.add_bos = matches!(
        g.get_meta("tokenizer.ggml.add_bos_token"),
        Some(MetaValue::Bool(true))
    );
    Ok(tok)
}

fn print_info(g: &GgufFile) {
    let mut keys: Vec<&String> = g.metadata.keys().collect();
    keys.sort();
    for k in keys {
        let shown = match &g.metadata[k] {
            // Vocabulary-sized arrays are noise; show their size instead.
            MetaValue::Array(a) if a.len() > 8 => format!("array of {} values", a.len()),
            v => format!("{v:?}"),
        };
        println!("{k} = {shown}");
    }
    println!("\n{} tensors", g.tensors.len());
    for t in &g.tensors {
        println!(
            "  {:<36} {:?} {:?} {} B",
            t.name,
            t.ggml_type,
            t.dims,
            t.nbytes()
        );
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let Some(args) = Args::parse().map_err(io::Error::other)? else {
        return Ok(());
    };

    let g = GgufFile::open(&args.model)?;
    if args.info {
        print_info(&g);
        return Ok(());
    }
    let tok = load_tokenizer(&g)?;
    drop(g);

    eprintln!("loading {} ...", args.model);
    let t0 = Instant::now();
    let opts = LoadOptions {
        expert_cache_mb: args.expert_cache_mb,
        rope_layout: args.rope_layout,
    };
    let mut model = MoeModel::load_with(&args.model, opts)?;
    let c = &model.cfg;
    eprintln!(
        "loaded in {:.1}s: {} layers, {} heads ({} kv), {} experts ({} per token), \
         embd {}, ctx {}",
        t0.elapsed().as_secs_f32(),
        c.n_layer,
        c.n_head,
        c.n_head_kv,
        c.n_expert,
        c.n_expert_used,
        c.n_embd,
        c.n_ctx
    );

    let mut ids = tok.encode(&args.prompt);
    if ids.is_empty() {
        if let Some(s) = tok.bos.or(tok.eos) {
            ids.push(s);
        }
    }
    let mut logits = Vec::new();
    if !ids.is_empty() {
        logits = model.forward_tokens(&ids)?;
    }

    let mut rng = Rng::new(args.seed);
    let mut out = Vec::new();
    let mut printed = 0usize;
    let mut generated = 0usize;
    let t1 = Instant::now();
    for _ in 0..args.max_tokens {
        let next = sample(&logits, &args.params, &mut rng);
        out.push(next);
        generated += 1;
        // Hold back tokens that only complete a multi-byte character.
        let bytes = tok.decode_bytes(&out);
        if let Ok(s) = std::str::from_utf8(&bytes) {
            if s.len() > printed {
                print!("{}", &s[printed..]);
                io::stdout().flush()?;
                printed = s.len();
            }
        }
        if Some(next) == tok.eos {
            break;
        }
        logits = model.forward(next)?;
    }
    println!();

    let dt = t1.elapsed().as_secs_f32();
    eprintln!(
        "{generated} tokens in {dt:.2}s ({:.1} tok/s)",
        generated as f32 / dt.max(1e-6)
    );
    if let Some(store) = &model.store {
        eprintln!("{}", store.stats());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
