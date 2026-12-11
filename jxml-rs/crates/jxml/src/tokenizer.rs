//! Byte-pair-encoding tokenizer, as stored in a GGUF's `tokenizer.ggml.*`
//! metadata (the GPT-2 style vocabulary that OLMoE ships).

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum PretokenType {
    Default,
    ByteLevel,
    Digits { individual: bool },
    Whitespace,
    WhitespaceSplit,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DecoderType {
    ByteLevel,
    Sequence,
    Fuse,
    Strip {
        content: char,
        left: u32,
        right: u32,
    },
    Replace {
        pattern: String,
        content: String,
    },
    WordPiece {
        prefix: String,
    },
}

#[derive(Debug, Clone)]
pub struct BpeConfig {
    pub pretokenizer: PretokenType,
    pub decoder: DecoderType,
    pub add_prefix_space: bool,
    pub byte_fallback: bool,
}

impl Default for BpeConfig {
    fn default() -> Self {
        // GPT-2 style: byte-level decoding, no prefix space.
        Self {
            pretokenizer: PretokenType::ByteLevel,
            decoder: DecoderType::ByteLevel,
            add_prefix_space: false,
            byte_fallback: false,
        }
    }
}

pub struct Tokenizer {
    /// id -> token bytes (already merged-pieces form)
    pub id_to_token: Vec<Vec<u8>>,
    /// every mergeable piece -> id
    pub token_to_id: HashMap<Vec<u8>, u32>,
    /// (left_id, right_id) -> (rank, merged_id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub padding: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub config: BpeConfig,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special_ids: HashMap<String, u32>,
    special_set: std::collections::HashSet<u32>,
}

fn gpt2_bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut used = [false; 256];
    // visible byte ranges map to themselves
    for b in b'!'..=b'~' {
        table[b as usize] = b as char;
        used[b as usize] = true;
    }
    for b in 0xa1u8..=0xacu8 {
        table[b as usize] = b as char;
        used[b as usize] = true;
    }
    for b in 0xaeu8..=0xffu8 {
        table[b as usize] = b as char;
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0..256usize {
        if !used[b] {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

impl Tokenizer {
    pub fn new(
        tokens: &[Vec<u8>],
        merges: &[(Vec<u8>, Vec<u8>)],
        specials: &[(String, u32)],
        config: BpeConfig,
    ) -> Self {
        let byte_encoder = gpt2_bytes_to_unicode();
        let mut byte_decoder = HashMap::new();
        for (b, &c) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(c, b as u8);
        }
        let mut token_to_id = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }
        // Merges are stored as the concatenation of the two pieces; the
        // merged piece must exist in the vocabulary.
        let mut m = HashMap::new();
        for (rank, (a, b)) in merges.iter().enumerate() {
            let (Some(&la), Some(&lb)) = (token_to_id.get(a), token_to_id.get(b)) else {
                continue;
            };
            let mut merged = a.clone();
            merged.extend_from_slice(b);
            if let Some(&lm) = token_to_id.get(&merged) {
                m.insert((la, lb), (rank as u32, lm));
            }
        }
        let mut special_ids = HashMap::new();
        let mut special_set = std::collections::HashSet::new();
        for (s, id) in specials {
            special_ids.insert(s.clone(), *id);
            special_set.insert(*id);
        }
        Self {
            id_to_token: tokens.to_vec(),
            token_to_id,
            merges: m,
            bos: None,
            eos: None,
            padding: None,
            add_bos: false,
            add_eos: false,
            config,
            byte_encoder,
            byte_decoder,
            special_ids,
            special_set,
        }
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_set.contains(&id)
    }

    /// Split `text` into pretokenized chunks (byte strings).
    fn pretokenize(&self, text: &str) -> Vec<Vec<u8>> {
        // GPT-2 regex:
        //   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
        match self.config.pretokenizer {
            PretokenType::ByteLevel => gpt2_split(text),
            PretokenType::Whitespace | PretokenType::WhitespaceSplit => text
                .split_whitespace()
                .map(|w| w.as_bytes().to_vec())
                .collect(),
            _ => vec![text.as_bytes().to_vec()],
        }
    }

    fn bpe(&self, piece: &[u8]) -> Vec<u32> {
        // Start from single characters (byte-level: each byte mapped to its
        // unicode stand-in and looked up in the vocab).
        let mut symbols: Vec<u32> = Vec::with_capacity(piece.len());
        for &b in piece {
            let c = self.byte_encoder[b as usize];
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf).as_bytes();
            match self.token_to_id.get(s) {
                Some(&id) => symbols.push(id),
                None => {
                    // Unknown byte: fall back to unmerged output is impossible,
                    // so emit nothing and let the caller see the loss.
                }
            }
        }
        // Greedy lowest-rank merges until none apply.
        loop {
            let mut best: Option<(usize, u32, u32)> = None; // (pos, rank, merged)
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(symbols[i], symbols[i + 1])) {
                    if best.is_none_or(|(_, br, _)| rank < br) {
                        best = Some((i, rank, merged));
                    }
                }
            }
            let Some((pos, _, merged)) = best else { break };
            symbols[pos] = merged;
            symbols.remove(pos + 1);
        }
        symbols
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        if self.add_bos {
            if let Some(b) = self.bos {
                ids.push(b);
            }
        }
        // Split out special tokens first.
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, u32)> = None;
            for (s, &id) in &self.special_ids {
                if let Some(pos) = rest.find(s.as_str()) {
                    if earliest.is_none_or(|(p, _, _)| pos < p) {
                        earliest = Some((pos, s.as_str(), id));
                    }
                }
            }
            match earliest {
                Some((pos, s, id)) => {
                    ids.extend(self.encode_plain(&rest[..pos]));
                    ids.push(id);
                    rest = &rest[pos + s.len()..];
                }
                None => {
                    ids.extend(self.encode_plain(rest));
                    break;
                }
            }
        }
        if self.add_eos {
            if let Some(e) = self.eos {
                ids.push(e);
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for chunk in self.pretokenize(text) {
            out.extend(self.bpe(&chunk));
        }
        out
    }

    /// Decoded bytes before UTF-8 validation, so a streaming caller can hold
    /// back a token that only completes a multi-byte character.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                bytes.extend_from_slice(tok);
            }
        }
        match self.config.decoder {
            DecoderType::ByteLevel => {
                // Token strings are the byte-level unicode stand-ins; map
                // each char back to the byte it represents.
                let s = String::from_utf8_lossy(&bytes);
                let mut raw = Vec::with_capacity(s.len());
                for c in s.chars() {
                    match self.byte_decoder.get(&c) {
                        Some(&b) => raw.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            raw.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
                raw
            }
            _ => bytes,
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }
}

/// GPT-2 style pretokenization.
fn gpt2_split(text: &str) -> Vec<Vec<u8>> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    let mut cur = String::new();
    let is_letter = |c: char| c.is_alphabetic();
    let is_digit = |c: char| c.is_numeric();
    let is_space = |c: char| c.is_whitespace();
    while i < chars.len() {
        let c = chars[i];
        // contractions
        if c == '\'' {
            let rest: String = chars[i..].iter().take(3).collect();
            for ctr in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
                if rest.starts_with(ctr) {
                    if !cur.is_empty() {
                        out.push(cur.clone().into_bytes());
                        cur.clear();
                    }
                    out.push(ctr.as_bytes().to_vec());
                    i += ctr.chars().count();
                    break;
                }
            }
            continue;
        }
        // optional leading space then a run
        let mut j = i;
        if c == ' ' && j + 1 < chars.len() && !is_space(chars[j + 1]) {
            j += 1;
        }
        let c0 = chars[j];
        if is_letter(c0) {
            let mut k = j;
            while k < chars.len() && is_letter(chars[k]) {
                k += 1;
            }
            out.push(chars[i..k].iter().collect::<String>().into_bytes());
            i = k;
        } else if is_digit(c0) {
            let mut k = j;
            while k < chars.len() && is_digit(chars[k]) {
                k += 1;
            }
            out.push(chars[i..k].iter().collect::<String>().into_bytes());
            i = k;
        } else if is_space(c0) {
            // \s+(?!\S) or \s+
            let mut k = i;
            while k < chars.len() && is_space(chars[k]) {
                k += 1;
            }
            // If we're at the end or the next char is non-space, the whole
            // run matches \s+(?!\S) only if more text follows; otherwise the
            // last space belongs with the next token.
            if k == chars.len() {
                out.push(chars[i..k].iter().collect::<String>().into_bytes());
                i = k;
            } else {
                // leave one space for the next token
                let end = (k - 1).max(i);
                if end > i {
                    out.push(chars[i..end].iter().collect::<String>().into_bytes());
                }
                i = end;
            }
        } else {
            // ?[^\s\p{L}\p{N}]+
            let mut k = j;
            while k < chars.len()
                && !is_space(chars[k])
                && !is_letter(chars[k])
                && !is_digit(chars[k])
            {
                k += 1;
            }
            if k == j {
                // lone space already handled; avoid infinite loop
                out.push(chars[i..i + 1].iter().collect::<String>().into_bytes());
                i += 1;
            } else {
                out.push(chars[i..k].iter().collect::<String>().into_bytes());
                i = k;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_split_basic() {
        let parts = gpt2_split("Hello, world 123");
        let as_str: Vec<String> = parts
            .iter()
            .map(|p| String::from_utf8(p.clone()).unwrap())
            .collect();
        assert_eq!(as_str, vec!["Hello", ",", " world", " 123"]);
    }

    #[test]
    fn byte_table_is_bijective() {
        let t = gpt2_bytes_to_unicode();
        let set: std::collections::HashSet<char> = t.iter().copied().collect();
        assert_eq!(set.len(), 256);
    }
}
