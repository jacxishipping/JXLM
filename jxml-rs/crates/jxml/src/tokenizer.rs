//! Byte-pair-encoding tokenizer, as stored in a GGUF's `tokenizer.ggml.*`
//! metadata (the GPT-2 style vocabulary that OLMoE ships).

use std::collections::HashMap;
use unicode_general_category::{get_general_category, GeneralCategory};

/// Unicode general-category helpers, so the pretokenizer regexes see the
/// same `\p{L}`, `\p{M}` and `\p{N}` classes as a regex engine.
fn is_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

fn is_mark(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

fn is_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[derive(Debug, Clone, PartialEq)]
pub enum PretokenType {
    Default,
    ByteLevel,
    Digits {
        individual: bool,
    },
    Whitespace,
    WhitespaceSplit,
    /// Mistral's Tekken (the o200k letter rules, no contraction suffixes,
    /// digit groups counted from the end of a run).
    Tekken,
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
    /// Skip the merge loop when a pretokenized piece is already a token
    /// (Tekken's `ignore_merges`).
    pub ignore_merges: bool,
}

impl Default for BpeConfig {
    fn default() -> Self {
        // GPT-2 style: byte-level decoding, no prefix space.
        Self {
            pretokenizer: PretokenType::ByteLevel,
            decoder: DecoderType::ByteLevel,
            add_prefix_space: false,
            byte_fallback: false,
            ignore_merges: false,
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
            PretokenType::Tekken => tekken_split(text),
            PretokenType::Whitespace | PretokenType::WhitespaceSplit => text
                .split_whitespace()
                .map(|w| w.as_bytes().to_vec())
                .collect(),
            _ => vec![text.as_bytes().to_vec()],
        }
    }

    fn bpe(&self, piece: &[u8]) -> Vec<u32> {
        // Tekken (and other `ignore_merges` tokenizers) emit a piece whole
        // when the piece itself is in the vocabulary.
        if self.config.ignore_merges {
            let mut whole = Vec::with_capacity(piece.len());
            for &b in piece {
                let mut buf = [0u8; 4];
                whole.extend_from_slice(
                    self.byte_encoder[b as usize]
                        .encode_utf8(&mut buf)
                        .as_bytes(),
                );
            }
            if let Some(&id) = self.token_to_id.get(&whole) {
                return vec![id];
            }
        }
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
        } else if is_number(c0) {
            let mut k = j;
            while k < chars.len() && is_number(chars[k]) {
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
                && !is_number(chars[k])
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

/// Mistral's Tekken pretokenization: the o200k letter rules without the
/// contraction suffixes, digit groups of three counted from the end of a
/// run, and a `/` tail on punctuation runs.
fn tekken_split(text: &str) -> Vec<Vec<u8>> {
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    // |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    // |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
    // | ?[^\s\p{L}\p{N}]+[\r\n/]*
    // |\s*[\r\n]+
    // |\s+(?!\S)
    // |\s+
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars[i].1;
    let off = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let is_l = is_letter;
    let is_n = is_number;
    let is_s = |c: char| c.is_whitespace();
    let is_nl = |c: char| c == '\r' || c == '\n';
    // S1 = Lu|Lt|Lm|Lo|M and S2 = Ll|Lm|Lo|M.
    let s1 = |c: char| {
        matches!(
            get_general_category(c),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        ) || is_mark(c)
    };
    let s2 = |c: char| {
        matches!(
            get_general_category(c),
            GeneralCategory::LowercaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
        ) || is_mark(c)
    };
    let prefix_at = |j: usize| j < n && !is_l(at(j)) && !is_nl(at(j)) && !is_n(at(j));

    // Alternative A: optional prefix, S1*, S2+.
    let match_a = |from: usize| -> Option<usize> {
        for with_prefix in [true, false] {
            let mut j = from;
            if with_prefix {
                if prefix_at(j) {
                    j += 1;
                } else {
                    continue;
                }
            }
            let mut k = j;
            while k < n && s1(at(k)) {
                k += 1;
            }
            // S1* is greedy: give characters back until S2+ can match.
            loop {
                let mut m = k;
                while m < n && s2(at(m)) {
                    m += 1;
                }
                if m > k {
                    return Some(m);
                }
                if k > j {
                    k -= 1;
                } else {
                    break;
                }
            }
        }
        None
    };
    // Alternative B: optional prefix, S1+, S2*.
    let match_b = |from: usize| -> Option<usize> {
        for with_prefix in [true, false] {
            let mut j = from;
            if with_prefix {
                if prefix_at(j) {
                    j += 1;
                } else {
                    continue;
                }
            }
            let mut k = j;
            while k < n && s1(at(k)) {
                k += 1;
            }
            if k > j {
                while k < n && s2(at(k)) {
                    k += 1;
                }
                return Some(k);
            }
        }
        None
    };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let mut end = match_a(i).or_else(|| match_b(i));
        if end.is_none() && is_n(at(i)) {
            let mut r = i;
            while r < n && is_n(at(r)) {
                r += 1;
            }
            // The lookahead anchors the group at the end of the run.
            end = Some(i + (r - i - 1) % 3 + 1);
        }
        if end.is_none() {
            // Alternative D: optional space, punctuation run, then [\r\n/]*.
            let mut j = i;
            if at(j) == ' ' && j + 1 < n && !is_s(at(j + 1)) && !is_l(at(j + 1)) && !is_n(at(j + 1))
            {
                j += 1;
            }
            if j < n && !is_s(at(j)) && !is_l(at(j)) && !is_n(at(j)) {
                while j < n && !is_s(at(j)) && !is_l(at(j)) && !is_n(at(j)) {
                    j += 1;
                }
                while j < n && (is_nl(at(j)) || at(j) == '/') {
                    j += 1;
                }
                end = Some(j);
            }
        }
        if end.is_none() {
            // Alternatives E, F and G over a whitespace run.
            let mut r = i;
            while r < n && is_s(at(r)) {
                r += 1;
            }
            let last_nl = (i..r).rev().find(|&j| is_nl(at(j)));
            end = Some(match last_nl {
                // E: \s*[\r\n]+ ends after the last newline of the run.
                Some(l) => l + 1,
                // F: \s+(?!\S) keeps the last whitespace for the next token.
                None if r < n && r - i >= 2 => r - 1,
                // G: \s+ (also F at end of text).
                None => r,
            });
        }
        let e = end.unwrap_or(i + 1);
        out.push(text.as_bytes()[off(i)..off(e)].to_vec());
        i = e;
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

    #[test]
    fn tekken_split_matches_reference() {
        // Reference splits from Python `regex.findall` with Tekken's pattern.
        let cases: &[(&str, &[&str])] = &[
            ("Hello, world!", &["Hello", ",", " world", "!"]),
            ("HELLO World", &["HELLO", " World"]),
            ("don't stop", &["don", "'t", " stop"]),
            ("1234567", &["1", "234", "567"]),
            (
                "a1b22c333d4444",
                &["a", "1", "b", "22", "c", "333", "d", "4", "444"],
            ),
            ("path/to/file.txt", &["path", "/to", "/file", ".txt"]),
            (
                "MiXeD CaSe 123abc",
                &["Mi", "Xe", "D", " Ca", "Se", " ", "123", "abc"],
            ),
            ("it's 5 o'clock", &["it", "'s", " ", "5", " o", "'clock"]),
            ("日本語です", &["日本語です"]),
            ("HTTPServer", &["HTTPServer"]),
            ("e.g. this", &["e", ".g", ".", " this"]),
            (
                "line1\nline2\r\n\r\nline3",
                &["line", "1", "\n", "line", "2", "\r\n\r\n", "line", "3"],
            ),
            ("  leading", &[" ", " leading"]),
            ("trailing  ", &["trailing", "  "]),
            ("a\n  b", &["a", "\n", " ", " b"]),
            ("\n  x", &["\n", " ", " x"]),
            (
                "http://example.com/a/b",
                &["http", "://", "example", ".com", "/a", "/b"],
            ),
            ("3.14159", &["3", ".", "14", "159"]),
            ("v1.2.3", &["v", "1", ".", "2", ".", "3"]),
            ("CamelCaseWord", &["Camel", "Case", "Word"]),
            ("snake_case_name", &["snake", "_case", "_name"]),
            ("ALLCAPS", &["ALLCAPS"]),
            ("mixed123ABCdef456", &["mixed", "123", "ABCdef", "456"]),
            ("  \t  ", &["  \t  "]),
            ("\r\n", &["\r\n"]),
            ("a\r\nb", &["a", "\r\n", "b"]),
            ("42", &["42"]),
            ("007 007", &["007", " ", "007"]),
            ("Ünïcödé", &["Ünïcödé"]),
            ("Ελληνικά", &["Ελληνικά"]),
            ("Привет мир", &["Привет", " мир"]),
            ("한국어 테스트", &["한국어", " 테스트"]),
            ("a/b/c//d", &["a", "/b", "/c", "//", "d"]),
            ("///", &["///"]),
            ("-1", &["-", "1"]),
            ("--flag=value", &["--", "flag", "=value"]),
            ("x=1;y=2", &["x", "=", "1", ";y", "=", "2"]),
            ("1,000,000", &["1", ",", "000", ",", "000"]),
            ("123456789012", &["123", "456", "789", "012"]),
            ("a  b   c", &["a", " ", " b", "  ", " c"]),
            ("word\n\nword", &["word", "\n\n", "word"]),
            ("  ", &["  "]),
            ("", &[]),
            (" ", &[" "]),
            ("\t\tx", &["\t", "\tx"]),
            (" {^Bc", &[" {^", "Bc"]),
            (
                "* [<B%_AZ(}c\r",
                &["*", " [<", "B", "%_", "AZ", "(}", "c", "\r"],
            ),
            ("+", &["+"]),
            ("B=0-::", &["B", "=", "0", "-::"]),
            ("B=<{B-A+9", &["B", "=<{", "B", "-A", "+", "9"]),
            ("} *0", &["}", " *", "0"]),
            ("\"+~, <=:/", &["\"+~,", " <=:/"]),
            (" +c=B", &[" +", "c", "=B"]),
            ("_$~*(\\#<#", &["_$~*(\\#<#"]),
            ("\"\r,|\r", &["\"\r", ",|\r"]),
            ("=", &["="]),
            ("&$!)", &["&$!)"]),
            (">c0%", &[">c", "0", "%"]),
            (".! $}A", &[".!", " $}", "A"]),
            ("c+=\\|?>$<", &["c", "+=\\|?>$<"]),
            (
                "#cZ\t@|`cB|\"^",
                &["#c", "Z", "\t", "@|`", "c", "B", "|\"^"],
            ),
            ("~)']`?b#?", &["~)']`?", "b", "#?"]),
            (";0", &[";", "0"]),
            ("B_'9\r{{", &["B", "_'", "9", "\r", "{{"]),
            (
                "$Z.){+\t9(+\t}?~",
                &["$Z", ".){+", "\t", "9", "(+", "\t", "}?~"],
            ),
            ("]- Z, -`-a$<,\n", &["]-", " Z", ",", " -`-", "a", "$<,\n"]),
            ("a }*", &["a", " }*"]),
            (";=\\9|", &[";=\\", "9", "|"]),
            ("%;^~B#~+{{{{ ", &["%;^~", "B", "#~+{{{{", " "]),
            (":{B/c_)", &[":{", "B", "/c", "_)"]),
            ("0!", &["0", "!"]),
            ("B a= * [;", &["B", " a", "=", " *", " [;"]),
            ("_", &["_"]),
            ("] :\n?>[@0", &["]", " :\n", "?>[@", "0"]),
            ("$", &["$"]),
            ("@@\"Z  !", &["@@\"", "Z", " ", " !"]),
            ("\n@|.&b_&[ |", &["\n", "@|.&", "b", "_&[", " |"]),
            ("b&\"^Z|\n&", &["b", "&\"^", "Z", "|\n", "&"]),
            (".?-**", &[".?-**"]),
            ("%!:-;/\r{-/&$", &["%!:-;/\r", "{-/&$"]),
            ("bb\t@\n", &["bb", "\t", "@\n"]),
            ("|>?", &["|>?"]),
            ("?[Z- -@", &["?[", "Z", "-", " -@"]),
            ("!_@", &["!_@"]),
            // Nl counts as \p{N}, not \p{L}; combining marks join either letter class.
            ("\u{216b}", &["\u{216b}"]),
            ("\u{65e5}\u{301}", &["\u{65e5}\u{301}"]),
            ("e\u{301}", &["e\u{301}"]),
            ("\u{bd}", &["\u{bd}"]),
            ("\u{1d518}\u{216b}", &["\u{1d518}", "\u{216b}"]),
            ("a\u{301}b", &["a\u{301}b"]),
            ("\u{fb01}", &["\u{fb01}"]),
            ("\u{3b1}\u{301}\u{df}", &["\u{3b1}\u{301}\u{df}"]),
            ("1\u{216b}2", &["1\u{216b}2"]),
            ("\u{3000}\u{216b}", &["\u{3000}", "\u{216b}"]),
        ];
        for (text, expected) in cases {
            let got: Vec<String> = tekken_split(text)
                .iter()
                .map(|p| String::from_utf8(p.clone()).unwrap())
                .collect();
            let expected: Vec<String> = expected.iter().map(|s| s.to_string()).collect();
            assert_eq!(got, expected, "input {text:?}");
        }
    }

    #[test]
    fn ignore_merges_emits_whole_piece() {
        let tokens: Vec<Vec<u8>> = ["a", "b", "ab"]
            .iter()
            .map(|t| t.as_bytes().to_vec())
            .collect();
        let config = BpeConfig {
            ignore_merges: true,
            ..BpeConfig::default()
        };
        let tok = Tokenizer::new(&tokens, &[], &[], config);
        // "ab" is a token: no merge needed.
        assert_eq!(tok.encode("ab"), vec![2]);
        // "aa" is not a token: falls back to per-symbol output.
        assert_eq!(tok.encode("aa"), vec![0, 0]);

        let plain = Tokenizer::new(&tokens, &[], &[], BpeConfig::default());
        assert_eq!(plain.encode("ab"), vec![0, 1]);
    }
}
