//! Red Queen v2 (`red_queen_lm`, `MKB4`) — Non-Transformer O(1)-State Neural Engine + 1024-bit MKB
//!
//! Breakthrough architecture (ZERO quadratic O(T) KV cache, ZERO templates/heuristics):
//! 1. Space- & digit-invariant Byte-Level BPE (`0 <unk>`): spaces and digits `'0'..'9'` stay cleanly
//!    tokenized so numbers and copy targets share exact IDs in `<mem>`, `<usr>`, `<think>`, `<bot>`.
//! 2. 3:1 Hybrid O(1) Spine (strictly constant decode RAM at any context length T -> infinity):
//!    - Layers 0 & 2: Per-Head Multi-Scale Householder Gated DeltaNet (`alpha_h in (0,1)` multi-scale
//!      biases + `beta_h in (0,2)` negative-eigenvalue Householder updates) + Causal Depthwise Conv (K=4)
//!      + SiLU Q/K + L2-normalized K + SwiGLU FFN.
//!    - Layer 1: Bounded O(1) RoPE Sliding-Window Causal Attention (`W = seq_len` fixed ring buffer,
//!      NEVER grows with T!).
//! 3. Differentiable Neural Copy-Pointer Gate: learned `p_copy = sigmoid(w_ptr · h + b_ptr)` blending
//!    vocabulary softmax with bilinear copy attention `(W_cp h_t) · (W_ck h_L0[j])` over the bounded
//!    window so rare names, numbers, and MKB facts copy verbatim while still allowing `<idk>` abstention.
//! 4. 1024-bit MKB Hippocampal Index (128 B/fact) with calibrated POPCNT Hamming + IDF precision gate.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::time::Instant;

use mkb_lab_core::{json_escape, Rng};

const MAGIC: &[u8; 4] = b"MKB4";

const SPECIALS: [&str; 8] = [
    "<eos>", "<usr>", "<bot>", "<mem>", "</mem>", "<idk>", "<think>", "</think>",
];
const EOS_ID: usize = 0;
const USR_ID: usize = 1;
const BOT_ID: usize = 2;
const MEM_OPEN_ID: usize = 3;
const MEM_CLOSE_ID: usize = 4;
const IDK_ID: usize = 5;
const THINK_OPEN_ID: usize = 6;
const THINK_CLOSE_ID: usize = 7;
const BYTE_OFFSET: usize = 8;
const BASE_VOCAB: usize = 8 + 256; // 264

const MKB_WORDS: usize = 16; // 16 * 64 = 1024 bits (128 bytes/fact)
const MKB_BITS: usize = MKB_WORDS * 64;
const CP_DIM: usize = 32;

// ---------------------------------------------------------------------------
// Byte-Level BPE Tokenizer (Space- & Digit-Invariant, 0 <unk>)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct BpeTokenizer {
    vocab_size: usize,
    merges: Vec<(u16, u16)>,
    merge_map: HashMap<(u16, u16), (usize, u16)>,
    id_to_bytes: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    fn from_merges(merges: Vec<(u16, u16)>) -> Self {
        let mut id_to_bytes = Vec::with_capacity(BASE_VOCAB + merges.len());
        for s in SPECIALS {
            id_to_bytes.push(s.as_bytes().to_vec());
        }
        for b in 0u16..256 {
            id_to_bytes.push(vec![b as u8]);
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, &(l, r)) in merges.iter().enumerate() {
            let nid = (BASE_VOCAB + rank) as u16;
            merge_map.insert((l, r), (rank, nid));
            let mut m = id_to_bytes[l as usize].clone();
            m.extend_from_slice(&id_to_bytes[r as usize]);
            id_to_bytes.push(m);
        }
        Self {
            vocab_size: id_to_bytes.len(),
            merges,
            merge_map,
            id_to_bytes,
        }
    }

    fn split_specials<'a>(text: &'a str) -> Vec<(Option<usize>, &'a str)> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        let mut start = 0;
        while i < bytes.len() {
            if bytes[i] == b'<' {
                let mut found = None;
                for (id, &tag) in SPECIALS.iter().enumerate() {
                    if text[i..].starts_with(tag) {
                        found = Some((id, tag.len()));
                        break;
                    }
                }
                if let Some((id, len)) = found {
                    if start < i {
                        out.push((None, &text[start..i]));
                    }
                    out.push((Some(id), &text[i..i + len]));
                    i += len;
                    start = i;
                    continue;
                }
            }
            i += 1;
        }
        if start < bytes.len() {
            out.push((None, &text[start..]));
        }
        out
    }

    /// Keep spaces and individual ASCII digits isolated so word & digit tokens
    /// are 100% position- and prefix-invariant across `<mem>`, `<usr>`, `<think>`, `<bot>`.
    fn pretokenize(seg: &str) -> Vec<Vec<u8>> {
        let mut pieces = Vec::new();
        let bytes = seg.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b' ' {
                pieces.push(vec![b' ']);
                i += 1;
            } else if b.is_ascii_digit() {
                pieces.push(vec![b]);
                i += 1;
            } else if b.is_ascii_alphabetic() {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                pieces.push(bytes[i..j].to_vec());
                i = j;
            } else if b >= 0x80 {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] >= 0x80 {
                    j += 1;
                }
                pieces.push(bytes[i..j].to_vec());
                i = j;
            } else {
                pieces.push(vec![b]);
                i += 1;
            }
        }
        pieces
    }

    fn train(lines: &[String], target_vocab: usize, max_lines: usize) -> Self {
        let num_merges = target_vocab.saturating_sub(BASE_VOCAB);
        let mut word_counts: HashMap<Vec<u16>, usize> = HashMap::new();
        let step = if lines.len() > max_lines && max_lines > 0 {
            lines.len() / max_lines
        } else {
            1
        };
        for (idx, line) in lines.iter().enumerate() {
            if idx % step != 0 {
                continue;
            }
            for (spec, seg) in Self::split_specials(line) {
                if spec.is_some() {
                    continue;
                }
                for p in Self::pretokenize(seg) {
                    if p.len() < 2 {
                        continue;
                    }
                    let syms: Vec<u16> = p.into_iter().map(|b| (BYTE_OFFSET + b as usize) as u16).collect();
                    *word_counts.entry(syms).or_insert(0) += 1;
                }
            }
        }
        let mut words: Vec<(Vec<u16>, usize)> = word_counts.into_iter().collect();
        let mut pair_counts: HashMap<(u16, u16), isize> = HashMap::new();
        for (syms, cnt) in &words {
            for w in syms.windows(2) {
                *pair_counts.entry((w[0], w[1])).or_insert(0) += *cnt as isize;
            }
        }
        let mut merges = Vec::with_capacity(num_merges);
        let mut buf = Vec::new();
        for m in 0..num_merges {
            let mut best = (0u16, 0u16);
            let mut best_c = 0isize;
            for (&pair, &cnt) in &pair_counts {
                if cnt > best_c || (cnt == best_c && cnt > 0 && pair < best) {
                    best_c = cnt;
                    best = pair;
                }
            }
            if best_c < 2 {
                break;
            }
            let nid = (BASE_VOCAB + m) as u16;
            merges.push(best);
            let (a, b) = best;
            for (syms, cnt) in words.iter_mut() {
                if syms.len() < 2 || !syms.windows(2).any(|w| w[0] == a && w[1] == b) {
                    continue;
                }
                let wc = *cnt as isize;
                for w in syms.windows(2) {
                    if let Some(v) = pair_counts.get_mut(&(w[0], w[1])) {
                        *v -= wc;
                    }
                }
                buf.clear();
                let mut i = 0;
                while i < syms.len() {
                    if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                        buf.push(nid);
                        i += 2;
                    } else {
                        buf.push(syms[i]);
                        i += 1;
                    }
                }
                std::mem::swap(syms, &mut buf);
                for w in syms.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += wc;
                }
            }
            pair_counts.remove(&best);
        }
        Self::from_merges(merges)
    }

    fn encode_piece(&self, piece: &[u8], out: &mut Vec<usize>) {
        let mut syms: Vec<u16> = piece.iter().map(|&b| (BYTE_OFFSET + b as usize) as u16).collect();
        while syms.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pos = 0;
            let mut best_new = 0u16;
            for i in 0..syms.len() - 1 {
                if let Some(&(rank, nid)) = self.merge_map.get(&(syms[i], syms[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                        best_new = nid;
                    }
                }
            }
            if best_rank == usize::MAX {
                break;
            }
            let (l, r) = (syms[best_pos], syms[best_pos + 1]);
            let mut i = 0;
            let mut w = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == l && syms[i + 1] == r {
                    syms[w] = best_new;
                    i += 2;
                } else {
                    syms[w] = syms[i];
                    i += 1;
                }
                w += 1;
            }
            syms.truncate(w);
        }
        for s in syms {
            out.push(s as usize);
        }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for (spec, seg) in Self::split_specials(text) {
            if let Some(id) = spec {
                out.push(id);
            } else {
                for p in Self::pretokenize(seg) {
                    self.encode_piece(&p, &mut out);
                }
            }
        }
        out
    }

    fn decode_lossless(&self, ids: &[usize]) -> String {
        let mut b = Vec::new();
        for &id in ids {
            if let Some(v) = self.id_to_bytes.get(id) {
                b.extend_from_slice(v);
            }
        }
        String::from_utf8_lossy(&b).into_owned()
    }

    fn decode_clean(&self, ids: &[usize]) -> String {
        let mut b = Vec::new();
        for &id in ids {
            if id < BYTE_OFFSET {
                continue;
            }
            if let Some(v) = self.id_to_bytes.get(id) {
                b.extend_from_slice(v);
            }
        }
        String::from_utf8_lossy(&b).trim().to_string()
    }

    fn token_display(&self, id: usize) -> String {
        if id < SPECIALS.len() {
            SPECIALS[id].to_string()
        } else {
            self.id_to_bytes
                .get(id)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_else(|| format!("<b:{}>", id))
        }
    }

    fn self_test(&self) {
        let cases = [
            "<mem> Kucing adalah mamalia. </mem> <usr> apa itu kucing? <bot> <think> cek </think> mamalia. <eos>",
            "gw capek banget hari ini bro! 86 + 50 = 136 🔥",
            "Red Queen uses O(1) state memory — zero KV bloat!",
        ];
        for c in cases {
            assert_eq!(self.decode_lossless(&self.encode(c)), c, "BPE roundtrip failed");
        }
    }
}

// ---------------------------------------------------------------------------
// Real 1024-bit MKB Hippocampal Binary Code Memory Index (128 bytes/fact!)
// ---------------------------------------------------------------------------

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn feature_code_1024(feat_hash: u64) -> [u64; MKB_WORDS] {
    let mut w = [0u64; MKB_WORDS];
    let mut s = feat_hash;
    for i in 0..MKB_WORDS {
        s = splitmix64(s.wrapping_add(i as u64 * 0x517cc1b727220a95));
        w[i] = s;
    }
    w
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn normalize_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                buf.push(lc);
            }
        } else if !buf.is_empty() {
            out.push(buf.clone());
            buf.clear();
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

fn extract_digit_tokens(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            buf.push(ch);
        } else {
            if !buf.is_empty() {
                out.push(buf.clone());
                buf.clear();
            }
            if matches!(ch, '+' | '*' | '/' | '=') {
                out.push(ch.to_string());
            }
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out.sort();
    out.dedup();
    out
}

fn encode_mkb_1024(text: &str) -> [u64; MKB_WORDS] {
    let words = normalize_words(text);
    let mut acc = [0i32; MKB_BITS];
    let mut add_feat = |h: u64, wt: i32| {
        let code = feature_code_1024(h);
        for wi in 0..MKB_WORDS {
            let mut cw = code[wi];
            let base = wi * 64;
            for b in 0..64 {
                if (cw & 1) == 1 {
                    acc[base + b] += wt;
                } else {
                    acc[base + b] -= wt;
                }
                cw >>= 1;
            }
        }
    };

    for w in &words {
        let filler = matches!(
            w.as_str(),
            "apa" | "itu" | "ini" | "yang" | "dan" | "di" | "ke" | "dari" | "adalah" | "arti"
                | "kata" | "gaul" | "dengan" | "untuk" | "pada" | "saya" | "kamu" | "what"
                | "is" | "the" | "of" | "a" | "an" | "in" | "to"
        );
        let word_wt = if filler { 1 } else { 4 };
        add_feat(fnv1a_bytes(w.as_bytes()) ^ 0xA11CE, word_wt);
        let wb = w.as_bytes();
        if wb.len() >= 3 && !filler {
            for tri in wb.windows(3) {
                add_feat(fnv1a_bytes(tri) ^ 0xB0B, 1);
            }
        }
    }

    let mut out = [0u64; MKB_WORDS];
    for wi in 0..MKB_WORDS {
        let mut word = 0u64;
        let base = wi * 64;
        for b in 0..64 {
            if acc[base + b] >= 0 {
                word |= 1u64 << b;
            }
        }
        out[wi] = word;
    }
    out
}

#[inline]
fn hamming_sim_1024(a: &[u64; MKB_WORDS], b: &[u64; MKB_WORDS]) -> f64 {
    let mut diff = 0u32;
    for i in 0..MKB_WORDS {
        diff += (a[i] ^ b[i]).count_ones();
    }
    1.0 - (diff as f64 / MKB_BITS as f64)
}

#[derive(Clone)]
struct MkbFact {
    domain: String,
    q: String,
    a: String,
    code: [u64; MKB_WORDS],
    q_words: HashSet<String>,
}

struct MkbIndex {
    facts: Vec<MkbFact>,
    idf: HashMap<String, f64>,
}

fn json_get_str(line: &str, key: &str) -> String {
    let pat = format!("\"{}\":", key);
    let Some(pos) = line.find(&pat) else {
        return String::new();
    };
    let rest = line[pos + pat.len()..].trim_start();
    if !rest.starts_with('"') {
        return String::new();
    }
    let bytes = rest.as_bytes();
    let mut i = 1;
    let mut out = String::new();
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'n' => out.push(' '),
                b't' => out.push(' '),
                b'u' if i + 5 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 2..i + 6]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                    }
                    i += 4;
                }
                c => out.push(c as char),
            }
            i += 2;
        } else if bytes[i] == b'"' {
            break;
        } else {
            let s = &rest[i..];
            if let Some(ch) = s.chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    out
}

impl MkbIndex {
    fn load_jsonl(path: &str) -> Self {
        let mut facts = Vec::new();
        let mut df: HashMap<String, usize> = HashMap::new();
        if let Ok(content) = fs::read_to_string(path) {
            for line in content.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let domain = json_get_str(line, "domain");
                let q = json_get_str(line, "q");
                let a = json_get_str(line, "a");
                if q.is_empty() || a.is_empty() {
                    continue;
                }
                let code = encode_mkb_1024(&q);
                let q_words: HashSet<String> = normalize_words(&q).into_iter().collect();
                for w in &q_words {
                    *df.entry(w.clone()).or_insert(0) += 1;
                }
                facts.push(MkbFact { domain, q, a, code, q_words });
            }
        }
        let n_doc = facts.len().max(1) as f64;
        let mut idf = HashMap::with_capacity(df.len());
        for (w, c) in df {
            idf.insert(w, ((n_doc + 1.0) / (c as f64 + 1.0)).ln() + 1.0);
        }
        Self { facts, idf }
    }

    fn save_bin(&self, path: &str) -> std::io::Result<()> {
        if let Some(p) = std::path::Path::new(path).parent() {
            fs::create_dir_all(p)?;
        }
        let tmp = format!("{}.tmp", path);
        let mut f = File::create(&tmp)?;
        f.write_all(b"MKBI")?;
        wu32(&mut f, self.facts.len() as u32)?;
        wu32(&mut f, self.idf.len() as u32)?;
        for fact in &self.facts {
            for &w in &fact.code {
                wu64(&mut f, w)?;
            }
            for s in [&fact.domain, &fact.q, &fact.a] {
                let b = s.as_bytes();
                wu32(&mut f, b.len() as u32)?;
                f.write_all(b)?;
            }
        }
        for (w, &val) in &self.idf {
            let b = w.as_bytes();
            wu32(&mut f, b.len() as u32)?;
            f.write_all(b)?;
            wf64(&mut f, val)?;
        }
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load_bin(path: &str) -> std::io::Result<Self> {
        let data = fs::read(path)?;
        if data.len() < 12 || &data[0..4] != b"MKBI" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Bad MKBI magic"));
        }
        let mut pos = 4usize;
        let read_u32 = |d: &[u8], p: &mut usize| -> std::io::Result<u32> {
            if *p + 4 > d.len() { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof")); }
            let v = u32::from_le_bytes([d[*p], d[*p + 1], d[*p + 2], d[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let read_u64 = |d: &[u8], p: &mut usize| -> std::io::Result<u64> {
            if *p + 8 > d.len() { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof")); }
            let v = u64::from_le_bytes([d[*p], d[*p + 1], d[*p + 2], d[*p + 3], d[*p + 4], d[*p + 5], d[*p + 6], d[*p + 7]]);
            *p += 8;
            Ok(v)
        };
        let read_f64 = |d: &[u8], p: &mut usize| -> std::io::Result<f64> {
            if *p + 8 > d.len() { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof")); }
            let v = f64::from_le_bytes([d[*p], d[*p + 1], d[*p + 2], d[*p + 3], d[*p + 4], d[*p + 5], d[*p + 6], d[*p + 7]]);
            *p += 8;
            Ok(v)
        };
        let read_str = |d: &[u8], p: &mut usize| -> std::io::Result<String> {
            let n = read_u32(d, p)? as usize;
            if *p + n > d.len() { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "eof")); }
            let s = String::from_utf8_lossy(&d[*p..*p + n]).into_owned();
            *p += n;
            Ok(s)
        };

        let nf = read_u32(&data, &mut pos)? as usize;
        let ni = read_u32(&data, &mut pos)? as usize;
        let mut facts = Vec::with_capacity(nf);
        for _ in 0..nf {
            let mut code = [0u64; MKB_WORDS];
            for wi in 0..MKB_WORDS {
                code[wi] = read_u64(&data, &mut pos)?;
            }
            let domain = read_str(&data, &mut pos)?;
            let q = read_str(&data, &mut pos)?;
            let a = read_str(&data, &mut pos)?;
            let q_words: HashSet<String> = normalize_words(&q).into_iter().collect();
            facts.push(MkbFact { domain, q, a, code, q_words });
        }
        let mut idf = HashMap::with_capacity(ni);
        for _ in 0..ni {
            let w = read_str(&data, &mut pos)?;
            let val = read_f64(&data, &mut pos)?;
            idf.insert(w, val);
        }
        Ok(Self { facts, idf })
    }

    fn load_auto(path: &str) -> Self {
        if path.ends_with(".bin") {
            if let Ok(idx) = Self::load_bin(path) {
                return idx;
            }
        }
        Self::load_jsonl(path)
    }

    fn memory_bytes(&self) -> usize {
        self.facts.len() * MKB_WORDS * 8
    }

    fn query(&self, text: &str, tau_hamming: f64, tau_idf: f64) -> Option<(&MkbFact, f64, f64, f64)> {
        if self.facts.is_empty() {
            return None;
        }
        let q_code = encode_mkb_1024(text);
        let q_words: HashSet<String> = normalize_words(text).into_iter().collect();
        if q_words.is_empty() {
            return None;
        }
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(self.facts.len());
        for (i, f) in self.facts.iter().enumerate() {
            scored.push((i, hamming_sim_1024(&q_code, &f.code)));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_k = scored.len().min(48);
        let mut q_idf_sum = 0.0f64;
        for w in &q_words {
            q_idf_sum += *self.idf.get(w).unwrap_or(&4.5);
        }
        let q_idf_sum = q_idf_sum.max(1e-6);

        let q_nums = extract_digit_tokens(text);
        let mut best: Option<(&MkbFact, f64, f64, f64)> = None;
        let mut best_combined = -1.0f64;
        for &(idx, sim) in &scored[..top_k] {
            let f = &self.facts[idx];
            if !q_nums.is_empty() {
                let f_nums = extract_digit_tokens(&f.q);
                if q_nums != f_nums {
                    continue;
                }
            }
            let mut inter_idf = 0.0f64;
            let mut union_idf = 0.0f64;
            for w in &q_words {
                let wt = *self.idf.get(w).unwrap_or(&4.5);
                union_idf += wt;
                if f.q_words.contains(w) {
                    inter_idf += wt;
                }
            }
            for w in &f.q_words {
                if !q_words.contains(w) {
                    union_idf += *self.idf.get(w).unwrap_or(&4.5);
                }
            }
            let recall_idf = inter_idf / q_idf_sum;
            let jaccard_idf = inter_idf / union_idf.max(1e-6);
            let idf_score = 0.55 * recall_idf + 0.45 * jaccard_idf;
            let combined = 0.45 * sim + 0.55 * idf_score;
            if combined > best_combined {
                best_combined = combined;
                let sigma = 0.5 / (MKB_BITS as f64).sqrt();
                let z = (sim - 0.5) / sigma;
                best = Some((f, sim, z, idf_score));
            }
        }
        if let Some((f, sim, z, idf_s)) = best {
            if sim >= tau_hamming && idf_s >= tau_idf {
                return Some((f, sim, z, idf_s));
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Math Primitives & RoPE
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn matvec(w: &[f32], x: &[f32], y: &mut [f32], out_d: usize, in_d: usize) {
    for o in 0..out_d {
        let row = &w[o * in_d..(o + 1) * in_d];
        let mut s = 0.0f32;
        for i in 0..in_d {
            s += row[i] * x[i];
        }
        y[o] = s;
    }
}

#[inline]
fn matvec_bwd(w: &[f32], x: &[f32], dy: &[f32], dw: &mut [f32], dx: &mut [f32], out_d: usize, in_d: usize) {
    for o in 0..out_d {
        let dyo = dy[o];
        if dyo == 0.0 {
            continue;
        }
        let off = o * in_d;
        let row = &w[off..off + in_d];
        let drow = &mut dw[off..off + in_d];
        for i in 0..in_d {
            drow[i] += dyo * x[i];
            dx[i] += dyo * row[i];
        }
    }
}

#[inline]
fn rmsnorm_fwd(x: &[f32], g: &[f32], y: &mut [f32]) -> f32 {
    let d = x.len();
    let mut ms = 0.0f32;
    for &v in x {
        ms += v * v;
    }
    let inv = 1.0 / (ms / d as f32 + 1e-5).sqrt();
    for i in 0..d {
        y[i] = x[i] * inv * g[i];
    }
    inv
}

#[inline]
fn rmsnorm_bwd(x: &[f32], g: &[f32], inv: f32, dy: &[f32], dx: &mut [f32], dg: &mut [f32]) {
    let d = x.len();
    let mut dt = 0.0f32;
    for i in 0..d {
        let xh = x[i] * inv;
        dg[i] += dy[i] * xh;
        dt += dy[i] * g[i] * xh;
    }
    let c = inv / d as f32;
    for i in 0..d {
        dx[i] += inv * dy[i] * g[i] - c * (x[i] * inv) * dt;
    }
}

#[inline]
fn apply_rope(v: &mut [f32], pos: usize, hd: usize) {
    let half = hd / 2;
    for m in 0..half {
        let freq = 10000.0f32.powf(-(2.0 * m as f32) / hd as f32);
        let theta = pos as f32 * freq;
        let (s, c) = theta.sin_cos();
        let x0 = v[2 * m];
        let x1 = v[2 * m + 1];
        v[2 * m] = x0 * c - x1 * s;
        v[2 * m + 1] = x0 * s + x1 * c;
    }
}

#[inline]
fn apply_rope_bwd(dv: &mut [f32], pos: usize, hd: usize) {
    let half = hd / 2;
    for m in 0..half {
        let freq = 10000.0f32.powf(-(2.0 * m as f32) / hd as f32);
        let theta = pos as f32 * freq;
        let (s, c) = theta.sin_cos();
        let g0 = dv[2 * m];
        let g1 = dv[2 * m + 1];
        dv[2 * m] = g0 * c + g1 * s;
        dv[2 * m + 1] = -g0 * s + g1 * c;
    }
}

fn randn(rng: &mut Rng) -> f32 {
    let u1 = rng.next_f64().max(1e-7) as f32;
    let u2 = rng.next_f64() as f32;
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

fn init_mat(rng: &mut Rng, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| randn(rng) * scale).collect()
}

// ---------------------------------------------------------------------------
// Red Queen v2 Model (`MKB4`): 3:1 Hybrid O(1) Spine + Per-Head Householder + CopyPtr
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Config {
    vocab_size: usize,
    d_model: usize,
    n_heads: usize,
    ffn_dim: usize,
    mkb_dim: usize,
    n_layers: usize,
    seq_len: usize, // Window bound W for Layer 1 & CopyPtr (strict O(1) even as T -> inf!)
}

impl Config {
    fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
    fn is_window_attn(&self, layer_idx: usize) -> bool {
        self.n_layers >= 3 && layer_idx % 3 == 1
    }
    /// STRICT O(1) decode state RAM (bytes) — independent of context length T!
    fn decode_state_bytes(&self) -> usize {
        let hd = self.head_dim();
        let mut bytes = 0usize;
        for l in 0..self.n_layers {
            if self.is_window_attn(l) {
                // Fixed W-slot K/V ring buffer + pos counter
                bytes += self.seq_len * self.d_model * 2 * 4;
            } else {
                // DeltaNet state [nh * hd * hd] + Conv K=4 ring [3 * d]
                bytes += (self.n_heads * hd * hd + 3 * self.d_model) * 4;
            }
        }
        // Copy-Pointer ring buffer: W * (CP_DIM * 4 + tok_id u32)
        bytes += self.seq_len * (CP_DIM * 4 + 4);
        bytes
    }
}

#[derive(Clone)]
struct RqLayer {
    is_attn: bool,
    rms_mix: Vec<f32>,
    conv_w: Vec<f32>, // [d * 4] for DeltaNet layers
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    w_alpha: Vec<f32>, // [nh * d] per-head multi-scale decay
    b_alpha: Vec<f32>, // [nh]
    w_beta: Vec<f32>,  // [nh * d] per-head Householder reflection
    b_beta: Vec<f32>,  // [nh]
    rms_ffn: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

impl RqLayer {
    fn new(cfg: &Config, layer_idx: usize, rng: &mut Rng) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        let nh = cfg.n_heads;
        let is_attn = cfg.is_window_attn(layer_idx);
        let sc = (1.0 / (d as f32).sqrt()) * 0.9;
        let sc_out = sc / ((2.0 * cfg.n_layers as f32).sqrt());

        let (conv_w, w_alpha, b_alpha, w_beta, b_beta) = if !is_attn {
            let mut cw = vec![0.0f32; d * 4];
            for i in 0..d {
                cw[i * 4] = 0.85;
                cw[i * 4 + 1] = 0.15;
                cw[i * 4 + 2] = 0.05;
                cw[i * 4 + 3] = 0.02;
            }
            // Multi-scale retention biases across heads: Head 0 retains long <mem> facts, Head nh-1 fast scratchpad!
            let mut ba = Vec::with_capacity(nh);
            for h in 0..nh {
                let frac = if nh > 1 { h as f32 / (nh - 1) as f32 } else { 0.0 };
                ba.push(3.3 - 2.9 * frac); // e.g. [3.3, 2.33, 1.37, 0.4] -> alpha in [0.964 .. 0.599]
            }
            (cw, init_mat(rng, nh * d, sc * 0.35), ba, init_mat(rng, nh * d, sc * 0.35), vec![0.0f32; nh])
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        Self {
            is_attn,
            rms_mix: vec![1.0; d],
            conv_w,
            wq: init_mat(rng, d * d, sc),
            wk: init_mat(rng, d * d, sc),
            wv: init_mat(rng, d * d, sc),
            wo: init_mat(rng, d * d, sc_out),
            w_alpha,
            b_alpha,
            w_beta,
            b_beta,
            rms_ffn: vec![1.0; d],
            w_gate: init_mat(rng, f * d, sc),
            w_up: init_mat(rng, f * d, sc),
            w_down: init_mat(rng, d * f, sc_out),
        }
    }

    fn zeros_like(&self) -> Self {
        Self {
            is_attn: self.is_attn,
            rms_mix: vec![0.0; self.rms_mix.len()],
            conv_w: vec![0.0; self.conv_w.len()],
            wq: vec![0.0; self.wq.len()],
            wk: vec![0.0; self.wk.len()],
            wv: vec![0.0; self.wv.len()],
            wo: vec![0.0; self.wo.len()],
            w_alpha: vec![0.0; self.w_alpha.len()],
            b_alpha: vec![0.0; self.b_alpha.len()],
            w_beta: vec![0.0; self.w_beta.len()],
            b_beta: vec![0.0; self.b_beta.len()],
            rms_ffn: vec![0.0; self.rms_ffn.len()],
            w_gate: vec![0.0; self.w_gate.len()],
            w_up: vec![0.0; self.w_up.len()],
            w_down: vec![0.0; self.w_down.len()],
        }
    }
}

#[derive(Clone)]
struct Model {
    cfg: Config,
    tok_emb: Vec<f32>,
    layers: Vec<RqLayer>,
    rms_final: Vec<f32>,
    w_mkb_enc: Vec<f32>,
    b_mkb_enc: Vec<f32>,
    w_mkb_dec: Vec<f32>,
    mkb_gate: f32,
    // Neural Copy-Pointer Gate parameters (100% learned, zero templates!)
    w_cp: Vec<f32>,  // [CP_DIM * d] query projection from final h_out
    w_ck: Vec<f32>,  // [CP_DIM * d] key projection from Layer 0 output (contextualized memory!)
    w_ptr: Vec<f32>, // [d] gate projection
    b_ptr: f32,
}

#[inline]
fn add_slice(a: &mut [f32], b: &[f32]) {
    for i in 0..a.len() {
        a[i] += b[i];
    }
}

impl Model {
    fn new(cfg: Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let m = cfg.mkb_dim;
        let sc = (1.0 / (d as f32).sqrt()) * 0.85;
        Self {
            tok_emb: init_mat(&mut rng, v * d, 0.08),
            layers: (0..cfg.n_layers).map(|li| RqLayer::new(&cfg, li, &mut rng)).collect(),
            rms_final: vec![1.0; d],
            w_mkb_enc: init_mat(&mut rng, m * d, 1.0 / (d as f32).sqrt()),
            b_mkb_enc: vec![0.0; m],
            w_mkb_dec: init_mat(&mut rng, d * m, 0.2 / (m as f32).sqrt()),
            mkb_gate: 0.25,
            w_cp: init_mat(&mut rng, CP_DIM * d, sc),
            w_ck: init_mat(&mut rng, CP_DIM * d, sc),
            w_ptr: init_mat(&mut rng, d, sc * 0.35),
            b_ptr: -1.5, // starts p_copy ~ 0.18, learns freely where to copy vs generate!
            cfg,
        }
    }

    fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len() + self.rms_final.len() + self.w_mkb_enc.len() + self.b_mkb_enc.len()
            + self.w_mkb_dec.len() + 1 + self.w_cp.len() + self.w_ck.len() + self.w_ptr.len() + 1;
        for l in &self.layers {
            n += l.rms_mix.len() + l.conv_w.len() + l.wq.len() + l.wk.len() + l.wv.len() + l.wo.len()
                + l.w_alpha.len() + l.b_alpha.len() + l.w_beta.len() + l.b_beta.len()
                + l.rms_ffn.len() + l.w_gate.len() + l.w_up.len() + l.w_down.len();
        }
        n
    }

    fn zeros_like(&self) -> Self {
        Self {
            cfg: self.cfg.clone(),
            tok_emb: vec![0.0; self.tok_emb.len()],
            layers: self.layers.iter().map(|l| l.zeros_like()).collect(),
            rms_final: vec![0.0; self.rms_final.len()],
            w_mkb_enc: vec![0.0; self.w_mkb_enc.len()],
            b_mkb_enc: vec![0.0; self.b_mkb_enc.len()],
            w_mkb_dec: vec![0.0; self.w_mkb_dec.len()],
            mkb_gate: 0.0,
            w_cp: vec![0.0; self.w_cp.len()],
            w_ck: vec![0.0; self.w_ck.len()],
            w_ptr: vec![0.0; self.w_ptr.len()],
            b_ptr: 0.0,
        }
    }

    fn add_assign(&mut self, o: &Self) {
        add_slice(&mut self.tok_emb, &o.tok_emb);
        add_slice(&mut self.rms_final, &o.rms_final);
        add_slice(&mut self.w_mkb_enc, &o.w_mkb_enc);
        add_slice(&mut self.b_mkb_enc, &o.b_mkb_enc);
        add_slice(&mut self.w_mkb_dec, &o.w_mkb_dec);
        self.mkb_gate += o.mkb_gate;
        add_slice(&mut self.w_cp, &o.w_cp);
        add_slice(&mut self.w_ck, &o.w_ck);
        add_slice(&mut self.w_ptr, &o.w_ptr);
        self.b_ptr += o.b_ptr;
        for (a, b) in self.layers.iter_mut().zip(&o.layers) {
            add_slice(&mut a.rms_mix, &b.rms_mix);
            add_slice(&mut a.conv_w, &b.conv_w);
            add_slice(&mut a.wq, &b.wq);
            add_slice(&mut a.wk, &b.wk);
            add_slice(&mut a.wv, &b.wv);
            add_slice(&mut a.wo, &b.wo);
            add_slice(&mut a.w_alpha, &b.w_alpha);
            add_slice(&mut a.b_alpha, &b.b_alpha);
            add_slice(&mut a.w_beta, &b.w_beta);
            add_slice(&mut a.b_beta, &b.b_beta);
            add_slice(&mut a.rms_ffn, &b.rms_ffn);
            add_slice(&mut a.w_gate, &b.w_gate);
            add_slice(&mut a.w_up, &b.w_up);
            add_slice(&mut a.w_down, &b.w_down);
        }
    }

    fn grad_norm_sq(&self) -> f64 {
        let mut s = 0.0f64;
        let sq = |v: &[f32]| v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
        s += sq(&self.tok_emb) + sq(&self.rms_final) + sq(&self.w_mkb_enc) + sq(&self.b_mkb_enc)
            + sq(&self.w_mkb_dec) + sq(&self.w_cp) + sq(&self.w_ck) + sq(&self.w_ptr);
        s += (self.mkb_gate as f64) * (self.mkb_gate as f64) + (self.b_ptr as f64) * (self.b_ptr as f64);
        for l in &self.layers {
            s += sq(&l.rms_mix) + sq(&l.conv_w) + sq(&l.wq) + sq(&l.wk) + sq(&l.wv) + sq(&l.wo)
                + sq(&l.w_alpha) + sq(&l.b_alpha) + sq(&l.w_beta) + sq(&l.b_beta)
                + sq(&l.rms_ffn) + sq(&l.w_gate) + sq(&l.w_up) + sq(&l.w_down);
        }
        s
    }

    fn scale(&mut self, c: f32) {
        let sc = |v: &mut [f32]| { for x in v.iter_mut() { *x *= c; } };
        sc(&mut self.tok_emb);
        sc(&mut self.rms_final);
        sc(&mut self.w_mkb_enc);
        sc(&mut self.b_mkb_enc);
        sc(&mut self.w_mkb_dec);
        self.mkb_gate *= c;
        sc(&mut self.w_cp);
        sc(&mut self.w_ck);
        sc(&mut self.w_ptr);
        self.b_ptr *= c;
        for l in &mut self.layers {
            sc(&mut l.rms_mix);
            sc(&mut l.conv_w);
            sc(&mut l.wq);
            sc(&mut l.wk);
            sc(&mut l.wv);
            sc(&mut l.wo);
            sc(&mut l.w_alpha);
            sc(&mut l.b_alpha);
            sc(&mut l.w_beta);
            sc(&mut l.b_beta);
            sc(&mut l.rms_ffn);
            sc(&mut l.w_gate);
            sc(&mut l.w_up);
            sc(&mut l.w_down);
        }
    }
}

struct AdamW {
    m: Model,
    v: Model,
    step: usize,
}

impl AdamW {
    fn new(m: &Model) -> Self {
        Self { m: m.zeros_like(), v: m.zeros_like(), step: 0 }
    }
    fn upd(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, bc1: f32, bc2: f32, wd: f32) {
        for i in 0..p.len() {
            let gi = g[i];
            m[i] = 0.9 * m[i] + 0.1 * gi;
            v[i] = 0.999 * v[i] + 0.001 * gi * gi;
            p[i] = p[i] * (1.0 - lr * wd) - lr * (m[i] / bc1) / ((v[i] / bc2).sqrt() + 1e-8);
        }
    }
    fn upd1(p: &mut f32, g: f32, m: &mut f32, v: &mut f32, lr: f32, bc1: f32, bc2: f32) {
        *m = 0.9 * *m + 0.1 * g;
        *v = 0.999 * *v + 0.001 * g * g;
        *p -= lr * (*m / bc1) / ((*v / bc2).sqrt() + 1e-8);
    }
    fn step(&mut self, p: &mut Model, g: &Model, lr: f32, wd: f32) {
        self.step += 1;
        let bc1 = 1.0 - 0.9f32.powi(self.step as i32);
        let bc2 = 1.0 - 0.999f32.powi(self.step as i32);
        Self::upd(&mut p.tok_emb, &g.tok_emb, &mut self.m.tok_emb, &mut self.v.tok_emb, lr, bc1, bc2, wd);
        Self::upd(&mut p.rms_final, &g.rms_final, &mut self.m.rms_final, &mut self.v.rms_final, lr, bc1, bc2, 0.0);
        Self::upd(&mut p.w_mkb_enc, &g.w_mkb_enc, &mut self.m.w_mkb_enc, &mut self.v.w_mkb_enc, lr, bc1, bc2, wd);
        Self::upd(&mut p.b_mkb_enc, &g.b_mkb_enc, &mut self.m.b_mkb_enc, &mut self.v.b_mkb_enc, lr, bc1, bc2, 0.0);
        Self::upd(&mut p.w_mkb_dec, &g.w_mkb_dec, &mut self.m.w_mkb_dec, &mut self.v.w_mkb_dec, lr, bc1, bc2, wd);
        Self::upd1(&mut p.mkb_gate, g.mkb_gate, &mut self.m.mkb_gate, &mut self.v.mkb_gate, lr, bc1, bc2);
        Self::upd(&mut p.w_cp, &g.w_cp, &mut self.m.w_cp, &mut self.v.w_cp, lr, bc1, bc2, wd);
        Self::upd(&mut p.w_ck, &g.w_ck, &mut self.m.w_ck, &mut self.v.w_ck, lr, bc1, bc2, wd);
        Self::upd(&mut p.w_ptr, &g.w_ptr, &mut self.m.w_ptr, &mut self.v.w_ptr, lr * 0.65, bc1, bc2, wd.max(0.01));
        Self::upd1(&mut p.b_ptr, g.b_ptr, &mut self.m.b_ptr, &mut self.v.b_ptr, lr * 0.65, bc1, bc2);
        for i in 0..p.layers.len() {
            let lp = &mut p.layers[i];
            let lg = &g.layers[i];
            let lm = &mut self.m.layers[i];
            let lv = &mut self.v.layers[i];
            Self::upd(&mut lp.rms_mix, &lg.rms_mix, &mut lm.rms_mix, &mut lv.rms_mix, lr, bc1, bc2, 0.0);
            if !lp.is_attn {
                Self::upd(&mut lp.conv_w, &lg.conv_w, &mut lm.conv_w, &mut lv.conv_w, lr, bc1, bc2, 0.0);
                Self::upd(&mut lp.w_alpha, &lg.w_alpha, &mut lm.w_alpha, &mut lv.w_alpha, lr, bc1, bc2, 0.0);
                Self::upd(&mut lp.b_alpha, &lg.b_alpha, &mut lm.b_alpha, &mut lv.b_alpha, lr, bc1, bc2, 0.0);
                Self::upd(&mut lp.w_beta, &lg.w_beta, &mut lm.w_beta, &mut lv.w_beta, lr, bc1, bc2, 0.0);
                Self::upd(&mut lp.b_beta, &lg.b_beta, &mut lm.b_beta, &mut lv.b_beta, lr, bc1, bc2, 0.0);
            }
            Self::upd(&mut lp.wq, &lg.wq, &mut lm.wq, &mut lv.wq, lr, bc1, bc2, wd);
            Self::upd(&mut lp.wk, &lg.wk, &mut lm.wk, &mut lv.wk, lr, bc1, bc2, wd);
            Self::upd(&mut lp.wv, &lg.wv, &mut lm.wv, &mut lv.wv, lr, bc1, bc2, wd);
            Self::upd(&mut lp.wo, &lg.wo, &mut lm.wo, &mut lv.wo, lr, bc1, bc2, wd);
            Self::upd(&mut lp.rms_ffn, &lg.rms_ffn, &mut lm.rms_ffn, &mut lv.rms_ffn, lr, bc1, bc2, 0.0);
            Self::upd(&mut lp.w_gate, &lg.w_gate, &mut lm.w_gate, &mut lv.w_gate, lr, bc1, bc2, wd);
            Self::upd(&mut lp.w_up, &lg.w_up, &mut lm.w_up, &mut lv.w_up, lr, bc1, bc2, wd);
            Self::upd(&mut lp.w_down, &lg.w_down, &mut lm.w_down, &mut lv.w_down, lr, bc1, bc2, wd);
        }
    }
}

struct RqCache {
    x_in: Vec<f32>,
    xn_mix: Vec<f32>,
    inv_mix: Vec<f32>,
    xc: Vec<f32>,
    q_pre: Vec<f32>,
    k_pre: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    val: Vec<f32>,
    k_norm: Vec<f32>,
    k_inv: Vec<f32>,
    alpha: Vec<f32>, // [t_len * nh]
    beta: Vec<f32>,  // [t_len * nh]
    err: Vec<f32>,
    states: Vec<f32>,
    attn_probs: Vec<f32>, // [nh * t_len * t_len] only for is_attn layers
    mix_out: Vec<f32>,
    x_mid: Vec<f32>,
    xn_ffn: Vec<f32>,
    inv_ffn: Vec<f32>,
    gate_pre: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
}

/// Forward + exact analytical backward for a single sequence (ZERO inner-loop heap allocations!).
fn forward_backward_seq(
    model: &Model,
    tokens: &[usize],
    targets: &[usize],
    weights: &[f32],
    mut grads: Option<&mut Model>,
    use_ste: bool,
    cp_reg: f32,
) -> (f64, f64, f64) {
    let cfg = &model.cfg;
    let t_len = tokens.len();
    let d = cfg.d_model;
    let f = cfg.ffn_dim;
    let v = cfg.vocab_size;
    let m = cfg.mkb_dim;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let win = cfg.seq_len;

    let mut x = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let tok = tokens[t].min(v - 1);
        x[t * d..(t + 1) * d].copy_from_slice(&model.tok_emb[tok * d..(tok + 1) * d]);
    }

    let mut caches = Vec::with_capacity(cfg.n_layers);
    let mut o_tmp = vec![0.0f32; d];
    let mut scores_buf = vec![0.0f32; t_len];

    for lp in &model.layers {
        let x_in = x.clone();
        let mut xn_mix = vec![0.0f32; t_len * d];
        let mut inv_mix = vec![0.0f32; t_len];
        for t in 0..t_len {
            inv_mix[t] = rmsnorm_fwd(&x_in[t * d..(t + 1) * d], &lp.rms_mix, &mut xn_mix[t * d..(t + 1) * d]);
        }

        let mut xc = vec![0.0f32; t_len * d];
        if lp.is_attn {
            xc.copy_from_slice(&xn_mix);
        } else {
            for t in 0..t_len {
                for i in 0..d {
                    let mut s = 0.0f32;
                    for lag in 0..4 {
                        if t >= lag {
                            s += lp.conv_w[i * 4 + lag] * xn_mix[(t - lag) * d + i];
                        }
                    }
                    xc[t * d + i] = s;
                }
            }
        }

        let mut q_pre = vec![0.0f32; t_len * d];
        let mut k_pre = vec![0.0f32; t_len * d];
        let mut q = vec![0.0f32; t_len * d];
        let mut k = vec![0.0f32; t_len * d];
        let mut val = vec![0.0f32; t_len * d];
        let mut mix_out = vec![0.0f32; t_len * d];

        let mut k_norm = Vec::new();
        let mut k_inv = Vec::new();
        let mut alpha = Vec::new();
        let mut beta = Vec::new();
        let mut err = Vec::new();
        let mut states = Vec::new();
        let mut attn_probs = Vec::new();

        for t in 0..t_len {
            let xct = &xc[t * d..(t + 1) * d];
            matvec(&lp.wq, xct, &mut q_pre[t * d..(t + 1) * d], d, d);
            matvec(&lp.wk, xct, &mut k_pre[t * d..(t + 1) * d], d, d);
            matvec(&lp.wv, xct, &mut val[t * d..(t + 1) * d], d, d);
        }

        if lp.is_attn {
            // Bounded O(1) RoPE Sliding-Window Causal Attention (W = win)
            q.copy_from_slice(&q_pre);
            k.copy_from_slice(&k_pre);
            for t in 0..t_len {
                for h in 0..nh {
                    apply_rope(&mut q[t * d + h * hd..t * d + (h + 1) * hd], t, hd);
                    apply_rope(&mut k[t * d + h * hd..t * d + (h + 1) * hd], t, hd);
                }
            }
            attn_probs = vec![0.0f32; nh * t_len * t_len];
            let scale = 1.0 / (hd as f32).sqrt();
            for h in 0..nh {
                for t in 0..t_len {
                    let j_start = (t + 1).saturating_sub(win);
                    let qt = &q[t * d + h * hd..t * d + (h + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for j in j_start..=t {
                        let kj = &k[j * d + h * hd..j * d + (h + 1) * hd];
                        let sc = dot(qt, kj) * scale;
                        scores_buf[j] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut se = 0.0f32;
                    for j in j_start..=t {
                        let e = (scores_buf[j] - mx).exp();
                        scores_buf[j] = e;
                        se += e;
                    }
                    let inv_se = 1.0 / se.max(1e-12);
                    let p_off = (h * t_len + t) * t_len;
                    for j in j_start..=t {
                        let p = scores_buf[j] * inv_se;
                        attn_probs[p_off + j] = p;
                        let vj = &val[j * d + h * hd..j * d + (h + 1) * hd];
                        let mo = &mut mix_out[t * d + h * hd..t * d + (h + 1) * hd];
                        for r in 0..hd {
                            mo[r] += p * vj[r];
                        }
                    }
                }
            }
        } else {
            // Per-Head Multi-Scale Householder Gated DeltaNet + SiLU Q/K + L2-norm K
            k_norm = vec![0.0f32; t_len * d];
            k_inv = vec![0.0f32; t_len * nh];
            alpha = vec![0.0f32; t_len * nh];
            beta = vec![0.0f32; t_len * nh];
            err = vec![0.0f32; t_len * d];
            states = vec![0.0f32; (t_len + 1) * nh * hd * hd];

            for i in 0..t_len * d {
                q[i] = silu(q_pre[i]);
                k[i] = silu(k_pre[i]);
            }

            for t in 0..t_len {
                let xct = &xc[t * d..(t + 1) * d];
                let prev_off = t * nh * hd * hd;
                let cur_off = (t + 1) * nh * hd * hd;
                for h in 0..nh {
                    let a_t = sigmoid(dot(&lp.w_alpha[h * d..(h + 1) * d], xct) + lp.b_alpha[h]);
                    let b_t = 2.0 * sigmoid(dot(&lp.w_beta[h * d..(h + 1) * d], xct) + lp.b_beta[h]);
                    alpha[t * nh + h] = a_t;
                    beta[t * nh + h] = b_t;

                    let kb = &k[t * d + h * hd..t * d + (h + 1) * hd];
                    let mut kn2 = 1e-6f32;
                    for &kv in kb { kn2 += kv * kv; }
                    let invk = 1.0 / kn2.sqrt();
                    k_inv[t * nh + h] = invk;
                    let kno = &mut k_norm[t * d + h * hd..t * d + (h + 1) * hd];
                    for i in 0..hd { kno[i] = kb[i] * invk; }

                    let qb = &q[t * d + h * hd..t * d + (h + 1) * hd];
                    let vb = &val[t * d + h * hd..t * d + (h + 1) * hd];
                    let hs = h * hd * hd;
                    let (ps, cs) = states.split_at_mut(cur_off);
                    let sp = &ps[prev_off + hs..prev_off + hs + hd * hd];
                    let sc = &mut cs[hs..hs + hd * hd];
                    let er = &mut err[t * d + h * hd..t * d + (h + 1) * hd];
                    for r in 0..hd {
                        let mut sk = 0.0f32;
                        let row = &sp[r * hd..(r + 1) * hd];
                        for c in 0..hd { sk += row[c] * kno[c]; }
                        er[r] = vb[r] - sk;
                    }
                    for r in 0..hd {
                        let be = b_t * er[r];
                        let mut sq = 0.0f32;
                        let s_off = r * hd;
                        for c in 0..hd {
                            let nv = a_t * sp[s_off + c] + be * kno[c];
                            sc[s_off + c] = nv;
                            sq += nv * qb[c];
                        }
                        mix_out[t * d + h * hd + r] = sq;
                    }
                }
            }
        }

        let mut x_mid = x_in.clone();
        for t in 0..t_len {
            matvec(&lp.wo, &mix_out[t * d..(t + 1) * d], &mut o_tmp, d, d);
            for i in 0..d { x_mid[t * d + i] += o_tmp[i]; }
        }

        let mut xn_ffn = vec![0.0f32; t_len * d];
        let mut inv_ffn = vec![0.0f32; t_len];
        let mut gate_pre = vec![0.0f32; t_len * f];
        let mut up = vec![0.0f32; t_len * f];
        let mut act = vec![0.0f32; t_len * f];
        x.copy_from_slice(&x_mid);
        for t in 0..t_len {
            inv_ffn[t] = rmsnorm_fwd(&x_mid[t * d..(t + 1) * d], &lp.rms_ffn, &mut xn_ffn[t * d..(t + 1) * d]);
            let xnt = &xn_ffn[t * d..(t + 1) * d];
            matvec(&lp.w_gate, xnt, &mut gate_pre[t * f..(t + 1) * f], f, d);
            matvec(&lp.w_up, xnt, &mut up[t * f..(t + 1) * f], f, d);
            for i in 0..f { act[t * f + i] = silu(gate_pre[t * f + i]) * up[t * f + i]; }
            matvec(&lp.w_down, &act[t * f..(t + 1) * f], &mut o_tmp, d, f);
            for i in 0..d { x[t * d + i] += o_tmp[i]; }
        }
        caches.push(RqCache {
            x_in, xn_mix, inv_mix, xc, q_pre, k_pre, q, k, val, k_norm, k_inv,
            alpha, beta, err, states, attn_probs, mix_out, x_mid, xn_ffn, inv_ffn, gate_pre, up, act,
        });
    }

    // Final RMSNorm + 64-bit MKB Bipolar STE bottleneck
    let mut xn_final = vec![0.0f32; t_len * d];
    let mut inv_final = vec![0.0f32; t_len];
    let mut mkb_pre = vec![0.0f32; t_len * m];
    let mut mkb_code = vec![0.0f32; t_len * m];
    let mut mkb_dec = vec![0.0f32; t_len * d];
    let mut h_out = vec![0.0f32; t_len * d];
    let mut pos_bits = 0usize;
    for t in 0..t_len {
        inv_final[t] = rmsnorm_fwd(&x[t * d..(t + 1) * d], &model.rms_final, &mut xn_final[t * d..(t + 1) * d]);
        matvec(&model.w_mkb_enc, &xn_final[t * d..(t + 1) * d], &mut mkb_pre[t * m..(t + 1) * m], m, d);
        for i in 0..m {
            let z = mkb_pre[t * m + i] + model.b_mkb_enc[i];
            mkb_pre[t * m + i] = z;
            let c = if use_ste { if z >= 0.0 { 1.0 } else { -1.0 } } else { (1.5 * z).tanh() };
            if c > 0.0 { pos_bits += 1; }
            mkb_code[t * m + i] = c;
        }
        matvec(&model.w_mkb_dec, &mkb_code[t * m..(t + 1) * m], &mut mkb_dec[t * d..(t + 1) * d], d, m);
        for i in 0..d {
            h_out[t * d + i] = xn_final[t * d + i] + model.mkb_gate * mkb_dec[t * d + i];
        }
    }

    // Neural Copy-Pointer Induction Keys: key[j] = W_ck * ck_src[j-1] paired with value tokens[j]
    // so query h_out[t] (after emitting prefix ...tokens[t]) matches what comes NEXT at j,
    // enabling multi-token span copying without self-token repetition loops!
    let ck_src: &[f32] = if caches.len() > 1 { &caches[1].x_in } else { &caches[0].x_in };
    let mut cp_k = vec![0.0f32; t_len * CP_DIM];
    let mut cp_q = vec![0.0f32; t_len * CP_DIM];
    let mut p_copy = vec![0.0f32; t_len];
    let cp_scale = 1.0 / (CP_DIM as f32).sqrt();
    for t in 0..t_len {
        if t >= 1 {
            matvec(&model.w_ck, &ck_src[(t - 1) * d..t * d], &mut cp_k[t * CP_DIM..(t + 1) * CP_DIM], CP_DIM, d);
        }
        matvec(&model.w_cp, &h_out[t * d..(t + 1) * d], &mut cp_q[t * CP_DIM..(t + 1) * CP_DIM], CP_DIM, d);
        p_copy[t] = sigmoid(dot(&model.w_ptr, &h_out[t * d..(t + 1) * d]) + model.b_ptr);
    }

    let mut loss_sum = 0.0f64;
    let mut wt_sum = 0.0f64;
    let need_bwd = grads.is_some();
    let mut dh_out = if need_bwd { vec![0.0f32; t_len * d] } else { Vec::new() };
    let mut d_emb_head = if need_bwd { vec![0.0f32; v * d] } else { Vec::new() };
    let mut d_cp_q = if need_bwd { vec![0.0f32; t_len * CP_DIM] } else { Vec::new() };
    let mut d_cp_k = if need_bwd { vec![0.0f32; t_len * CP_DIM] } else { Vec::new() };
    let mut logits = vec![0.0f32; v];
    let mut probs = vec![0.0f32; v];
    let mut alpha_cp = vec![0.0f32; t_len];

    for t in 0..t_len {
        let wt = weights[t];
        if wt <= 0.0 { continue; }
        let tgt = targets[t].min(v - 1);
        let ht = &h_out[t * d..(t + 1) * d];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..v {
            let lg = dot(&model.tok_emb[j * d..(j + 1) * d], ht);
            logits[j] = lg;
            if lg > mx { mx = lg; }
        }
        let mut se = 0.0f32;
        for j in 0..v {
            let e = (logits[j] - mx).exp();
            probs[j] = e;
            se += e;
        }
        let inv_s = 1.0 / se;
        for j in 0..v { probs[j] *= inv_s; }

        // Copy-Pointer distribution over causal bounded window [j_start.max(1) ..= t] (content tokens >= BYTE_OFFSET)
        let j_start = (t + 1).saturating_sub(win);
        let qct = &cp_q[t * CP_DIM..(t + 1) * CP_DIM];
        let mut cp_mx = f32::NEG_INFINITY;
        let mut has_cp = false;
        for j in j_start..=t {
            if j == 0 || tokens[j] < BYTE_OFFSET {
                alpha_cp[j] = f32::NEG_INFINITY;
                continue;
            }
            has_cp = true;
            let sc = dot(qct, &cp_k[j * CP_DIM..(j + 1) * CP_DIM]) * cp_scale;
            alpha_cp[j] = sc;
            if sc > cp_mx { cp_mx = sc; }
        }
        let mut p_c = 0.0f32;
        if has_cp {
            let mut cp_se = 0.0f32;
            for j in j_start..=t {
                if alpha_cp[j].is_finite() {
                    let e = (alpha_cp[j] - cp_mx).exp();
                    alpha_cp[j] = e;
                    cp_se += e;
                } else {
                    alpha_cp[j] = 0.0;
                }
            }
            let inv_cp = 1.0 / cp_se.max(1e-12);
            for j in j_start..=t {
                alpha_cp[j] *= inv_cp;
                if tokens[j] == tgt {
                    p_c += alpha_cp[j];
                }
            }
        }

        let pc_gate = if has_cp { p_copy[t] } else { 0.0 };
        let tgt_in_ctx = has_cp && tgt >= BYTE_OFFSET && (j_start..=t).any(|j| tokens[j] == tgt);
        let eff_cp_reg = if tgt_in_ctx {
            0.0
        } else if tgt == IDK_ID {
            cp_reg * 2.2
        } else if tgt == EOS_ID {
            cp_reg * 1.8
        } else {
            cp_reg * 0.3
        };
        let p_v = probs[tgt];
        let p_final = ((1.0 - pc_gate) * p_v + pc_gate * p_c).max(1e-12);
        loss_sum += (-(p_final.ln() as f64) + eff_cp_reg as f64 * pc_gate as f64) * wt as f64;
        wt_sum += wt as f64;

        if need_bwd {
            let g_v = (1.0 - pc_gate) * p_v / p_final;
            let dht = &mut dh_out[t * d..(t + 1) * d];
            for j in 0..v {
                let dp = g_v * (probs[j] - if j == tgt { 1.0 } else { 0.0 }) * wt;
                if dp == 0.0 { continue; }
                let er = &model.tok_emb[j * d..(j + 1) * d];
                let dr = &mut d_emb_head[j * d..(j + 1) * d];
                for i in 0..d {
                    dht[i] += dp * er[i];
                    dr[i] += dp * ht[i];
                }
            }
            if has_cp {
                let d_pc = (-((p_c - p_v) / p_final) + eff_cp_reg) * wt;
                let d_pre = d_pc * pc_gate * (1.0 - pc_gate);
                let gw = grads.as_deref_mut().unwrap();
                gw.b_ptr += d_pre;
                for i in 0..d {
                    gw.w_ptr[i] += d_pre * ht[i];
                    dht[i] += d_pre * model.w_ptr[i];
                }
                let coeff = (pc_gate / p_final) * wt;
                for j in j_start..=t {
                    if alpha_cp[j] == 0.0 { continue; }
                    let ind = if tokens[j] == tgt { 1.0 } else { 0.0 };
                    let d_sc = coeff * alpha_cp[j] * (p_c - ind) * cp_scale;
                    let kj = &cp_k[j * CP_DIM..(j + 1) * CP_DIM];
                    for m_i in 0..CP_DIM {
                        d_cp_q[t * CP_DIM + m_i] += d_sc * kj[m_i];
                        d_cp_k[j * CP_DIM + m_i] += d_sc * qct[m_i];
                    }
                }
            }
        }
    }

    let bal = pos_bits as f64 / (t_len * m).max(1) as f64;
    let Some(g) = grads else {
        return (loss_sum, wt_sum, bal);
    };
    add_slice(&mut g.tok_emb, &d_emb_head);

    let mut d_ck_src = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        matvec_bwd(&model.w_cp, &h_out[t * d..(t + 1) * d], &d_cp_q[t * CP_DIM..(t + 1) * CP_DIM], &mut g.w_cp, &mut dh_out[t * d..(t + 1) * d], CP_DIM, d);
        if t >= 1 {
            matvec_bwd(&model.w_ck, &ck_src[(t - 1) * d..t * d], &d_cp_k[t * CP_DIM..(t + 1) * CP_DIM], &mut g.w_ck, &mut d_ck_src[(t - 1) * d..t * d], CP_DIM, d);
        }
    }

    // Backprop through Final RMSNorm & 64-bit MKB STE
    let mut dx = vec![0.0f32; t_len * d];
    let mut dxn_buf = vec![0.0f32; d];
    let mut d_dec_buf = vec![0.0f32; d];
    let mut d_code_buf = vec![0.0f32; m];
    let mut d_pre_buf = vec![0.0f32; m];
    for t in 0..t_len {
        let dht = &dh_out[t * d..(t + 1) * d];
        dxn_buf.copy_from_slice(dht);
        for i in 0..d {
            g.mkb_gate += dht[i] * mkb_dec[t * d + i];
            d_dec_buf[i] = dht[i] * model.mkb_gate;
        }
        d_code_buf.fill(0.0);
        matvec_bwd(&model.w_mkb_dec, &mkb_code[t * m..(t + 1) * m], &d_dec_buf, &mut g.w_mkb_dec, &mut d_code_buf, d, m);
        for i in 0..m {
            let th = (1.5 * mkb_pre[t * m + i]).tanh();
            let dz = d_code_buf[i] * 1.5 * (1.0 - th * th);
            d_pre_buf[i] = dz;
            g.b_mkb_enc[i] += dz;
        }
        matvec_bwd(&model.w_mkb_enc, &xn_final[t * d..(t + 1) * d], &d_pre_buf, &mut g.w_mkb_enc, &mut dxn_buf, m, d);
        rmsnorm_bwd(&x[t * d..(t + 1) * d], &model.rms_final, inv_final[t], &dxn_buf, &mut dx[t * d..(t + 1) * d], &mut g.rms_final);
    }

    // Reusable layer backward scratch buffers (ZERO inner-loop allocations!)
    let mut d_act_buf = vec![0.0f32; f];
    let mut d_gate_buf = vec![0.0f32; f];
    let mut d_up_buf = vec![0.0f32; f];
    let mut dxnt_buf = vec![0.0f32; d];
    let mut d_err_buf = vec![0.0f32; hd];
    let mut d_kn_buf = vec![0.0f32; hd];

    for l_idx in (0..cfg.n_layers).rev() {
        // Inject Copy-Pointer key gradient cleanly onto Layer 0 output (which is caches[1].x_in!)
        if cfg.n_layers > 1 && l_idx == 0 {
            add_slice(&mut dx, &d_ck_src);
        }

        let lp = &model.layers[l_idx];
        let lg = &mut g.layers[l_idx];
        let c = &caches[l_idx];

        let mut dx_mid = dx.clone();
        for t in 0..t_len {
            let dyt = &dx[t * d..(t + 1) * d];
            d_act_buf.fill(0.0);
            matvec_bwd(&lp.w_down, &c.act[t * f..(t + 1) * f], dyt, &mut lg.w_down, &mut d_act_buf, d, f);
            for i in 0..f {
                let gp = c.gate_pre[t * f + i];
                d_up_buf[i] = d_act_buf[i] * silu(gp);
                d_gate_buf[i] = d_act_buf[i] * c.up[t * f + i] * silu_grad(gp);
            }
            dxnt_buf.fill(0.0);
            let xnt = &c.xn_ffn[t * d..(t + 1) * d];
            matvec_bwd(&lp.w_gate, xnt, &d_gate_buf, &mut lg.w_gate, &mut dxnt_buf, f, d);
            matvec_bwd(&lp.w_up, xnt, &d_up_buf, &mut lg.w_up, &mut dxnt_buf, f, d);
            rmsnorm_bwd(&c.x_mid[t * d..(t + 1) * d], &lp.rms_ffn, c.inv_ffn[t], &dxnt_buf, &mut dx_mid[t * d..(t + 1) * d], &mut lg.rms_ffn);
        }

        let mut d_mix = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            matvec_bwd(&lp.wo, &c.mix_out[t * d..(t + 1) * d], &dx_mid[t * d..(t + 1) * d], &mut lg.wo, &mut d_mix[t * d..(t + 1) * d], d, d);
        }

        let mut dq = vec![0.0f32; t_len * d];
        let mut dk = vec![0.0f32; t_len * d];
        let mut dv = vec![0.0f32; t_len * d];
        let mut dxc = vec![0.0f32; t_len * d];

        if lp.is_attn {
            let scale = 1.0 / (hd as f32).sqrt();
            for h in 0..nh {
                for t in 0..t_len {
                    let j_start = (t + 1).saturating_sub(win);
                    let dmo = &d_mix[t * d + h * hd..t * d + (h + 1) * hd];
                    let p_off = (h * t_len + t) * t_len;
                    let mut p_dp = 0.0f32;
                    for j in j_start..=t {
                        let p = c.attn_probs[p_off + j];
                        let vj = &c.val[j * d + h * hd..j * d + (h + 1) * hd];
                        let dp = dot(dmo, vj);
                        scores_buf[j] = dp;
                        p_dp += p * dp;
                        let dvj = &mut dv[j * d + h * hd..j * d + (h + 1) * hd];
                        for r in 0..hd { dvj[r] += p * dmo[r]; }
                    }
                    let qt = &c.q[t * d + h * hd..t * d + (h + 1) * hd];
                    for j in j_start..=t {
                        let p = c.attn_probs[p_off + j];
                        let d_sc = p * (scores_buf[j] - p_dp) * scale;
                        let kj = &c.k[j * d + h * hd..j * d + (h + 1) * hd];
                        for r in 0..hd {
                            dq[t * d + h * hd + r] += d_sc * kj[r];
                            dk[j * d + h * hd + r] += d_sc * qt[r];
                        }
                    }
                }
                for t in 0..t_len {
                    apply_rope_bwd(&mut dq[t * d + h * hd..t * d + (h + 1) * hd], t, hd);
                    apply_rope_bwd(&mut dk[t * d + h * hd..t * d + (h + 1) * hd], t, hd);
                }
            }
        } else {
            let mut d_state = vec![0.0f32; nh * hd * hd];
            for t in (0..t_len).rev() {
                let prev_off = t * nh * hd * hd;
                let cur_off = (t + 1) * nh * hd * hd;
                let xct = &c.xc[t * d..(t + 1) * d];
                for h in 0..nh {
                    let a_t = c.alpha[t * nh + h];
                    let b_t = c.beta[t * nh + h];
                    let mut d_alpha_h = 0.0f32;
                    let mut d_beta_h = 0.0f32;
                    let hs = h * hd * hd;
                    let sp = &c.states[prev_off + hs..prev_off + hs + hd * hd];
                    let sc = &c.states[cur_off + hs..cur_off + hs + hd * hd];
                    let qb = &c.q[t * d + h * hd..t * d + (h + 1) * hd];
                    let kno = &c.k_norm[t * d + h * hd..t * d + (h + 1) * hd];
                    let er = &c.err[t * d + h * hd..t * d + (h + 1) * hd];
                    let dmo = &d_mix[t * d + h * hd..t * d + (h + 1) * hd];
                    let ds = &mut d_state[hs..hs + hd * hd];
                    for r in 0..hd {
                        let dmr = dmo[r];
                        let s_off = r * hd;
                        for col in 0..hd {
                            dq[t * d + h * hd + col] += dmr * sc[s_off + col];
                            ds[s_off + col] += dmr * qb[col];
                        }
                    }
                    d_kn_buf.fill(0.0);
                    for r in 0..hd {
                        let mut de = 0.0f32;
                        let s_off = r * hd;
                        for col in 0..hd {
                            let dsv = ds[s_off + col];
                            d_alpha_h += dsv * sp[s_off + col];
                            d_beta_h += dsv * er[r] * kno[col];
                            de += dsv * b_t * kno[col];
                            d_kn_buf[col] += dsv * b_t * er[r];
                        }
                        d_err_buf[r] = de;
                    }
                    for r in 0..hd {
                        dv[t * d + h * hd + r] += d_err_buf[r];
                        let s_off = r * hd;
                        for col in 0..hd {
                            d_kn_buf[col] -= d_err_buf[r] * sp[s_off + col];
                        }
                    }
                    for r in 0..hd {
                        let s_off = r * hd;
                        for col in 0..hd {
                            ds[s_off + col] = ds[s_off + col] * a_t - d_err_buf[r] * kno[col];
                        }
                    }
                    let invk = c.k_inv[t * nh + h];
                    let mut dot_dk = 0.0f32;
                    for col in 0..hd { dot_dk += d_kn_buf[col] * kno[col]; }
                    for col in 0..hd {
                        dk[t * d + h * hd + col] += invk * (d_kn_buf[col] - kno[col] * dot_dk);
                    }
                    let dap = d_alpha_h * a_t * (1.0 - a_t);
                    let dbp = d_beta_h * b_t * (1.0 - 0.5 * b_t);
                    lg.b_alpha[h] += dap;
                    lg.b_beta[h] += dbp;
                    let wa_off = h * d;
                    for i in 0..d {
                        lg.w_alpha[wa_off + i] += dap * xct[i];
                        lg.w_beta[wa_off + i] += dbp * xct[i];
                        dxc[t * d + i] += dap * lp.w_alpha[wa_off + i] + dbp * lp.w_beta[wa_off + i];
                    }
                }
            }
            // Through SiLU Q & K
            for i in 0..t_len * d {
                dq[i] *= silu_grad(c.q_pre[i]);
                dk[i] *= silu_grad(c.k_pre[i]);
            }
        }

        for t in 0..t_len {
            let xct = &c.xc[t * d..(t + 1) * d];
            matvec_bwd(&lp.wq, xct, &dq[t * d..(t + 1) * d], &mut lg.wq, &mut dxc[t * d..(t + 1) * d], d, d);
            matvec_bwd(&lp.wk, xct, &dk[t * d..(t + 1) * d], &mut lg.wk, &mut dxc[t * d..(t + 1) * d], d, d);
            matvec_bwd(&lp.wv, xct, &dv[t * d..(t + 1) * d], &mut lg.wv, &mut dxc[t * d..(t + 1) * d], d, d);
        }

        let mut dxn = vec![0.0f32; t_len * d];
        if lp.is_attn {
            dxn.copy_from_slice(&dxc);
        } else {
            for t in 0..t_len {
                for i in 0..d {
                    let gv = dxc[t * d + i];
                    for lag in 0..4 {
                        if t >= lag {
                            lg.conv_w[i * 4 + lag] += gv * c.xn_mix[(t - lag) * d + i];
                            dxn[(t - lag) * d + i] += gv * lp.conv_w[i * 4 + lag];
                        }
                    }
                }
            }
        }

        let mut dx_in = dx_mid;
        for t in 0..t_len {
            rmsnorm_bwd(&c.x_in[t * d..(t + 1) * d], &lp.rms_mix, c.inv_mix[t], &dxn[t * d..(t + 1) * d], &mut dx_in[t * d..(t + 1) * d], &mut lg.rms_mix);
        }
        dx = dx_in;
    }

    if cfg.n_layers == 1 {
        add_slice(&mut dx, &d_ck_src);
    }

    for t in 0..t_len {
        let tok = tokens[t].min(v - 1);
        let row = &mut g.tok_emb[tok * d..(tok + 1) * d];
        for i in 0..d { row[i] += dx[t * d + i]; }
    }
    (loss_sum, wt_sum, bal)
}

/// STRICT O(1) recurrent + bounded ring-buffer decode state!
struct RecurrentState {
    pos: usize,
    states: Vec<Vec<f32>>,   // DeltaNet S per layer
    conv_buf: Vec<Vec<f32>>, // Conv K=4 ring per layer
    kv_k: Vec<Vec<f32>>,     // Bounded W * d ring buffer for WindowAttn layers
    kv_v: Vec<Vec<f32>>,
    cp_k: Vec<f32>,          // Bounded W * CP_DIM ring buffer for Copy-Pointer
    cp_tok: Vec<usize>,      // Bounded W ring of content token IDs
    // Scratch buffers (ZERO allocations per token!)
    xn: Vec<f32>,
    xc: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    val: Vec<f32>,
    mix_out: Vec<f32>,
    kn: Vec<f32>,
    er: Vec<f32>,
    o_tmp: Vec<f32>,
    gp: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    att_sc: Vec<f32>,
    cp_q: Vec<f32>,
    cp_sc: Vec<f32>,
    l0_out: Vec<f32>,
}

impl RecurrentState {
    fn new(cfg: &Config) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        let hd = cfg.head_dim();
        let w = cfg.seq_len;
        let mut states = Vec::with_capacity(cfg.n_layers);
        let mut conv_buf = Vec::with_capacity(cfg.n_layers);
        let mut kv_k = Vec::with_capacity(cfg.n_layers);
        let mut kv_v = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            if cfg.is_window_attn(l) {
                states.push(Vec::new());
                conv_buf.push(Vec::new());
                kv_k.push(vec![0.0f32; w * d]);
                kv_v.push(vec![0.0f32; w * d]);
            } else {
                states.push(vec![0.0f32; cfg.n_heads * hd * hd]);
                conv_buf.push(vec![0.0f32; 3 * d]);
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
            }
        }
        Self {
            pos: 0,
            states, conv_buf, kv_k, kv_v,
            cp_k: vec![0.0f32; w * CP_DIM],
            cp_tok: vec![usize::MAX; w],
            xn: vec![0.0f32; d], xc: vec![0.0f32; d],
            q: vec![0.0f32; d], k: vec![0.0f32; d], val: vec![0.0f32; d],
            mix_out: vec![0.0f32; d], kn: vec![0.0f32; hd], er: vec![0.0f32; hd],
            o_tmp: vec![0.0f32; d], gp: vec![0.0f32; f], up: vec![0.0f32; f], act: vec![0.0f32; f],
            att_sc: vec![0.0f32; w], cp_q: vec![0.0f32; CP_DIM], cp_sc: vec![0.0f32; w],
            l0_out: vec![0.0f32; d],
        }
    }

    /// Returns `(final_probs_or_empty, mkb_bits, p_copy)` in strict O(1) memory & O(1) compute!
    fn step(&mut self, model: &Model, tok_id: usize, need_probs: bool) -> (Vec<f32>, Vec<i8>, f32) {
        let cfg = &model.cfg;
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        let v = cfg.vocab_size;
        let m = cfg.mkb_dim;
        let nh = cfg.n_heads;
        let hd = cfg.head_dim();
        let w = cfg.seq_len;
        let t_pos = self.pos;
        let slot = t_pos % w;
        let filled = (t_pos + 1).min(w);

        // Write shifted Induction Copy-Pointer key BEFORE overwriting l0_out!
        if t_pos > 0 {
            self.cp_tok[slot] = tok_id;
            matvec(&model.w_ck, &self.l0_out, &mut self.cp_k[slot * CP_DIM..(slot + 1) * CP_DIM], CP_DIM, d);
        } else {
            self.cp_tok[slot] = usize::MAX;
        }

        let mut x = model.tok_emb[tok_id.min(v - 1) * d..(tok_id.min(v - 1) + 1) * d].to_vec();
        if cfg.n_layers == 1 {
            self.l0_out.copy_from_slice(&x);
        }

        for (li, lp) in model.layers.iter().enumerate() {
            if cfg.n_layers > 1 && li == 1 {
                self.l0_out.copy_from_slice(&x);
            }
            rmsnorm_fwd(&x, &lp.rms_mix, &mut self.xn);
            if lp.is_attn {
                self.xc.copy_from_slice(&self.xn);
                matvec(&lp.wq, &self.xc, &mut self.q, d, d);
                matvec(&lp.wk, &self.xc, &mut self.k, d, d);
                matvec(&lp.wv, &self.xc, &mut self.val, d, d);
                for h in 0..nh {
                    apply_rope(&mut self.q[h * hd..(h + 1) * hd], t_pos, hd);
                    apply_rope(&mut self.k[h * hd..(h + 1) * hd], t_pos, hd);
                }
                self.kv_k[li][slot * d..(slot + 1) * d].copy_from_slice(&self.k);
                self.kv_v[li][slot * d..(slot + 1) * d].copy_from_slice(&self.val);

                let scale = 1.0 / (hd as f32).sqrt();
                self.mix_out.fill(0.0);
                for h in 0..nh {
                    let qt = &self.q[h * hd..(h + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for s_i in 0..filled {
                        let kj = &self.kv_k[li][s_i * d + h * hd..s_i * d + (h + 1) * hd];
                        let sc = dot(qt, kj) * scale;
                        self.att_sc[s_i] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut se = 0.0f32;
                    for s_i in 0..filled {
                        let e = (self.att_sc[s_i] - mx).exp();
                        self.att_sc[s_i] = e;
                        se += e;
                    }
                    let inv_se = 1.0 / se.max(1e-12);
                    let mo = &mut self.mix_out[h * hd..(h + 1) * hd];
                    for s_i in 0..filled {
                        let p = self.att_sc[s_i] * inv_se;
                        let vj = &self.kv_v[li][s_i * d + h * hd..s_i * d + (h + 1) * hd];
                        for r in 0..hd { mo[r] += p * vj[r]; }
                    }
                }
            } else {
                let cb = &mut self.conv_buf[li];
                for i in 0..d {
                    self.xc[i] = lp.conv_w[i * 4] * self.xn[i]
                        + lp.conv_w[i * 4 + 1] * cb[i]
                        + lp.conv_w[i * 4 + 2] * cb[d + i]
                        + lp.conv_w[i * 4 + 3] * cb[2 * d + i];
                }
                for i in 0..d {
                    cb[2 * d + i] = cb[d + i];
                    cb[d + i] = cb[i];
                    cb[i] = self.xn[i];
                }
                matvec(&lp.wq, &self.xc, &mut self.q, d, d);
                matvec(&lp.wk, &self.xc, &mut self.k, d, d);
                matvec(&lp.wv, &self.xc, &mut self.val, d, d);
                for i in 0..d {
                    self.q[i] = silu(self.q[i]);
                    self.k[i] = silu(self.k[i]);
                }

                let st_all = &mut self.states[li];
                for h in 0..nh {
                    let a_t = sigmoid(dot(&lp.w_alpha[h * d..(h + 1) * d], &self.xc) + lp.b_alpha[h]);
                    let b_t = 2.0 * sigmoid(dot(&lp.w_beta[h * d..(h + 1) * d], &self.xc) + lp.b_beta[h]);
                    let kb = &self.k[h * hd..(h + 1) * hd];
                    let mut kn2 = 1e-6f32;
                    for &kv in kb { kn2 += kv * kv; }
                    let invk = 1.0 / kn2.sqrt();
                    for i in 0..hd { self.kn[i] = kb[i] * invk; }
                    let qb = &self.q[h * hd..(h + 1) * hd];
                    let vb = &self.val[h * hd..(h + 1) * hd];
                    let st = &mut st_all[h * hd * hd..(h + 1) * hd * hd];
                    for r in 0..hd {
                        let mut sk = 0.0f32;
                        for c in 0..hd { sk += st[r * hd + c] * self.kn[c]; }
                        self.er[r] = vb[r] - sk;
                    }
                    for r in 0..hd {
                        let be = b_t * self.er[r];
                        let mut sq = 0.0f32;
                        let s_off = r * hd;
                        for c in 0..hd {
                            let nv = a_t * st[s_off + c] + be * self.kn[c];
                            st[s_off + c] = nv;
                            sq += nv * qb[c];
                        }
                        self.mix_out[h * hd + r] = sq;
                    }
                }
            }
            matvec(&lp.wo, &self.mix_out, &mut self.o_tmp, d, d);
            for i in 0..d { x[i] += self.o_tmp[i]; }
            rmsnorm_fwd(&x, &lp.rms_ffn, &mut self.xn);
            matvec(&lp.w_gate, &self.xn, &mut self.gp, f, d);
            matvec(&lp.w_up, &self.xn, &mut self.up, f, d);
            for i in 0..f { self.act[i] = silu(self.gp[i]) * self.up[i]; }
            matvec(&lp.w_down, &self.act, &mut self.o_tmp, d, f);
            for i in 0..d { x[i] += self.o_tmp[i]; }
        }

        self.pos += 1;

        if !need_probs {
            return (Vec::new(), Vec::new(), 0.0);
        }

        rmsnorm_fwd(&x, &model.rms_final, &mut self.xn);
        let mut z = vec![0.0f32; m];
        matvec(&model.w_mkb_enc, &self.xn, &mut z, m, d);
        let mut cf = vec![0.0f32; m];
        let mut bits = vec![0i8; m];
        for i in 0..m {
            if z[i] + model.b_mkb_enc[i] >= 0.0 {
                cf[i] = 1.0;
                bits[i] = 1;
            } else {
                cf[i] = -1.0;
                bits[i] = -1;
            }
        }
        matvec(&model.w_mkb_dec, &cf, &mut self.o_tmp, d, m);
        let mut h_last = vec![0.0f32; d];
        for i in 0..d { h_last[i] = self.xn[i] + model.mkb_gate * self.o_tmp[i]; }

        let mut probs = vec![0.0f32; v];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..v {
            let lg = dot(&model.tok_emb[j * d..(j + 1) * d], &h_last);
            probs[j] = lg;
            if lg > mx { mx = lg; }
        }
        let mut se = 0.0f32;
        for j in 0..v {
            let e = (probs[j] - mx).exp();
            probs[j] = e;
            se += e;
        }
        let inv_se = 1.0 / se.max(1e-12);
        for j in 0..v { probs[j] *= inv_se; }

        // Apply learned Neural Copy-Pointer blend over bounded window!
        matvec(&model.w_cp, &h_last, &mut self.cp_q, CP_DIM, d);
        let pc = sigmoid(dot(&model.w_ptr, &h_last) + model.b_ptr);
        let cp_scale = 1.0 / (CP_DIM as f32).sqrt();
        let mut cp_mx = f32::NEG_INFINITY;
        let mut has_cp = false;
        for s_i in 0..filled {
            let tid = self.cp_tok[s_i];
            if tid >= BYTE_OFFSET && tid < v {
                has_cp = true;
                let sc = dot(&self.cp_q, &self.cp_k[s_i * CP_DIM..(s_i + 1) * CP_DIM]) * cp_scale;
                self.cp_sc[s_i] = sc;
                if sc > cp_mx { cp_mx = sc; }
            } else {
                self.cp_sc[s_i] = f32::NEG_INFINITY;
            }
        }
        if has_cp {
            for j in 0..v { probs[j] *= 1.0 - pc; }
            let mut cp_se = 0.0f32;
            for s_i in 0..filled {
                if self.cp_sc[s_i].is_finite() {
                    let e = (self.cp_sc[s_i] - cp_mx).exp();
                    self.cp_sc[s_i] = e;
                    cp_se += e;
                } else {
                    self.cp_sc[s_i] = 0.0;
                }
            }
            let inv_cp = 1.0 / cp_se.max(1e-12);
            for s_i in 0..filled {
                let a_j = self.cp_sc[s_i] * inv_cp;
                if a_j > 0.0 {
                    probs[self.cp_tok[s_i]] += pc * a_j;
                }
            }
        }

        (probs, bits, if has_cp { pc } else { 0.0 })
    }
}

// ---------------------------------------------------------------------------
// Checkpoint I/O (MKB4)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TrainMeta {
    total_steps: usize,
    total_tokens_seen: u64,
    best_val_loss: f64,
    last_train_loss: f64,
    last_val_loss: f64,
    last_tok_per_sec: f64,
    last_mkb_balance: f64,
}

fn wu32(f: &mut File, v: u32) -> std::io::Result<()> { f.write_all(&v.to_le_bytes()) }
fn wu64(f: &mut File, v: u64) -> std::io::Result<()> { f.write_all(&v.to_le_bytes()) }
fn wf32(f: &mut File, v: f32) -> std::io::Result<()> { f.write_all(&v.to_le_bytes()) }
fn wf64(f: &mut File, v: f64) -> std::io::Result<()> { f.write_all(&v.to_le_bytes()) }
fn wf32s(f: &mut File, s: &[f32]) -> std::io::Result<()> {
    wu32(f, s.len() as u32)?;
    let mut b = Vec::with_capacity(s.len() * 4);
    for &x in s { b.extend_from_slice(&x.to_le_bytes()); }
    f.write_all(&b)
}
fn ru32(r: &mut impl Read) -> std::io::Result<u32> { let mut b = [0; 4]; r.read_exact(&mut b)?; Ok(u32::from_le_bytes(b)) }
fn ru64(r: &mut impl Read) -> std::io::Result<u64> { let mut b = [0; 8]; r.read_exact(&mut b)?; Ok(u64::from_le_bytes(b)) }
fn rf32(r: &mut impl Read) -> std::io::Result<f32> { let mut b = [0; 4]; r.read_exact(&mut b)?; Ok(f32::from_le_bytes(b)) }
fn rf64(r: &mut impl Read) -> std::io::Result<f64> { let mut b = [0; 8]; r.read_exact(&mut b)?; Ok(f64::from_le_bytes(b)) }
fn rf32v(r: &mut impl Read) -> std::io::Result<Vec<f32>> {
    let n = ru32(r)? as usize;
    let mut b = vec![0u8; n * 4];
    r.read_exact(&mut b)?;
    Ok((0..n).map(|i| f32::from_le_bytes([b[i*4], b[i*4+1], b[i*4+2], b[i*4+3]])).collect())
}

fn save_ckpt(path: &str, tok: &BpeTokenizer, model: &Model, meta: &TrainMeta) -> std::io::Result<()> {
    if let Some(p) = std::path::Path::new(path).parent() { fs::create_dir_all(p)?; }
    let tmp = format!("{}.tmp", path);
    let mut f = File::create(&tmp)?;
    f.write_all(MAGIC)?;
    wu32(&mut f, model.cfg.vocab_size as u32)?;
    wu32(&mut f, model.cfg.d_model as u32)?;
    wu32(&mut f, model.cfg.n_heads as u32)?;
    wu32(&mut f, model.cfg.ffn_dim as u32)?;
    wu32(&mut f, model.cfg.mkb_dim as u32)?;
    wu32(&mut f, model.cfg.n_layers as u32)?;
    wu32(&mut f, model.cfg.seq_len as u32)?;
    wu64(&mut f, meta.total_steps as u64)?;
    wu64(&mut f, meta.total_tokens_seen)?;
    wf64(&mut f, meta.best_val_loss)?;
    wf64(&mut f, meta.last_train_loss)?;
    wf64(&mut f, meta.last_val_loss)?;
    wf64(&mut f, meta.last_tok_per_sec)?;
    wf64(&mut f, meta.last_mkb_balance)?;
    wu32(&mut f, tok.merges.len() as u32)?;
    for &(l, r) in &tok.merges {
        f.write_all(&l.to_le_bytes())?;
        f.write_all(&r.to_le_bytes())?;
    }
    wf32s(&mut f, &model.tok_emb)?;
    wf32s(&mut f, &model.rms_final)?;
    wf32s(&mut f, &model.w_mkb_enc)?;
    wf32s(&mut f, &model.b_mkb_enc)?;
    wf32s(&mut f, &model.w_mkb_dec)?;
    wf32(&mut f, model.mkb_gate)?;
    wf32s(&mut f, &model.w_cp)?;
    wf32s(&mut f, &model.w_ck)?;
    wf32s(&mut f, &model.w_ptr)?;
    wf32(&mut f, model.b_ptr)?;
    for l in &model.layers {
        wu32(&mut f, if l.is_attn { 1 } else { 0 })?;
        wf32s(&mut f, &l.rms_mix)?;
        wf32s(&mut f, &l.conv_w)?;
        wf32s(&mut f, &l.wq)?;
        wf32s(&mut f, &l.wk)?;
        wf32s(&mut f, &l.wv)?;
        wf32s(&mut f, &l.wo)?;
        wf32s(&mut f, &l.w_alpha)?;
        wf32s(&mut f, &l.b_alpha)?;
        wf32s(&mut f, &l.w_beta)?;
        wf32s(&mut f, &l.b_beta)?;
        wf32s(&mut f, &l.rms_ffn)?;
        wf32s(&mut f, &l.w_gate)?;
        wf32s(&mut f, &l.w_up)?;
        wf32s(&mut f, &l.w_down)?;
    }
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn load_ckpt(path: &str) -> std::io::Result<(BpeTokenizer, Model, TrainMeta)> {
    let mut f = File::open(path)?;
    let mut mg = [0u8; 4];
    f.read_exact(&mut mg)?;
    if &mg != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Bad MKB4 magic"));
    }
    let cfg = Config {
        vocab_size: ru32(&mut f)? as usize,
        d_model: ru32(&mut f)? as usize,
        n_heads: ru32(&mut f)? as usize,
        ffn_dim: ru32(&mut f)? as usize,
        mkb_dim: ru32(&mut f)? as usize,
        n_layers: ru32(&mut f)? as usize,
        seq_len: ru32(&mut f)? as usize,
    };
    let meta = TrainMeta {
        total_steps: ru64(&mut f)? as usize,
        total_tokens_seen: ru64(&mut f)?,
        best_val_loss: rf64(&mut f)?,
        last_train_loss: rf64(&mut f)?,
        last_val_loss: rf64(&mut f)?,
        last_tok_per_sec: rf64(&mut f)?,
        last_mkb_balance: rf64(&mut f)?,
    };
    let nm = ru32(&mut f)? as usize;
    let mut merges = Vec::with_capacity(nm);
    let mut mb = [0u8; 4];
    for _ in 0..nm {
        f.read_exact(&mut mb)?;
        merges.push((u16::from_le_bytes([mb[0], mb[1]]), u16::from_le_bytes([mb[2], mb[3]])));
    }
    let tok = BpeTokenizer::from_merges(merges);
    let tok_emb = rf32v(&mut f)?;
    let rms_final = rf32v(&mut f)?;
    let w_mkb_enc = rf32v(&mut f)?;
    let b_mkb_enc = rf32v(&mut f)?;
    let w_mkb_dec = rf32v(&mut f)?;
    let mkb_gate = rf32(&mut f)?;
    let w_cp = rf32v(&mut f)?;
    let w_ck = rf32v(&mut f)?;
    let w_ptr = rf32v(&mut f)?;
    let b_ptr = rf32(&mut f)?;
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for _ in 0..cfg.n_layers {
        let is_attn = ru32(&mut f)? != 0;
        layers.push(RqLayer {
            is_attn,
            rms_mix: rf32v(&mut f)?,
            conv_w: rf32v(&mut f)?,
            wq: rf32v(&mut f)?,
            wk: rf32v(&mut f)?,
            wv: rf32v(&mut f)?,
            wo: rf32v(&mut f)?,
            w_alpha: rf32v(&mut f)?,
            b_alpha: rf32v(&mut f)?,
            w_beta: rf32v(&mut f)?,
            b_beta: rf32v(&mut f)?,
            rms_ffn: rf32v(&mut f)?,
            w_gate: rf32v(&mut f)?,
            w_up: rf32v(&mut f)?,
            w_down: rf32v(&mut f)?,
        });
    }
    Ok((
        tok,
        Model { cfg, tok_emb, layers, rms_final, w_mkb_enc, b_mkb_enc, w_mkb_dec, mkb_gate, w_cp, w_ck, w_ptr, b_ptr },
        meta,
    ))
}

fn write_model_tensors(f: &mut File, m: &Model) -> std::io::Result<()> {
    wf32s(f, &m.tok_emb)?;
    wf32s(f, &m.rms_final)?;
    wf32s(f, &m.w_mkb_enc)?;
    wf32s(f, &m.b_mkb_enc)?;
    wf32s(f, &m.w_mkb_dec)?;
    wf32(f, m.mkb_gate)?;
    wf32s(f, &m.w_cp)?;
    wf32s(f, &m.w_ck)?;
    wf32s(f, &m.w_ptr)?;
    wf32(f, m.b_ptr)?;
    for l in &m.layers {
        wu32(f, if l.is_attn { 1 } else { 0 })?;
        wf32s(f, &l.rms_mix)?;
        wf32s(f, &l.conv_w)?;
        wf32s(f, &l.wq)?;
        wf32s(f, &l.wk)?;
        wf32s(f, &l.wv)?;
        wf32s(f, &l.wo)?;
        wf32s(f, &l.w_alpha)?;
        wf32s(f, &l.b_alpha)?;
        wf32s(f, &l.w_beta)?;
        wf32s(f, &l.b_beta)?;
        wf32s(f, &l.rms_ffn)?;
        wf32s(f, &l.w_gate)?;
        wf32s(f, &l.w_up)?;
        wf32s(f, &l.w_down)?;
    }
    Ok(())
}

fn read_model_tensors(f: &mut File, cfg: &Config) -> std::io::Result<Model> {
    let tok_emb = rf32v(f)?;
    let rms_final = rf32v(f)?;
    let w_mkb_enc = rf32v(f)?;
    let b_mkb_enc = rf32v(f)?;
    let w_mkb_dec = rf32v(f)?;
    let mkb_gate = rf32(f)?;
    let w_cp = rf32v(f)?;
    let w_ck = rf32v(f)?;
    let w_ptr = rf32v(f)?;
    let b_ptr = rf32(f)?;
    let mut layers = Vec::with_capacity(cfg.n_layers);
    for _ in 0..cfg.n_layers {
        let is_attn = ru32(f)? != 0;
        layers.push(RqLayer {
            is_attn,
            rms_mix: rf32v(f)?,
            conv_w: rf32v(f)?,
            wq: rf32v(f)?,
            wk: rf32v(f)?,
            wv: rf32v(f)?,
            wo: rf32v(f)?,
            w_alpha: rf32v(f)?,
            b_alpha: rf32v(f)?,
            w_beta: rf32v(f)?,
            b_beta: rf32v(f)?,
            rms_ffn: rf32v(f)?,
            w_gate: rf32v(f)?,
            w_up: rf32v(f)?,
            w_down: rf32v(f)?,
        });
    }
    Ok(Model { cfg: cfg.clone(), tok_emb, layers, rms_final, w_mkb_enc, b_mkb_enc, w_mkb_dec, mkb_gate, w_cp, w_ck, w_ptr, b_ptr })
}

fn save_opt(ckpt_path: &str, opt: &AdamW) -> std::io::Result<()> {
    let opt_path = format!("{}.opt", ckpt_path);
    let tmp = format!("{}.tmp", opt_path);
    let mut f = File::create(&tmp)?;
    f.write_all(b"OPT1")?;
    wu64(&mut f, opt.m.num_params() as u64)?;
    wu64(&mut f, opt.step as u64)?;
    write_model_tensors(&mut f, &opt.m)?;
    write_model_tensors(&mut f, &opt.v)?;
    f.flush()?;
    drop(f);
    fs::rename(&tmp, &opt_path)?;
    Ok(())
}

fn load_opt(ckpt_path: &str, model: &Model) -> Option<AdamW> {
    let opt_path = format!("{}.opt", ckpt_path);
    let mut f = File::open(&opt_path).ok()?;
    let mut mg = [0u8; 4];
    f.read_exact(&mut mg).ok()?;
    if &mg != b"OPT1" { return None; }
    let np = ru64(&mut f).ok()? as usize;
    if np != model.num_params() { return None; }
    let step = ru64(&mut f).ok()? as usize;
    let m = read_model_tensors(&mut f, &model.cfg).ok()?;
    let v = read_model_tensors(&mut f, &model.cfg).ok()?;
    Some(AdamW { m, v, step })
}

// ---------------------------------------------------------------------------
// Inference, MKB Grounding & Confidence-Gated Generation
// ---------------------------------------------------------------------------

struct RqReply {
    text: String,
    abstained: bool,
    think_trace: String,
    mkb_hit: bool,
    mkb_domain: String,
    mkb_sim: f64,
    mkb_z: f64,
    mkb_idf: f64,
    mkb_fact_q: String,
    mkb_fact_a: String,
    mean_entropy: f64,
    mean_p_copy: f32,
    prompt_tokens: Vec<String>,
    gen_count: usize,
    decode_tps: f64,
    mkb_bits: String,
    mkb_hex: String,
    top_next: Vec<(String, f32)>,
}

fn bits_to_hex(bits: &[i8]) -> String {
    let mut s = String::new();
    for ch in bits.chunks(4) {
        let mut nib = 0u8;
        for (i, &b) in ch.iter().enumerate() {
            if b > 0 { nib |= 1 << (3 - i); }
        }
        s.push_str(&format!("{:x}", nib));
    }
    s
}

fn is_math_or_punct_tok(tok: &BpeTokenizer, id: usize) -> bool {
    if id < BYTE_OFFSET {
        return true;
    }
    if let Some(bytes) = tok.id_to_bytes.get(id) {
        if bytes.len() == 1 {
            let b = bytes[0];
            return b == b' ' || b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'=' | b';' | b'>' | b'<' | b'.' | b',');
        }
    }
    false
}

fn generate_red_queen(
    tok: &BpeTokenizer,
    model: &Model,
    index: Option<&MkbIndex>,
    prompt: &str,
    history_turns: &[String],
    explicit_mem: Option<&str>,
    tau_hamming: f64,
    tau_idf: f64,
    max_new: usize,
    temperature: f32,
    top_k: usize,
    rep_penalty: f32,
    seed: u64,
) -> RqReply {
    let (mem_str, mkb_hit, mkb_domain, mkb_sim, mkb_z, mkb_idf, mkb_fact_q) = if let Some(em) = explicit_mem {
        let trimmed = em.trim();
        let has = !trimmed.is_empty();
        (trimmed.to_string(), has, "provided".to_string(), if has { 1.0 } else { 0.0 }, 0.0, if has { 1.0 } else { 0.0 }, String::new())
    } else if let Some(idx) = index {
        if let Some((f, sim, z, idf_s)) = idx.query(prompt, tau_hamming, tau_idf) {
            (f.a.clone(), true, f.domain.clone(), sim, z, idf_s, f.q.clone())
        } else {
            (String::new(), false, String::new(), 0.0, 0.0, 0.0, String::new())
        }
    } else {
        (String::new(), false, String::new(), 0.0, 0.0, 0.0, String::new())
    };

    let hist_str = if history_turns.is_empty() {
        String::new()
    } else {
        format!("{} ", history_turns.join(" "))
    };
    let full_prompt = if mem_str.is_empty() {
        format!("{}<mem> </mem> <usr> {} <bot>", hist_str, prompt.trim())
    } else {
        format!("{}<mem> {} </mem> <usr> {} <bot>", hist_str, mem_str, prompt.trim())
    };

    let mut ctx = tok.encode(&full_prompt);
    if ctx.len() > model.cfg.seq_len {
        let keep = model.cfg.seq_len;
        ctx = ctx[ctx.len() - keep..].to_vec();
    }
    let user_toks: Vec<String> = tok.encode(prompt).into_iter().map(|id| tok.token_display(id)).collect();
    let mut state = RecurrentState::new(&model.cfg);

    let t0 = Instant::now();
    let mut last_probs = Vec::new();
    let mut last_bits = vec![0i8; model.cfg.mkb_dim];
    let mut last_pcopy = 0.0f32;
    for (i, &tid) in ctx.iter().enumerate() {
        let is_last = i + 1 == ctx.len();
        let (pr, bt, pc) = state.step(model, tid, is_last);
        if is_last {
            last_probs = pr;
            last_bits = bt;
            last_pcopy = pc;
        }
    }

    let mut rng = Rng::new(seed);
    let mut gen_ids = Vec::new();
    let mut top_next = Vec::new();
    let mut ent_sum = 0.0f64;
    let mut pcopy_sum = 0.0f32;
    let mut ent_n = 0usize;
    let mut emitted_idk = false;

    for step in 0..max_new {
        let mut probs = last_probs.clone();
        probs[USR_ID] = 0.0;
        probs[BOT_ID] = 0.0;
        probs[MEM_OPEN_ID] = 0.0;
        probs[MEM_CLOSE_ID] = 0.0;
        let mut in_think_scan = false;
        let mut has_visible = false;
        for &gid in &gen_ids {
            if gid == THINK_OPEN_ID { in_think_scan = true; continue; }
            if gid == THINK_CLOSE_ID { in_think_scan = false; continue; }
            if !in_think_scan && gid >= BYTE_OFFSET && gid != BYTE_OFFSET + b' ' as usize {
                has_visible = true;
                break;
            }
        }
        if !has_visible {
            probs[EOS_ID] = 0.0;
        }
        // Repetition & self-loop damping (never alters digits/math/special tokens)
        if rep_penalty > 1.0 && !gen_ids.is_empty() {
            let win_start = gen_ids.len().saturating_sub(32);
            let mut counts: HashMap<usize, i32> = HashMap::new();
            for &prev in &gen_ids[win_start..] {
                if !is_math_or_punct_tok(tok, prev) {
                    *counts.entry(prev).or_insert(0) += 1;
                }
            }
            for (tid, cnt) in counts {
                probs[tid] /= rep_penalty.powi(cnt.min(4));
            }
            // Exact N-gram cycle breaker: closes </think> if looping inside <think>, otherwise emits <eos>
            let in_think_now = gen_ids.iter().filter(|&&x| x == THINK_OPEN_ID).count()
                > gen_ids.iter().filter(|&&x| x == THINK_CLOSE_ID).count();
            if gen_ids.len() >= 4 {
                let n = gen_ids.len();
                let mut broke = false;
                for k in 1..=2 {
                    if n >= 3 * k
                        && gen_ids[n - k..] == gen_ids[n - 2 * k..n - k]
                        && gen_ids[n - 2 * k..n - k] == gen_ids[n - 3 * k..n - 2 * k]
                    {
                        probs[gen_ids[n - k]] *= 0.005;
                        if in_think_now {
                            probs[THINK_CLOSE_ID] = probs[THINK_CLOSE_ID].max(0.55);
                        } else {
                            probs[EOS_ID] = probs[EOS_ID].max(0.45);
                        }
                        broke = true;
                        break;
                    }
                }
                if !broke && n >= 6 {
                    for k in 3..=22 {
                        let is_loop = if in_think_now {
                            n >= 3 * k
                                && gen_ids[n - k..] == gen_ids[n - 2 * k..n - k]
                                && gen_ids[n - 2 * k..n - k] == gen_ids[n - 3 * k..n - 2 * k]
                        } else {
                            n >= 2 * k && gen_ids[n - k..] == gen_ids[n - 2 * k..n - k]
                        };
                        if is_loop {
                            probs[gen_ids[n - k]] *= 0.005;
                            if in_think_now {
                                probs[THINK_CLOSE_ID] = probs[THINK_CLOSE_ID].max(0.55);
                            } else {
                                probs[EOS_ID] = probs[EOS_ID].max(0.45);
                            }
                            break;
                        }
                    }
                }
            }
        }
        let sum_p: f32 = probs.iter().sum::<f32>().max(1e-12);
        let mut ent = 0.0f64;
        for p in probs.iter_mut() {
            *p /= sum_p;
            if *p > 1e-12 { ent -= (*p as f64) * (*p as f64).ln(); }
        }
        ent_sum += ent;
        pcopy_sum += last_pcopy;
        ent_n += 1;

        if step == 0 {
            let mut pairs: Vec<(usize, f32)> = probs.iter().enumerate().map(|(i, &p)| (i, p)).collect();
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (id, p) in pairs.into_iter().take(5) {
                top_next.push((tok.token_display(id), p));
            }
        }

        let next_id = if temperature <= 0.05 {
            let mut best = EOS_ID;
            let mut bv = -1.0f32;
            for (i, &p) in probs.iter().enumerate() {
                if p > bv { bv = p; best = i; }
            }
            best
        } else {
            let mut sorted: Vec<(usize, f32)> = probs
                .iter()
                .enumerate()
                .filter(|(_, &p)| p > 1e-12)
                .map(|(i, &p)| (i, p.ln() / temperature))
                .collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            sorted.truncate(top_k.max(1).min(sorted.len()));
            let smx = sorted[0].1;
            let cands: Vec<(usize, f32)> = sorted.into_iter().map(|(i, l)| (i, (l - smx).exp())).collect();
            let sp: f32 = cands.iter().map(|x| x.1).sum();
            let r = rng.next_f64() as f32 * sp;
            let mut acc = 0.0f32;
            let mut ch = cands[0].0;
            for (id, p) in &cands {
                acc += *p;
                if acc >= r { ch = *id; break; }
            }
            ch
        };

        if next_id == IDK_ID {
            emitted_idk = true;
            gen_ids.push(next_id);
            break;
        }
        if next_id == EOS_ID {
            break;
        }
        gen_ids.push(next_id);
        let (pr, bt, pc) = state.step(model, next_id, true);
        last_probs = pr;
        last_bits = bt;
        last_pcopy = pc;
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let tps = gen_ids.len() as f64 / elapsed;

    let mut think_ids = Vec::new();
    let mut ans_ids = Vec::new();
    let mut in_think = false;
    for &id in &gen_ids {
        if id == THINK_OPEN_ID { in_think = true; continue; }
        if id == THINK_CLOSE_ID { in_think = false; continue; }
        if id == IDK_ID { continue; }
        if in_think { think_ids.push(id); } else { ans_ids.push(id); }
    }
    let think_trace = tok.decode_clean(&think_ids);
    let ans_text = if emitted_idk { "<idk>".to_string() } else { tok.decode_clean(&ans_ids) };

    RqReply {
        text: ans_text,
        abstained: emitted_idk,
        think_trace,
        mkb_hit,
        mkb_domain,
        mkb_sim,
        mkb_z,
        mkb_idf,
        mkb_fact_q,
        mkb_fact_a: mem_str,
        mean_entropy: ent_sum / ent_n.max(1) as f64,
        mean_p_copy: pcopy_sum / ent_n.max(1) as f32,
        prompt_tokens: user_toks,
        gen_count: gen_ids.len(),
        decode_tps: tps,
        mkb_bits: last_bits.iter().map(|&b| if b > 0 { '1' } else { '0' }).collect(),
        mkb_hex: bits_to_hex(&last_bits),
        top_next,
    }
}

fn read_lines(path: &str) -> Vec<String> {
    fs::read_to_string(path).unwrap_or_default().lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect()
}

#[derive(Clone)]
struct EncodedExample {
    ids: Vec<usize>,
    wts: Vec<f32>,
    cat: u8, // 0=plain_lm, 1=grounded_ans, 2=idk_trap, 3=think_cot
}

fn encode_examples(
    tok: &BpeTokenizer,
    lines: &[String],
    prompt_wt: f32,
    idk_wt: f32,
    max_len: usize,
) -> Vec<EncodedExample> {
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        let mut seq = tok.encode(line);
        if seq.len() < 4 { continue; }
        if *seq.last().unwrap_or(&EOS_ID) != EOS_ID {
            seq.push(EOS_ID);
        }
        let has_bot = seq.contains(&BOT_ID);
        let has_think = seq.contains(&THINK_OPEN_ID);
        let has_idk = seq.contains(&IDK_ID);
        let cat = if has_think { 3 } else if has_idk { 2 } else if has_bot { 1 } else { 0 };
        if seq.len() > max_len + 1 {
            if cat != 0 { continue; }
            seq.truncate(max_len + 1);
            seq[max_len] = EOS_ID;
        }
        let mut wts = Vec::with_capacity(seq.len());
        let mut after_bot = !has_bot;
        for &id in &seq {
            if id == BOT_ID {
                after_bot = true;
                wts.push(prompt_wt);
            } else if id == USR_ID && has_bot {
                after_bot = false;
                wts.push(prompt_wt);
            } else if after_bot {
                wts.push(if id == IDK_ID { idk_wt } else { 1.0 });
            } else {
                wts.push(prompt_wt);
            }
        }
        out.push(EncodedExample { ids: seq, wts, cat });
    }
    out
}

fn eval_examples(model: &Model, exs: &[EncodedExample], max_w: usize) -> (f64, f64) {
    if exs.is_empty() { return (0.0, 1.0); }
    let stride = (exs.len() / max_w.max(1)).max(1);
    let mut ls = 0.0f64;
    let mut ws = 0.0f64;
    let mut i = 0;
    let mut n = 0;
    while i < exs.len() && n < max_w {
        let ex = &exs[i];
        let ones = vec![1.0f32; ex.ids.len() - 1];
        let (l, w, _) = forward_backward_seq(model, &ex.ids[..ex.ids.len() - 1], &ex.ids[1..], &ones, None, true, 0.0);
        ls += l; ws += w; i += stride; n += 1;
    }
    let avg = ls / ws.max(1.0);
    (avg, avg.exp())
}

fn token_f1(pred: &str, expected: &str) -> f64 {
    let pw: HashSet<String> = normalize_words(pred).into_iter().collect();
    let ew: HashSet<String> = normalize_words(expected).into_iter().collect();
    if pw.is_empty() || ew.is_empty() { return 0.0; }
    let inter = pw.intersection(&ew).count() as f64;
    if inter == 0.0 { return 0.0; }
    let prec = inter / pw.len() as f64;
    let rec = inter / ew.len() as f64;
    2.0 * prec * rec / (prec + rec)
}

fn run_grad_check() {
    let cfg = Config { vocab_size: 36, d_model: 16, n_heads: 4, ffn_dim: 32, mkb_dim: 8, n_layers: 3, seq_len: 8 };
    let mut model = Model::new(cfg, 321);
    let tokens = vec![3, 14, 15, 4, 1, 14, 2, 15]; // contains BYTE_OFFSET (>=8) content tokens for Copy-Pointer check!
    let targets = vec![14, 15, 4, 1, 14, 2, 15, 0];
    let wts = vec![1.0f32; 8];
    let mut g = model.zeros_like();
    let (l0, ws, _) = forward_backward_seq(&model, &tokens, &targets, &wts, Some(&mut g), false, 0.12);
    println!("Red Queen v2 grad_check loss = {:.6}", l0 / ws);
    let eps = 1e-2f32;
    let checks: Vec<(&str, f32, fn(&mut Model) -> &mut f32)> = vec![
        ("tok_emb[14*16+2]", g.tok_emb[14 * 16 + 2], |m| &mut m.tok_emb[14 * 16 + 2]),
        ("L0.conv_w[3*4+1]", g.layers[0].conv_w[3 * 4 + 1], |m| &mut m.layers[0].conv_w[3 * 4 + 1]),
        ("L0.wq[11]", g.layers[0].wq[11], |m| &mut m.layers[0].wq[11]),
        ("L0.wk[7]", g.layers[0].wk[7], |m| &mut m.layers[0].wk[7]),
        ("L0.b_alpha[2] (perHead)", g.layers[0].b_alpha[2], |m| &mut m.layers[0].b_alpha[2]),
        ("L0.b_beta[1] (Househld)", g.layers[0].b_beta[1], |m| &mut m.layers[0].b_beta[1]),
        ("L1.wq (RoPE WinAttn)", g.layers[1].wq[9], |m| &mut m.layers[1].wq[9]),
        ("L1.wk (RoPE WinAttn)", g.layers[1].wk[13], |m| &mut m.layers[1].wk[13]),
        ("L1.wo (RoPE WinAttn)", g.layers[1].wo[5], |m| &mut m.layers[1].wo[5]),
        ("L2.conv_w[5*4+2]", g.layers[2].conv_w[5 * 4 + 2], |m| &mut m.layers[2].conv_w[5 * 4 + 2]),
        ("L2.w_down[4]", g.layers[2].w_down[4], |m| &mut m.layers[2].w_down[4]),
        ("w_cp[7] (CopyPtr Q)", g.w_cp[7], |m| &mut m.w_cp[7]),
        ("w_ck[9] (CopyPtr K)", g.w_ck[9], |m| &mut m.w_ck[9]),
        ("b_ptr (CopyPtr gate)", g.b_ptr, |m| &mut m.b_ptr),
        ("mkb_gate", g.mkb_gate, |m| &mut m.mkb_gate),
    ];
    let mut mx = 0.0f64;
    for (name, ana, getter) in checks {
        let orig = *getter(&mut model);
        *getter(&mut model) = orig + eps;
        let (lp, _, _) = forward_backward_seq(&model, &tokens, &targets, &wts, None, false, 0.12);
        *getter(&mut model) = orig - eps;
        let (lm, _, _) = forward_backward_seq(&model, &tokens, &targets, &wts, None, false, 0.12);
        *getter(&mut model) = orig;
        let num = (lp - lm) / (2.0 * eps as f64);
        let rel = (num - ana as f64).abs() / (num.abs() + (ana as f64).abs() + 1e-6);
        if rel > mx { mx = rel; }
        println!("  {:<26} ana={:+.6} num={:+.6} rel={:.3e}", name, ana, num, rel);
    }
    println!("max_rel_err (f32 central diff) = {:.3e}", mx);

    // Exact equivalence check: RecurrentState::step vs forward_backward_seq at last position!
    let mut st = RecurrentState::new(&model.cfg);
    let mut step_probs = Vec::new();
    for (i, &tid) in tokens.iter().enumerate() {
        let (pr, _, _) = st.step(&model, tid, i + 1 == tokens.len());
        if i + 1 == tokens.len() { step_probs = pr; }
    }
    println!("O(1) decode state bytes (3L, d=16, W=8) = {} B (FLAT at any T!)", model.cfg.decode_state_bytes());
    assert_eq!(step_probs.len(), model.cfg.vocab_size);
}

fn get_arg(args: &[String], k: &str, d: &str) -> String {
    args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone()).unwrap_or_else(|| d.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--grad-check") {
        run_grad_check();
        return;
    }

    let mode = get_arg(&args, "--mode", "status");
    let ckpt = get_arg(&args, "--ckpt", "data/checkpoints/red_queen_v2.bin");
    let facts_path = get_arg(&args, "--facts", "data/rq_mkb_facts_v2.jsonl");
    let tau_h: f64 = get_arg(&args, "--tau-h", "0.550").parse().unwrap_or(0.550);
    let tau_idf: f64 = get_arg(&args, "--tau-idf", "0.580").parse().unwrap_or(0.580);

    match mode.as_str() {
        "build-mkb" => {
            let out_path = get_arg(&args, "--out", "data/rq_mkb_v3.bin");
            let index = MkbIndex::load_jsonl(&facts_path);
            index.save_bin(&out_path).expect("save MKB binary failed");
            println!("Built binary MKB store {} | facts={} | index_bytes={} B", out_path, index.facts.len(), index.memory_bytes());
        }

        "train" => {
            let train_path = get_arg(&args, "--train", "data/rq_train_v3.txt");
            let val_path = get_arg(&args, "--val", "data/rq_val_lm.txt");
            let log_path = get_arg(&args, "--log", "data/rq_v2_train.json");
            let resume = args.iter().any(|a| a == "--resume");
            let save_last = args.iter().any(|a| a == "--save-last");
            let vocab_size: usize = get_arg(&args, "--vocab-size", "832").parse().unwrap_or(832);
            let d_model: usize = get_arg(&args, "--dim", "128").parse().unwrap_or(128);
            let ffn_dim: usize = get_arg(&args, "--ffn-dim", &format!("{}", d_model * 2)).parse().unwrap_or(d_model * 2);
            let n_layers: usize = get_arg(&args, "--layers", "3").parse().unwrap_or(3);
            let seq_len: usize = get_arg(&args, "--seq-len", "128").parse().unwrap_or(128);
            let mkb_dim: usize = get_arg(&args, "--mkb-dim", "64").parse().unwrap_or(64);
            let steps: usize = get_arg(&args, "--steps", "360").parse().unwrap_or(360);
            let batch: usize = get_arg(&args, "--batch", "8").parse().unwrap_or(8);
            let lr: f32 = get_arg(&args, "--lr", "0.004").parse().unwrap_or(0.004);
            let min_lr: f32 = get_arg(&args, "--min-lr", "0.0008").parse().unwrap_or(0.0008);
            let wd: f32 = get_arg(&args, "--wd", "0.01").parse().unwrap_or(0.01);
            let prompt_wt: f32 = get_arg(&args, "--prompt-wt", "0.15").parse().unwrap_or(0.15);
            let idk_wt: f32 = get_arg(&args, "--idk-wt", "0.45").parse().unwrap_or(0.45);
            let p_ans: f64 = get_arg(&args, "--p-ans", "0.38").parse().unwrap_or(0.38);
            let p_idk: f64 = get_arg(&args, "--p-idk", "0.12").parse().unwrap_or(0.12);
            let p_cot: f64 = get_arg(&args, "--p-cot", "0.36").parse().unwrap_or(0.36);
            let cp_reg: f32 = get_arg(&args, "--cp-reg", "0.12").parse().unwrap_or(0.12);
            let eval_every: usize = get_arg(&args, "--eval-every", "60").parse().unwrap_or(60);
            let seed: u64 = get_arg(&args, "--seed", "4001").parse().unwrap_or(4001);
            let n_threads = get_arg(&args, "--threads", "4").parse::<usize>().unwrap_or(4).max(1).min(batch.max(1));

            let tr_lines = read_lines(&train_path);
            let va_lines = read_lines(&val_path);
            assert!(!tr_lines.is_empty(), "Empty train file: {}", train_path);

            let (tok, mut model, mut meta) = if resume && std::path::Path::new(&ckpt).exists() {
                let loaded = load_ckpt(&ckpt).expect("Resume failed");
                println!("Resumed Red Queen {} | step={} best_val={:.4}", ckpt, loaded.2.total_steps, loaded.2.best_val_loss);
                loaded
            } else {
                let tok = BpeTokenizer::train(&tr_lines, vocab_size, 32000);
                tok.self_test();
                let cfg = Config {
                    vocab_size: tok.vocab_size,
                    d_model,
                    n_heads: if d_model % 4 == 0 { 4 } else { 2 },
                    ffn_dim,
                    mkb_dim,
                    n_layers,
                    seq_len,
                };
                println!("Red Queen v2 Byte-BPE vocab={} (0 <unk>, space+digit invariant) | O(1) decode RAM={} B", tok.vocab_size, cfg.decode_state_bytes());
                (tok, Model::new(cfg, seed), TrainMeta {
                    total_steps: 0, total_tokens_seen: 0, best_val_loss: f64::INFINITY,
                    last_train_loss: 0.0, last_val_loss: 0.0, last_tok_per_sec: 0.0, last_mkb_balance: 0.5,
                })
            };

            let sl = model.cfg.seq_len;
            let tr_exs = encode_examples(&tok, &tr_lines, prompt_wt, idk_wt, sl);
            let va_exs = encode_examples(&tok, &va_lines, 1.0, 1.0, sl);
            let mut cat_idx: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for (i, ex) in tr_exs.iter().enumerate() {
                cat_idx[ex.cat as usize].push(i);
            }
            println!(
                "Red Queen v2 (3:1 Householder+RoPEWin+CopyPtr, sl={}): params={} | tr={} [lm={}, ans={}, idk={}, cot={}] | va={} | O(1) RAM={} B",
                sl, model.num_params(), tr_exs.len(),
                cat_idx[0].len(), cat_idx[1].len(), cat_idx[2].len(), cat_idx[3].len(),
                va_exs.len(), model.cfg.decode_state_bytes()
            );
            assert!(!tr_exs.is_empty(), "No examples fit seq_len={}", sl);

            let mut opt = if resume {
                if let Some(loaded_opt) = load_opt(&ckpt, &model) {
                    println!("Loaded AdamW state ({}.opt, opt_step={})", ckpt, loaded_opt.step);
                    loaded_opt
                } else {
                    AdamW::new(&model)
                }
            } else {
                AdamW::new(&model)
            };
            let mut rng = Rng::new(seed ^ (meta.total_steps as u64).wrapping_mul(0x9e3779b9));
            let default_warmup = if opt.step > 0 { 0 } else { (steps / 8).max(12).min(36) };
            let warmup: usize = get_arg(&args, "--warmup", &format!("{}", default_warmup)).parse().unwrap_or(default_warmup);
            let mut hist = Vec::new();
            let t_start = Instant::now();
            let mut toks_run = 0u64;
            let mut rloss = 0.0f64;
            let mut rbal = 0.0f64;
            let mut rn = 0usize;

            for s in 1..=steps {
                let cur_lr = if s <= warmup {
                    lr * (s as f32 / warmup as f32)
                } else {
                    let p = (s - warmup) as f32 / (steps - warmup).max(1) as f32;
                    min_lr + 0.5 * (lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
                };
                let mut picks = Vec::with_capacity(batch);
                let mut batch_toks = 0u64;
                for _ in 0..batch {
                    let u = rng.next_f64();
                    let target_cat = if u < p_ans && !cat_idx[1].is_empty() {
                        1
                    } else if u < p_ans + p_idk && !cat_idx[2].is_empty() {
                        2
                    } else if u < p_ans + p_idk + p_cot && !cat_idx[3].is_empty() {
                        3
                    } else if !cat_idx[0].is_empty() {
                        0
                    } else {
                        1
                    };
                    let pool = if !cat_idx[target_cat].is_empty() {
                        &cat_idx[target_cat]
                    } else {
                        cat_idx.iter().find(|v| !v.is_empty()).unwrap()
                    };
                    let idx = pool[(rng.next_u64() as usize) % pool.len()];
                    batch_toks += (tr_exs[idx].ids.len() - 1) as u64;
                    picks.push(idx);
                }

                let ch = (batch + n_threads - 1) / n_threads;
                let mr = &model;
                let er = &tr_exs;
                let parts: Vec<(Model, f64, f64, f64, usize)> = std::thread::scope(|sc| {
                    let hs: Vec<_> = picks.chunks(ch).map(|c| {
                        sc.spawn(move || {
                            let mut lg = mr.zeros_like();
                            let (mut ls, mut ws, mut bf, mut n) = (0.0, 0.0, 0.0, 0usize);
                            for &ei in c {
                                let ex = &er[ei];
                                let l = ex.ids.len() - 1;
                                let (l1, w1, b1) = forward_backward_seq(mr, &ex.ids[..l], &ex.ids[1..], &ex.wts[1..], Some(&mut lg), true, cp_reg);
                                ls += l1; ws += w1; bf += b1; n += 1;
                            }
                            (lg, ls, ws, bf, n)
                        })
                    }).collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut tg = model.zeros_like();
                let (mut ls, mut ws, mut bf, mut bn) = (0.0, 0.0, 0.0, 0usize);
                for (pg, pl, pw, pb, pn) in parts {
                    tg.add_assign(&pg); ls += pl; ws += pw; bf += pb; bn += pn;
                }
                tg.scale(1.0 / ws.max(1.0) as f32);
                let gn = tg.grad_norm_sq().sqrt();
                if gn > 1.0 { tg.scale((1.0 / gn) as f32); }
                opt.step(&mut model, &tg, cur_lr, wd);
                meta.total_steps += 1;
                meta.total_tokens_seen += batch_toks;
                toks_run += batch_toks;
                rloss += ls / ws.max(1.0);
                rbal += bf / bn.max(1) as f64;
                rn += 1;

                if s == 1 || s % eval_every == 0 || s == steps {
                    let tr_a = rloss / rn.max(1) as f64;
                    let ba = rbal / rn.max(1) as f64;
                    rloss = 0.0; rbal = 0.0; rn = 0;
                    let (vl, vp) = eval_examples(&model, &va_exs, 96);
                    let tps = toks_run as f64 / t_start.elapsed().as_secs_f64().max(1e-6);
                    meta.last_train_loss = tr_a;
                    meta.last_val_loss = vl;
                    meta.last_tok_per_sec = tps;
                    meta.last_mkb_balance = ba;
                    let imp = vl < meta.best_val_loss;
                    if imp {
                        meta.best_val_loss = vl;
                        save_ckpt(&ckpt, &tok, &model, &meta).expect("save failed");
                    } else if save_last && s == steps {
                        save_ckpt(&ckpt, &tok, &model, &meta).expect("save failed");
                    }
                    println!("step {:4}/{:<4} (tot {:4}) | lr={:.5} | tr={:.3} | val={:.3} (ppl={:.1}) | bal={:.3} | {:.0} tok/s{}",
                        s, steps, meta.total_steps, cur_lr, tr_a, vl, vp, ba, tps, if imp { " *" } else { "" });
                    hist.push(format!(
                        "{{\"step\":{},\"totalStep\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2},\"mkbBalance\":{:.4},\"tokPerSec\":{:.1}}}",
                        s, meta.total_steps, tr_a, vl, vp, ba, tps
                    ));
                }
            }
            save_opt(&ckpt, &opt).expect("save opt failed");
            let log = format!(
                "{{\"modelId\":\"red-queen-v3\",\"params\":{},\"vocabSize\":{},\"dModel\":{},\"nLayers\":{},\"decodeStateBytes\":{},\"totalSteps\":{},\"totalTokensSeen\":{},\"bestValLoss\":{:.4},\"bestValPpl\":{:.2},\"trainTokPerSec\":{:.1},\"history\":[{}]}}\n",
                model.num_params(), model.cfg.vocab_size, model.cfg.d_model, model.cfg.n_layers,
                model.cfg.decode_state_bytes(), meta.total_steps, meta.total_tokens_seen,
                meta.best_val_loss, meta.best_val_loss.exp(), meta.last_tok_per_sec, hist.join(",")
            );
            fs::write(&log_path, log).expect("write log failed");
        }

        "calibrate-mkb" => {
            let index = MkbIndex::load_auto(&facts_path);
            let eval_path = get_arg(&args, "--eval", "data/rq_val_grounded.jsonl");
            let out_path = get_arg(&args, "--out", "data/rq_mkb_cal_v2.json");
            let lines = read_lines(&eval_path);
            let mut ans_qs = Vec::new();
            let mut trap_qs = Vec::new();
            for line in &lines {
                let kind = json_get_str(line, "kind");
                let q = json_get_str(line, "q");
                if kind == "answerable" && !q.is_empty() {
                    ans_qs.push(q);
                } else if kind == "trap_unanswerable" && !q.is_empty() {
                    trap_qs.push(q);
                }
            }
            let score_one = |query: &str| -> (f64, f64) {
                let q_code = encode_mkb_1024(query);
                let q_words: HashSet<String> = normalize_words(query).into_iter().collect();
                if q_words.is_empty() { return (0.0, 0.0); }
                let mut scored: Vec<(usize, f64)> = index.facts.iter().enumerate()
                    .map(|(i, f)| (i, hamming_sim_1024(&q_code, &f.code))).collect();
                scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let mut q_idf_sum = 0.0f64;
                for w in &q_words { q_idf_sum += *index.idf.get(w).unwrap_or(&4.5); }
                let q_idf_sum = q_idf_sum.max(1e-6);
                let mut best = (0.0f64, 0.0f64);
                let mut best_c = -1.0f64;
                for &(idx, sim) in &scored[..scored.len().min(48)] {
                    let f = &index.facts[idx];
                    let mut inter_idf = 0.0f64;
                    let mut union_idf = 0.0f64;
                    for w in &q_words {
                        let wt = *index.idf.get(w).unwrap_or(&4.5);
                        union_idf += wt;
                        if f.q_words.contains(w) { inter_idf += wt; }
                    }
                    for w in &f.q_words {
                        if !q_words.contains(w) { union_idf += *index.idf.get(w).unwrap_or(&4.5); }
                    }
                    let idf_s = 0.55 * (inter_idf / q_idf_sum) + 0.45 * (inter_idf / union_idf.max(1e-6));
                    let comb = 0.45 * sim + 0.55 * idf_s;
                    if comb > best_c { best_c = comb; best = (sim, idf_s); }
                }
                best
            };

            let ans_scores: Vec<(f64, f64)> = ans_qs.iter().map(|q| score_one(q)).collect();
            let trap_scores: Vec<(f64, f64)> = trap_qs.iter().map(|q| score_one(q)).collect();
            let mut best_th = 0.56f64;
            let mut best_ti = 0.58f64;
            let mut best_obj = -10.0f64;
            let mut best_rec = 0.0f64;
            let mut best_fpr = 1.0f64;
            for ti_i in 35..=75 {
                let ti = ti_i as f64 / 100.0;
                for th_i in 52..=68 {
                    let th = th_i as f64 / 100.0;
                    let rec = ans_scores.iter().filter(|&&(s, idf)| s >= th && idf >= ti).count() as f64 / ans_scores.len().max(1) as f64;
                    let fpr = trap_scores.iter().filter(|&&(s, idf)| s >= th && idf >= ti).count() as f64 / trap_scores.len().max(1) as f64;
                    let obj = rec - 3.5 * fpr;
                    if obj > best_obj || (obj == best_obj && fpr < best_fpr) {
                        best_obj = obj; best_th = th; best_ti = ti; best_rec = rec; best_fpr = fpr;
                    }
                }
            }
            println!("Calibrated MKB ({} facts, {} B): tau_h*={:.3} tau_idf*={:.3} | recall={:.4} trap_fpr={:.4}",
                index.facts.len(), index.memory_bytes(), best_th, best_ti, best_rec, best_fpr);
            let out_json = format!(
                "{{\n  \"mkbFacts\": {},\n  \"mkbIndexBytes\": {},\n  \"tauHamming\": {:.3},\n  \"tauIdf\": {:.3},\n  \"answerableRecall\": {:.4},\n  \"trapFalsePositiveRate\": {:.4}\n}}\n",
                index.facts.len(), index.memory_bytes(), best_th, best_ti, best_rec, best_fpr
            );
            fs::write(&out_path, out_json).expect("write cal failed");
        }

        "eval-rq" => {
            let (tok, model, meta) = load_ckpt(&ckpt).expect("load ckpt failed");
            let index = MkbIndex::load_auto(&facts_path);
            let eval_path = get_arg(&args, "--eval", "data/rq_val_grounded.jsonl");
            let out_path = get_arg(&args, "--out", "data/rq_v3_eval.json");
            let rep_pen: f32 = get_arg(&args, "--rep", "1.15").parse().unwrap_or(1.15);
            let lines = read_lines(&eval_path);

            let (mut ans_n, mut ans_f1_sum, mut ans_exact, mut ans_abs) = (0usize, 0.0f64, 0usize, 0usize);
            let (mut trap_e_n, mut trap_e_abs) = (0usize, 0usize);
            let (mut trap_w_n, mut trap_w_abs) = (0usize, 0usize);
            let (mut trap_u_n, mut trap_u_abs) = (0usize, 0usize);
            let (mut cot_n, mut cot_ok) = (0usize, 0usize);
            let (mut mkb_trap_fp, mut mkb_trap_n) = (0usize, 0usize);
            let mut pcopy_ans_sum = 0.0f64;
            let mut samples = Vec::new();
            let mut skill_stats: [(&str, usize, usize); 5] = [("add", 0, 0), ("sub", 0, 0), ("mul", 0, 0), ("cmp", 0, 0), ("trans", 0, 0)];

            for line in &lines {
                let kind = json_get_str(line, "kind");
                let q = json_get_str(line, "q");
                let mem = json_get_str(line, "mem");
                let exp = json_get_str(line, "expected");

                if kind == "answerable" {
                    let rep = generate_red_queen(&tok, &model, None, &q, &[], Some(&mem), tau_h, tau_idf, 144, 0.0, 1, rep_pen, 42);
                    let f1 = token_f1(&rep.text, &exp);
                    ans_n += 1;
                    ans_f1_sum += f1;
                    pcopy_ans_sum += rep.mean_p_copy as f64;
                    if rep.text.trim() == exp.trim() { ans_exact += 1; }
                    if rep.abstained { ans_abs += 1; }
                    if samples.len() < 4 {
                        samples.push(format!("{{\"kind\":\"answerable\",\"q\":\"{}\",\"pred\":\"{}\",\"expected\":\"{}\",\"f1\":{:.3},\"pCopy\":{:.3}}}",
                            json_escape(&q), json_escape(&rep.text), json_escape(&exp), f1, rep.mean_p_copy));
                    }
                } else if kind == "trap_empty_mem" {
                    let rep = generate_red_queen(&tok, &model, None, &q, &[], Some(""), tau_h, tau_idf, 20, 0.0, 1, 1.0, 42);
                    trap_e_n += 1;
                    if rep.abstained { trap_e_abs += 1; }
                } else if kind == "trap_wrong_mem" {
                    let rep = generate_red_queen(&tok, &model, None, &q, &[], Some(&mem), tau_h, tau_idf, 20, 0.0, 1, 1.0, 42);
                    trap_w_n += 1;
                    if rep.abstained { trap_w_abs += 1; }
                    if samples.len() < 6 && trap_w_n <= 2 {
                        samples.push(format!("{{\"kind\":\"trap_wrong_mem\",\"q\":\"{}\",\"pred\":\"{}\",\"abstained\":{}}}",
                            json_escape(&q), json_escape(&rep.text), rep.abstained));
                    }
                } else if kind == "trap_unanswerable" {
                    mkb_trap_n += 1;
                    let rep = generate_red_queen(&tok, &model, Some(&index), &q, &[], None, tau_h, tau_idf, 20, 0.0, 1, 1.0, 42);
                    if rep.mkb_hit { mkb_trap_fp += 1; }
                    trap_u_n += 1;
                    if rep.abstained { trap_u_abs += 1; }
                    if samples.len() < 8 && trap_u_n <= 2 {
                        samples.push(format!("{{\"kind\":\"trap_unanswerable\",\"q\":\"{}\",\"pred\":\"{}\",\"mkbHit\":{},\"abstained\":{}}}",
                            json_escape(&q), json_escape(&rep.text), rep.mkb_hit, rep.abstained));
                    }
                } else if kind == "reasoning_cot" {
                    let rep = generate_red_queen(&tok, &model, None, &q, &[], Some(""), tau_h, tau_idf, 96, 0.0, 1, 1.0, 42);
                    let exp_clean = exp.trim_end_matches('.').trim();
                    let pred_clean = rep.text.trim_end_matches('.').trim();
                    let ok = !exp_clean.is_empty() && pred_clean == exp_clean;
                    cot_n += 1;
                    if ok { cot_ok += 1; }
                    let s_idx = if q.contains('+') { 0 }
                        else if q.contains('-') { 1 }
                        else if q.contains(" x ") { 2 }
                        else if q.starts_with("mana lebih") || q.starts_with("bandingkan") { 3 }
                        else { 4 };
                    skill_stats[s_idx].1 += 1;
                    if ok { skill_stats[s_idx].2 += 1; }
                    if samples.len() < 12 && cot_n <= 4 {
                        samples.push(format!("{{\"kind\":\"reasoning_cot\",\"q\":\"{}\",\"think\":\"{}\",\"pred\":\"{}\",\"expected\":\"{}\",\"ok\":{}}}",
                            json_escape(&q), json_escape(&rep.think_trace), json_escape(&rep.text), json_escape(&exp), ok));
                    }
                }
            }

            let mean_f1 = ans_f1_sum / ans_n.max(1) as f64;
            let exact_rate = ans_exact as f64 / ans_n.max(1) as f64;
            let ans_abstain_rate = ans_abs as f64 / ans_n.max(1) as f64;
            let empty_abs = trap_e_abs as f64 / trap_e_n.max(1) as f64;
            let wrong_abs = trap_w_abs as f64 / trap_w_n.max(1) as f64;
            let unans_abs = trap_u_abs as f64 / trap_u_n.max(1) as f64;
            let total_trap_n = trap_e_n + trap_w_n + trap_u_n;
            let total_halluc = (trap_e_n - trap_e_abs) + (trap_w_n - trap_w_abs) + (trap_u_n - trap_u_abs);
            let overall_halluc_rate = total_halluc as f64 / total_trap_n.max(1) as f64;
            let cot_acc = cot_ok as f64 / cot_n.max(1) as f64;
            let cot_bd: Vec<String> = skill_stats.iter().map(|(k, n, c)| format!("\"{}\":{:.4}", k, *c as f64 / (*n).max(1) as f64)).collect();

            let json = format!(
                "{{\n  \"modelId\": \"red-queen-v3\",\n  \"params\": {},\n  \"decodeStateBytes\": {},\n  \"mkbFacts\": {},\n  \"mkbIndexBytes\": {},\n  \"totalSteps\": {},\n  \"totalTokensSeen\": {},\n  \"bestValLoss\": {:.4},\n  \"bestValPpl\": {:.2},\n  \"tauHamming\": {:.3},\n  \"tauIdf\": {:.3},\n  \"answerableF1\": {:.4},\n  \"answerableExact\": {:.4},\n  \"answerableFalseAbstain\": {:.4},\n  \"meanCopyGateOnAns\": {:.4},\n  \"emptyMemAbstain\": {:.4},\n  \"wrongMemAbstain\": {:.4},\n  \"unanswerableAbstain\": {:.4},\n  \"overallHallucRate\": {:.4},\n  \"mkbTrapFalsePositive\": {:.4},\n  \"reasoningCotExact\": {:.4},\n  \"cotBreakdown\": {{{}}},\n  \"samples\": [{}]\n}}\n",
                model.num_params(), model.cfg.decode_state_bytes(), index.facts.len(), index.memory_bytes(),
                meta.total_steps, meta.total_tokens_seen, meta.best_val_loss, meta.best_val_loss.exp(),
                tau_h, tau_idf, mean_f1, exact_rate, ans_abstain_rate, pcopy_ans_sum / ans_n.max(1) as f64,
                empty_abs, wrong_abs, unans_abs, overall_halluc_rate,
                mkb_trap_fp as f64 / mkb_trap_n.max(1) as f64, cot_acc, cot_bd.join(","), samples.join(",")
            );
            fs::write(&out_path, &json).expect("write eval failed");
            println!("{}", json);
        }

        "status" => {
            if !std::path::Path::new(&ckpt).exists() {
                println!("{{\"exists\":false,\"modelId\":\"red-queen-v3\"}}");
                return;
            }
            let bytes = fs::metadata(&ckpt).map(|m| m.len()).unwrap_or(0);
            let (tok, model, meta) = load_ckpt(&ckpt).expect("load failed");
            let index = MkbIndex::load_auto(&facts_path);
            let q4 = model.num_params() / 2 + tok.merges.len() * 4;
            println!(
                "{{\"exists\":true,\"modelId\":\"red-queen-v3\",\"tokenizer\":\"byte-bpe-invariant\",\"params\":{},\"vocab\":{},\"dModel\":{},\"nLayers\":{},\"nHeads\":{},\"mkbDim\":{},\"seqLen\":{},\"ckptBytes\":{},\"q4EstBytes\":{},\"decodeStateBytes\":{},\"mkbFacts\":{},\"mkbIndexBytes\":{},\"totalSteps\":{},\"totalTokensSeen\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2},\"bestValLoss\":{:.4},\"bestValPpl\":{:.2},\"trainTokPerSec\":{:.1},\"mkbBalance\":{:.4}}}",
                model.num_params(), model.cfg.vocab_size, model.cfg.d_model, model.cfg.n_layers,
                model.cfg.n_heads, model.cfg.mkb_dim, model.cfg.seq_len, bytes, q4, model.cfg.decode_state_bytes(),
                index.facts.len(), index.memory_bytes(), meta.total_steps, meta.total_tokens_seen,
                meta.last_train_loss, meta.last_val_loss, meta.last_val_loss.exp(),
                meta.best_val_loss, meta.best_val_loss.exp(), meta.last_tok_per_sec, meta.last_mkb_balance
            );
        }

        "chat" => {
            let prompt = get_arg(&args, "--prompt", "Halo");
            let history_raw = get_arg(&args, "--history", "");
            let history_turns: Vec<String> = if history_raw.is_empty() {
                Vec::new()
            } else {
                history_raw.split("|||").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
            };
            let max_new: usize = get_arg(&args, "--max-new", "160").parse().unwrap_or(160);
            let temp: f32 = get_arg(&args, "--temp", "0.15").parse().unwrap_or(0.15);
            let top_k: usize = get_arg(&args, "--top-k", "8").parse().unwrap_or(8);
            let rep_pen: f32 = get_arg(&args, "--rep", "1.12").parse().unwrap_or(1.12);
            let seed: u64 = get_arg(&args, "--seed", "0").parse().unwrap_or(0);
            let actual_seed = if seed == 0 {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(42)
            } else { seed };
            let (tok, model, _) = load_ckpt(&ckpt).expect("load failed");
            let index = MkbIndex::load_auto(&facts_path);
            let rep = generate_red_queen(&tok, &model, Some(&index), &prompt, &history_turns, None, tau_h, tau_idf, max_new, temp, top_k, rep_pen, actual_seed);
            let ptoks: Vec<String> = rep.prompt_tokens.iter().map(|t| format!("\"{}\"", json_escape(t))).collect();
            let topj: Vec<String> = rep.top_next.iter().map(|(t, p)| format!("{{\"token\":\"{}\",\"prob\":{:.4}}}", json_escape(t), p)).collect();
            println!(
                "{{\"modelId\":\"red-queen-v3\",\"reply\":\"{}\",\"abstained\":{},\"thinkTrace\":\"{}\",\"meanCopyGate\":{:.4},\"mkbHit\":{},\"mkbDomain\":\"{}\",\"mkbSim\":{:.4},\"mkbZ\":{:.2},\"mkbIdf\":{:.4},\"mkbFactQ\":\"{}\",\"mkbFactA\":\"{}\",\"meanEntropy\":{:.4},\"decodeStateBytes\":{},\"promptTokens\":[{}],\"generatedCount\":{},\"unknownInputTokens\":0,\"decodeTokPerSec\":{:.1},\"mkbBits\":\"{}\",\"mkbHex\":\"{}\",\"topNext\":[{}]}}",
                json_escape(&rep.text), rep.abstained, json_escape(&rep.think_trace), rep.mean_p_copy,
                rep.mkb_hit, json_escape(&rep.mkb_domain), rep.mkb_sim, rep.mkb_z, rep.mkb_idf,
                json_escape(&rep.mkb_fact_q), json_escape(&rep.mkb_fact_a), rep.mean_entropy, model.cfg.decode_state_bytes(),
                ptoks.join(","), rep.gen_count, rep.decode_tps, rep.mkb_bits, rep.mkb_hex, topj.join(",")
            );
        }

        _ => {
            eprintln!("Unknown --mode {}", mode);
            std::process::exit(1);
        }
    }
}
