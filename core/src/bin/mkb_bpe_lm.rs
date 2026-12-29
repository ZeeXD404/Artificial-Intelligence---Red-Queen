//! Scaled Multi-Threaded Byte-Level BPE Hybrid DeltaNet + Causal Attention (RoPE) + MKB LM.
//! Pure Rust from scratch: zero templates, zero regex canned replies, zero external APIs.
//!
//! Architecture (`MKB2` checkpoint format):
//! - Byte-Level BPE tokenizer (0 `<unk>`, lossless UTF-8 roundtrip, atomic `<eos>`, `<usr>`, `<bot>`)
//! - Weight-tied embeddings (`lm_head = tok_emb^T`)
//! - Interleaved layers: Gated DeltaNet (O(1) decode state, normalized-key recurrence)
//!   and Multi-Head Causal Softmax Attention with RoPE (exact relative retrieval)
//! - RMSNorm + SwiGLU FFN on every layer
//! - Differentiable MKB Bipolar STE bottleneck (`{-1, +1}^mkb_dim`, residual gated decode)
//! - Multi-threaded mini-batch gradient accumulation (`std::thread::scope`)
//! - Continuous training via `--resume` + stratified val eval (ID formal / ID slang / EN)

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::time::Instant;

use mkb_lab_core::{json_escape, Rng};

const MAGIC: &[u8; 4] = b"MKB2";
const EOS_ID: usize = 0;
const USR_ID: usize = 1;
const BOT_ID: usize = 2;
const BYTE_OFFSET: usize = 3; // 3..259 = raw bytes 0x00..=0xFF
const BASE_VOCAB: usize = 259;

// ---------------------------------------------------------------------------
// Byte-Level BPE Tokenizer (0 <unk>, lossless UTF-8 roundtrip)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct BpeTokenizer {
    vocab_size: usize,
    /// Each merge `i` combines `(left, right)` -> token ID `BASE_VOCAB + i`.
    merges: Vec<(u16, u16)>,
    /// Fast lookup `(left, right) -> (rank, new_id)`.
    merge_map: HashMap<(u16, u16), (usize, u16)>,
    /// Expanded byte sequence for every token ID (special tokens store literal marker bytes).
    id_to_bytes: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    fn from_merges(merges: Vec<(u16, u16)>) -> Self {
        let mut id_to_bytes: Vec<Vec<u8>> = Vec::with_capacity(BASE_VOCAB + merges.len());
        id_to_bytes.push(b"<eos>".to_vec());
        id_to_bytes.push(b"<usr>".to_vec());
        id_to_bytes.push(b"<bot>".to_vec());
        for b in 0u16..256 {
            id_to_bytes.push(vec![b as u8]);
        }
        let mut merge_map = HashMap::with_capacity(merges.len());
        for (rank, &(l, r)) in merges.iter().enumerate() {
            let new_id = (BASE_VOCAB + rank) as u16;
            merge_map.insert((l, r), (rank, new_id));
            let mut merged = id_to_bytes[l as usize].clone();
            merged.extend_from_slice(&id_to_bytes[r as usize]);
            id_to_bytes.push(merged);
        }
        Self {
            vocab_size: id_to_bytes.len(),
            merges,
            merge_map,
            id_to_bytes,
        }
    }

    /// Pre-split a string into atomic chunks (keeping leading spaces attached) while
    /// preserving `<eos>`, `<usr>`, `<bot>` as special IDs.
    fn split_specials<'a>(text: &'a str) -> Vec<(bool, &'a str)> {
        let mut out = Vec::new();
        let tags = ["<eos>", "<usr>", "<bot>"];
        let mut i = 0;
        let mut start = 0;
        let bytes = text.as_bytes();
        while i < bytes.len() {
            if bytes[i] == b'<' {
                let mut matched = None;
                for &tag in &tags {
                    if text[i..].starts_with(tag) {
                        matched = Some(tag);
                        break;
                    }
                }
                if let Some(tag) = matched {
                    if start < i {
                        out.push((false, &text[start..i]));
                    }
                    out.push((true, tag));
                    i += tag.len();
                    start = i;
                    continue;
                }
            }
            i += 1;
        }
        if start < bytes.len() {
            out.push((false, &text[start..]));
        }
        out
    }

    /// Split normal text into space-prefixed word/punctuation pieces so merges respect word boundaries
    /// yet concatenating pieces reproduces the EXACT original UTF-8 bytes.
    fn pretokenize_bytes(segment: &str) -> Vec<Vec<u8>> {
        let mut pieces = Vec::new();
        let bytes = segment.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut j = i;
            if bytes[j] == b' ' {
                j += 1;
            }
            if j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                    j += 1;
                }
            } else if j < bytes.len() && bytes[j] >= 0x80 {
                // Keep non-ASCII UTF-8 char together with continuation bytes (or run)
                j += 1;
                while j < bytes.len() && bytes[j] >= 0x80 {
                    j += 1;
                }
            } else if j < bytes.len() {
                j += 1;
            }
            if j > i {
                pieces.push(bytes[i..j].to_vec());
            }
            i = j;
        }
        pieces
    }

    fn train(lines: &[String], target_vocab: usize, max_lines: usize) -> Self {
        let num_merges = target_vocab.saturating_sub(BASE_VOCAB);
        // Count unique pre-tokenized pieces for fast BPE induction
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
            for (is_spec, seg) in Self::split_specials(line) {
                if is_spec {
                    continue;
                }
                for piece in Self::pretokenize_bytes(seg) {
                    if piece.len() < 2 {
                        continue;
                    }
                    let syms: Vec<u16> = piece.into_iter().map(|b| (BYTE_OFFSET + b as usize) as u16).collect();
                    *word_counts.entry(syms).or_insert(0) += 1;
                }
            }
        }
        let mut words: Vec<(Vec<u16>, usize)> = word_counts.into_iter().collect();
        // Maintain pair counts incrementally for fast training
        let mut pair_counts: HashMap<(u16, u16), isize> = HashMap::new();
        for (syms, cnt) in &words {
            for w in syms.windows(2) {
                *pair_counts.entry((w[0], w[1])).or_insert(0) += *cnt as isize;
            }
        }

        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(num_merges);
        for m in 0..num_merges {
            // Find highest-frequency pair (deterministic tie-break)
            let mut best_pair = (0u16, 0u16);
            let mut best_cnt = 0isize;
            for (&pair, &cnt) in &pair_counts {
                if cnt > best_cnt || (cnt == best_cnt && cnt > 0 && pair < best_pair) {
                    best_cnt = cnt;
                    best_pair = pair;
                }
            }
            if best_cnt < 2 {
                break;
            }
            let new_id = (BASE_VOCAB + m) as u16;
            merges.push(best_pair);

            let (a, b) = best_pair;
            let mut new_buf = Vec::new();
            for (syms, cnt) in words.iter_mut() {
                if syms.len() < 2 {
                    continue;
                }
                // Quick membership check
                let mut found = false;
                for w in syms.windows(2) {
                    if w[0] == a && w[1] == b {
                        found = true;
                        break;
                    }
                }
                if !found {
                    continue;
                }
                let wcnt = *cnt as isize;
                // Subtract old pairs
                for w in syms.windows(2) {
                    if let Some(v) = pair_counts.get_mut(&(w[0], w[1])) {
                        *v -= wcnt;
                    }
                }
                // Apply merge
                new_buf.clear();
                let mut i = 0;
                while i < syms.len() {
                    if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                        new_buf.push(new_id);
                        i += 2;
                    } else {
                        new_buf.push(syms[i]);
                        i += 1;
                    }
                }
                std::mem::swap(syms, &mut new_buf);
                // Add new pairs
                for w in syms.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += wcnt;
                }
            }
            pair_counts.remove(&best_pair);
        }

        Self::from_merges(merges)
    }

    fn encode_piece(&self, piece: &[u8], out: &mut Vec<usize>) {
        if piece.is_empty() {
            return;
        }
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
            let mut write = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == l && syms[i + 1] == r {
                    syms[write] = best_new;
                    i += 2;
                } else {
                    syms[write] = syms[i];
                    i += 1;
                }
                write += 1;
            }
            syms.truncate(write);
        }
        for s in syms {
            out.push(s as usize);
        }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for (is_spec, seg) in Self::split_specials(text) {
            if is_spec {
                match seg {
                    "<eos>" => out.push(EOS_ID),
                    "<usr>" => out.push(USR_ID),
                    "<bot>" => out.push(BOT_ID),
                    _ => {}
                }
            } else {
                for piece in Self::pretokenize_bytes(seg) {
                    self.encode_piece(&piece, &mut out);
                }
            }
        }
        out
    }

    fn decode_lossless(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(b) = self.id_to_bytes.get(id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn decode_chat(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id == EOS_ID || id == USR_ID || id == BOT_ID {
                continue;
            }
            if let Some(b) = self.id_to_bytes.get(id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    fn token_display(&self, id: usize) -> String {
        match id {
            EOS_ID => "<eos>".to_string(),
            USR_ID => "<usr>".to_string(),
            BOT_ID => "<bot>".to_string(),
            _ => self
                .id_to_bytes
                .get(id)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_else(|| format!("<b:{}>", id)),
        }
    }

    fn self_test(&self) {
        let samples = [
            "Halo, apa kabar hari ini? Gw lagi belajar AI lokal!",
            "kucing itu hewan berbulu lucu, gak heran banyak yang suka.",
            "Hello world! How does hybrid DeltaNet + MKB work?",
            " Campuran  spasi\tganda & angka 12345 — mantap! 🔥🚀",
            "<usr> cek <bot> siap boss <eos>",
        ];
        for s in samples {
            let ids = self.encode(s);
            let dec = self.decode_lossless(&ids);
            assert_eq!(dec, s, "BPE roundtrip failed for: {:?}", s);
        }
    }
}

// ---------------------------------------------------------------------------
// Math helpers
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

/// Matrix-vector: y[o] = sum_i W[o*in_d + i] * x[i]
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

/// Backward for y = W * x: accumulates dW and dx
#[inline]
fn matvec_bwd(w: &[f32], x: &[f32], dy: &[f32], dw: &mut [f32], dx: &mut [f32], out_d: usize, in_d: usize) {
    for o in 0..out_d {
        let dyo = dy[o];
        if dyo == 0.0 {
            continue;
        }
        let off = o * in_d;
        for i in 0..in_d {
            dw[off + i] += dyo * x[i];
            dx[i] += dyo * w[off + i];
        }
    }
}

#[inline]
fn rmsnorm_fwd(x: &[f32], gamma: &[f32], y: &mut [f32]) -> f32 {
    let d = x.len();
    let mut ms = 0.0f32;
    for &v in x {
        ms += v * v;
    }
    let inv = 1.0 / (ms / d as f32 + 1e-5).sqrt();
    for i in 0..d {
        y[i] = x[i] * inv * gamma[i];
    }
    inv
}

#[inline]
fn rmsnorm_bwd(x: &[f32], gamma: &[f32], inv: f32, dy: &[f32], dx: &mut [f32], dgamma: &mut [f32]) {
    let d = x.len();
    let mut dot_val = 0.0f32;
    for i in 0..d {
        let xhat = x[i] * inv;
        dgamma[i] += dy[i] * xhat;
        dot_val += dy[i] * gamma[i] * xhat;
    }
    let coef = inv / d as f32;
    for i in 0..d {
        let xhat = x[i] * inv;
        dx[i] += inv * dy[i] * gamma[i] - coef * xhat * dot_val;
    }
}

/// Rotary Positional Embedding (RoPE) applied in-place on pairs `(2k, 2k+1)` per head.
#[inline]
fn apply_rope(vec: &mut [f32], pos: usize, head_dim: usize, n_heads: usize, inverse: bool) {
    let half = head_dim / 2;
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    for h in 0..n_heads {
        let base = h * head_dim;
        for k in 0..half {
            let theta = pos as f32 / 10000.0f32.powf((2 * k) as f32 / head_dim as f32);
            let c = theta.cos();
            let s = theta.sin() * sign;
            let a = vec[base + 2 * k];
            let b = vec[base + 2 * k + 1];
            vec[base + 2 * k] = a * c - b * s;
            vec[base + 2 * k + 1] = a * s + b * c;
        }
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
// Config & Model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerKind {
    DeltaNet = 0,
    CausalAttn = 1,
}

#[derive(Clone, Debug)]
struct Config {
    vocab_size: usize,
    d_model: usize,
    n_heads: usize,
    ffn_dim: usize,
    mkb_dim: usize,
    n_layers: usize,
    seq_len: usize,
    layer_kinds: Vec<LayerKind>,
}

impl Config {
    fn default_scaled(vocab_size: usize, d_model: usize, n_layers: usize, seq_len: usize, mkb_dim: usize) -> Self {
        let n_heads = if d_model % 4 == 0 { 4 } else { 2 };
        let ffn_dim = d_model * 2;
        let mut layer_kinds = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            // Interleave DeltaNet (even) and Causal Softmax Attention + RoPE (odd)
            layer_kinds.push(if l % 2 == 0 {
                LayerKind::DeltaNet
            } else {
                LayerKind::CausalAttn
            });
        }
        Self {
            vocab_size,
            d_model,
            n_heads,
            ffn_dim,
            mkb_dim,
            n_layers,
            seq_len,
            layer_kinds,
        }
    }

    fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

#[derive(Clone)]
struct LayerParams {
    kind: LayerKind,
    rms_mix: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    // DeltaNet-specific gate vectors (empty for CausalAttn)
    w_alpha: Vec<f32>,
    b_alpha: f32,
    w_beta: Vec<f32>,
    b_beta: f32,
    // SwiGLU FFN
    rms_ffn: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

impl LayerParams {
    fn new(cfg: &Config, kind: LayerKind, rng: &mut Rng) -> Self {
        let d = cfg.d_model;
        let f = cfg.ffn_dim;
        let sc = (1.0 / (d as f32).sqrt()) * 0.9;
        let sc_out = sc / ((2.0 * cfg.n_layers as f32).sqrt());
        let (w_alpha, b_alpha, w_beta, b_beta) = if kind == LayerKind::DeltaNet {
            (init_mat(rng, d, sc * 0.4), 2.0f32, init_mat(rng, d, sc * 0.4), -0.3f32)
        } else {
            (Vec::new(), 0.0, Vec::new(), 0.0)
        };
        Self {
            kind,
            rms_mix: vec![1.0; d],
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
            kind: self.kind,
            rms_mix: vec![0.0; self.rms_mix.len()],
            wq: vec![0.0; self.wq.len()],
            wk: vec![0.0; self.wk.len()],
            wv: vec![0.0; self.wv.len()],
            wo: vec![0.0; self.wo.len()],
            w_alpha: vec![0.0; self.w_alpha.len()],
            b_alpha: 0.0,
            w_beta: vec![0.0; self.w_beta.len()],
            b_beta: 0.0,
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
    tok_emb: Vec<f32>, // [V * d] weight-tied with LM head
    layers: Vec<LayerParams>,
    rms_final: Vec<f32>,
    // Differentiable MKB Bipolar STE bottleneck (residual gated)
    w_mkb_enc: Vec<f32>, // [mkb * d]
    b_mkb_enc: Vec<f32>, // [mkb]
    w_mkb_dec: Vec<f32>, // [d * mkb]
    mkb_gate: f32,
}

impl Model {
    fn new(cfg: Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let m = cfg.mkb_dim;
        let tok_emb = init_mat(&mut rng, v * d, 0.08);
        let layers = cfg
            .layer_kinds
            .iter()
            .map(|&k| LayerParams::new(&cfg, k, &mut rng))
            .collect();
        let sc_m = 1.0 / (d as f32).sqrt();
        let sc_md = 1.0 / (m as f32).sqrt();
        Self {
            cfg,
            tok_emb,
            layers,
            rms_final: vec![1.0; d],
            w_mkb_enc: init_mat(&mut rng, m * d, sc_m),
            b_mkb_enc: vec![0.0; m],
            w_mkb_dec: init_mat(&mut rng, d * m, sc_md * 0.2),
            mkb_gate: 0.25,
        }
    }

    fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len()
            + self.rms_final.len()
            + self.w_mkb_enc.len()
            + self.b_mkb_enc.len()
            + self.w_mkb_dec.len()
            + 1;
        for l in &self.layers {
            n += l.rms_mix.len()
                + l.wq.len()
                + l.wk.len()
                + l.wv.len()
                + l.wo.len()
                + l.w_alpha.len()
                + l.w_beta.len()
                + l.rms_ffn.len()
                + l.w_gate.len()
                + l.w_up.len()
                + l.w_down.len();
            if l.kind == LayerKind::DeltaNet {
                n += 2;
            }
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
        }
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.tok_emb, &other.tok_emb);
        add_slice(&mut self.rms_final, &other.rms_final);
        add_slice(&mut self.w_mkb_enc, &other.w_mkb_enc);
        add_slice(&mut self.b_mkb_enc, &other.b_mkb_enc);
        add_slice(&mut self.w_mkb_dec, &other.w_mkb_dec);
        self.mkb_gate += other.mkb_gate;
        for (a, b) in self.layers.iter_mut().zip(other.layers.iter()) {
            add_slice(&mut a.rms_mix, &b.rms_mix);
            add_slice(&mut a.wq, &b.wq);
            add_slice(&mut a.wk, &b.wk);
            add_slice(&mut a.wv, &b.wv);
            add_slice(&mut a.wo, &b.wo);
            add_slice(&mut a.w_alpha, &b.w_alpha);
            a.b_alpha += b.b_alpha;
            add_slice(&mut a.w_beta, &b.w_beta);
            a.b_beta += b.b_beta;
            add_slice(&mut a.rms_ffn, &b.rms_ffn);
            add_slice(&mut a.w_gate, &b.w_gate);
            add_slice(&mut a.w_up, &b.w_up);
            add_slice(&mut a.w_down, &b.w_down);
        }
    }

    fn grad_norm_sq(&self) -> f64 {
        let mut s = 0.0f64;
        let sq_sum = |v: &[f32]| -> f64 {
            let mut t = 0.0f64;
            for &x in v {
                t += (x as f64) * (x as f64);
            }
            t
        };
        s += sq_sum(&self.tok_emb);
        s += sq_sum(&self.rms_final);
        s += sq_sum(&self.w_mkb_enc);
        s += sq_sum(&self.b_mkb_enc);
        s += sq_sum(&self.w_mkb_dec);
        s += (self.mkb_gate as f64) * (self.mkb_gate as f64);
        for l in &self.layers {
            s += sq_sum(&l.rms_mix);
            s += sq_sum(&l.wq);
            s += sq_sum(&l.wk);
            s += sq_sum(&l.wv);
            s += sq_sum(&l.wo);
            s += sq_sum(&l.w_alpha);
            s += sq_sum(&l.w_beta);
            s += sq_sum(&l.rms_ffn);
            s += sq_sum(&l.w_gate);
            s += sq_sum(&l.w_up);
            s += sq_sum(&l.w_down);
            s += (l.b_alpha as f64) * (l.b_alpha as f64) + (l.b_beta as f64) * (l.b_beta as f64);
        }
        s
    }

    fn scale(&mut self, c: f32) {
        let sc = |v: &mut [f32]| {
            for x in v.iter_mut() {
                *x *= c;
            }
        };
        sc(&mut self.tok_emb);
        sc(&mut self.rms_final);
        sc(&mut self.w_mkb_enc);
        sc(&mut self.b_mkb_enc);
        sc(&mut self.w_mkb_dec);
        self.mkb_gate *= c;
        for l in &mut self.layers {
            sc(&mut l.rms_mix);
            sc(&mut l.wq);
            sc(&mut l.wk);
            sc(&mut l.wv);
            sc(&mut l.wo);
            sc(&mut l.w_alpha);
            sc(&mut l.w_beta);
            sc(&mut l.rms_ffn);
            sc(&mut l.w_gate);
            sc(&mut l.w_up);
            sc(&mut l.w_down);
            l.b_alpha *= c;
            l.b_beta *= c;
        }
    }
}

#[inline]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

// ---------------------------------------------------------------------------
// AdamW Optimizer
// ---------------------------------------------------------------------------

struct AdamW {
    m: Model,
    v: Model,
    step: usize,
}

impl AdamW {
    fn new(model: &Model) -> Self {
        Self {
            m: model.zeros_like(),
            v: model.zeros_like(),
            step: 0,
        }
    }

    fn update_vec(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, bc1: f32, bc2: f32, wd: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        for i in 0..p.len() {
            let gi = g[i];
            let mi = b1 * m[i] + (1.0 - b1) * gi;
            let vi = b2 * v[i] + (1.0 - b2) * gi * gi;
            m[i] = mi;
            v[i] = vi;
            let mhat = mi / bc1;
            let vhat = vi / bc2;
            p[i] = p[i] * (1.0 - lr * wd) - lr * mhat / (vhat.sqrt() + eps);
        }
    }

    fn update_scalar(p: &mut f32, g: f32, m: &mut f32, v: &mut f32, lr: f32, bc1: f32, bc2: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        *m = b1 * *m + (1.0 - b1) * g;
        *v = b2 * *v + (1.0 - b2) * g * g;
        let mhat = *m / bc1;
        let vhat = *v / bc2;
        *p -= lr * mhat / (vhat.sqrt() + eps);
    }

    fn step_model(&mut self, p: &mut Model, g: &Model, lr: f32, wd: f32) {
        self.step += 1;
        let bc1 = 1.0 - 0.9f32.powi(self.step as i32);
        let bc2 = 1.0 - 0.999f32.powi(self.step as i32);

        Self::update_vec(&mut p.tok_emb, &g.tok_emb, &mut self.m.tok_emb, &mut self.v.tok_emb, lr, bc1, bc2, wd);
        Self::update_vec(&mut p.rms_final, &g.rms_final, &mut self.m.rms_final, &mut self.v.rms_final, lr, bc1, bc2, 0.0);
        Self::update_vec(&mut p.w_mkb_enc, &g.w_mkb_enc, &mut self.m.w_mkb_enc, &mut self.v.w_mkb_enc, lr, bc1, bc2, wd);
        Self::update_vec(&mut p.b_mkb_enc, &g.b_mkb_enc, &mut self.m.b_mkb_enc, &mut self.v.b_mkb_enc, lr, bc1, bc2, 0.0);
        Self::update_vec(&mut p.w_mkb_dec, &g.w_mkb_dec, &mut self.m.w_mkb_dec, &mut self.v.w_mkb_dec, lr, bc1, bc2, wd);
        Self::update_scalar(&mut p.mkb_gate, g.mkb_gate, &mut self.m.mkb_gate, &mut self.v.mkb_gate, lr, bc1, bc2);

        for i in 0..p.layers.len() {
            let lp = &mut p.layers[i];
            let lg = &g.layers[i];
            let lm = &mut self.m.layers[i];
            let lv = &mut self.v.layers[i];
            Self::update_vec(&mut lp.rms_mix, &lg.rms_mix, &mut lm.rms_mix, &mut lv.rms_mix, lr, bc1, bc2, 0.0);
            Self::update_vec(&mut lp.wq, &lg.wq, &mut lm.wq, &mut lv.wq, lr, bc1, bc2, wd);
            Self::update_vec(&mut lp.wk, &lg.wk, &mut lm.wk, &mut lv.wk, lr, bc1, bc2, wd);
            Self::update_vec(&mut lp.wv, &lg.wv, &mut lm.wv, &mut lv.wv, lr, bc1, bc2, wd);
            Self::update_vec(&mut lp.wo, &lg.wo, &mut lm.wo, &mut lv.wo, lr, bc1, bc2, wd);
            if lp.kind == LayerKind::DeltaNet {
                Self::update_vec(&mut lp.w_alpha, &lg.w_alpha, &mut lm.w_alpha, &mut lv.w_alpha, lr, bc1, bc2, 0.0);
                Self::update_scalar(&mut lp.b_alpha, lg.b_alpha, &mut lm.b_alpha, &mut lv.b_alpha, lr, bc1, bc2);
                Self::update_vec(&mut lp.w_beta, &lg.w_beta, &mut lm.w_beta, &mut lv.w_beta, lr, bc1, bc2, 0.0);
                Self::update_scalar(&mut lp.b_beta, lg.b_beta, &mut lm.b_beta, &mut lv.b_beta, lr, bc1, bc2);
            }
            Self::update_vec(&mut lp.rms_ffn, &lg.rms_ffn, &mut lm.rms_ffn, &mut lv.rms_ffn, lr, bc1, bc2, 0.0);
            Self::update_vec(&mut lp.w_gate, &lg.w_gate, &mut lm.w_gate, &mut lv.w_gate, lr, bc1, bc2, wd);
            Self::update_vec(&mut lp.w_up, &lg.w_up, &mut lm.w_up, &mut lv.w_up, lr, bc1, bc2, wd);
            Self::update_vec(&mut lp.w_down, &lg.w_down, &mut lm.w_down, &mut lv.w_down, lr, bc1, bc2, wd);
        }
    }
}

// ---------------------------------------------------------------------------
// Forward / Backward (with optional MKB STE bypass for gradient checking)
// ---------------------------------------------------------------------------

struct LayerCache {
    x_in: Vec<f32>,      // [T * d]
    xn_mix: Vec<f32>,    // [T * d]
    inv_mix: Vec<f32>,   // [T]
    q: Vec<f32>,         // [T * d]
    k: Vec<f32>,         // [T * d]
    v: Vec<f32>,         // [T * d]
    mix_out: Vec<f32>,   // [T * d]
    // DeltaNet-specific
    k_norm: Vec<f32>,    // [T * d]
    k_inv: Vec<f32>,     // [T]
    alpha: Vec<f32>,     // [T]
    beta: Vec<f32>,      // [T]
    err: Vec<f32>,       // [T * d]
    states: Vec<f32>,    // [(T+1) * d * d]
    // CausalAttn-specific
    attn_w: Vec<f32>,    // [n_heads * T * T]
    // FFN
    x_mid: Vec<f32>,     // [T * d]
    xn_ffn: Vec<f32>,    // [T * d]
    inv_ffn: Vec<f32>,   // [T]
    gate_pre: Vec<f32>,  // [T * f]
    up: Vec<f32>,        // [T * f]
    act: Vec<f32>,       // [T * f]
}

fn forward_backward_seq(
    model: &Model,
    tokens: &[usize],
    targets: &[usize],
    weights: &[f32],
    grads: Option<&mut Model>,
    use_ste: bool,
) -> (f64, f64, f64) {
    // Returns (weighted_loss_sum, weight_sum, mkb_pos_bit_frac)
    let cfg = &model.cfg;
    let t_len = tokens.len();
    let d = cfg.d_model;
    let f = cfg.ffn_dim;
    let v = cfg.vocab_size;
    let m = cfg.mkb_dim;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let scale_attn = 1.0 / (hd as f32).sqrt();

    let mut x = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let tok = tokens[t].min(v - 1);
        x[t * d..(t + 1) * d].copy_from_slice(&model.tok_emb[tok * d..(tok + 1) * d]);
    }

    let mut caches: Vec<LayerCache> = Vec::with_capacity(cfg.n_layers);

    for l_idx in 0..cfg.n_layers {
        let lp = &model.layers[l_idx];
        let x_in = x.clone();
        let mut xn_mix = vec![0.0f32; t_len * d];
        let mut inv_mix = vec![0.0f32; t_len];
        let mut q = vec![0.0f32; t_len * d];
        let mut k = vec![0.0f32; t_len * d];
        let mut val = vec![0.0f32; t_len * d];
        let mut mix_out = vec![0.0f32; t_len * d];

        for t in 0..t_len {
            inv_mix[t] = rmsnorm_fwd(&x_in[t * d..(t + 1) * d], &lp.rms_mix, &mut xn_mix[t * d..(t + 1) * d]);
            let xnt = &xn_mix[t * d..(t + 1) * d];
            matvec(&lp.wq, xnt, &mut q[t * d..(t + 1) * d], d, d);
            matvec(&lp.wk, xnt, &mut k[t * d..(t + 1) * d], d, d);
            matvec(&lp.wv, xnt, &mut val[t * d..(t + 1) * d], d, d);
        }

        let mut k_norm = Vec::new();
        let mut k_inv = Vec::new();
        let mut alpha = Vec::new();
        let mut beta = Vec::new();
        let mut err = Vec::new();
        let mut states = Vec::new();
        let mut attn_w = Vec::new();

        match lp.kind {
            LayerKind::DeltaNet => {
                // Fast-weight normalized-key gated DeltaNet recurrence (single head d x d? Wait:
                // head-wise DeltaNet is 4x faster AND higher capacity per FLOP? No, d x d single-head
                // is only d^2, and with head_dim=hd it's nh * hd^2 = d*hd = 4x smaller/faster!
                // Using single-head d=64..96 is great; for d=96 let's do exact per-head d_h x d_h
                // so DeltaNet scales O(T * nh * hd^2) — 4x faster than full d x d!)
                k_norm = vec![0.0f32; t_len * d];
                k_inv = vec![0.0f32; t_len * nh];
                alpha = vec![0.0f32; t_len];
                beta = vec![0.0f32; t_len];
                err = vec![0.0f32; t_len * d];
                states = vec![0.0f32; (t_len + 1) * nh * hd * hd];

                for t in 0..t_len {
                    let xnt = &xn_mix[t * d..(t + 1) * d];
                    let a_t = sigmoid(dot(&lp.w_alpha, xnt) + lp.b_alpha);
                    let b_t = sigmoid(dot(&lp.w_beta, xnt) + lp.b_beta);
                    alpha[t] = a_t;
                    beta[t] = b_t;

                    let prev_off = t * nh * hd * hd;
                    let cur_off = (t + 1) * nh * hd * hd;
                    for h in 0..nh {
                        let kb = &k[t * d + h * hd..t * d + (h + 1) * hd];
                        let mut kn2 = 1e-6f32;
                        for &kv in kb {
                            kn2 += kv * kv;
                        }
                        let invk = 1.0 / kn2.sqrt();
                        k_inv[t * nh + h] = invk;
                        let kno = &mut k_norm[t * d + h * hd..t * d + (h + 1) * hd];
                        for i in 0..hd {
                            kno[i] = kb[i] * invk;
                        }

                        let qb = &q[t * d + h * hd..t * d + (h + 1) * hd];
                        let vb = &val[t * d + h * hd..t * d + (h + 1) * hd];
                        let hs = h * hd * hd;
                        let (prev_slice, cur_slice) = states.split_at_mut(cur_off);
                        let s_prev = &prev_slice[prev_off + hs..prev_off + hs + hd * hd];
                        let s_cur = &mut cur_slice[hs..hs + hd * hd];
                        let er = &mut err[t * d + h * hd..t * d + (h + 1) * hd];
                        for r in 0..hd {
                            let mut sk = 0.0f32;
                            let row = &s_prev[r * hd..(r + 1) * hd];
                            for c in 0..hd {
                                sk += row[c] * kno[c];
                            }
                            er[r] = vb[r] - sk;
                        }
                        // S_t = a_t * S_{t-1} + b_t * err * k_norm^T
                        for r in 0..hd {
                            let be = b_t * er[r];
                            let mut sq = 0.0f32;
                            for c in 0..hd {
                                let nv = a_t * s_prev[r * hd + c] + be * kno[c];
                                s_cur[r * hd + c] = nv;
                                sq += nv * qb[c];
                            }
                            mix_out[t * d + h * hd + r] = sq;
                        }
                    }
                }
            }
            LayerKind::CausalAttn => {
                // Apply RoPE to Q and K in place
                for t in 0..t_len {
                    apply_rope(&mut q[t * d..(t + 1) * d], t, hd, nh, false);
                    apply_rope(&mut k[t * d..(t + 1) * d], t, hd, nh, false);
                }
                attn_w = vec![0.0f32; nh * t_len * t_len];
                for h in 0..nh {
                    for t in 0..t_len {
                        let qt = &q[t * d + h * hd..t * d + (h + 1) * hd];
                        let w_row = &mut attn_w[(h * t_len + t) * t_len..(h * t_len + t + 1) * t_len];
                        let mut mx = f32::NEG_INFINITY;
                        for s in 0..=t {
                            let ks = &k[s * d + h * hd..s * d + (h + 1) * hd];
                            let score = dot(qt, ks) * scale_attn;
                            w_row[s] = score;
                            if score > mx {
                                mx = score;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in 0..=t {
                            let e = (w_row[s] - mx).exp();
                            w_row[s] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e;
                        for s in 0..=t {
                            w_row[s] *= inv_s;
                        }
                        let out_h = &mut mix_out[t * d + h * hd..t * d + (h + 1) * hd];
                        for s in 0..=t {
                            let ws = w_row[s];
                            let vs = &val[s * d + h * hd..s * d + (h + 1) * hd];
                            for i in 0..hd {
                                out_h[i] += ws * vs[i];
                            }
                        }
                    }
                }
            }
        }

        let mut x_mid = x_in.clone();
        let mut o_tmp = vec![0.0f32; d];
        for t in 0..t_len {
            matvec(&lp.wo, &mix_out[t * d..(t + 1) * d], &mut o_tmp, d, d);
            for i in 0..d {
                x_mid[t * d + i] += o_tmp[i];
            }
        }

        // SwiGLU FFN
        let mut xn_ffn = vec![0.0f32; t_len * d];
        let mut inv_ffn = vec![0.0f32; t_len];
        let mut gate_pre = vec![0.0f32; t_len * f];
        let mut up = vec![0.0f32; t_len * f];
        let mut act = vec![0.0f32; t_len * f];
        let mut f_out = vec![0.0f32; d];
        x = x_mid.clone();
        for t in 0..t_len {
            inv_ffn[t] = rmsnorm_fwd(&x_mid[t * d..(t + 1) * d], &lp.rms_ffn, &mut xn_ffn[t * d..(t + 1) * d]);
            let xnt = &xn_ffn[t * d..(t + 1) * d];
            matvec(&lp.w_gate, xnt, &mut gate_pre[t * f..(t + 1) * f], f, d);
            matvec(&lp.w_up, xnt, &mut up[t * f..(t + 1) * f], f, d);
            for i in 0..f {
                act[t * f + i] = silu(gate_pre[t * f + i]) * up[t * f + i];
            }
            matvec(&lp.w_down, &act[t * f..(t + 1) * f], &mut f_out, d, f);
            for i in 0..d {
                x[t * d + i] += f_out[i];
            }
        }

        caches.push(LayerCache {
            x_in,
            xn_mix,
            inv_mix,
            q,
            k,
            v: val,
            mix_out,
            k_norm,
            k_inv,
            alpha,
            beta,
            err,
            states,
            attn_w,
            x_mid,
            xn_ffn,
            inv_ffn,
            gate_pre,
            up,
            act,
        });
    }

    // Final RMSNorm + MKB Bipolar STE bottleneck (residual gated)
    let mut xn_final = vec![0.0f32; t_len * d];
    let mut inv_final = vec![0.0f32; t_len];
    let mut mkb_pre = vec![0.0f32; t_len * m];
    let mut mkb_code = vec![0.0f32; t_len * m];
    let mut mkb_dec = vec![0.0f32; t_len * d];
    let mut h_out = vec![0.0f32; t_len * d];
    let mut pos_bits = 0usize;
    let total_bits = t_len * m;

    for t in 0..t_len {
        inv_final[t] = rmsnorm_fwd(&x[t * d..(t + 1) * d], &model.rms_final, &mut xn_final[t * d..(t + 1) * d]);
        matvec(&model.w_mkb_enc, &xn_final[t * d..(t + 1) * d], &mut mkb_pre[t * m..(t + 1) * m], m, d);
        for i in 0..m {
            let z = mkb_pre[t * m + i] + model.b_mkb_enc[i];
            mkb_pre[t * m + i] = z;
            let c = if use_ste {
                if z >= 0.0 { 1.0 } else { -1.0 }
            } else {
                (1.5 * z).tanh()
            };
            if c > 0.0 {
                pos_bits += 1;
            }
            mkb_code[t * m + i] = c;
        }
        matvec(&model.w_mkb_dec, &mkb_code[t * m..(t + 1) * m], &mut mkb_dec[t * d..(t + 1) * d], d, m);
        for i in 0..d {
            h_out[t * d + i] = xn_final[t * d + i] + model.mkb_gate * mkb_dec[t * d + i];
        }
    }

    // Weight-tied LM head + Cross-Entropy loss
    let mut loss_sum = 0.0f64;
    let mut weight_sum = 0.0f64;
    let mut dh_out = vec![0.0f32; t_len * d];
    let mut logits = vec![0.0f32; v];
    let mut probs = vec![0.0f32; v];

    let need_bwd = grads.is_some();
    let mut d_tok_emb_head = if need_bwd { vec![0.0f32; v * d] } else { Vec::new() };

    for t in 0..t_len {
        let wt = weights[t];
        if wt <= 0.0 {
            continue;
        }
        let tgt = targets[t].min(v - 1);
        let ht = &h_out[t * d..(t + 1) * d];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..v {
            let row = &model.tok_emb[j * d..(j + 1) * d];
            let lg = dot(row, ht);
            logits[j] = lg;
            if lg > mx {
                mx = lg;
            }
        }
        let mut sum_e = 0.0f32;
        for j in 0..v {
            let e = (logits[j] - mx).exp();
            probs[j] = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        for j in 0..v {
            probs[j] *= inv_s;
        }
        let p_tgt = probs[tgt].max(1e-12);
        loss_sum += -(p_tgt.ln() as f64) * wt as f64;
        weight_sum += wt as f64;

        if need_bwd {
            let dht = &mut dh_out[t * d..(t + 1) * d];
            for j in 0..v {
                let dp = (probs[j] - if j == tgt { 1.0 } else { 0.0 }) * wt;
                if dp == 0.0 {
                    continue;
                }
                let e_row = &model.tok_emb[j * d..(j + 1) * d];
                let de_row = &mut d_tok_emb_head[j * d..(j + 1) * d];
                for i in 0..d {
                    dht[i] += dp * e_row[i];
                    de_row[i] += dp * ht[i];
                }
            }
        }
    }

    let bit_frac = pos_bits as f64 / total_bits.max(1) as f64;

    let Some(g) = grads else {
        return (loss_sum, weight_sum, bit_frac);
    };

    add_slice(&mut g.tok_emb, &d_tok_emb_head);

    // Backward through MKB bottleneck + final RMSNorm
    let mut dx = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let dht = &dh_out[t * d..(t + 1) * d];
        let mut dxn = dht.to_vec();
        let mut d_dec = vec![0.0f32; d];
        for i in 0..d {
            g.mkb_gate += dht[i] * mkb_dec[t * d + i];
            d_dec[i] = dht[i] * model.mkb_gate;
        }
        let mut d_code = vec![0.0f32; m];
        matvec_bwd(
            &model.w_mkb_dec,
            &mkb_code[t * m..(t + 1) * m],
            &d_dec,
            &mut g.w_mkb_dec,
            &mut d_code,
            d,
            m,
        );
        let mut d_pre = vec![0.0f32; m];
        for i in 0..m {
            let th = (1.5 * mkb_pre[t * m + i]).tanh();
            let dz = d_code[i] * 1.5 * (1.0 - th * th);
            d_pre[i] = dz;
            g.b_mkb_enc[i] += dz;
        }
        matvec_bwd(
            &model.w_mkb_enc,
            &xn_final[t * d..(t + 1) * d],
            &d_pre,
            &mut g.w_mkb_enc,
            &mut dxn,
            m,
            d,
        );
        rmsnorm_bwd(
            &x[t * d..(t + 1) * d],
            &model.rms_final,
            inv_final[t],
            &dxn,
            &mut dx[t * d..(t + 1) * d],
            &mut g.rms_final,
        );
    }

    // Backward through layers in reverse
    for l_idx in (0..cfg.n_layers).rev() {
        let lp = &model.layers[l_idx];
        let lg = &mut g.layers[l_idx];
        let c = &caches[l_idx];

        // 1) FFN backward
        let mut dx_mid = dx.clone();
        for t in 0..t_len {
            let dyt = &dx[t * d..(t + 1) * d];
            let mut d_act = vec![0.0f32; f];
            matvec_bwd(&lp.w_down, &c.act[t * f..(t + 1) * f], dyt, &mut lg.w_down, &mut d_act, d, f);
            let mut d_gate = vec![0.0f32; f];
            let mut d_up = vec![0.0f32; f];
            for i in 0..f {
                let gp = c.gate_pre[t * f + i];
                let upv = c.up[t * f + i];
                d_up[i] = d_act[i] * silu(gp);
                d_gate[i] = d_act[i] * upv * silu_grad(gp);
            }
            let mut d_xnt = vec![0.0f32; d];
            let xnt = &c.xn_ffn[t * d..(t + 1) * d];
            matvec_bwd(&lp.w_gate, xnt, &d_gate, &mut lg.w_gate, &mut d_xnt, f, d);
            matvec_bwd(&lp.w_up, xnt, &d_up, &mut lg.w_up, &mut d_xnt, f, d);
            rmsnorm_bwd(
                &c.x_mid[t * d..(t + 1) * d],
                &lp.rms_ffn,
                c.inv_ffn[t],
                &d_xnt,
                &mut dx_mid[t * d..(t + 1) * d],
                &mut lg.rms_ffn,
            );
        }

        // 2) Wo projection backward
        let mut d_mix_out = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            matvec_bwd(
                &lp.wo,
                &c.mix_out[t * d..(t + 1) * d],
                &dx_mid[t * d..(t + 1) * d],
                &mut lg.wo,
                &mut d_mix_out[t * d..(t + 1) * d],
                d,
                d,
            );
        }

        let mut dq = vec![0.0f32; t_len * d];
        let mut dk = vec![0.0f32; t_len * d];
        let mut dv = vec![0.0f32; t_len * d];
        let mut dx_in = dx_mid;

        match lp.kind {
            LayerKind::DeltaNet => {
                // Reverse BPTT through per-head DeltaNet state S_t = a_t S_{t-1} + b_t err k_norm^T
                let mut d_state = vec![0.0f32; nh * hd * hd];
                let mut d_xn_gate = vec![0.0f32; t_len * d];
                for t in (0..t_len).rev() {
                    let a_t = c.alpha[t];
                    let b_t = c.beta[t];
                    let mut d_alpha_t = 0.0f32;
                    let mut d_beta_t = 0.0f32;
                    let prev_off = t * nh * hd * hd;
                    let cur_off = (t + 1) * nh * hd * hd;

                    for h in 0..nh {
                        let hs = h * hd * hd;
                        let s_prev = &c.states[prev_off + hs..prev_off + hs + hd * hd];
                        let s_cur = &c.states[cur_off + hs..cur_off + hs + hd * hd];
                        let qb = &c.q[t * d + h * hd..t * d + (h + 1) * hd];
                        let kno = &c.k_norm[t * d + h * hd..t * d + (h + 1) * hd];
                        let er = &c.err[t * d + h * hd..t * d + (h + 1) * hd];
                        let dmo = &d_mix_out[t * d + h * hd..t * d + (h + 1) * hd];
                        let ds = &mut d_state[hs..hs + hd * hd];

                        // out = S_cur * q
                        for r in 0..hd {
                            let dmor = dmo[r];
                            for col in 0..hd {
                                dq[t * d + h * hd + col] += dmor * s_cur[r * hd + col];
                                ds[r * hd + col] += dmor * qb[col];
                            }
                        }

                        // S_cur = a_t * S_prev + b_t * err * k_norm^T
                        let mut d_err = vec![0.0f32; hd];
                        let mut d_kn = vec![0.0f32; hd];
                        for r in 0..hd {
                            let mut d_er_r = 0.0f32;
                            for col in 0..hd {
                                let dsv = ds[r * hd + col];
                                d_alpha_t += dsv * s_prev[r * hd + col];
                                d_beta_t += dsv * er[r] * kno[col];
                                d_er_r += dsv * b_t * kno[col];
                                d_kn[col] += dsv * b_t * er[r];
                            }
                            d_err[r] = d_er_r;
                        }

                        // err = v - S_prev * k_norm
                        for r in 0..hd {
                            dv[t * d + h * hd + r] += d_err[r];
                            for col in 0..hd {
                                d_kn[col] -= d_err[r] * s_prev[r * hd + col];
                            }
                        }

                        // Propagate d_state to S_prev: a_t * ds - d_err * k_norm^T
                        for r in 0..hd {
                            for col in 0..hd {
                                ds[r * hd + col] = ds[r * hd + col] * a_t - d_err[r] * kno[col];
                            }
                        }

                        // k_norm = k / ||k||
                        let invk = c.k_inv[t * nh + h];
                        let mut dot_dk = 0.0f32;
                        for col in 0..hd {
                            dot_dk += d_kn[col] * kno[col];
                        }
                        for col in 0..hd {
                            dk[t * d + h * hd + col] += invk * (d_kn[col] - kno[col] * dot_dk);
                        }
                    }

                    let da_pre = d_alpha_t * a_t * (1.0 - a_t);
                    let db_pre = d_beta_t * b_t * (1.0 - b_t);
                    lg.b_alpha += da_pre;
                    lg.b_beta += db_pre;
                    let xnt = &c.xn_mix[t * d..(t + 1) * d];
                    for i in 0..d {
                        lg.w_alpha[i] += da_pre * xnt[i];
                        lg.w_beta[i] += db_pre * xnt[i];
                        d_xn_gate[t * d + i] += da_pre * lp.w_alpha[i] + db_pre * lp.w_beta[i];
                    }
                }
                for t in 0..t_len {
                    let mut d_xnt = d_xn_gate[t * d..(t + 1) * d].to_vec();
                    let xnt = &c.xn_mix[t * d..(t + 1) * d];
                    matvec_bwd(&lp.wq, xnt, &dq[t * d..(t + 1) * d], &mut lg.wq, &mut d_xnt, d, d);
                    matvec_bwd(&lp.wk, xnt, &dk[t * d..(t + 1) * d], &mut lg.wk, &mut d_xnt, d, d);
                    matvec_bwd(&lp.wv, xnt, &dv[t * d..(t + 1) * d], &mut lg.wv, &mut d_xnt, d, d);
                    rmsnorm_bwd(
                        &c.x_in[t * d..(t + 1) * d],
                        &lp.rms_mix,
                        c.inv_mix[t],
                        &d_xnt,
                        &mut dx_in[t * d..(t + 1) * d],
                        &mut lg.rms_mix,
                    );
                }
            }
            LayerKind::CausalAttn => {
                for h in 0..nh {
                    for t in 0..t_len {
                        let dmo = &d_mix_out[t * d + h * hd..t * d + (h + 1) * hd];
                        let w_row = &c.attn_w[(h * t_len + t) * t_len..(h * t_len + t + 1) * t_len];
                        let mut d_w = vec![0.0f32; t + 1];
                        for s in 0..=t {
                            let vs = &c.v[s * d + h * hd..s * d + (h + 1) * hd];
                            let ws = w_row[s];
                            let mut dw_s = 0.0f32;
                            for i in 0..hd {
                                dv[s * d + h * hd + i] += ws * dmo[i];
                                dw_s += dmo[i] * vs[i];
                            }
                            d_w[s] = dw_s;
                        }
                        let mut dot_wd = 0.0f32;
                        for s in 0..=t {
                            dot_wd += w_row[s] * d_w[s];
                        }
                        let qt = &c.q[t * d + h * hd..t * d + (h + 1) * hd];
                        for s in 0..=t {
                            let ds = w_row[s] * (d_w[s] - dot_wd) * scale_attn;
                            let ks = &c.k[s * d + h * hd..s * d + (h + 1) * hd];
                            for i in 0..hd {
                                dq[t * d + h * hd + i] += ds * ks[i];
                                dk[s * d + h * hd + i] += ds * qt[i];
                            }
                        }
                    }
                }
                // Inverse RoPE on dq and dk
                for t in 0..t_len {
                    apply_rope(&mut dq[t * d..(t + 1) * d], t, hd, nh, true);
                    apply_rope(&mut dk[t * d..(t + 1) * d], t, hd, nh, true);
                }
                for t in 0..t_len {
                    let mut d_xnt = vec![0.0f32; d];
                    let xnt = &c.xn_mix[t * d..(t + 1) * d];
                    matvec_bwd(&lp.wq, xnt, &dq[t * d..(t + 1) * d], &mut lg.wq, &mut d_xnt, d, d);
                    matvec_bwd(&lp.wk, xnt, &dk[t * d..(t + 1) * d], &mut lg.wk, &mut d_xnt, d, d);
                    matvec_bwd(&lp.wv, xnt, &dv[t * d..(t + 1) * d], &mut lg.wv, &mut d_xnt, d, d);
                    rmsnorm_bwd(
                        &c.x_in[t * d..(t + 1) * d],
                        &lp.rms_mix,
                        c.inv_mix[t],
                        &d_xnt,
                        &mut dx_in[t * d..(t + 1) * d],
                        &mut lg.rms_mix,
                    );
                }
            }
        }

        dx = dx_in;
    }

    // Embedding backward
    for t in 0..t_len {
        let tok = tokens[t].min(v - 1);
        let row = &mut g.tok_emb[tok * d..(tok + 1) * d];
        for i in 0..d {
            row[i] += dx[t * d + i];
        }
    }

    (loss_sum, weight_sum, bit_frac)
}

/// Forward-only single-sequence inference (returns logits for last token + active MKB code bits).
fn forward_infer(model: &Model, tokens: &[usize]) -> (Vec<f32>, Vec<i8>) {
    let cfg = &model.cfg;
    let t_len = tokens.len();
    let d = cfg.d_model;
    let f = cfg.ffn_dim;
    let v = cfg.vocab_size;
    let m = cfg.mkb_dim;
    let nh = cfg.n_heads;
    let hd = cfg.head_dim();
    let scale_attn = 1.0 / (hd as f32).sqrt();

    let mut x = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let tok = tokens[t].min(v - 1);
        x[t * d..(t + 1) * d].copy_from_slice(&model.tok_emb[tok * d..(tok + 1) * d]);
    }

    for lp in &model.layers {
        let mut xn = vec![0.0f32; t_len * d];
        let mut q = vec![0.0f32; t_len * d];
        let mut k = vec![0.0f32; t_len * d];
        let mut val = vec![0.0f32; t_len * d];
        let mut mix_out = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let xnt = &mut xn[t * d..(t + 1) * d];
            rmsnorm_fwd(&x[t * d..(t + 1) * d], &lp.rms_mix, xnt);
            matvec(&lp.wq, xnt, &mut q[t * d..(t + 1) * d], d, d);
            matvec(&lp.wk, xnt, &mut k[t * d..(t + 1) * d], d, d);
            matvec(&lp.wv, xnt, &mut val[t * d..(t + 1) * d], d, d);
        }
        match lp.kind {
            LayerKind::DeltaNet => {
                let mut state = vec![0.0f32; nh * hd * hd];
                let mut kn = vec![0.0f32; hd];
                let mut er = vec![0.0f32; hd];
                for t in 0..t_len {
                    let xnt = &xn[t * d..(t + 1) * d];
                    let a_t = sigmoid(dot(&lp.w_alpha, xnt) + lp.b_alpha);
                    let b_t = sigmoid(dot(&lp.w_beta, xnt) + lp.b_beta);
                    for h in 0..nh {
                        let kb = &k[t * d + h * hd..t * d + (h + 1) * hd];
                        let mut kn2 = 1e-6f32;
                        for &kv in kb {
                            kn2 += kv * kv;
                        }
                        let invk = 1.0 / kn2.sqrt();
                        for i in 0..hd {
                            kn[i] = kb[i] * invk;
                        }
                        let qb = &q[t * d + h * hd..t * d + (h + 1) * hd];
                        let vb = &val[t * d + h * hd..t * d + (h + 1) * hd];
                        let st = &mut state[h * hd * hd..(h + 1) * hd * hd];
                        for r in 0..hd {
                            let mut sk = 0.0f32;
                            for c in 0..hd {
                                sk += st[r * hd + c] * kn[c];
                            }
                            er[r] = vb[r] - sk;
                        }
                        for r in 0..hd {
                            let be = b_t * er[r];
                            let mut sq = 0.0f32;
                            for c in 0..hd {
                                let nv = a_t * st[r * hd + c] + be * kn[c];
                                st[r * hd + c] = nv;
                                sq += nv * qb[c];
                            }
                            mix_out[t * d + h * hd + r] = sq;
                        }
                    }
                }
            }
            LayerKind::CausalAttn => {
                for t in 0..t_len {
                    apply_rope(&mut q[t * d..(t + 1) * d], t, hd, nh, false);
                    apply_rope(&mut k[t * d..(t + 1) * d], t, hd, nh, false);
                }
                let mut w_row = vec![0.0f32; t_len];
                for h in 0..nh {
                    for t in 0..t_len {
                        let qt = &q[t * d + h * hd..t * d + (h + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for s in 0..=t {
                            let sc = dot(qt, &k[s * d + h * hd..s * d + (h + 1) * hd]) * scale_attn;
                            w_row[s] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in 0..=t {
                            let e = (w_row[s] - mx).exp();
                            w_row[s] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e;
                        let out_h = &mut mix_out[t * d + h * hd..t * d + (h + 1) * hd];
                        for s in 0..=t {
                            let ws = w_row[s] * inv_s;
                            let vs = &val[s * d + h * hd..s * d + (h + 1) * hd];
                            for i in 0..hd {
                                out_h[i] += ws * vs[i];
                            }
                        }
                    }
                }
            }
        }
        let mut o_tmp = vec![0.0f32; d];
        let mut xnt = vec![0.0f32; d];
        let mut gp = vec![0.0f32; f];
        let mut up = vec![0.0f32; f];
        let mut act = vec![0.0f32; f];
        for t in 0..t_len {
            matvec(&lp.wo, &mix_out[t * d..(t + 1) * d], &mut o_tmp, d, d);
            for i in 0..d {
                x[t * d + i] += o_tmp[i];
            }
            rmsnorm_fwd(&x[t * d..(t + 1) * d], &lp.rms_ffn, &mut xnt);
            matvec(&lp.w_gate, &xnt, &mut gp, f, d);
            matvec(&lp.w_up, &xnt, &mut up, f, d);
            for i in 0..f {
                act[i] = silu(gp[i]) * up[i];
            }
            matvec(&lp.w_down, &act, &mut o_tmp, d, f);
            for i in 0..d {
                x[t * d + i] += o_tmp[i];
            }
        }
    }

    let last = &x[(t_len - 1) * d..t_len * d];
    let mut xnf = vec![0.0f32; d];
    rmsnorm_fwd(last, &model.rms_final, &mut xnf);
    let mut z = vec![0.0f32; m];
    matvec(&model.w_mkb_enc, &xnf, &mut z, m, d);
    let mut c_f = vec![0.0f32; m];
    let mut bits = vec![0i8; m];
    for i in 0..m {
        let zv = z[i] + model.b_mkb_enc[i];
        if zv >= 0.0 {
            c_f[i] = 1.0;
            bits[i] = 1;
        } else {
            c_f[i] = -1.0;
            bits[i] = -1;
        }
    }
    let mut dec = vec![0.0f32; d];
    matvec(&model.w_mkb_dec, &c_f, &mut dec, d, m);
    let mut h_last = vec![0.0f32; d];
    for i in 0..d {
        h_last[i] = xnf[i] + model.mkb_gate * dec[i];
    }
    let mut logits = vec![0.0f32; v];
    for j in 0..v {
        logits[j] = dot(&model.tok_emb[j * d..(j + 1) * d], &h_last);
    }
    (logits, bits)
}

// ---------------------------------------------------------------------------
// Checkpoint I/O (MKB2)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TrainMeta {
    total_steps: usize,
    total_tokens_seen: u64,
    best_val_loss: f64,
    last_train_loss: f64,
    last_val_loss: f64,
    last_val_id_formal: f64,
    last_val_id_slang: f64,
    last_val_en: f64,
    last_tok_per_sec: f64,
    last_mkb_balance: f64,
}

fn write_u32(f: &mut File, v: u32) -> std::io::Result<()> {
    f.write_all(&v.to_le_bytes())
}
fn write_u64(f: &mut File, v: u64) -> std::io::Result<()> {
    f.write_all(&v.to_le_bytes())
}
fn write_f32(f: &mut File, v: f32) -> std::io::Result<()> {
    f.write_all(&v.to_le_bytes())
}
fn write_f64(f: &mut File, v: f64) -> std::io::Result<()> {
    f.write_all(&v.to_le_bytes())
}
fn write_f32_slice(f: &mut File, s: &[f32]) -> std::io::Result<()> {
    write_u32(f, s.len() as u32)?;
    let mut buf = Vec::with_capacity(s.len() * 4);
    for &x in s {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    f.write_all(&buf)
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64(r: &mut impl Read) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}
fn read_f32_vec(r: &mut impl Read) -> std::io::Result<Vec<f32>> {
    let n = read_u32(r)? as usize;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]));
    }
    Ok(out)
}

fn save_checkpoint(path: &str, tok: &BpeTokenizer, model: &Model, meta: &TrainMeta) -> std::io::Result<()> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = format!("{}.tmp", path);
    let mut f = File::create(&tmp)?;
    f.write_all(MAGIC)?;
    write_u32(&mut f, model.cfg.vocab_size as u32)?;
    write_u32(&mut f, model.cfg.d_model as u32)?;
    write_u32(&mut f, model.cfg.n_heads as u32)?;
    write_u32(&mut f, model.cfg.ffn_dim as u32)?;
    write_u32(&mut f, model.cfg.mkb_dim as u32)?;
    write_u32(&mut f, model.cfg.n_layers as u32)?;
    write_u32(&mut f, model.cfg.seq_len as u32)?;
    for &k in &model.cfg.layer_kinds {
        f.write_all(&[k as u8])?;
    }
    // Meta
    write_u64(&mut f, meta.total_steps as u64)?;
    write_u64(&mut f, meta.total_tokens_seen)?;
    write_f64(&mut f, meta.best_val_loss)?;
    write_f64(&mut f, meta.last_train_loss)?;
    write_f64(&mut f, meta.last_val_loss)?;
    write_f64(&mut f, meta.last_val_id_formal)?;
    write_f64(&mut f, meta.last_val_id_slang)?;
    write_f64(&mut f, meta.last_val_en)?;
    write_f64(&mut f, meta.last_tok_per_sec)?;
    write_f64(&mut f, meta.last_mkb_balance)?;
    // BPE merges
    write_u32(&mut f, tok.merges.len() as u32)?;
    for &(l, r) in &tok.merges {
        f.write_all(&l.to_le_bytes())?;
        f.write_all(&r.to_le_bytes())?;
    }
    // Weights
    write_f32_slice(&mut f, &model.tok_emb)?;
    write_f32_slice(&mut f, &model.rms_final)?;
    write_f32_slice(&mut f, &model.w_mkb_enc)?;
    write_f32_slice(&mut f, &model.b_mkb_enc)?;
    write_f32_slice(&mut f, &model.w_mkb_dec)?;
    write_f32(&mut f, model.mkb_gate)?;
    for l in &model.layers {
        write_f32_slice(&mut f, &l.rms_mix)?;
        write_f32_slice(&mut f, &l.wq)?;
        write_f32_slice(&mut f, &l.wk)?;
        write_f32_slice(&mut f, &l.wv)?;
        write_f32_slice(&mut f, &l.wo)?;
        write_f32_slice(&mut f, &l.w_alpha)?;
        write_f32(&mut f, l.b_alpha)?;
        write_f32_slice(&mut f, &l.w_beta)?;
        write_f32(&mut f, l.b_beta)?;
        write_f32_slice(&mut f, &l.rms_ffn)?;
        write_f32_slice(&mut f, &l.w_gate)?;
        write_f32_slice(&mut f, &l.w_up)?;
        write_f32_slice(&mut f, &l.w_down)?;
    }
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn load_checkpoint(path: &str) -> std::io::Result<(BpeTokenizer, Model, TrainMeta)> {
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "Bad MKB2 magic"));
    }
    let vocab_size = read_u32(&mut f)? as usize;
    let d_model = read_u32(&mut f)? as usize;
    let n_heads = read_u32(&mut f)? as usize;
    let ffn_dim = read_u32(&mut f)? as usize;
    let mkb_dim = read_u32(&mut f)? as usize;
    let n_layers = read_u32(&mut f)? as usize;
    let seq_len = read_u32(&mut f)? as usize;
    let mut lk_bytes = vec![0u8; n_layers];
    f.read_exact(&mut lk_bytes)?;
    let layer_kinds: Vec<LayerKind> = lk_bytes
        .into_iter()
        .map(|b| if b == 0 { LayerKind::DeltaNet } else { LayerKind::CausalAttn })
        .collect();
    let cfg = Config {
        vocab_size,
        d_model,
        n_heads,
        ffn_dim,
        mkb_dim,
        n_layers,
        seq_len,
        layer_kinds,
    };
    let meta = TrainMeta {
        total_steps: read_u64(&mut f)? as usize,
        total_tokens_seen: read_u64(&mut f)?,
        best_val_loss: read_f64(&mut f)?,
        last_train_loss: read_f64(&mut f)?,
        last_val_loss: read_f64(&mut f)?,
        last_val_id_formal: read_f64(&mut f)?,
        last_val_id_slang: read_f64(&mut f)?,
        last_val_en: read_f64(&mut f)?,
        last_tok_per_sec: read_f64(&mut f)?,
        last_mkb_balance: read_f64(&mut f)?,
    };
    let n_merges = read_u32(&mut f)? as usize;
    let mut merges = Vec::with_capacity(n_merges);
    let mut mb = [0u8; 4];
    for _ in 0..n_merges {
        f.read_exact(&mut mb)?;
        merges.push((u16::from_le_bytes([mb[0], mb[1]]), u16::from_le_bytes([mb[2], mb[3]])));
    }
    let tok = BpeTokenizer::from_merges(merges);
    let tok_emb = read_f32_vec(&mut f)?;
    let rms_final = read_f32_vec(&mut f)?;
    let w_mkb_enc = read_f32_vec(&mut f)?;
    let b_mkb_enc = read_f32_vec(&mut f)?;
    let w_mkb_dec = read_f32_vec(&mut f)?;
    let mkb_gate = read_f32(&mut f)?;
    let mut layers = Vec::with_capacity(n_layers);
    for &kind in &cfg.layer_kinds {
        layers.push(LayerParams {
            kind,
            rms_mix: read_f32_vec(&mut f)?,
            wq: read_f32_vec(&mut f)?,
            wk: read_f32_vec(&mut f)?,
            wv: read_f32_vec(&mut f)?,
            wo: read_f32_vec(&mut f)?,
            w_alpha: read_f32_vec(&mut f)?,
            b_alpha: read_f32(&mut f)?,
            w_beta: read_f32_vec(&mut f)?,
            b_beta: read_f32(&mut f)?,
            rms_ffn: read_f32_vec(&mut f)?,
            w_gate: read_f32_vec(&mut f)?,
            w_up: read_f32_vec(&mut f)?,
            w_down: read_f32_vec(&mut f)?,
        });
    }
    Ok((
        tok,
        Model {
            cfg,
            tok_emb,
            layers,
            rms_final,
            w_mkb_enc,
            b_mkb_enc,
            w_mkb_dec,
            mkb_gate,
        },
        meta,
    ))
}

// ---------------------------------------------------------------------------
// Data Loading & Sequence Window Builder
// ---------------------------------------------------------------------------

fn read_lines(path: &str) -> Vec<String> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

/// Pre-encode a list of lines into a flat stream of token IDs separated by `<eos>`
/// plus per-token loss weights (`prompt_wt` on `<usr>..<bot>` tokens, `1.0` on assistant replies & prose).
fn encode_corpus(tok: &BpeTokenizer, lines: &[String], prompt_wt: f32) -> (Vec<usize>, Vec<f32>) {
    let mut ids = Vec::with_capacity(lines.len() * 48);
    let mut wts = Vec::with_capacity(lines.len() * 48);
    for line in lines {
        let seq = tok.encode(line);
        if seq.len() < 4 {
            continue;
        }
        let mut in_prompt = false;
        let has_dialog = seq.contains(&USR_ID) && seq.contains(&BOT_ID);
        for &id in &seq {
            if has_dialog {
                if id == USR_ID {
                    in_prompt = true;
                    ids.push(id);
                    wts.push(prompt_wt);
                    continue;
                } else if id == BOT_ID {
                    in_prompt = false;
                    ids.push(id);
                    wts.push(1.0);
                    continue;
                }
            }
            ids.push(id);
            wts.push(if in_prompt { prompt_wt } else { 1.0 });
        }
        if *ids.last().unwrap_or(&EOS_ID) != EOS_ID {
            ids.push(EOS_ID);
            wts.push(1.0);
        }
    }
    (ids, wts)
}

fn eval_stream(model: &Model, ids: &[usize], max_windows: usize, seq_len: usize) -> (f64, f64) {
    if ids.len() < seq_len + 2 {
        return (0.0, 1.0);
    }
    let usable = ids.len() - seq_len - 1;
    let stride = (usable / max_windows.max(1)).max(1);
    let mut loss_sum = 0.0f64;
    let mut wt_sum = 0.0f64;
    let ones = vec![1.0f32; seq_len];
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos < usable && count < max_windows {
        let inp = &ids[pos..pos + seq_len];
        let tgt = &ids[pos + 1..pos + seq_len + 1];
        let (ls, ws, _) = forward_backward_seq(model, inp, tgt, &ones, None, true);
        loss_sum += ls;
        wt_sum += ws;
        count += 1;
        pos += stride;
    }
    let avg = loss_sum / wt_sum.max(1.0);
    (avg, avg.exp())
}

// ---------------------------------------------------------------------------
// Finite-Difference Gradient Check (verifies DeltaNet, CausalAttn+RoPE, SwiGLU, MKB)
// ---------------------------------------------------------------------------

fn run_grad_check() {
    let cfg = Config::default_scaled(32, 16, 2, 8, 8);
    let mut model = Model::new(cfg.clone(), 123);
    let tokens = vec![1usize, 5, 7, 12, 3, 2, 9, 14];
    let targets = vec![5usize, 7, 12, 3, 2, 9, 14, 0];
    let wts = vec![1.0f32; 8];
    let mut g = model.zeros_like();
    let (loss0, ws, _) = forward_backward_seq(&model, &tokens, &targets, &wts, Some(&mut g), false);
    println!("grad_check base loss = {:.6} (ws={:.1})", loss0 / ws, ws);

    let eps = 1e-2f32;
    let checks: Vec<(&str, f32, fn(&mut Model) -> &mut f32)> = vec![
        ("tok_emb[5*16+3]", g.tok_emb[5 * 16 + 3], |m| &mut m.tok_emb[5 * 16 + 3]),
        ("layer0_deltanet.wq[17]", g.layers[0].wq[17], |m| &mut m.layers[0].wq[17]),
        ("layer0_deltanet.wk[11]", g.layers[0].wk[11], |m| &mut m.layers[0].wk[11]),
        ("layer0_deltanet.wv[23]", g.layers[0].wv[23], |m| &mut m.layers[0].wv[23]),
        ("layer0_deltanet.wo[9]", g.layers[0].wo[9], |m| &mut m.layers[0].wo[9]),
        ("layer0_deltanet.b_alpha", g.layers[0].b_alpha, |m| &mut m.layers[0].b_alpha),
        ("layer0_deltanet.b_beta", g.layers[0].b_beta, |m| &mut m.layers[0].b_beta),
        ("layer0_deltanet.w_gate[5]", g.layers[0].w_gate[5], |m| &mut m.layers[0].w_gate[5]),
        ("layer1_attn_rope.wq[13]", g.layers[1].wq[13], |m| &mut m.layers[1].wq[13]),
        ("layer1_attn_rope.wk[7]", g.layers[1].wk[7], |m| &mut m.layers[1].wk[7]),
        ("layer1_attn_rope.wv[19]", g.layers[1].wv[19], |m| &mut m.layers[1].wv[19]),
        ("layer1_attn_rope.wo[3]", g.layers[1].wo[3], |m| &mut m.layers[1].wo[3]),
        ("layer1_attn_rope.w_down[4]", g.layers[1].w_down[4], |m| &mut m.layers[1].w_down[4]),
        ("mkb_gate", g.mkb_gate, |m| &mut m.mkb_gate),
        ("w_mkb_enc[3]", g.w_mkb_enc[3], |m| &mut m.w_mkb_enc[3]),
        ("w_mkb_dec[3]", g.w_mkb_dec[3], |m| &mut m.w_mkb_dec[3]),
    ];

    let mut max_rel = 0.0f64;
    for (name, analytic, getter) in checks {
        let orig = *getter(&mut model);
        *getter(&mut model) = orig + eps;
        let (lp, _, _) = forward_backward_seq(&model, &tokens, &targets, &wts, None, false);
        *getter(&mut model) = orig - eps;
        let (lm, _, _) = forward_backward_seq(&model, &tokens, &targets, &wts, None, false);
        *getter(&mut model) = orig;
        let num = (lp - lm) / (2.0 * eps as f64);
        let ana = analytic as f64;
        let rel = (num - ana).abs() / (num.abs() + ana.abs() + 1e-6);
        if rel > max_rel {
            max_rel = rel;
        }
        println!(
            "  {:<28} analytic={:+.6} numeric={:+.6} rel_err={:.3e}",
            name, ana, num, rel
        );
    }
    println!("max_rel_err (f32 central diff, eps=1e-2) = {:.3e}", max_rel);
}

// ---------------------------------------------------------------------------
// Sampling & Generation
// ---------------------------------------------------------------------------

fn generate_reply(
    tok: &BpeTokenizer,
    model: &Model,
    prompt: &str,
    history: &[String],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    rep_penalty: f32,
    seed: u64,
) -> (String, Vec<usize>, Vec<i8>, Vec<(String, f32)>, f64) {
    let mut ctx_str = String::new();
    for h in history.iter().rev().take(4).rev() {
        ctx_str.push_str(h);
        ctx_str.push(' ');
    }
    ctx_str.push_str("<usr> ");
    ctx_str.push_str(prompt.trim());
    ctx_str.push_str(" <bot>");

    let mut ctx = tok.encode(&ctx_str);
    let max_ctx = model.cfg.seq_len;
    if ctx.len() > max_ctx {
        ctx = ctx[ctx.len() - max_ctx..].to_vec();
    }

    let mut rng = Rng::new(seed);
    let mut generated = Vec::new();
    let mut last_bits = vec![0i8; model.cfg.mkb_dim];
    let mut top_next = Vec::new();
    let t0 = Instant::now();

    for step in 0..max_new {
        let slice_start = ctx.len().saturating_sub(max_ctx);
        let (mut logits, bits) = forward_infer(model, &ctx[slice_start..]);
        if step == 0 {
            last_bits = bits.clone();
            // Capture top-5 next tokens from initial prompt distribution
            let mut mx = f32::NEG_INFINITY;
            for &l in &logits {
                if l > mx {
                    mx = l;
                }
            }
            let sum_e: f32 = logits.iter().map(|&l| (l - mx).exp()).sum();
            let mut pairs: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (i, (l - mx).exp() / sum_e))
                .collect();
            pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (id, p) in pairs.into_iter().take(5) {
                top_next.push((tok.token_display(id), p));
            }
        } else {
            last_bits = bits;
        }

        // Mild repetition penalty over generated tokens (excluding whitespace/common punctuation)
        if rep_penalty > 1.0 {
            for &gt in &generated {
                if logits[gt] > 0.0 {
                    logits[gt] /= rep_penalty;
                } else {
                    logits[gt] *= rep_penalty;
                }
            }
        }
        // Prevent immediately emitting <bot> inside reply
        logits[BOT_ID] = f32::NEG_INFINITY;
        // Avoid premature empty reply on token 0
        if step < 2 {
            logits[EOS_ID] = f32::NEG_INFINITY;
            logits[USR_ID] = f32::NEG_INFINITY;
        }

        let next_id = if temperature <= 0.05 {
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                if l > bv {
                    bv = l;
                    best = i;
                }
            }
            best
        } else {
            let scaled: Vec<(usize, f32)> = logits
                .iter()
                .enumerate()
                .filter(|(_, &l)| l.is_finite())
                .map(|(i, &l)| (i, l / temperature))
                .collect();
            let mut sorted = scaled;
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let k = top_k.max(1).min(sorted.len());
            sorted.truncate(k);
            let mx = sorted[0].1;
            let probs: Vec<(usize, f32)> = sorted.into_iter().map(|(i, l)| (i, (l - mx).exp())).collect();
            let sum_p: f32 = probs.iter().map(|x| x.1).sum();
            let r = rng.next_f64() as f32 * sum_p;
            let mut acc = 0.0f32;
            let mut chosen = probs[0].0;
            for (id, p) in &probs {
                acc += *p;
                if acc >= r {
                    chosen = *id;
                    break;
                }
            }
            chosen
        };

        if next_id == EOS_ID || next_id == USR_ID {
            break;
        }
        generated.push(next_id);
        ctx.push(next_id);
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let tok_per_sec = generated.len() as f64 / elapsed;
    let reply = tok.decode_chat(&generated);
    (reply, generated, last_bits, top_next, tok_per_sec)
}

fn bits_to_hex(bits: &[i8]) -> String {
    let mut s = String::new();
    for chunk in bits.chunks(4) {
        let mut nib = 0u8;
        for (i, &b) in chunk.iter().enumerate() {
            if b > 0 {
                nib |= 1 << (3 - i);
            }
        }
        s.push_str(&format!("{:x}", nib));
    }
    s
}

// ---------------------------------------------------------------------------
// CLI Argument Parsing & Main
// ---------------------------------------------------------------------------

fn get_arg(args: &[String], key: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == key && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if has_flag(&args, "--grad-check") {
        run_grad_check();
        return;
    }

    let mode = get_arg(&args, "--mode", "status");
    let ckpt = get_arg(&args, "--ckpt", "data/checkpoints/hybrid_mkb_bpe.bin");

    match mode.as_str() {
        "train" => {
            let train_path = get_arg(&args, "--train", "data/corpus_train.txt");
            let val_path = get_arg(&args, "--val", "data/corpus_val.txt");
            let val_id_f_path = get_arg(&args, "--val-id-formal", "data/corpus_val_id_formal.txt");
            let val_id_s_path = get_arg(&args, "--val-id-slang", "data/corpus_val_id_slang.txt");
            let val_en_path = get_arg(&args, "--val-en", "data/corpus_val_en.txt");
            let log_path = get_arg(&args, "--log", "data/bpe_train_log.json");

            let resume = has_flag(&args, "--resume");
            let vocab_size: usize = get_arg(&args, "--vocab-size", "768").parse().unwrap_or(768);
            let d_model: usize = get_arg(&args, "--dim", "96").parse().unwrap_or(96);
            let n_layers: usize = get_arg(&args, "--layers", "3").parse().unwrap_or(3);
            let seq_len: usize = get_arg(&args, "--seq-len", "64").parse().unwrap_or(64);
            let mkb_dim: usize = get_arg(&args, "--mkb-dim", "64").parse().unwrap_or(64);
            let steps: usize = get_arg(&args, "--steps", "320").parse().unwrap_or(320);
            let batch_size: usize = get_arg(&args, "--batch", "8").parse().unwrap_or(8);
            let lr: f32 = get_arg(&args, "--lr", "0.004").parse().unwrap_or(0.004);
            let min_lr: f32 = get_arg(&args, "--min-lr", "0.0005").parse().unwrap_or(0.0005);
            let wd: f32 = get_arg(&args, "--wd", "0.01").parse().unwrap_or(0.01);
            let prompt_wt: f32 = get_arg(&args, "--prompt-wt", "0.35").parse().unwrap_or(0.35);
            let eval_every: usize = get_arg(&args, "--eval-every", "40").parse().unwrap_or(40);
            let seed: u64 = get_arg(&args, "--seed", "2026").parse().unwrap_or(2026);
            let threads_req: usize = get_arg(&args, "--threads", "4").parse().unwrap_or(4);
            let n_threads = threads_req.max(1).min(batch_size.max(1));

            let train_lines = read_lines(&train_path);
            let val_lines = read_lines(&val_path);
            let val_id_f_lines = read_lines(&val_id_f_path);
            let val_id_s_lines = read_lines(&val_id_s_path);
            let val_en_lines = read_lines(&val_en_path);
            assert!(!train_lines.is_empty(), "Train corpus empty: {}", train_path);

            let (tok, mut model, mut meta) = if resume && std::path::Path::new(&ckpt).exists() {
                let loaded = load_checkpoint(&ckpt).expect("Failed to resume checkpoint");
                println!(
                    "Resumed {} | step={} tokens_seen={} best_val_loss={:.4}",
                    ckpt, loaded.2.total_steps, loaded.2.total_tokens_seen, loaded.2.best_val_loss
                );
                loaded
            } else {
                let t_bpe = Instant::now();
                let tok = BpeTokenizer::train(&train_lines, vocab_size, 18000);
                tok.self_test();
                println!(
                    "Trained Byte-BPE vocab={} ({} merges) in {:.2}s — roundtrip self-test PASS (0 <unk>)",
                    tok.vocab_size,
                    tok.merges.len(),
                    t_bpe.elapsed().as_secs_f64()
                );
                let cfg = Config::default_scaled(tok.vocab_size, d_model, n_layers, seq_len, mkb_dim);
                let model = Model::new(cfg, seed);
                let meta = TrainMeta {
                    total_steps: 0,
                    total_tokens_seen: 0,
                    best_val_loss: f64::INFINITY,
                    last_train_loss: 0.0,
                    last_val_loss: 0.0,
                    last_val_id_formal: 0.0,
                    last_val_id_slang: 0.0,
                    last_val_en: 0.0,
                    last_tok_per_sec: 0.0,
                    last_mkb_balance: 0.5,
                };
                (tok, model, meta)
            };

            let seq_len_use = model.cfg.seq_len;
            let (tr_ids, tr_wts) = encode_corpus(&tok, &train_lines, prompt_wt);
            let (va_ids, _) = encode_corpus(&tok, &val_lines, 1.0);
            let (vf_ids, _) = encode_corpus(&tok, &val_id_f_lines, 1.0);
            let (vs_ids, _) = encode_corpus(&tok, &val_id_s_lines, 1.0);
            let (ve_ids, _) = encode_corpus(&tok, &val_en_lines, 1.0);

            let num_params = model.num_params();
            println!(
                "Model: params={} | V={} d={} h={} L={} mkb={} seq={} | train_toks={} val_toks={} | threads={}",
                num_params,
                model.cfg.vocab_size,
                model.cfg.d_model,
                model.cfg.n_heads,
                model.cfg.n_layers,
                model.cfg.mkb_dim,
                seq_len_use,
                tr_ids.len(),
                va_ids.len(),
                n_threads
            );

            let mut opt = AdamW::new(&model);
            let mut rng = Rng::new(seed ^ (meta.total_steps as u64).wrapping_mul(0x9e3779b9));
            let usable = tr_ids.len().saturating_sub(seq_len_use + 2);
            assert!(usable > 0, "Train token stream too short");

            let warmup = (steps / 12).max(10).min(40);
            let mut history: Vec<String> = Vec::new();
            let t_start = Instant::now();
            let mut toks_this_run = 0u64;
            let mut recent_loss = 0.0f64;
            let mut recent_n = 0usize;
            let mut recent_bal = 0.0f64;

            for s in 1..=steps {
                let cur_lr = if s <= warmup {
                    lr * (s as f32 / warmup as f32)
                } else {
                    let prog = (s - warmup) as f32 / (steps - warmup).max(1) as f32;
                    min_lr + 0.5 * (lr - min_lr) * (1.0 + (std::f32::consts::PI * prog).cos())
                };

                let mut starts = Vec::with_capacity(batch_size);
                for _ in 0..batch_size {
                    let pos = (rng.next_u64() as usize) % usable;
                    starts.push(pos);
                }

                // Multi-threaded gradient accumulation using std::thread::scope
                let chunk_sz = (batch_size + n_threads - 1) / n_threads;
                let model_ref = &model;
                let tr_ids_ref = &tr_ids;
                let tr_wts_ref = &tr_wts;

                let partials: Vec<(Model, f64, f64, f64, usize)> = std::thread::scope(|scope| {
                    let handles: Vec<_> = starts
                        .chunks(chunk_sz)
                        .map(|chunk| {
                            scope.spawn(move || {
                                let mut lg = model_ref.zeros_like();
                                let mut ls = 0.0f64;
                                let mut ws = 0.0f64;
                                let mut bf = 0.0f64;
                                let mut n = 0usize;
                                for &pos in chunk {
                                    let inp = &tr_ids_ref[pos..pos + seq_len_use];
                                    let tgt = &tr_ids_ref[pos + 1..pos + seq_len_use + 1];
                                    let wt = &tr_wts_ref[pos + 1..pos + seq_len_use + 1];
                                    let (l1, w1, b1) = forward_backward_seq(model_ref, inp, tgt, wt, Some(&mut lg), true);
                                    ls += l1;
                                    ws += w1;
                                    bf += b1;
                                    n += 1;
                                }
                                (lg, ls, ws, bf, n)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });

                let mut total_g = model.zeros_like();
                let mut ls = 0.0f64;
                let mut ws = 0.0f64;
                let mut bf = 0.0f64;
                let mut bn = 0usize;
                for (pg, pl, pw, pb, pn) in partials {
                    total_g.add_assign(&pg);
                    ls += pl;
                    ws += pw;
                    bf += pb;
                    bn += pn;
                }

                let norm_div = 1.0 / ws.max(1.0) as f32;
                total_g.scale(norm_div);
                let gnorm = total_g.grad_norm_sq().sqrt();
                if gnorm > 1.0 {
                    total_g.scale((1.0 / gnorm) as f32);
                }

                opt.step_model(&mut model, &total_g, cur_lr, wd);
                meta.total_steps += 1;
                let step_toks = (batch_size * seq_len_use) as u64;
                meta.total_tokens_seen += step_toks;
                toks_this_run += step_toks;

                let step_loss = ls / ws.max(1.0);
                recent_loss += step_loss;
                recent_bal += bf / bn.max(1) as f64;
                recent_n += 1;

                if s == 1 || s % eval_every == 0 || s == steps {
                    let tr_avg = recent_loss / recent_n.max(1) as f64;
                    let bal_avg = recent_bal / recent_n.max(1) as f64;
                    recent_loss = 0.0;
                    recent_bal = 0.0;
                    recent_n = 0;

                    let (va_loss, va_ppl) = eval_stream(&model, &va_ids, 24, seq_len_use);
                    let (vf_loss, _) = eval_stream(&model, &vf_ids, 12, seq_len_use);
                    let (vs_loss, _) = eval_stream(&model, &vs_ids, 12, seq_len_use);
                    let (ve_loss, _) = eval_stream(&model, &ve_ids, 12, seq_len_use);
                    let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
                    let tps = toks_this_run as f64 / elapsed;

                    meta.last_train_loss = tr_avg;
                    meta.last_val_loss = va_loss;
                    meta.last_val_id_formal = vf_loss;
                    meta.last_val_id_slang = vs_loss;
                    meta.last_val_en = ve_loss;
                    meta.last_tok_per_sec = tps;
                    meta.last_mkb_balance = bal_avg;

                    let improved = va_loss < meta.best_val_loss;
                    if improved {
                        meta.best_val_loss = va_loss;
                        save_checkpoint(&ckpt, &tok, &model, &meta).expect("Failed to save checkpoint");
                    }

                    println!(
                        "step {:4}/{:<4} (tot {:4}) | lr={:.5} | tr={:.3} | val={:.3} (ppl={:.1}) [id_f={:.3} id_s={:.3} en={:.3}] | bal={:.3} | {:.0} tok/s{}",
                        s, steps, meta.total_steps, cur_lr, tr_avg, va_loss, va_ppl, vf_loss, vs_loss, ve_loss, bal_avg, tps,
                        if improved { " *" } else { "" }
                    );

                    history.push(format!(
                        "{{\"step\":{},\"totalStep\":{},\"lr\":{:.6},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2},\"valIdFormal\":{:.4},\"valIdSlang\":{:.4},\"valEn\":{:.4},\"mkbBalance\":{:.4},\"tokPerSec\":{:.1}}}",
                        s, meta.total_steps, cur_lr, tr_avg, va_loss, va_ppl, vf_loss, vs_loss, ve_loss, bal_avg, tps
                    ));
                }
            }

            // Always run qualitative multilingual probes on best saved checkpoint
            let (btok, bmod, bmeta) = load_checkpoint(&ckpt).expect("Failed to reload best ckpt");
            let probes = [
                ("id_formal", "Jelaskan apa itu kecerdasan buatan."),
                ("id_greeting", "Halo, apa kabar?"),
                ("id_slang", "bro gw capek banget hari ini, saran dong"),
                ("id_slang_dict", "apa arti kata gaul bgt?"),
                ("id_mkb", "Apa itu MKB?"),
                ("id_ood", "kamu suka makan pisang goreng tidak?"),
                ("en", "Hello, what is artificial intelligence?"),
            ];
            let mut probe_json = Vec::new();
            println!("=== Qualitative Probes (Best Checkpoint val={:.3}, ppl={:.1}) ===", bmeta.best_val_loss, bmeta.best_val_loss.exp());
            for (tag, p) in probes {
                let (rep, gids, bits, _, d_tps) = generate_reply(&btok, &bmod, p, &[], 36, 0.72, 24, 1.15, 42);
                println!("  [{}] Q: {} -> A: {} ({} toks, {:.0} tok/s)", tag, p, rep, gids.len(), d_tps);
                probe_json.push(format!(
                    "{{\"tag\":\"{}\",\"prompt\":\"{}\",\"reply\":\"{}\",\"tokens\":{},\"decodeTokPerSec\":{:.1},\"mkbHex\":\"{}\"}}",
                    tag,
                    json_escape(p),
                    json_escape(&rep),
                    gids.len(),
                    d_tps,
                    bits_to_hex(&bits)
                ));
            }

            let log_str = format!(
                "{{\n  \"modelId\": \"hybrid-mkb-bpe\",\n  \"ckptPath\": \"{}\",\n  \"trainCorpus\": \"{}\",\n  \"resume\": {},\n  \"params\": {},\n  \"vocabSize\": {},\n  \"dModel\": {},\n  \"nHeads\": {},\n  \"nLayers\": {},\n  \"mkbDim\": {},\n  \"seqLen\": {},\n  \"totalSteps\": {},\n  \"totalTokensSeen\": {},\n  \"bestValLoss\": {:.4},\n  \"bestValPpl\": {:.2},\n  \"lastValIdFormal\": {:.4},\n  \"lastValIdSlang\": {:.4},\n  \"lastValEn\": {:.4},\n  \"lastMkbBalance\": {:.4},\n  \"trainTokPerSec\": {:.1},\n  \"unkCount\": 0,\n  \"history\": [{}],\n  \"probes\": [{}]\n}}\n",
                json_escape(&ckpt),
                json_escape(&train_path),
                resume,
                bmod.num_params(),
                bmod.cfg.vocab_size,
                bmod.cfg.d_model,
                bmod.cfg.n_heads,
                bmod.cfg.n_layers,
                bmod.cfg.mkb_dim,
                bmod.cfg.seq_len,
                bmeta.total_steps,
                bmeta.total_tokens_seen,
                bmeta.best_val_loss,
                bmeta.best_val_loss.exp(),
                bmeta.last_val_id_formal,
                bmeta.last_val_id_slang,
                bmeta.last_val_en,
                bmeta.last_mkb_balance,
                bmeta.last_tok_per_sec,
                history.join(","),
                probe_json.join(",")
            );
            fs::write(&log_path, log_str).expect("Failed to write training log");
            println!("Saved log -> {} & best checkpoint -> {}", log_path, ckpt);
        }

        "eval" => {
            let (tok, model, meta) = load_checkpoint(&ckpt).expect("Failed to load checkpoint");
            let val_path = get_arg(&args, "--val", "data/corpus_val.txt");
            let vf_path = get_arg(&args, "--val-id-formal", "data/corpus_val_id_formal.txt");
            let vs_path = get_arg(&args, "--val-id-slang", "data/corpus_val_id_slang.txt");
            let ve_path = get_arg(&args, "--val-en", "data/corpus_val_en.txt");
            let (va_l, va_p) = eval_stream(&model, &encode_corpus(&tok, &read_lines(&val_path), 1.0).0, 48, model.cfg.seq_len);
            let (vf_l, vf_p) = eval_stream(&model, &encode_corpus(&tok, &read_lines(&vf_path), 1.0).0, 24, model.cfg.seq_len);
            let (vs_l, vs_p) = eval_stream(&model, &encode_corpus(&tok, &read_lines(&vs_path), 1.0).0, 24, model.cfg.seq_len);
            let (ve_l, ve_p) = eval_stream(&model, &encode_corpus(&tok, &read_lines(&ve_path), 1.0).0, 24, model.cfg.seq_len);
            println!(
                "{{\"params\":{},\"vocabSize\":{},\"totalSteps\":{},\"valLoss\":{:.4},\"valPpl\":{:.2},\"idFormalLoss\":{:.4},\"idFormalPpl\":{:.2},\"idSlangLoss\":{:.4},\"idSlangPpl\":{:.2},\"enLoss\":{:.4},\"enPpl\":{:.2},\"bestValLoss\":{:.4}}}",
                model.num_params(),
                model.cfg.vocab_size,
                meta.total_steps,
                va_l, va_p, vf_l, vf_p, vs_l, vs_p, ve_l, ve_p, meta.best_val_loss
            );
        }

        "status" => {
            if !std::path::Path::new(&ckpt).exists() {
                println!("{{\"ready\":false,\"modelId\":\"hybrid-mkb-bpe\"}}");
                return;
            }
            let file_bytes = fs::metadata(&ckpt).map(|m| m.len()).unwrap_or(0);
            let (tok, model, meta) = load_checkpoint(&ckpt).expect("Failed to load checkpoint");
            let est_int4 = (model.num_params() / 2) + tok.merges.len() * 4;
            println!(
                "{{\"ready\":true,\"modelId\":\"hybrid-mkb-bpe\",\"tokenizer\":\"byte-bpe\",\"ckptBytes\":{},\"estInt4Bytes\":{},\"params\":{},\"vocabSize\":{},\"dModel\":{},\"nHeads\":{},\"nLayers\":{},\"mkbDim\":{},\"seqLen\":{},\"totalSteps\":{},\"totalTokensSeen\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2},\"bestValLoss\":{:.4},\"bestValPpl\":{:.2},\"valIdFormal\":{:.4},\"valIdSlang\":{:.4},\"valEn\":{:.4},\"mkbBalance\":{:.4},\"trainTokPerSec\":{:.1},\"unkRate\":0.0}}",
                file_bytes,
                est_int4,
                model.num_params(),
                model.cfg.vocab_size,
                model.cfg.d_model,
                model.cfg.n_heads,
                model.cfg.n_layers,
                model.cfg.mkb_dim,
                model.cfg.seq_len,
                meta.total_steps,
                meta.total_tokens_seen,
                meta.last_train_loss,
                meta.last_val_loss,
                meta.last_val_loss.exp(),
                meta.best_val_loss,
                meta.best_val_loss.exp(),
                meta.last_val_id_formal,
                meta.last_val_id_slang,
                meta.last_val_en,
                meta.last_mkb_balance,
                meta.last_tok_per_sec
            );
        }

        "chat" => {
            let prompt = get_arg(&args, "--prompt", "Halo");
            let max_new: usize = get_arg(&args, "--max-new", "48").parse().unwrap_or(48);
            let temperature: f32 = get_arg(&args, "--temp", "0.72").parse().unwrap_or(0.72);
            let top_k: usize = get_arg(&args, "--top-k", "24").parse().unwrap_or(24);
            let rep_penalty: f32 = get_arg(&args, "--rep", "1.15").parse().unwrap_or(1.15);
            let seed: u64 = get_arg(&args, "--seed", "0").parse().unwrap_or(0);
            let actual_seed = if seed == 0 {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(1337)
            } else {
                seed
            };
            let hist_raw = get_arg(&args, "--history", "");
            let history: Vec<String> = if hist_raw.is_empty() {
                Vec::new()
            } else {
                hist_raw.split("|||").map(|s| s.to_string()).collect()
            };

            let (tok, model, _meta) = load_checkpoint(&ckpt).expect("Failed to load checkpoint");
            let prompt_ids = tok.encode(&prompt);
            let prompt_toks: Vec<String> = prompt_ids
                .iter()
                .map(|&id| format!("\"{}\"", json_escape(&tok.token_display(id))))
                .collect();
            let (reply, gen_ids, bits, top_next, d_tps) =
                generate_reply(&tok, &model, &prompt, &history, max_new, temperature, top_k, rep_penalty, actual_seed);
            let bit_str: String = bits.iter().map(|&b| if b > 0 { '1' } else { '0' }).collect();
            let top_json: Vec<String> = top_next
                .iter()
                .map(|(t, p)| format!("{{\"token\":\"{}\",\"prob\":{:.4}}}", json_escape(t), p))
                .collect();
            println!(
                "{{\"modelId\":\"hybrid-mkb-bpe\",\"reply\":\"{}\",\"promptTokens\":[{}],\"generatedCount\":{},\"unkCount\":0,\"decodeTokPerSec\":{:.1},\"mkbHex\":\"{}\",\"mkbBits\":\"{}\",\"topNext\":[{}]}}",
                json_escape(&reply),
                prompt_toks.join(","),
                gen_ids.len(),
                d_tps,
                bits_to_hex(&bits),
                bit_str,
                top_json.join(",")
            );
        }

        _ => {
            eprintln!("Unknown --mode {}", mode);
            std::process::exit(1);
        }
    }
}
