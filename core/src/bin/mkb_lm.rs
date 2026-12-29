//! Standalone Conversational Hybrid DeltaNet + Causal Attention + MKB Language Model.
//! Pure Rust from scratch: zero templates, zero regex canned replies, zero external APIs.
//!
//! Features:
//! - Learned word/punctuation tokenizer (serialized inside checkpoint)
//! - Weight-tied embeddings (`lm_head = tok_emb^T`)
//! - Layer 0: Gated DeltaNet fast-weight recurrence (O(1) decode state)
//! - Layer 1: Causal Softmax Attention (exact in-context retrieval)
//! - Differentiable MKB Bipolar Bottleneck (128-bit STE code `{-1, +1}`)
//! - Real binary checkpoint save/load (`MKB1` format)
//! - Held-out validation split + real perplexity + multi-turn temperature/top-k sampling
//! - Token-level probability inspection & active MKB binary code export

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::time::Instant;

use mkb_lab_core::{json_escape, Rng};

const MAGIC: &[u8; 4] = b"MKB1";

// ---------------------------------------------------------------------------
// Tokenizer (clean lowercase punctuation-aware whitespace tokenizer)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Tokenizer {
    id_to_tok: Vec<String>,
    tok_to_id: HashMap<String, usize>,
    unk_id: usize,
    usr_id: usize,
    bot_id: usize,
    eos_id: usize,
}

impl Tokenizer {
    fn tokenize_raw(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut buf = String::new();
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '<' {
                if !buf.is_empty() {
                    out.push(buf.to_lowercase());
                    buf.clear();
                }
                let mut tag = String::from("<");
                while let Some(tc) = chars.next() {
                    tag.push(tc);
                    if tc == '>' {
                        break;
                    }
                }
                out.push(tag.to_lowercase());
            } else if ch.is_whitespace() {
                if !buf.is_empty() {
                    out.push(buf.to_lowercase());
                    buf.clear();
                }
            } else if matches!(ch, ',' | '.' | '?' | '!' | ';' | ':' | '(' | ')') {
                if !buf.is_empty() {
                    out.push(buf.to_lowercase());
                    buf.clear();
                }
                out.push(ch.to_string());
            } else {
                buf.push(ch);
            }
        }
        if !buf.is_empty() {
            out.push(buf.to_lowercase());
        }
        out
    }

    fn from_corpus(lines: &[String]) -> Self {
        let specials = ["<unk>", "<usr>", "<bot>", "<eos>"];
        let mut id_to_tok: Vec<String> = specials.iter().map(|s| s.to_string()).collect();
        let mut tok_to_id: HashMap<String, usize> = HashMap::new();
        for (i, s) in id_to_tok.iter().enumerate() {
            tok_to_id.insert(s.clone(), i);
        }
        for line in lines {
            for t in Self::tokenize_raw(line) {
                if !tok_to_id.contains_key(&t) {
                    let id = id_to_tok.len();
                    tok_to_id.insert(t.clone(), id);
                    id_to_tok.push(t);
                }
            }
        }
        Self {
            unk_id: 0,
            usr_id: 1,
            bot_id: 2,
            eos_id: 3,
            id_to_tok,
            tok_to_id,
        }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        Self::tokenize_raw(text)
            .into_iter()
            .map(|t| *self.tok_to_id.get(&t).unwrap_or(&self.unk_id))
            .collect()
    }

    fn decode_tokens(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            let tok = self.id_to_tok.get(id).map(|s| s.as_str()).unwrap_or("<unk>");
            if tok == "<eos>" || tok == "<usr>" || tok == "<bot>" {
                continue;
            }
            if matches!(tok, "," | "." | "?" | "!" | ";" | ":") {
                out.push_str(tok);
            } else {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(tok);
            }
        }
        out
    }

    fn vocab_size(&self) -> usize {
        self.id_to_tok.len()
    }
}

// ---------------------------------------------------------------------------
// Fast f32 Param & AdamW
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Param {
    data: Vec<f32>,
    grad: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Param {
    fn normal(len: usize, std: f32, rng: &mut Rng) -> Self {
        let data = (0..len).map(|_| rng.next_normal() as f32 * std).collect();
        Self {
            data,
            grad: vec![0.0; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn constant(len: usize, val: f32) -> Self {
        Self {
            data: vec![val; len],
            grad: vec![0.0; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    fn adamw(&mut self, lr: f32, wd: f32, b1: f32, b2: f32, eps: f32, step: usize) {
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);
        for i in 0..self.data.len() {
            let g = self.grad[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            self.data[i] -= lr * (mh / (vh.sqrt() + eps) + wd * self.data[i]);
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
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
    s + x * s * (1.0 - s)
}

struct RmsCache {
    x: Vec<f32>,
    inv: Vec<f32>,
    xn: Vec<f32>,
}

fn rms_fwd(x: &[f32], gamma: &[f32], t: usize, d: usize) -> (Vec<f32>, RmsCache) {
    let eps = 1e-5f32;
    let mut out = vec![0.0; t * d];
    let mut inv = vec![0.0; t];
    let mut xn = vec![0.0; t * d];
    for r in 0..t {
        let off = r * d;
        let mut ss = 0.0f32;
        for c in 0..d {
            let v = x[off + c];
            ss += v * v;
        }
        let iv = 1.0 / (ss / d as f32 + eps).sqrt();
        inv[r] = iv;
        for c in 0..d {
            let n = x[off + c] * iv;
            xn[off + c] = n;
            out[off + c] = n * gamma[c];
        }
    }
    (out, RmsCache { x: x.to_vec(), inv, xn })
}

fn rms_bwd(dy: &[f32], gamma: &[f32], dg: &mut [f32], cache: &RmsCache, t: usize, d: usize) -> Vec<f32> {
    let mut dx = vec![0.0; t * d];
    for r in 0..t {
        let off = r * d;
        let mut dot = 0.0f32;
        for c in 0..d {
            dg[c] += dy[off + c] * cache.xn[off + c];
            dot += dy[off + c] * gamma[c] * cache.x[off + c];
        }
        let iv = cache.inv[r];
        let coeff = (dot * iv * iv) / d as f32;
        for c in 0..d {
            dx[off + c] = iv * (dy[off + c] * gamma[c] - cache.x[off + c] * coeff);
        }
    }
    dx
}

fn mm_fwd(x: &[f32], w: &[f32], t: usize, inp: usize, out_d: usize) -> Vec<f32> {
    let mut y = vec![0.0; t * out_d];
    for r in 0..t {
        let y_off = r * out_d;
        for k in 0..inp {
            let xv = x[r * inp + k];
            let w_off = k * out_d;
            for c in 0..out_d {
                y[y_off + c] += xv * w[w_off + c];
            }
        }
    }
    y
}

fn mm_bwd(x: &[f32], w: &[f32], dy: &[f32], dx: &mut [f32], dw: &mut [f32], t: usize, inp: usize, out_d: usize) {
    for r in 0..t {
        let y_off = r * out_d;
        for k in 0..inp {
            let xv = x[r * inp + k];
            let w_off = k * out_d;
            let mut sum = 0.0f32;
            for c in 0..out_d {
                let dyg = dy[y_off + c];
                dw[w_off + c] += xv * dyg;
                sum += dyg * w[w_off + c];
            }
            dx[r * inp + k] += sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Hybrid DeltaNet + Causal Attention + MKB Bottleneck Language Model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mixer {
    DeltaNet,
    Attention,
}

struct Block {
    mixer: Mixer,
    rms1: Param,
    wq: Param,
    wk: Param,
    wv: Param,
    wo: Param,
    w_alpha: Param,
    b_alpha: Param,
    w_beta: Param,
    b_beta: Param,
    rms2: Param,
    w1: Param,
    w2: Param,
}

impl Block {
    fn new(mixer: Mixer, d: usize, ff: usize, rng: &mut Rng) -> Self {
        let std = (1.0 / (d as f32).sqrt()) * 0.7;
        Self {
            mixer,
            rms1: Param::constant(d, 1.0),
            wq: Param::normal(d * d, std, rng),
            wk: Param::normal(d * d, std, rng),
            wv: Param::normal(d * d, std, rng),
            wo: Param::normal(d * d, std * 0.7, rng),
            w_alpha: Param::normal(d, if mixer == Mixer::DeltaNet { 0.08 } else { 0.0 }, rng),
            b_alpha: Param::constant(1, if mixer == Mixer::DeltaNet { 2.1 } else { 0.0 }),
            w_beta: Param::normal(d, if mixer == Mixer::DeltaNet { 0.08 } else { 0.0 }, rng),
            b_beta: Param::constant(1, 0.0),
            rms2: Param::constant(d, 1.0),
            w1: Param::normal(d * ff, std, rng),
            w2: Param::normal(ff * d, (1.0 / (ff as f32).sqrt()) * 0.6, rng),
        }
    }

    fn for_each_mut(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.rms1);
        f(&mut self.wq);
        f(&mut self.wk);
        f(&mut self.wv);
        f(&mut self.wo);
        if self.mixer == Mixer::DeltaNet {
            f(&mut self.w_alpha);
            f(&mut self.b_alpha);
            f(&mut self.w_beta);
            f(&mut self.b_beta);
        }
        f(&mut self.rms2);
        f(&mut self.w1);
        f(&mut self.w2);
    }

    fn param_count(&self) -> usize {
        let mut n = self.rms1.data.len()
            + self.wq.data.len()
            + self.wk.data.len()
            + self.wv.data.len()
            + self.wo.data.len()
            + self.rms2.data.len()
            + self.w1.data.len()
            + self.w2.data.len();
        if self.mixer == Mixer::DeltaNet {
            n += self.w_alpha.data.len() + 1 + self.w_beta.data.len() + 1;
        }
        n
    }
}

struct BlockCache {
    rms1: RmsCache,
    xn1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_probs: Vec<f32>,
    k_norm: Vec<f32>,
    k_inv: Vec<f32>,
    alphas: Vec<f32>,
    betas: Vec<f32>,
    states: Vec<Vec<f32>>,
    s_pred: Vec<Vec<f32>>,
    mixer_out: Vec<f32>,
    rms2: RmsCache,
    xn2: Vec<f32>,
    h_pre: Vec<f32>,
    h_act: Vec<f32>,
}

struct HybridMkbLm {
    vocab: usize,
    d: usize,
    ff: usize,
    max_seq: usize,
    mkb_dim: usize,
    tok_emb: Param, // [vocab, d] (weight-tied with output LM head!)
    pos_emb: Param, // [max_seq, d]
    blocks: Vec<Block>,
    w_mkb_enc: Param, // [d, mkb_dim]
    w_mkb_dec: Param, // [mkb_dim, d]
    mkb_gate: Param,  // [1]
    rms_f: Param,
}

struct FwdCache {
    tokens: Vec<usize>,
    block_caches: Vec<BlockCache>,
    x_pre_mkb: Vec<f32>,
    mkb_soft: Vec<f32>,
    mkb_bin: Vec<f32>,
    mkb_dec: Vec<f32>,
    rms_f: RmsCache,
    xf: Vec<f32>,
    probs: Vec<f32>,
}

impl HybridMkbLm {
    fn new(vocab: usize, d: usize, ff: usize, max_seq: usize, mkb_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let blocks = vec![
            Block::new(Mixer::DeltaNet, d, ff, &mut rng),
            Block::new(Mixer::Attention, d, ff, &mut rng),
        ];
        Self {
            vocab,
            d,
            ff,
            max_seq,
            mkb_dim,
            tok_emb: Param::normal(vocab * d, 0.25, &mut rng),
            pos_emb: Param::normal(max_seq * d, 0.05, &mut rng),
            blocks,
            w_mkb_enc: Param::normal(d * mkb_dim, 1.0 / (d as f32).sqrt(), &mut rng),
            w_mkb_dec: Param::normal(mkb_dim * d, 0.3 / (mkb_dim as f32).sqrt(), &mut rng),
            mkb_gate: Param::constant(1, 0.30),
            rms_f: Param::constant(d, 1.0),
        }
    }

    fn param_count(&self) -> usize {
        self.tok_emb.data.len()
            + self.pos_emb.data.len()
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
            + self.w_mkb_enc.data.len()
            + self.w_mkb_dec.data.len()
            + self.mkb_gate.data.len()
            + self.rms_f.data.len()
    }

    fn for_each_mut(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.tok_emb);
        f(&mut self.pos_emb);
        for b in &mut self.blocks {
            b.for_each_mut(&mut f);
        }
        f(&mut self.w_mkb_enc);
        f(&mut self.w_mkb_dec);
        f(&mut self.mkb_gate);
        f(&mut self.rms_f);
    }

    fn zero_grad(&mut self) {
        self.for_each_mut(|p| p.zero_grad());
    }

    fn adamw_step(&mut self, lr: f32, wd: f32, step: usize) {
        let mut sq = 0.0f32;
        self.for_each_mut(|p| {
            for &g in &p.grad {
                sq += g * g;
            }
        });
        let norm = sq.sqrt();
        if norm > 1.5 {
            let s = 1.5 / (norm + 1e-8);
            self.for_each_mut(|p| {
                for g in &mut p.grad {
                    *g *= s;
                }
            });
        }
        self.for_each_mut(|p| p.adamw(lr, wd, 0.9, 0.98, 1e-8, step));
    }

    fn forward(&self, tokens: &[usize], targets: &[usize], mask: &[bool], label_smooth: f32) -> (f32, usize, FwdCache) {
        let t = tokens.len();
        let d = self.d;
        let ff = self.ff;
        let v = self.vocab;

        let mut x = vec![0.0f32; t * d];
        for r in 0..t {
            let tok = tokens[r];
            let pos = r.min(self.max_seq - 1);
            for c in 0..d {
                x[r * d + c] = self.tok_emb.data[tok * d + c] + self.pos_emb.data[pos * d + c];
            }
        }

        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (xn1, rms1_c) = rms_fwd(&x, &blk.rms1.data, t, d);
            let q = mm_fwd(&xn1, &blk.wq.data, t, d, d);
            let k = mm_fwd(&xn1, &blk.wk.data, t, d, d);
            let v_proj = mm_fwd(&xn1, &blk.wv.data, t, d, d);

            let mut mixer_out = vec![0.0f32; t * d];
            let mut attn_probs = Vec::new();
            let mut k_norm = Vec::new();
            let mut k_inv = Vec::new();
            let mut alphas = Vec::new();
            let mut betas = Vec::new();
            let mut states = Vec::new();
            let mut s_pred = Vec::new();

            match blk.mixer {
                Mixer::Attention => {
                    let scale = 1.0 / (d as f32).sqrt();
                    attn_probs = vec![0.0f32; t * t];
                    for i in 0..t {
                        let mut mx = f32::NEG_INFINITY;
                        let mut sc = vec![0.0f32; i + 1];
                        for j in 0..=i {
                            let mut dot = 0.0f32;
                            for c in 0..d {
                                dot += q[i * d + c] * k[j * d + c];
                            }
                            let val = dot * scale;
                            sc[j] = val;
                            if val > mx {
                                mx = val;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for j in 0..=i {
                            let e = (sc[j] - mx).exp();
                            sc[j] = e;
                            sum_e += e;
                        }
                        for j in 0..=i {
                            let p = sc[j] / sum_e;
                            attn_probs[i * t + j] = p;
                            for c in 0..d {
                                mixer_out[i * d + c] += p * v_proj[j * d + c];
                            }
                        }
                    }
                }
                Mixer::DeltaNet => {
                    k_norm = vec![0.0f32; t * d];
                    k_inv = vec![0.0f32; t];
                    alphas = vec![0.0f32; t];
                    betas = vec![0.0f32; t];
                    states = Vec::with_capacity(t + 1);
                    s_pred = Vec::with_capacity(t);
                    states.push(vec![0.0f32; d * d]);
                    for i in 0..t {
                        let off = i * d;
                        let mut kss = 0.0f32;
                        let mut ad = blk.b_alpha.data[0];
                        let mut bd = blk.b_beta.data[0];
                        for c in 0..d {
                            kss += k[off + c] * k[off + c];
                            ad += xn1[off + c] * blk.w_alpha.data[c];
                            bd += xn1[off + c] * blk.w_beta.data[c];
                        }
                        let iv = 1.0 / (kss + 1e-5).sqrt();
                        k_inv[i] = iv;
                        for c in 0..d {
                            k_norm[off + c] = k[off + c] * iv;
                        }
                        let alpha = sigmoid(ad);
                        let beta = sigmoid(bd);
                        alphas[i] = alpha;
                        betas[i] = beta;
                        let sp = &states[i];
                        let mut pred = vec![0.0f32; d];
                        for r in 0..d {
                            let row = r * d;
                            let mut acc = 0.0f32;
                            for c in 0..d {
                                acc += sp[row + c] * k_norm[off + c];
                            }
                            pred[r] = acc;
                        }
                        let mut sn = vec![0.0f32; d * d];
                        for r in 0..d {
                            let row = r * d;
                            let dr = beta * (v_proj[off + r] - alpha * pred[r]);
                            let mut yr = 0.0f32;
                            for c in 0..d {
                                let sv = alpha * sp[row + c] + dr * k_norm[off + c];
                                sn[row + c] = sv;
                                yr += sv * q[off + c];
                            }
                            mixer_out[off + r] = yr;
                        }
                        s_pred.push(pred);
                        states.push(sn);
                    }
                }
            }

            let po = mm_fwd(&mixer_out, &blk.wo.data, t, d, d);
            let mut x_mid = vec![0.0f32; t * d];
            for i in 0..t * d {
                x_mid[i] = x[i] + po[i];
            }
            let (xn2, rms2_c) = rms_fwd(&x_mid, &blk.rms2.data, t, d);
            let h_pre = mm_fwd(&xn2, &blk.w1.data, t, d, ff);
            let h_act: Vec<f32> = h_pre.iter().map(|&z| silu(z)).collect();
            let mlp = mm_fwd(&h_act, &blk.w2.data, t, ff, d);
            for i in 0..t * d {
                x[i] = x_mid[i] + mlp[i];
            }

            block_caches.push(BlockCache {
                rms1: rms1_c,
                xn1,
                q,
                k,
                v: v_proj,
                attn_probs,
                k_norm,
                k_inv,
                alphas,
                betas,
                states,
                s_pred,
                mixer_out,
                rms2: rms2_c,
                xn2,
                h_pre,
                h_act,
            });
        }

        let x_pre_mkb = x.clone();
        let mkb_pre = mm_fwd(&x_pre_mkb, &self.w_mkb_enc.data, t, d, self.mkb_dim);
        let ste_temp = 1.5f32;
        let mkb_soft: Vec<f32> = mkb_pre.iter().map(|&z| (z * ste_temp).tanh()).collect();
        let mkb_bin: Vec<f32> = mkb_soft.iter().map(|&s| if s >= 0.0 { 1.0 } else { -1.0 }).collect();
        let mkb_dec = mm_fwd(&mkb_bin, &self.w_mkb_dec.data, t, self.mkb_dim, d);
        let g = self.mkb_gate.data[0];
        for i in 0..t * d {
            x[i] = x_pre_mkb[i] + g * mkb_dec[i];
        }

        let (xf, rms_f_c) = rms_fwd(&x, &self.rms_f.data, t, d);

        // Weight-tied LM head: logits = xf @ tok_emb^T
        let mut probs = vec![0.0f32; t * v];
        let mut loss = 0.0f32;
        let mut hits = 0usize;
        let mut cnt = 0usize;
        let smooth_uni = label_smooth / v as f32;

        for r in 0..t {
            let x_off = r * d;
            let p_off = r * v;
            let mut mx = f32::NEG_INFINITY;
            for vi in 0..v {
                let e_off = vi * d;
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += xf[x_off + c] * self.tok_emb.data[e_off + c];
                }
                probs[p_off + vi] = dot;
                if dot > mx {
                    mx = dot;
                }
            }
            let mut sum_e = 0.0f32;
            for vi in 0..v {
                let e = (probs[p_off + vi] - mx).exp();
                probs[p_off + vi] = e;
                sum_e += e;
            }
            let mut best = 0usize;
            let mut bp = -1.0f32;
            for vi in 0..v {
                let p = probs[p_off + vi] / sum_e;
                probs[p_off + vi] = p;
                if p > bp {
                    bp = p;
                    best = vi;
                }
            }
            if mask[r] {
                let tgt = targets[r];
                if label_smooth > 0.0 {
                    let mut ce = -(1.0 - label_smooth) * probs[p_off + tgt].max(1e-12).ln();
                    for vi in 0..v {
                        ce -= smooth_uni * probs[p_off + vi].max(1e-12).ln();
                    }
                    loss += ce;
                } else {
                    loss -= probs[p_off + tgt].max(1e-12).ln();
                }
                if best == tgt {
                    hits += 1;
                }
                cnt += 1;
            }
        }
        let mean_loss = if cnt > 0 { loss / cnt as f32 } else { 0.0 };

        (
            mean_loss,
            hits,
            FwdCache {
                tokens: tokens.to_vec(),
                block_caches,
                x_pre_mkb,
                mkb_soft,
                mkb_bin,
                mkb_dec,
                rms_f: rms_f_c,
                xf,
                probs,
            },
        )
    }

    fn backward(&mut self, cache: &FwdCache, targets: &[usize], mask: &[bool], label_smooth: f32) {
        let t = cache.tokens.len();
        let d = self.d;
        let ff = self.ff;
        let v = self.vocab;
        let cnt = mask.iter().filter(|&&m| m).count().max(1) as f32;
        let smooth_uni = label_smooth / v as f32;

        // Weight-tied LM head backward
        let mut dxf = vec![0.0f32; t * d];
        for r in 0..t {
            if !mask[r] {
                continue;
            }
            let p_off = r * v;
            let x_off = r * d;
            let tgt = targets[r];
            for vi in 0..v {
                let target_prob = if vi == tgt { (1.0 - label_smooth) + smooth_uni } else { smooth_uni };
                let dl = (cache.probs[p_off + vi] - target_prob) / cnt;
                let e_off = vi * d;
                for c in 0..d {
                    dxf[x_off + c] += dl * self.tok_emb.data[e_off + c];
                    self.tok_emb.grad[e_off + c] += dl * cache.xf[x_off + c];
                }
            }
        }

        let mut dx = rms_bwd(&dxf, &self.rms_f.data, &mut self.rms_f.grad, &cache.rms_f, t, d);

        // MKB STE backward
        let g = self.mkb_gate.data[0];
        let mut dg = 0.0f32;
        let mut dmkb_dec = vec![0.0f32; t * d];
        for i in 0..t * d {
            dg += dx[i] * cache.mkb_dec[i];
            dmkb_dec[i] = dx[i] * g;
        }
        self.mkb_gate.grad[0] += dg;

        let mut dmkb_bin = vec![0.0f32; t * self.mkb_dim];
        mm_bwd(&cache.mkb_bin, &self.w_mkb_dec.data, &dmkb_dec, &mut dmkb_bin, &mut self.w_mkb_dec.grad, t, self.mkb_dim, d);
        let ste_temp = 1.5f32;
        let mut dmkb_pre = vec![0.0f32; t * self.mkb_dim];
        for i in 0..t * self.mkb_dim {
            let th = cache.mkb_soft[i];
            dmkb_pre[i] = dmkb_bin[i] * ste_temp * (1.0 - th * th);
        }
        mm_bwd(&cache.x_pre_mkb, &self.w_mkb_enc.data, &dmkb_pre, &mut dx, &mut self.w_mkb_enc.grad, t, d, self.mkb_dim);

        for bi in (0..self.blocks.len()).rev() {
            let blk = &mut self.blocks[bi];
            let bc = &cache.block_caches[bi];

            let mut dh_act = vec![0.0f32; t * ff];
            mm_bwd(&bc.h_act, &blk.w2.data, &dx, &mut dh_act, &mut blk.w2.grad, t, ff, d);
            let mut dh_pre = vec![0.0f32; t * ff];
            for i in 0..t * ff {
                dh_pre[i] = dh_act[i] * silu_grad(bc.h_pre[i]);
            }
            let mut dxn2 = vec![0.0f32; t * d];
            mm_bwd(&bc.xn2, &blk.w1.data, &dh_pre, &mut dxn2, &mut blk.w1.grad, t, d, ff);
            let d_mid_mlp = rms_bwd(&dxn2, &blk.rms2.data, &mut blk.rms2.grad, &bc.rms2, t, d);
            let mut dx_mid = vec![0.0f32; t * d];
            for i in 0..t * d {
                dx_mid[i] = dx[i] + d_mid_mlp[i];
            }

            let mut dmixer = vec![0.0f32; t * d];
            mm_bwd(&bc.mixer_out, &blk.wo.data, &dx_mid, &mut dmixer, &mut blk.wo.grad, t, d, d);

            let mut dq = vec![0.0f32; t * d];
            let mut dk = vec![0.0f32; t * d];
            let mut dv = vec![0.0f32; t * d];
            let mut dxn1 = vec![0.0f32; t * d];

            match blk.mixer {
                Mixer::Attention => {
                    let scale = 1.0 / (d as f32).sqrt();
                    for i in 0..t {
                        let mut dp = vec![0.0f32; i + 1];
                        let mut dot_pd = 0.0f32;
                        for j in 0..=i {
                            let p = bc.attn_probs[i * t + j];
                            let mut gv = 0.0f32;
                            for c in 0..d {
                                let dm = dmixer[i * d + c];
                                gv += dm * bc.v[j * d + c];
                                dv[j * d + c] += p * dm;
                            }
                            dp[j] = gv;
                            dot_pd += p * gv;
                        }
                        for j in 0..=i {
                            let p = bc.attn_probs[i * t + j];
                            let ds = p * (dp[j] - dot_pd) * scale;
                            for c in 0..d {
                                dq[i * d + c] += ds * bc.k[j * d + c];
                                dk[j * d + c] += ds * bc.q[i * d + c];
                            }
                        }
                    }
                }
                Mixer::DeltaNet => {
                    let mut ds_next = vec![0.0f32; d * d];
                    let mut dk_norm = vec![0.0f32; t * d];
                    for i in (0..t).rev() {
                        let off = i * d;
                        let alpha = bc.alphas[i];
                        let beta = bc.betas[i];
                        let sp = &bc.states[i];
                        let sc = &bc.states[i + 1];
                        let pred = &bc.s_pred[i];

                        for r in 0..d {
                            let yg = dmixer[off + r];
                            let row = r * d;
                            for c in 0..d {
                                ds_next[row + c] += yg * bc.q[off + c];
                                dq[off + c] += yg * sc[row + c];
                            }
                        }
                        let mut d_delta = vec![0.0f32; d];
                        for r in 0..d {
                            let row = r * d;
                            let mut acc = 0.0f32;
                            for c in 0..d {
                                acc += ds_next[row + c] * bc.k_norm[off + c];
                            }
                            d_delta[r] = acc;
                        }
                        let mut d_alpha = 0.0f32;
                        let mut d_beta = 0.0f32;
                        let mut d_pred = vec![0.0f32; d];
                        for r in 0..d {
                            let err = bc.v[off + r] - alpha * pred[r];
                            d_beta += d_delta[r] * err;
                            dv[off + r] += d_delta[r] * beta;
                            d_alpha -= d_delta[r] * beta * pred[r];
                            d_pred[r] = -d_delta[r] * beta * alpha;
                        }
                        let mut ds_prev = vec![0.0f32; d * d];
                        for r in 0..d {
                            let row = r * d;
                            let dr = beta * (bc.v[off + r] - alpha * pred[r]);
                            for c in 0..d {
                                let dsc = ds_next[row + c];
                                d_alpha += dsc * sp[row + c];
                                ds_prev[row + c] = dsc * alpha + d_pred[r] * bc.k_norm[off + c];
                                dk_norm[off + c] += dsc * dr + d_pred[r] * sp[row + c];
                            }
                        }
                        let da = d_alpha * alpha * (1.0 - alpha);
                        let db = d_beta * beta * (1.0 - beta);
                        blk.b_alpha.grad[0] += da;
                        blk.b_beta.grad[0] += db;
                        for c in 0..d {
                            let xnv = bc.xn1[off + c];
                            blk.w_alpha.grad[c] += da * xnv;
                            blk.w_beta.grad[c] += db * xnv;
                            dxn1[off + c] += da * blk.w_alpha.data[c] + db * blk.w_beta.data[c];
                        }
                        ds_next = ds_prev;
                    }
                    for i in 0..t {
                        let off = i * d;
                        let iv = bc.k_inv[i];
                        let mut dot = 0.0f32;
                        for c in 0..d {
                            dot += dk_norm[off + c] * bc.k_norm[off + c];
                        }
                        for c in 0..d {
                            dk[off + c] = (dk_norm[off + c] - bc.k_norm[off + c] * dot) * iv;
                        }
                    }
                }
            }

            mm_bwd(&bc.xn1, &blk.wq.data, &dq, &mut dxn1, &mut blk.wq.grad, t, d, d);
            mm_bwd(&bc.xn1, &blk.wk.data, &dk, &mut dxn1, &mut blk.wk.grad, t, d, d);
            mm_bwd(&bc.xn1, &blk.wv.data, &dv, &mut dxn1, &mut blk.wv.grad, t, d, d);

            let dx_mix = rms_bwd(&dxn1, &blk.rms1.data, &mut blk.rms1.grad, &bc.rms1, t, d);
            for i in 0..t * d {
                dx[i] = dx_mid[i] + dx_mix[i];
            }
        }

        for r in 0..t {
            let tok = cache.tokens[r];
            let pos = r.min(self.max_seq - 1);
            for c in 0..d {
                let gv = dx[r * d + c];
                self.tok_emb.grad[tok * d + c] += gv;
                self.pos_emb.grad[pos * d + c] += gv;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Real Binary Checkpoint Serialization (`MKB1`)
    // -----------------------------------------------------------------------
    fn save(&self, tok: &Tokenizer, path: &str, train_loss: f32, val_loss: f32, epochs: usize) {
        let mut f = File::create(path).expect("failed to create checkpoint");
        f.write_all(MAGIC).unwrap();
        for v in [self.vocab as u32, self.d as u32, self.ff as u32, self.max_seq as u32, self.mkb_dim as u32, epochs as u32] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        f.write_all(&train_loss.to_le_bytes()).unwrap();
        f.write_all(&val_loss.to_le_bytes()).unwrap();

        // Vocab
        for s in &tok.id_to_tok {
            let b = s.as_bytes();
            f.write_all(&(b.len() as u16).to_le_bytes()).unwrap();
            f.write_all(b).unwrap();
        }

        // Helper to write slice
        let write_vec = |f: &mut File, data: &[f32]| {
            f.write_all(&(data.len() as u32).to_le_bytes()).unwrap();
            for &x in data {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        };

        write_vec(&mut f, &self.tok_emb.data);
        write_vec(&mut f, &self.pos_emb.data);
        for b in &self.blocks {
            write_vec(&mut f, &b.rms1.data);
            write_vec(&mut f, &b.wq.data);
            write_vec(&mut f, &b.wk.data);
            write_vec(&mut f, &b.wv.data);
            write_vec(&mut f, &b.wo.data);
            if b.mixer == Mixer::DeltaNet {
                write_vec(&mut f, &b.w_alpha.data);
                write_vec(&mut f, &b.b_alpha.data);
                write_vec(&mut f, &b.w_beta.data);
                write_vec(&mut f, &b.b_beta.data);
            }
            write_vec(&mut f, &b.rms2.data);
            write_vec(&mut f, &b.w1.data);
            write_vec(&mut f, &b.w2.data);
        }
        write_vec(&mut f, &self.w_mkb_enc.data);
        write_vec(&mut f, &self.w_mkb_dec.data);
        write_vec(&mut f, &self.mkb_gate.data);
        write_vec(&mut f, &self.rms_f.data);
    }

    fn load(path: &str) -> (Self, Tokenizer, f32, f32, usize) {
        let mut f = File::open(path).expect("failed to open checkpoint");
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, MAGIC, "invalid checkpoint magic");

        let read_u32 = |f: &mut File| -> u32 {
            let mut b = [0u8; 4];
            f.read_exact(&mut b).unwrap();
            u32::from_le_bytes(b)
        };
        let read_u16 = |f: &mut File| -> u16 {
            let mut b = [0u8; 2];
            f.read_exact(&mut b).unwrap();
            u16::from_le_bytes(b)
        };
        let read_f32 = |f: &mut File| -> f32 {
            let mut b = [0u8; 4];
            f.read_exact(&mut b).unwrap();
            f32::from_le_bytes(b)
        };

        let vocab = read_u32(&mut f) as usize;
        let d = read_u32(&mut f) as usize;
        let ff = read_u32(&mut f) as usize;
        let max_seq = read_u32(&mut f) as usize;
        let mkb_dim = read_u32(&mut f) as usize;
        let epochs = read_u32(&mut f) as usize;
        let train_loss = read_f32(&mut f);
        let val_loss = read_f32(&mut f);

        let mut id_to_tok = Vec::with_capacity(vocab);
        let mut tok_to_id = HashMap::new();
        for i in 0..vocab {
            let l = read_u16(&mut f) as usize;
            let mut sb = vec![0u8; l];
            f.read_exact(&mut sb).unwrap();
            let s = String::from_utf8(sb).unwrap();
            tok_to_id.insert(s.clone(), i);
            id_to_tok.push(s);
        }
        let tok = Tokenizer {
            id_to_tok,
            tok_to_id,
            unk_id: 0,
            usr_id: 1,
            bot_id: 2,
            eos_id: 3,
        };

        let read_param = |f: &mut File| -> Param {
            let len = read_u32(f) as usize;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                data.push(read_f32(f));
            }
            Param {
                grad: vec![0.0; len],
                m: vec![0.0; len],
                v: vec![0.0; len],
                data,
            }
        };

        let tok_emb = read_param(&mut f);
        let pos_emb = read_param(&mut f);
        let mut blocks = Vec::new();
        for mixer in [Mixer::DeltaNet, Mixer::Attention] {
            let rms1 = read_param(&mut f);
            let wq = read_param(&mut f);
            let wk = read_param(&mut f);
            let wv = read_param(&mut f);
            let wo = read_param(&mut f);
            let (w_alpha, b_alpha, w_beta, b_beta) = if mixer == Mixer::DeltaNet {
                (read_param(&mut f), read_param(&mut f), read_param(&mut f), read_param(&mut f))
            } else {
                (Param::constant(d, 0.0), Param::constant(1, 0.0), Param::constant(d, 0.0), Param::constant(1, 0.0))
            };
            let rms2 = read_param(&mut f);
            let w1 = read_param(&mut f);
            let w2 = read_param(&mut f);
            blocks.push(Block { mixer, rms1, wq, wk, wv, wo, w_alpha, b_alpha, w_beta, b_beta, rms2, w1, w2 });
        }
        let w_mkb_enc = read_param(&mut f);
        let w_mkb_dec = read_param(&mut f);
        let mkb_gate = read_param(&mut f);
        let rms_f = read_param(&mut f);

        (
            Self { vocab, d, ff, max_seq, mkb_dim, tok_emb, pos_emb, blocks, w_mkb_enc, w_mkb_dec, mkb_gate, rms_f },
            tok,
            train_loss,
            val_loss,
            epochs,
        )
    }

    fn generate(
        &self,
        tok: &Tokenizer,
        prompt_ids: &[usize],
        max_new: usize,
        temp: f32,
        top_k: usize,
        seed: u64,
    ) -> (Vec<usize>, Vec<(String, f32)>, String, f64, f64) {
        let mut seq: Vec<usize> = prompt_ids.to_vec();
        if seq.len() >= self.max_seq - 4 {
            let start = seq.len() - (self.max_seq - 4);
            seq = seq[start..].to_vec();
        }
        let mut generated = Vec::new();
        let mut first_top5 = Vec::new();
        let mut mkb_sig = String::new();
        let mut rng = Rng::new(seed);
        let t0 = Instant::now();
        let mut steps_done = 0usize;

        for step in 0..max_new {
            let input = if seq.len() > self.max_seq {
                &seq[seq.len() - self.max_seq..]
            } else {
                &seq[..]
            };
            let dummy_tgt = vec![0usize; input.len()];
            let dummy_mask = vec![false; input.len()];
            let (_, _, cache) = self.forward(input, &dummy_tgt, &dummy_mask, 0.0);
            steps_done += 1;

            let last = input.len() - 1;
            let p_off = last * self.vocab;

            if step == 0 {
                // Capture real 64-bit active MKB code signature at start of generation
                let m_off = last * self.mkb_dim;
                for i in 0..self.mkb_dim.min(64) {
                    mkb_sig.push(if cache.mkb_bin[m_off + i] > 0.0 { '1' } else { '0' });
                }
            }

            // Collect probabilities with mild repetition penalty on recently generated tokens
            let mut scored: Vec<(usize, f32)> = (0..self.vocab)
                .map(|vi| {
                    let mut p = cache.probs[p_off + vi];
                    if vi == tok.bot_id || vi == tok.unk_id {
                        p *= 0.01;
                    }
                    // Mild anti-loop penalty for last 4 generated words (never for punctuation/stop)
                    let is_punct = matches!(tok.id_to_tok[vi].as_str(), "," | "." | "?" | "!" | "<eos>" | "<usr>");
                    if !is_punct && generated.iter().rev().take(4).any(|&g| g == vi) {
                        p *= 0.35;
                    }
                    (vi, p)
                })
                .collect();
            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            if step == 0 {
                for &(vi, p) in scored.iter().take(5) {
                    first_top5.push((tok.id_to_tok[vi].clone(), p));
                }
            }

            let next_id = if temp <= 0.05 {
                scored[0].0
            } else {
                let k = top_k.clamp(1, scored.len());
                let mut weights: Vec<f32> = scored[..k]
                    .iter()
                    .map(|&(_, p)| p.max(1e-9).powf(1.0 / temp))
                    .collect();
                let sum: f32 = weights.iter().sum();
                for w in &mut weights {
                    *w /= sum;
                }
                let r = rng.next_f64() as f32;
                let mut acc = 0.0f32;
                let mut pick = scored[0].0;
                for (i, &w) in weights.iter().enumerate() {
                    acc += w;
                    if r <= acc {
                        pick = scored[i].0;
                        break;
                    }
                }
                pick
            };

            if next_id == tok.eos_id || next_id == tok.usr_id {
                break;
            }
            seq.push(next_id);
            generated.push(next_id);
        }

        let dt = t0.elapsed().as_secs_f64().max(1e-9);
        let tok_per_sec = steps_done as f64 / dt;
        (generated, first_top5, mkb_sig, dt * 1000.0, tok_per_sec)
    }
}

/// Build next-token `(input, target, response_mask)` training sample masking ON only tokens
/// inside `<bot> ... <eos>` spans so gradients train actual assistant replies!
fn make_dialogue_sample(ids: &[usize], bot_id: usize, eos_id: usize, usr_id: usize) -> Option<(Vec<usize>, Vec<usize>, Vec<bool>)> {
    if ids.len() < 3 {
        return None;
    }
    let inp = ids[..ids.len() - 1].to_vec();
    let tgt = ids[1..].to_vec();
    let mut mask = vec![false; tgt.len()];
    let mut in_bot = false;
    for i in 0..inp.len() {
        if inp[i] == bot_id {
            in_bot = true;
        } else if inp[i] == usr_id {
            in_bot = false;
        }
        if in_bot {
            mask[i] = true;
            if tgt[i] == eos_id {
                in_bot = false;
            }
        }
    }
    if mask.iter().any(|&m| m) {
        Some((inp, tgt, mask))
    } else {
        None
    }
}

fn parse_str<'a>(args: &'a [String], flag: &str, default: &'a str) -> &'a str {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return &args[i + 1];
        }
    }
    default
}

fn parse_usize(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<usize>() {
                return v;
            }
        }
    }
    default
}

fn parse_f32(args: &[String], flag: &str, default: f32) -> f32 {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<f32>() {
                return v;
            }
        }
    }
    default
}

fn parse_u64(args: &[String], flag: &str, default: u64) -> u64 {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<u64>() {
                return v;
            }
        }
    }
    default
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = parse_str(&args, "--mode", "train");
    let ckpt_path = parse_str(&args, "--ckpt", "data/checkpoints/hybrid_mkb_lm.bin");

    if mode == "train" {
        let corpus_path = parse_str(&args, "--corpus", "data/corpus_id.txt");
        let epochs = parse_usize(&args, "--epochs", 45).clamp(5, 160);
        let d_model = parse_usize(&args, "--dim", 48).clamp(24, 96);
        let seed = parse_u64(&args, "--seed", 42);
        let lr_base = parse_f32(&args, "--lr", 0.008);

        let text = fs::read_to_string(corpus_path).expect("failed to read corpus");
        let lines: Vec<String> = text
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();

        let tok = Tokenizer::from_corpus(&lines);
        let mut samples = Vec::new();
        for l in &lines {
            let ids = tok.encode(l);
            if let Some(s) = make_dialogue_sample(&ids, tok.bot_id, tok.eos_id, tok.usr_id) {
                samples.push(s);
            }
        }

        // Deterministic 90/10 train/validation split
        let mut order: Vec<usize> = (0..samples.len()).collect();
        let mut split_rng = Rng::new(seed ^ 0x55AA);
        split_rng.shuffle(&mut order);
        let val_count = (samples.len() / 10).max(8);
        let val_idxs = &order[..val_count];
        let train_idxs: Vec<usize> = order[val_count..].to_vec();

        let ff = d_model * 2;
        let max_seq = 96usize;
        let mkb_dim = 64usize;
        let mut model = HybridMkbLm::new(tok.vocab_size(), d_model, ff, max_seq, mkb_dim, seed);
        let params = model.param_count();

        let batch_size = 8usize;
        let total_steps = ((train_idxs.len() + batch_size - 1) / batch_size) * epochs;
        let warmup = (total_steps / 10).max(10);
        let mut step = 0usize;
        let mut train_rng = Rng::new(seed);
        let t0 = Instant::now();
        let mut last_train_loss = 0.0f32;
        let mut last_val_loss = 0.0f32;
        let mut hist_json = Vec::new();

        for ep in 1..=epochs {
            let mut ep_order = train_idxs.clone();
            train_rng.shuffle(&mut ep_order);
            let mut ep_loss = 0.0f32;
            let mut ep_n = 0usize;

            for chunk in ep_order.chunks(batch_size) {
                step += 1;
                let lr = if step <= warmup {
                    lr_base * (step as f32 / warmup as f32)
                } else {
                    let p = (step - warmup) as f32 / (total_steps - warmup).max(1) as f32;
                    lr_base * (0.08 + 0.92 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                model.zero_grad();
                let mut bl = 0.0f32;
                for &idx in chunk {
                    let (ref inp, ref tgt, ref msk) = samples[idx];
                    let (l, _, cache) = model.forward(inp, tgt, msk, 0.04);
                    model.backward(&cache, tgt, msk, 0.04);
                    bl += l;
                }
                let inv = 1.0 / chunk.len() as f32;
                model.for_each_mut(|p| {
                    for g in &mut p.grad {
                        *g *= inv;
                    }
                });
                model.adamw_step(lr, 0.008, step);
                ep_loss += bl;
                ep_n += chunk.len();
            }

            last_train_loss = ep_loss / ep_n.max(1) as f32;

            if ep == 1 || ep % 5 == 0 || ep == epochs {
                let mut vl = 0.0f32;
                let mut vh = 0usize;
                let mut vc = 0usize;
                for &vi in val_idxs {
                    let (ref inp, ref tgt, ref msk) = samples[vi];
                    let (l, h, _) = model.forward(inp, tgt, msk, 0.0);
                    vl += l;
                    vh += h;
                    vc += msk.iter().filter(|&&m| m).count();
                }
                last_val_loss = vl / val_idxs.len() as f32;
                let val_ppl = last_val_loss.exp();
                hist_json.push(format!(
                    "{{\"epoch\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2},\"valAcc\":{:.4}}}",
                    ep,
                    last_train_loss,
                    last_val_loss,
                    val_ppl,
                    vh as f32 / vc.max(1) as f32
                ));
            }
        }

        let elapsed_s = t0.elapsed().as_secs_f64();
        if let Some(parent) = std::path::Path::new(ckpt_path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        model.save(&tok, ckpt_path, last_train_loss, last_val_loss, epochs);
        let file_bytes = fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0);

        // Quick smoke test on unseen paraphrased prompts
        let probes = [
            "halo apa kabar ?",
            "apa itu mkb ?",
            "jelaskan tentang kucing",
            "apa bedanya transformer dan deltanet ?",
            "apakah kamu sudah sepintar manusia ?",
        ];
        let mut samples_out = Vec::new();
        for p in probes {
            let full = format!("<usr> {} <bot>", p);
            let pids = tok.encode(&full);
            let (gen, _, _, _, tps) = model.generate(&tok, &pids, 32, 0.0, 1, seed);
            samples_out.push(format!(
                "{{\"prompt\":\"{}\",\"reply\":\"{}\",\"tokPerSec\":{:.1}}}",
                json_escape(p),
                json_escape(&tok.decode_tokens(&gen)),
                tps
            ));
        }

        println!(
            "{{\"engine\":\"rust-mkb-lm\",\"mode\":\"train\",\"ckpt\":\"{}\",\"vocab\":{},\"dModel\":{},\"params\":{},\"ckptBytes\":{},\"q4EstBytes\":{},\"trainSamples\":{},\"valSamples\":{},\"epochs\":{},\"trainSec\":{:.2},\"finalTrainLoss\":{:.4},\"finalValLoss\":{:.4},\"finalValPpl\":{:.2},\"history\":[{}],\"samples\":[{}]}}",
            json_escape(ckpt_path),
            tok.vocab_size(),
            d_model,
            params,
            file_bytes,
            params / 2,
            train_idxs.len(),
            val_idxs.len(),
            epochs,
            elapsed_s,
            last_train_loss,
            last_val_loss,
            last_val_loss.exp(),
            hist_json.join(","),
            samples_out.join(",")
        );
    } else if mode == "chat" {
        let prompt = parse_str(&args, "--prompt", "<usr> halo <bot>");
        let temp = parse_f32(&args, "--temp", 0.35).clamp(0.0, 1.5);
        let top_k = parse_usize(&args, "--top-k", 6).clamp(1, 20);
        let max_new = parse_usize(&args, "--max-tokens", 40).clamp(4, 64);
        let seed = parse_u64(&args, "--seed", 42);

        let (model, tok, train_loss, val_loss, epochs) = HybridMkbLm::load(ckpt_path);
        let pids = tok.encode(prompt);
        let (gen, top5, mkb_sig, latency_ms, tok_per_sec) =
            model.generate(&tok, &pids, max_new, temp, top_k, seed);

        let top5_json = top5
            .iter()
            .map(|(w, p)| format!("{{\"token\":\"{}\",\"prob\":{:.4}}}", json_escape(w), p))
            .collect::<Vec<_>>()
            .join(",");

        let unknown_count = pids.iter().filter(|&&id| id == tok.unk_id).count();

        println!(
            "{{\"reply\":\"{}\",\"generatedTokens\":{},\"latencyMs\":{:.2},\"tokPerSec\":{:.1},\"mkbSignature64\":\"{}\",\"unknownInputTokens\":{},\"top5FirstToken\":[{}],\"meta\":{{\"vocab\":{},\"dModel\":{},\"params\":{},\"epochs\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2}}}}}",
            json_escape(&tok.decode_tokens(&gen)),
            gen.len(),
            latency_ms,
            tok_per_sec,
            mkb_sig,
            unknown_count,
            top5_json,
            tok.vocab_size(),
            model.d,
            model.param_count(),
            epochs,
            train_loss,
            val_loss,
            val_loss.exp()
        );
    } else if mode == "status" {
        let (model, tok, train_loss, val_loss, epochs) = HybridMkbLm::load(ckpt_path);
        let file_bytes = fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0);
        println!(
            "{{\"exists\":true,\"ckpt\":\"{}\",\"vocab\":{},\"dModel\":{},\"ff\":{},\"maxSeq\":{},\"mkbDim\":{},\"params\":{},\"ckptBytes\":{},\"q4EstBytes\":{},\"epochs\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2}}}",
            json_escape(ckpt_path),
            tok.vocab_size(),
            model.d,
            model.ff,
            model.max_seq,
            model.mkb_dim,
            model.param_count(),
            file_bytes,
            model.param_count() / 2,
            epochs,
            train_loss,
            val_loss,
            val_loss.exp()
        );
    }
}
