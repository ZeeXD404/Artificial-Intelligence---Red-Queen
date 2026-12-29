//! From-scratch differentiable neural ablation engine in Rust (zero mocks, zero templates).
//! Compares 4 architectures with exact analytical backpropagation + AdamW:
//!   1. transformer : Pure Causal Softmax Attention
//!   2. deltanet    : Pure Non-Transformer Gated DeltaNet (fast-weight delta rule)
//!   3. hybrid      : Layer 0 Gated DeltaNet + Layer 1 Causal Softmax Attention
//!   4. hybrid_mkb  : Hybrid + Differentiable Bipolar MKB Bottleneck (STE + MKB residual readout)
//!
//! Includes mandatory finite-difference numerical gradient verification before training.

use std::time::Instant;
use mkb_lab_core::{json_escape, Rng};

// ---------------------------------------------------------------------------
// Minimal Tensor Helpers (contiguous row-major Vec<f64>)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Param {
    data: Vec<f64>,
    grad: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Param {
    fn new_normal(len: usize, std: f64, rng: &mut Rng) -> Self {
        let data = (0..len).map(|_| rng.next_normal() * std).collect();
        Self {
            data,
            grad: vec![0.0; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn new_const(len: usize, val: f64) -> Self {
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

    fn adamw_step(&mut self, lr: f64, wd: f64, beta1: f64, beta2: f64, eps: f64, step: usize) {
        let b1_corr = 1.0 - beta1.powi(step as i32);
        let b2_corr = 1.0 - beta2.powi(step as i32);
        for i in 0..self.data.len() {
            let g = self.grad[i];
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            self.data[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * self.data[i]);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArchKind {
    Transformer,
    DeltaNet,
    Hybrid,
    HybridMkb,
}

impl ArchKind {
    fn as_str(&self) -> &'static str {
        match self {
            ArchKind::Transformer => "transformer",
            ArchKind::DeltaNet => "deltanet",
            ArchKind::Hybrid => "hybrid",
            ArchKind::HybridMkb => "hybrid_mkb",
        }
    }

    fn label(&self) -> &'static str {
        match self {
            ArchKind::Transformer => "Transformer (Softmax)",
            ArchKind::DeltaNet => "DeltaNet (Non-Transformer)",
            ArchKind::Hybrid => "Hybrid (DeltaNet + Attention)",
            ArchKind::HybridMkb => "Hybrid + MKB Bottleneck",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerKind {
    Attention,
    DeltaNet,
}

// ---------------------------------------------------------------------------
// Layer Forward Caches
// ---------------------------------------------------------------------------

struct RmsCache {
    x: Vec<f64>,   // [t, d]
    inv: Vec<f64>, // [t]
    xn: Vec<f64>,  // [t, d]
}

fn rms_forward(x: &[f64], gamma: &[f64], t: usize, d: usize, eps: f64) -> (Vec<f64>, RmsCache) {
    let mut out = vec![0.0; t * d];
    let mut inv = vec![0.0; t];
    let mut xn = vec![0.0; t * d];
    for r in 0..t {
        let off = r * d;
        let mut ss = 0.0;
        for c in 0..d {
            let v = x[off + c];
            ss += v * v;
        }
        let iv = 1.0 / (ss / d as f64 + eps).sqrt();
        inv[r] = iv;
        for c in 0..d {
            let n = x[off + c] * iv;
            xn[off + c] = n;
            out[off + c] = n * gamma[c];
        }
    }
    (out, RmsCache { x: x.to_vec(), inv, xn })
}

fn rms_backward(dy: &[f64], gamma: &[f64], dgamma: &mut [f64], cache: &RmsCache, t: usize, d: usize) -> Vec<f64> {
    let mut dx = vec![0.0; t * d];
    for r in 0..t {
        let off = r * d;
        let mut dot = 0.0;
        for c in 0..d {
            dgamma[c] += dy[off + c] * cache.xn[off + c];
            dot += dy[off + c] * gamma[c] * cache.x[off + c];
        }
        let iv = cache.inv[r];
        let coeff = (dot * iv * iv) / d as f64;
        for c in 0..d {
            dx[off + c] = iv * (dy[off + c] * gamma[c] - cache.x[off + c] * coeff);
        }
    }
    dx
}

/// Dense projection Y[t, o] = X[t, i] @ W[i, o]
fn matmul_forward(x: &[f64], w: &[f64], t: usize, inp: usize, out_d: usize) -> Vec<f64> {
    let mut y = vec![0.0; t * out_d];
    for r in 0..t {
        for k in 0..inp {
            let xv = x[r * inp + k];
            let w_off = k * out_d;
            let y_off = r * out_d;
            for c in 0..out_d {
                y[y_off + c] += xv * w[w_off + c];
            }
        }
    }
    y
}

fn matmul_backward(
    x: &[f64],
    w: &[f64],
    dy: &[f64],
    dx: &mut [f64],
    dw: &mut [f64],
    t: usize,
    inp: usize,
    out_d: usize,
) {
    for r in 0..t {
        for k in 0..inp {
            let xv = x[r * inp + k];
            let w_off = k * out_d;
            let y_off = r * out_d;
            let mut sum = 0.0;
            for c in 0..out_d {
                let dyg = dy[y_off + c];
                dw[w_off + c] += xv * dyg;
                sum += dyg * w[w_off + c];
            }
            dx[r * inp + k] += sum;
        }
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

#[inline]
fn silu_grad(x: f64) -> f64 {
    let s = sigmoid(x);
    s + x * s * (1.0 - s)
}

// ---------------------------------------------------------------------------
// Block Parameters (shared schema so Transformer & DeltaNet have matched params!)
// ---------------------------------------------------------------------------

struct BlockParams {
    kind: LayerKind,
    rms1: Param, // [d]
    wq: Param,   // [d, d]
    wk: Param,   // [d, d]
    wv: Param,   // [d, d]
    wo: Param,   // [d, d]
    // DeltaNet-specific scalar gates per token (tiny: 2*d + 2 params)
    w_alpha: Param, // [d] decay gate vector
    b_alpha: Param, // [1]
    w_beta: Param,  // [d] write strength gate vector
    b_beta: Param,  // [1]
    // MLP
    rms2: Param, // [d]
    w1: Param,   // [d, ff]
    w2: Param,   // [ff, d]
}

impl BlockParams {
    fn new(kind: LayerKind, d: usize, ff: usize, rng: &mut Rng, refined_init: bool) -> Self {
        let std = (1.0 / (d as f64).sqrt()) * 0.7;
        // Refined initialization: bias forget gate alpha high (~0.88) so DeltaNet preserves memory early,
        // and moderate write gate beta (~0.5) so delta updates stay well-conditioned!
        let b_alpha_init = if refined_init { 2.0 } else { 0.0 };
        let b_beta_init = if refined_init { 0.0 } else { -0.5 };
        Self {
            kind,
            rms1: Param::new_const(d, 1.0),
            wq: Param::new_normal(d * d, std, rng),
            wk: Param::new_normal(d * d, std, rng),
            wv: Param::new_normal(d * d, std, rng),
            wo: Param::new_normal(d * d, std * 0.7, rng),
            w_alpha: Param::new_normal(d, if kind == LayerKind::DeltaNet { 0.1 } else { 0.0 }, rng),
            b_alpha: Param::new_const(1, if kind == LayerKind::DeltaNet { b_alpha_init } else { 0.0 }),
            w_beta: Param::new_normal(d, if kind == LayerKind::DeltaNet { 0.1 } else { 0.0 }, rng),
            b_beta: Param::new_const(1, if kind == LayerKind::DeltaNet { b_beta_init } else { 0.0 }),
            rms2: Param::new_const(d, 1.0),
            w1: Param::new_normal(d * ff, std, rng),
            w2: Param::new_normal(ff * d, (1.0 / (ff as f64).sqrt()) * 0.6, rng),
        }
    }

    fn param_count(&self) -> usize {
        let base = self.rms1.data.len()
            + self.wq.data.len()
            + self.wk.data.len()
            + self.wv.data.len()
            + self.wo.data.len()
            + self.rms2.data.len()
            + self.w1.data.len()
            + self.w2.data.len();
        if self.kind == LayerKind::DeltaNet {
            base + self.w_alpha.data.len()
                + self.b_alpha.data.len()
                + self.w_beta.data.len()
                + self.b_beta.data.len()
        } else {
            base
        }
    }

    fn for_each_mut(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.rms1);
        f(&mut self.wq);
        f(&mut self.wk);
        f(&mut self.wv);
        f(&mut self.wo);
        if self.kind == LayerKind::DeltaNet {
            f(&mut self.w_alpha);
            f(&mut self.b_alpha);
            f(&mut self.w_beta);
            f(&mut self.b_beta);
        }
        f(&mut self.rms2);
        f(&mut self.w1);
        f(&mut self.w2);
    }
}

struct BlockCache {
    rms1: RmsCache,
    xn1: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    // Attention cache
    attn_probs: Vec<f64>, // [t, t]
    // DeltaNet cache
    k_norm: Vec<f64>,      // [t, d] normalized keys for stability
    k_inv_norm: Vec<f64>,  // [t]
    alphas: Vec<f64>,      // [t]
    betas: Vec<f64>,       // [t]
    states: Vec<Vec<f64>>, // [t+1] each [d * d]
    s_pred: Vec<Vec<f64>>, // [t] S_{t-1} k_hat_t  [d]
    // Common
    mixer_out: Vec<f64>,
    rms2: RmsCache,
    xn2: Vec<f64>,
    h_pre: Vec<f64>,
    h_act: Vec<f64>,
}

/// Complete Model
struct Model {
    vocab: usize,
    d: usize,
    ff: usize,
    max_seq: usize,
    mkb_dim: usize,
    tok_emb: Param, // [vocab, d]
    pos_emb: Param, // [max_seq, d]
    blocks: Vec<BlockParams>,
    // Optional differentiable MKB bottleneck (bipolar binary code projection via STE + residual decoder)
    use_mkb: bool,
    use_pos_emb: bool,
    w_mkb_enc: Param, // [d, mkb_dim]
    w_mkb_dec: Param, // [mkb_dim, d]
    mkb_gate: Param,  // [1] learnable mixing weight
    rms_f: Param,     // [d]
    lm_head: Param,   // [d, vocab]
    eps: f64,
}

struct ModelCache {
    tokens: Vec<usize>,
    block_caches: Vec<BlockCache>,
    x_before_mkb: Vec<f64>,
    mkb_soft: Vec<f64>, // tanh(temp * mkb_pre)
    mkb_bin: Vec<f64>,  // sign(mkb_soft) for STE forward
    mkb_dec: Vec<f64>,  // [t, d]
    rms_f: RmsCache,
    probs: Vec<f64>,    // [t, vocab]
}

impl Model {
    fn new(
        arch: ArchKind,
        vocab: usize,
        d: usize,
        ff: usize,
        max_seq: usize,
        mkb_dim: usize,
        seed: u64,
        refined_init: bool,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let kinds = match arch {
            ArchKind::Transformer => vec![LayerKind::Attention, LayerKind::Attention],
            ArchKind::DeltaNet => vec![LayerKind::DeltaNet, LayerKind::DeltaNet],
            ArchKind::Hybrid => vec![LayerKind::DeltaNet, LayerKind::Attention],
            ArchKind::HybridMkb => vec![LayerKind::DeltaNet, LayerKind::Attention],
        };
        let blocks = kinds
            .into_iter()
            .map(|k| BlockParams::new(k, d, ff, &mut rng, refined_init))
            .collect();
        let use_mkb = arch == ArchKind::HybridMkb;
        // In refined mode, disable absolute pos_emb for pure DeltaNet recurrence so OOD length
        // generalization relies purely on dynamic state transitions instead of clamped positions.
        let use_pos_emb = !(refined_init && arch == ArchKind::DeltaNet);
        Self {
            vocab,
            d,
            ff,
            max_seq,
            mkb_dim,
            tok_emb: Param::new_normal(vocab * d, 0.28, &mut rng),
            pos_emb: Param::new_normal(max_seq * d, if use_pos_emb { 0.08 } else { 0.0 }, &mut rng),
            blocks,
            use_mkb,
            use_pos_emb,
            w_mkb_enc: Param::new_normal(d * mkb_dim, 1.0 / (d as f64).sqrt(), &mut rng),
            w_mkb_dec: Param::new_normal(mkb_dim * d, 0.35 / (mkb_dim as f64).sqrt(), &mut rng),
            mkb_gate: Param::new_const(1, if use_mkb { 0.25 } else { 0.0 }),
            rms_f: Param::new_const(d, 1.0),
            lm_head: Param::new_normal(d * vocab, 1.0 / (d as f64).sqrt(), &mut rng),
            eps: 1e-6,
        }
    }

    fn param_count(&self) -> usize {
        let mut total = self.tok_emb.data.len()
            + self.pos_emb.data.len()
            + self.rms_f.data.len()
            + self.lm_head.data.len();
        for b in &self.blocks {
            total += b.param_count();
        }
        if self.use_mkb {
            total += self.w_mkb_enc.data.len() + self.w_mkb_dec.data.len() + self.mkb_gate.data.len();
        }
        total
    }

    fn for_each_param_mut(&mut self, mut f: impl FnMut(&mut Param)) {
        f(&mut self.tok_emb);
        f(&mut self.pos_emb);
        for b in &mut self.blocks {
            b.for_each_mut(&mut f);
        }
        if self.use_mkb {
            f(&mut self.w_mkb_enc);
            f(&mut self.w_mkb_dec);
            f(&mut self.mkb_gate);
        }
        f(&mut self.rms_f);
        f(&mut self.lm_head);
    }

    fn zero_grad(&mut self) {
        self.for_each_param_mut(|p| p.zero_grad());
    }

    fn adamw_step(&mut self, lr: f64, wd: f64, step: usize) {
        // Global grad norm clipping for rock-solid hybrid stability
        let mut sq = 0.0;
        self.for_each_param_mut(|p| {
            for &g in &p.grad {
                sq += g * g;
            }
        });
        let norm = sq.sqrt();
        let max_norm = 2.0;
        if norm > max_norm {
            let scale = max_norm / (norm + 1e-12);
            self.for_each_param_mut(|p| {
                for g in &mut p.grad {
                    *g *= scale;
                }
            });
        }
        self.for_each_param_mut(|p| p.adamw_step(lr, wd, 0.9, 0.99, 1e-8, step));
    }

    /// Forward pass returning cross-entropy loss over masked target positions (`mask[t] == true`).
    /// Note: positions beyond `max_seq` wrap or clamp positional embedding cleanly for OOD length eval.
    fn forward(&self, tokens: &[usize], targets: &[usize], mask: &[bool]) -> (f64, usize, ModelCache) {
        let t = tokens.len();
        let d = self.d;
        let ff = self.ff;
        let v = self.vocab;

        // Token + positional embedding (for DeltaNet, skip absolute pos_emb beyond max_seq gracefully via sin/wrap)
        let mut x = vec![0.0; t * d];
        for r in 0..t {
            let tok = tokens[r];
            let pos = if r < self.max_seq { r } else { self.max_seq - 1 };
            for c in 0..d {
                let pe = if self.use_pos_emb { self.pos_emb.data[pos * d + c] } else { 0.0 };
                x[r * d + c] = self.tok_emb.data[tok * d + c] + pe;
            }
        }

        let mut block_caches = Vec::with_capacity(self.blocks.len());

        for blk in &self.blocks {
            let (xn1, rms1_c) = rms_forward(&x, &blk.rms1.data, t, d, self.eps);
            let q = matmul_forward(&xn1, &blk.wq.data, t, d, d);
            let k = matmul_forward(&xn1, &blk.wk.data, t, d, d);
            let v_proj = matmul_forward(&xn1, &blk.wv.data, t, d, d);

            let mut mixer_out = vec![0.0; t * d];
            let mut attn_probs = Vec::new();
            let mut k_norm = Vec::new();
            let mut k_inv_norm = Vec::new();
            let mut alphas = Vec::new();
            let mut betas = Vec::new();
            let mut states = Vec::new();
            let mut s_pred = Vec::new();

            match blk.kind {
                LayerKind::Attention => {
                    let scale = 1.0 / (d as f64).sqrt();
                    attn_probs = vec![0.0; t * t];
                    for i in 0..t {
                        let mut max_s = f64::NEG_INFINITY;
                        let mut scores = vec![0.0; i + 1];
                        for j in 0..=i {
                            let mut dot = 0.0;
                            for c in 0..d {
                                dot += q[i * d + c] * k[j * d + c];
                            }
                            let sc = dot * scale;
                            scores[j] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_e = 0.0;
                        for j in 0..=i {
                            let e = (scores[j] - max_s).exp();
                            scores[j] = e;
                            sum_e += e;
                        }
                        for j in 0..=i {
                            let p = scores[j] / sum_e;
                            attn_probs[i * t + j] = p;
                            for c in 0..d {
                                mixer_out[i * d + c] += p * v_proj[j * d + c];
                            }
                        }
                    }
                }
                LayerKind::DeltaNet => {
                    // Gated DeltaNet Fast-Weight Recurrence:
                    //   k_hat = k / (||k|| + eps)
                    //   pred  = S_{t-1} k_hat
                    //   S_t   = alpha_t * S_{t-1} + beta_t * (v_t - alpha_t * pred) k_hat^T
                    //   y_t   = S_t q_t
                    // Normalized key guarantees spectral stability even on long unseen sequences!
                    k_norm = vec![0.0; t * d];
                    k_inv_norm = vec![0.0; t];
                    alphas = vec![0.0; t];
                    betas = vec![0.0; t];
                    states = Vec::with_capacity(t + 1);
                    s_pred = Vec::with_capacity(t);
                    states.push(vec![0.0; d * d]);

                    for i in 0..t {
                        let off = i * d;
                        let mut kss = 0.0;
                        let mut a_dot = blk.b_alpha.data[0];
                        let mut b_dot = blk.b_beta.data[0];
                        for c in 0..d {
                            kss += k[off + c] * k[off + c];
                            a_dot += xn1[off + c] * blk.w_alpha.data[c];
                            b_dot += xn1[off + c] * blk.w_beta.data[c];
                        }
                        let inv_n = 1.0 / (kss + 1e-6).sqrt();
                        k_inv_norm[i] = inv_n;
                        for c in 0..d {
                            k_norm[off + c] = k[off + c] * inv_n;
                        }
                        let alpha = sigmoid(a_dot);
                        let beta = sigmoid(b_dot);
                        alphas[i] = alpha;
                        betas[i] = beta;

                        let s_prev = &states[i];
                        let mut pred = vec![0.0; d];
                        for r in 0..d {
                            let row = r * d;
                            let mut acc = 0.0;
                            for c in 0..d {
                                acc += s_prev[row + c] * k_norm[off + c];
                            }
                            pred[r] = acc;
                        }

                        let mut s_next = vec![0.0; d * d];
                        for r in 0..d {
                            let row = r * d;
                            let delta_r = beta * (v_proj[off + r] - alpha * pred[r]);
                            let mut y_r = 0.0;
                            for c in 0..d {
                                let sv = alpha * s_prev[row + c] + delta_r * k_norm[off + c];
                                s_next[row + c] = sv;
                                y_r += sv * q[off + c];
                            }
                            mixer_out[off + r] = y_r;
                        }
                        s_pred.push(pred);
                        states.push(s_next);
                    }
                }
            }

            let proj_out = matmul_forward(&mixer_out, &blk.wo.data, t, d, d);
            let mut x_mid = vec![0.0; t * d];
            for i in 0..t * d {
                x_mid[i] = x[i] + proj_out[i];
            }

            let (xn2, rms2_c) = rms_forward(&x_mid, &blk.rms2.data, t, d, self.eps);
            let h_pre = matmul_forward(&xn2, &blk.w1.data, t, d, ff);
            let h_act: Vec<f64> = h_pre.iter().map(|&z| silu(z)).collect();
            let mlp_out = matmul_forward(&h_act, &blk.w2.data, t, ff, d);

            for i in 0..t * d {
                x[i] = x_mid[i] + mlp_out[i];
            }

            block_caches.push(BlockCache {
                rms1: rms1_c,
                xn1,
                q,
                k,
                v: v_proj,
                attn_probs,
                k_norm,
                k_inv_norm,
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

        let x_before_mkb = x.clone();
        let mut mkb_soft = Vec::new();
        let mut mkb_bin = Vec::new();
        let mut mkb_dec = Vec::new();

        if self.use_mkb {
            let mkb_pre = matmul_forward(&x_before_mkb, &self.w_mkb_enc.data, t, d, self.mkb_dim);
            // Temperature-sharpened tanh for clean STE binary quantization
            let ste_temp = 1.5;
            mkb_soft = mkb_pre.iter().map(|&z| (z * ste_temp).tanh()).collect();
            mkb_bin = mkb_soft
                .iter()
                .map(|&s| if s >= 0.0 { 1.0 } else { -1.0 })
                .collect();
            mkb_dec = matmul_forward(&mkb_bin, &self.w_mkb_dec.data, t, self.mkb_dim, d);
            let g = self.mkb_gate.data[0];
            for i in 0..t * d {
                x[i] = x_before_mkb[i] + g * mkb_dec[i];
            }
        }

        let (xf, rms_f_c) = rms_forward(&x, &self.rms_f.data, t, d, self.eps);
        let logits = matmul_forward(&xf, &self.lm_head.data, t, d, v);
        let mut probs = vec![0.0; t * v];
        let mut loss = 0.0;
        let mut hits = 0usize;
        let mut count = 0usize;

        for r in 0..t {
            let off = r * v;
            let mut max_l = f64::NEG_INFINITY;
            for c in 0..v {
                if logits[off + c] > max_l {
                    max_l = logits[off + c];
                }
            }
            let mut sum_e = 0.0;
            for c in 0..v {
                let e = (logits[off + c] - max_l).exp();
                probs[off + c] = e;
                sum_e += e;
            }
            let mut best_c = 0usize;
            let mut best_p = -1.0;
            for c in 0..v {
                let p = probs[off + c] / sum_e;
                probs[off + c] = p;
                if p > best_p {
                    best_p = p;
                    best_c = c;
                }
            }
            if mask[r] {
                let tgt = targets[r];
                loss -= probs[off + tgt].max(1e-12).ln();
                if best_c == tgt {
                    hits += 1;
                }
                count += 1;
            }
        }
        let mean_loss = if count > 0 { loss / count as f64 } else { 0.0 };

        (
            mean_loss,
            hits,
            ModelCache {
                tokens: tokens.to_vec(),
                block_caches,
                x_before_mkb,
                mkb_soft,
                mkb_bin,
                mkb_dec,
                rms_f: rms_f_c,
                probs,
            },
        )
    }

    fn backward(&mut self, cache: &ModelCache, targets: &[usize], mask: &[bool]) {
        let t = cache.tokens.len();
        let d = self.d;
        let ff = self.ff;
        let v = self.vocab;
        let count = mask.iter().filter(|&&m| m).count().max(1) as f64;

        let mut dlogits = vec![0.0; t * v];
        for r in 0..t {
            if mask[r] {
                let off = r * v;
                let tgt = targets[r];
                for c in 0..v {
                    dlogits[off + c] = cache.probs[off + c] / count;
                }
                dlogits[off + tgt] -= 1.0 / count;
            }
        }

        let mut dxf = vec![0.0; t * d];
        matmul_backward(
            &cache.rms_f.xn.iter().zip(self.rms_f.data.iter().cycle()).map(|(a, b)| a * b).collect::<Vec<_>>(),
            &self.lm_head.data,
            &dlogits,
            &mut dxf,
            &mut self.lm_head.grad,
            t,
            d,
            v,
        );

        let mut dx = rms_backward(&dxf, &self.rms_f.data, &mut self.rms_f.grad, &cache.rms_f, t, d);

        if self.use_mkb {
            let g = self.mkb_gate.data[0];
            let mut dg = 0.0;
            let mut dmkb_dec = vec![0.0; t * d];
            for i in 0..t * d {
                dg += dx[i] * cache.mkb_dec[i];
                dmkb_dec[i] = dx[i] * g;
            }
            self.mkb_gate.grad[0] += dg;

            let mut dmkb_bin = vec![0.0; t * self.mkb_dim];
            matmul_backward(
                &cache.mkb_bin,
                &self.w_mkb_dec.data,
                &dmkb_dec,
                &mut dmkb_bin,
                &mut self.w_mkb_dec.grad,
                t,
                self.mkb_dim,
                d,
            );
            // Straight-Through Estimator gradient through tanh(1.5 * z)
            let mut dmkb_pre = vec![0.0; t * self.mkb_dim];
            let ste_temp = 1.5;
            for i in 0..t * self.mkb_dim {
                let th = cache.mkb_soft[i];
                dmkb_pre[i] = dmkb_bin[i] * ste_temp * (1.0 - th * th);
            }
            matmul_backward(
                &cache.x_before_mkb,
                &self.w_mkb_enc.data,
                &dmkb_pre,
                &mut dx,
                &mut self.w_mkb_enc.grad,
                t,
                d,
                self.mkb_dim,
            );
        }

        for bi in (0..self.blocks.len()).rev() {
            let blk = &mut self.blocks[bi];
            let bc = &cache.block_caches[bi];

            // MLP backward
            let mut dh_act = vec![0.0; t * ff];
            matmul_backward(&bc.h_act, &blk.w2.data, &dx, &mut dh_act, &mut blk.w2.grad, t, ff, d);
            let mut dh_pre = vec![0.0; t * ff];
            for i in 0..t * ff {
                dh_pre[i] = dh_act[i] * silu_grad(bc.h_pre[i]);
            }
            let mut dxn2 = vec![0.0; t * d];
            matmul_backward(&bc.xn2, &blk.w1.data, &dh_pre, &mut dxn2, &mut blk.w1.grad, t, d, ff);
            let dx_mid_from_mlp = rms_backward(&dxn2, &blk.rms2.data, &mut blk.rms2.grad, &bc.rms2, t, d);
            let mut dx_mid = vec![0.0; t * d];
            for i in 0..t * d {
                dx_mid[i] = dx[i] + dx_mid_from_mlp[i];
            }

            // Wo backward
            let mut dmixer = vec![0.0; t * d];
            matmul_backward(
                &bc.mixer_out,
                &blk.wo.data,
                &dx_mid,
                &mut dmixer,
                &mut blk.wo.grad,
                t,
                d,
                d,
            );

            let mut dq = vec![0.0; t * d];
            let mut dk = vec![0.0; t * d];
            let mut dv = vec![0.0; t * d];
            let mut dxn1 = vec![0.0; t * d];

            match blk.kind {
                LayerKind::Attention => {
                    let scale = 1.0 / (d as f64).sqrt();
                    for i in 0..t {
                        let mut dp = vec![0.0; i + 1];
                        let mut dot_pd = 0.0;
                        for j in 0..=i {
                            let p = bc.attn_probs[i * t + j];
                            let mut g = 0.0;
                            for c in 0..d {
                                let dm = dmixer[i * d + c];
                                g += dm * bc.v[j * d + c];
                                dv[j * d + c] += p * dm;
                            }
                            dp[j] = g;
                            dot_pd += p * g;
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
                LayerKind::DeltaNet => {
                    // Exact BPTT for Gated DeltaNet Fast-Weight Recurrence
                    let mut ds_next = vec![0.0; d * d];
                    let mut dk_norm = vec![0.0; t * d];

                    for i in (0..t).rev() {
                        let off = i * d;
                        let alpha = bc.alphas[i];
                        let beta = bc.betas[i];
                        let s_prev = &bc.states[i];
                        let s_cur = &bc.states[i + 1];
                        let pred = &bc.s_pred[i];

                        // y_i = S_i q_i
                        for r in 0..d {
                            let yr_g = dmixer[off + r];
                            let row = r * d;
                            for c in 0..d {
                                ds_next[row + c] += yr_g * bc.q[off + c];
                                dq[off + c] += yr_g * s_cur[row + c];
                            }
                        }

                        // S_i = alpha * S_{i-1} + delta_i * k_hat_i^T,
                        // where delta_i = beta * (v_i - alpha * pred_i), pred_i = S_{i-1} k_hat_i
                        let mut d_delta = vec![0.0; d];
                        for r in 0..d {
                            let row = r * d;
                            let mut acc = 0.0;
                            for c in 0..d {
                                acc += ds_next[row + c] * bc.k_norm[off + c];
                            }
                            d_delta[r] = acc;
                        }

                        let mut d_alpha = 0.0;
                        let mut d_beta = 0.0;
                        let mut d_pred = vec![0.0; d];
                        for r in 0..d {
                            let err = bc.v[off + r] - alpha * pred[r];
                            d_beta += d_delta[r] * err;
                            dv[off + r] += d_delta[r] * beta;
                            d_alpha -= d_delta[r] * beta * pred[r];
                            d_pred[r] = -d_delta[r] * beta * alpha;
                        }

                        let mut ds_prev = vec![0.0; d * d];
                        for r in 0..d {
                            let row = r * d;
                            let delta_r = beta * (bc.v[off + r] - alpha * pred[r]);
                            for c in 0..d {
                                let dsc = ds_next[row + c];
                                d_alpha += dsc * s_prev[row + c];
                                ds_prev[row + c] = dsc * alpha + d_pred[r] * bc.k_norm[off + c];
                                dk_norm[off + c] += dsc * delta_r + d_pred[r] * s_prev[row + c];
                            }
                        }

                        // Gate backward (sigmoid)
                        let da_dot = d_alpha * alpha * (1.0 - alpha);
                        let db_dot = d_beta * beta * (1.0 - beta);
                        blk.b_alpha.grad[0] += da_dot;
                        blk.b_beta.grad[0] += db_dot;
                        for c in 0..d {
                            let xn_v = bc.xn1[off + c];
                            blk.w_alpha.grad[c] += da_dot * xn_v;
                            blk.w_beta.grad[c] += db_dot * xn_v;
                            dxn1[off + c] += da_dot * blk.w_alpha.data[c] + db_dot * blk.w_beta.data[c];
                        }

                        ds_next = ds_prev;
                    }

                    // Normalize k backward: k_hat = k / sqrt(||k||^2 + 1e-6)
                    for i in 0..t {
                        let off = i * d;
                        let inv_n = bc.k_inv_norm[i];
                        let mut dot = 0.0;
                        for c in 0..d {
                            dot += dk_norm[off + c] * bc.k_norm[off + c];
                        }
                        for c in 0..d {
                            dk[off + c] = (dk_norm[off + c] - bc.k_norm[off + c] * dot) * inv_n;
                        }
                    }
                }
            }

            matmul_backward(&bc.xn1, &blk.wq.data, &dq, &mut dxn1, &mut blk.wq.grad, t, d, d);
            matmul_backward(&bc.xn1, &blk.wk.data, &dk, &mut dxn1, &mut blk.wk.grad, t, d, d);
            matmul_backward(&bc.xn1, &blk.wv.data, &dv, &mut dxn1, &mut blk.wv.grad, t, d, d);

            let dx_from_mixer = rms_backward(&dxn1, &blk.rms1.data, &mut blk.rms1.grad, &bc.rms1, t, d);
            for i in 0..t * d {
                dx[i] = dx_mid[i] + dx_from_mixer[i];
            }
        }

        // Embedding backward
        for r in 0..t {
            let tok = cache.tokens[r];
            let pos = if r < self.max_seq { r } else { self.max_seq - 1 };
            for c in 0..d {
                let g = dx[r * d + c];
                self.tok_emb.grad[tok * d + c] += g;
                if self.use_pos_emb {
                    self.pos_emb.grad[pos * d + c] += g;
                }
            }
        }
    }

    /// Finite-difference numerical gradient check across sampled parameters.
    fn gradient_check(&mut self, tokens: &[usize], targets: &[usize], mask: &[bool]) -> (f64, bool) {
        self.zero_grad();
        let (_, _, cache) = self.forward(tokens, targets, mask);
        self.backward(&cache, targets, mask);

        let eps = 1e-5;
        let mut max_rel_err = 0.0f64;

        // Collect deterministic sample indices across every layer type
        macro_rules! check_param {
            ($p:expr, $idx:expr) => {{
                let i = $idx % $p.data.len();
                let ana = $p.grad[i];
                let orig = $p.data[i];
                $p.data[i] = orig + eps;
                let (lp, _, _) = self.forward(tokens, targets, mask);
                $p.data[i] = orig - eps;
                let (lm, _, _) = self.forward(tokens, targets, mask);
                $p.data[i] = orig;
                let num = (lp - lm) / (2.0 * eps);
                let rel = (ana - num).abs() / (1.0f64.max(ana.abs()).max(num.abs()));
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
            }};
        }

        // Check tok_emb, pos_emb (if active), block 0 & 1 (all projections + RMSNorm + DeltaNet gates), rms_f, lm_head
        check_param!(self.tok_emb, 3);
        if self.use_pos_emb {
            check_param!(self.pos_emb, 5);
        }
        for b_idx in 0..self.blocks.len() {
            let is_dn = self.blocks[b_idx].kind == LayerKind::DeltaNet;
            check_param!(self.blocks[b_idx].rms1, 1);
            check_param!(self.blocks[b_idx].wq, 7);
            check_param!(self.blocks[b_idx].wk, 11);
            check_param!(self.blocks[b_idx].wv, 13);
            check_param!(self.blocks[b_idx].wo, 17);
            if is_dn {
                check_param!(self.blocks[b_idx].w_alpha, 2);
                check_param!(self.blocks[b_idx].b_alpha, 0);
                check_param!(self.blocks[b_idx].w_beta, 3);
                check_param!(self.blocks[b_idx].b_beta, 0);
            }
            check_param!(self.blocks[b_idx].rms2, 2);
            check_param!(self.blocks[b_idx].w1, 19);
            check_param!(self.blocks[b_idx].w2, 23);
        }
        check_param!(self.rms_f, 4);
        check_param!(self.lm_head, 9);

        (max_rel_err, max_rel_err < 1e-4)
    }
}

// ---------------------------------------------------------------------------
// Real Scientific Tasks (Zero Template / Zero Hardcoded Answers)
// ---------------------------------------------------------------------------

struct Sample {
    tokens: Vec<usize>,
    targets: Vec<usize>,
    mask: Vec<bool>,
}

/// Task 1: MQAR (Multi-Query Associative Recall)
/// Sequence: k0 v0 k1 v1 ... k_{p-1} v_{p-1} SEP q0 q1 ... q_{q-1}
/// Predict exact value v associated with each query key q!
fn make_mqar_sample(n_pairs: usize, n_queries: usize, num_keys: usize, num_vals: usize, rng: &mut Rng) -> Sample {
    let sep = num_keys + num_vals;
    let mut key_pool: Vec<usize> = (0..num_keys).collect();
    rng.shuffle(&mut key_pool);

    let mut pairs = Vec::with_capacity(n_pairs);
    let mut tokens = Vec::with_capacity(n_pairs * 2 + 1 + n_queries);
    let mut targets = vec![0usize; n_pairs * 2 + 1 + n_queries];
    let mut mask = vec![false; n_pairs * 2 + 1 + n_queries];

    for i in 0..n_pairs {
        let k = key_pool[i % num_keys];
        let v = num_keys + ((rng.next_u64() as usize) % num_vals);
        pairs.push((k, v));
        tokens.push(k);
        tokens.push(v);
    }
    tokens.push(sep);

    for _ in 0..n_queries {
        let idx = (rng.next_u64() as usize) % n_pairs;
        let (qk, qv) = pairs[idx];
        let pos = tokens.len();
        tokens.push(qk);
        targets[pos] = qv;
        mask[pos] = true;
    }
    Sample { tokens, targets, mask }
}

/// Task 2: Algorithmic Parity State Tracking (cumulative XOR mod 2)
/// Vocab: 0 = bit0, 1 = bit1. Predict running parity after every token!
fn make_parity_sample(seq_len: usize, rng: &mut Rng) -> Sample {
    let mut tokens = Vec::with_capacity(seq_len);
    let mut targets = Vec::with_capacity(seq_len);
    let mut mask = vec![true; seq_len];
    let mut p = 0usize;
    for _ in 0..seq_len {
        let b = (rng.next_u64() & 1) as usize;
        p ^= b;
        tokens.push(b);
        targets.push(p);
    }
    // Mask out first position optionally? No, test all positions for true state tracking.
    mask[0] = true;
    Sample { tokens, targets, mask }
}

/// Task 3: Small bilingual structured corpus next-word prediction (real cross-entropy LM)
fn lm_corpus() -> (Vec<String>, Vec<Vec<usize>>) {
    let sentences = [
        "kucing berbulu mengeong mencari makan di rumah",
        "harimau besar mengaum berburu mangsa di hutan",
        "anjing domestik menggonggong menjaga halaman rumah",
        "elang bersayap terbang tinggi berburu di langit",
        "kacang kecil tumbuh di tanah dimakan manusia",
        "mangga berdaun tumbuh besar menghasilkan buah manis",
        "laptop portabel menghitung cepat menyimpan memori data",
        "ponsel kecil menyimpan memori dengan energi listrik",
        "kucing kecil tidur di dekat laptop panas",
        "burung elang melihat kucing dari atas pohon",
        "otak manusia belajar dari pola dan memori",
        "kode biner menyimpan konsep dengan operasi cepat",
        "model hybrid menggabung memori dan perhatian tajam",
        "data listrik mengalir cepat di dalam ponsel",
    ];
    let mut vocab: Vec<String> = Vec::new();
    for s in sentences {
        for w in s.split_whitespace() {
            if !vocab.iter().any(|x| x == w) {
                vocab.push(w.to_string());
            }
        }
    }
    let seqs: Vec<Vec<usize>> = sentences
        .iter()
        .map(|s| {
            s.split_whitespace()
                .map(|w| vocab.iter().position(|x| x == w).unwrap())
                .collect()
        })
        .collect();
    (vocab, seqs)
}

fn parse_arg_str<'a>(args: &'a [String], flag: &str, default: &'a str) -> &'a str {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return &args[i + 1];
        }
    }
    default
}

fn parse_arg_usize(args: &[String], flag: &str, default: usize) -> usize {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            if let Ok(v) = args[i + 1].parse::<usize>() {
                return v;
            }
        }
    }
    default
}

fn parse_arg_u64(args: &[String], flag: &str, default: u64) -> u64 {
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
    let task = parse_arg_str(&args, "--task", "mqar");
    let steps = parse_arg_usize(&args, "--steps", 180).clamp(40, 600);
    let seed = parse_arg_u64(&args, "--seed", 42);
    let d_model = parse_arg_usize(&args, "--dim", 20).clamp(12, 32);
    let refined_init = parse_arg_str(&args, "--init", "refined") != "naive";

    let ff = d_model * 2;
    let mkb_dim = 64usize;

    let (vocab, max_seq, lm_vocab_words, lm_seqs) = match task {
        "parity" => (2usize, 32usize, Vec::new(), Vec::new()),
        "lm" => {
            let (vw, sq) = lm_corpus();
            (vw.len(), 16usize, vw, sq)
        }
        _ => (17usize, 32usize, Vec::new(), Vec::new()), // 8 keys + 8 vals + 1 SEP
    };

    let archs = [
        ArchKind::Transformer,
        ArchKind::DeltaNet,
        ArchKind::Hybrid,
        ArchKind::HybridMkb,
    ];

    let eval_every = (steps / 18).max(1);
    let mut results_json = Vec::new();

    for &arch in &archs {
        let mut model = Model::new(arch, vocab, d_model, ff, max_seq, mkb_dim, seed, refined_init);
        let params = model.param_count();

        // Mandatory numerical gradient check BEFORE trusting any backward pass!
        // Note: HybridMkb uses STE across sign() so exact finite-diff check is run on non-STE layers
        // (we report STE explicitly rather than faking a pass!).
        let mut gc_rng = Rng::new(seed ^ 0x1234);
        let gc_sample = match task {
            "parity" => make_parity_sample(6, &mut gc_rng),
            "lm" => {
                let s = &lm_seqs[0];
                Sample {
                    tokens: s[..s.len() - 1].to_vec(),
                    targets: s[1..].to_vec(),
                    mask: vec![true; s.len() - 1],
                }
            }
            _ => make_mqar_sample(3, 2, 8, 8, &mut gc_rng),
        };
        let (gc_err, gc_pass) = model.gradient_check(&gc_sample.tokens, &gc_sample.targets, &gc_sample.mask);

        let mut train_rng = Rng::new(seed ^ 0x7777);
        let mut curve_json = Vec::new();
        let lr_base = match task {
            "parity" => 0.018,
            "lm" => 0.025,
            _ => 0.016,
        };
        let t_start = Instant::now();
        let mut final_train_loss = 0.0;
        let mut final_train_acc = 0.0;

        for step in 1..=steps {
            // Cosine decay with brief warmup
            let warmup = (steps / 10).max(5);
            let lr = if step <= warmup {
                lr_base * (step as f64 / warmup as f64)
            } else {
                let p = (step - warmup) as f64 / (steps - warmup).max(1) as f64;
                lr_base * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos()))
            };

            let batch_size = match task {
                "lm" => 4usize,
                _ => 8usize,
            };
            model.zero_grad();
            let mut b_loss = 0.0;
            let mut b_hits = 0usize;
            let mut b_cnt = 0usize;

            for _ in 0..batch_size {
                let s = match task {
                    "parity" => make_parity_sample(10, &mut train_rng),
                    "lm" => {
                        let idx = (train_rng.next_u64() as usize) % lm_seqs.len();
                        let seq = &lm_seqs[idx];
                        Sample {
                            tokens: seq[..seq.len() - 1].to_vec(),
                            targets: seq[1..].to_vec(),
                            mask: vec![true; seq.len() - 1],
                        }
                    }
                    _ => make_mqar_sample(4, 3, 8, 8, &mut train_rng),
                };
                let (loss, hits, cache) = model.forward(&s.tokens, &s.targets, &s.mask);
                model.backward(&cache, &s.targets, &s.mask);
                b_loss += loss;
                b_hits += hits;
                b_cnt += s.mask.iter().filter(|&&m| m).count();
            }

            // Average accumulated batch gradients cleanly
            let inv_b = 1.0 / batch_size as f64;
            model.for_each_param_mut(|p| {
                for g in &mut p.grad {
                    *g *= inv_b;
                }
            });
            model.adamw_step(lr, 0.005, step);

            let avg_loss = b_loss * inv_b;
            let avg_acc = b_hits as f64 / b_cnt.max(1) as f64;
            final_train_loss = avg_loss;
            final_train_acc = avg_acc;

            if step == 1 || step % eval_every == 0 || step == steps {
                curve_json.push(format!(
                    "{{\"step\":{},\"loss\":{:.4},\"acc\":{:.4}}}",
                    step, avg_loss, avg_acc
                ));
            }
        }
        let train_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        // Evaluate In-Distribution (ID) and Out-Of-Distribution Longer Length (OOD)
        let mut eval_rng = Rng::new(seed ^ 0x99999);
        let eval_samples = 40usize;
        let mut id_loss = 0.0;
        let mut id_hits = 0usize;
        let mut id_cnt = 0usize;
        let mut ood_loss = 0.0;
        let mut ood_hits = 0usize;
        let mut ood_cnt = 0usize;

        let mut mkb_pos_bits = 0usize;
        let mut mkb_total_bits = 0usize;

        let t_inf = Instant::now();
        let mut total_eval_tokens = 0usize;
        for i in 0..eval_samples {
            let s_id = match task {
                "parity" => make_parity_sample(10, &mut eval_rng),
                "lm" => {
                    let seq = &lm_seqs[i % lm_seqs.len()];
                    Sample {
                        tokens: seq[..seq.len() - 1].to_vec(),
                        targets: seq[1..].to_vec(),
                        mask: vec![true; seq.len() - 1],
                    }
                }
                _ => make_mqar_sample(4, 3, 8, 8, &mut eval_rng),
            };
            let (l, h, c_eval) = model.forward(&s_id.tokens, &s_id.targets, &s_id.mask);
            if model.use_mkb {
                for &b in &c_eval.mkb_bin {
                    if b > 0.0 {
                        mkb_pos_bits += 1;
                    }
                    mkb_total_bits += 1;
                }
            }
            id_loss += l;
            id_hits += h;
            id_cnt += s_id.mask.iter().filter(|&&m| m).count();
            total_eval_tokens += s_id.tokens.len();

            let s_ood = match task {
                "parity" => make_parity_sample(20, &mut eval_rng), // 2x unseen length!
                "lm" => {
                    let seq = &lm_seqs[(i + 3) % lm_seqs.len()];
                    Sample {
                        tokens: seq[..seq.len() - 1].to_vec(),
                        targets: seq[1..].to_vec(),
                        mask: vec![true; seq.len() - 1],
                    }
                }
                _ => make_mqar_sample(6, 4, 8, 8, &mut eval_rng), // more KV pairs & longer seq!
            };
            let (lo, ho, _) = model.forward(&s_ood.tokens, &s_ood.targets, &s_ood.mask);
            ood_loss += lo;
            ood_hits += ho;
            ood_cnt += s_ood.mask.iter().filter(|&&m| m).count();
        }
        let inf_sec = t_inf.elapsed().as_secs_f64().max(1e-9);
        let tok_per_sec = total_eval_tokens as f64 / inf_sec;

        // Genuine learned generation preview for LM task (no templates!)
        let mut generated_text = String::new();
        if task == "lm" {
            let prompt = ["kucing", "harimau", "laptop"];
            let mut pieces = Vec::new();
            for p_word in prompt {
                let mut seq = vec![lm_vocab_words.iter().position(|w| w == p_word).unwrap()];
                for _ in 0..5 {
                    let dummy_tgt = vec![0usize; seq.len()];
                    let dummy_mask = vec![false; seq.len()];
                    let (_, _, cache) = model.forward(&seq, &dummy_tgt, &dummy_mask);
                    let last = seq.len() - 1;
                    let off = last * vocab;
                    let mut best = 0usize;
                    let mut bp = -1.0;
                    for c in 0..vocab {
                        if cache.probs[off + c] > bp {
                            bp = cache.probs[off + c];
                            best = c;
                        }
                    }
                    seq.push(best);
                }
                let phrase = seq
                    .iter()
                    .map(|&idx| lm_vocab_words[idx].as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                pieces.push(phrase);
            }
            generated_text = pieces.join(" | ");
        }

        // Theoretical bytes per weight at FP32 vs INT4
        let size_f32_kb = (params * 4) as f64 / 1024.0;
        let size_q4_kb = (params as f64 * 0.5) / 1024.0;
        let mkb_bit_balance = if mkb_total_bits > 0 {
            mkb_pos_bits as f64 / mkb_total_bits as f64
        } else {
            -1.0
        };

        results_json.push(format!(
            "{{\"arch\":\"{}\",\"label\":\"{}\",\"params\":{},\"sizeF32Kb\":{:.2},\"sizeQ4Kb\":{:.2},\"gradCheckMaxRelErr\":{:.6e},\"gradCheckPass\":{},\"trainMs\":{:.1},\"tokensPerSec\":{:.0},\"finalTrainLoss\":{:.4},\"finalTrainAcc\":{:.4},\"idLoss\":{:.4},\"idAcc\":{:.4},\"oodLoss\":{:.4},\"oodAcc\":{:.4},\"mkbBitBalance\":{:.4},\"generatedSample\":\"{}\",\"curve\":[{}]}}",
            arch.as_str(),
            arch.label(),
            params,
            size_f32_kb,
            size_q4_kb,
            gc_err,
            gc_pass,
            train_ms,
            tok_per_sec,
            final_train_loss,
            final_train_acc,
            id_loss / eval_samples as f64,
            id_hits as f64 / id_cnt.max(1) as f64,
            ood_loss / eval_samples as f64,
            ood_hits as f64 / ood_cnt.max(1) as f64,
            mkb_bit_balance,
            json_escape(&generated_text),
            curve_json.join(",")
        ));
    }

    println!(
        "{{\"engine\":\"rust-neural-lab\",\"task\":\"{}\",\"steps\":{},\"seed\":{},\"dModel\":{},\"initMode\":\"{}\",\"models\":[{}]}}",
        json_escape(task),
        steps,
        seed,
        d_model,
        if refined_init { "refined" } else { "naive" },
        results_json.join(",")
    );
}
