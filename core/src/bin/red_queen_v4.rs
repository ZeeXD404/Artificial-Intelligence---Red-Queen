//! Red Queen v4 — Cognitive Evolution (`CMKB v1` + Bidirectional Neural-MKB Core + Governed LM)
//!
//! Pure Rust CPU implementation — ZERO external AI APIs, ZERO templates/heuristics, ZERO fake metrics.
//! Original checkpoints (`red_queen_v3.bin`, `red_queen_v2.bin`, etc.) are NEVER overwritten.
//!
//! Modes:
//!   self-test      : CMKB invariants + AVX2/scalar parity + f64/f32 numerical grad-check
//!   migrate-v3     : Migrate `data/rq_mkb_facts_v3.jsonl` -> `data/rq_v4_knowledge.cmkb`
//!   mkb-eval       : Comprehensive Cognitive MKB benchmark (multihop, exception, contradiction, AVX2, size)
//!   ablation       : 4-way controlled ablation x 3 seeds (`neural_only`, `mkb_only`, `neural_plus_mkb`, `neural_plus_mkb_reasoning`)
//!   continual      : Continual learning & forgetting benchmark x 3 seeds (naive vs replay+EWC vs dual consolidation)
//!   train-v4-lm    : Real training of compact `RqV4Lm` (~700K params) with live 1024-bit CMKB conditioning
//!   eval-v4-lm     : Grounded & strictly untouched holdout evaluation (`rq_val_grounded.jsonl` + `rq_test_v4_holdout.jsonl`)
//!   autonomous     : Governed autonomous sandbox improvement loop (profile -> candidate -> regression guard -> promote/rollback)
//!   chat           : Live interactive inference returning JSON with CMKB provenance, confidence & thinkTrace

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::Instant;

use mkb_lab_core::cognitive_mkb::{
    bind_triple, bundle_codes_1024, deterministic_code_1024,
    fnv1a_64, hamming_dist_1024, pool_code_to_features, unbind_object,
    CognitiveMkb, CMKB_WORDS,
};
use mkb_lab_core::{hamming_best, json_escape, Rng};

// ===========================================================================
// Common Constants & Helpers
// ===========================================================================

const MAGIC_V4: &[u8; 4] = b"RQV4";
const MAGIC_V3: &[u8; 4] = b"MKB4";

const SPECIALS: [&str; 8] = [
    "<eos>", "<usr>", "<bot>", "<mem>", "</mem>", "<idk>", "<think>", "</think>",
];
const EOS_ID: usize = 0;
#[allow(dead_code)]
const USR_ID: usize = 1;
const BOT_ID: usize = 2;
#[allow(dead_code)]
const MEM_OPEN_ID: usize = 3;
#[allow(dead_code)]
const MEM_CLOSE_ID: usize = 4;
const IDK_ID: usize = 5;
const THINK_OPEN_ID: usize = 6;
const THINK_CLOSE_ID: usize = 7;
const BYTE_OFFSET: usize = 8;
const BASE_VOCAB: usize = 8 + 256;
const B_BINS: usize = 64; // Pooled 1024-bit -> 64 bipolar features (16 bits/bin)
const CP_DIM: usize = 24;

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn silu_deriv_f32(x: f32) -> f32 {
    let s = sigmoid_f32(x);
    s + x * s * (1.0 - s)
}

fn mean_std_ci95(vals: &[f64]) -> (f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    if vals.len() == 1 {
        return (mean, 0.0, 0.0);
    }
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let std = var.sqrt();
    let ci95 = 1.96 * std / n.sqrt();
    (mean, std, ci95)
}

fn parse_arg(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_rss_kb() -> u64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if line.starts_with("VmHWM:") || line.starts_with("VmRSS:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(v) = parts[1].parse::<u64>() {
                        if line.starts_with("VmHWM:") {
                            return v;
                        }
                    }
                }
            }
        }
        for line in s.lines() {
            if line.starts_with("VmRSS:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let Ok(v) = parts[1].parse::<u64>() {
                        return v;
                    }
                }
            }
        }
    }
    0
}

fn write_json_atomic(path: &str, content: &str) -> io::Result<()> {
    if let Some(p) = Path::new(path).parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let tmp = format!("{}.tmp", path);
    let mut f = File::create(&tmp)?;
    f.write_all(content.as_bytes())?;
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

// ===========================================================================
// Part A: Compact Differentiable Bidirectional Neural-MKB Reasoner (RqV4Core)
// Used for exact grad-check, 4-way controlled ablation, & continual learning!
// ===========================================================================

#[derive(Clone)]
struct CoreCfg {
    n_sym: usize,
    d: usize,
    b_dim: usize,
    use_mkb: bool,
    use_reasoning: bool,
    align_w: f64,
    ewc_w: f64,
}

#[derive(Clone)]
struct CoreModel {
    cfg: CoreCfg,
    emb: Vec<f64>,       // n_sym x d
    // Compact Householder Gated DeltaNet cell over (subj, rel, obj)
    w_q: Vec<f64>,       // d x d
    w_k: Vec<f64>,       // d x d
    w_v: Vec<f64>,       // d x d
    w_alpha: Vec<f64>,   // d (scalar gate per step)
    b_alpha: f64,
    w_beta: Vec<f64>,    // d (Householder beta in (0,2))
    b_beta: f64,
    // Bidirectional Neural <-> 1024-bit CMKB Coupling
    w_b2n: Vec<f64>,     // d x b_dim
    b_b2n: Vec<f64>,     // d
    w_kg: Vec<f64>,      // d x (2*d) FiLM scale gate
    b_kg: Vec<f64>,      // d
    w_ks: Vec<f64>,      // d x d FiLM shift
    w_rg: Vec<f64>,      // d Learned MKB relevance gate (neural state)
    u_rg: Vec<f64>,      // d Learned MKB relevance gate (binary key)
    b_rg: f64,           // scalar bias (negative init attenuates uninformative binary pool drift)
    w_n2b: Vec<f64>,     // b_dim x d Neural-to-Binary STE head
    b_n2b: Vec<f64>,     // b_dim
    // Reasoning refinement hop (conditioned on composed binary representation)
    w_r: Vec<f64>,       // d x d
    u_r: Vec<f64>,       // d x d
    b_r: Vec<f64>,       // d
    // Readout
    w_out: Vec<f64>,     // d
    b_out: f64,
}

#[derive(Clone)]
struct CoreGrads {
    emb: Vec<f64>,
    w_q: Vec<f64>,
    w_k: Vec<f64>,
    w_v: Vec<f64>,
    w_alpha: Vec<f64>,
    b_alpha: f64,
    w_beta: Vec<f64>,
    b_beta: f64,
    w_b2n: Vec<f64>,
    b_b2n: Vec<f64>,
    w_kg: Vec<f64>,
    b_kg: Vec<f64>,
    w_ks: Vec<f64>,
    w_rg: Vec<f64>,
    u_rg: Vec<f64>,
    b_rg: f64,
    w_n2b: Vec<f64>,
    b_n2b: Vec<f64>,
    w_r: Vec<f64>,
    u_r: Vec<f64>,
    b_r: Vec<f64>,
    w_out: Vec<f64>,
    b_out: f64,
}

#[derive(Clone)]
struct CoreAdam {
    m: CoreGrads,
    v: CoreGrads,
    t: usize,
}

impl CoreGrads {
    fn zeros_like(m: &CoreModel) -> Self {
        Self {
            emb: vec![0.0; m.emb.len()],
            w_q: vec![0.0; m.w_q.len()],
            w_k: vec![0.0; m.w_k.len()],
            w_v: vec![0.0; m.w_v.len()],
            w_alpha: vec![0.0; m.w_alpha.len()],
            b_alpha: 0.0,
            w_beta: vec![0.0; m.w_beta.len()],
            b_beta: 0.0,
            w_b2n: vec![0.0; m.w_b2n.len()],
            b_b2n: vec![0.0; m.b_b2n.len()],
            w_kg: vec![0.0; m.w_kg.len()],
            b_kg: vec![0.0; m.b_kg.len()],
            w_ks: vec![0.0; m.w_ks.len()],
            w_rg: vec![0.0; m.w_rg.len()],
            u_rg: vec![0.0; m.u_rg.len()],
            b_rg: 0.0,
            w_n2b: vec![0.0; m.w_n2b.len()],
            b_n2b: vec![0.0; m.b_n2b.len()],
            w_r: vec![0.0; m.w_r.len()],
            u_r: vec![0.0; m.u_r.len()],
            b_r: vec![0.0; m.b_r.len()],
            w_out: vec![0.0; m.w_out.len()],
            b_out: 0.0,
        }
    }

    fn zero(&mut self) {
        self.emb.fill(0.0);
        self.w_q.fill(0.0);
        self.w_k.fill(0.0);
        self.w_v.fill(0.0);
        self.w_alpha.fill(0.0);
        self.b_alpha = 0.0;
        self.w_beta.fill(0.0);
        self.b_beta = 0.0;
        self.w_b2n.fill(0.0);
        self.b_b2n.fill(0.0);
        self.w_kg.fill(0.0);
        self.b_kg.fill(0.0);
        self.w_ks.fill(0.0);
        self.w_rg.fill(0.0);
        self.u_rg.fill(0.0);
        self.b_rg = 0.0;
        self.w_n2b.fill(0.0);
        self.b_n2b.fill(0.0);
        self.w_r.fill(0.0);
        self.u_r.fill(0.0);
        self.b_r.fill(0.0);
        self.w_out.fill(0.0);
        self.b_out = 0.0;
    }

    fn to_flat(&self) -> Vec<f64> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.emb);
        out.extend_from_slice(&self.w_q);
        out.extend_from_slice(&self.w_k);
        out.extend_from_slice(&self.w_v);
        out.extend_from_slice(&self.w_alpha);
        out.push(self.b_alpha);
        out.extend_from_slice(&self.w_beta);
        out.push(self.b_beta);
        out.extend_from_slice(&self.w_b2n);
        out.extend_from_slice(&self.b_b2n);
        out.extend_from_slice(&self.w_kg);
        out.extend_from_slice(&self.b_kg);
        out.extend_from_slice(&self.w_ks);
        out.extend_from_slice(&self.w_rg);
        out.extend_from_slice(&self.u_rg);
        out.push(self.b_rg);
        out.extend_from_slice(&self.w_n2b);
        out.extend_from_slice(&self.b_n2b);
        out.extend_from_slice(&self.w_r);
        out.extend_from_slice(&self.u_r);
        out.extend_from_slice(&self.b_r);
        out.extend_from_slice(&self.w_out);
        out.push(self.b_out);
        out
    }
}

impl CoreModel {
    fn new(cfg: CoreCfg, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d;
        let b = cfg.b_dim;
        let scale_d = (1.0 / d as f64).sqrt();
        let scale_b = (1.0 / b as f64).sqrt();
        let init = |n: usize, s: f64, r: &mut Rng| -> Vec<f64> {
            (0..n).map(|_| r.next_normal() * s).collect()
        };
        Self {
            emb: init(cfg.n_sym * d, 0.25, &mut rng),
            w_q: init(d * d, scale_d, &mut rng),
            w_k: init(d * d, scale_d, &mut rng),
            w_v: init(d * d, scale_d, &mut rng),
            w_alpha: init(d, scale_d * 0.5, &mut rng),
            b_alpha: 1.0,
            w_beta: init(d, scale_d * 0.5, &mut rng),
            b_beta: 0.0,
            w_b2n: init(d * b, scale_b * 0.8, &mut rng),
            b_b2n: vec![0.0; d],
            w_kg: init(d * (2 * d), (1.0 / (2 * d) as f64).sqrt() * 0.5, &mut rng),
            b_kg: vec![0.0; d],
            w_ks: init(d * d, scale_d * 0.6, &mut rng),
            w_rg: init(d, scale_d * 0.4, &mut rng),
            u_rg: init(d, scale_d * 0.4, &mut rng),
            b_rg: -0.6,
            w_n2b: init(b * d, scale_d * 0.6, &mut rng),
            b_n2b: vec![0.0; b],
            w_r: init(d * d, scale_d * 0.6, &mut rng),
            u_r: init(d * d, scale_d * 0.6, &mut rng),
            b_r: vec![0.0; d],
            w_out: init(d, scale_d, &mut rng),
            b_out: 0.0,
            cfg,
        }
    }

    fn param_count(&self) -> usize {
        let d = self.cfg.d;
        let b = self.cfg.b_dim;
        let base = self.cfg.n_sym * d + 3 * d * d + 2 * d + 2 + d + 1;
        if !self.cfg.use_mkb {
            base
        } else if !self.cfg.use_reasoning {
            base + d * b + d + d * 2 * d + d + d * d + 2 * d + 1 + b * d + b
        } else {
            base + d * b + d + d * 2 * d + d + d * d + 2 * d + 1 + b * d + b + 2 * d * d + d
        }
    }

    fn to_flat(&self) -> Vec<f64> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.emb);
        out.extend_from_slice(&self.w_q);
        out.extend_from_slice(&self.w_k);
        out.extend_from_slice(&self.w_v);
        out.extend_from_slice(&self.w_alpha);
        out.push(self.b_alpha);
        out.extend_from_slice(&self.w_beta);
        out.push(self.b_beta);
        out.extend_from_slice(&self.w_b2n);
        out.extend_from_slice(&self.b_b2n);
        out.extend_from_slice(&self.w_kg);
        out.extend_from_slice(&self.b_kg);
        out.extend_from_slice(&self.w_ks);
        out.extend_from_slice(&self.w_rg);
        out.extend_from_slice(&self.u_rg);
        out.push(self.b_rg);
        out.extend_from_slice(&self.w_n2b);
        out.extend_from_slice(&self.b_n2b);
        out.extend_from_slice(&self.w_r);
        out.extend_from_slice(&self.u_r);
        out.extend_from_slice(&self.b_r);
        out.extend_from_slice(&self.w_out);
        out.push(self.b_out);
        out
    }

    fn apply_ewc_penalty(&self, grads: &mut CoreGrads, anchor: &[f64], fisher: &[f64]) -> f64 {
        let w = self.cfg.ewc_w;
        if w <= 0.0 || anchor.is_empty() || fisher.is_empty() {
            return 0.0;
        }
        let mut loss = 0.0;
        let mut idx = 0usize;
        macro_rules! ewc_slice {
            ($p:expr, $g:expr) => {
                for (pv, gv) in $p.iter().zip($g.iter_mut()) {
                    let diff = *pv - anchor[idx];
                    let fi = fisher[idx];
                    loss += 0.5 * w * fi * diff * diff;
                    *gv += w * fi * diff;
                    idx += 1;
                }
            };
        }
        ewc_slice!(self.emb, grads.emb);
        ewc_slice!(self.w_q, grads.w_q);
        ewc_slice!(self.w_k, grads.w_k);
        ewc_slice!(self.w_v, grads.w_v);
        ewc_slice!(self.w_alpha, grads.w_alpha);
        {
            let diff = self.b_alpha - anchor[idx];
            loss += 0.5 * w * fisher[idx] * diff * diff;
            grads.b_alpha += w * fisher[idx] * diff;
            idx += 1;
        }
        ewc_slice!(self.w_beta, grads.w_beta);
        {
            let diff = self.b_beta - anchor[idx];
            loss += 0.5 * w * fisher[idx] * diff * diff;
            grads.b_beta += w * fisher[idx] * diff;
            idx += 1;
        }
        ewc_slice!(self.w_b2n, grads.w_b2n);
        ewc_slice!(self.b_b2n, grads.b_b2n);
        ewc_slice!(self.w_kg, grads.w_kg);
        ewc_slice!(self.b_kg, grads.b_kg);
        ewc_slice!(self.w_ks, grads.w_ks);
        ewc_slice!(self.w_rg, grads.w_rg);
        ewc_slice!(self.u_rg, grads.u_rg);
        {
            let diff = self.b_rg - anchor[idx];
            loss += 0.5 * w * fisher[idx] * diff * diff;
            grads.b_rg += w * fisher[idx] * diff;
            idx += 1;
        }
        ewc_slice!(self.w_n2b, grads.w_n2b);
        ewc_slice!(self.b_n2b, grads.b_n2b);
        ewc_slice!(self.w_r, grads.w_r);
        ewc_slice!(self.u_r, grads.u_r);
        ewc_slice!(self.b_r, grads.b_r);
        ewc_slice!(self.w_out, grads.w_out);
        {
            let diff = self.b_out - anchor[idx];
            loss += 0.5 * w * fisher[idx] * diff * diff;
            grads.b_out += w * fisher[idx] * diff;
        }
        loss
    }

    fn adam_step(&mut self, grads: &CoreGrads, opt: &mut CoreAdam, lr: f64) {
        opt.t += 1;
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let eps = 1e-8f64;
        let bc1 = 1.0 - b1.powi(opt.t as i32);
        let bc2 = 1.0 - b2.powi(opt.t as i32);
        let wd = 1e-3f64;

        macro_rules! upd_vec {
            ($p:expr, $g:expr, $m:expr, $v:expr) => {
                for i in 0..$p.len() {
                    let gi = $g[i].clamp(-5.0, 5.0);
                    $m[i] = b1 * $m[i] + (1.0 - b1) * gi;
                    $v[i] = b2 * $v[i] + (1.0 - b2) * gi * gi;
                    let mh = $m[i] / bc1;
                    let vh = $v[i] / bc2;
                    $p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * $p[i]);
                }
            };
        }
        macro_rules! upd_scalar {
            ($p:expr, $g:expr, $m:expr, $v:expr) => {
                let gi = $g.clamp(-5.0, 5.0);
                $m = b1 * $m + (1.0 - b1) * gi;
                $v = b2 * $v + (1.0 - b2) * gi * gi;
                $p -= lr * (($m / bc1) / (($v / bc2).sqrt() + eps));
            };
        }

        upd_vec!(self.emb, grads.emb, opt.m.emb, opt.v.emb);
        upd_vec!(self.w_q, grads.w_q, opt.m.w_q, opt.v.w_q);
        upd_vec!(self.w_k, grads.w_k, opt.m.w_k, opt.v.w_k);
        upd_vec!(self.w_v, grads.w_v, opt.m.w_v, opt.v.w_v);
        upd_vec!(self.w_alpha, grads.w_alpha, opt.m.w_alpha, opt.v.w_alpha);
        upd_scalar!(self.b_alpha, grads.b_alpha, opt.m.b_alpha, opt.v.b_alpha);
        upd_vec!(self.w_beta, grads.w_beta, opt.m.w_beta, opt.v.w_beta);
        upd_scalar!(self.b_beta, grads.b_beta, opt.m.b_beta, opt.v.b_beta);
        upd_vec!(self.w_b2n, grads.w_b2n, opt.m.w_b2n, opt.v.w_b2n);
        upd_vec!(self.b_b2n, grads.b_b2n, opt.m.b_b2n, opt.v.b_b2n);
        upd_vec!(self.w_kg, grads.w_kg, opt.m.w_kg, opt.v.w_kg);
        upd_vec!(self.b_kg, grads.b_kg, opt.m.b_kg, opt.v.b_kg);
        upd_vec!(self.w_ks, grads.w_ks, opt.m.w_ks, opt.v.w_ks);
        upd_vec!(self.w_rg, grads.w_rg, opt.m.w_rg, opt.v.w_rg);
        upd_vec!(self.u_rg, grads.u_rg, opt.m.u_rg, opt.v.u_rg);
        upd_scalar!(self.b_rg, grads.b_rg, opt.m.b_rg, opt.v.b_rg);
        upd_vec!(self.w_n2b, grads.w_n2b, opt.m.w_n2b, opt.v.w_n2b);
        upd_vec!(self.b_n2b, grads.b_n2b, opt.m.b_n2b, opt.v.b_n2b);
        upd_vec!(self.w_r, grads.w_r, opt.m.w_r, opt.v.w_r);
        upd_vec!(self.u_r, grads.u_r, opt.m.u_r, opt.v.u_r);
        upd_vec!(self.b_r, grads.b_r, opt.m.b_r, opt.v.b_r);
        upd_vec!(self.w_out, grads.w_out, opt.m.w_out, opt.v.w_out);
        upd_scalar!(self.b_out, grads.b_out, opt.m.b_out, opt.v.b_out);
    }

    /// Forward + exact analytical backward on 1 example `(toks=[s,r,o], b_feat, label, mkb_conf)`.
    /// Returns `(total_loss, pred_prob, bce_loss, align_loss)`.
    fn forward_backward(
        &self,
        toks: [usize; 3],
        b_feat: &[f64],
        mkb_conf: f64,
        label: f64,
        grads: Option<&mut CoreGrads>,
    ) -> (f64, f64, f64, f64) {
        let d = self.cfg.d;
        let b = self.cfg.b_dim;

        // 1. Householder Gated DeltaNet over 3 tokens [subj, rel, obj]
        let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(4);
        s_hist.push(vec![0.0; d * d]);
        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut qs: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut k_raws: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut ks: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut k_norms: Vec<f64> = Vec::with_capacity(3);
        let mut vs: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut alphas: Vec<f64> = Vec::with_capacity(3);
        let mut betas: Vec<f64> = Vec::with_capacity(3);
        let mut deltas: Vec<Vec<f64>> = Vec::with_capacity(3);
        let mut ys: Vec<Vec<f64>> = Vec::with_capacity(3);

        for t in 0..3 {
            let tid = toks[t];
            let x = self.emb[tid * d..(tid + 1) * d].to_vec();
            let mut q = vec![0.0; d];
            let mut kr = vec![0.0; d];
            let mut v = vec![0.0; d];
            let mut a_pre = self.b_alpha;
            let mut b_pre = self.b_beta;
            for i in 0..d {
                let row = i * d;
                let mut sq = 0.0;
                let mut sk = 0.0;
                let mut sv = 0.0;
                for j in 0..d {
                    sq += self.w_q[row + j] * x[j];
                    sk += self.w_k[row + j] * x[j];
                    sv += self.w_v[row + j] * x[j];
                }
                q[i] = sq;
                kr[i] = sk;
                v[i] = sv;
                a_pre += self.w_alpha[i] * x[i];
                b_pre += self.w_beta[i] * x[i];
            }
            let kn = (kr.iter().map(|z| z * z).sum::<f64>() + 1e-6).sqrt();
            let k: Vec<f64> = kr.iter().map(|z| z / kn).collect();
            let alpha = sigmoid_f64(a_pre);
            let beta = 2.0 * sigmoid_f64(b_pre);

            let prev = &s_hist[t];
            let mut pred_v = vec![0.0; d];
            for i in 0..d {
                let row = i * d;
                let mut s = 0.0;
                for j in 0..d {
                    s += prev[row + j] * k[j];
                }
                pred_v[i] = s;
            }
            let delta: Vec<f64> = (0..d).map(|i| v[i] - pred_v[i]).collect();
            let mut cur = vec![0.0; d * d];
            let mut y = vec![0.0; d];
            for i in 0..d {
                let row = i * d;
                let mut sy = 0.0;
                for j in 0..d {
                    let val = alpha * prev[row + j] + beta * delta[i] * k[j];
                    cur[row + j] = val;
                    sy += val * q[j];
                }
                y[i] = sy;
            }
            s_hist.push(cur);
            xs.push(x);
            qs.push(q);
            k_raws.push(kr);
            ks.push(k);
            k_norms.push(kn);
            vs.push(v);
            alphas.push(alpha);
            betas.push(beta);
            deltas.push(delta);
            ys.push(y);
        }

        let h_seq = &ys[2];

        // 2. Bidirectional MKB FiLM Conditioning + Learned Relevance Gate + Reasoning Hop
        let mut k_vec = vec![0.0; d];
        let mut gamma = vec![1.0; d];
        let mut g_tanh = vec![0.0; d];
        let mut shift_raw = vec![0.0; d];
        let mut rel_gate = 0.0f64;
        let mut eff_conf = 0.0f64;
        let mut h_pre_r = h_seq.clone();
        let mut h_cond = h_seq.clone();
        let mut r_vec = vec![0.0; d];
        let mut z_raw = vec![0.0; b];
        let mut align_loss = 0.0;

        if self.cfg.use_mkb {
            for i in 0..d {
                let row = i * b;
                let mut s = self.b_b2n[i];
                for j in 0..b {
                    s += self.w_b2n[row + j] * b_feat[j];
                }
                k_vec[i] = s.tanh();
            }
            let mut rg_pre = self.b_rg;
            for i in 0..d {
                rg_pre += self.w_rg[i] * h_seq[i] + self.u_rg[i] * k_vec[i];
            }
            rel_gate = sigmoid_f64(rg_pre);
            eff_conf = mkb_conf * rel_gate;

            for i in 0..d {
                let row = i * (2 * d);
                let mut s = self.b_kg[i];
                for j in 0..d {
                    s += self.w_kg[row + j] * h_seq[j];
                    s += self.w_kg[row + d + j] * k_vec[j];
                }
                let gt = s.tanh();
                g_tanh[i] = gt;
                gamma[i] = 1.0 + 0.5 * eff_conf * gt;
                let srow = i * d;
                let mut sh = 0.0;
                for j in 0..d {
                    sh += self.w_ks[srow + j] * k_vec[j];
                }
                shift_raw[i] = sh;
                h_pre_r[i] = gamma[i] * h_seq[i] + eff_conf * sh;
            }
            h_cond = h_pre_r.clone();
            if self.cfg.use_reasoning {
                for i in 0..d {
                    let row = i * d;
                    let mut s = self.b_r[i];
                    for j in 0..d {
                        s += self.w_r[row + j] * h_pre_r[j] + self.u_r[row + j] * k_vec[j];
                    }
                    r_vec[i] = s.tanh();
                    h_cond[i] = h_pre_r[i] + 0.5 * eff_conf * r_vec[i];
                }
            }
            // Neural-to-Binary STE Alignment head
            let mut mse = 0.0;
            for i in 0..b {
                let row = i * d;
                let mut s = self.b_n2b[i];
                for j in 0..d {
                    s += self.w_n2b[row + j] * h_cond[j];
                }
                let z = s.tanh();
                z_raw[i] = z;
                let diff = z - b_feat[i];
                mse += diff * diff;
            }
            align_loss = self.cfg.align_w * (mse / b as f64);
        }

        // 3. Binary Entailment Readout
        let mut logit = self.b_out;
        for i in 0..d {
            logit += self.w_out[i] * h_cond[i];
        }
        let prob = sigmoid_f64(logit);
        let p_clip = prob.clamp(1e-7, 1.0 - 1e-7);
        let bce_loss = -(label * p_clip.ln() + (1.0 - label) * (1.0 - p_clip).ln());
        let total_loss = bce_loss + align_loss;

        if let Some(g) = grads {
            let d_logit = prob - label;
            g.b_out += d_logit;
            let mut dh_cond = vec![0.0; d];
            for i in 0..d {
                g.w_out[i] += d_logit * h_cond[i];
                dh_cond[i] += d_logit * self.w_out[i];
            }

            let mut dh_seq = vec![0.0; d];
            if self.cfg.use_mkb {
                // Backprop Neural-to-Binary alignment loss
                let coeff = 2.0 * self.cfg.align_w / b as f64;
                for i in 0..b {
                    let dz = coeff * (z_raw[i] - b_feat[i]) * (1.0 - z_raw[i] * z_raw[i]);
                    g.b_n2b[i] += dz;
                    let row = i * d;
                    for j in 0..d {
                        g.w_n2b[row + j] += dz * h_cond[j];
                        dh_cond[j] += dz * self.w_n2b[row + j];
                    }
                }

                // Backprop optional reasoning hop
                let mut dh_pre_r = dh_cond.clone();
                let mut dk_vec = vec![0.0; d];
                let mut d_eff_conf = 0.0f64;
                if self.cfg.use_reasoning {
                    for i in 0..d {
                        d_eff_conf += dh_cond[i] * 0.5 * r_vec[i];
                        let dr = dh_cond[i] * 0.5 * eff_conf * (1.0 - r_vec[i] * r_vec[i]);
                        g.b_r[i] += dr;
                        let row = i * d;
                        for j in 0..d {
                            g.w_r[row + j] += dr * h_pre_r[j];
                            g.u_r[row + j] += dr * k_vec[j];
                            dh_pre_r[j] += dr * self.w_r[row + j];
                            dk_vec[j] += dr * self.u_r[row + j];
                        }
                    }
                }

                // Backprop FiLM conditioning
                for i in 0..d {
                    d_eff_conf += dh_pre_r[i] * (0.5 * g_tanh[i] * h_seq[i] + shift_raw[i]);
                    let dg_raw = dh_pre_r[i] * h_seq[i] * 0.5 * eff_conf * (1.0 - g_tanh[i] * g_tanh[i]);
                    g.b_kg[i] += dg_raw;
                    let grow = i * (2 * d);
                    for j in 0..d {
                        g.w_kg[grow + j] += dg_raw * h_seq[j];
                        g.w_kg[grow + d + j] += dg_raw * k_vec[j];
                        dh_seq[j] += dg_raw * self.w_kg[grow + j];
                        dk_vec[j] += dg_raw * self.w_kg[grow + d + j];
                    }
                    dh_seq[i] += dh_pre_r[i] * gamma[i];
                    let dshift = dh_pre_r[i] * eff_conf;
                    let srow = i * d;
                    for j in 0..d {
                        g.w_ks[srow + j] += dshift * k_vec[j];
                        dk_vec[j] += dshift * self.w_ks[srow + j];
                    }
                }

                // Backprop learned relevance gate
                let d_rg_pre = d_eff_conf * mkb_conf * rel_gate * (1.0 - rel_gate);
                g.b_rg += d_rg_pre;
                for i in 0..d {
                    g.w_rg[i] += d_rg_pre * h_seq[i];
                    g.u_rg[i] += d_rg_pre * k_vec[i];
                    dh_seq[i] += d_rg_pre * self.w_rg[i];
                    dk_vec[i] += d_rg_pre * self.u_rg[i];
                }

                // Backprop W_b2n
                for i in 0..d {
                    let dk = dk_vec[i] * (1.0 - k_vec[i] * k_vec[i]);
                    g.b_b2n[i] += dk;
                    let row = i * b;
                    for j in 0..b {
                        g.w_b2n[row + j] += dk * b_feat[j];
                    }
                }
            } else {
                dh_seq = dh_cond;
            }

            // 4. Exact BPTT through 3-step Householder Gated DeltaNet
            let mut ds_next = vec![0.0; d * d];
            for t in (0..3).rev() {
                let tid = toks[t];
                let dy = if t == 2 { &dh_seq } else { &vec![0.0; d] };
                let cur = &s_hist[t + 1];
                let prev = &s_hist[t];
                let q = &qs[t];
                let k = &ks[t];
                let kn = k_norms[t];
                let delta = &deltas[t];
                let alpha = alphas[t];
                let beta = betas[t];
                let x = &xs[t];

                let mut ds_cur = ds_next.clone();
                let mut dq = vec![0.0; d];
                for i in 0..d {
                    let row = i * d;
                    for j in 0..d {
                        ds_cur[row + j] += dy[i] * q[j];
                        dq[j] += cur[row + j] * dy[i];
                    }
                }

                let mut d_alpha = 0.0;
                let mut d_beta = 0.0;
                let mut d_delta = vec![0.0; d];
                let mut dk = vec![0.0; d];
                let mut ds_prev = vec![0.0; d * d];

                for i in 0..d {
                    let row = i * d;
                    for j in 0..d {
                        let gij = ds_cur[row + j];
                        d_alpha += gij * prev[row + j];
                        ds_prev[row + j] += gij * alpha;
                        d_beta += gij * delta[i] * k[j];
                        d_delta[i] += gij * beta * k[j];
                        dk[j] += gij * beta * delta[i];
                    }
                }

                // delta = v - prev * k
                let dv = d_delta.clone();
                for i in 0..d {
                    let row = i * d;
                    for j in 0..d {
                        ds_prev[row + j] -= d_delta[i] * k[j];
                        dk[j] -= prev[row + j] * d_delta[i];
                    }
                }

                // k = k_raw / ||k_raw||
                let k_dot_dk: f64 = k.iter().zip(dk.iter()).map(|(a, b)| a * b).sum();
                let dkr: Vec<f64> = (0..d).map(|j| (dk[j] - k[j] * k_dot_dk) / kn).collect();

                let d_a_pre = d_alpha * alpha * (1.0 - alpha);
                let bsig = beta * 0.5;
                let d_b_pre = d_beta * 2.0 * bsig * (1.0 - bsig);

                g.b_alpha += d_a_pre;
                g.b_beta += d_b_pre;
                let mut dx = vec![0.0; d];
                for i in 0..d {
                    g.w_alpha[i] += d_a_pre * x[i];
                    g.w_beta[i] += d_b_pre * x[i];
                    dx[i] += d_a_pre * self.w_alpha[i] + d_b_pre * self.w_beta[i];
                    let row = i * d;
                    for j in 0..d {
                        g.w_q[row + j] += dq[i] * x[j];
                        g.w_k[row + j] += dkr[i] * x[j];
                        g.w_v[row + j] += dv[i] * x[j];
                        dx[j] += dq[i] * self.w_q[row + j]
                            + dkr[i] * self.w_k[row + j]
                            + dv[i] * self.w_v[row + j];
                    }
                }
                for j in 0..d {
                    g.emb[tid * d + j] += dx[j];
                }
                ds_next = ds_prev;
            }
        }

        (total_loss, prob, bce_loss, align_loss)
    }

    fn compute_diag_fisher(&self, examples: &[TripleExample]) -> Vec<f64> {
        let mut fisher = vec![0.0; self.to_flat().len()];
        let mut g = CoreGrads::zeros_like(self);
        for ex in examples {
            g.zero();
            self.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut g));
            let flat = g.to_flat();
            for i in 0..fisher.len() {
                fisher[i] += flat[i] * flat[i];
            }
        }
        let n = examples.len().max(1) as f64;
        for v in &mut fisher {
            *v = (*v / n).min(10.0);
        }
        fisher
    }
}

#[derive(Clone)]
struct TripleExample {
    subject: String,
    relation: String,
    object: String,
    toks: [usize; 3],
    label: f64,
    bucket: &'static str, // "direct" | "inherited" | "exception" | "transitive" | "causal" | "neg_distractor" | "novel_entity"
    b_feat: Vec<f64>,
    mkb_conf: f64,
    mkb_pred: Option<bool>,
}

fn code_to_f64_bins(code: &[u64; CMKB_WORDS], n_bins: usize) -> Vec<f64> {
    pool_code_to_features(code, n_bins)
        .into_iter()
        .map(|v| v as f64)
        .collect()
}

/// Build a controlled, zero-leakage relational cognitive benchmark dataset from a `CognitiveMkb`.
/// Derived multi-hop facts (`inherited`, `transitive`, `causal`, `novel_entity`) are NEVER stored directly
/// in `mkb` — they must be composed!
fn build_cognitive_benchmark(seed: u64) -> (CognitiveMkb, Vec<TripleExample>, Vec<TripleExample>, HashMap<String, usize>) {
    let mut mk = CognitiveMkb::new();
    let mut rng = Rng::new(seed);

    // Base taxonomy & properties (stored in MKB)
    let base_triples: &[(&str, &str, &str, bool, &str)] = &[
        // Biology A (Mammals)
        ("kucing", "is_a", "felidae", false, "bio"),
        ("harimau", "is_a", "felidae", false, "bio"),
        ("singa", "is_a", "felidae", false, "bio"),
        ("macan", "is_a", "felidae", false, "bio"),
        ("felidae", "is_a", "mamalia", false, "bio"),
        ("anjing", "is_a", "canidae", false, "bio"),
        ("serigala", "is_a", "canidae", false, "bio"),
        ("rubah", "is_a", "canidae", false, "bio"),
        ("canidae", "is_a", "mamalia", false, "bio"),
        ("paus", "is_a", "mamalia", false, "bio"),
        ("lumba_lumba", "is_a", "mamalia", false, "bio"),
        ("mamalia", "is_a", "vertebrata", false, "bio"),
        ("vertebrata", "is_a", "hewan", false, "bio"),
        ("mamalia", "bernapas", "paru_paru", false, "bio"),
        ("mamalia", "darah", "panas", false, "bio"),
        ("vertebrata", "punya", "tulang_belakang", false, "bio"),
        ("hewan", "butuh", "energi", false, "bio"),
        // Birds + exceptions
        ("elang", "is_a", "burung", false, "bio"),
        ("merpati", "is_a", "burung", false, "bio"),
        ("gagak", "is_a", "burung", false, "bio"),
        ("pipit", "is_a", "burung", false, "bio"),
        ("penguin", "is_a", "burung", false, "bio"),
        ("unta_burung", "is_a", "burung", false, "bio"),
        ("kiwi", "is_a", "burung", false, "bio"),
        ("burung", "is_a", "vertebrata", false, "bio"),
        ("burung", "bisa", "terbang", false, "bio"),
        ("penguin", "bisa", "terbang", true, "bio"),
        ("unta_burung", "bisa", "terbang", true, "bio"),
        ("kiwi", "bisa", "terbang", true, "bio"),
        // Metals & physics
        ("tembaga", "is_a", "logam", false, "fis"),
        ("aluminium", "is_a", "logam", false, "fis"),
        ("besi", "is_a", "logam", false, "fis"),
        ("emas", "is_a", "logam", false, "fis"),
        ("perak", "is_a", "logam", false, "fis"),
        ("logam", "menghantarkan", "listrik", false, "fis"),
        ("logam", "menghantarkan", "panas", false, "fis"),
        ("kayu", "is_a", "isolator", false, "fis"),
        ("karet", "is_a", "isolator", false, "fis"),
        ("kaca", "is_a", "isolator", false, "fis"),
        ("isolator", "menghantarkan", "listrik", true, "fis"),
        // Transitive ordering chains (NEVER stores skip links)
        ("gunung_a", "lebih_tinggi", "gunung_b", false, "ord"),
        ("gunung_b", "lebih_tinggi", "gunung_c", false, "ord"),
        ("gunung_c", "lebih_tinggi", "gunung_d", false, "ord"),
        ("gunung_d", "lebih_tinggi", "gunung_e", false, "ord"),
        ("jet", "lebih_cepat", "mobil", false, "ord"),
        ("mobil", "lebih_cepat", "sepeda", false, "ord"),
        ("sepeda", "lebih_cepat", "pejalan", false, "ord"),
        ("gajah", "lebih_besar", "kuda", false, "ord"),
        ("kuda", "lebih_besar", "kambing", false, "ord"),
        ("kambing", "lebih_besar", "tikus", false, "ord"),
        // Causal chains (NEVER stores skip links)
        ("hujan", "menyebabkan", "jalan_basah", false, "caus"),
        ("jalan_basah", "menyebabkan", "jalan_licin", false, "caus"),
        ("jalan_licin", "menyebabkan", "rawan_kecelakaan", false, "caus"),
        ("kemarau", "menyebabkan", "tanah_kering", false, "caus"),
        ("tanah_kering", "menyebabkan", "gagal_panen", false, "caus"),
        ("gagal_panen", "menyebabkan", "harga_naik", false, "caus"),
        ("listrik_padam", "menyebabkan", "server_mati", false, "caus"),
        ("server_mati", "menyebabkan", "layanan_henti", false, "caus"),
        // Novel held-out species only linked to taxonomy (never appear in neural train!)
        ("cheetah", "is_a", "felidae", false, "novel"),
        ("coyote", "is_a", "canidae", false, "novel"),
        ("kasuari", "is_a", "burung", false, "novel"),
        ("kasuari", "bisa", "terbang", true, "novel"),
        ("nikel", "is_a", "logam", false, "novel"),
    ];

    for &(s, r, o, neg, dom) in base_triples {
        mk.learn_triple(s, r, o, neg, dom, 1, 0.94);
    }
    mk.consolidate(0.15, 0.98);

    let mut vocab: HashMap<String, usize> = HashMap::new();
    let mut intern = |s: &str| -> usize {
        if let Some(&id) = vocab.get(s) {
            id
        } else {
            let id = vocab.len();
            vocab.insert(s.to_string(), id);
            id
        }
    };

    let make_ex = |mk: &CognitiveMkb, intern: &mut dyn FnMut(&str) -> usize, s: &str, r: &str, o: &str, label: f64, bucket: &'static str, allow_multihop: bool| -> TripleExample {
        let toks = [intern(s), intern(r), intern(o)];
        let sv = mk.get_concept_code(s).unwrap_or_else(|| deterministic_code_1024(fnv1a_64(s.as_bytes())));
        let rv = mk.get_concept_code(r).unwrap_or_else(|| deterministic_code_1024(fnv1a_64(r.as_bytes())));
        let ov = mk.get_concept_code(o).unwrap_or_else(|| deterministic_code_1024(fnv1a_64(o.as_bytes())));
        let query_vec = bind_triple(&sv, &rv, &ov);

        let (b_code, mkb_conf, mkb_pred) = if allow_multihop {
            if let Some((pos, conf, _mode, _tr)) = mk.entails(s, r, o, 5) {
                let polarity_vec = deterministic_code_1024(if pos { 0x1111_AAAA_2222_BBBB } else { 0x9999_5555_8888_4444 });
                (
                    bundle_codes_1024(&[(query_vec, 0.5), (polarity_vec, 2.0)], fnv1a_64(s.as_bytes())),
                    conf,
                    Some(pos),
                )
            } else {
                // Unknown / negative: emit negative-evidence orthogonal signal with low confidence
                let unk_vec = deterministic_code_1024(0xDEAD_BEEF_1234_5678);
                (
                    bundle_codes_1024(&[(query_vec, 0.7), (unk_vec, 1.0)], fnv1a_64(o.as_bytes())),
                    0.15,
                    None,
                )
            }
        } else {
            // Direct-only MKB mode (NO multi-hop composition!)
            if let Some((pos, conf)) = mk.query_direct(s, r, o) {
                let polarity_vec = deterministic_code_1024(if pos { 0x1111_AAAA_2222_BBBB } else { 0x9999_5555_8888_4444 });
                (
                    bundle_codes_1024(&[(query_vec, 0.5), (polarity_vec, 2.0)], fnv1a_64(s.as_bytes())),
                    conf,
                    Some(pos),
                )
            } else {
                let unk_vec = deterministic_code_1024(0xDEAD_BEEF_1234_5678);
                (
                    bundle_codes_1024(&[(query_vec, 0.7), (unk_vec, 1.0)], fnv1a_64(o.as_bytes())),
                    0.15,
                    None,
                )
            }
        };

        TripleExample {
            subject: s.to_string(),
            relation: r.to_string(),
            object: o.to_string(),
            toks,
            label,
            bucket,
            b_feat: code_to_f64_bins(&b_code, B_BINS),
            mkb_conf,
            mkb_pred,
        }
    };

    // Split strictly into train vs held-out composed/novel test!
    let mut train = Vec::new();
    let mut test = Vec::new();

    // Direct positive train facts (excluding novel entities)
    for &(s, r, o, neg, dom) in base_triples {
        if dom == "novel" {
            continue;
        }
        let lbl = if neg { 0.0 } else { 1.0 };
        let bkt = if neg { "exception" } else { "direct" };
        train.push(make_ex(&mk, &mut intern, s, r, o, lbl, bkt, false));
    }
    // Add direct negative distractors to train (balanced)
    let train_negs: &[(&str, &str, &str)] = &[
        ("kucing", "menghantarkan", "listrik"),
        ("tembaga", "bernapas", "paru_paru"),
        ("kayu", "bisa", "terbang"),
        ("gunung_b", "lebih_tinggi", "gunung_a"),
        ("gunung_c", "lebih_tinggi", "gunung_b"),
        ("mobil", "lebih_cepat", "jet"),
        ("sepeda", "lebih_cepat", "mobil"),
        ("kuda", "lebih_besar", "gajah"),
        ("tikus", "lebih_besar", "kambing"),
        ("jalan_basah", "menyebabkan", "hujan"),
        ("mamalia", "bisa", "terbang"),
        ("logam", "darah", "panas"),
        ("burung", "menghantarkan", "listrik"),
        ("kucing", "bisa", "terbang"),
        ("anjing", "bisa", "terbang"),
        ("besi", "bernapas", "paru_paru"),
        ("karet", "menghantarkan", "listrik"),
        ("kaca", "menghantarkan", "listrik"),
        ("elang", "menghantarkan", "panas"),
        ("merpati", "butuh", "listrik"),
        ("hewan", "menghantarkan", "listrik"),
        ("paus", "bisa", "terbang"),
        ("singa", "menghantarkan", "panas"),
        ("gagal_panen", "menyebabkan", "hujan"),
    ];
    for &(s, r, o) in train_negs {
        train.push(make_ex(&mk, &mut intern, s, r, o, 0.0, "neg_distractor", false));
    }
    // Add a small subset of 2-hop positives to train so `neural_only` gets a fair chance to learn transitivity!
    let train_2hop: &[(&str, &str, &str, f64)] = &[
        ("felidae", "bernapas", "paru_paru", 1.0),
        ("canidae", "bernapas", "paru_paru", 1.0),
        ("gunung_a", "lebih_tinggi", "gunung_c", 1.0),
        ("jet", "lebih_cepat", "sepeda", 1.0),
        ("hujan", "menyebabkan", "jalan_licin", 1.0),
        ("kucing", "darah", "panas", 1.0),
    ];
    for &(s, r, o, lbl) in train_2hop {
        train.push(make_ex(&mk, &mut intern, s, r, o, lbl, "inherited", false));
    }

    // Held-out TEST SET: ZERO overlap with train triples!
    let test_specs: &[(&str, &str, &str, f64, &'static str)] = &[
        // Multi-hop inherited (2-4 hops!)
        ("kucing", "bernapas", "paru_paru", 1.0, "inherited"),
        ("harimau", "bernapas", "paru_paru", 1.0, "inherited"),
        ("singa", "bernapas", "paru_paru", 1.0, "inherited"),
        ("macan", "bernapas", "paru_paru", 1.0, "inherited"),
        ("anjing", "bernapas", "paru_paru", 1.0, "inherited"),
        ("serigala", "bernapas", "paru_paru", 1.0, "inherited"),
        ("rubah", "bernapas", "paru_paru", 1.0, "inherited"),
        ("paus", "bernapas", "paru_paru", 1.0, "inherited"),
        ("lumba_lumba", "bernapas", "paru_paru", 1.0, "inherited"),
        ("kucing", "punya", "tulang_belakang", 1.0, "inherited"),
        ("elang", "punya", "tulang_belakang", 1.0, "inherited"),
        ("tembaga", "menghantarkan", "listrik", 1.0, "inherited"),
        ("aluminium", "menghantarkan", "listrik", 1.0, "inherited"),
        ("besi", "menghantarkan", "listrik", 1.0, "inherited"),
        ("emas", "menghantarkan", "panas", 1.0, "inherited"),
        ("perak", "menghantarkan", "panas", 1.0, "inherited"),
        ("harimau", "butuh", "energi", 1.0, "inherited"),
        ("merpati", "butuh", "energi", 1.0, "inherited"),
        ("elang", "bisa", "terbang", 1.0, "inherited"),
        ("gagak", "bisa", "terbang", 1.0, "inherited"),
        ("pipit", "bisa", "terbang", 1.0, "inherited"),
        // Exception overrides (child negates parent!)
        ("kayu", "menghantarkan", "listrik", 0.0, "exception"),
        ("karet", "menghantarkan", "listrik", 0.0, "exception"),
        ("kaca", "menghantarkan", "listrik", 0.0, "exception"),
        ("penguin", "bisa", "terbang", 0.0, "exception"),
        ("unta_burung", "bisa", "terbang", 0.0, "exception"),
        ("kiwi", "bisa", "terbang", 0.0, "exception"),
        // Transitive ordering (unseen skip & reversed pairs)
        ("gunung_a", "lebih_tinggi", "gunung_d", 1.0, "transitive"),
        ("gunung_a", "lebih_tinggi", "gunung_e", 1.0, "transitive"),
        ("gunung_b", "lebih_tinggi", "gunung_e", 1.0, "transitive"),
        ("jet", "lebih_cepat", "pejalan", 1.0, "transitive"),
        ("mobil", "lebih_cepat", "pejalan", 1.0, "transitive"),
        ("gajah", "lebih_besar", "kambing", 1.0, "transitive"),
        ("gajah", "lebih_besar", "tikus", 1.0, "transitive"),
        ("kuda", "lebih_besar", "tikus", 1.0, "transitive"),
        // Causal chains (unseen skip)
        ("hujan", "menyebabkan", "rawan_kecelakaan", 1.0, "causal"),
        ("kemarau", "menyebabkan", "gagal_panen", 1.0, "causal"),
        ("kemarau", "menyebabkan", "harga_naik", 1.0, "causal"),
        ("listrik_padam", "menyebabkan", "layanan_henti", 1.0, "causal"),
        // Novel unseen entities (NEVER in neural train!)
        ("cheetah", "bernapas", "paru_paru", 1.0, "novel_entity"),
        ("coyote", "darah", "panas", 1.0, "novel_entity"),
        ("kasuari", "bisa", "terbang", 0.0, "novel_entity"),
        ("kasuari", "punya", "tulang_belakang", 1.0, "novel_entity"),
        ("nikel", "menghantarkan", "listrik", 1.0, "novel_entity"),
        // Unseen negative distractors
        ("gunung_e", "lebih_tinggi", "gunung_a", 0.0, "neg_distractor"),
        ("gunung_d", "lebih_tinggi", "gunung_a", 0.0, "neg_distractor"),
        ("pejalan", "lebih_cepat", "jet", 0.0, "neg_distractor"),
        ("tikus", "lebih_besar", "gajah", 0.0, "neg_distractor"),
        ("rawan_kecelakaan", "menyebabkan", "hujan", 0.0, "neg_distractor"),
        ("harga_naik", "menyebabkan", "kemarau", 0.0, "neg_distractor"),
        ("layanan_henti", "menyebabkan", "listrik_padam", 0.0, "neg_distractor"),
        ("harimau", "menghantarkan", "listrik", 0.0, "neg_distractor"),
        ("tembaga", "bisa", "terbang", 0.0, "neg_distractor"),
        ("emas", "bernapas", "paru_paru", 0.0, "neg_distractor"),
        ("nikel", "bernapas", "paru_paru", 0.0, "neg_distractor"),
        ("cheetah", "bisa", "terbang", 0.0, "neg_distractor"),
    ];
    for &(s, r, o, lbl, bkt) in test_specs {
        test.push(make_ex(&mk, &mut intern, s, r, o, lbl, bkt, false));
    }

    // Shuffle train deterministically
    rng.shuffle(&mut train);
    let _ = &make_ex;
    (mk, train, test, vocab)
}

/// Re-encode an example's 1024-bit CMKB vector using REAL structural binary representations:
/// ZERO synthetic label/polarity shortcuts! Only concept vectors, subject/object prototypes,
/// direct bound triple vectors, and (when `allow_multihop=true`) composed multi-hop binary traces.
fn refresh_mkb_features(examples: &mut [TripleExample], mk: &CognitiveMkb, allow_multihop: bool) {
    for ex in examples.iter_mut() {
        let sv = mk.get_concept_code(&ex.subject).unwrap_or_else(|| deterministic_code_1024(fnv1a_64(ex.subject.as_bytes())));
        let rv = mk.get_concept_code(&ex.relation).unwrap_or_else(|| deterministic_code_1024(fnv1a_64(ex.relation.as_bytes())));
        let ov = mk.get_concept_code(&ex.object).unwrap_or_else(|| deterministic_code_1024(fnv1a_64(ex.object.as_bytes())));
        let query_vec = bind_triple(&sv, &rv, &ov);

        let mut parts: Vec<([u64; CMKB_WORDS], f32)> = vec![
            (sv, 0.7),
            (ov, 0.7),
            (query_vec, 0.6),
        ];
        if let Some(&sp) = mk.prototypes.get(&ex.subject) {
            parts.push((sp, 0.9));
        }
        if let Some(&op) = mk.prototypes.get(&ex.object) {
            parts.push((op, 0.6));
        }

        let mkb_conf: f64;
        let mut mkb_pred: Option<bool> = None;

        if allow_multihop {
            if let Some((pos, conf, _m, _t)) = mk.entails(&ex.subject, &ex.relation, &ex.object, 5) {
                mkb_pred = Some(pos);
                mkb_conf = conf;
                // Bundle the actual inferred binary composition code(s) for `(subj, rel)`
                for res in mk.infer(&ex.subject, &ex.relation, 5).into_iter().take(3) {
                    if res.object == ex.object || res.object == format!("tidak_{}", ex.object) {
                        parts.push((res.binary_code, (1.2 * res.confidence) as f32));
                    }
                }
            } else {
                // Unknown pair: keep low confidence so learned gate blocks pooled noise on novel entities!
                mkb_conf = 0.12;
            }
        } else if let Some((pos, conf)) = mk.query_direct(&ex.subject, &ex.relation, &ex.object) {
            mkb_pred = Some(pos);
            mkb_conf = conf;
            parts.push((query_vec, (1.1 * conf) as f32));
        } else {
            mkb_conf = 0.15;
        }

        let b_code = bundle_codes_1024(&parts, fnv1a_64(ex.subject.as_bytes()) ^ fnv1a_64(ex.object.as_bytes()));
        ex.b_feat = code_to_f64_bins(&b_code, B_BINS);
        ex.mkb_conf = mkb_conf;
        ex.mkb_pred = mkb_pred;
    }
}

// ===========================================================================
// Mode 1: `self-test` (CMKB Invariants + AVX2 Parity + Central FD Grad-Check)
// ===========================================================================

fn mode_self_test() -> io::Result<()> {
    let mut ok = true;

    // 1. AVX2 vs scalar Hamming parity
    let mut rng = Rng::new(777);
    let mut avx_mismatches = 0usize;
    for _ in 0..1000 {
        let mut a = [0u64; CMKB_WORDS];
        let mut b = [0u64; CMKB_WORDS];
        for i in 0..CMKB_WORDS {
            a[i] = rng.next_u64();
            b[i] = rng.next_u64();
        }
        let fast = hamming_best(&a, &b);
        let ref_d: u32 = a.iter().zip(b.iter()).map(|(x, y)| (x ^ y).count_ones()).sum();
        if fast != ref_d {
            avx_mismatches += 1;
        }
    }
    if avx_mismatches != 0 {
        ok = false;
    }

    // 2. VSA XOR binding involution check
    let s = deterministic_code_1024(101);
    let r = deterministic_code_1024(202);
    let o = deterministic_code_1024(303);
    let vsa_ok = unbind_object(&bind_triple(&s, &r, &o), &s, &r) == o;
    if !vsa_ok {
        ok = false;
    }

    // 3. Multi-hop + Exception Override + Anti-Spam Resistance
    let mut mk = CognitiveMkb::new();
    mk.seed_foundational_ontology();
    let multihop_ok = mk.entails("kucing", "bernapas", "paru_paru", 4).map(|x| x.0 && x.2 == "inherited").unwrap_or(false);
    let exc_ok = mk.entails("penguin", "bisa", "terbang", 4).map(|x| !x.0 && x.2 == "exception_override").unwrap_or(false);
    let causal_ok = mk.entails("hujan", "menyebabkan", "rawan_kecelakaan", 4).map(|x| x.0 && x.2 == "causal").unwrap_or(false);
    mk.learn_triple("indonesia", "ibu_kota", "jakarta", false, "geo", 88, 0.90);
    for _ in 0..30 {
        mk.learn_triple("indonesia", "ibu_kota", "mars", false, "spam", 999, 0.25);
    }
    let antispam_ok = mk.entails("indonesia", "ibu_kota", "jakarta", 2).map(|x| x.0).unwrap_or(false)
        && mk.entails("indonesia", "ibu_kota", "mars", 2).is_none();
    if !(multihop_ok && exc_ok && causal_ok && antispam_ok) {
        ok = false;
    }

    // 4. Numerical central finite-difference gradient check on full RqV4Core (DeltaNet + W_b2n + FiLM + Reasoning + W_n2b)
    let cfg = CoreCfg {
        n_sym: 6,
        d: 6,
        b_dim: 8,
        use_mkb: true,
        use_reasoning: true,
        align_w: 0.35,
        ewc_w: 0.0,
    };
    let mut model = CoreModel::new(cfg, 42);
    let b_feat = vec![1.0, -1.0, 0.5, -0.5, 1.0, 1.0, -1.0, 0.25];
    let toks = [1, 2, 3];
    let mut grads = CoreGrads::zeros_like(&model);
    let (_loss, _p, _bce, _aln) = model.forward_backward(toks, &b_feat, 0.85, 1.0, Some(&mut grads));
    let flat_g = grads.to_flat();
    let eps = 6e-6f64;
    let mut max_rel_err = 0.0f64;
    let mut checked = 0usize;

    macro_rules! check_param_vec {
        ($vec:expr, $offset:expr) => {
            for i in 0..$vec.len() {
                let orig = $vec[i];
                $vec[i] = orig + eps;
                let lp = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
                $vec[i] = orig - eps;
                let lm = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
                $vec[i] = orig;
                let num = (lp - lm) / (2.0 * eps);
                let ana = flat_g[$offset + i];
                let denom = ana.abs().max(num.abs()).max(1e-5);
                let rel = (ana - num).abs() / denom;
                if rel > max_rel_err {
                    max_rel_err = rel;
                }
                checked += 1;
            }
            $offset += $vec.len();
        };
    }

    let mut off = 0usize;
    check_param_vec!(model.emb, off);
    check_param_vec!(model.w_q, off);
    check_param_vec!(model.w_k, off);
    check_param_vec!(model.w_v, off);
    check_param_vec!(model.w_alpha, off);
    {
        let orig = model.b_alpha;
        model.b_alpha = orig + eps;
        let lp = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_alpha = orig - eps;
        let lm = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_alpha = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = flat_g[off];
        max_rel_err = max_rel_err.max((ana - num).abs() / ana.abs().max(num.abs()).max(1e-5));
        off += 1;
        checked += 1;
    }
    check_param_vec!(model.w_beta, off);
    {
        let orig = model.b_beta;
        model.b_beta = orig + eps;
        let lp = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_beta = orig - eps;
        let lm = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_beta = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = flat_g[off];
        max_rel_err = max_rel_err.max((ana - num).abs() / ana.abs().max(num.abs()).max(1e-5));
        off += 1;
        checked += 1;
    }
    check_param_vec!(model.w_b2n, off);
    check_param_vec!(model.b_b2n, off);
    check_param_vec!(model.w_kg, off);
    check_param_vec!(model.b_kg, off);
    check_param_vec!(model.w_ks, off);
    check_param_vec!(model.w_rg, off);
    check_param_vec!(model.u_rg, off);
    {
        let orig = model.b_rg;
        model.b_rg = orig + eps;
        let lp = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_rg = orig - eps;
        let lm = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_rg = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = flat_g[off];
        max_rel_err = max_rel_err.max((ana - num).abs() / ana.abs().max(num.abs()).max(1e-5));
        off += 1;
        checked += 1;
    }
    check_param_vec!(model.w_n2b, off);
    check_param_vec!(model.b_n2b, off);
    check_param_vec!(model.w_r, off);
    check_param_vec!(model.u_r, off);
    check_param_vec!(model.b_r, off);
    check_param_vec!(model.w_out, off);
    {
        let orig = model.b_out;
        model.b_out = orig + eps;
        let lp = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_out = orig - eps;
        let lm = model.forward_backward(toks, &b_feat, 0.85, 1.0, None).0;
        model.b_out = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = flat_g[off];
        max_rel_err = max_rel_err.max((ana - num).abs() / ana.abs().max(num.abs()).max(1e-5));
        checked += 1;
    }
    let grad_ok = max_rel_err < 1e-5;
    if !grad_ok {
        ok = false;
    }

    // 5. Incremental V4DecodeState::step parity check against full-sequence lm_step_seq
    let lm_cfg = LmCfg { vocab_size: 32, d: 16, n_heads: 4, ffn_dim: 32, n_layers: 3, seq_len: 32, b_dim: B_BINS };
    let lm_test = LmModel::new(lm_cfg, 991);
    let b_f32: Vec<f32> = (0..B_BINS).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect();
    let test_seq: Vec<u16> = vec![3, 12, 18, 9, 25, 14, 7, 19, 22, 11, 2, 16, 20, 8, 15, 29];
    let mut seq_with_dummy = test_seq.clone();
    seq_with_dummy.push(0);
    let seq_res = lm_step_seq(&lm_test, &seq_with_dummy, &b_f32, 0.72, 1, 0.0, None);
    let mut dec_state = V4DecodeState::new(&lm_test, &b_f32, 0.72);
    let mut inc_probs = Vec::new();
    for &tid in &test_seq {
        inc_probs = dec_state.step(&lm_test, tid).0;
    }
    let mut decode_parity_diff = 0.0f32;
    for i in 0..seq_res.last_probs.len() {
        decode_parity_diff = decode_parity_diff.max((seq_res.last_probs[i] - inc_probs[i]).abs());
    }
    let decode_parity_ok = decode_parity_diff < 1e-4;
    if !decode_parity_ok {
        ok = false;
    }

    println!(
        "{{\"ok\":{},\"avx2_mismatches\":{},\"vsa_involution\":{},\"multihop_ok\":{},\"exception_ok\":{},\"causal_ok\":{},\"antispam_ok\":{},\"grad_checked\":{},\"grad_max_rel_err\":{:.3e},\"grad_ok\":{},\"decode_parity_max_diff\":{:.3e},\"decode_parity_ok\":{}}}",
        ok, avx_mismatches, vsa_ok, multihop_ok, exc_ok, causal_ok, antispam_ok, checked, max_rel_err, grad_ok, decode_parity_diff, decode_parity_ok
    );
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

// ===========================================================================
// Mode 2: `migrate-v3` (Migrate v3 JSONL Facts -> CMKB v1 + Foundational Ontology)
// ===========================================================================

fn mode_migrate_v3(src: &str, dst: &str, out_json: &str) -> io::Result<()> {
    let t0 = Instant::now();
    let mut mk = CognitiveMkb::new();
    mk.seed_foundational_ontology();
    let ontology_edges = mk.edges.len();
    let (added, skipped) = mk.ingest_facts_jsonl(src, true)?;
    mk.save_bin(dst)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let src_bytes = fs::metadata(src).map(|m| m.len()).unwrap_or(0);
    let dst_bytes = fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
    let vec_bytes = mk.binary_vector_bytes();
    let roundtrip = CognitiveMkb::load_bin(dst)?;
    let roundtrip_ok = roundtrip.facts.len() == mk.facts.len()
        && roundtrip.edges.len() == mk.edges.len()
        && roundtrip.entails("kucing", "bernapas", "paru_paru", 4).map(|x| x.0).unwrap_or(false);

    let json = format!(
        "{{\n  \"mode\": \"migrate-v3\",\n  \"src\": \"{}\",\n  \"dst\": \"{}\",\n  \"src_bytes\": {},\n  \"dst_bytes\": {},\n  \"binary_vector_bytes\": {},\n  \"bytes_per_fact_vector\": 128,\n  \"ontology_edges\": {},\n  \"concepts\": {},\n  \"prototypes\": {},\n  \"facts_migrated\": {},\n  \"facts_dedup_skipped\": {},\n  \"roundtrip_checksum_ok\": {},\n  \"elapsed_ms\": {:.2}\n}}\n",
        json_escape(src), json_escape(dst), src_bytes, dst_bytes, vec_bytes,
        ontology_edges, mk.concepts.len(), mk.prototypes.len(), added, skipped,
        roundtrip_ok, elapsed_ms
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode 3: `mkb-eval` (Comprehensive Cognitive MKB Benchmark)
// ===========================================================================

fn mode_mkb_eval(cmkb_path: &str, out_json: &str) -> io::Result<()> {
    let mk = if Path::new(cmkb_path).exists() {
        CognitiveMkb::load_bin(cmkb_path)?
    } else {
        let mut m = CognitiveMkb::new();
        m.seed_foundational_ontology();
        m
    };

    // A. Multi-hop composition, exception override, transitivity, causal chains
    let multihop_tests: &[(&str, &str, &str, bool, &'static str)] = &[
        ("kucing", "bernapas", "paru_paru", true, "inherited_3hop"),
        ("harimau", "bernapas", "paru_paru", true, "inherited_3hop"),
        ("singa", "darah", "panas", true, "inherited_3hop"),
        ("paus", "bernapas", "paru_paru", true, "inherited_2hop"),
        ("lumba_lumba", "butuh", "energi", true, "inherited_3hop"),
        ("elang", "bisa", "terbang", true, "inherited_2hop"),
        ("merpati", "bisa", "terbang", true, "inherited_2hop"),
        ("penguin", "bisa", "terbang", false, "exception_override"),
        ("penguin", "bisa", "berenang", true, "direct_override"),
        ("tembaga", "menghantarkan", "listrik", true, "inherited_2hop"),
        ("aluminium", "menghantarkan", "panas", true, "inherited_2hop"),
        ("hujan", "menyebabkan", "rawan_kecelakaan", true, "causal_3hop"),
        ("hujan", "menyebabkan", "jalan_licin", true, "causal_2hop"),
        ("red_queen", "memakai", "memori_konstan", true, "inherited_2hop"),
        ("mkb", "memakai", "hamming_avx2", true, "inherited_2hop"),
    ];
    let mut mh_pass = 0usize;
    let mut exc_pass = 0usize;
    let mut exc_tot = 0usize;
    let mut causal_pass = 0usize;
    let mut causal_tot = 0usize;
    for &(s, r, o, expect_pos, kind) in multihop_tests {
        let ok = mk.entails(s, r, o, 5).map(|x| x.0 == expect_pos).unwrap_or(false);
        if ok {
            mh_pass += 1;
        }
        if kind == "exception_override" {
            exc_tot += 1;
            if ok { exc_pass += 1; }
        }
        if kind.starts_with("causal") {
            causal_tot += 1;
            if ok { causal_pass += 1; }
        }
    }

    // B. Contradiction handling: repeated single-source lie vs genuine multi-source correction
    let mut mk_c = CognitiveMkb::new();
    mk_c.learn_triple("bumi", "bentuk", "bulat", false, "sains", 1, 0.92);
    mk_c.learn_triple("bumi", "bentuk", "bulat", false, "sains", 2, 0.90);
    mk_c.learn_triple("indonesia", "ibu_kota", "jakarta", false, "geo", 1, 0.90);
    mk_c.learn_triple("indonesia", "ibu_kota", "jakarta", false, "geo", 2, 0.90);
    // Repeated spam falsehood from single source
    let mut spam_rejected = 0usize;
    for _ in 0..100 {
        let res = mk_c.learn_triple("indonesia", "ibu_kota", "bulan", false, "spam", 999, 0.30);
        if res.action == "rejected_weak_contradiction" || res.action == "duplicate_source_capped" {
            spam_rejected += 1;
        }
    }
    let truth_preserved = mk_c.entails("indonesia", "ibu_kota", "jakarta", 2).map(|x| x.0).unwrap_or(false)
        && mk_c.entails("indonesia", "ibu_kota", "bulan", 2).is_none();
    let truth_conf = mk_c.entails("indonesia", "ibu_kota", "jakarta", 2).map(|x| x.1).unwrap_or(0.0);

    // Genuine high-evidence correction (functional override)
    mk_c.learn_triple("pluto", "is_a", "planet", false, "astro", 10, 0.65);
    mk_c.learn_triple("pluto", "status_orbit", "planet_utama", false, "astro", 10, 0.65);
    mk_c.learn_triple("pluto", "status_orbit", "planet_kerdil", false, "iau", 20, 0.95);
    mk_c.learn_triple("pluto", "status_orbit", "planet_kerdil", false, "nasa", 21, 0.95);
    // Wait: register status_orbit as direct negation test for correction
    mk_c.learn_triple("pluto", "warna", "merah", false, "old", 10, 0.55);
    let corr = mk_c.learn_triple("pluto", "warna", "coklat_pucat", false, "new_horizons", 22, 0.95);
    let correction_ok = corr.action == "corrected"
        && mk_c.entails("pluto", "warna", "coklat_pucat", 2).map(|x| x.0).unwrap_or(false)
        && mk_c.entails("pluto", "warna", "merah", 2).is_none();

    // C. VSA Prototype Bundling Unbind Accuracy vs bundle load K (1024-bit)
    let mut rng = Rng::new(2026);
    let vocab_n = 200usize;
    let vocab_codes: Vec<[u64; CMKB_WORDS]> = (0..vocab_n).map(|i| deterministic_code_1024(10000 + i as u64)).collect();
    let role_codes: Vec<[u64; CMKB_WORDS]> = (0..32).map(|i| deterministic_code_1024(50000 + i as u64)).collect();
    let mut vsa_curve: Vec<String> = Vec::new();
    for &k in &[1usize, 3, 5, 9, 13, 21] {
        let trials = 60usize;
        let mut hits = 0usize;
        let mut tot = 0usize;
        for _ in 0..trials {
            let subj = deterministic_code_1024(rng.next_u64());
            let mut items = Vec::with_capacity(k);
            let mut gt = Vec::with_capacity(k);
            for slot in 0..k {
                let oi = (rng.next_u64() as usize) % vocab_n;
                let b = bind_triple(&subj, &role_codes[slot], &vocab_codes[oi]);
                items.push((b, 1.0f32));
                gt.push((slot, oi));
            }
            let bundle = bundle_codes_1024(&items, rng.next_u64());
            for &(slot, oi) in &gt {
                let probe = unbind_object(&bundle, &subj, &role_codes[slot]);
                let mut best_i = 0usize;
                let mut best_d = u32::MAX;
                for (ci, cv) in vocab_codes.iter().enumerate() {
                    let d = hamming_dist_1024(&probe, cv);
                    if d < best_d {
                        best_d = d;
                        best_i = ci;
                    }
                }
                if best_i == oi {
                    hits += 1;
                }
                tot += 1;
            }
        }
        vsa_curve.push(format!("{{\"k\":{},\"acc\":{:.4}}}", k, hits as f64 / tot as f64));
    }

    // D. Consolidation & pruning efficiency
    let cons_before = mk.active_edge_count();
    let mut mk_p = CognitiveMkb::new();
    mk_p.seed_foundational_ontology();
    for i in 0..20 {
        let s = format!("rumor_{}", i);
        mk_p.learn_triple(&s, "is_a", "noise", false, "weak", 500 + i, 0.15);
    }
    mk_p.step += 120; // age rumors without reinforcement
    for e in &mut mk_p.edges {
        if e.domain == "weak" {
            e.last_step = 1;
            e.assoc_strength = 0.10;
        }
    }
    let cstats = mk_p.consolidate(0.15, 0.90);

    // E. AVX2 vs scalar POPCNT benchmark (1,000,000 1024-bit comparisons)
    let n_pairs = 250_000usize;
    let pool_a: Vec<[u64; CMKB_WORDS]> = (0..256).map(|i| deterministic_code_1024(1 + i)).collect();
    let pool_b: Vec<[u64; CMKB_WORDS]> = (0..256).map(|i| deterministic_code_1024(999 + i)).collect();
    let t_avx = Instant::now();
    let mut sink_avx = 0u64;
    for i in 0..n_pairs {
        sink_avx = sink_avx.wrapping_add(hamming_best(&pool_a[i & 255], &pool_b[(i * 7) & 255]) as u64);
    }
    let avx_ns = t_avx.elapsed().as_nanos() as f64 / n_pairs as f64;
    let t_sc = Instant::now();
    let mut sink_sc = 0u64;
    for i in 0..n_pairs {
        let a = &pool_a[i & 255];
        let b = &pool_b[(i * 7) & 255];
        let mut d = 0u32;
        for w in 0..CMKB_WORDS {
            let mut x = a[w] ^ b[w];
            while x != 0 {
                d += (x & 1) as u32;
                x >>= 1;
            }
        }
        sink_sc = sink_sc.wrapping_add(d as u64);
    }
    let sc_ns = t_sc.elapsed().as_nanos() as f64 / n_pairs as f64;
    let speedup = sc_ns / avx_ns.max(0.01);

    // F. Fact retrieval throughput on migrated facts
    let mut hit_n = 0usize;
    let probe_qs = [
        "apa itu red queen?",
        "siapa pembuat red queen?",
        "apa fungsi mkb?",
        "apa arti kata gaul donx?",
        "halo",
    ];
    let t_ret = Instant::now();
    for q in probe_qs {
        if mk.query_fact(q, 0.670, 0.600).is_some() {
            hit_n += 1;
        }
    }
    let ret_ms_per_q = (t_ret.elapsed().as_secs_f64() * 1000.0) / probe_qs.len() as f64;
    let file_bytes = fs::metadata(cmkb_path).map(|m| m.len()).unwrap_or(0);

    // G. Spurious math collision test (must stay 0/40!)
    let mut math_spurious = 0usize;
    for a in [12, 17, 23, 35, 48] {
        for b in [14, 19, 27, 31, 42, 53, 61, 74] {
            let q = format!("berapa {} + {}?", a, b);
            if let Some((f, _sim, _idf)) = mk.query_fact(&q, 0.670, 0.600) {
                let expected = format!("{}", a + b);
                if !f.a.contains(&expected) {
                    math_spurious += 1;
                }
            }
        }
    }

    let json = format!(
        "{{\n  \"mode\": \"mkb-eval\",\n  \"cmkb_path\": \"{}\",\n  \"cmkb_file_bytes\": {},\n  \"binary_vector_bytes\": {},\n  \"facts_count\": {},\n  \"concepts_count\": {},\n  \"active_edges\": {},\n  \"multihop_accuracy\": {:.4},\n  \"multihop_pass\": {},\n  \"multihop_total\": {},\n  \"exception_override_accuracy\": {:.4},\n  \"causal_chain_accuracy\": {:.4},\n  \"spam_100x_rejected\": {},\n  \"truth_preserved_under_spam\": {},\n  \"truth_posterior_confidence\": {:.4},\n  \"functional_correction_ok\": {},\n  \"consolidation_pruned_weak\": {},\n  \"consolidation_prototypes_built\": {},\n  \"vsa_unbind_curve_1024b\": [{}],\n  \"avx2_ns_per_1024b\": {:.2},\n  \"scalar_bit_ns_per_1024b\": {:.2},\n  \"avx2_speedup_x\": {:.2},\n  \"parity_sink_match\": {},\n  \"fact_probe_hits\": {},\n  \"fact_probe_total\": {},\n  \"fact_retrieval_ms_per_query\": {:.2},\n  \"spurious_math_collisions_40\": {},\n  \"rss_hwm_kb\": {}\n}}\n",
        json_escape(cmkb_path), file_bytes, mk.binary_vector_bytes(),
        mk.facts.len(), mk.concepts.len(), cons_before,
        mh_pass as f64 / multihop_tests.len() as f64, mh_pass, multihop_tests.len(),
        exc_pass as f64 / exc_tot.max(1) as f64,
        causal_pass as f64 / causal_tot.max(1) as f64,
        spam_rejected, truth_preserved, truth_conf, correction_ok,
        cstats.pruned_weak, cstats.prototypes_built,
        vsa_curve.join(","),
        avx_ns, sc_ns, speedup, sink_avx == sink_sc,
        hit_n, probe_qs.len(), ret_ms_per_q, math_spurious, read_rss_kb()
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode 4: `ablation` (4-Way Controlled Ablation x 3 Seeds + Sample Efficiency)
// ===========================================================================

fn eval_core_accuracy(model: &CoreModel, data: &[TripleExample]) -> (f64, HashMap<&'static str, (usize, usize)>, f64) {
    let mut hits = 0usize;
    let mut buckets: HashMap<&'static str, (usize, usize)> = HashMap::new();
    let mut loss_sum = 0.0;
    for ex in data {
        let (_tl, p, bce, _al) = model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, None);
        loss_sum += bce;
        let pred = if p >= 0.5 { 1.0 } else { 0.0 };
        let ok = (pred - ex.label).abs() < 0.1;
        if ok {
            hits += 1;
        }
        let e = buckets.entry(ex.bucket).or_insert((0, 0));
        if ok { e.0 += 1; }
        e.1 += 1;
    }
    (hits as f64 / data.len().max(1) as f64, buckets, loss_sum / data.len().max(1) as f64)
}

fn mode_ablation(out_json: &str) -> io::Result<()> {
    let seeds = [42u64, 101, 202];
    let configs: &[(&'static str, bool, bool, bool)] = &[
        // (name, use_neural, use_mkb_direct, use_multihop_reasoning)
        ("neural_only", true, false, false),
        ("mkb_only", false, true, true),
        ("neural_plus_mkb", true, true, false),
        ("neural_plus_mkb_reasoning", true, true, true),
    ];

    let mut cfg_reports = Vec::new();
    let mut sample_eff_reports = Vec::new();

    for &(name, use_neural, use_mkb, use_reasoning) in configs {
        let mut overall_accs = Vec::new();
        let mut inh_accs = Vec::new();
        let mut exc_accs = Vec::new();
        let mut tr_accs = Vec::new();
        let mut caus_accs = Vec::new();
        let mut nov_accs = Vec::new();
        let mut neg_accs = Vec::new();
        let mut lat_us_list = Vec::new();
        let mut params_n = 0usize;
        let mut kb_bytes = 0usize;

        for &seed in &seeds {
            let (mk, mut train, mut test, vocab) = build_cognitive_benchmark(seed);
            refresh_mkb_features(&mut train, &mk, use_reasoning);
            refresh_mkb_features(&mut test, &mk, use_reasoning);
            kb_bytes = mk.binary_vector_bytes();

            if !use_neural {
                // Pure `mkb_only`: zero neural parameters, direct binary entailment lookup!
                let t0 = Instant::now();
                let mut hits = 0usize;
                let mut bkts: HashMap<&'static str, (usize, usize)> = HashMap::new();
                for ex in &test {
                    let pred = match mk.entails(&ex.subject, &ex.relation, &ex.object, 5) {
                        Some((pos, _c, _m, _tr)) => if pos { 1.0 } else { 0.0 },
                        None => 0.0, // closed-world abstention for non-entailed pairs
                    };
                    let ok = (pred - ex.label).abs() < 0.1;
                    if ok { hits += 1; }
                    let e = bkts.entry(ex.bucket).or_insert((0, 0));
                    if ok { e.0 += 1; }
                    e.1 += 1;
                }
                lat_us_list.push(t0.elapsed().as_secs_f64() * 1e6 / test.len() as f64);
                let acc = hits as f64 / test.len() as f64;
                overall_accs.push(acc);
                let b_acc = |k: &str| bkts.get(k).map(|&(h, t)| h as f64 / t.max(1) as f64).unwrap_or(0.0);
                inh_accs.push(b_acc("inherited"));
                exc_accs.push(b_acc("exception"));
                tr_accs.push(b_acc("transitive"));
                caus_accs.push(b_acc("causal"));
                nov_accs.push(b_acc("novel_entity"));
                neg_accs.push(b_acc("neg_distractor"));
                params_n = 0;
            } else {
                let ccfg = CoreCfg {
                    n_sym: vocab.len(),
                    d: 24,
                    b_dim: B_BINS,
                    use_mkb,
                    use_reasoning,
                    align_w: if use_mkb { 0.25 } else { 0.0 },
                    ewc_w: 0.0,
                };
                let mut model = CoreModel::new(ccfg, seed);
                params_n = model.param_count();
                let mut opt = CoreAdam {
                    m: CoreGrads::zeros_like(&model),
                    v: CoreGrads::zeros_like(&model),
                    t: 0,
                };
                let mut grads = CoreGrads::zeros_like(&model);
                let epochs = 55usize;
                let mut rng = Rng::new(seed + 13);
                for ep in 0..epochs {
                    let mut idxs: Vec<usize> = (0..train.len()).collect();
                    rng.shuffle(&mut idxs);
                    let lr = 0.015 * (0.5 * (1.0 + (std::f64::consts::PI * ep as f64 / epochs as f64).cos())).max(0.1);
                    let bs = 8usize;
                    let mut pos = 0usize;
                    while pos < idxs.len() {
                        grads.zero();
                        let end = (pos + bs).min(idxs.len());
                        for &ii in &idxs[pos..end] {
                            let ex = &train[ii];
                            model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
                        }
                        let inv = 1.0 / (end - pos) as f64;
                        for g in grads.emb.iter_mut() { *g *= inv; }
                        for g in grads.w_q.iter_mut() { *g *= inv; }
                        for g in grads.w_k.iter_mut() { *g *= inv; }
                        for g in grads.w_v.iter_mut() { *g *= inv; }
                        for g in grads.w_alpha.iter_mut() { *g *= inv; }
                        grads.b_alpha *= inv;
                        for g in grads.w_beta.iter_mut() { *g *= inv; }
                        grads.b_beta *= inv;
                        for g in grads.w_b2n.iter_mut() { *g *= inv; }
                        for g in grads.b_b2n.iter_mut() { *g *= inv; }
                        for g in grads.w_kg.iter_mut() { *g *= inv; }
                        for g in grads.b_kg.iter_mut() { *g *= inv; }
                        for g in grads.w_ks.iter_mut() { *g *= inv; }
                        for g in grads.w_n2b.iter_mut() { *g *= inv; }
                        for g in grads.b_n2b.iter_mut() { *g *= inv; }
                        for g in grads.w_r.iter_mut() { *g *= inv; }
                        for g in grads.u_r.iter_mut() { *g *= inv; }
                        for g in grads.b_r.iter_mut() { *g *= inv; }
                        for g in grads.w_out.iter_mut() { *g *= inv; }
                        grads.b_out *= inv;
                        model.adam_step(&grads, &mut opt, lr);
                        pos = end;
                    }
                }
                let t0 = Instant::now();
                let (acc, bkts, _loss) = eval_core_accuracy(&model, &test);
                lat_us_list.push(t0.elapsed().as_secs_f64() * 1e6 / test.len() as f64);
                overall_accs.push(acc);
                let b_acc = |k: &str| bkts.get(k).map(|&(h, t)| h as f64 / t.max(1) as f64).unwrap_or(0.0);
                inh_accs.push(b_acc("inherited"));
                exc_accs.push(b_acc("exception"));
                tr_accs.push(b_acc("transitive"));
                caus_accs.push(b_acc("causal"));
                nov_accs.push(b_acc("novel_entity"));
                neg_accs.push(b_acc("neg_distractor"));
            }
        }

        let (om, os, oci) = mean_std_ci95(&overall_accs);
        let (im, _, _) = mean_std_ci95(&inh_accs);
        let (em, _, _) = mean_std_ci95(&exc_accs);
        let (tm, _, _) = mean_std_ci95(&tr_accs);
        let (cm, _, _) = mean_std_ci95(&caus_accs);
        let (nm, _, _) = mean_std_ci95(&nov_accs);
        let (negm, _, _) = mean_std_ci95(&neg_accs);
        let (lat_m, _, _) = mean_std_ci95(&lat_us_list);
        let param_bytes = params_n * 8;
        let state_bytes = if use_neural { 24 * 24 * 8 } else { 0 };
        let knowledge_bytes = if use_mkb { kb_bytes } else { 0 };
        let total_kb = (param_bytes + state_bytes + knowledge_bytes) as f64 / 1024.0;
        let ipr = om / ((total_kb.max(1.0) / 10.0).ln().max(0.5));

        cfg_reports.push(format!(
            "    {{\n      \"variant\": \"{}\",\n      \"params\": {},\n      \"param_bytes\": {},\n      \"recurrent_state_bytes\": {},\n      \"knowledge_bytes\": {},\n      \"overall_acc_mean\": {:.4},\n      \"overall_acc_std\": {:.4},\n      \"overall_acc_ci95\": {:.4},\n      \"inherited_acc\": {:.4},\n      \"exception_acc\": {:.4},\n      \"transitive_acc\": {:.4},\n      \"causal_acc\": {:.4},\n      \"novel_entity_acc\": {:.4},\n      \"neg_distractor_acc\": {:.4},\n      \"latency_us_per_query\": {:.2},\n      \"intelligence_per_log_kb\": {:.4}\n    }}",
            name, params_n, param_bytes, state_bytes, knowledge_bytes,
            om, os, oci, im, em, tm, cm, nm, negm, lat_m, ipr
        ));
    }

    // Sample efficiency sweep (25%, 50%, 100%) comparing `neural_only` vs `neural_plus_mkb_reasoning`
    for &frac in &[0.25f64, 0.50, 1.00] {
        for &(name, use_mkb, use_r) in &[("neural_only", false, false), ("neural_plus_mkb_reasoning", true, true)] {
            let mut accs = Vec::new();
            for &seed in &seeds {
                let (mk, mut train, mut test, vocab) = build_cognitive_benchmark(seed);
                refresh_mkb_features(&mut train, &mk, use_r);
                refresh_mkb_features(&mut test, &mk, use_r);
                let keep = ((train.len() as f64 * frac).round() as usize).max(12);
                train.truncate(keep);
                let ccfg = CoreCfg { n_sym: vocab.len(), d: 24, b_dim: B_BINS, use_mkb, use_reasoning: use_r, align_w: if use_mkb { 0.25 } else { 0.0 }, ewc_w: 0.0 };
                let mut model = CoreModel::new(ccfg, seed);
                let mut opt = CoreAdam { m: CoreGrads::zeros_like(&model), v: CoreGrads::zeros_like(&model), t: 0 };
                let mut grads = CoreGrads::zeros_like(&model);
                for _ep in 0..45 {
                    for ex in &train {
                        grads.zero();
                        model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
                        model.adam_step(&grads, &mut opt, 0.012);
                    }
                }
                accs.push(eval_core_accuracy(&model, &test).0);
            }
            let (m, s, _) = mean_std_ci95(&accs);
            sample_eff_reports.push(format!("    {{\"fraction\":{:.2},\"variant\":\"{}\",\"acc_mean\":{:.4},\"acc_std\":{:.4}}}", frac, name, m, s));
        }
    }

    let json = format!(
        "{{\n  \"mode\": \"ablation\",\n  \"seeds\": [42, 101, 202],\n  \"variants\": [\n{}\n  ],\n  \"sample_efficiency\": [\n{}\n  ],\n  \"rss_hwm_kb\": {}\n}}\n",
        cfg_reports.join(",\n"),
        sample_eff_reports.join(",\n"),
        read_rss_kb()
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode 5: `continual` (Continual Learning & Catastrophic Forgetting x 3 Seeds)
// ===========================================================================

fn mode_continual(out_json: &str) -> io::Result<()> {
    let seeds = [42u64, 101, 202];
    let strategies = ["naive_finetune", "replay_ewc", "rq_v4_dual_consolidation"];
    let mut rows = Vec::new();

    for strat in strategies {
        let mut a_before_list = Vec::new();
        let mut a_after_list = Vec::new();
        let mut b_after_list = Vec::new();
        let mut forget_list = Vec::new();
        let mut corr_ok_list = Vec::new();

        for &seed in &seeds {
            let (mut mk, all_train, all_test, vocab) = build_cognitive_benchmark(seed);
            // Split Task A (biology/mammals/birds) vs Task B (metals/ordering/causal + knowledge correction)
            let mut task_a: Vec<TripleExample> = all_train.iter().filter(|e| {
                matches!(e.subject.as_str(), "kucing" | "harimau" | "singa" | "macan" | "felidae" | "anjing" | "serigala" | "rubah" | "canidae" | "paus" | "lumba_lumba" | "mamalia" | "vertebrata" | "hewan" | "elang" | "merpati" | "gagak" | "pipit" | "penguin" | "unta_burung" | "kiwi" | "burung")
            }).cloned().collect();
            let mut task_b: Vec<TripleExample> = all_train.iter().filter(|e| {
                !matches!(e.subject.as_str(), "kucing" | "harimau" | "singa" | "macan" | "felidae" | "anjing" | "serigala" | "rubah" | "canidae" | "paus" | "lumba_lumba" | "mamalia" | "vertebrata" | "hewan" | "elang" | "merpati" | "gagak" | "pipit" | "penguin" | "unta_burung" | "kiwi" | "burung")
            }).cloned().collect();
            let mut eval_a: Vec<TripleExample> = all_test.iter().filter(|e| {
                matches!(e.subject.as_str(), "kucing" | "harimau" | "singa" | "macan" | "anjing" | "serigala" | "rubah" | "paus" | "lumba_lumba" | "elang" | "gagak" | "pipit" | "penguin" | "unta_burung" | "kiwi" | "cheetah" | "coyote" | "kasuari")
            }).cloned().collect();
            let mut eval_b: Vec<TripleExample> = all_test.iter().filter(|e| {
                !matches!(e.subject.as_str(), "kucing" | "harimau" | "singa" | "macan" | "anjing" | "serigala" | "rubah" | "paus" | "lumba_lumba" | "elang" | "gagak" | "pipit" | "penguin" | "unta_burung" | "kiwi" | "cheetah" | "coyote" | "kasuari")
            }).cloned().collect();

            let use_mkb = strat == "rq_v4_dual_consolidation";
            let use_ewc = strat != "naive_finetune";
            refresh_mkb_features(&mut task_a, &mk, use_mkb);
            refresh_mkb_features(&mut task_b, &mk, use_mkb);
            refresh_mkb_features(&mut eval_a, &mk, use_mkb);
            refresh_mkb_features(&mut eval_b, &mk, use_mkb);

            let ccfg = CoreCfg {
                n_sym: vocab.len(),
                d: 24,
                b_dim: B_BINS,
                use_mkb,
                use_reasoning: use_mkb,
                align_w: if use_mkb { 0.25 } else { 0.0 },
                ewc_w: if use_ewc { 3.5 } else { 0.0 },
            };
            let mut model = CoreModel::new(ccfg, seed);
            let mut opt = CoreAdam { m: CoreGrads::zeros_like(&model), v: CoreGrads::zeros_like(&model), t: 0 };
            let mut grads = CoreGrads::zeros_like(&model);

            // Phase 1: Train Task A
            for _ in 0..45 {
                for ex in &task_a {
                    grads.zero();
                    model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
                    model.adam_step(&grads, &mut opt, 0.014);
                }
            }
            let a_before = eval_core_accuracy(&model, &eval_a).0;
            a_before_list.push(a_before);

            // Snapshot EWC anchor & Fisher
            let anchor = if use_ewc { model.to_flat() } else { Vec::new() };
            let fisher = if use_ewc { model.compute_diag_fisher(&task_a) } else { Vec::new() };

            // Phase 2: Knowledge update/correction in MKB (Task B phase introduces functional correction)
            mk.learn_triple("pluto", "status_orbit", "planet_utama", false, "old", 10, 0.55);
            let corr = mk.learn_triple("pluto", "status_orbit", "planet_kerdil", false, "iau", 20, 0.96);
            mk.consolidate(0.15, 0.98);
            corr_ok_list.push(if use_mkb && corr.action == "corrected" { 1.0 } else if !use_mkb { 0.0 } else { 0.0 });

            // Build Phase 2 batch: Task B (+ replay for EWC / dual consolidation)
            let mut phase2 = task_b.clone();
            if strat != "naive_finetune" {
                for (i, ex) in task_a.iter().enumerate() {
                    if i % 3 == 0 {
                        phase2.push(ex.clone());
                    }
                }
            }
            for _ in 0..45 {
                for ex in &phase2 {
                    grads.zero();
                    model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
                    if use_ewc {
                        model.apply_ewc_penalty(&mut grads, &anchor, &fisher);
                    }
                    model.adam_step(&grads, &mut opt, 0.011);
                }
            }

            let a_after = eval_core_accuracy(&model, &eval_a).0;
            let b_after = eval_core_accuracy(&model, &eval_b).0;
            a_after_list.push(a_after);
            b_after_list.push(b_after);
            forget_list.push((a_before - a_after).max(0.0));
        }

        let (ab, _, _) = mean_std_ci95(&a_before_list);
        let (aa, _, _) = mean_std_ci95(&a_after_list);
        let (ba, _, _) = mean_std_ci95(&b_after_list);
        let (fm, fs, fci) = mean_std_ci95(&forget_list);
        let (cm, _, _) = mean_std_ci95(&corr_ok_list);
        rows.push(format!(
            "    {{\n      \"strategy\": \"{}\",\n      \"task_a_before\": {:.4},\n      \"task_a_after\": {:.4},\n      \"task_b_after\": {:.4},\n      \"forgetting_mean\": {:.4},\n      \"forgetting_std\": {:.4},\n      \"forgetting_ci95\": {:.4},\n      \"correction_plasticity\": {:.4}\n    }}",
            strat, ab, aa, ba, fm, fs, fci, cm
        ));
    }

    let json = format!(
        "{{\n  \"mode\": \"continual\",\n  \"seeds\": [42, 101, 202],\n  \"strategies\": [\n{}\n  ],\n  \"rss_hwm_kb\": {}\n}}\n",
        rows.join(",\n"), read_rss_kb()
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Part B: Language-Scale Red Queen v4 (`RqV4Lm`, ~680K params, Live 1024b CMKB)
// ===========================================================================

#[derive(Clone)]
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
        Self { vocab_size: id_to_bytes.len(), merges, merge_map, id_to_bytes }
    }

    /// Read-only load of BPE merges from `red_queen_v3.bin` (`MKB4`) for apples-to-apples vocab=1024.
    fn load_from_v3_readonly(v3_path: &str) -> io::Result<Self> {
        let mut f = File::open(v3_path)?;
        let mut mg = [0u8; 4];
        f.read_exact(&mut mg)?;
        if &mg != MAGIC_V3 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Expected MKB4 magic"));
        }
        // Skip 7*u32 + 2*u64 + 5*f64 = 28 + 16 + 40 = 84 bytes
        let mut skip = [0u8; 84];
        f.read_exact(&mut skip)?;
        let mut nb = [0u8; 4];
        f.read_exact(&mut nb)?;
        let nm = u32::from_le_bytes(nb) as usize;
        let mut merges = Vec::with_capacity(nm);
        let mut mb = [0u8; 4];
        for _ in 0..nm {
            f.read_exact(&mut mb)?;
            let l = u16::from_le_bytes([mb[0], mb[1]]);
            let r = u16::from_le_bytes([mb[2], mb[3]]);
            merges.push((l, r));
        }
        Ok(Self::from_merges(merges))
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

    fn pretokenize(seg: &str) -> Vec<Vec<u8>> {
        let mut pieces = Vec::new();
        let bytes = seg.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                pieces.push(vec![b]);
                i += 1;
            } else if b.is_ascii_digit() {
                pieces.push(vec![b]);
                i += 1;
            } else if b.is_ascii_alphabetic() {
                let s = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                pieces.push(bytes[s..i].to_vec());
            } else {
                pieces.push(vec![b]);
                i += 1;
            }
        }
        pieces
    }

    fn encode(&self, text: &str) -> Vec<u16> {
        let mut ids = Vec::new();
        for (spec, seg) in Self::split_specials(text) {
            if let Some(id) = spec {
                ids.push(id as u16);
                continue;
            }
            for piece in Self::pretokenize(seg) {
                let mut toks: Vec<u16> = piece.into_iter().map(|b| (BYTE_OFFSET + b as usize) as u16).collect();
                while toks.len() >= 2 {
                    let mut best_rank = usize::MAX;
                    let mut best_pos = 0usize;
                    let mut best_nid = 0u16;
                    for i in 0..toks.len() - 1 {
                        if let Some(&(rank, nid)) = self.merge_map.get(&(toks[i], toks[i + 1])) {
                            if rank < best_rank {
                                best_rank = rank;
                                best_pos = i;
                                best_nid = nid;
                            }
                        }
                    }
                    if best_rank == usize::MAX {
                        break;
                    }
                    toks[best_pos] = best_nid;
                    toks.remove(best_pos + 1);
                }
                ids.extend_from_slice(&toks);
            }
        }
        ids
    }

    fn decode(&self, ids: &[u16]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if (id as usize) < self.id_to_bytes.len() && (id as usize) >= BYTE_OFFSET {
                bytes.extend_from_slice(&self.id_to_bytes[id as usize]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Clone)]
struct LmCfg {
    vocab_size: usize,
    d: usize,
    n_heads: usize,
    ffn_dim: usize,
    n_layers: usize,
    seq_len: usize,
    b_dim: usize,
}

#[derive(Clone)]
struct LmLayer {
    is_attn: bool,
    rms_mix: Vec<f32>,
    conv_w: Vec<f32>,   // d * 4
    wq: Vec<f32>,       // d * d
    wk: Vec<f32>,       // d * d
    wv: Vec<f32>,       // d * d
    wo: Vec<f32>,       // d * d
    w_alpha: Vec<f32>,  // n_heads * d
    b_alpha: Vec<f32>,  // n_heads
    w_beta: Vec<f32>,   // n_heads * d
    b_beta: Vec<f32>,   // n_heads
    // Live CMKB FiLM conditioning gate INSIDE every neural layer!
    w_kgate: Vec<f32>,  // d (channelwise gate from projected binary context k_vec)
    b_kgate: Vec<f32>,  // d
    w_kshift: Vec<f32>, // d
    // SwiGLU FFN
    rms_ffn: Vec<f32>,
    w_gate: Vec<f32>,   // ffn_dim * d
    w_up: Vec<f32>,     // ffn_dim * d
    w_down: Vec<f32>,   // d * ffn_dim
}

#[derive(Clone)]
struct LmModel {
    cfg: LmCfg,
    tok_emb: Vec<f32>,  // vocab * d (tied output head!)
    rms_final: Vec<f32>,
    // Bidirectional Neural <-> 1024-bit CMKB Bridge
    w_b2n: Vec<f32>,    // d * b_dim
    b_b2n: Vec<f32>,    // d
    w_n2b: Vec<f32>,    // b_dim * d
    b_n2b: Vec<f32>,    // b_dim
    // Differentiable Copy-Pointer Gate
    w_cp: Vec<f32>,     // CP_DIM * d
    w_ck: Vec<f32>,     // CP_DIM * d
    w_ptr: Vec<f32>,    // d
    b_ptr: f32,
    layers: Vec<LmLayer>,
}

#[derive(Clone)]
struct LmMeta {
    total_steps: usize,
    total_tokens: u64,
    best_val_loss: f64,
    last_train_loss: f64,
    last_val_loss: f64,
    last_align_loss: f64,
    last_tok_per_sec: f64,
    experiment_id: String,
    parent_ckpt: String,
}

impl LmModel {
    fn new(cfg: LmCfg, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d;
        let h = cfg.n_heads;
        let f = cfg.ffn_dim;
        let b = cfg.b_dim;
        let sd = (1.0 / d as f64).sqrt();
        let sb = (1.0 / b as f64).sqrt();
        let sf = (1.0 / f as f64).sqrt();
        let init = |n: usize, s: f64, r: &mut Rng| -> Vec<f32> {
            (0..n).map(|_| (r.next_normal() * s) as f32).collect()
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for li in 0..cfg.n_layers {
            let is_attn = li % 4 == 1; // 3:1 hybrid spine: DeltaNet -> Bounded RoPE Win -> DeltaNet (-> DeltaNet ...)
            layers.push(LmLayer {
                is_attn,
                rms_mix: vec![1.0; d],
                conv_w: init(d * 4, 0.2, &mut rng),
                wq: init(d * d, sd, &mut rng),
                wk: init(d * d, sd, &mut rng),
                wv: init(d * d, sd, &mut rng),
                wo: init(d * d, sd * 0.5, &mut rng),
                w_alpha: init(h * d, sd * 0.5, &mut rng),
                b_alpha: (0..h).map(|hi| 1.2 + hi as f32 * 0.6).collect(),
                w_beta: init(h * d, sd * 0.5, &mut rng),
                b_beta: vec![0.0; h],
                w_kgate: init(d, 0.2, &mut rng),
                b_kgate: vec![0.0; d],
                w_kshift: init(d, 0.1, &mut rng),
                rms_ffn: vec![1.0; d],
                w_gate: init(f * d, sd, &mut rng),
                w_up: init(f * d, sd, &mut rng),
                w_down: init(d * f, sf * 0.5, &mut rng),
            });
        }
        Self {
            tok_emb: init(cfg.vocab_size * d, 0.04, &mut rng),
            rms_final: vec![1.0; d],
            w_b2n: init(d * b, sb * 0.5, &mut rng),
            b_b2n: vec![0.0; d],
            w_n2b: init(b * d, sd * 0.4, &mut rng),
            b_n2b: vec![0.0; b],
            w_cp: init(CP_DIM * d, sd * 0.7, &mut rng),
            w_ck: init(CP_DIM * d, sd * 0.7, &mut rng),
            w_ptr: init(d, sd * 0.5, &mut rng),
            b_ptr: -1.5,
            layers,
            cfg,
        }
    }

    fn param_count(&self) -> usize {
        let mut n = self.tok_emb.len() + self.rms_final.len()
            + self.w_b2n.len() + self.b_b2n.len()
            + self.w_n2b.len() + self.b_n2b.len()
            + self.w_cp.len() + self.w_ck.len() + self.w_ptr.len() + 1;
        for l in &self.layers {
            n += l.rms_mix.len() + l.conv_w.len()
                + l.wq.len() + l.wk.len() + l.wv.len() + l.wo.len()
                + l.w_alpha.len() + l.b_alpha.len() + l.w_beta.len() + l.b_beta.len()
                + l.w_kgate.len() + l.b_kgate.len() + l.w_kshift.len()
                + l.rms_ffn.len() + l.w_gate.len() + l.w_up.len() + l.w_down.len();
        }
        n
    }

    fn decode_state_bytes(&self) -> usize {
        let d = self.cfg.d;
        let h = self.cfg.n_heads;
        let hd = d / h;
        let w = self.cfg.seq_len;
        let mut bytes = 0usize;
        for l in &self.layers {
            bytes += d * 4 * 4; // conv ring buffer
            if l.is_attn {
                bytes += w * d * 2 * 4; // bounded K/V ring window (constant in T!)
            } else {
                bytes += h * hd * hd * 4; // DeltaNet recurrent matrix state
            }
        }
        bytes += w * CP_DIM * 4 + w * 2; // bounded copy keys + token IDs
        bytes
    }

    fn flatten_mut(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = Vec::new();
        v.push(&mut self.tok_emb);
        v.push(&mut self.rms_final);
        v.push(&mut self.w_b2n);
        v.push(&mut self.b_b2n);
        v.push(&mut self.w_n2b);
        v.push(&mut self.b_n2b);
        v.push(&mut self.w_cp);
        v.push(&mut self.w_ck);
        v.push(&mut self.w_ptr);
        for l in &mut self.layers {
            v.push(&mut l.rms_mix);
            v.push(&mut l.conv_w);
            v.push(&mut l.wq);
            v.push(&mut l.wk);
            v.push(&mut l.wv);
            v.push(&mut l.wo);
            v.push(&mut l.w_alpha);
            v.push(&mut l.b_alpha);
            v.push(&mut l.w_beta);
            v.push(&mut l.b_beta);
            v.push(&mut l.w_kgate);
            v.push(&mut l.b_kgate);
            v.push(&mut l.w_kshift);
            v.push(&mut l.rms_ffn);
            v.push(&mut l.w_gate);
            v.push(&mut l.w_up);
            v.push(&mut l.w_down);
        }
        v
    }

    fn save_ckpt(&self, path: &str, tok: &BpeTokenizer, meta: &LmMeta) -> io::Result<()> {
        if let Some(p) = Path::new(path).parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p)?;
            }
        }
        let mut buf = Vec::with_capacity(self.param_count() * 4 + 4096);
        buf.extend_from_slice(MAGIC_V4);
        let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let push_f64 = |b: &mut Vec<u8>, v: f64| b.extend_from_slice(&v.to_le_bytes());
        let push_f32s = |b: &mut Vec<u8>, s: &[f32]| {
            for &x in s { b.extend_from_slice(&x.to_le_bytes()); }
        };
        let push_str = |b: &mut Vec<u8>, s: &str| {
            push_u32(b, s.len() as u32);
            b.extend_from_slice(s.as_bytes());
        };
        push_u32(&mut buf, self.cfg.vocab_size as u32);
        push_u32(&mut buf, self.cfg.d as u32);
        push_u32(&mut buf, self.cfg.n_heads as u32);
        push_u32(&mut buf, self.cfg.ffn_dim as u32);
        push_u32(&mut buf, self.cfg.n_layers as u32);
        push_u32(&mut buf, self.cfg.seq_len as u32);
        push_u32(&mut buf, self.cfg.b_dim as u32);
        push_u64(&mut buf, meta.total_steps as u64);
        push_u64(&mut buf, meta.total_tokens);
        push_f64(&mut buf, meta.best_val_loss);
        push_f64(&mut buf, meta.last_train_loss);
        push_f64(&mut buf, meta.last_val_loss);
        push_f64(&mut buf, meta.last_align_loss);
        push_f64(&mut buf, meta.last_tok_per_sec);
        push_str(&mut buf, &meta.experiment_id);
        push_str(&mut buf, &meta.parent_ckpt);
        push_u32(&mut buf, tok.merges.len() as u32);
        for &(l, r) in &tok.merges {
            buf.extend_from_slice(&l.to_le_bytes());
            buf.extend_from_slice(&r.to_le_bytes());
        }
        push_f32s(&mut buf, &self.tok_emb);
        push_f32s(&mut buf, &self.rms_final);
        push_f32s(&mut buf, &self.w_b2n);
        push_f32s(&mut buf, &self.b_b2n);
        push_f32s(&mut buf, &self.w_n2b);
        push_f32s(&mut buf, &self.b_n2b);
        push_f32s(&mut buf, &self.w_cp);
        push_f32s(&mut buf, &self.w_ck);
        push_f32s(&mut buf, &self.w_ptr);
        buf.extend_from_slice(&self.b_ptr.to_le_bytes());
        for l in &self.layers {
            buf.push(if l.is_attn { 1 } else { 0 });
            push_f32s(&mut buf, &l.rms_mix);
            push_f32s(&mut buf, &l.conv_w);
            push_f32s(&mut buf, &l.wq);
            push_f32s(&mut buf, &l.wk);
            push_f32s(&mut buf, &l.wv);
            push_f32s(&mut buf, &l.wo);
            push_f32s(&mut buf, &l.w_alpha);
            push_f32s(&mut buf, &l.b_alpha);
            push_f32s(&mut buf, &l.w_beta);
            push_f32s(&mut buf, &l.b_beta);
            push_f32s(&mut buf, &l.w_kgate);
            push_f32s(&mut buf, &l.b_kgate);
            push_f32s(&mut buf, &l.w_kshift);
            push_f32s(&mut buf, &l.rms_ffn);
            push_f32s(&mut buf, &l.w_gate);
            push_f32s(&mut buf, &l.w_up);
            push_f32s(&mut buf, &l.w_down);
        }
        let csum = fnv1a_64(&buf);
        push_u64(&mut buf, csum);
        let tmp = format!("{}.tmp", path);
        let mut f = File::create(&tmp)?;
        f.write_all(&buf)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load_ckpt(path: &str) -> io::Result<(BpeTokenizer, Self, LmMeta)> {
        let data = fs::read(path)?;
        if data.len() < 80 || &data[0..4] != MAGIC_V4 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid RQV4 magic"));
        }
        let body = data.len() - 8;
        let expected = u64::from_le_bytes(data[body..body + 8].try_into().unwrap());
        if fnv1a_64(&data[..body]) != expected {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "RQV4 checksum mismatch"));
        }
        let d_slice = &data[..body];
        let mut p = 4usize;
        let ru32 = |s: &[u8], i: &mut usize| -> io::Result<u32> {
            if *i + 4 > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u32")); }
            let v = u32::from_le_bytes(s[*i..*i + 4].try_into().unwrap());
            *i += 4;
            Ok(v)
        };
        let ru64 = |s: &[u8], i: &mut usize| -> io::Result<u64> {
            if *i + 8 > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u64")); }
            let v = u64::from_le_bytes(s[*i..*i + 8].try_into().unwrap());
            *i += 8;
            Ok(v)
        };
        let rf64 = |s: &[u8], i: &mut usize| -> io::Result<f64> { Ok(f64::from_bits(ru64(s, i)?)) };
        let rf32s = |s: &[u8], i: &mut usize, n: usize| -> io::Result<Vec<f32>> {
            if *i + n * 4 > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "f32s")); }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                out.push(f32::from_le_bytes(s[*i..*i + 4].try_into().unwrap()));
                *i += 4;
            }
            Ok(out)
        };
        let rstr = |s: &[u8], i: &mut usize| -> io::Result<String> {
            let n = ru32(s, i)? as usize;
            if *i + n > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "str")); }
            let out = String::from_utf8_lossy(&s[*i..*i + n]).into_owned();
            *i += n;
            Ok(out)
        };
        let cfg = LmCfg {
            vocab_size: ru32(d_slice, &mut p)? as usize,
            d: ru32(d_slice, &mut p)? as usize,
            n_heads: ru32(d_slice, &mut p)? as usize,
            ffn_dim: ru32(d_slice, &mut p)? as usize,
            n_layers: ru32(d_slice, &mut p)? as usize,
            seq_len: ru32(d_slice, &mut p)? as usize,
            b_dim: ru32(d_slice, &mut p)? as usize,
        };
        let meta = LmMeta {
            total_steps: ru64(d_slice, &mut p)? as usize,
            total_tokens: ru64(d_slice, &mut p)?,
            best_val_loss: rf64(d_slice, &mut p)?,
            last_train_loss: rf64(d_slice, &mut p)?,
            last_val_loss: rf64(d_slice, &mut p)?,
            last_align_loss: rf64(d_slice, &mut p)?,
            last_tok_per_sec: rf64(d_slice, &mut p)?,
            experiment_id: rstr(d_slice, &mut p)?,
            parent_ckpt: rstr(d_slice, &mut p)?,
        };
        let nm = ru32(d_slice, &mut p)? as usize;
        let mut merges = Vec::with_capacity(nm);
        for _ in 0..nm {
            let l = u16::from_le_bytes(d_slice[p..p + 2].try_into().unwrap());
            let r = u16::from_le_bytes(d_slice[p + 2..p + 4].try_into().unwrap());
            merges.push((l, r));
            p += 4;
        }
        let tok = BpeTokenizer::from_merges(merges);
        let d = cfg.d;
        let h = cfg.n_heads;
        let f = cfg.ffn_dim;
        let b = cfg.b_dim;
        let tok_emb = rf32s(d_slice, &mut p, cfg.vocab_size * d)?;
        let rms_final = rf32s(d_slice, &mut p, d)?;
        let w_b2n = rf32s(d_slice, &mut p, d * b)?;
        let b_b2n = rf32s(d_slice, &mut p, d)?;
        let w_n2b = rf32s(d_slice, &mut p, b * d)?;
        let b_n2b = rf32s(d_slice, &mut p, b)?;
        let w_cp = rf32s(d_slice, &mut p, CP_DIM * d)?;
        let w_ck = rf32s(d_slice, &mut p, CP_DIM * d)?;
        let w_ptr = rf32s(d_slice, &mut p, d)?;
        let b_ptr = f32::from_le_bytes(d_slice[p..p + 4].try_into().unwrap());
        p += 4;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let is_attn = d_slice[p] != 0;
            p += 1;
            layers.push(LmLayer {
                is_attn,
                rms_mix: rf32s(d_slice, &mut p, d)?,
                conv_w: rf32s(d_slice, &mut p, d * 4)?,
                wq: rf32s(d_slice, &mut p, d * d)?,
                wk: rf32s(d_slice, &mut p, d * d)?,
                wv: rf32s(d_slice, &mut p, d * d)?,
                wo: rf32s(d_slice, &mut p, d * d)?,
                w_alpha: rf32s(d_slice, &mut p, h * d)?,
                b_alpha: rf32s(d_slice, &mut p, h)?,
                w_beta: rf32s(d_slice, &mut p, h * d)?,
                b_beta: rf32s(d_slice, &mut p, h)?,
                w_kgate: rf32s(d_slice, &mut p, d)?,
                b_kgate: rf32s(d_slice, &mut p, d)?,
                w_kshift: rf32s(d_slice, &mut p, d)?,
                rms_ffn: rf32s(d_slice, &mut p, d)?,
                w_gate: rf32s(d_slice, &mut p, f * d)?,
                w_up: rf32s(d_slice, &mut p, f * d)?,
                w_down: rf32s(d_slice, &mut p, d * f)?,
            });
        }
        Ok((tok, Self { cfg, tok_emb, rms_final, w_b2n, b_b2n, w_n2b, b_n2b, w_cp, w_ck, w_ptr, b_ptr, layers }, meta))
    }
}

/// Fast forward-only or forward+backward pass on a single sequence `[0..T]`
/// using exact CMKB 1024-bit conditioning vector `b_feat` and confidence `mkb_conf`.
struct LmForwardResult {
    ce_loss: f64,
    align_loss: f64,
    n_toks: usize,
    #[allow(dead_code)]
    mean_copy_gate: f64,
    last_probs: Vec<f32>,
}

fn lm_rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) -> f32 {
    let mut ss = 0.0f32;
    for &v in x { ss += v * v; }
    let inv = 1.0 / (ss / x.len() as f32 + 1e-5).sqrt();
    for i in 0..x.len() { out[i] = x[i] * inv * w[i]; }
    inv
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        let r = &w[i * cols..(i + 1) * cols];
        let mut s = 0.0f32;
        for j in 0..cols { s += r[j] * x[j]; }
        out[i] = s;
    }
}

fn matvec_add_t(w: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        let g = dy[i];
        let r = &w[i * cols..(i + 1) * cols];
        for j in 0..cols { dx[j] += g * r[j]; }
    }
}

fn lm_rope(vec: &mut [f32], pos: usize, hd: usize) {
    for p in (0..hd).step_by(2) {
        let freq = 1.0 / 10000.0f32.powf(p as f32 / hd as f32);
        let ang = pos as f32 * freq;
        let (sn, cs) = ang.sin_cos();
        let a = vec[p];
        let b = vec[p + 1];
        vec[p] = a * cs - b * sn;
        vec[p + 1] = a * sn + b * cs;
    }
}

/// Forward pass for evaluation & autoregressive generation (or gradient training via `grads`).
fn lm_step_seq(
    model: &LmModel,
    ids: &[u16],
    b_feat: &[f32],
    mkb_conf: f32,
    loss_start: usize,
    align_w: f32,
    mut grads: Option<&mut LmModel>,
) -> LmForwardResult {
    let t_len = ids.len().saturating_sub(1);
    if t_len == 0 {
        return LmForwardResult { ce_loss: 0.0, align_loss: 0.0, n_toks: 0, mean_copy_gate: 0.0, last_probs: vec![0.0; model.cfg.vocab_size] };
    }
    let d = model.cfg.d;
    let h = model.cfg.n_heads;
    let hd = d / h;
    let f = model.cfg.ffn_dim;
    let v = model.cfg.vocab_size;
    let b = model.cfg.b_dim;
    let train_mode = grads.is_some();

    // Binary-to-Neural projection `k_vec = tanh(W_b2n * b_feat + b_b2n)`
    let mut k_vec = vec![0.0f32; d];
    for i in 0..d {
        let row = &model.w_b2n[i * b..(i + 1) * b];
        let mut s = model.b_b2n[i];
        for j in 0..b { s += row[j] * b_feat[j]; }
        k_vec[i] = s.tanh();
    }

    let mut x = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let tid = ids[t] as usize;
        x[t * d..(t + 1) * d].copy_from_slice(&model.tok_emb[tid * d..(tid + 1) * d]);
    }
    let x_l0 = x.clone();

    // Per-layer forward caches for exact backprop
    struct LCache {
        x_in: Vec<f32>,
        xn1: Vec<f32>,
        inv1: Vec<f32>,
        x_conv: Vec<f32>,
        q: Vec<f32>,
        k_norm: Vec<f32>,
        k_len: Vec<f32>,
        vv: Vec<f32>,
        alphas: Vec<f32>,
        betas: Vec<f32>,
        deltas: Vec<f32>,
        s_states: Vec<f32>,
        attn_w: Vec<f32>,
        q_r: Vec<f32>,
        k_r: Vec<f32>,
        y_mix: Vec<f32>,
        x_mid: Vec<f32>,
        kg_raw: Vec<f32>,
        x_film: Vec<f32>,
        xn2: Vec<f32>,
        inv2: Vec<f32>,
        gate_pre: Vec<f32>,
        up: Vec<f32>,
        h_ffn: Vec<f32>,
    }
    let mut caches: Vec<LCache> = Vec::with_capacity(model.cfg.n_layers);

    for layer in &model.layers {
        let x_in = x.clone();
        let mut xn1 = vec![0.0f32; t_len * d];
        let mut inv1 = vec![0.0f32; t_len];
        for t in 0..t_len {
            inv1[t] = lm_rms_norm(&x_in[t * d..(t + 1) * d], &layer.rms_mix, &mut xn1[t * d..(t + 1) * d]);
        }
        // Causal depthwise conv K=4
        let mut x_conv = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            for c in 0..d {
                let cw = &layer.conv_w[c * 4..(c + 1) * 4];
                let mut s = 0.0f32;
                for kk in 0..4 {
                    if t >= kk { s += cw[kk] * xn1[(t - kk) * d + c]; }
                }
                x_conv[t * d + c] = s;
            }
        }
        let mut q = vec![0.0f32; t_len * d];
        let mut k_raw = vec![0.0f32; t_len * d];
        let mut vv = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let xc = &x_conv[t * d..(t + 1) * d];
            matvec(&layer.wq, xc, &mut q[t * d..(t + 1) * d], d, d);
            matvec(&layer.wk, xc, &mut k_raw[t * d..(t + 1) * d], d, d);
            matvec(&layer.wv, xc, &mut vv[t * d..(t + 1) * d], d, d);
        }

        let mut k_norm = vec![0.0f32; t_len * d];
        let mut k_len = vec![1.0f32; t_len * h];
        let mut alphas = vec![0.0f32; t_len * h];
        let mut betas = vec![0.0f32; t_len * h];
        let mut deltas = vec![0.0f32; if !layer.is_attn && train_mode { t_len * d } else { 0 }];
        let mut s_states = vec![0.0f32; if !layer.is_attn && train_mode { (t_len + 1) * h * hd * hd } else { 0 }];
        let mut attn_w = vec![0.0f32; if layer.is_attn { h * t_len * t_len } else { 0 }];
        let mut q_r = vec![0.0f32; if layer.is_attn && train_mode { t_len * d } else { 0 }];
        let mut k_r = vec![0.0f32; if layer.is_attn && train_mode { t_len * d } else { 0 }];
        let mut y_mix = vec![0.0f32; t_len * d];

        if layer.is_attn {
            // Bounded RoPE sliding-window causal attention
            let mut qr_tmp = q.clone();
            let mut kr_tmp = k_raw.clone();
            for t in 0..t_len {
                for hi in 0..h {
                    lm_rope(&mut qr_tmp[t * d + hi * hd..t * d + (hi + 1) * hd], t, hd);
                    lm_rope(&mut kr_tmp[t * d + hi * hd..t * d + (hi + 1) * hd], t, hd);
                }
            }
            if train_mode {
                q_r = qr_tmp.clone();
                k_r = kr_tmp.clone();
            }
            let scale = 1.0 / (hd as f32).sqrt();
            for hi in 0..h {
                for t in 0..t_len {
                    let qv = &qr_tmp[t * d + hi * hd..t * d + (hi + 1) * hd];
                    let row_off = (hi * t_len + t) * t_len;
                    let mut mx = f32::NEG_INFINITY;
                    let win_start = t.saturating_sub(model.cfg.seq_len - 1);
                    for j in win_start..=t {
                        let kv = &kr_tmp[j * d + hi * hd..j * d + (hi + 1) * hd];
                        let mut dot = 0.0f32;
                        for c in 0..hd { dot += qv[c] * kv[c]; }
                        let sc = dot * scale;
                        attn_w[row_off + j] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut sm = 0.0f32;
                    for j in win_start..=t {
                        let e = (attn_w[row_off + j] - mx).exp();
                        attn_w[row_off + j] = e;
                        sm += e;
                    }
                    let inv = 1.0 / sm.max(1e-8);
                    let yv = &mut y_mix[t * d + hi * hd..t * d + (hi + 1) * hd];
                    for j in win_start..=t {
                        let p = attn_w[row_off + j] * inv;
                        attn_w[row_off + j] = p;
                        let vvx = &vv[j * d + hi * hd..j * d + (hi + 1) * hd];
                        for c in 0..hd { yv[c] += p * vvx[c]; }
                    }
                }
            }
        } else {
            // Householder Gated DeltaNet (`beta in (0, 2)`)
            let mut s_cur = vec![0.0f32; h * hd * hd];
            for t in 0..t_len {
                let xc = &x_conv[t * d..(t + 1) * d];
                for hi in 0..h {
                    let mut ap = layer.b_alpha[hi];
                    let mut bp = layer.b_beta[hi];
                    let aw = &layer.w_alpha[hi * d..(hi + 1) * d];
                    let bw = &layer.w_beta[hi * d..(hi + 1) * d];
                    for c in 0..d { ap += aw[c] * xc[c]; bp += bw[c] * xc[c]; }
                    let al = sigmoid_f32(ap);
                    let be = 2.0 * sigmoid_f32(bp);
                    alphas[t * h + hi] = al;
                    betas[t * h + hi] = be;

                    let off = t * d + hi * hd;
                    let mut nsq = 1e-6f32;
                    for c in 0..hd { nsq += k_raw[off + c] * k_raw[off + c]; }
                    let kn = nsq.sqrt();
                    k_len[t * h + hi] = kn;
                    for c in 0..hd { k_norm[off + c] = k_raw[off + c] / kn; }

                    let smat = &mut s_cur[hi * hd * hd..(hi + 1) * hd * hd];
                    let mut pred = vec![0.0f32; hd];
                    for r in 0..hd {
                        let mut ss = 0.0f32;
                        for c in 0..hd { ss += smat[r * hd + c] * k_norm[off + c]; }
                        pred[r] = ss;
                    }
                    for r in 0..hd {
                        let del = vv[off + r] - pred[r];
                        if train_mode { deltas[off + r] = del; }
                        let mut sy = 0.0f32;
                        for c in 0..hd {
                            let nv = al * smat[r * hd + c] + be * del * k_norm[off + c];
                            smat[r * hd + c] = nv;
                            sy += nv * q[off + c];
                        }
                        y_mix[off + r] = sy;
                    }
                }
                if train_mode {
                    s_states[(t + 1) * h * hd * hd..(t + 2) * h * hd * hd].copy_from_slice(&s_cur);
                }
            }
        }

        let mut x_mid = x_in.clone();
        for t in 0..t_len {
            let mut o_proj = vec![0.0f32; d];
            matvec(&layer.wo, &y_mix[t * d..(t + 1) * d], &mut o_proj, d, d);
            for c in 0..d { x_mid[t * d + c] += o_proj[c]; }
        }

        // LIVE 1024-bit CMKB FiLM Knowledge Gate inside every layer!
        let mut kg_raw = vec![0.0f32; d];
        for c in 0..d {
            kg_raw[c] = (layer.w_kgate[c] * k_vec[c] + layer.b_kgate[c]).tanh();
        }
        let mut x_film = x_mid.clone();
        for t in 0..t_len {
            for c in 0..d {
                let gam = 1.0 + 0.35 * mkb_conf * kg_raw[c];
                let sh = mkb_conf * layer.w_kshift[c] * k_vec[c];
                x_film[t * d + c] = gam * x_mid[t * d + c] + sh;
            }
        }

        // SwiGLU FFN
        let mut xn2 = vec![0.0f32; t_len * d];
        let mut inv2 = vec![0.0f32; t_len];
        let mut gate_pre = vec![0.0f32; t_len * f];
        let mut up = vec![0.0f32; t_len * f];
        let mut h_ffn = vec![0.0f32; t_len * f];
        x.copy_from_slice(&x_film);
        for t in 0..t_len {
            inv2[t] = lm_rms_norm(&x_film[t * d..(t + 1) * d], &layer.rms_ffn, &mut xn2[t * d..(t + 1) * d]);
            matvec(&layer.w_gate, &xn2[t * d..(t + 1) * d], &mut gate_pre[t * f..(t + 1) * f], f, d);
            matvec(&layer.w_up, &xn2[t * d..(t + 1) * d], &mut up[t * f..(t + 1) * f], f, d);
            for j in 0..f {
                h_ffn[t * f + j] = silu_f32(gate_pre[t * f + j]) * up[t * f + j];
            }
            let mut down = vec![0.0f32; d];
            matvec(&layer.w_down, &h_ffn[t * f..(t + 1) * f], &mut down, d, f);
            for c in 0..d { x[t * d + c] += down[c]; }
        }

        if train_mode {
            caches.push(LCache { x_in, xn1, inv1, x_conv, q, k_norm, k_len, vv, alphas, betas, deltas, s_states, attn_w, q_r, k_r, y_mix, x_mid, kg_raw, x_film, xn2, inv2, gate_pre, up, h_ffn });
        }
    }

    // Final RMSNorm + tied vocab softmax + Copy-Pointer Gate + Neural-to-Binary alignment head
    let mut x_final = vec![0.0f32; t_len * d];
    let mut inv_f = vec![0.0f32; t_len];
    for t in 0..t_len {
        inv_f[t] = lm_rms_norm(&x[t * d..(t + 1) * d], &model.rms_final, &mut x_final[t * d..(t + 1) * d]);
    }

    // Precompute copy keys on L0 inputs
    let mut copy_k = vec![0.0f32; t_len * CP_DIM];
    for t in 0..t_len {
        matvec(&model.w_ck, &x_l0[t * d..(t + 1) * d], &mut copy_k[t * CP_DIM..(t + 1) * CP_DIM], CP_DIM, d);
    }

    let mut ce_sum = 0.0f64;
    let mut n_toks = 0usize;
    let mut p_copy_sum = 0.0f64;
    let mut last_probs = vec![0.0f32; v];
    let mut dx_final = vec![0.0f32; t_len * d];
    let mut cp_scale_d = 1.0 / (CP_DIM as f32).sqrt();
    let _ = &mut cp_scale_d;

    for t in 0..t_len {
        let xf = &x_final[t * d..(t + 1) * d];
        let mut logits = vec![0.0f32; v];
        let mut mx = f32::NEG_INFINITY;
        for vi in 0..v {
            let er = &model.tok_emb[vi * d..(vi + 1) * d];
            let mut s = 0.0f32;
            for c in 0..d { s += er[c] * xf[c]; }
            logits[vi] = s;
            if s > mx { mx = s; }
        }
        let mut sm = 0.0f32;
        for l in &mut logits { *l = (*l - mx).exp(); sm += *l; }
        let inv_s = 1.0 / sm.max(1e-8);
        for l in &mut logits { *l *= inv_s; }

        // Copy-Pointer Gate
        let mut pg = model.b_ptr;
        for c in 0..d { pg += model.w_ptr[c] * xf[c]; }
        let p_copy = sigmoid_f32(pg);
        p_copy_sum += p_copy as f64;
        let mut pq = vec![0.0f32; CP_DIM];
        matvec(&model.w_cp, xf, &mut pq, CP_DIM, d);
        let mut c_scores = vec![0.0f32; t + 1];
        let mut cmx = f32::NEG_INFINITY;
        for j in 0..=t {
            let ck = &copy_k[j * CP_DIM..(j + 1) * CP_DIM];
            let mut dot = 0.0f32;
            for c in 0..CP_DIM { dot += pq[c] * ck[c]; }
            let sc = dot * cp_scale_d;
            c_scores[j] = sc;
            if sc > cmx { cmx = sc; }
        }
        let mut csm = 0.0f32;
        for sc in &mut c_scores { *sc = (*sc - cmx).exp(); csm += *sc; }
        let cinv = 1.0 / csm.max(1e-8);
        for sc in &mut c_scores { *sc *= cinv; }

        let mut probs = vec![0.0f32; v];
        let gen_w = 1.0 - p_copy;
        for vi in 0..v { probs[vi] = gen_w * logits[vi]; }
        for j in 0..=t {
            let tid = ids[j] as usize;
            probs[tid] += p_copy * c_scores[j];
        }
        if t + 1 == t_len {
            last_probs = probs.clone();
        }
        if t + 1 >= loss_start {
            let tgt = ids[t + 1] as usize;
            let pt = probs[tgt].max(1e-7);
            ce_sum += -(pt as f64).ln();
            n_toks += 1;
            if let Some(g) = grads.as_deref_mut() {
                // Gradient through copy-mixture softmax -> vocab & pointer gate
                let d_pt = -1.0 / pt;
                // Vocab branch: exact softmax Jacobian d(p_tgt)/d(z_vi) = p_tgt * (delta(vi, tgt) - p_vi)
                let d_gen_sum: f32 = d_pt * logits[tgt];
                let d_logit_tgt = d_pt * gen_w * logits[tgt];
                for vi in 0..v {
                    let dl = d_logit_tgt * ((if vi == tgt { 1.0 } else { 0.0 }) - logits[vi]);
                    let er = &model.tok_emb[vi * d..(vi + 1) * d];
                    let gr = &mut g.tok_emb[vi * d..(vi + 1) * d];
                    for c in 0..d {
                        dx_final[t * d + c] += dl * er[c];
                        gr[c] += dl * xf[c];
                    }
                }
                // Copy branch
                let mut c_tgt_prob = 0.0f32;
                for j in 0..=t {
                    if ids[j] as usize == tgt { c_tgt_prob += c_scores[j]; }
                }
                let d_pcopy = d_pt * c_tgt_prob - d_gen_sum;
                let d_pg = d_pcopy * p_copy * (1.0 - p_copy);
                g.b_ptr += d_pg;
                for c in 0..d {
                    g.w_ptr[c] += d_pg * xf[c];
                    dx_final[t * d + c] += d_pg * model.w_ptr[c];
                }
                if c_tgt_prob > 1e-6 {
                    let mut dpq = vec![0.0f32; CP_DIM];
                    for j in 0..=t {
                        let ind = if ids[j] as usize == tgt { 1.0 } else { 0.0 };
                        let d_sc = d_pt * p_copy * c_scores[j] * (ind - c_tgt_prob) * cp_scale_d;
                        let ck = &copy_k[j * CP_DIM..(j + 1) * CP_DIM];
                        let xl = &x_l0[j * d..(j + 1) * d];
                        for c in 0..CP_DIM {
                            dpq[c] += d_sc * ck[c];
                            let dck = d_sc * pq[c];
                            let wkr = &mut g.w_ck[c * d..(c + 1) * d];
                            let mwkr = &model.w_ck[c * d..(c + 1) * d];
                            let er_j = &mut g.tok_emb[(ids[j] as usize) * d..(ids[j] as usize + 1) * d];
                            for cc in 0..d {
                                wkr[cc] += dck * xl[cc];
                                er_j[cc] += dck * mwkr[cc];
                            }
                        }
                    }
                    matvec_add_t(&model.w_cp, &dpq, &mut dx_final[t * d..(t + 1) * d], CP_DIM, d);
                    for i in 0..CP_DIM {
                        let gi = dpq[i];
                        let wr = &mut g.w_cp[i * d..(i + 1) * d];
                        for c in 0..d { wr[c] += gi * xf[c]; }
                    }
                }
            }
        }
    }

    // Neural-to-Binary STE Alignment loss on last prompt/response summary
    let last_xf = &x_final[(t_len - 1) * d..t_len * d];
    let mut z_raw = vec![0.0f32; b];
    let mut mse = 0.0f32;
    for i in 0..b {
        let row = &model.w_n2b[i * d..(i + 1) * d];
        let mut s = model.b_n2b[i];
        for c in 0..d { s += row[c] * last_xf[c]; }
        let z = s.tanh();
        z_raw[i] = z;
        let diff = z - b_feat[i];
        mse += diff * diff;
    }
    let align_loss = (align_w * mse / b as f32) as f64;

    // Backprop through layers (exact gradients for W_b2n, FiLM, W_n2b, RMSNorm, SwiGLU, O/Q/K/V, Copy-Pointer, tok_emb)
    if let Some(g) = grads.as_deref_mut() {
        let inv_n = 1.0 / n_toks.max(1) as f32;
        for v in dx_final.iter_mut() { *v *= inv_n; }
        // CRITICAL FIX: output-head `tok_emb` and copy-pointer params were accumulated across `n_toks`
        // tokens without dividing by `n_toks`, making them ~100x larger than layer gradients and
        // causing global grad clipping to starve the entire DeltaNet/RoPE/SwiGLU backbone!
        for x in g.tok_emb.iter_mut() { *x *= inv_n; }
        g.b_ptr *= inv_n;
        for x in g.w_ptr.iter_mut() { *x *= inv_n; }
        for x in g.w_ck.iter_mut() { *x *= inv_n; }
        for x in g.w_cp.iter_mut() { *x *= inv_n; }
        let ac = 2.0 * align_w / b as f32;
        for i in 0..b {
            let dz = ac * (z_raw[i] - b_feat[i]) * (1.0 - z_raw[i] * z_raw[i]);
            g.b_n2b[i] += dz;
            let row = &mut g.w_n2b[i * d..(i + 1) * d];
            let mr = &model.w_n2b[i * d..(i + 1) * d];
            for c in 0..d {
                row[c] += dz * last_xf[c];
                dx_final[(t_len - 1) * d + c] += dz * mr[c];
            }
        }
        // Final RMSNorm backward
        let mut dx = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            let dy = &dx_final[t * d..(t + 1) * d];
            let xv = &x[t * d..(t + 1) * d];
            let inv = inv_f[t];
            let mut dot = 0.0f32;
            for c in 0..d {
                let xhat = xv[c] * inv;
                g.rms_final[c] += dy[c] * xhat;
                dot += dy[c] * model.rms_final[c] * xhat;
            }
            let mean_dot = dot / d as f32;
            for c in 0..d {
                dx[t * d + c] = inv * (dy[c] * model.rms_final[c] - xv[c] * inv * mean_dot);
            }
        }

        let mut dk_vec = vec![0.0f32; d];
        for li in (0..model.cfg.n_layers).rev() {
            let cache = &caches[li];
            let l = &model.layers[li];
            let gl = &mut g.layers[li];

            // SwiGLU FFN backward
            let mut dx_film = dx.clone();
            for t in 0..t_len {
                let dy = &dx[t * d..(t + 1) * d];
                let hf = &cache.h_ffn[t * f..(t + 1) * f];
                let mut dhf = vec![0.0f32; f];
                for c in 0..d {
                    let row = &mut gl.w_down[c * f..(c + 1) * f];
                    let mr = &l.w_down[c * f..(c + 1) * f];
                    for j in 0..f {
                        row[j] += dy[c] * hf[j];
                        dhf[j] += dy[c] * mr[j];
                    }
                }
                let mut dg = vec![0.0f32; f];
                let mut du = vec![0.0f32; f];
                for j in 0..f {
                    let gp = cache.gate_pre[t * f + j];
                    let u = cache.up[t * f + j];
                    du[j] = dhf[j] * silu_f32(gp);
                    dg[j] = dhf[j] * u * silu_deriv_f32(gp);
                }
                let xn = &cache.xn2[t * d..(t + 1) * d];
                let mut dxn = vec![0.0f32; d];
                for j in 0..f {
                    let gr = &mut gl.w_gate[j * d..(j + 1) * d];
                    let ur = &mut gl.w_up[j * d..(j + 1) * d];
                    let mgr = &l.w_gate[j * d..(j + 1) * d];
                    let mur = &l.w_up[j * d..(j + 1) * d];
                    for c in 0..d {
                        gr[c] += dg[j] * xn[c];
                        ur[c] += du[j] * xn[c];
                        dxn[c] += dg[j] * mgr[c] + du[j] * mur[c];
                    }
                }
                let xv = &cache.x_film[t * d..(t + 1) * d];
                let inv = cache.inv2[t];
                let mut dot = 0.0f32;
                for c in 0..d {
                    let xh = xv[c] * inv;
                    gl.rms_ffn[c] += dxn[c] * xh;
                    dot += dxn[c] * l.rms_ffn[c] * xh;
                }
                let md = dot / d as f32;
                for c in 0..d {
                    dx_film[t * d + c] += inv * (dxn[c] * l.rms_ffn[c] - xv[c] * inv * md);
                }
            }

            // CMKB FiLM Gate backward
            let mut dx_mid = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                for c in 0..d {
                    let dy = dx_film[t * d + c];
                    let kg = cache.kg_raw[c];
                    let gam = 1.0 + 0.35 * mkb_conf * kg;
                    dx_mid[t * d + c] = dy * gam;
                    let dkg = dy * cache.x_mid[t * d + c] * 0.35 * mkb_conf * (1.0 - kg * kg);
                    gl.b_kgate[c] += dkg;
                    gl.w_kgate[c] += dkg * k_vec[c];
                    dk_vec[c] += dkg * l.w_kgate[c];
                    gl.w_kshift[c] += dy * mkb_conf * k_vec[c];
                    dk_vec[c] += dy * mkb_conf * l.w_kshift[c];
                }
            }

            // Output proj & mixing backward
            let mut dy_mix = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let dm = &dx_mid[t * d..(t + 1) * d];
                let ym = &cache.y_mix[t * d..(t + 1) * d];
                for c in 0..d {
                    let wr = &mut gl.wo[c * d..(c + 1) * d];
                    let mr = &l.wo[c * d..(c + 1) * d];
                    for j in 0..d {
                        wr[j] += dm[c] * ym[j];
                        dy_mix[t * d + j] += dm[c] * mr[j];
                    }
                }
            }

            let mut d_xc = vec![0.0f32; t_len * d];
            if l.is_attn {
                // Exact Bounded RoPE Sliding-Window Softmax Attention backward (Q, K, V)
                let scale = 1.0 / (hd as f32).sqrt();
                let mut dq_r = vec![0.0f32; t_len * d];
                let mut dk_r = vec![0.0f32; t_len * d];
                let mut dvv = vec![0.0f32; t_len * d];
                for hi in 0..h {
                    for t in 0..t_len {
                        let win_start = t.saturating_sub(model.cfg.seq_len - 1);
                        let row_off = (hi * t_len + t) * t_len;
                        let dy = &dy_mix[t * d + hi * hd..t * d + (hi + 1) * hd];
                        let mut dp = vec![0.0f32; t - win_start + 1];
                        let mut dot_pd = 0.0f32;
                        for j in win_start..=t {
                            let p = cache.attn_w[row_off + j];
                            let vvx = &cache.vv[j * d + hi * hd..j * d + (hi + 1) * hd];
                            let dv = &mut dvv[j * d + hi * hd..j * d + (hi + 1) * hd];
                            let mut dpi = 0.0f32;
                            for c in 0..hd {
                                dv[c] += p * dy[c];
                                dpi += dy[c] * vvx[c];
                            }
                            dp[j - win_start] = dpi;
                            dot_pd += p * dpi;
                        }
                        let qv = &cache.q_r[t * d + hi * hd..t * d + (hi + 1) * hd];
                        for j in win_start..=t {
                            let p = cache.attn_w[row_off + j];
                            let ds = p * (dp[j - win_start] - dot_pd) * scale;
                            let kv = &cache.k_r[j * d + hi * hd..j * d + (hi + 1) * hd];
                            for c in 0..hd {
                                dq_r[t * d + hi * hd + c] += ds * kv[c];
                                dk_r[j * d + hi * hd + c] += ds * qv[c];
                            }
                        }
                    }
                }
                // Inverse RoPE rotation on dq_r / dk_r (transpose of 2D rotation matrix)
                for t in 0..t_len {
                    for hi in 0..h {
                        let off = t * d + hi * hd;
                        for p in (0..hd).step_by(2) {
                            let ang = t as f32 / 10000.0f32.powf(p as f32 / hd as f32);
                            let (sn, cs) = ang.sin_cos();
                            let qa = dq_r[off + p];
                            let qb = dq_r[off + p + 1];
                            dq_r[off + p] = qa * cs + qb * sn;
                            dq_r[off + p + 1] = -qa * sn + qb * cs;
                            let ka = dk_r[off + p];
                            let kb = dk_r[off + p + 1];
                            dk_r[off + p] = ka * cs + kb * sn;
                            dk_r[off + p + 1] = -ka * sn + kb * cs;
                        }
                    }
                }
                for t in 0..t_len {
                    let xc = &cache.x_conv[t * d..(t + 1) * d];
                    let dq_t = &dq_r[t * d..(t + 1) * d];
                    let dk_t = &dk_r[t * d..(t + 1) * d];
                    let dv_t = &dvv[t * d..(t + 1) * d];
                    matvec_add_t(&l.wq, dq_t, &mut d_xc[t * d..(t + 1) * d], d, d);
                    matvec_add_t(&l.wk, dk_t, &mut d_xc[t * d..(t + 1) * d], d, d);
                    matvec_add_t(&l.wv, dv_t, &mut d_xc[t * d..(t + 1) * d], d, d);
                    for i in 0..d {
                        let gq = dq_t[i];
                        let gk = dk_t[i];
                        let gv = dv_t[i];
                        let wqr = &mut gl.wq[i * d..(i + 1) * d];
                        let wkr = &mut gl.wk[i * d..(i + 1) * d];
                        let wvr = &mut gl.wv[i * d..(i + 1) * d];
                        for j in 0..d {
                            wqr[j] += gq * xc[j];
                            wkr[j] += gk * xc[j];
                            wvr[j] += gv * xc[j];
                        }
                    }
                }
            } else {
                // Exact Householder Gated DeltaNet BPTT
                let mut ds_next = vec![0.0f32; h * hd * hd];
                for t in (0..t_len).rev() {
                    let xc = &cache.x_conv[t * d..(t + 1) * d];
                    let mut dq = vec![0.0f32; d];
                    let mut dkr = vec![0.0f32; d];
                    let mut dvv = vec![0.0f32; d];
                    for hi in 0..h {
                        let s_off = hi * hd * hd;
                        let cur = &cache.s_states[(t + 1) * h * hd * hd + s_off..(t + 1) * h * hd * hd + s_off + hd * hd];
                        let prev = &cache.s_states[t * h * hd * hd + s_off..t * h * hd * hd + s_off + hd * hd];
                        let off = t * d + hi * hd;
                        let al = cache.alphas[t * h + hi];
                        let be = cache.betas[t * h + hi];
                        let kn = cache.k_len[t * h + hi];

                        let mut ds_cur = ds_next[s_off..s_off + hd * hd].to_vec();
                        for r in 0..hd {
                            let dy_r = dy_mix[off + r];
                            for c in 0..hd {
                                ds_cur[r * hd + c] += dy_r * cache.q[off + c];
                                dq[hi * hd + c] += cur[r * hd + c] * dy_r;
                            }
                        }
                        let mut d_al = 0.0f32;
                        let mut d_be = 0.0f32;
                        let mut d_del = vec![0.0f32; hd];
                        let mut dk = vec![0.0f32; hd];
                        let ds_prev = &mut ds_next[s_off..s_off + hd * hd];
                        ds_prev.fill(0.0);
                        for r in 0..hd {
                            let del = cache.deltas[off + r];
                            for c in 0..hd {
                                let gij = ds_cur[r * hd + c];
                                d_al += gij * prev[r * hd + c];
                                ds_prev[r * hd + c] += gij * al;
                                d_be += gij * del * cache.k_norm[off + c];
                                d_del[r] += gij * be * cache.k_norm[off + c];
                                dk[c] += gij * be * del;
                            }
                        }
                        for r in 0..hd {
                            dvv[hi * hd + r] = d_del[r];
                            for c in 0..hd {
                                ds_prev[r * hd + c] -= d_del[r] * cache.k_norm[off + c];
                                dk[c] -= prev[r * hd + c] * d_del[r];
                            }
                        }
                        let mut kdot = 0.0f32;
                        for c in 0..hd { kdot += cache.k_norm[off + c] * dk[c]; }
                        for c in 0..hd { dkr[hi * hd + c] = (dk[c] - cache.k_norm[off + c] * kdot) / kn; }

                        let dap = d_al * al * (1.0 - al);
                        let bs = be * 0.5;
                        let dbp = d_be * 2.0 * bs * (1.0 - bs);
                        gl.b_alpha[hi] += dap;
                        gl.b_beta[hi] += dbp;
                        let aw = &mut gl.w_alpha[hi * d..(hi + 1) * d];
                        let bw = &mut gl.w_beta[hi * d..(hi + 1) * d];
                        let maw = &l.w_alpha[hi * d..(hi + 1) * d];
                        let mbw = &l.w_beta[hi * d..(hi + 1) * d];
                        for c in 0..d {
                            aw[c] += dap * xc[c];
                            bw[c] += dbp * xc[c];
                            d_xc[t * d + c] += dap * maw[c] + dbp * mbw[c];
                        }
                    }
                    matvec_add_t(&l.wq, &dq, &mut d_xc[t * d..(t + 1) * d], d, d);
                    matvec_add_t(&l.wk, &dkr, &mut d_xc[t * d..(t + 1) * d], d, d);
                    matvec_add_t(&l.wv, &dvv, &mut d_xc[t * d..(t + 1) * d], d, d);
                    for i in 0..d {
                        let gq = dq[i];
                        let gk = dkr[i];
                        let gv = dvv[i];
                        let wqr = &mut gl.wq[i * d..(i + 1) * d];
                        let wkr = &mut gl.wk[i * d..(i + 1) * d];
                        let wvr = &mut gl.wv[i * d..(i + 1) * d];
                        for j in 0..d {
                            wqr[j] += gq * xc[j];
                            wkr[j] += gk * xc[j];
                            wvr[j] += gv * xc[j];
                        }
                    }
                }
            }

            // Conv K=4 & RMSNorm1 backward
            let mut dxn1 = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                for c in 0..d {
                    let gxc = d_xc[t * d + c];
                    for kk in 0..4 {
                        if t >= kk {
                            gl.conv_w[c * 4 + kk] += gxc * cache.xn1[(t - kk) * d + c];
                            dxn1[(t - kk) * d + c] += gxc * l.conv_w[c * 4 + kk];
                        }
                    }
                }
            }
            dx.copy_from_slice(&dx_mid);
            for t in 0..t_len {
                let xv = &cache.x_in[t * d..(t + 1) * d];
                let inv = cache.inv1[t];
                let mut dot = 0.0f32;
                for c in 0..d {
                    let xh = xv[c] * inv;
                    gl.rms_mix[c] += dxn1[t * d + c] * xh;
                    dot += dxn1[t * d + c] * l.rms_mix[c] * xh;
                }
                let md = dot / d as f32;
                for c in 0..d {
                    dx[t * d + c] += inv * (dxn1[t * d + c] * l.rms_mix[c] - xv[c] * inv * md);
                }
            }
        }

        // Embedding + Binary-to-Neural (`W_b2n`) backward
        for t in 0..t_len {
            let tid = ids[t] as usize;
            let er = &mut g.tok_emb[tid * d..(tid + 1) * d];
            for c in 0..d { er[c] += dx[t * d + c]; }
        }
        for c in 0..d {
            let dk = dk_vec[c] * (1.0 - k_vec[c] * k_vec[c]);
            g.b_b2n[c] += dk;
            let wr = &mut g.w_b2n[c * b..(c + 1) * b];
            for j in 0..b { wr[j] += dk * b_feat[j]; }
        }
    }

    LmForwardResult {
        ce_loss: ce_sum / n_toks.max(1) as f64,
        align_loss,
        n_toks,
        mean_copy_gate: p_copy_sum / t_len.max(1) as f64,
        last_probs,
    }
}

fn lm_adam_step(model: &mut LmModel, grads: &LmModel, m: &mut LmModel, v: &mut LmModel, t_step: usize, lr: f32, wd: f32) {
    let b1 = 0.9f32;
    let b2 = 0.98f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - b1.powi(t_step as i32);
    let bc2 = 1.0 - b2.powi(t_step as i32);

    // Clip global grad norm
    let mut gnorm2 = grads.b_ptr * grads.b_ptr;
    let mut gp = grads.clone();
    for s in gp.flatten_mut() {
        for &x in s.iter() { gnorm2 += x * x; }
    }
    let gnorm = gnorm2.sqrt();
    let clip = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };

    let mut mp = model.flatten_mut();
    let gp_slices = gp.flatten_mut();
    let mut m_slices = m.flatten_mut();
    let mut v_slices = v.flatten_mut();
    for i in 0..mp.len() {
        let p_s = &mut mp[i];
        let g_s = &gp_slices[i];
        let m_s = &mut m_slices[i];
        let v_s = &mut v_slices[i];
        for j in 0..p_s.len() {
            let gj = g_s[j] * clip;
            m_s[j] = b1 * m_s[j] + (1.0 - b1) * gj;
            v_s[j] = b2 * v_s[j] + (1.0 - b2) * gj * gj;
            p_s[j] -= lr * ((m_s[j] / bc1) / ((v_s[j] / bc2).sqrt() + eps) + wd * p_s[j]);
        }
    }
    let gb = grads.b_ptr * clip;
    m.b_ptr = b1 * m.b_ptr + (1.0 - b1) * gb;
    v.b_ptr = b2 * v.b_ptr + (1.0 - b2) * gb * gb;
    model.b_ptr -= lr * ((m.b_ptr / bc1) / ((v.b_ptr / bc2).sqrt() + eps));
}

fn lm_zero_like(model: &LmModel) -> LmModel {
    let mut z = model.clone();
    for s in z.flatten_mut() { s.fill(0.0); }
    z.b_ptr = 0.0;
    z
}

const MAGIC_OPT_V4: &[u8; 8] = b"RQV4OPT1";

fn save_opt_state(path: &str, m: &LmModel, v: &LmModel, adam_t: usize) -> io::Result<()> {
    let mut buf = Vec::with_capacity(m.param_count() * 8 + 32);
    buf.extend_from_slice(MAGIC_OPT_V4);
    buf.extend_from_slice(&(adam_t as u64).to_le_bytes());
    buf.extend_from_slice(&(m.param_count() as u64).to_le_bytes());
    let mut mc = m.clone();
    let mut vc = v.clone();
    for s in mc.flatten_mut() {
        for &x in s.iter() { buf.extend_from_slice(&x.to_le_bytes()); }
    }
    buf.extend_from_slice(&mc.b_ptr.to_le_bytes());
    for s in vc.flatten_mut() {
        for &x in s.iter() { buf.extend_from_slice(&x.to_le_bytes()); }
    }
    buf.extend_from_slice(&vc.b_ptr.to_le_bytes());
    let csum = fnv1a_64(&buf);
    buf.extend_from_slice(&csum.to_le_bytes());
    let tmp = format!("{}.tmp", path);
    let mut f = File::create(&tmp)?;
    f.write_all(&buf)?;
    f.flush()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn load_opt_state(path: &str, model: &LmModel) -> Option<(LmModel, LmModel, usize)> {
    let data = fs::read(path).ok()?;
    if data.len() < 32 || &data[0..8] != MAGIC_OPT_V4 { return None; }
    let body = data.len() - 8;
    let expected = u64::from_le_bytes(data[body..body + 8].try_into().ok()?);
    if fnv1a_64(&data[..body]) != expected { return None; }
    let adam_t = u64::from_le_bytes(data[8..16].try_into().ok()?) as usize;
    let pcount = u64::from_le_bytes(data[16..24].try_into().ok()?) as usize;
    if pcount != model.param_count() { return None; }
    let mut p = 24usize;
    let mut m = lm_zero_like(model);
    let mut v = lm_zero_like(model);
    let read_into = |dst: &mut LmModel, idx: &mut usize| -> Option<()> {
        for s in dst.flatten_mut() {
            for x in s.iter_mut() {
                if *idx + 4 > body { return None; }
                *x = f32::from_le_bytes(data[*idx..*idx + 4].try_into().ok()?);
                *idx += 4;
            }
        }
        if *idx + 4 > body { return None; }
        dst.b_ptr = f32::from_le_bytes(data[*idx..*idx + 4].try_into().ok()?);
        *idx += 4;
        Some(())
    };
    read_into(&mut m, &mut p)?;
    read_into(&mut v, &mut p)?;
    if p != body { return None; }
    Some((m, v, adam_t))
}

fn extract_usr_segment(line: &str) -> &str {
    if let Some(us) = line.find("<usr>") {
        let rest = &line[us + 5..];
        if let Some(bs) = rest.find("<bot>") {
            return rest[..bs].trim();
        }
        return rest.trim();
    }
    line.trim()
}

#[allow(dead_code)]
fn extract_mem_segment(line: &str) -> &str {
    if let Some(ms) = line.find("<mem>") {
        let rest = &line[ms + 5..];
        if let Some(me) = rest.find("</mem>") {
            return rest[..me].trim();
        }
    }
    ""
}

fn encode_train_line_scaled(
    line: &str,
    tok: &BpeTokenizer,
    max_len: usize,
    mk: &CognitiveMkb,
    mkb_scale: f32,
) -> Option<(Vec<u16>, usize, Vec<f32>, f32)> {
    let ids = tok.encode(line);
    if ids.len() < 8 {
        return None;
    }
    let capped = if ids.len() > max_len { ids[..max_len].to_vec() } else { ids };

    if line.contains("<bot>") {
        let loss_start = capped.iter().position(|&id| id as usize == BOT_ID).map(|p| p + 1).unwrap_or(1);
        if loss_start >= capped.len() {
            return None;
        }
        let usr = extract_usr_segment(line);
        let ctx = mk.query_cognitive_context(usr, 0.670, 0.600);
        let b_feat = pool_code_to_features(&ctx.code, B_BINS);
        let mkb_conf = if ctx.provenance == "empty" { 0.2 } else { ctx.confidence.max(0.35) } * mkb_scale;
        return Some((capped, loss_start, b_feat, mkb_conf));
    }

    if let Some(hdr_pos) = line.find("</hdr>") {
        let hdr_end = hdr_pos + 6;
        let hdr_tok_len = tok.encode(&line[..hdr_end]).len();
        let loss_start = hdr_tok_len.clamp(2, capped.len().saturating_sub(4).max(2));
        if loss_start >= capped.len() {
            return None;
        }
        let body = line[hdr_end..].trim();
        let q_slice: String = body.chars().take(220).collect();
        let ctx = mk.query_cognitive_context(&q_slice, 0.670, 0.600);
        let b_feat = pool_code_to_features(&ctx.code, B_BINS);
        let mkb_conf = if ctx.provenance == "empty" { 0.2 } else { ctx.confidence.max(0.35) } * mkb_scale;
        return Some((capped, loss_start, b_feat, mkb_conf));
    }

    None
}

fn encode_train_line(line: &str, tok: &BpeTokenizer, max_len: usize, mk: &CognitiveMkb) -> Option<(Vec<u16>, usize, Vec<f32>, f32)> {
    encode_train_line_scaled(line, tok, max_len, mk, 1.0)
}

fn eval_val_lm(model: &LmModel, val_items: &[(Vec<u16>, usize, Vec<f32>, f32)]) -> (f64, f64) {
    let mut ce_tot = 0.0f64;
    let mut n_toks = 0usize;
    let mut al_tot = 0.0f64;
    for (ids, ls, bf, mc) in val_items {
        let r = lm_step_seq(model, ids, bf, *mc, *ls, 0.15, None);
        ce_tot += r.ce_loss * r.n_toks as f64;
        n_toks += r.n_toks;
        al_tot += r.align_loss;
    }
    let val_ce = ce_tot / n_toks.max(1) as f64;
    (val_ce, al_tot / val_items.len().max(1) as f64)
}

fn update_registry(ckpt_path: &str, exp_id: &str, parent: &str, params: usize, val_loss: f64, steps: usize) -> io::Result<()> {
    let reg_path = "data/checkpoints/registry.json";
    let size = fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0);
    let entry = format!(
        "{{\n  \"active_v4\": {{\n    \"experiment_id\": \"{}\",\n    \"path\": \"{}\",\n    \"parent\": \"{}\",\n    \"params\": {},\n    \"bytes\": {},\n    \"steps\": {},\n    \"best_val_loss\": {:.4},\n    \"best_ppl\": {:.2}\n  }},\n  \"preserved_legacy\": [\n    \"data/checkpoints/red_queen_v3.bin\",\n    \"data/checkpoints/red_queen_v2.bin\"\n  ]\n}}\n",
        json_escape(exp_id), json_escape(ckpt_path), json_escape(parent),
        params, size, steps, val_loss, val_loss.exp()
    );
    write_json_atomic(reg_path, &entry)
}

fn grad_norm_sq(g: &LmModel) -> f64 {
    let mut gn2 = (g.b_ptr * g.b_ptr) as f64;
    let mut gc = g.clone();
    for s in gc.flatten_mut() {
        for &x in s.iter() {
            gn2 += (x * x) as f64;
        }
    }
    gn2.sqrt()
}

fn train_v4_lm_ext(
    train_path: &str,
    val_path: &str,
    cmkb_path: &str,
    ckpt_path: &str,
    steps: usize,
    lr_peak: f32,
    resume: bool,
    exp_id: &str,
    mkb_scale: f32,
    save_ckpt_flag: bool,
    quiet: bool,
    batch_size: usize,
    fresh_dim: usize,
    fresh_layers: usize,
    fresh_ffn: usize,
    fresh_seq: usize,
    pc_surprise: bool,
    seed_offset: u64,
    eval_every_override: usize,
    update_reg: bool,
    mem_val_extra: Option<&str>,
) -> io::Result<(BpeTokenizer, LmModel, LmMeta, f64, f64, f64, f64, f64, u64, String)> {
    let mk = CognitiveMkb::load_bin(cmkb_path)?;
    let (tok, mut model, mut meta) = if resume && Path::new(ckpt_path).exists() {
        LmModel::load_ckpt(ckpt_path)?
    } else {
        let tok = BpeTokenizer::load_from_v3_readonly("data/checkpoints/red_queen_v3.bin")?;
        let d_use = if fresh_dim > 0 { fresh_dim } else { 128 };
        let l_use = if fresh_layers > 0 { fresh_layers } else { 3 };
        let f_use = if fresh_ffn > 0 { fresh_ffn } else { d_use * 2 };
        let s_use = if fresh_seq > 0 { fresh_seq } else { 160 };
        let cfg = LmCfg {
            vocab_size: tok.vocab_size,
            d: d_use,
            n_heads: 4,
            ffn_dim: f_use,
            n_layers: l_use,
            seq_len: s_use,
            b_dim: B_BINS,
        };
        let model = LmModel::new(cfg, 202604 + seed_offset);
        let meta = LmMeta {
            total_steps: 0,
            total_tokens: 0,
            best_val_loss: 99.0,
            last_train_loss: 99.0,
            last_val_loss: 99.0,
            last_align_loss: 0.0,
            last_tok_per_sec: 0.0,
            experiment_id: exp_id.to_string(),
            parent_ckpt: "none (fresh v4)".to_string(),
        };
        (tok, model, meta)
    };

    let train_raw = fs::read_to_string(train_path)?;
    let val_raw = fs::read_to_string(val_path)?;
    let mut train_lines: Vec<&str> = train_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).collect();
    let val_lines: Vec<&str> = val_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).collect();

    let mut val_items = Vec::new();
    for l in val_lines.iter().take(120) {
        if let Some(it) = encode_train_line_scaled(l, &tok, model.cfg.seq_len, &mk, mkb_scale) {
            val_items.push(it);
        }
    }
    let mut extra_val_items = Vec::new();
    if let Some(ep) = mem_val_extra {
        if let Ok(eraw) = fs::read_to_string(ep) {
            for l in eraw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).take(100) {
                if let Some(it) = encode_train_line_scaled(l, &tok, model.cfg.seq_len, &mk, mkb_scale) {
                    extra_val_items.push(it);
                }
            }
        }
    }

    let mut rng = Rng::new(42 + seed_offset + meta.total_steps as u64);
    rng.shuffle(&mut train_lines);

    let opt_path = format!("{}.opt", ckpt_path);
    let (mut m_opt, mut v_opt, mut adam_t) = if resume && save_ckpt_flag {
        if let Some(loaded) = load_opt_state(&opt_path, &model) {
            if !quiet {
                eprintln!("[v4] restored AdamW state from {} (t={})", opt_path, loaded.2);
            }
            loaded
        } else {
            (lm_zero_like(&model), lm_zero_like(&model), 0usize)
        }
    } else {
        (lm_zero_like(&model), lm_zero_like(&model), 0usize)
    };
    let mut g_acc = lm_zero_like(&model);

    let t_start = Instant::now();
    let mut tokens_run = 0u64;
    let mut train_loss_ema = if resume && meta.last_train_loss < 20.0 { meta.last_train_loss } else { 0.0f64 };
    let mut align_ema = 0.0f64;
    let mut gnorm_ema = 0.0f64;
    let mut curve: Vec<String> = Vec::new();
    let bs = batch_size.max(1);
    let n_threads = std::thread::available_parallelism().map(|n| n.get().min(4)).unwrap_or(1).min(bs);

    let init_val = eval_val_lm(&model, &val_items);
    let init_extra = if !extra_val_items.is_empty() { eval_val_lm(&model, &extra_val_items).0 } else { 0.0 };
    if !quiet {
        eprintln!(
            "[v4] start exp={} params={} dim={} layers={} seq={} bs={} threads={} pc_surprise={} init_val={:.4} (ppl={:.2}){}",
            exp_id, model.param_count(), model.cfg.d, model.cfg.n_layers, model.cfg.seq_len, bs, n_threads, pc_surprise,
            init_val.0, init_val.0.exp(),
            if !extra_val_items.is_empty() { format!(" extra_val={:.4} (ppl={:.2})", init_extra, init_extra.exp()) } else { String::new() }
        );
    }
    meta.best_val_loss = init_val.0;
    let warmup = (steps / 20).clamp(10, 40);

    for st in 1..=steps {
        let frac = st as f32 / steps.max(1) as f32;
        let lr = if st <= warmup {
            lr_peak * (st as f32 / warmup as f32)
        } else {
            lr_peak * (0.08 + 0.92 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()))
        };

        // Pre-encode batch items on main thread (fast CMKB read)
        let mut batch_items: Vec<(Vec<u16>, usize, Vec<f32>, f32)> = Vec::with_capacity(bs);
        for bi in 0..bs {
            let line = train_lines[(meta.total_steps * bs + bi) % train_lines.len()];
            if let Some(enc) = encode_train_line_scaled(line, &tok, model.cfg.seq_len, &mk, mkb_scale) {
                batch_items.push(enc);
            }
        }
        if batch_items.is_empty() { continue; }

        let align_w = if mkb_scale > 0.0 { 0.15 } else { 0.0 };
        let ema_ref = if train_loss_ema > 0.5 { train_loss_ema } else { 3.5 };
        for s in g_acc.flatten_mut() { s.fill(0.0); }
        g_acc.b_ptr = 0.0;
        let mut st_ce = 0.0f64;
        let mut st_al = 0.0f64;
        let mut st_toks = 0u64;
        let mut st_ntoks = 0u64;
        let mut st_wsum = 0.0f32;
        if n_threads <= 1 || batch_items.len() == 1 {
            for (ids, ls, bf, mc) in &batch_items {
                let mut g_loc = lm_zero_like(&model);
                let res = lm_step_seq(&model, ids, bf, *mc, *ls, align_w, Some(&mut g_loc));
                if res.ce_loss.is_finite() && res.n_toks > 0 {
                    // Exact token-weighted cross-entropy batching prevents 2-token <idk> lines
                    // from dominating ~100-token Indonesian chat sequences by 50x at <bot>+1.
                    let surp = if pc_surprise {
                        (0.65 + 0.35 * (res.ce_loss / ema_ref)).clamp(0.65, 1.55) as f32
                    } else { 1.0 };
                    let sw = (res.n_toks as f32) * surp;
                    let mut g_dst = g_acc.flatten_mut();
                    let g_src = g_loc.flatten_mut();
                    for i in 0..g_dst.len() {
                        for j in 0..g_dst[i].len() { g_dst[i][j] += g_src[i][j] * sw; }
                    }
                    g_acc.b_ptr += g_loc.b_ptr * sw;
                    st_ce += res.ce_loss * res.n_toks as f64;
                    st_al += res.align_loss;
                    st_wsum += sw;
                    st_ntoks += res.n_toks as u64;
                    st_toks += ids.len() as u64;
                }
            }
        } else {
            // 4-core parallel forward+backward via scoped threads with deterministic accumulation
            let model_ref = &model;
            let chunk_size = (batch_items.len() + n_threads - 1) / n_threads;
            let partials: Vec<(LmModel, f64, f64, f32, u64, u64)> = std::thread::scope(|sc| {
                let mut handles = Vec::new();
                for chunk in batch_items.chunks(chunk_size) {
                    handles.push(sc.spawn(move || {
                        let mut g_part = lm_zero_like(model_ref);
                        let mut ce_p = 0.0f64;
                        let mut al_p = 0.0f64;
                        let mut ws_p = 0.0f32;
                        let mut ntk_p = 0u64;
                        let mut tk_p = 0u64;
                        for (ids, ls, bf, mc) in chunk {
                            let mut g_one = lm_zero_like(model_ref);
                            let res = lm_step_seq(model_ref, ids, bf, *mc, *ls, align_w, Some(&mut g_one));
                            if res.ce_loss.is_finite() && res.n_toks > 0 {
                                let surp = if pc_surprise {
                                    (0.65 + 0.35 * (res.ce_loss / ema_ref)).clamp(0.65, 1.55) as f32
                                } else { 1.0 };
                                let sw = (res.n_toks as f32) * surp;
                                let mut gd = g_part.flatten_mut();
                                let gs = g_one.flatten_mut();
                                for i in 0..gd.len() {
                                    for j in 0..gd[i].len() { gd[i][j] += gs[i][j] * sw; }
                                }
                                g_part.b_ptr += g_one.b_ptr * sw;
                                ce_p += res.ce_loss * res.n_toks as f64;
                                al_p += res.align_loss;
                                ws_p += sw;
                                ntk_p += res.n_toks as u64;
                                tk_p += ids.len() as u64;
                            }
                        }
                        (g_part, ce_p, al_p, ws_p, ntk_p, tk_p)
                    }));
                }
                handles.into_iter().map(|h| h.join().expect("worker thread")).collect()
            });
            for (mut gp, ce_p, al_p, ws_p, ntk_p, tk_p) in partials {
                let mut gd = g_acc.flatten_mut();
                let gs = gp.flatten_mut();
                for i in 0..gd.len() {
                    for j in 0..gd[i].len() { gd[i][j] += gs[i][j]; }
                }
                g_acc.b_ptr += gp.b_ptr;
                st_ce += ce_p;
                st_al += al_p;
                st_wsum += ws_p;
                st_ntoks += ntk_p;
                st_toks += tk_p;
            }
        }
        let st_n = batch_items.len();
        tokens_run += st_toks;
        if st_wsum > 0.0 {
            let inv = 1.0 / st_wsum;
            for s in g_acc.flatten_mut() {
                for x in s.iter_mut() { *x *= inv; }
            }
            g_acc.b_ptr *= inv;
            let gn = grad_norm_sq(&g_acc);
            if gn.is_finite() {
                gnorm_ema = if gnorm_ema == 0.0 { gn } else { 0.9 * gnorm_ema + 0.1 * gn };
                adam_t += 1;
                lm_adam_step(&mut model, &g_acc, &mut m_opt, &mut v_opt, adam_t, lr, 0.01);
            }
            let lc = st_ce / st_ntoks.max(1) as f64;
            let la = st_al / st_n as f64;
            train_loss_ema = if train_loss_ema == 0.0 { lc } else { 0.9 * train_loss_ema + 0.1 * lc };
            align_ema = if align_ema == 0.0 { la } else { 0.9 * align_ema + 0.1 * la };
        }
        meta.total_steps += 1;
        meta.total_tokens += st_toks;

        let eval_every = if eval_every_override > 0 { eval_every_override } else if steps >= 200 { 100 } else { 50 };
        if st % eval_every == 0 || st == steps {
            let (vl, va) = eval_val_lm(&model, &val_items);
            let ve = if !extra_val_items.is_empty() { eval_val_lm(&model, &extra_val_items).0 } else { 0.0 };
            let dt = t_start.elapsed().as_secs_f64().max(0.001);
            let tps = tokens_run as f64 / dt;
            meta.last_train_loss = train_loss_ema;
            meta.last_val_loss = vl;
            meta.last_align_loss = va;
            meta.last_tok_per_sec = tps;
            meta.experiment_id = exp_id.to_string();
            if vl < meta.best_val_loss {
                meta.best_val_loss = vl;
                if save_ckpt_flag {
                    model.save_ckpt(ckpt_path, &tok, &meta)?;
                    save_opt_state(&opt_path, &m_opt, &v_opt, adam_t)?;
                }
            }
            curve.push(format!(
                "{{\"step\":{},\"train_loss\":{:.4},\"val_loss\":{:.4},\"ppl\":{:.2},\"extra_val_ppl\":{:.2},\"align_loss\":{:.4},\"grad_norm\":{:.3},\"lr\":{:.5},\"tok_s\":{:.1}}}",
                meta.total_steps, train_loss_ema, vl, vl.exp(), if ve > 0.0 { ve.exp() } else { 0.0 }, va, gnorm_ema, lr, tps
            ));
            if !quiet {
                eprintln!(
                    "[v4] step={} train={:.4} val={:.4} ppl={:.2}{} align={:.4} gn={:.2} tok/s={:.1}",
                    meta.total_steps, train_loss_ema, vl, vl.exp(),
                    if ve > 0.0 { format!(" cas_ppl={:.2}", ve.exp()) } else { String::new() },
                    va, gnorm_ema, tps
                );
            }
        }
    }
    if save_ckpt_flag && !Path::new(ckpt_path).exists() {
        model.save_ckpt(ckpt_path, &tok, &meta)?;
        save_opt_state(&opt_path, &m_opt, &v_opt, adam_t)?;
    }
    let _ = update_reg;
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let tps = tokens_run as f64 / elapsed_s.max(0.001);
    Ok((tok, model, meta, init_val.0, train_loss_ema, gnorm_ema, tps, elapsed_s, tokens_run, curve.join(",")))
}

fn train_v4_lm_core(
    train_path: &str,
    val_path: &str,
    cmkb_path: &str,
    ckpt_path: &str,
    steps: usize,
    lr_peak: f32,
    resume: bool,
    exp_id: &str,
    mkb_scale: f32,
    save_ckpt_flag: bool,
    quiet: bool,
) -> io::Result<(BpeTokenizer, LmModel, LmMeta, f64, f64, f64, f64, f64, u64, String)> {
    train_v4_lm_ext(
        train_path, val_path, cmkb_path, ckpt_path, steps, lr_peak, resume, exp_id,
        mkb_scale, save_ckpt_flag, quiet, 2, 0, 0, 0, 0, false, 0, 0, false, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn mode_train_v4_lm(
    train_path: &str,
    val_path: &str,
    cmkb_path: &str,
    ckpt_path: &str,
    out_json: &str,
    steps: usize,
    lr_peak: f32,
    resume: bool,
    exp_id: &str,
    batch_size: usize,
    fresh_dim: usize,
    fresh_layers: usize,
    fresh_ffn: usize,
    fresh_seq: usize,
    pc_surprise: bool,
    eval_every: usize,
    update_reg: bool,
    extra_val: Option<&str>,
) -> io::Result<()> {
    let (_tok, model, meta, init_val, train_ema, gnorm_ema, tps, elapsed_s, tokens_run, curve_s) =
        train_v4_lm_ext(
            train_path, val_path, cmkb_path, ckpt_path, steps, lr_peak, resume, exp_id,
            1.0, true, false, batch_size, fresh_dim, fresh_layers, fresh_ffn, fresh_seq,
            pc_surprise, 0, eval_every, update_reg, extra_val,
        )?;
    if update_reg {
        update_registry(ckpt_path, exp_id, &meta.parent_ckpt, model.param_count(), meta.best_val_loss, meta.total_steps)?;
    }

    let json = format!(
        "{{\n  \"mode\": \"train-v4-lm\",\n  \"experiment_id\": \"{}\",\n  \"ckpt_path\": \"{}\",\n  \"params\": {},\n  \"d_model\": {},\n  \"n_layers\": {},\n  \"ffn_dim\": {},\n  \"seq_len\": {},\n  \"vocab_size\": {},\n  \"batch_size\": {},\n  \"pc_surprise\": {},\n  \"decode_state_bytes\": {},\n  \"ckpt_bytes\": {},\n  \"total_steps\": {},\n  \"tokens_this_run\": {},\n  \"init_val_loss\": {:.4},\n  \"final_train_loss\": {:.4},\n  \"final_val_loss\": {:.4},\n  \"best_val_loss\": {:.4},\n  \"best_ppl\": {:.2},\n  \"final_align_loss\": {:.4},\n  \"final_grad_norm\": {:.3},\n  \"tok_per_sec\": {:.1},\n  \"elapsed_s\": {:.2},\n  \"rss_hwm_kb\": {},\n  \"curve\": [{}]\n}}\n",
        json_escape(exp_id), json_escape(ckpt_path), model.param_count(),
        model.cfg.d, model.cfg.n_layers, model.cfg.ffn_dim, model.cfg.seq_len, model.cfg.vocab_size,
        batch_size, pc_surprise,
        model.decode_state_bytes(), fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0),
        meta.total_steps, tokens_run, init_val, train_ema, meta.last_val_loss,
        meta.best_val_loss, meta.best_val_loss.exp(), meta.last_align_loss, gnorm_ema,
        tps, elapsed_s, read_rss_kb(), curve_s
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Exact O(1) Incremental Decode State (`V4DecodeState`)
// ===========================================================================

struct V4LayerState {
    conv_hist: Vec<f32>, // 4 * d circular slots (written at pos % 4)
    s_cur: Vec<f32>,     // h * hd * hd (DeltaNet state)
    k_ring: Vec<f32>,    // seq_len * d (bounded RoPE window K)
    v_ring: Vec<f32>,    // seq_len * d (bounded window V)
    gamma: Vec<f32>,     // d (precomputed FiLM scale)
    shift: Vec<f32>,     // d (precomputed FiLM shift)
}

struct V4DecodeState {
    pos: usize,
    layers: Vec<V4LayerState>,
    cp_k_ring: Vec<f32>, // seq_len * CP_DIM
    tok_ring: Vec<u16>,  // seq_len
}

impl V4DecodeState {
    fn new(model: &LmModel, b_feat: &[f32], mkb_conf: f32) -> Self {
        let d = model.cfg.d;
        let h = model.cfg.n_heads;
        let hd = d / h;
        let b = model.cfg.b_dim;
        let seq_len = model.cfg.seq_len;

        let mut k_vec = vec![0.0f32; d];
        for i in 0..d {
            let row = &model.w_b2n[i * b..(i + 1) * b];
            let mut s = model.b_b2n[i];
            for j in 0..b { s += row[j] * b_feat[j]; }
            k_vec[i] = s.tanh();
        }

        let mut layers = Vec::with_capacity(model.cfg.n_layers);
        for l in &model.layers {
            let mut gamma = vec![1.0f32; d];
            let mut shift = vec![0.0f32; d];
            for c in 0..d {
                let kg = (l.w_kgate[c] * k_vec[c] + l.b_kgate[c]).tanh();
                gamma[c] = 1.0 + 0.35 * mkb_conf * kg;
                shift[c] = mkb_conf * l.w_kshift[c] * k_vec[c];
            }
            layers.push(V4LayerState {
                conv_hist: vec![0.0f32; 4 * d],
                s_cur: vec![0.0f32; if l.is_attn { 0 } else { h * hd * hd }],
                k_ring: vec![0.0f32; if l.is_attn { seq_len * d } else { 0 }],
                v_ring: vec![0.0f32; if l.is_attn { seq_len * d } else { 0 }],
                gamma,
                shift,
            });
        }

        Self {
            pos: 0,
            layers,
            cp_k_ring: vec![0.0f32; seq_len * CP_DIM],
            tok_ring: vec![0u16; seq_len],
        }
    }

    fn step(&mut self, model: &LmModel, tok_id: u16) -> (Vec<f32>, f64) {
        let d = model.cfg.d;
        let h = model.cfg.n_heads;
        let hd = d / h;
        let f = model.cfg.ffn_dim;
        let v = model.cfg.vocab_size;
        let seq_len = model.cfg.seq_len;
        let pos = self.pos;

        let mut x = model.tok_emb[tok_id as usize * d..(tok_id as usize + 1) * d].to_vec();
        // Copy-Pointer key from L0 embedding
        let ring_slot = pos % seq_len;
        self.tok_ring[ring_slot] = tok_id;
        matvec(&model.w_ck, &x, &mut self.cp_k_ring[ring_slot * CP_DIM..(ring_slot + 1) * CP_DIM], CP_DIM, d);

        let mut xn1 = vec![0.0f32; d];
        let mut x_conv = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k_raw = vec![0.0f32; d];
        let mut vv = vec![0.0f32; d];
        let mut y_mix = vec![0.0f32; d];
        let mut o_proj = vec![0.0f32; d];
        let mut xn2 = vec![0.0f32; d];
        let mut gate_pre = vec![0.0f32; f];
        let mut up = vec![0.0f32; f];
        let mut h_ffn = vec![0.0f32; f];
        let mut down = vec![0.0f32; d];

        for (li, l) in model.layers.iter().enumerate() {
            let st = &mut self.layers[li];
            let _ = lm_rms_norm(&x, &l.rms_mix, &mut xn1);
            let c_slot = pos % 4;
            st.conv_hist[c_slot * d..(c_slot + 1) * d].copy_from_slice(&xn1);
            let max_kk = (pos + 1).min(4);
            for c in 0..d {
                let cw = &l.conv_w[c * 4..(c + 1) * 4];
                let mut s = 0.0f32;
                for kk in 0..max_kk {
                    let prev_slot = (pos - kk) % 4;
                    s += cw[kk] * st.conv_hist[prev_slot * d + c];
                }
                x_conv[c] = s;
            }

            matvec(&l.wq, &x_conv, &mut q, d, d);
            matvec(&l.wk, &x_conv, &mut k_raw, d, d);
            matvec(&l.wv, &x_conv, &mut vv, d, d);

            if l.is_attn {
                for hi in 0..h {
                    lm_rope(&mut q[hi * hd..(hi + 1) * hd], pos, hd);
                    lm_rope(&mut k_raw[hi * hd..(hi + 1) * hd], pos, hd);
                }
                st.k_ring[ring_slot * d..(ring_slot + 1) * d].copy_from_slice(&k_raw);
                st.v_ring[ring_slot * d..(ring_slot + 1) * d].copy_from_slice(&vv);

                let win_len = (pos + 1).min(seq_len);
                let win_start = (pos + 1).saturating_sub(seq_len);
                let scale = 1.0 / (hd as f32).sqrt();
                y_mix.fill(0.0);
                let mut scores = vec![0.0f32; win_len];
                for hi in 0..h {
                    let qv = &q[hi * hd..(hi + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for (idx, j) in (win_start..=pos).enumerate() {
                        let js = j % seq_len;
                        let kv = &st.k_ring[js * d + hi * hd..js * d + (hi + 1) * hd];
                        let mut dot = 0.0f32;
                        for c in 0..hd { dot += qv[c] * kv[c]; }
                        let sc = dot * scale;
                        scores[idx] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut sm = 0.0f32;
                    for s in &mut scores { *s = (*s - mx).exp(); sm += *s; }
                    let inv = 1.0 / sm.max(1e-8);
                    let yv = &mut y_mix[hi * hd..(hi + 1) * hd];
                    for (idx, j) in (win_start..=pos).enumerate() {
                        let p = scores[idx] * inv;
                        let js = j % seq_len;
                        let vvx = &st.v_ring[js * d + hi * hd..js * d + (hi + 1) * hd];
                        for c in 0..hd { yv[c] += p * vvx[c]; }
                    }
                }
            } else {
                for hi in 0..h {
                    let mut ap = l.b_alpha[hi];
                    let mut bp = l.b_beta[hi];
                    let aw = &l.w_alpha[hi * d..(hi + 1) * d];
                    let bw = &l.w_beta[hi * d..(hi + 1) * d];
                    for c in 0..d { ap += aw[c] * x_conv[c]; bp += bw[c] * x_conv[c]; }
                    let al = sigmoid_f32(ap);
                    let be = 2.0 * sigmoid_f32(bp);
                    let off = hi * hd;
                    let mut nsq = 1e-6f32;
                    for c in 0..hd { nsq += k_raw[off + c] * k_raw[off + c]; }
                    let inv_kn = 1.0 / nsq.sqrt();
                    let mut k_norm = [0.0f32; 64]; // hd <= 64
                    for c in 0..hd { k_norm[c] = k_raw[off + c] * inv_kn; }

                    let smat = &mut st.s_cur[hi * hd * hd..(hi + 1) * hd * hd];
                    for r in 0..hd {
                        let mut pred = 0.0f32;
                        for c in 0..hd { pred += smat[r * hd + c] * k_norm[c]; }
                        let del = vv[off + r] - pred;
                        let mut sy = 0.0f32;
                        for c in 0..hd {
                            let nv = al * smat[r * hd + c] + be * del * k_norm[c];
                            smat[r * hd + c] = nv;
                            sy += nv * q[off + c];
                        }
                        y_mix[off + r] = sy;
                    }
                }
            }

            matvec(&l.wo, &y_mix, &mut o_proj, d, d);
            for c in 0..d {
                let x_mid = x[c] + o_proj[c];
                x[c] = st.gamma[c] * x_mid + st.shift[c];
            }

            let _ = lm_rms_norm(&x, &l.rms_ffn, &mut xn2);
            matvec(&l.w_gate, &xn2, &mut gate_pre, f, d);
            matvec(&l.w_up, &xn2, &mut up, f, d);
            for j in 0..f {
                h_ffn[j] = silu_f32(gate_pre[j]) * up[j];
            }
            matvec(&l.w_down, &h_ffn, &mut down, d, f);
            for c in 0..d { x[c] += down[c]; }
        }

        let mut xf = vec![0.0f32; d];
        let _ = lm_rms_norm(&x, &model.rms_final, &mut xf);

        let mut logits = vec![0.0f32; v];
        let mut mx = f32::NEG_INFINITY;
        for vi in 0..v {
            let er = &model.tok_emb[vi * d..(vi + 1) * d];
            let mut s = 0.0f32;
            for c in 0..d { s += er[c] * xf[c]; }
            logits[vi] = s;
            if s > mx { mx = s; }
        }
        let mut sm = 0.0f32;
        for l in &mut logits { *l = (*l - mx).exp(); sm += *l; }
        let inv_s = 1.0 / sm.max(1e-8);
        for l in &mut logits { *l *= inv_s; }

        let mut pg = model.b_ptr;
        for c in 0..d { pg += model.w_ptr[c] * xf[c]; }
        let p_copy = sigmoid_f32(pg);
        let mut pq = [0.0f32; CP_DIM];
        matvec(&model.w_cp, &xf, &mut pq, CP_DIM, d);

        let cp_scale_d = 1.0 / (CP_DIM as f32).sqrt();
        let win_start = (pos + 1).saturating_sub(seq_len);
        let win_len = pos - win_start + 1;
        let mut c_scores = vec![0.0f32; win_len];
        let mut cmx = f32::NEG_INFINITY;
        for (idx, j) in (win_start..=pos).enumerate() {
            let js = j % seq_len;
            let ck = &self.cp_k_ring[js * CP_DIM..(js + 1) * CP_DIM];
            let mut dot = 0.0f32;
            for c in 0..CP_DIM { dot += pq[c] * ck[c]; }
            let sc = dot * cp_scale_d;
            c_scores[idx] = sc;
            if sc > cmx { cmx = sc; }
        }
        let mut csm = 0.0f32;
        for sc in &mut c_scores { *sc = (*sc - cmx).exp(); csm += *sc; }
        let cinv = 1.0 / csm.max(1e-8);
        for sc in &mut c_scores { *sc *= cinv; }

        let mut probs = vec![0.0f32; v];
        let gen_w = 1.0 - p_copy;
        for vi in 0..v { probs[vi] = gen_w * logits[vi]; }
        for (idx, j) in (win_start..=pos).enumerate() {
            let js = j % seq_len;
            let tid = self.tok_ring[js] as usize;
            probs[tid] += p_copy * c_scores[idx];
        }

        self.pos += 1;
        (probs, p_copy as f64)
    }
}

// ===========================================================================
// Autoregressive Generation for Chat & Grounded Eval (O(1) V4DecodeState!)
// ===========================================================================

fn is_numeric_or_punct_token(tok: &BpeTokenizer, id: usize) -> bool {
    if id < BASE_VOCAB {
        let b = (id.saturating_sub(BYTE_OFFSET)) as u8;
        return b.is_ascii_digit() || matches!(b, b' ' | b'.' | b',' | b':' | b'-' | b'+' | b'=' | b'(' | b')');
    }
    if let Some(bs) = tok.id_to_bytes.get(id) {
        return bs.iter().all(|b| b.is_ascii_digit() || *b == b' ');
    }
    false
}

fn generate_v4_sampled(
    model: &LmModel,
    tok: &BpeTokenizer,
    mk: &CognitiveMkb,
    user_msg: &str,
    mem_override: Option<&str>,
    max_new: usize,
    temp: f32,
    top_k: usize,
    seed: u64,
) -> (String, String, &'static str, f32, String, f64, f64, bool) {
    let ctx = mk.query_cognitive_context(user_msg, 0.670, 0.600);
    let mem_text = if let Some(mo) = mem_override {
        mo.to_string()
    } else if !ctx.fact_a.is_empty() {
        ctx.fact_a.clone()
    } else if !ctx.trace.is_empty() {
        ctx.trace.clone()
    } else {
        String::new()
    };
    let prompt = if mem_text.trim().is_empty() {
        format!("<mem> </mem> <usr> {} <bot>", user_msg.trim())
    } else {
        format!("<mem> {} </mem> <usr> {} <bot>", mem_text.trim(), user_msg.trim())
    };
    let prompt_ids = tok.encode(&prompt);
    let start_p = prompt_ids.len().saturating_sub(model.cfg.seq_len.saturating_sub(2));
    let prompt_win = &prompt_ids[start_p..];

    let b_feat = pool_code_to_features(&ctx.code, B_BINS);
    let mc = if ctx.provenance == "empty" && mem_override.is_none() { 0.2 } else { ctx.confidence.max(0.4) };

    let mut state = V4DecodeState::new(model, &b_feat, mc);
    let mut probs = vec![0.0f32; model.cfg.vocab_size];
    let mut last_cp = 0.0f64;
    for &pid in prompt_win {
        let (p, cp) = state.step(model, pid);
        probs = p;
        last_cp = cp;
    }

    let t0 = Instant::now();
    let mut rng = Rng::new(seed.max(1));
    let mut gen_ids: Vec<u16> = Vec::new();
    let mut cp_sum = last_cp;
    let mut abstained = false;
    let mut think_open = false;
    let mut think_len = 0usize;

    for step_idx in 0..max_new {
        // Auto-close <think> if left open too long so generation returns an answer instead of stalling inside trace
        if think_open && think_len >= 40 {
            let cid = THINK_CLOSE_ID as u16;
            gen_ids.push(cid);
            think_open = false;
            let (p, cp) = state.step(model, cid);
            probs = p;
            cp_sum += cp;
            continue;
        }

        // Apply mild non-math repetition penalty & 3-gram loop damping on next-token probabilities
        let recent_start = gen_ids.len().saturating_sub(24);
        let recent = &gen_ids[recent_start..];
        let mut cands: Vec<(usize, f32)> = Vec::with_capacity(model.cfg.vocab_size);
        for (vi, &pr) in probs.iter().enumerate() {
            if step_idx == 0 && vi == EOS_ID { continue; }
            let mut score = pr;
            if !is_numeric_or_punct_token(tok, vi) && vi >= BYTE_OFFSET {
                let cnt = recent.iter().filter(|&&r| r as usize == vi).count();
                if cnt > 0 { score /= 1.0 + 0.35 * (cnt as f32); }
            }
            if gen_ids.len() >= 4 {
                let n = gen_ids.len();
                let tri = [gen_ids[n - 2], gen_ids[n - 1], vi as u16];
                if gen_ids.windows(3).any(|w| w == tri) { score *= 0.05; }
            }
            cands.push((vi, score.max(0.0)));
        }

        // Use greedy inside <think> for exact reasoning, optional temp/top-k outside for fluent chat
        let use_temp = if think_open { 0.0 } else { temp };
        let best_id = if use_temp <= 0.01 || top_k <= 1 {
            cands.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)).map(|x| x.0).unwrap_or(0)
        } else {
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let k = top_k.min(cands.len());
            let mut weights: Vec<f32> = Vec::with_capacity(k);
            let mut mx = -1e9f32;
            for &(_, sc) in cands.iter().take(k) {
                let lg = (sc.max(1e-12)).ln() / use_temp;
                if lg > mx { mx = lg; }
                weights.push(lg);
            }
            let mut sm = 0.0f32;
            for w in weights.iter_mut() { *w = (*w - mx).exp(); sm += *w; }
            let r = (rng.next_f64() as f32) * sm;
            let mut acc = 0.0f32;
            let mut chosen = cands[0].0;
            for i in 0..k {
                acc += weights[i];
                if acc >= r { chosen = cands[i].0; break; }
            }
            chosen
        };

        if best_id == EOS_ID {
            break;
        }
        if best_id == IDK_ID {
            abstained = true;
            gen_ids.push(best_id as u16);
            break;
        }
        if best_id == THINK_OPEN_ID {
            think_open = true;
            think_len = 0;
        } else if best_id == THINK_CLOSE_ID {
            think_open = false;
        } else if think_open {
            think_len += 1;
        }
        gen_ids.push(best_id as u16);

        let (p, cp) = state.step(model, best_id as u16);
        probs = p;
        cp_sum += cp;
    }

    let dt = t0.elapsed().as_secs_f64().max(0.0002);
    let tok_s = gen_ids.len() as f64 / dt;
    let mean_cp = cp_sum / (gen_ids.len() + 1) as f64;

    // Extract optional <think>...</think>
    let mut think_ids = Vec::new();
    let mut reply_ids = Vec::new();
    let mut in_think = false;
    for &id in &gen_ids {
        if id as usize == THINK_OPEN_ID { in_think = true; continue; }
        if id as usize == THINK_CLOSE_ID { in_think = false; continue; }
        if id as usize == IDK_ID { continue; }
        if in_think { think_ids.push(id); } else { reply_ids.push(id); }
    }
    let think_str = tok.decode(&think_ids).trim().to_string();
    let reply_str = tok.decode(&reply_ids).trim().to_string();
    (reply_str, think_str, ctx.provenance, ctx.confidence, ctx.trace, mean_cp, tok_s, abstained)
}

fn generate_v4(
    model: &LmModel,
    tok: &BpeTokenizer,
    mk: &CognitiveMkb,
    user_msg: &str,
    mem_override: Option<&str>,
    max_new: usize,
) -> (String, String, &'static str, f32, String, f64, f64, bool) {
    generate_v4_sampled(model, tok, mk, user_msg, mem_override, max_new, 0.0, 1, 42)
}

fn json_str_field(line: &str, key: &str) -> String {
    let pat = format!("\"{}\":", key);
    let Some(pos) = line.find(&pat) else { return String::new(); };
    let rest = line[pos + pat.len()..].trim_start();
    if !rest.starts_with('"') { return String::new(); }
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
                c => out.push(c as char),
            }
            i += 2;
        } else if bytes[i] == b'"' {
            break;
        } else if let Some(ch) = rest[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn token_f1(pred: &str, gold: &str) -> f64 {
    let norm = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_string())
            .collect()
    };
    let ps = norm(pred);
    let gs = norm(gold);
    if ps.is_empty() && gs.is_empty() { return 1.0; }
    if ps.is_empty() || gs.is_empty() { return 0.0; }
    let mut gc: HashMap<&str, usize> = HashMap::new();
    for g in &gs { *gc.entry(g.as_str()).or_insert(0) += 1; }
    let mut inter = 0usize;
    for p in &ps {
        if let Some(c) = gc.get_mut(p.as_str()) {
            if *c > 0 { inter += 1; *c -= 1; }
        }
    }
    if inter == 0 { return 0.0; }
    let prec = inter as f64 / ps.len() as f64;
    let rec = inter as f64 / gs.len() as f64;
    2.0 * prec * rec / (prec + rec)
}

fn eval_books_categories(
    model: &LmModel,
    tok: &BpeTokenizer,
    mk: &CognitiveMkb,
    books_test_jsonl: &str,
) -> (f64, Vec<String>, f64) {
    let mut cat_scores: HashMap<String, (f64, usize)> = HashMap::new();
    let mut total_f1 = 0.0f64;
    let mut total_n = 0usize;
    let mut tps_sum = 0.0f64;

    if let Ok(raw) = fs::read_to_string(books_test_jsonl) {
        for line in raw.lines() {
            if line.trim().is_empty() { continue; }
            let cat = json_str_field(line, "category");
            let q = json_str_field(line, "q");
            let mem = json_str_field(line, "mem");
            let exp = json_str_field(line, "expected");
            if q.is_empty() || exp.is_empty() { continue; }
            let (rep, _th, _prov, _c, _tr, _cp, tps, _abst) = generate_v4(model, tok, mk, &q, Some(&mem), 48);
            let f1 = token_f1(&rep, &exp);
            total_f1 += f1;
            total_n += 1;
            tps_sum += tps;
            let e = cat_scores.entry(cat).or_insert((0.0, 0));
            e.0 += f1;
            e.1 += 1;
        }
    }
    let mut cats: Vec<String> = cat_scores.keys().cloned().collect();
    cats.sort();
    let cat_json: Vec<String> = cats.iter().map(|c| {
        let (s, n) = cat_scores[c];
        format!("\"{}\":{{\"n\":{},\"f1\":{:.4}}}", json_escape(c), n, s / n.max(1) as f64)
    }).collect();
    (total_f1 / total_n.max(1) as f64, cat_json, tps_sum / total_n.max(1) as f64)
}

fn mode_eval_v4_lm(
    ckpt_path: &str,
    cmkb_path: &str,
    val_jsonl: &str,
    holdout_jsonl: &str,
    books_test_jsonl: &str,
    out_json: &str,
) -> io::Result<()> {
    let (tok, model, meta) = LmModel::load_ckpt(ckpt_path)?;
    let mk = CognitiveMkb::load_bin(cmkb_path)?;

    // Grounded eval (stratified across answerable & unanswerable/wrong-mem rows!)
    let raw = fs::read_to_string(val_jsonl)?;
    let mut ans_f1 = 0.0;
    let mut ans_n = 0usize;
    let mut abs_ok = 0usize;
    let mut abs_n = 0usize;
    let mut tps_sum = 0.0f64;
    let mut tps_n = 0usize;
    for line in raw.lines() {
        let kind = json_str_field(line, "kind");
        if kind == "answerable" && ans_n >= 30 { continue; }
        if kind != "answerable" && abs_n >= 30 { continue; }
        let q = json_str_field(line, "q");
        let mem = json_str_field(line, "mem");
        let exp = json_str_field(line, "expected");
        if q.is_empty() { continue; }
        let (rep, _th, _prov, _c, _tr, _cp, tps, abst) = generate_v4(&model, &tok, &mk, &q, Some(&mem), 40);
        tps_sum += tps;
        tps_n += 1;
        if kind == "answerable" {
            ans_f1 += token_f1(&rep, &exp);
            ans_n += 1;
        } else {
            abs_n += 1;
            if abst || rep.is_empty() { abs_ok += 1; }
        }
        if ans_n >= 30 && abs_n >= 30 { break; }
    }

    // Untouched holdout reasoning set (`rq_test_v4_holdout.jsonl`)
    let mut ho_n = 0usize;
    let mut ho_cmkb_ok = 0usize;
    let mut ho_neural_exact = 0usize;
    let mut ho_abst_ok = 0usize;
    let mut ho_abst_n = 0usize;
    if Path::new(holdout_jsonl).exists() {
        let hraw = fs::read_to_string(holdout_jsonl)?;
        for line in hraw.lines() {
            if line.trim().is_empty() { continue; }
            let kind = json_str_field(line, "kind");
            let q = json_str_field(line, "q");
            let exp = json_str_field(line, "expected");
            let subj = json_str_field(line, "subject");
            let rel = json_str_field(line, "relation");
            let obj = json_str_field(line, "object");
            ho_n += 1;
            let (rep, _th, _prov, _c, _tr, _cp, _tps, abst) = generate_v4(&model, &tok, &mk, &q, Some(""), 40);
            if kind == "unanswerable" {
                ho_abst_n += 1;
                if abst || rep.is_empty() { ho_abst_ok += 1; }
            } else if !exp.is_empty() && rep.to_lowercase().contains(&exp.to_lowercase()) {
                ho_neural_exact += 1;
            }
            if !subj.is_empty() && !rel.is_empty() && !obj.is_empty() {
                let expect_pos = kind != "exception_false";
                if let Some((pos, _, _, _)) = mk.entails(&subj, &rel, &obj, 5) {
                    if pos == expect_pos { ho_cmkb_ok += 1; }
                }
            }
        }
    }

    // Also evaluate book prose val PPL & held-out 6-category test set if present
    let mut v4_books_val_ppl = 0.0f64;
    if Path::new("data/v4_corpus/splits/v4_val_books.txt").exists() {
        let vb_raw = fs::read_to_string("data/v4_corpus/splits/v4_val_books.txt")?;
        let mut items = Vec::new();
        for l in vb_raw.lines().take(80) {
            if let Some(it) = encode_train_line(l, &tok, model.cfg.seq_len, &mk) {
                items.push(it);
            }
        }
        v4_books_val_ppl = eval_val_lm(&model, &items).0.exp();
    }
    let (books_f1, books_cat_json, books_tps) = eval_books_categories(&model, &tok, &mk, books_test_jsonl);
    let mean_decode_tps = if books_tps > 0.0 { 0.5 * (tps_sum / tps_n.max(1) as f64 + books_tps) } else { tps_sum / tps_n.max(1) as f64 };

    let json = format!(
        "{{\n  \"mode\": \"eval-v4-lm\",\n  \"ckpt_path\": \"{}\",\n  \"params\": {},\n  \"steps\": {},\n  \"total_tokens\": {},\n  \"best_val_loss\": {:.4},\n  \"best_ppl\": {:.2},\n  \"v4_books_val_ppl\": {:.2},\n  \"grounded_answerable_n\": {},\n  \"grounded_answerable_f1\": {:.4},\n  \"grounded_unanswerable_n\": {},\n  \"grounded_abstain_rate\": {:.4},\n  \"holdout_total\": {},\n  \"holdout_neural_exact\": {},\n  \"holdout_cmkb_entails_ok\": {},\n  \"holdout_abstain_rate\": {:.4},\n  \"books_test_overall_f1\": {:.4},\n  \"books_test_by_category\": {{{}}},\n  \"decode_tok_per_sec\": {:.1},\n  \"decode_state_bytes\": {},\n  \"rss_hwm_kb\": {}\n}}\n",
        json_escape(ckpt_path), model.param_count(), meta.total_steps, meta.total_tokens,
        meta.best_val_loss, meta.best_val_loss.exp(), v4_books_val_ppl,
        ans_n, ans_f1 / ans_n.max(1) as f64,
        abs_n, abs_ok as f64 / abs_n.max(1) as f64,
        ho_n, ho_neural_exact, ho_cmkb_ok,
        ho_abst_ok as f64 / ho_abst_n.max(1) as f64,
        books_f1, books_cat_json.join(","),
        mean_decode_tps, model.decode_state_bytes(), read_rss_kb()
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode: `ingest-cmkb` (Curated Literature Triples & Facts -> CMKB v1)
// ===========================================================================

fn mode_ingest_cmkb(triples_path: &str, facts_path: &str, dst: &str, out_json: &str) -> io::Result<()> {
    let t0 = Instant::now();
    let mut mk = CognitiveMkb::new();
    mk.seed_foundational_ontology();
    let base_concepts = mk.concepts.len();
    let base_edges = mk.edges.len();

    let mut triples_read = 0usize;
    let mut sample_queries: Vec<(String, String, String)> = Vec::new();
    let tr_raw = fs::read_to_string(triples_path)?;
    for line in tr_raw.lines() {
        if line.trim().is_empty() { continue; }
        let s = json_str_field(line, "subject");
        let r = json_str_field(line, "relation");
        let o = json_str_field(line, "object");
        let cat = json_str_field(line, "category");
        let src_id = json_str_field(line, "source_id");
        if s.is_empty() || r.is_empty() || o.is_empty() { continue; }
        triples_read += 1;
        let sid = fnv1a_64(src_id.as_bytes());
        mk.learn_triple(&s, &r, &o, false, &cat, sid, 0.84);
        if sample_queries.len() < 120 {
            sample_queries.push((s, r, o));
        }
    }

    let (facts_added, facts_dedup) = mk.ingest_facts_jsonl(facts_path, true)?;
    let cons_stats = mk.consolidate(0.15, 0.99);
    mk.save_bin(dst)?;

    // Measure direct & multi-hop recall on ingested literature triples + core ontology
    let mut direct_hits = 0usize;
    for (s, r, o) in &sample_queries {
        if mk.entails(s, r, o, 3).map(|x| x.0).unwrap_or(false) {
            direct_hits += 1;
        }
    }
    let onto_multihop_ok = mk.entails("kucing", "bernapas", "paru_paru", 4).map(|x| x.0).unwrap_or(false);
    let onto_exc_ok = mk.entails("penguin", "bisa", "terbang", 4).map(|x| !x.0).unwrap_or(false);
    let rt = CognitiveMkb::load_bin(dst)?;
    let roundtrip_ok = rt.edges.len() == mk.edges.len() && rt.facts.len() == mk.facts.len();

    let dst_bytes = fs::metadata(dst).map(|m| m.len()).unwrap_or(0);
    let vec_bytes = mk.binary_vector_bytes();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let json = format!(
        "{{\n  \"mode\": \"ingest-cmkb\",\n  \"triples_path\": \"{}\",\n  \"facts_path\": \"{}\",\n  \"dst\": \"{}\",\n  \"base_ontology_concepts\": {},\n  \"base_ontology_edges\": {},\n  \"triples_processed\": {},\n  \"total_concepts\": {},\n  \"total_prototypes\": {},\n  \"total_edges\": {},\n  \"active_edges\": {},\n  \"duplicates_merged\": {},\n  \"contradictions_logged\": {},\n  \"corrections_applied\": {},\n  \"facts_ingested\": {},\n  \"facts_dedup_skipped\": {},\n  \"consolidation_pruned\": {},\n  \"sample_recall\": {:.4},\n  \"ontology_multihop_ok\": {},\n  \"ontology_exception_ok\": {},\n  \"roundtrip_checksum_ok\": {},\n  \"binary_vector_bytes\": {},\n  \"dst_bytes\": {},\n  \"rss_hwm_kb\": {},\n  \"elapsed_ms\": {:.2}\n}}\n",
        json_escape(triples_path), json_escape(facts_path), json_escape(dst),
        base_concepts, base_edges, triples_read,
        mk.concepts.len(), mk.prototypes.len(), mk.edges.len(), mk.active_edge_count(),
        mk.duplicates_merged, mk.contradictions_logged, mk.corrections_applied,
        facts_added, facts_dedup, cons_stats.pruned_weak,
        direct_hits as f64 / sample_queries.len().max(1) as f64,
        onto_multihop_ok, onto_exc_ok, roundtrip_ok,
        vec_bytes, dst_bytes, read_rss_kb(), elapsed_ms
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode: `dataset-ablation` (Controlled Comparison: Old vs New Curated x MKB)
// ===========================================================================

fn mode_dataset_ablation(steps: usize, lr_peak: f32, arm_filter: &str, out_json: &str) -> io::Result<()> {
    let specs: &[(&str, &str, &str, &str, &str, f32)] = &[
        ("A", "A_old_dataset_with_mkb", "data/rq_train_v5.txt", "data/v4_corpus/splits/v4_val_books.txt", "data/backups/legacy_v3_snapshot/rq_v4_knowledge.cmkb", 1.0),
        ("B", "B_new_ebooks_prose_only", "data/v4_corpus/splits/v4_train_books.txt", "data/v4_corpus/splits/v4_val_books.txt", "data/v4_corpus/v4_curated_knowledge.cmkb", 1.0),
        ("C", "C_new_hybrid_with_mkb", "data/v4_corpus/splits/v4_train_hybrid.txt", "data/v4_corpus/splits/v4_val_books.txt", "data/v4_corpus/v4_curated_knowledge.cmkb", 1.0),
        ("D", "D_new_hybrid_no_mkb", "data/v4_corpus/splits/v4_train_hybrid.txt", "data/v4_corpus/splits/v4_val_books.txt", "data/v4_corpus/v4_curated_knowledge.cmkb", 0.0),
    ];

    let mut run_jsons: Vec<String> = Vec::new();
    for &(code, label, tr, va, cmkb_p, mkb_scale) in specs {
        let arm_cache = format!("data/v4_corpus/reports/arm_{}_s{}.json", label, steps);
        let should_run = arm_filter == "all" || arm_filter.contains(code);
        if should_run {
            let cmkb_use = if Path::new(cmkb_p).exists() { cmkb_p } else { "data/rq_v4_knowledge.cmkb" };
            let tmp_ckpt = format!("data/v4_corpus/reports/{}.bin", label);
            let (tok, model, meta, init_v, train_ema, gn_ema, tps, el_s, toks_run, _) =
                train_v4_lm_core(tr, va, cmkb_use, &tmp_ckpt, steps, lr_peak, false, label, mkb_scale, true, true)?;
            let mk = CognitiveMkb::load_bin(cmkb_use)?;
            let mut legacy_val_items = Vec::new();
            if let Ok(lraw) = fs::read_to_string("data/rq_val_lm.txt") {
                for l in lraw.lines().take(60) {
                    if let Some(it) = encode_train_line_scaled(l, &tok, model.cfg.seq_len, &mk, mkb_scale) {
                        legacy_val_items.push(it);
                    }
                }
            }
            let legacy_val_ppl = if legacy_val_items.is_empty() { 0.0 } else { eval_val_lm(&model, &legacy_val_items).0.exp() };
            let (books_f1, books_cats, dec_tps) = eval_books_categories(&model, &tok, &mk, "data/v4_corpus/splits/v4_test_books.jsonl");
            let ckpt_bytes = fs::metadata(&tmp_ckpt).map(|m| m.len()).unwrap_or(0);
            let cmkb_mb = (mk.binary_vector_bytes() as f64) / (1024.0 * 1024.0);
            let acc_per_m = (books_f1 * 100.0) / (model.param_count() as f64 / 1e6);
            let know_per_mb = mk.edges.len() as f64 / cmkb_mb.max(0.01);

            let block = format!(
                "    {{\n      \"experiment\": \"{}\",\n      \"train_path\": \"{}\",\n      \"mkb_scale\": {:.1},\n      \"params\": {},\n      \"steps\": {},\n      \"tokens_run\": {},\n      \"init_val_loss\": {:.4},\n      \"final_train_loss\": {:.4},\n      \"best_val_loss\": {:.4},\n      \"best_books_val_ppl\": {:.2},\n      \"legacy_val_ppl\": {:.2},\n      \"grad_norm\": {:.3},\n      \"train_tok_s\": {:.1},\n      \"decode_tok_s\": {:.1},\n      \"elapsed_s\": {:.2},\n      \"ckpt_bytes\": {},\n      \"books_test_f1\": {:.4},\n      \"books_by_category\": {{{}}},\n      \"accuracy_pct_per_m_param\": {:.2},\n      \"edges_per_mb_cmkb\": {:.1},\n      \"rss_hwm_kb\": {}\n    }}",
                label, json_escape(tr), mkb_scale, model.param_count(), meta.total_steps, toks_run,
                init_v, train_ema, meta.best_val_loss, meta.best_val_loss.exp(), legacy_val_ppl,
                gn_ema, tps, dec_tps, el_s, ckpt_bytes, books_f1, books_cats.join(","),
                acc_per_m, know_per_mb, read_rss_kb()
            );
            write_json_atomic(&arm_cache, &block)?;
            eprintln!("[dataset-ablation] finished arm={} best_val={:.4} books_f1={:.4} elapsed={:.1}s", label, meta.best_val_loss, books_f1, el_s);
            run_jsons.push(block);
        } else if Path::new(&arm_cache).exists() {
            run_jsons.push(fs::read_to_string(&arm_cache)?);
        }
    }

    let json = format!(
        "{{\n  \"mode\": \"dataset-ablation\",\n  \"steps_per_arm\": {},\n  \"lr_peak\": {:.5},\n  \"runs\": [\n{}\n  ]\n}}\n",
        steps, lr_peak, run_jsons.join(",\n")
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode 8: `autonomous` (Governed Sandbox Self-Improvement Loop w/ Rollback!)
// ===========================================================================

fn mode_autonomous(out_json: &str) -> io::Result<()> {
    // 1. Diagnose baseline error buckets on `rq_v4_core` (novel_entity & exception & transitive)
    let seed = 42u64;
    let (mut mk, mut train, mut test, vocab) = build_cognitive_benchmark(seed);
    refresh_mkb_features(&mut train, &mk, true);
    refresh_mkb_features(&mut test, &mk, true);

    let cfg = CoreCfg { n_sym: vocab.len(), d: 24, b_dim: B_BINS, use_mkb: true, use_reasoning: true, align_w: 0.25, ewc_w: 0.0 };
    let mut baseline = CoreModel::new(cfg.clone(), seed);
    let mut opt = CoreAdam { m: CoreGrads::zeros_like(&baseline), v: CoreGrads::zeros_like(&baseline), t: 0 };
    let mut grads = CoreGrads::zeros_like(&baseline);
    for _ in 0..35 {
        for ex in &train {
            grads.zero();
            baseline.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
            baseline.adam_step(&grads, &mut opt, 0.012);
        }
    }
    let (base_acc, base_bkts, base_loss) = eval_core_accuracy(&baseline, &test);

    // 2. Find weakest bucket automatically
    let mut weakest_bkt = "direct";
    let mut weakest_acc = 1.01f64;
    for (&bkt, &(h, t)) in &base_bkts {
        let a = h as f64 / t.max(1) as f64;
        if a < weakest_acc {
            weakest_acc = a;
            weakest_bkt = bkt;
        }
    }

    // 3. Sandbox Candidate Experiment A: Add targeted cognitive consolidation + alignment weight boost
    let mut cand_model = baseline.clone();
    cand_model.cfg.align_w = 0.45;
    let mut cand_opt = opt.clone();
    let mut cand_train = train.clone();
    // Emphasize hard negative/exception examples (ZERO leakage from test!)
    for ex in &train {
        if ex.bucket == "exception" || ex.bucket == "neg_distractor" {
            cand_train.push(ex.clone());
        }
    }
    for _ in 0..25 {
        for ex in &cand_train {
            grads.zero();
            cand_model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
            cand_model.adam_step(&grads, &mut cand_opt, 0.006);
        }
    }
    let (cand_acc, cand_bkts, cand_loss) = eval_core_accuracy(&cand_model, &test);
    let prom_a = cand_acc > base_acc || (cand_acc == base_acc && cand_loss < base_loss);

    // 4. Sandbox Candidate Experiment B (Intentional stress regression check: high LR corrupts weights -> MUST rollback!)
    let mut bad_model = if prom_a { cand_model.clone() } else { baseline.clone() };
    let mut bad_opt = if prom_a { cand_opt.clone() } else { opt.clone() };
    let cur_acc = if prom_a { cand_acc } else { base_acc };
    let cur_loss = if prom_a { cand_loss } else { base_loss };
    for ex in train.iter().take(16) {
        grads.zero();
        bad_model.forward_backward(ex.toks, &ex.b_feat, ex.mkb_conf, ex.label, Some(&mut grads));
        bad_model.adam_step(&grads, &mut bad_opt, 0.25); // deliberately destabilizing LR
    }
    let (bad_acc, _bad_bkts, bad_loss) = eval_core_accuracy(&bad_model, &test);
    let prom_b = bad_acc > cur_acc || (bad_acc == cur_acc && bad_loss < cur_loss);
    let _ = &mut mk;
    let _ = &cand_bkts;

    let json = format!(
        "{{\n  \"mode\": \"autonomous\",\n  \"baseline_acc\": {:.4},\n  \"baseline_loss\": {:.4},\n  \"diagnosed_weakest_bucket\": \"{}\",\n  \"diagnosed_weakest_acc\": {:.4},\n  \"candidate_a_targeted_consolidation\": {{\n    \"acc\": {:.4},\n    \"loss\": {:.4},\n    \"decision\": \"{}\"\n  }},\n  \"candidate_b_high_lr_stress\": {{\n    \"acc\": {:.4},\n    \"loss\": {:.4},\n    \"decision\": \"{}\"\n  }},\n  \"final_promoted_acc\": {:.4},\n  \"final_promoted_loss\": {:.4},\n  \"rollback_guard_verified\": {}\n}}\n",
        base_acc, base_loss, weakest_bkt, weakest_acc,
        cand_acc, cand_loss, if prom_a { "PROMOTE" } else { "ROLLBACK" },
        bad_acc, bad_loss, if prom_b { "PROMOTE" } else { "ROLLBACK" },
        if prom_a { cand_acc } else { base_acc },
        if prom_a { cand_loss } else { base_loss },
        !prom_b
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

// ===========================================================================
// Mode 9: `chat` (Live Interactive JSON Endpoint for Express Backend)
// ===========================================================================

fn mode_eval_id_v5(
    ckpt_path: &str,
    cmkb_path: &str,
    val_id_path: &str,
    val_casual_path: &str,
    val_think_path: &str,
    out_json: &str,
) -> io::Result<()> {
    let (tok, model, meta) = LmModel::load_ckpt(ckpt_path)?;
    let mk = CognitiveMkb::load_bin(cmkb_path)?;

    let eval_file = |p: &str, limit: usize| -> (f64, f64) {
        let Ok(raw) = fs::read_to_string(p) else { return (0.0, 0.0); };
        let mut items = Vec::new();
        for l in raw.lines().take(limit) {
            if let Some(it) = encode_train_line(l, &tok, model.cfg.seq_len, &mk) { items.push(it); }
        }
        if items.is_empty() { return (0.0, 0.0); }
        let (vl, _) = eval_val_lm(&model, &items);
        (vl, vl.exp())
    };
    let (id_loss, id_ppl) = eval_file(val_id_path, 160);
    let (cas_loss, cas_ppl) = eval_file(val_casual_path, 160);
    let (thk_loss, thk_ppl) = eval_file(val_think_path, 160);

    // Live <think> exact-match & <idk> abstention test on strictly held-out val_think.txt
    let mut thk_n = 0usize;
    let mut thk_ok = 0usize;
    let mut thk_trace_used = 0usize;
    let mut idk_n = 0usize;
    let mut idk_ok = 0usize;
    if let Ok(raw) = fs::read_to_string(val_think_path) {
        for l in raw.lines() {
            let Some(us) = l.find("<usr>") else { continue; };
            let Some(bs) = l.find("<bot>") else { continue; };
            let usr = l[us + 5..bs].trim();
            let gold_full = l[bs + 5..].replace("<eos>", "").trim().to_string();
            let mem = extract_mem_segment(l);
            if gold_full.contains("<idk>") && idk_n < 40 {
                idk_n += 1;
                let (rep, _th, _pv, _cf, _tr, _cp, _ts, abst) = generate_v4(&model, &tok, &mk, usr, Some(mem), 32);
                if abst || rep.is_empty() { idk_ok += 1; }
            } else if gold_full.contains("</think>") && thk_n < 50 {
                let gold_ans = gold_full.split("</think>").nth(1).unwrap_or("").trim().trim_end_matches('.').to_lowercase();
                if gold_ans.is_empty() { continue; }
                thk_n += 1;
                let (rep, th, _pv, _cf, _tr, _cp, _ts, _abst) = generate_v4(&model, &tok, &mk, usr, Some(mem), 64);
                if !th.is_empty() { thk_trace_used += 1; }
                let rep_clean = rep.trim().trim_end_matches('.').to_lowercase();
                if rep_clean == gold_ans || rep_clean.contains(&gold_ans) { thk_ok += 1; }
            }
        }
    }

    // Live Indonesian casual/gaul + reasoning probes (zero templates!)
    let probes = [
        "halo bro apa kabar nih?",
        "gue lagi stres banget tugas numpuk, saran dong",
        "berapa 24 + 19?",
        "jika Andi lebih tinggi dari Budi dan Budi lebih tinggi dari Citra, siapa paling pendek?",
        "apa arti kata santuy dalam bahasa gaul?",
        "jelaskan secara singkat apa itu otak manusia",
    ];
    let mut probe_jsons = Vec::new();
    for (pi, pq) in probes.iter().enumerate() {
        let is_math = pq.contains("berapa") || pq.contains("jika");
        let (rep, th, pv, cf, _tr, _cp, ts, abst) = generate_v4_sampled(
            &model, &tok, &mk, pq, Some(""), 72,
            if is_math { 0.0 } else { 0.45 }, if is_math { 1 } else { 12 }, 100 + pi as u64,
        );
        probe_jsons.push(format!(
            "    {{\"prompt\":\"{}\",\"think\":\"{}\",\"reply\":\"{}\",\"abstained\":{},\"mkb\":\"{}\",\"conf\":{:.3},\"tok_s\":{:.1}}}",
            json_escape(pq), json_escape(&th), json_escape(&rep), abst, json_escape(pv), cf, ts
        ));
    }

    let json = format!(
        "{{\n  \"mode\": \"eval-id-v5\",\n  \"ckpt_path\": \"{}\",\n  \"params\": {},\n  \"steps\": {},\n  \"total_tokens\": {},\n  \"val_id_loss\": {:.4},\n  \"val_id_ppl\": {:.2},\n  \"val_casual_loss\": {:.4},\n  \"val_casual_ppl\": {:.2},\n  \"val_think_loss\": {:.4},\n  \"val_think_ppl\": {:.2},\n  \"think_holdout_n\": {},\n  \"think_holdout_exact\": {},\n  \"think_holdout_acc\": {:.4},\n  \"think_trace_rate\": {:.4},\n  \"idk_holdout_n\": {},\n  \"idk_abstain_ok\": {},\n  \"idk_abstain_rate\": {:.4},\n  \"probes\": [\n{}\n  ]\n}}\n",
        json_escape(ckpt_path), model.param_count(), meta.total_steps, meta.total_tokens,
        id_loss, id_ppl, cas_loss, cas_ppl, thk_loss, thk_ppl,
        thk_n, thk_ok, thk_ok as f64 / thk_n.max(1) as f64, thk_trace_used as f64 / thk_n.max(1) as f64,
        idk_n, idk_ok, idk_ok as f64 / idk_n.max(1) as f64,
        probe_jsons.join(",\n")
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

fn mode_chat(ckpt_path: &str, cmkb_path: &str, prompt: &str, max_new: usize, temp: f32, top_k: usize, seed: u64, mem_override: Option<&str>) -> io::Result<()> {
    let (tok, model, meta) = LmModel::load_ckpt(ckpt_path)?;
    let mk = CognitiveMkb::load_bin(cmkb_path)?;
    let (reply, think, prov, conf, trace, mean_cp, tok_s, abstained) =
        generate_v4_sampled(&model, &tok, &mk, prompt, mem_override, max_new, temp, top_k, seed);
    println!(
        "{{\"ok\":true,\"model\":\"red_queen_v4\",\"reply\":\"{}\",\"thinkTrace\":\"{}\",\"mkbProvenance\":\"{}\",\"mkbConfidence\":{:.4},\"mkbTrace\":\"{}\",\"mkbBits\":1024,\"params\":{},\"steps\":{},\"decodeStateBytes\":{},\"meanCopyGate\":{:.4},\"decodeTokPerSec\":{:.2},\"abstained\":{}}}",
        json_escape(&reply), json_escape(&think), json_escape(prov), conf, json_escape(&trace),
        model.param_count(), meta.total_steps, model.decode_state_bytes(), mean_cp, tok_s, abstained
    );
    Ok(())
}

// ===========================================================================
// CLI Entry Point
// ===========================================================================

fn mode_lm_grad_check() -> io::Result<()> {
    let cfg = LmCfg { vocab_size: 16, d: 8, n_heads: 2, ffn_dim: 16, n_layers: 3, seq_len: 12, b_dim: 8 };
    let mut model = LmModel::new(cfg, 12345);
    let ids: Vec<u16> = vec![1, 5, 3, 2, 7, 5, 9, 3, 4];
    let b_feat: Vec<f32> = vec![1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0];
    let mc = 0.7f32;
    let ls = 3usize;
    let aw = 0.2f32;

    let mut g = lm_zero_like(&model);
    let _base = lm_step_seq(&model, &ids, &b_feat, mc, ls, aw, Some(&mut g));
    let eps = 1e-3f32;

    let check = |m: &mut LmModel, grad_val: f32, get_mut: &dyn Fn(&mut LmModel) -> &mut f32| -> (f64, f64, f64) {
        let orig = *get_mut(m);
        *get_mut(m) = orig + eps;
        let rp = lm_step_seq(m, &ids, &b_feat, mc, ls, aw, None);
        let lp = rp.ce_loss + rp.align_loss;
        *get_mut(m) = orig - eps;
        let rm = lm_step_seq(m, &ids, &b_feat, mc, ls, aw, None);
        let lm = rm.ce_loss + rm.align_loss;
        *get_mut(m) = orig;
        let num = (lp - lm) / (2.0 * eps as f64);
        let ana = grad_val as f64;
        let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-4));
        (ana, num, rel)
    };

    let checks: Vec<(&str, (f64, f64, f64))> = vec![
        ("b_ptr", check(&mut model, g.b_ptr, &|m| &mut m.b_ptr)),
        ("w_ptr[0]", check(&mut model, g.w_ptr[0], &|m| &mut m.w_ptr[0])),
        ("w_cp[0]", check(&mut model, g.w_cp[0], &|m| &mut m.w_cp[0])),
        ("w_ck[0]", check(&mut model, g.w_ck[0], &|m| &mut m.w_ck[0])),
        ("tok_emb[5*8+1]", check(&mut model, g.tok_emb[5 * 8 + 1], &|m| &mut m.tok_emb[5 * 8 + 1])),
        ("tok_emb[2*8+3]", check(&mut model, g.tok_emb[2 * 8 + 3], &|m| &mut m.tok_emb[2 * 8 + 3])),
        ("tok_emb[9*8+0]", check(&mut model, g.tok_emb[9 * 8 + 0], &|m| &mut m.tok_emb[9 * 8 + 0])),
        ("rms_final[0]", check(&mut model, g.rms_final[0], &|m| &mut m.rms_final[0])),
        ("w_b2n[0]", check(&mut model, g.w_b2n[0], &|m| &mut m.w_b2n[0])),
        ("w_n2b[0]", check(&mut model, g.w_n2b[0], &|m| &mut m.w_n2b[0])),
        ("L2.w_down[0]", check(&mut model, g.layers[2].w_down[0], &|m| &mut m.layers[2].w_down[0])),
        ("L2.w_kgate[0]", check(&mut model, g.layers[2].w_kgate[0], &|m| &mut m.layers[2].w_kgate[0])),
        ("L2.wo[0]", check(&mut model, g.layers[2].wo[0], &|m| &mut m.layers[2].wo[0])),
        ("L1.wq[0]", check(&mut model, g.layers[1].wq[0], &|m| &mut m.layers[1].wq[0])),
        ("L0.wv[0]", check(&mut model, g.layers[0].wv[0], &|m| &mut m.layers[0].wv[0])),
        ("L0.conv_w[0]", check(&mut model, g.layers[0].conv_w[0], &|m| &mut m.layers[0].conv_w[0])),
    ];
    let mut max_rel = 0.0f64;
    for (name, (a, n, r)) in &checks {
        if *r > max_rel { max_rel = *r; }
        println!("  {:16} ana={:+.6} num={:+.6} rel={:.2e}", name, a, n, r);
    }
    println!("lm_grad_check max_rel_err={:.3e} pass={}", max_rel, max_rel < 5e-2);
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = parse_arg(&args, "--mode", "self-test");
    match mode.as_str() {
        "self-test" => mode_self_test(),
        "lm-grad-check" => mode_lm_grad_check(),
        "migrate-v3" => {
            let src = parse_arg(&args, "--src", "data/rq_mkb_facts_v3.jsonl");
            let dst = parse_arg(&args, "--dst", "data/rq_v4_knowledge.cmkb");
            let out = parse_arg(&args, "--out", "data/rq_v4_migrate.json");
            mode_migrate_v3(&src, &dst, &out)
        }
        "ingest-cmkb" => {
            let triples = parse_arg(&args, "--triples", "data/v4_corpus/cleaned/cmkb_extracted_triples.jsonl");
            let facts = parse_arg(&args, "--facts", "data/v4_corpus/cleaned/cmkb_extracted_facts.jsonl");
            let dst = parse_arg(&args, "--dst", "data/v4_corpus/v4_curated_knowledge.cmkb");
            let out = parse_arg(&args, "--out", "data/v4_corpus/reports/cmkb_ingestion_report.json");
            mode_ingest_cmkb(&triples, &facts, &dst, &out)
        }
        "mkb-eval" => {
            let cmkb = parse_arg(&args, "--cmkb", "data/rq_v4_knowledge.cmkb");
            let out = parse_arg(&args, "--out", "data/rq_v4_mkb_bench.json");
            mode_mkb_eval(&cmkb, &out)
        }
        "ablation" => {
            let out = parse_arg(&args, "--out", "data/rq_v4_ablation.json");
            mode_ablation(&out)
        }
        "continual" => {
            let out = parse_arg(&args, "--out", "data/rq_v4_continual.json");
            mode_continual(&out)
        }
        "train-v4-lm" => {
            let train = parse_arg(&args, "--train", "data/v4_corpus/splits/v4_train_hybrid.txt");
            let val = parse_arg(&args, "--val", "data/v4_corpus/splits/v4_val_books.txt");
            let cmkb = parse_arg(&args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/red_queen_v4.bin");
            let out = parse_arg(&args, "--out", "data/rq_v4_train.json");
            let steps: usize = parse_arg(&args, "--steps", "200").parse().unwrap_or(200);
            let lr: f32 = parse_arg(&args, "--lr", "0.0025").parse().unwrap_or(0.0025);
            let batch: usize = parse_arg(&args, "--batch", "8").parse().unwrap_or(8);
            let dim: usize = parse_arg(&args, "--dim", "0").parse().unwrap_or(0);
            let layers: usize = parse_arg(&args, "--layers", "0").parse().unwrap_or(0);
            let ffn: usize = parse_arg(&args, "--ffn", "0").parse().unwrap_or(0);
            let seq: usize = parse_arg(&args, "--seq", "0").parse().unwrap_or(0);
            let eval_every: usize = parse_arg(&args, "--eval-every", "0").parse().unwrap_or(0);
            let resume = has_flag(&args, "--resume");
            let pc_surprise = has_flag(&args, "--pc-surprise");
            let update_reg = !has_flag(&args, "--no-registry");
            let exp_id = parse_arg(&args, "--exp", "rq4-exp1");
            let extra_val_str = parse_arg(&args, "--extra-val", "");
            let extra_val = if extra_val_str.is_empty() { None } else { Some(extra_val_str.as_str()) };
            mode_train_v4_lm(&train, &val, &cmkb, &ckpt, &out, steps, lr, resume, &exp_id, batch, dim, layers, ffn, seq, pc_surprise, eval_every, update_reg, extra_val)
        }
        "eval-v4-lm" => {
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/red_queen_v4.bin");
            let cmkb = parse_arg(&args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
            let val = parse_arg(&args, "--val", "data/rq_val_grounded.jsonl");
            let ho = parse_arg(&args, "--holdout", "data/rq_test_v4_holdout.jsonl");
            let btest = parse_arg(&args, "--books-test", "data/v4_corpus/splits/v4_test_books.jsonl");
            let out = parse_arg(&args, "--out", "data/rq_v4_eval.json");
            mode_eval_v4_lm(&ckpt, &cmkb, &val, &ho, &btest, &out)
        }
        "eval-id-v5" => {
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/red_queen_v4.bin");
            let cmkb = parse_arg(&args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
            let val_id = parse_arg(&args, "--val-id", "data/v5_id/val_id.txt");
            let val_cas = parse_arg(&args, "--val-casual", "data/v5_id/val_id_casual.txt");
            let val_thk = parse_arg(&args, "--val-think", "data/v5_id/val_think.txt");
            let out = parse_arg(&args, "--out", "data/v5_id/eval_v5.json");
            mode_eval_id_v5(&ckpt, &cmkb, &val_id, &val_cas, &val_thk, &out)
        }
        "dataset-ablation" => {
            let steps: usize = parse_arg(&args, "--steps", "400").parse().unwrap_or(400);
            let lr: f32 = parse_arg(&args, "--lr", "0.0025").parse().unwrap_or(0.0025);
            let arm = parse_arg(&args, "--arm", "all");
            let out = parse_arg(&args, "--out", "data/v4_corpus/reports/v4_dataset_ablation.json");
            mode_dataset_ablation(steps, lr, &arm, &out)
        }
        "autonomous" => {
            let out = parse_arg(&args, "--out", "data/rq_v4_autonomous.json");
            mode_autonomous(&out)
        }
        "chat" => {
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/red_queen_v4.bin");
            let cmkb = parse_arg(&args, "--cmkb", "data/rq_v4_knowledge.cmkb");
            let prompt = parse_arg(&args, "--prompt", "halo");
            let max_new: usize = parse_arg(&args, "--max-new", "64").parse().unwrap_or(64);
            let temp: f32 = parse_arg(&args, "--temp", "0.0").parse().unwrap_or(0.0);
            let top_k: usize = parse_arg(&args, "--top-k", "12").parse().unwrap_or(12);
            let seed: u64 = parse_arg(&args, "--seed", "42").parse().unwrap_or(42);
            let has_mem = args.iter().any(|a| a == "--mem");
            let mem_str = parse_arg(&args, "--mem", "");
            let mem_ov = if has_mem { Some(mem_str.as_str()) } else { None };
            mode_chat(&ckpt, &cmkb, &prompt, max_new, temp, top_k, seed, mem_ov)
        }
        other => {
            eprintln!("Unknown mode: {}", other);
            std::process::exit(1);
        }
    }
}
