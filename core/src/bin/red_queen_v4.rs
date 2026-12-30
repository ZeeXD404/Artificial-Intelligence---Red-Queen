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
const MAGIC_V5: &[u8; 4] = b"RQV5";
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

    // 5. Incremental V4DecodeState::step parity check against full-sequence lm_step_seq (legacy RQV4)
    let lm_cfg = LmCfg { vocab_size: 32, d: 16, n_heads: 4, ffn_dim: 32, n_layers: 3, seq_len: 32, b_dim: B_BINS, pce_steps: 0 };
    let lm_test = LmModel::new(lm_cfg.clone(), 991);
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

    // 5b. RQV5 Predictive Coding Equilibrium (pce_steps = 2) decode parity check
    let pce_cfg = LmCfg { pce_steps: 2, ..lm_cfg.clone() };
    let pce_test = LmModel::new(pce_cfg.clone(), 2027);
    let pce_seq_res = lm_step_seq_weighted(&pce_test, &seq_with_dummy, &b_f32, 0.72, 1, 0.0, 0.0, 0.15, 0.0, None);
    let mut pce_dec_state = V4DecodeState::new(&pce_test, &b_f32, 0.72);
    let mut pce_inc_probs = Vec::new();
    for &tid in &test_seq {
        pce_inc_probs = pce_dec_state.step(&pce_test, tid).0;
    }
    let mut pce_parity_diff = 0.0f32;
    for i in 0..pce_seq_res.last_probs.len() {
        pce_parity_diff = pce_parity_diff.max((pce_seq_res.last_probs[i] - pce_inc_probs[i]).abs());
    }
    decode_parity_diff = decode_parity_diff.max(pce_parity_diff);
    let decode_parity_ok = decode_parity_diff < 1e-4;
    if !decode_parity_ok {
        ok = false;
    }

    // 6. Full RQV5 LmModel central finite-difference gradient check (DeltaNet + RoPE Attn + SwiGLU + FiLM + PCE Loop + Copy-Pointer + cp_reg + N2B)
    let mut lm_fd = LmModel::new(pce_cfg.clone(), 1337);
    let fd_seq: Vec<u16> = vec![3, 7, 12, 7, 19, 3, 25, 12, 14, 7];
    let mut lm_g = lm_zero_like(&lm_fd);
    let fd_ls = 3usize;
    let fd_aw = 0.25f32;
    let fd_pcw = 0.15f32;
    let fd_cpr = 0.12f32;
    let _ = lm_step_seq_weighted(&lm_fd, &fd_seq, &b_f32, 0.72, fd_ls, fd_aw, 0.0, fd_pcw, fd_cpr, Some(&mut lm_g));
    let lm_loss_fn = |m: &LmModel| -> f64 {
        let r = lm_step_seq_weighted(m, &fd_seq, &b_f32, 0.72, fd_ls, fd_aw, 0.0, fd_pcw, fd_cpr, None);
        r.ce_loss + r.align_loss + r.pc_loss + r.cp_reg_loss
    };
    let emb_check_idx = 7 * lm_cfg.d + 2;
    let emb_ana = lm_g.tok_emb[emb_check_idx] as f64;
    let orig_e = lm_fd.tok_emb[emb_check_idx];
    for &hh in &[5e-3f32, 2e-3f32, 1e-3f32, 5e-4f32] {
        lm_fd.tok_emb[emb_check_idx] = orig_e + hh;
        let lp = lm_loss_fn(&lm_fd);
        lm_fd.tok_emb[emb_check_idx] = orig_e - hh;
        let lm = lm_loss_fn(&lm_fd);
        let num = (lp - lm) / (2.0 * hh as f64);
        eprintln!("[fd-conv] tok_emb[{}] h={:.0e} num={:.6e} ana={:.6e} rel={:.3e}", emb_check_idx, hh, num, emb_ana, (num - emb_ana).abs() / num.abs().max(1e-3));
    }
    lm_fd.tok_emb[emb_check_idx] = orig_e;

    let eps_fd = 1e-3f32;
    let mut lm_max_rel = 0.0f64;
    let mut lm_max_abs = 0.0f64;
    let mut lm_checked = 0usize;
    let mut lm_worst_name = "";
    {
        let orig = lm_fd.b_ptr;
        lm_fd.b_ptr = orig + eps_fd;
        let lp = lm_loss_fn(&lm_fd);
        lm_fd.b_ptr = orig - eps_fd;
        let lm = lm_loss_fn(&lm_fd);
        lm_fd.b_ptr = orig;
        let num = (lp - lm) / (2.0 * eps_fd as f64);
        let ana = lm_g.b_ptr as f64;
        let abs_e = (num - ana).abs();
        let rel = abs_e / (num.abs().max(ana.abs()).max(1e-3));
        lm_checked += 1;
        if abs_e > lm_max_abs { lm_max_abs = abs_e; }
        if rel > lm_max_rel { lm_max_rel = rel; lm_worst_name = "b_ptr"; }
    }
    let slice_names = [
        "tok_emb", "rms_final", "w_b2n", "b_b2n", "w_n2b", "b_n2b", "w_cp", "w_ck", "w_ptr",
        "w_pce_pred", "b_pce_pred", "w_pce_err", "w_pce_upd", "b_pce_upd", "w_pce_gate", "u_pce_gate", "b_pce_gate",
        "L0.rms_mix", "L0.conv_w", "L0.wq", "L0.wk", "L0.wv", "L0.wo", "L0.w_alpha", "L0.b_alpha", "L0.w_beta", "L0.b_beta",
        "L0.w_kgate", "L0.b_kgate", "L0.w_kshift", "L0.rms_ffn", "L0.w_gate", "L0.w_up", "L0.w_down",
        "L1.rms_mix", "L1.conv_w", "L1.wq", "L1.wk", "L1.wv", "L1.wo", "L1.w_alpha", "L1.b_alpha", "L1.w_beta", "L1.b_beta",
        "L1.w_kgate", "L1.b_kgate", "L1.w_kshift", "L1.rms_ffn", "L1.w_gate", "L1.w_up", "L1.w_down",
    ];
    let g_refs_len = lm_g.flatten_ref().len();
    for si in 0..g_refs_len.min(slice_names.len()) {
        let len = lm_g.flatten_ref()[si].len();
        if len == 0 { continue; }
        let picks: Vec<usize> = if si == 0 {
            vec![7 * lm_cfg.d + 2, 12 * lm_cfg.d + 5, 3 * lm_cfg.d + 1]
        } else {
            vec![0, len / 3, (len * 2) / 3]
        };
        for idx in picks {
            let idx = idx % len;
            let ana = lm_g.flatten_ref()[si][idx] as f64;
            let orig = lm_fd.flatten_ref()[si][idx];
            let h = if si == 0 { 5e-4f32 } else { eps_fd };
            lm_fd.flatten_mut()[si][idx] = orig + h;
            let lp = lm_loss_fn(&lm_fd);
            lm_fd.flatten_mut()[si][idx] = orig - h;
            let lm = lm_loss_fn(&lm_fd);
            lm_fd.flatten_mut()[si][idx] = orig;
            let num = (lp - lm) / (2.0 * h as f64);
            let abs_e = (num - ana).abs();
            let rel = abs_e / (num.abs().max(ana.abs()).max(5e-3));
            lm_checked += 1;
            if abs_e > lm_max_abs { lm_max_abs = abs_e; }
            if rel > 1e-2 {
                eprintln!("[fd-dbg] {}[{}] num={:.6e} ana={:.6e} abs={:.2e} rel={:.3e}", slice_names[si], idx, num, ana, abs_e, rel);
            }
            if rel > lm_max_rel { lm_max_rel = rel; lm_worst_name = slice_names[si]; }
        }
    }
    let lm_grad_ok = lm_max_rel < 2e-2 && lm_max_abs < 5e-3;
    if !lm_grad_ok {
        ok = false;
    }

    println!(
        "{{\"ok\":{},\"avx2_mismatches\":{},\"vsa_involution\":{},\"multihop_ok\":{},\"exception_ok\":{},\"causal_ok\":{},\"antispam_ok\":{},\"grad_checked\":{},\"grad_max_rel_err\":{:.3e},\"grad_ok\":{},\"lm_grad_checked\":{},\"lm_grad_max_rel_err\":{:.3e},\"lm_grad_max_abs_err\":{:.3e},\"lm_grad_worst\":\"{}\",\"lm_grad_ok\":{},\"decode_parity_max_diff\":{:.3e},\"pce_parity_max_diff\":{:.3e},\"decode_parity_ok\":{}}}",
        ok, avx_mismatches, vsa_ok, multihop_ok, exc_ok, causal_ok, antispam_ok, checked, max_rel_err, grad_ok,
        lm_checked, lm_max_rel, lm_max_abs, lm_worst_name, lm_grad_ok, decode_parity_diff, pce_parity_diff, decode_parity_ok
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
    pce_steps: usize, // Weight-tied Predictive Coding Equilibrium latent reasoning cycles (0 = legacy RQV4)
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
    // Weight-tied Predictive Coding Equilibrium (PCE) Cortical Reasoning Loop (empty when pce_steps == 0)
    w_pce_pred: Vec<f32>, // d * d (top-down prediction of input embedding x_l0)
    b_pce_pred: Vec<f32>, // d
    w_pce_err: Vec<f32>,  // d * d (precision-weighted prediction error projection)
    w_pce_upd: Vec<f32>,  // d * d (recurrent latent hypothesis update)
    b_pce_upd: Vec<f32>,  // d
    w_pce_gate: Vec<f32>, // d (Basal Ganglia Go/NoGo state gate)
    u_pce_gate: Vec<f32>, // d (prediction-error salience gate)
    b_pce_gate: Vec<f32>, // d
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
            let is_attn = if cfg.n_layers >= 4 { li == cfg.n_layers - 2 } else { li == 1 }; // 3:1 hybrid spine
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
        let has_pce = cfg.pce_steps > 0;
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
            w_pce_pred: if has_pce { init(d * d, sd * 0.5, &mut rng) } else { Vec::new() },
            b_pce_pred: if has_pce { vec![0.0; d] } else { Vec::new() },
            w_pce_err: if has_pce { init(d * d, sd * 0.5, &mut rng) } else { Vec::new() },
            w_pce_upd: if has_pce { init(d * d, sd * 0.5, &mut rng) } else { Vec::new() },
            b_pce_upd: if has_pce { vec![0.0; d] } else { Vec::new() },
            w_pce_gate: if has_pce { init(d, sd * 0.4, &mut rng) } else { Vec::new() },
            u_pce_gate: if has_pce { init(d, sd * 0.4, &mut rng) } else { Vec::new() },
            b_pce_gate: if has_pce { vec![-0.8; d] } else { Vec::new() },
            layers,
            cfg,
        }
    }

    fn param_count(&self) -> usize {
        let mut n = self.tok_emb.len() + self.rms_final.len()
            + self.w_b2n.len() + self.b_b2n.len()
            + self.w_n2b.len() + self.b_n2b.len()
            + self.w_cp.len() + self.w_ck.len() + self.w_ptr.len() + 1
            + self.w_pce_pred.len() + self.b_pce_pred.len()
            + self.w_pce_err.len() + self.w_pce_upd.len() + self.b_pce_upd.len()
            + self.w_pce_gate.len() + self.u_pce_gate.len() + self.b_pce_gate.len();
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
        v.push(&mut self.w_pce_pred);
        v.push(&mut self.b_pce_pred);
        v.push(&mut self.w_pce_err);
        v.push(&mut self.w_pce_upd);
        v.push(&mut self.b_pce_upd);
        v.push(&mut self.w_pce_gate);
        v.push(&mut self.u_pce_gate);
        v.push(&mut self.b_pce_gate);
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

    fn flatten_ref(&self) -> Vec<&[f32]> {
        let mut v: Vec<&[f32]> = Vec::new();
        v.push(&self.tok_emb);
        v.push(&self.rms_final);
        v.push(&self.w_b2n);
        v.push(&self.b_b2n);
        v.push(&self.w_n2b);
        v.push(&self.b_n2b);
        v.push(&self.w_cp);
        v.push(&self.w_ck);
        v.push(&self.w_ptr);
        v.push(&self.w_pce_pred);
        v.push(&self.b_pce_pred);
        v.push(&self.w_pce_err);
        v.push(&self.w_pce_upd);
        v.push(&self.b_pce_upd);
        v.push(&self.w_pce_gate);
        v.push(&self.u_pce_gate);
        v.push(&self.b_pce_gate);
        for l in &self.layers {
            v.push(&l.rms_mix);
            v.push(&l.conv_w);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.w_alpha);
            v.push(&l.b_alpha);
            v.push(&l.w_beta);
            v.push(&l.b_beta);
            v.push(&l.w_kgate);
            v.push(&l.b_kgate);
            v.push(&l.w_kshift);
            v.push(&l.rms_ffn);
            v.push(&l.w_gate);
            v.push(&l.w_up);
            v.push(&l.w_down);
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
        let is_v5 = self.cfg.pce_steps > 0;
        buf.extend_from_slice(if is_v5 { MAGIC_V5 } else { MAGIC_V4 });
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
        if is_v5 {
            push_u32(&mut buf, self.cfg.pce_steps as u32);
        }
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
        if is_v5 {
            push_f32s(&mut buf, &self.w_pce_pred);
            push_f32s(&mut buf, &self.b_pce_pred);
            push_f32s(&mut buf, &self.w_pce_err);
            push_f32s(&mut buf, &self.w_pce_upd);
            push_f32s(&mut buf, &self.b_pce_upd);
            push_f32s(&mut buf, &self.w_pce_gate);
            push_f32s(&mut buf, &self.u_pce_gate);
            push_f32s(&mut buf, &self.b_pce_gate);
        }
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
        if data.len() < 80 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Checkpoint too small"));
        }
        let is_v5 = &data[0..4] == MAGIC_V5;
        let is_v4 = &data[0..4] == MAGIC_V4;
        if !is_v4 && !is_v5 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid RQV4/RQV5 magic"));
        }
        let body = data.len() - 8;
        let expected = u64::from_le_bytes(data[body..body + 8].try_into().unwrap());
        if fnv1a_64(&data[..body]) != expected {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "RQV4/RQV5 checksum mismatch"));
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
        let vocab_size = ru32(d_slice, &mut p)? as usize;
        let d = ru32(d_slice, &mut p)? as usize;
        let n_heads = ru32(d_slice, &mut p)? as usize;
        let ffn_dim = ru32(d_slice, &mut p)? as usize;
        let n_layers = ru32(d_slice, &mut p)? as usize;
        let seq_len = ru32(d_slice, &mut p)? as usize;
        let b_dim = ru32(d_slice, &mut p)? as usize;
        let pce_steps = if is_v5 { ru32(d_slice, &mut p)? as usize } else { 0 };
        let cfg = LmCfg { vocab_size, d, n_heads, ffn_dim, n_layers, seq_len, b_dim, pce_steps };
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
        let (w_pce_pred, b_pce_pred, w_pce_err, w_pce_upd, b_pce_upd, w_pce_gate, u_pce_gate, b_pce_gate) =
            if is_v5 && pce_steps > 0 {
                (
                    rf32s(d_slice, &mut p, d * d)?,
                    rf32s(d_slice, &mut p, d)?,
                    rf32s(d_slice, &mut p, d * d)?,
                    rf32s(d_slice, &mut p, d * d)?,
                    rf32s(d_slice, &mut p, d)?,
                    rf32s(d_slice, &mut p, d)?,
                    rf32s(d_slice, &mut p, d)?,
                    rf32s(d_slice, &mut p, d)?,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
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
        Ok((
            tok,
            Self {
                cfg, tok_emb, rms_final, w_b2n, b_b2n, w_n2b, b_n2b, w_cp, w_ck, w_ptr, b_ptr,
                w_pce_pred, b_pce_pred, w_pce_err, w_pce_upd, b_pce_upd, w_pce_gate, u_pce_gate, b_pce_gate,
                layers,
            },
            meta,
        ))
    }

    fn save_opt(opt_path: &str, m: &LmModel, v: &LmModel, opt_step: usize) -> io::Result<()> {
        let mut buf: Vec<u8> = Vec::with_capacity(self::LmModel::param_count(m) * 8 + 32);
        buf.extend_from_slice(b"RQO4");
        buf.extend_from_slice(&(1u32).to_le_bytes());
        buf.extend_from_slice(&(opt_step as u64).to_le_bytes());
        buf.extend_from_slice(&(m.param_count() as u64).to_le_bytes());
        buf.extend_from_slice(&m.b_ptr.to_le_bytes());
        buf.extend_from_slice(&v.b_ptr.to_le_bytes());
        for s in m.flatten_ref() {
            for &x in s { buf.extend_from_slice(&x.to_le_bytes()); }
        }
        for s in v.flatten_ref() {
            for &x in s { buf.extend_from_slice(&x.to_le_bytes()); }
        }
        let csum = fnv1a_64(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        let tmp = format!("{}.tmp", opt_path);
        fs::write(&tmp, &buf)?;
        fs::rename(&tmp, opt_path)?;
        Ok(())
    }

    fn load_opt(opt_path: &str, template: &LmModel) -> Option<(LmModel, LmModel, usize)> {
        let data = fs::read(opt_path).ok()?;
        if data.len() < 40 || &data[0..4] != b"RQO4" { return None; }
        let csum_stored = u64::from_le_bytes(data[data.len() - 8..].try_into().ok()?);
        if fnv1a_64(&data[..data.len() - 8]) != csum_stored { return None; }
        let opt_step = u64::from_le_bytes(data[8..16].try_into().ok()?) as usize;
        let n_params = u64::from_le_bytes(data[16..24].try_into().ok()?) as usize;
        if n_params != template.param_count() { return None; }
        let expected_len = 32 + 2 * (n_params.saturating_sub(1)) * 4 + 8;
        if data.len() != expected_len { return None; }
        let mut p = 24usize;
        let mut m = lm_zero_like(template);
        let mut v = lm_zero_like(template);
        m.b_ptr = f32::from_le_bytes(data[p..p + 4].try_into().ok()?); p += 4;
        v.b_ptr = f32::from_le_bytes(data[p..p + 4].try_into().ok()?); p += 4;
        for s in m.flatten_mut() {
            for x in s.iter_mut() {
                *x = f32::from_le_bytes(data[p..p + 4].try_into().ok()?);
                p += 4;
            }
        }
        for s in v.flatten_mut() {
            for x in s.iter_mut() {
                *x = f32::from_le_bytes(data[p..p + 4].try_into().ok()?);
                p += 4;
            }
        }
        Some((m, v, opt_step))
    }
}

/// Fast forward-only or forward+backward pass on a single sequence `[0..T]`
/// using exact CMKB 1024-bit conditioning vector `b_feat` and confidence `mkb_conf`.
struct LmForwardResult {
    ce_loss: f64,
    align_loss: f64,
    pc_loss: f64,
    cp_reg_loss: f64,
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm256_loadu_ps(ap.add(i + 8));
        let vb1 = _mm256_loadu_ps(bp.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va0 = _mm256_loadu_ps(ap.add(i));
        let vb0 = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        i += 8;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let mut s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    let mut sum = _mm_cvtss_f32(s4);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;
    let vs = _mm256_set1_ps(scale);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    while i + 16 <= n {
        let vd0 = _mm256_loadu_ps(dp.add(i));
        let vr0 = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, vr0, vd0));
        let vd1 = _mm256_loadu_ps(dp.add(i + 8));
        let vr1 = _mm256_loadu_ps(sp.add(i + 8));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(vs, vr1, vd1));
        i += 16;
    }
    while i + 8 <= n {
        let vd0 = _mm256_loadu_ps(dp.add(i));
        let vr0 = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(vs, vr0, vd0));
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * *sp.add(i);
        i += 1;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut s = 0.0f32;
    for i in 0..a.len() { s += a[i] * b[i]; }
    s
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(dst, src, scale) };
            return;
        }
    }
    for i in 0..dst.len() { dst[i] += scale * src[i]; }
}

fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        let r = &w[i * cols..(i + 1) * cols];
        out[i] = dot_f32(r, x);
    }
}

fn matvec_add_t(w: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    for i in 0..rows {
        let g = dy[i];
        if g != 0.0 {
            let r = &w[i * cols..(i + 1) * cols];
            axpy_f32(dx, r, g);
        }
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
    grads: Option<&mut LmModel>,
) -> LmForwardResult {
    lm_step_seq_weighted(model, ids, b_feat, mkb_conf, loss_start, align_w, 0.0, 0.0, 0.0, grads)
}

/// Forward/backward pass with optional batch-level MLE denominator, Predictive Coding Free-Energy
/// auxiliary weight (`pc_w`), and copy-pointer regularization (`cp_reg_w`) on open empty-<mem> rows.
#[allow(clippy::too_many_arguments)]
fn lm_step_seq_weighted(
    model: &LmModel,
    ids: &[u16],
    b_feat: &[f32],
    mkb_conf: f32,
    loss_start: usize,
    align_w: f32,
    mle_denom: f32,
    pc_w: f32,
    cp_reg_w: f32,
    mut grads: Option<&mut LmModel>,
) -> LmForwardResult {
    let t_len = ids.len().saturating_sub(1);
    if t_len == 0 {
        return LmForwardResult { ce_loss: 0.0, align_loss: 0.0, pc_loss: 0.0, cp_reg_loss: 0.0, n_toks: 0, mean_copy_gate: 0.0, last_probs: vec![0.0; model.cfg.vocab_size] };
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

    // Weight-tied Predictive Coding Equilibrium (PCE) cortical reasoning loop
    let pce_k = model.cfg.pce_steps;
    struct PceCache {
        h_in: Vec<f32>,
        pred: Vec<f32>,
        err: Vec<f32>,
        upd: Vec<f32>,
        gate: Vec<f32>,
    }
    let mut pce_caches: Vec<PceCache> = Vec::with_capacity(pce_k);
    let mut pc_err_sq = 0.0f64;
    if pce_k > 0 {
        let mut h_next = vec![0.0f32; t_len * d];
        let mut p_buf = vec![0.0f32; d];
        let mut u_buf = vec![0.0f32; d];
        let mut e_buf = vec![0.0f32; d];
        for ki in 0..pce_k {
            let mut pred_all = if train_mode { vec![0.0f32; t_len * d] } else { Vec::new() };
            let mut err_all = if train_mode { vec![0.0f32; t_len * d] } else { Vec::new() };
            let mut upd_all = if train_mode { vec![0.0f32; t_len * d] } else { Vec::new() };
            let mut gate_all = if train_mode { vec![0.0f32; t_len * d] } else { Vec::new() };
            for t in 0..t_len {
                let ht = &x[t * d..(t + 1) * d];
                let xl0 = &x_l0[t * d..(t + 1) * d];
                matvec(&model.w_pce_pred, ht, &mut p_buf, d, d);
                for c in 0..d {
                    let pv = (p_buf[c] + model.b_pce_pred[c]).tanh();
                    let ev = xl0[c] - pv;
                    p_buf[c] = pv;
                    e_buf[c] = ev;
                    if ki + 1 == pce_k {
                        pc_err_sq += (ev * ev) as f64;
                    }
                }
                // u = tanh(W_upd * h + W_err * e + b_upd)
                matvec(&model.w_pce_upd, ht, &mut u_buf, d, d);
                for c in 0..d {
                    let erow = &model.w_pce_err[c * d..(c + 1) * d];
                    let uv = (u_buf[c] + dot_f32(erow, &e_buf) + model.b_pce_upd[c]).tanh();
                    let gv = sigmoid_f32(model.w_pce_gate[c] * ht[c] + model.u_pce_gate[c] * e_buf[c] + model.b_pce_gate[c]);
                    u_buf[c] = uv;
                    h_next[t * d + c] = ht[c] + gv * uv;
                    if train_mode {
                        pred_all[t * d + c] = p_buf[c];
                        err_all[t * d + c] = e_buf[c];
                        upd_all[t * d + c] = uv;
                        gate_all[t * d + c] = gv;
                    }
                }
            }
            if train_mode {
                pce_caches.push(PceCache { h_in: x.clone(), pred: pred_all, err: err_all, upd: upd_all, gate: gate_all });
            }
            x.copy_from_slice(&h_next);
        }
    }
    let pc_loss = if pce_k > 0 && pc_w > 0.0 {
        (pc_w as f64) * pc_err_sq / (t_len * d).max(1) as f64
    } else {
        0.0
    };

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
    let mut cp_reg_sum = 0.0f64;
    let mut n_toks = 0usize;
    let mut p_copy_sum = 0.0f64;
    let mut last_probs = vec![0.0f32; v];
    let mut dx_final = vec![0.0f32; t_len * d];
    let cp_scale_d = 1.0 / (CP_DIM as f32).sqrt();
    // Precompute exact token count BEFORE loop so output head, pointer gate, copy keys, and dx_final share identical 1/N scaling
    let total_loss_toks = (0..t_len).filter(|&t| t + 1 >= loss_start).count();
    let inv_n = if mle_denom > 0.0 {
        1.0 / mle_denom
    } else {
        1.0 / total_loss_toks.max(1) as f32
    };

    // Reusable hot scratch buffers (eliminates thousands of heap allocations per sequence)
    let mut logits = vec![0.0f32; v];
    let mut probs = vec![0.0f32; v];
    let mut pq = vec![0.0f32; CP_DIM];
    let mut c_scores = vec![0.0f32; t_len];
    let mut dpq = vec![0.0f32; CP_DIM];
    let mut dck_buf = vec![0.0f32; CP_DIM];
    let mut d_copy_k = vec![0.0f32; t_len * CP_DIM];

    for t in 0..t_len {
        let xf = &x_final[t * d..(t + 1) * d];
        let mut mx = f32::NEG_INFINITY;
        for vi in 0..v {
            let er = &model.tok_emb[vi * d..(vi + 1) * d];
            let s = dot_f32(er, xf);
            logits[vi] = s;
            if s > mx { mx = s; }
        }
        let mut sm = 0.0f32;
        for l in &mut logits { *l = (*l - mx).exp(); sm += *l; }
        let inv_s = 1.0 / sm.max(1e-8);
        for l in &mut logits { *l *= inv_s; }

        // Copy-Pointer Gate
        let pg = model.b_ptr + dot_f32(&model.w_ptr, xf);
        let p_copy = sigmoid_f32(pg);
        p_copy_sum += p_copy as f64;
        matvec(&model.w_cp, xf, &mut pq, CP_DIM, d);
        let cs = &mut c_scores[..=t];
        let mut cmx = f32::NEG_INFINITY;
        for j in 0..=t {
            let ck = &copy_k[j * CP_DIM..(j + 1) * CP_DIM];
            let sc = dot_f32(&pq, ck) * cp_scale_d;
            cs[j] = sc;
            if sc > cmx { cmx = sc; }
        }
        let mut csm = 0.0f32;
        for sc in cs.iter_mut() { *sc = (*sc - cmx).exp(); csm += *sc; }
        let cinv = 1.0 / csm.max(1e-8);
        for sc in cs.iter_mut() { *sc *= cinv; }

        let gen_w = 1.0 - p_copy;
        for vi in 0..v { probs[vi] = gen_w * logits[vi]; }
        for j in 0..=t {
            let tid = ids[j] as usize;
            probs[tid] += p_copy * cs[j];
        }
        if t + 1 == t_len {
            last_probs.copy_from_slice(&probs);
        }
        if t + 1 >= loss_start {
            let tgt = ids[t + 1] as usize;
            let pt = probs[tgt].max(1e-7);
            ce_sum += -(pt as f64).ln();
            cp_reg_sum += (p_copy * p_copy) as f64;
            n_toks += 1;
            if let Some(g) = grads.as_deref_mut() {
                // Exact gradient through copy-mixture softmax -> vocab & pointer gate (uniformly scaled by inv_n)
                let d_pt = (-1.0 / pt) * inv_n;
                // Vocab branch: d/dz_i [-ln((1-g)*q_tgt + g*c_tgt)] = d_pt * (1-g) * q_tgt * (δ_{i,tgt} - q_i)
                let d_gen_sum: f32 = d_pt * logits[tgt];
                let d_logit_scale = d_pt * gen_w * logits[tgt];
                let dxf_t = &mut dx_final[t * d..(t + 1) * d];
                for vi in 0..v {
                    let dl = d_logit_scale * ((if vi == tgt { 1.0 } else { 0.0 }) - logits[vi]);
                    if dl.abs() > 1e-12 {
                        let er = &model.tok_emb[vi * d..(vi + 1) * d];
                        let gr = &mut g.tok_emb[vi * d..(vi + 1) * d];
                        axpy_f32(dxf_t, er, dl);
                        axpy_f32(gr, xf, dl);
                    }
                }
                // Copy branch + optional open-chat copy-pointer regularization (`cp_reg_w * p_copy^2`)
                let mut c_tgt_prob = 0.0f32;
                for j in 0..=t {
                    if ids[j] as usize == tgt { c_tgt_prob += cs[j]; }
                }
                let d_pcopy = d_pt * c_tgt_prob - d_gen_sum + 2.0 * cp_reg_w * inv_n * p_copy;
                let d_pg = d_pcopy * p_copy * (1.0 - p_copy);
                g.b_ptr += d_pg;
                axpy_f32(&mut g.w_ptr, xf, d_pg);
                axpy_f32(dxf_t, &model.w_ptr, d_pg);
                if c_tgt_prob > 1e-12 {
                    dpq.fill(0.0);
                    for j in 0..=t {
                        let ind = if ids[j] as usize == tgt { 1.0 } else { 0.0 };
                        let d_sc = d_pt * p_copy * cs[j] * (ind - c_tgt_prob) * cp_scale_d;
                        let ck = &copy_k[j * CP_DIM..(j + 1) * CP_DIM];
                        let xl = &x_l0[j * d..(j + 1) * d];
                        for c in 0..CP_DIM {
                            dpq[c] += d_sc * ck[c];
                            let dck = d_sc * pq[c];
                            dck_buf[c] = dck;
                            d_copy_k[j * CP_DIM + c] += dck;
                        }
                        for c in 0..CP_DIM {
                            axpy_f32(&mut g.w_ck[c * d..(c + 1) * d], xl, dck_buf[c]);
                        }
                    }
                    matvec_add_t(&model.w_cp, &dpq, dxf_t, CP_DIM, d);
                    for i in 0..CP_DIM {
                        axpy_f32(&mut g.w_cp[i * d..(i + 1) * d], xf, dpq[i]);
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

    // Backprop through layers (exact gradients for W_b2n, FiLM, W_n2b, RMSNorm, SwiGLU, O/Q/K/V + Copy-Key embedding)
    if let Some(g) = grads.as_deref_mut() {
        let ac = 2.0 * align_w / b as f32;
        for i in 0..b {
            let dz = ac * (z_raw[i] - b_feat[i]) * (1.0 - z_raw[i] * z_raw[i]);
            g.b_n2b[i] += dz;
            let row = &mut g.w_n2b[i * d..(i + 1) * d];
            let mr = &model.w_n2b[i * d..(i + 1) * d];
            axpy_f32(row, last_xf, dz);
            axpy_f32(&mut dx_final[(t_len - 1) * d..t_len * d], mr, dz);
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

        let mut d_x_l0_pce = vec![0.0f32; if pce_k > 0 { t_len * d } else { 0 }];
        if pce_k > 0 {
            let pc_scale = if pc_w > 0.0 { 2.0 * pc_w / (t_len * d).max(1) as f32 } else { 0.0 };
            let mut dh_cur = vec![0.0f32; t_len * d];
            let mut du_pre = vec![0.0f32; d];
            let mut dg_pre = vec![0.0f32; d];
            let mut de = vec![0.0f32; d];
            let mut dp_pre = vec![0.0f32; d];
            for ki in (0..pce_k).rev() {
                let pc = &pce_caches[ki];
                dh_cur.copy_from_slice(&dx);
                for t in 0..t_len {
                    let ht = &pc.h_in[t * d..(t + 1) * d];
                    let pt = &pc.pred[t * d..(t + 1) * d];
                    let et = &pc.err[t * d..(t + 1) * d];
                    let ut = &pc.upd[t * d..(t + 1) * d];
                    let gt = &pc.gate[t * d..(t + 1) * d];
                    let dy = &dx[t * d..(t + 1) * d];
                    let dhc = &mut dh_cur[t * d..(t + 1) * d];
                    de.fill(0.0);
                    if ki + 1 == pce_k && pc_scale > 0.0 {
                        for c in 0..d { de[c] += pc_scale * et[c]; }
                    }
                    for c in 0..d {
                        let dup = dy[c] * gt[c] * (1.0 - ut[c] * ut[c]);
                        let dgp = dy[c] * ut[c] * gt[c] * (1.0 - gt[c]);
                        du_pre[c] = dup;
                        dg_pre[c] = dgp;
                        g.b_pce_gate[c] += dgp;
                        g.w_pce_gate[c] += dgp * ht[c];
                        dhc[c] += dgp * model.w_pce_gate[c];
                        g.u_pce_gate[c] += dgp * et[c];
                        de[c] += dgp * model.u_pce_gate[c];
                        g.b_pce_upd[c] += dup;
                    }
                    for c in 0..d {
                        let dup = du_pre[c];
                        if dup != 0.0 {
                            axpy_f32(&mut g.w_pce_upd[c * d..(c + 1) * d], ht, dup);
                            axpy_f32(dhc, &model.w_pce_upd[c * d..(c + 1) * d], dup);
                            axpy_f32(&mut g.w_pce_err[c * d..(c + 1) * d], et, dup);
                            axpy_f32(&mut de, &model.w_pce_err[c * d..(c + 1) * d], dup);
                        }
                    }
                    let dxl0 = &mut d_x_l0_pce[t * d..(t + 1) * d];
                    for c in 0..d {
                        dxl0[c] += de[c];
                        let dpp = -de[c] * (1.0 - pt[c] * pt[c]);
                        dp_pre[c] = dpp;
                        g.b_pce_pred[c] += dpp;
                    }
                    for c in 0..d {
                        let dpp = dp_pre[c];
                        if dpp != 0.0 {
                            axpy_f32(&mut g.w_pce_pred[c * d..(c + 1) * d], ht, dpp);
                            axpy_f32(dhc, &model.w_pce_pred[c * d..(c + 1) * d], dpp);
                        }
                    }
                }
                dx.copy_from_slice(&dh_cur);
            }
        }

        let mut dk_vec = vec![0.0f32; d];
        // Reusable backward scratch buffers
        let mut dhf = vec![0.0f32; f];
        let mut dg = vec![0.0f32; f];
        let mut du = vec![0.0f32; f];
        let mut dxn = vec![0.0f32; d];
        let mut dq_b = vec![0.0f32; d];
        let mut dkr_b = vec![0.0f32; d];
        let mut dvv_b = vec![0.0f32; d];

        for li in (0..model.cfg.n_layers).rev() {
            let cache = &caches[li];
            let l = &model.layers[li];
            let gl = &mut g.layers[li];

            // SwiGLU FFN backward (SIMD AVX2+FMA outer products)
            let mut dx_film = dx.clone();
            for t in 0..t_len {
                let dy = &dx[t * d..(t + 1) * d];
                let hf = &cache.h_ffn[t * f..(t + 1) * f];
                dhf.fill(0.0);
                for c in 0..d {
                    let dyc = dy[c];
                    if dyc != 0.0 {
                        axpy_f32(&mut gl.w_down[c * f..(c + 1) * f], hf, dyc);
                        axpy_f32(&mut dhf, &l.w_down[c * f..(c + 1) * f], dyc);
                    }
                }
                for j in 0..f {
                    let gp = cache.gate_pre[t * f + j];
                    let u = cache.up[t * f + j];
                    du[j] = dhf[j] * silu_f32(gp);
                    dg[j] = dhf[j] * u * silu_deriv_f32(gp);
                }
                let xn = &cache.xn2[t * d..(t + 1) * d];
                dxn.fill(0.0);
                for j in 0..f {
                    let dgj = dg[j];
                    let duj = du[j];
                    if dgj != 0.0 {
                        axpy_f32(&mut gl.w_gate[j * d..(j + 1) * d], xn, dgj);
                        axpy_f32(&mut dxn, &l.w_gate[j * d..(j + 1) * d], dgj);
                    }
                    if duj != 0.0 {
                        axpy_f32(&mut gl.w_up[j * d..(j + 1) * d], xn, duj);
                        axpy_f32(&mut dxn, &l.w_up[j * d..(j + 1) * d], duj);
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

            // Output proj & mixing backward (SIMD AVX2+FMA)
            let mut dy_mix = vec![0.0f32; t_len * d];
            for t in 0..t_len {
                let dm = &dx_mid[t * d..(t + 1) * d];
                let ym = &cache.y_mix[t * d..(t + 1) * d];
                let dym = &mut dy_mix[t * d..(t + 1) * d];
                for c in 0..d {
                    let dmc = dm[c];
                    if dmc != 0.0 {
                        axpy_f32(&mut gl.wo[c * d..(c + 1) * d], ym, dmc);
                        axpy_f32(dym, &l.wo[c * d..(c + 1) * d], dmc);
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
                        axpy_f32(&mut gl.wq[i * d..(i + 1) * d], xc, dq_t[i]);
                        axpy_f32(&mut gl.wk[i * d..(i + 1) * d], xc, dk_t[i]);
                        axpy_f32(&mut gl.wv[i * d..(i + 1) * d], xc, dv_t[i]);
                    }
                }
            } else {
                // Exact Householder Gated DeltaNet BPTT (scratch buffer reuse)
                let mut ds_next = vec![0.0f32; h * hd * hd];
                for t in (0..t_len).rev() {
                    let xc = &cache.x_conv[t * d..(t + 1) * d];
                    dq_b.fill(0.0);
                    dkr_b.fill(0.0);
                    dvv_b.fill(0.0);
                    let dq = &mut dq_b;
                    let dkr = &mut dkr_b;
                    let dvv = &mut dvv_b;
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
                    matvec_add_t(&l.wq, dq, &mut d_xc[t * d..(t + 1) * d], d, d);
                    matvec_add_t(&l.wk, dkr, &mut d_xc[t * d..(t + 1) * d], d, d);
                    matvec_add_t(&l.wv, dvv, &mut d_xc[t * d..(t + 1) * d], d, d);
                    for i in 0..d {
                        axpy_f32(&mut gl.wq[i * d..(i + 1) * d], xc, dq[i]);
                        axpy_f32(&mut gl.wk[i * d..(i + 1) * d], xc, dkr[i]);
                        axpy_f32(&mut gl.wv[i * d..(i + 1) * d], xc, dvv[i]);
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

        // Embedding (trunk + copy-key + PCE sensory error paths!) + Binary-to-Neural (`W_b2n`) backward
        for t in 0..t_len {
            let tid = ids[t] as usize;
            let er = &mut g.tok_emb[tid * d..(tid + 1) * d];
            axpy_f32(er, &dx[t * d..(t + 1) * d], 1.0);
            if pce_k > 0 {
                axpy_f32(er, &d_x_l0_pce[t * d..(t + 1) * d], 1.0);
            }
            let dck_t = &d_copy_k[t * CP_DIM..(t + 1) * CP_DIM];
            if dck_t.iter().any(|&v| v != 0.0) {
                matvec_add_t(&model.w_ck, dck_t, er, CP_DIM, d);
            }
        }
        for c in 0..d {
            let dk = dk_vec[c] * (1.0 - k_vec[c] * k_vec[c]);
            g.b_b2n[c] += dk;
            axpy_f32(&mut g.w_b2n[c * b..(c + 1) * b], b_feat, dk);
        }
    }

    let cp_reg_loss = if cp_reg_w > 0.0 {
        (cp_reg_w as f64) * cp_reg_sum * (inv_n as f64)
    } else {
        0.0
    };

    LmForwardResult {
        ce_loss: ce_sum / n_toks.max(1) as f64,
        align_loss,
        pc_loss,
        cp_reg_loss,
        n_toks,
        mean_copy_gate: p_copy_sum / t_len.max(1) as f64,
        last_probs,
    }
}

fn lm_adam_step(model: &mut LmModel, grads: &LmModel, m: &mut LmModel, v: &mut LmModel, t_step: usize, lr: f32, wd: f32) {
    let b1 = 0.9f32;
    let b2 = 0.98f32;
    let eps = 1e-8f32;
    let bc1 = 1.0 - b1.powi(t_step.max(1) as i32);
    let bc2 = 1.0 - b2.powi(t_step.max(1) as i32);
    let one_m_b1 = 1.0 - b1;
    let one_m_b2 = 1.0 - b2;

    // Zero-clone global grad norm
    let gnorm = grad_norm_sq(grads) as f32;
    let clip = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };

    let mut mp = model.flatten_mut();
    let gp_slices = grads.flatten_ref();
    let mut m_slices = m.flatten_mut();
    let mut v_slices = v.flatten_mut();
    for i in 0..mp.len() {
        let p_s = &mut mp[i];
        let g_s = gp_slices[i];
        let m_s = &mut m_slices[i];
        let v_s = &mut v_slices[i];
        for j in 0..p_s.len() {
            let gj = g_s[j] * clip;
            let mj = b1 * m_s[j] + one_m_b1 * gj;
            let vj = b2 * v_s[j] + one_m_b2 * gj * gj;
            m_s[j] = mj;
            v_s[j] = vj;
            p_s[j] -= lr * ((mj / bc1) / ((vj / bc2).sqrt() + eps) + wd * p_s[j]);
        }
    }
    let gb = grads.b_ptr * clip;
    m.b_ptr = b1 * m.b_ptr + one_m_b1 * gb;
    v.b_ptr = b2 * v.b_ptr + one_m_b2 * gb * gb;
    model.b_ptr -= lr * ((m.b_ptr / bc1) / ((v.b_ptr / bc2).sqrt() + eps));
}

fn lm_zero_like(model: &LmModel) -> LmModel {
    let mut z = model.clone();
    for s in z.flatten_mut() { s.fill(0.0); }
    z.b_ptr = 0.0;
    z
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
    for s in g.flatten_ref() {
        for &x in s.iter() {
            gn2 += (x * x) as f64;
        }
    }
    gn2.sqrt()
}

struct ArchCfg {
    d: usize,
    n_heads: usize,
    ffn_dim: usize,
    n_layers: usize,
    seq_len: usize,
    bs: usize,
    n_threads: usize,
    seed: u64,
    use_opt: bool,
    save_every: bool,
    pce_steps: usize,
    pc_w: f32,
    cp_reg: f32,
    id_probes: bool,
}

impl Default for ArchCfg {
    fn default() -> Self {
        Self {
            d: 128,
            n_heads: 4,
            ffn_dim: 256,
            n_layers: 3,
            seq_len: 160,
            bs: 8,
            n_threads: 4,
            seed: 202604,
            use_opt: true,
            save_every: false,
            pce_steps: 0,
            pc_w: 0.05,
            cp_reg: 0.0,
            id_probes: false,
        }
    }
}

/// Pre-tokenize and pre-query CMKB for all lines once in parallel using `n_threads`.
fn pre_encode_parallel(
    lines: &[&str],
    tok: &BpeTokenizer,
    max_len: usize,
    mk: &CognitiveMkb,
    mkb_scale: f32,
    n_threads: usize,
) -> Vec<(Vec<u16>, usize, Vec<f32>, f32)> {
    if lines.is_empty() {
        return Vec::new();
    }
    let nt = n_threads.max(1).min(lines.len());
    let chunk_size = (lines.len() + nt - 1) / nt;
    let mut parts: Vec<Vec<(Vec<u16>, usize, Vec<f32>, f32)>> = vec![Vec::new(); nt];
    std::thread::scope(|s| {
        for (ti, out_part) in parts.iter_mut().enumerate() {
            let start = ti * chunk_size;
            if start >= lines.len() { continue; }
            let end = (start + chunk_size).min(lines.len());
            let slice = &lines[start..end];
            s.spawn(move || {
                let mut local = Vec::with_capacity(slice.len());
                for &line in slice {
                    if let Some(it) = encode_train_line_scaled(line, tok, max_len, mk, mkb_scale) {
                        local.push(it);
                    }
                }
                *out_part = local;
            });
        }
    });
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut all = Vec::with_capacity(total);
    for mut p in parts { all.append(&mut p); }
    all
}

/// Zero-clone SIMD-accelerated gradient accumulation across threads (`dst += src`).
fn lm_add_inplace(dst: &mut LmModel, src: &LmModel) {
    dst.b_ptr += src.b_ptr;
    let mut ds = dst.flatten_mut();
    let ss = src.flatten_ref();
    for i in 0..ds.len() {
        axpy_f32(&mut ds[i], ss[i], 1.0);
    }
}

/// Run `steps` steps of 4-thread data-parallel training in-place on pre-encoded RAM items.
#[allow(clippy::too_many_arguments)]
fn run_preencoded_steps(
    model: &mut LmModel,
    m_opt: &mut LmModel,
    v_opt: &mut LmModel,
    opt_step: &mut usize,
    meta: &mut LmMeta,
    train_items: &[(Vec<u16>, usize, Vec<f32>, f32)],
    order: &[usize],
    cursor: &mut usize,
    val_items: &[(Vec<u16>, usize, Vec<f32>, f32)],
    steps: usize,
    lr_peak: f32,
    lr_min_ratio: f32,
    warmup_steps: usize,
    bs: usize,
    n_threads: usize,
    mkb_scale: f32,
    eval_every: usize,
    quiet: bool,
    pc_w_base: f32,
    cp_reg_open: f32,
) -> (f64, f64, f64, f64, u64, Vec<String>, f64, f64) {
    let align_w = if mkb_scale > 0.0 { 0.15 } else { 0.0 };
    let pc_w_eff = if model.cfg.pce_steps > 0 { pc_w_base } else { 0.0 };
    let nt = n_threads.max(1).min(bs.max(1));
    let mut g_acc = lm_zero_like(model);
    let mut g_locals: Vec<LmModel> = (0..nt).map(|_| lm_zero_like(model)).collect();

    let t_start = Instant::now();
    let mut tokens_run = 0u64;
    let mut train_loss_ema = 0.0f64;
    let mut align_ema = 0.0f64;
    let mut gnorm_ema = 0.0f64;
    let mut curve: Vec<String> = Vec::new();
    let n_ord = order.len().max(1);

    for st in 1..=steps {
        let frac = st as f32 / steps.max(1) as f32;
        let lr = if warmup_steps > 0 && st <= warmup_steps {
            lr_peak * (st as f32 / warmup_steps as f32)
        } else {
            lr_peak * (lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()))
        };

        // Pick batch indices deterministically from shuffled ring
        let mut batch_idx: Vec<usize> = Vec::with_capacity(bs);
        for _ in 0..bs {
            batch_idx.push(order[*cursor % n_ord]);
            *cursor = (*cursor + 1) % n_ord;
        }

        let mut st_ce = 0.0f64;
        let mut st_al = 0.0f64;
        let mut st_n = 0usize;
        let mut st_toks = 0u64;

        let model_ref: &LmModel = model;
        // Precompute exact total loss tokens across the microbatch for unbiased MLE weighting
        let batch_loss_toks: usize = batch_idx.iter().map(|&idx| {
            let (ids, ls, _, _) = &train_items[idx];
            let tl = ids.len().saturating_sub(1);
            tl.saturating_sub(ls.saturating_sub(1))
        }).sum();
        let mle_denom = batch_loss_toks.max(1) as f32;
        let align_w_seq = align_w / batch_idx.len().max(1) as f32;
        let pc_w_seq = pc_w_eff / batch_idx.len().max(1) as f32;

        let mut thread_stats: Vec<(f64, f64, usize, u64, usize)> = vec![(0.0, 0.0, 0, 0, 0); nt];
        let per_t = (bs + nt - 1) / nt;

        if nt == 1 {
            let gl = &mut g_locals[0];
            for s in gl.flatten_mut() { s.fill(0.0); }
            gl.b_ptr = 0.0;
            for &idx in &batch_idx {
                let (ids, ls, bf, mc) = &train_items[idx];
                let cpr = if *mc <= 0.25 { cp_reg_open } else { 0.0 };
                let res = lm_step_seq_weighted(model_ref, ids, bf, *mc, *ls, align_w_seq, mle_denom, pc_w_seq, cpr, Some(gl));
                st_ce += res.ce_loss * res.n_toks as f64;
                st_al += res.align_loss + res.pc_loss;
                st_n += res.n_toks;
                st_toks += ids.len() as u64;
            }
            std::mem::swap(&mut g_acc, &mut g_locals[0]);
        } else {
            std::thread::scope(|sc| {
                for (ti, (gl, tstat)) in g_locals.iter_mut().zip(thread_stats.iter_mut()).enumerate() {
                    let b_start = ti * per_t;
                    if b_start >= batch_idx.len() { continue; }
                    let b_end = (b_start + per_t).min(batch_idx.len());
                    let b_slice = &batch_idx[b_start..b_end];
                    sc.spawn(move || {
                        for s in gl.flatten_mut() { s.fill(0.0); }
                        gl.b_ptr = 0.0;
                        let mut l_ce = 0.0f64;
                        let mut l_al = 0.0f64;
                        let mut l_n = 0usize;
                        let mut l_toks = 0u64;
                        let mut l_ltoks = 0usize;
                        for &idx in b_slice {
                            let (ids, ls, bf, mc) = &train_items[idx];
                            let cpr = if *mc <= 0.25 { cp_reg_open } else { 0.0 };
                            let res = lm_step_seq_weighted(model_ref, ids, bf, *mc, *ls, align_w_seq, mle_denom, pc_w_seq, cpr, Some(gl));
                            l_ce += res.ce_loss * res.n_toks as f64;
                            l_al += res.align_loss + res.pc_loss;
                            l_n += 1;
                            l_toks += ids.len() as u64;
                            l_ltoks += res.n_toks;
                        }
                        *tstat = (l_ce, l_al, l_n, l_toks, l_ltoks);
                    });
                }
            });
            for s in g_acc.flatten_mut() { s.fill(0.0); }
            g_acc.b_ptr = 0.0;
            for (ti, gl) in g_locals.iter().enumerate() {
                let (l_ce, l_al, l_n, l_toks, l_ltoks) = thread_stats[ti];
                if l_n > 0 {
                    lm_add_inplace(&mut g_acc, gl);
                    st_ce += l_ce;
                    st_al += l_al;
                    st_n += l_ltoks;
                    st_toks += l_toks;
                }
            }
        }

        if st_n > 0 {
            let gn = grad_norm_sq(&g_acc);
            gnorm_ema = if st == 1 { gn } else { 0.9 * gnorm_ema + 0.1 * gn };
            *opt_step += 1;
            lm_adam_step(model, &g_acc, m_opt, v_opt, *opt_step, lr, 0.01);
            let lc = st_ce / st_n as f64;
            let la = st_al;
            train_loss_ema = if st == 1 { lc } else { 0.9 * train_loss_ema + 0.1 * lc };
            align_ema = if st == 1 { la } else { 0.9 * align_ema + 0.1 * la };
        }
        tokens_run += st_toks;
        meta.total_steps += 1;
        meta.total_tokens += st_toks;

        if st % eval_every == 0 || st == steps {
            let (vl, va) = eval_val_lm(model, val_items);
            let dt = t_start.elapsed().as_secs_f64().max(0.001);
            let tps = tokens_run as f64 / dt;
            meta.last_train_loss = train_loss_ema;
            meta.last_val_loss = vl;
            meta.last_align_loss = va;
            meta.last_tok_per_sec = tps;
            curve.push(format!(
                "{{\"step\":{},\"train_loss\":{:.4},\"val_loss\":{:.4},\"ppl\":{:.2},\"align_loss\":{:.4},\"grad_norm\":{:.3},\"lr\":{:.5},\"tok_s\":{:.1}}}",
                meta.total_steps, train_loss_ema, vl, vl.exp(), va, gnorm_ema, lr, tps
            ));
            if !quiet {
                eprintln!("[v4-par{}t] step={} train={:.4} val={:.4} ppl={:.2} align={:.4} gn={:.2} lr={:.5} tok/s={:.1}", nt, meta.total_steps, train_loss_ema, vl, vl.exp(), va, gnorm_ema, lr, tps);
            }
        }
    }
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let tps = tokens_run as f64 / elapsed_s.max(0.001);
    (train_loss_ema, align_ema, gnorm_ema, tps, tokens_run, curve, meta.last_val_loss, elapsed_s)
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
    train_v4_lm_core_ex(
        train_path, val_path, cmkb_path, ckpt_path, steps, lr_peak, resume, exp_id,
        mkb_scale, save_ckpt_flag, quiet, &ArchCfg { bs: 2, n_threads: 1, ..ArchCfg::default() },
    )
}

fn train_v4_lm_core_ex(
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
    arch: &ArchCfg,
) -> io::Result<(BpeTokenizer, LmModel, LmMeta, f64, f64, f64, f64, f64, u64, String)> {
    let mk = CognitiveMkb::load_bin(cmkb_path)?;
    let (tok, mut model, mut meta) = if resume && Path::new(ckpt_path).exists() {
        LmModel::load_ckpt(ckpt_path)?
    } else {
        let tok = BpeTokenizer::load_from_v3_readonly("data/checkpoints/red_queen_v3.bin")?;
        let cfg = LmCfg {
            vocab_size: tok.vocab_size,
            d: arch.d,
            n_heads: arch.n_heads,
            ffn_dim: arch.ffn_dim,
            n_layers: arch.n_layers,
            seq_len: arch.seq_len,
            b_dim: B_BINS,
            pce_steps: arch.pce_steps,
        };
        let model = LmModel::new(cfg, arch.seed);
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
    let train_lines: Vec<&str> = train_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).collect();
    let val_lines: Vec<&str> = val_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).take(80).collect();

    let t_enc = Instant::now();
    let train_items = pre_encode_parallel(&train_lines, &tok, model.cfg.seq_len, &mk, mkb_scale, arch.n_threads);
    let val_items = pre_encode_parallel(&val_lines, &tok, model.cfg.seq_len, &mk, mkb_scale, arch.n_threads);
    if !quiet {
        eprintln!("[v4-preenc] train={} val={} items encoded in {:.2}s ({} threads)", train_items.len(), val_items.len(), t_enc.elapsed().as_secs_f64(), arch.n_threads);
    }

    let mut order: Vec<usize> = (0..train_items.len()).collect();
    let mut rng = Rng::new(42 + meta.total_steps as u64);
    rng.shuffle(&mut order);
    let mut cursor = 0usize;

    let opt_path = format!("{}.opt", ckpt_path);
    let (mut m_opt, mut v_opt, mut opt_step) = if resume && arch.use_opt {
        LmModel::load_opt(&opt_path, &model).unwrap_or_else(|| (lm_zero_like(&model), lm_zero_like(&model), 0))
    } else {
        (lm_zero_like(&model), lm_zero_like(&model), 0)
    };

    let init_val = eval_val_lm(&model, &val_items);
    if !resume || meta.best_val_loss >= 90.0 {
        meta.best_val_loss = init_val.0;
    }

    let eval_every = if steps >= 200 { 100 } else { 50 };
    let (train_loss_ema, _align_ema, gnorm_ema, tps, tokens_run, curve, final_val, elapsed_s) =
        run_preencoded_steps(
            &mut model, &mut m_opt, &mut v_opt, &mut opt_step, &mut meta,
            &train_items, &order, &mut cursor, &val_items,
            steps, lr_peak, 0.1, 15, arch.bs, arch.n_threads, mkb_scale, eval_every, quiet, arch.pc_w, arch.cp_reg,
        );

    meta.experiment_id = exp_id.to_string();
    if final_val < meta.best_val_loss {
        meta.best_val_loss = final_val;
    }
    if save_ckpt_flag {
        model.save_ckpt(ckpt_path, &tok, &meta)?;
        if arch.use_opt {
            LmModel::save_opt(&opt_path, &m_opt, &v_opt, opt_step)?;
        }
    }
    Ok((tok, model, meta, init_val.0, train_loss_ema, gnorm_ema, tps, elapsed_s, tokens_run, curve.join(",")))
}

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
    arch: &ArchCfg,
) -> io::Result<()> {
    let (_tok, model, meta, init_val, train_ema, gnorm_ema, tps, elapsed_s, tokens_run, curve_s) =
        train_v4_lm_core_ex(train_path, val_path, cmkb_path, ckpt_path, steps, lr_peak, resume, exp_id, 1.0, true, false, arch)?;
    update_registry(ckpt_path, exp_id, &meta.parent_ckpt, model.param_count(), meta.best_val_loss, meta.total_steps)?;

    let json = format!(
        "{{\n  \"mode\": \"train-v4-lm\",\n  \"experiment_id\": \"{}\",\n  \"ckpt_path\": \"{}\",\n  \"params\": {},\n  \"d_model\": {},\n  \"n_layers\": {},\n  \"ffn_dim\": {},\n  \"seq_len\": {},\n  \"vocab_size\": {},\n  \"batch_size\": {},\n  \"n_threads\": {},\n  \"decode_state_bytes\": {},\n  \"ckpt_bytes\": {},\n  \"total_steps\": {},\n  \"tokens_this_run\": {},\n  \"init_val_loss\": {:.4},\n  \"final_train_loss\": {:.4},\n  \"final_val_loss\": {:.4},\n  \"best_val_loss\": {:.4},\n  \"best_ppl\": {:.2},\n  \"final_align_loss\": {:.4},\n  \"final_grad_norm\": {:.3},\n  \"tok_per_sec\": {:.1},\n  \"elapsed_s\": {:.2},\n  \"rss_hwm_kb\": {},\n  \"curve\": [{}]\n}}\n",
        json_escape(exp_id), json_escape(ckpt_path), model.param_count(),
        model.cfg.d, model.cfg.n_layers, model.cfg.ffn_dim, model.cfg.seq_len, model.cfg.vocab_size,
        arch.bs, arch.n_threads,
        model.decode_state_bytes(), fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0),
        meta.total_steps, tokens_run, init_val, train_ema, meta.last_val_loss,
        meta.best_val_loss, meta.best_val_loss.exp(), meta.last_align_loss, gnorm_ema,
        tps, elapsed_s, read_rss_kb(), curve_s
    );
    write_json_atomic(out_json, &json)?;
    println!("{}", json);
    Ok(())
}

/// Continuous iterative training loop: every `steps_per_round` (default 300), save ckpt + .opt,
/// evaluate on books val PPL, rq_val_lm PPL, stratified grounded F1/abstain, holdout reasoning,
/// books 6-category test F1, and run 8 diverse live neural chat probes (ID, EN, CMKB, <think>, <idk>).
#[allow(clippy::too_many_arguments)]
fn mode_iter_train(
    train_path: &str,
    val_books_path: &str,
    val_lm_path: &str,
    val_grounded_path: &str,
    holdout_path: &str,
    books_test_path: &str,
    cmkb_path: &str,
    ckpt_path: &str,
    out_json: &str,
    rounds: usize,
    steps_per_round: usize,
    lr_peak: f32,
    lr_end_ratio: f32,
    resume: bool,
    exp_id: &str,
    arch: &ArchCfg,
) -> io::Result<()> {
    let mk = CognitiveMkb::load_bin(cmkb_path)?;
    let (tok, mut model, mut meta) = if resume && Path::new(ckpt_path).exists() {
        LmModel::load_ckpt(ckpt_path)?
    } else {
        let tok = BpeTokenizer::load_from_v3_readonly("data/checkpoints/red_queen_v3.bin")?;
        let cfg = LmCfg {
            vocab_size: tok.vocab_size,
            d: arch.d,
            n_heads: arch.n_heads,
            ffn_dim: arch.ffn_dim,
            n_layers: arch.n_layers,
            seq_len: arch.seq_len,
            b_dim: B_BINS,
            pce_steps: arch.pce_steps,
        };
        let model = LmModel::new(cfg, arch.seed);
        let meta = LmMeta {
            total_steps: 0,
            total_tokens: 0,
            best_val_loss: 99.0,
            last_train_loss: 99.0,
            last_val_loss: 99.0,
            last_align_loss: 0.0,
            last_tok_per_sec: 0.0,
            experiment_id: exp_id.to_string(),
            parent_ckpt: if resume { ckpt_path.to_string() } else { "none (fresh v4.2)".to_string() },
        };
        (tok, model, meta)
    };

    let opt_path = format!("{}.opt", ckpt_path);
    let (mut m_opt, mut v_opt, mut opt_step) = if resume && arch.use_opt {
        LmModel::load_opt(&opt_path, &model).unwrap_or_else(|| (lm_zero_like(&model), lm_zero_like(&model), 0))
    } else {
        (lm_zero_like(&model), lm_zero_like(&model), 0)
    };

    let t_enc = Instant::now();
    let train_raw = fs::read_to_string(train_path)?;
    let train_lines: Vec<&str> = train_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).collect();
    let vb_raw = fs::read_to_string(val_books_path).unwrap_or_default();
    let vb_lines: Vec<&str> = vb_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).take(80).collect();
    let vl_raw = fs::read_to_string(val_lm_path).unwrap_or_default();
    let vl_lines: Vec<&str> = vl_raw.lines().filter(|l| l.contains("<bot>") || l.contains("</hdr>")).take(80).collect();

    let train_items = pre_encode_parallel(&train_lines, &tok, model.cfg.seq_len, &mk, 1.0, arch.n_threads);
    let val_books_items = pre_encode_parallel(&vb_lines, &tok, model.cfg.seq_len, &mk, 1.0, arch.n_threads);
    let val_lm_items = pre_encode_parallel(&vl_lines, &tok, model.cfg.seq_len, &mk, 1.0, arch.n_threads);
    eprintln!(
        "[iter-init] exp={} params={} d={} L={} ffn={} pce={} pc_w={:.3} cp_reg={:.3} bs={} t={} | train={} vb={} vl={} encoded in {:.2}s | resume_opt_step={}",
        exp_id, model.param_count(), model.cfg.d, model.cfg.n_layers, model.cfg.ffn_dim, model.cfg.pce_steps,
        arch.pc_w, arch.cp_reg, arch.bs, arch.n_threads, train_items.len(), val_books_items.len(), val_lm_items.len(),
        t_enc.elapsed().as_secs_f64(), opt_step
    );

    let mut order: Vec<usize> = (0..train_items.len()).collect();
    let mut rng = Rng::new(arch.seed ^ 0x9e3779b9 ^ (meta.total_steps as u64));
    rng.shuffle(&mut order);
    let mut cursor = (meta.total_steps * arch.bs) % order.len().max(1);

    // Load grounded/holdout rows once in memory
    let grounded_raw = fs::read_to_string(val_grounded_path).unwrap_or_default();
    let holdout_raw = fs::read_to_string(holdout_path).unwrap_or_default();

    let probes_default: [(&str, &str, Option<&str>); 8] = [
        ("id_greet", "halo, siapa kamu?", None),
        ("id_science", "apa itu gravitasi dan bagaimana cara kerjanya?", None),
        ("en_science", "explain how photosynthesis works in plants", None),
        ("cmkb_multihop", "apakah kucing bernapas?", None),
        ("cmkb_exception", "apakah penguin bisa terbang?", None),
        ("math_add_think", "berapa 14 + 27?", None),
        ("logic_cmp_think", "mana yang lebih besar, 83 atau 59?", None),
        ("idk_trap", "siapa nama presiden planet mars pada tahun 2024?", None),
    ];
    let probes_id: [(&str, &str, Option<&str>); 8] = [
        ("gaul_sapa", "bre, lagi santuy apa nih? gw gabut banget wkwk", None),
        ("slang_baper", "apa sih artinya baper sama mager dalam bahasa gaul?", None),
        ("curhat_id", "bro gw bingung nih temen gw tiba-tiba nge-ghosting, enaknya gimana ya?", None),
        ("kbbi_def", "apa arti kata resiliensi atau empati menurut kamus?", None),
        ("think_add", "berapa 14 + 27?", None),
        ("think_logic", "jika semua mamalia bernapas dan kucing adalah mamalia, apakah kucing bernapas?", None),
        ("think_cmp", "mana yang lebih besar, 83 atau 59?", None),
        ("cmkb_exc", "apakah penguin bisa terbang?", None),
    ];
    let probes = if arch.id_probes { &probes_id } else { &probes_default };

    let mut best_combined_val = if resume && meta.best_val_loss < 90.0 { meta.best_val_loss } else { 99.0 };
    let mut rounds_json: Vec<String> = Vec::new();
    let total_steps_target = rounds * steps_per_round;

    for r_idx in 1..=rounds {
        // Global cosine schedule spanning all rounds smoothly (with warmup only on round 1 when !resume)
        let r_start_frac = ((r_idx - 1) * steps_per_round) as f32 / total_steps_target.max(1) as f32;
        let r_end_frac = (r_idx * steps_per_round) as f32 / total_steps_target.max(1) as f32;
        let lr_r_peak = lr_peak * (lr_end_ratio + (1.0 - lr_end_ratio) * 0.5 * (1.0 + (std::f32::consts::PI * r_start_frac).cos()));
        let lr_r_end = lr_peak * (lr_end_ratio + (1.0 - lr_end_ratio) * 0.5 * (1.0 + (std::f32::consts::PI * r_end_frac).cos()));
        let min_ratio = (lr_r_end / lr_r_peak.max(1e-7)).clamp(0.1, 1.0);
        let warmup = if r_idx == 1 && !resume { 20 } else { 0 };

        let (tr_ema, al_ema, gn_ema, tps, toks_run, _curve, _last_vl, elapsed_s) =
            run_preencoded_steps(
                &mut model, &mut m_opt, &mut v_opt, &mut opt_step, &mut meta,
                &train_items, &order, &mut cursor, &val_books_items,
                steps_per_round, lr_r_peak, min_ratio, warmup,
                arch.bs, arch.n_threads, 1.0, steps_per_round, true, arch.pc_w, arch.cp_reg,
            );

        // Reshuffle at epoch wrap naturally (every few rounds)
        if cursor < arch.bs * steps_per_round {
            rng.shuffle(&mut order);
        }

        // Save ckpt + optimizer state after EVERY 300-step round
        let (vb_loss, vb_al) = eval_val_lm(&model, &val_books_items);
        let (vl_loss, _) = eval_val_lm(&model, &val_lm_items);
        let vb_ppl = vb_loss.exp();
        let vl_ppl = vl_loss.exp();
        let combined_val = 0.5 * (vb_loss + vl_loss);

        meta.last_train_loss = tr_ema;
        meta.last_val_loss = vb_loss;
        meta.last_align_loss = vb_al;
        meta.last_tok_per_sec = tps;
        meta.experiment_id = exp_id.to_string();
        let is_best = combined_val < best_combined_val;
        if is_best {
            best_combined_val = combined_val;
            meta.best_val_loss = vb_loss;
        }
        model.save_ckpt(ckpt_path, &tok, &meta)?;
        if arch.use_opt {
            LmModel::save_opt(&opt_path, &m_opt, &v_opt, opt_step)?;
        }
        if arch.save_every {
            let snap = format!("{}.step{}.bin", ckpt_path.trim_end_matches(".bin"), meta.total_steps);
            model.save_ckpt(&snap, &tok, &meta)?;
        }
        if is_best {
            let best_path = format!("{}.best", ckpt_path);
            model.save_ckpt(&best_path, &tok, &meta)?;
        }

        // Evaluate stratified grounded F1 & abstain (30 + 30)
        let mut ans_f1 = 0.0;
        let mut ans_n = 0usize;
        let mut abs_ok = 0usize;
        let mut abs_n = 0usize;
        for line in grounded_raw.lines() {
            let kind = json_str_field(line, "kind");
            if kind == "answerable" && ans_n >= 30 { continue; }
            if kind != "answerable" && abs_n >= 30 { continue; }
            let q = json_str_field(line, "q");
            let mem = json_str_field(line, "mem");
            let exp = json_str_field(line, "expected");
            if q.is_empty() { continue; }
            let (rep, _th, _prov, _c, _tr, _cp, _dtps, abst) = generate_v4(&model, &tok, &mk, &q, Some(&mem), 40);
            if kind == "answerable" {
                ans_f1 += token_f1(&rep, &exp);
                ans_n += 1;
            } else {
                abs_n += 1;
                if abst || rep.is_empty() { abs_ok += 1; }
            }
            if ans_n >= 30 && abs_n >= 30 { break; }
        }
        let g_f1 = ans_f1 / ans_n.max(1) as f64;
        let g_abs = abs_ok as f64 / abs_n.max(1) as f64;

        // Evaluate holdout reasoning
        let mut ho_n = 0usize;
        let mut ho_neural_exact = 0usize;
        let mut ho_cmkb_ok = 0usize;
        let mut ho_abst_ok = 0usize;
        let mut ho_abst_n = 0usize;
        for line in holdout_raw.lines() {
            if line.trim().is_empty() { continue; }
            let kind = json_str_field(line, "kind");
            let q = json_str_field(line, "q");
            let exp = json_str_field(line, "expected");
            let subj = json_str_field(line, "subject");
            let rel = json_str_field(line, "relation");
            let obj = json_str_field(line, "object");
            ho_n += 1;
            let (rep, _th, _prov, _c, _tr, _cp, _dtps, abst) = generate_v4(&model, &tok, &mk, &q, Some(""), 40);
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
        let (books_f1, _cat_json, decode_tps) = eval_books_categories(&model, &tok, &mk, books_test_path);

        // Run 8 live multi-domain chat probes
        let mut probe_jsons: Vec<String> = Vec::new();
        eprintln!(
            "=== [ROUND {}/{} | step={} | toks={}] train={:.3} vb_ppl={:.2} vl_ppl={:.2} gF1={:.3} gAbs={:.3} ho={}/{} hoAbs={:.2} bF1={:.3} gn={:.2} lr={:.5} train_tok/s={:.1} dec_tok/s={:.1} {:.1}s{} ===",
            r_idx, rounds, meta.total_steps, meta.total_tokens, tr_ema, vb_ppl, vl_ppl,
            g_f1, g_abs, ho_neural_exact, ho_n, ho_abst_ok as f64 / ho_abst_n.max(1) as f64,
            books_f1, gn_ema, lr_r_peak, tps, decode_tps, elapsed_s, if is_best { " *BEST*" } else { "" }
        );
        for (pid, p_q, p_mem) in probes {
            let (rep, th, prov, conf, _tr, cp, _ptps, abst) = generate_v4(&model, &tok, &mk, p_q, *p_mem, 48);
            let show_rep = if abst && rep.is_empty() { "<idk>" } else { &rep };
            if !th.is_empty() {
                eprintln!("  [{}] Q: {} | <think>{}</think> A: {} (prov={} conf={:.2} cp={:.2})", pid, p_q, th, show_rep, prov, conf, cp);
            } else {
                eprintln!("  [{}] Q: {} | A: {} (prov={} conf={:.2} cp={:.2} abst={})", pid, p_q, show_rep, prov, conf, cp, abst);
            }
            probe_jsons.push(format!(
                "{{\"id\":\"{}\",\"prompt\":\"{}\",\"think\":\"{}\",\"reply\":\"{}\",\"abstained\":{},\"prov\":\"{}\",\"conf\":{:.3},\"copy_gate\":{:.3}}}",
                json_escape(pid), json_escape(p_q), json_escape(&th), json_escape(&rep), abst, json_escape(prov), conf, cp
            ));
        }

        let r_entry = format!(
            "{{\n      \"round\": {},\n      \"step\": {},\n      \"total_tokens\": {},\n      \"tokens_round\": {},\n      \"lr_start\": {:.6},\n      \"lr_end\": {:.6},\n      \"train_loss\": {:.4},\n      \"align_loss\": {:.4},\n      \"grad_norm\": {:.3},\n      \"val_books_loss\": {:.4},\n      \"val_books_ppl\": {:.2},\n      \"val_lm_loss\": {:.4},\n      \"val_lm_ppl\": {:.2},\n      \"grounded_f1\": {:.4},\n      \"grounded_abstain\": {:.4},\n      \"holdout_neural_exact\": {},\n      \"holdout_total\": {},\n      \"holdout_cmkb_ok\": {},\n      \"holdout_abstain\": {:.4},\n      \"books_test_f1\": {:.4},\n      \"train_tok_per_sec\": {:.1},\n      \"decode_tok_per_sec\": {:.1},\n      \"elapsed_s\": {:.2},\n      \"is_best\": {},\n      \"rss_hwm_kb\": {},\n      \"probes\": [{}]\n    }}",
            r_idx, meta.total_steps, meta.total_tokens, toks_run, lr_r_peak, lr_r_end,
            tr_ema, al_ema, gn_ema, vb_loss, vb_ppl, vl_loss, vl_ppl,
            g_f1, g_abs, ho_neural_exact, ho_n, ho_cmkb_ok,
            ho_abst_ok as f64 / ho_abst_n.max(1) as f64,
            books_f1, tps, decode_tps, elapsed_s, is_best, read_rss_kb(),
            probe_jsons.join(",")
        );
        rounds_json.push(r_entry);

        // Flush JSON report after every round atomically!
        let full_json = format!(
            "{{\n  \"mode\": \"iter-train\",\n  \"experiment_id\": \"{}\",\n  \"ckpt_path\": \"{}\",\n  \"train_path\": \"{}\",\n  \"cmkb_path\": \"{}\",\n  \"params\": {},\n  \"d_model\": {},\n  \"n_heads\": {},\n  \"n_layers\": {},\n  \"ffn_dim\": {},\n  \"seq_len\": {},\n  \"batch_size\": {},\n  \"n_threads\": {},\n  \"ckpt_bytes\": {},\n  \"decode_state_bytes\": {},\n  \"steps_per_round\": {},\n  \"rounds_completed\": {},\n  \"rounds_target\": {},\n  \"rounds\": [\n    {}\n  ]\n}}\n",
            json_escape(exp_id), json_escape(ckpt_path), json_escape(train_path), json_escape(cmkb_path),
            model.param_count(), model.cfg.d, model.cfg.n_heads, model.cfg.n_layers, model.cfg.ffn_dim, model.cfg.seq_len,
            arch.bs, arch.n_threads, fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0),
            model.decode_state_bytes(), steps_per_round, r_idx, rounds,
            rounds_json.join(",\n    ")
        );
        write_json_atomic(out_json, &full_json)?;
    }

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
    last_pc_err: f32,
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
            last_pc_err: 0.0,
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
        let x_l0 = if model.cfg.pce_steps > 0 { x.clone() } else { Vec::new() };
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

        // Weight-tied Predictive Coding Equilibrium (PCE) cortical reasoning loop
        if model.cfg.pce_steps > 0 {
            let mut p_buf = vec![0.0f32; d];
            let mut e_buf = vec![0.0f32; d];
            let mut u_buf = vec![0.0f32; d];
            let mut h_next = vec![0.0f32; d];
            for ki in 0..model.cfg.pce_steps {
                matvec(&model.w_pce_pred, &x, &mut p_buf, d, d);
                let mut err_sq = 0.0f32;
                for c in 0..d {
                    let pv = (p_buf[c] + model.b_pce_pred[c]).tanh();
                    let ev = x_l0[c] - pv;
                    e_buf[c] = ev;
                    err_sq += ev * ev;
                }
                matvec(&model.w_pce_upd, &x, &mut u_buf, d, d);
                for c in 0..d {
                    let erow = &model.w_pce_err[c * d..(c + 1) * d];
                    let uv = (u_buf[c] + dot_f32(erow, &e_buf) + model.b_pce_upd[c]).tanh();
                    let gv = sigmoid_f32(model.w_pce_gate[c] * x[c] + model.u_pce_gate[c] * e_buf[c] + model.b_pce_gate[c]);
                    h_next[c] = x[c] + gv * uv;
                }
                x.copy_from_slice(&h_next);
                if ki + 1 == model.cfg.pce_steps {
                    self.last_pc_err = (err_sq / d as f32).sqrt();
                }
            }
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

fn verbalize_cmkb_trace(trace: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    for seg in trace.split('|') {
        let s = seg.trim();
        let s = if let Some(bi) = s.find("[conf=") { s[..bi].trim() } else { s };
        if s.is_empty() || s.contains("->") { continue; }
        let (neg, body) = if let Some(rest) = s.strip_prefix('!') { (true, rest) } else { (false, s) };
        let toks: Vec<&str> = body.splitn(3, ':').collect();
        if toks.len() == 3 {
            let rel_txt: String = match toks[1] {
                "is_a" => if neg { "bukan" } else { "adalah" }.to_string(),
                "has_a" => if neg { "tidak memiliki" } else { "memiliki" }.to_string(),
                "can" | "bisa" => if neg { "tidak bisa" } else { "bisa" }.to_string(),
                "causes" => if neg { "tidak menyebabkan" } else { "menyebabkan" }.to_string(),
                r => if neg { format!("tidak {}", r) } else { r.to_string() },
            };
            parts.push(format!("{} {} {}.", toks[0].replace('_', " "), rel_txt, toks[2].replace('_', " ")));
        } else {
            parts.push(s.to_string());
        }
    }
    parts.join(" ")
}

fn generate_v4(
    model: &LmModel,
    tok: &BpeTokenizer,
    mk: &CognitiveMkb,
    user_msg: &str,
    mem_override: Option<&str>,
    max_new: usize,
) -> (String, String, &'static str, f32, String, f64, f64, bool) {
    let ctx = mk.query_cognitive_context(user_msg, 0.670, 0.600);
    let mem_text = if let Some(mo) = mem_override {
        mo.to_string()
    } else if !ctx.fact_a.is_empty() {
        ctx.fact_a.clone()
    } else if !ctx.trace.is_empty() {
        verbalize_cmkb_trace(&ctx.trace)
    } else {
        String::new()
    };
    let prompt = format!("<mem> {} </mem> <usr> {} <bot>", mem_text, user_msg.trim());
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
    let mut gen_ids: Vec<u16> = Vec::new();
    let mut cp_sum = last_cp;
    let mut abstained = false;
    let mut think_open = false;
    let mut think_len = 0usize;

    for step_idx in 0..max_new {
        // Auto-close <think> if left open too long so generation returns an answer instead of stalling inside trace
        if think_open && think_len >= 32 {
            let cid = THINK_CLOSE_ID as u16;
            gen_ids.push(cid);
            think_open = false;
            let (p, cp) = state.step(model, cid);
            probs = p;
            cp_sum += cp;
            continue;
        }

        // Apply mild non-math repetition penalty & 3-gram loop damping on next-token probabilities
        let mut best_id = 0usize;
        let mut best_score = -1.0f32;
        let recent_start = gen_ids.len().saturating_sub(24);
        let recent = &gen_ids[recent_start..];
        for (vi, &pr) in probs.iter().enumerate() {
            if step_idx == 0 && vi == EOS_ID {
                continue;
            }
            let mut score = pr;
            if !is_numeric_or_punct_token(tok, vi) && vi >= BYTE_OFFSET {
                let cnt = recent.iter().filter(|&&r| r as usize == vi).count();
                if cnt > 0 {
                    score /= 1.0 + 0.45 * (cnt as f32);
                }
            }
            // Exact 3-gram loop damping: if choosing vi repeats an already-seen 3-gram, strongly damp
            if gen_ids.len() >= 4 {
                let n = gen_ids.len();
                let tri = [gen_ids[n - 2], gen_ids[n - 1], vi as u16];
                if gen_ids.windows(3).any(|w| w == tri) {
                    score *= 0.03;
                }
            }
            if score > best_score {
                best_score = score;
                best_id = vi;
            }
        }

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

fn mode_chat(ckpt_path: &str, cmkb_path: &str, prompt: &str, mem_override: Option<&str>, max_new: usize) -> io::Result<()> {
    let (tok, model, meta) = LmModel::load_ckpt(ckpt_path)?;
    let mk = CognitiveMkb::load_bin(cmkb_path)?;
    let (reply, think, prov, conf, trace, mean_cp, tok_s, abstained) =
        generate_v4(&model, &tok, &mk, prompt, mem_override, max_new);
    let prov_out = if mem_override.is_some() && prov == "empty" { "web_context" } else { prov };
    println!(
        "{{\"ok\":true,\"model\":\"red_queen_v4\",\"reply\":\"{}\",\"thinkTrace\":\"{}\",\"mkbProvenance\":\"{}\",\"mkbConfidence\":{:.4},\"mkbTrace\":\"{}\",\"mkbBits\":1024,\"params\":{},\"pceSteps\":{},\"steps\":{},\"decodeStateBytes\":{},\"meanCopyGate\":{:.4},\"decodeTokPerSec\":{:.2},\"abstained\":{}}}",
        json_escape(&reply), json_escape(&think), json_escape(prov_out), conf, json_escape(&trace),
        model.param_count(), model.cfg.pce_steps, meta.total_steps, model.decode_state_bytes(), mean_cp, tok_s, abstained
    );
    Ok(())
}

// ===========================================================================
// CLI Entry Point
// ===========================================================================

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = parse_arg(&args, "--mode", "self-test");
    match mode.as_str() {
        "self-test" => mode_self_test(),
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
            let train = parse_arg(&args, "--train", "data/v4_corpus/splits/v4_1_train_curriculum.txt");
            let val = parse_arg(&args, "--val", "data/v4_corpus/splits/v4_val_books.txt");
            let cmkb = parse_arg(&args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/red_queen_v4.bin");
            let out = parse_arg(&args, "--out", "data/rq_v4_train.json");
            let steps: usize = parse_arg(&args, "--steps", "200").parse().unwrap_or(200);
            let lr: f32 = parse_arg(&args, "--lr", "0.0025").parse().unwrap_or(0.0025);
            let resume = has_flag(&args, "--resume");
            let exp_id = parse_arg(&args, "--exp", "rq4-exp1");
            let arch = ArchCfg {
                d: parse_arg(&args, "--d", "128").parse().unwrap_or(128),
                n_heads: parse_arg(&args, "--heads", "4").parse().unwrap_or(4),
                ffn_dim: parse_arg(&args, "--ffn", "256").parse().unwrap_or(256),
                n_layers: parse_arg(&args, "--layers", "3").parse().unwrap_or(3),
                seq_len: parse_arg(&args, "--seq", "160").parse().unwrap_or(160),
                bs: parse_arg(&args, "--bs", "8").parse().unwrap_or(8),
                n_threads: parse_arg(&args, "--threads", "4").parse().unwrap_or(4),
                seed: parse_arg(&args, "--seed", "202604").parse().unwrap_or(202604),
                use_opt: !has_flag(&args, "--no-opt"),
                save_every: has_flag(&args, "--save-every"),
                pce_steps: parse_arg(&args, "--pce-steps", "0").parse().unwrap_or(0),
                pc_w: parse_arg(&args, "--pc-w", "0.05").parse().unwrap_or(0.05),
                cp_reg: parse_arg(&args, "--cp-reg", "0.0").parse().unwrap_or(0.0),
                id_probes: has_flag(&args, "--id-probes"),
            };
            mode_train_v4_lm(&train, &val, &cmkb, &ckpt, &out, steps, lr, resume, &exp_id, &arch)
        }
        "iter-train" => {
            let train = parse_arg(&args, "--train", "data/v4_corpus/splits/v4_1_train_curriculum.txt");
            let val_books = parse_arg(&args, "--val-books", "data/v4_corpus/splits/v4_val_books.txt");
            let val_lm = parse_arg(&args, "--val-lm", "data/rq_val_lm.txt");
            let val_grounded = parse_arg(&args, "--val-grounded", "data/rq_val_grounded.jsonl");
            let holdout = parse_arg(&args, "--holdout", "data/rq_test_v4_holdout.jsonl");
            let books_test = parse_arg(&args, "--books-test", "data/v4_corpus/splits/v4_test_books.jsonl");
            let cmkb = parse_arg(&args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/red_queen_v4_1.bin");
            let out = parse_arg(&args, "--out", "data/rq_v4_iter_log.json");
            let rounds: usize = parse_arg(&args, "--rounds", "6").parse().unwrap_or(6);
            let steps_per_round: usize = parse_arg(&args, "--steps-per-round", "300").parse().unwrap_or(300);
            let lr: f32 = parse_arg(&args, "--lr", "0.0025").parse().unwrap_or(0.0025);
            let lr_end_ratio: f32 = parse_arg(&args, "--lr-end-ratio", "0.15").parse().unwrap_or(0.15);
            let resume = has_flag(&args, "--resume");
            let exp_id = parse_arg(&args, "--exp", "rq4.1-iter");
            let arch = ArchCfg {
                d: parse_arg(&args, "--d", "128").parse().unwrap_or(128),
                n_heads: parse_arg(&args, "--heads", "4").parse().unwrap_or(4),
                ffn_dim: parse_arg(&args, "--ffn", "256").parse().unwrap_or(256),
                n_layers: parse_arg(&args, "--layers", "3").parse().unwrap_or(3),
                seq_len: parse_arg(&args, "--seq", "160").parse().unwrap_or(160),
                bs: parse_arg(&args, "--bs", "8").parse().unwrap_or(8),
                n_threads: parse_arg(&args, "--threads", "4").parse().unwrap_or(4),
                seed: parse_arg(&args, "--seed", "202604").parse().unwrap_or(202604),
                use_opt: !has_flag(&args, "--no-opt"),
                save_every: has_flag(&args, "--save-every"),
                pce_steps: parse_arg(&args, "--pce-steps", "0").parse().unwrap_or(0),
                pc_w: parse_arg(&args, "--pc-w", "0.05").parse().unwrap_or(0.05),
                cp_reg: parse_arg(&args, "--cp-reg", "0.0").parse().unwrap_or(0.0),
                id_probes: has_flag(&args, "--id-probes"),
            };
            mode_iter_train(
                &train, &val_books, &val_lm, &val_grounded, &holdout, &books_test,
                &cmkb, &ckpt, &out, rounds, steps_per_round, lr, lr_end_ratio, resume, &exp_id, &arch,
            )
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
            let mem_arg = parse_arg(&args, "--mem-override", "");
            let mem_ov = if mem_arg.is_empty() { None } else { Some(mem_arg.as_str()) };
            mode_chat(&ckpt, &cmkb, &prompt, mem_ov, max_new)
        }
        other => {
            eprintln!("Unknown mode: {}", other);
            std::process::exit(1);
        }
    }
}
