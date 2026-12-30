// ============================================================================
// Rq-V.0.5 (Red Queen v5.2 Engine) — 11.02M Hybrid Non-Transformer/Transformer
// ============================================================================
// Synthesis of 2025-2026 frontier efficient architectures (pure Rust std + AVX2/FMA):
//   1. Engram Multi-Scale N-Gram Hash Memory (O(1) lookup, 8192x224 bigram+trigram,
//      3.79M params fused via context-aware sigmoid gate)
//   2. 3:1 Vector-Gated DeltaNet (RWKV-7 "Goose" per-channel vector decay +
//      Gated DeltaNet error-correcting rule) + RoPE Sliding-Window Attention
//   3. Looped Recurrent Depth Core (MELT/Ouro-inspired 2-pass shared core on
//      middle reasoning layers with learned sigmoid blend gate -> 6 effective layers)
//   4. 6-Expert Sparse Micro-MoE SwiGLU FFN (top-2 active per token) with
//      DeepSeek-V3 auxiliary-loss-free router bias load balancing
//   5. True O(1) Incremental Stateful Decoding (`DecodeState`, parity-checked)
//   6. Batched 4-Token AVX2+FMA GEMM + Zero-Alloc Worker Gradient Accumulation
//   7. Native Thinking Mode (<think>...</think> -> clean response) + CMKB FiLM
// ============================================================================

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use mkb_lab_core::cognitive_mkb::CognitiveMkb;

const MAGIC_V5: &[u8; 4] = b"RQV5";
const MAGIC_OPT_V5: &[u8; 4] = b"R5OP";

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

const B_BINS: usize = 64; // Pooled 1024-bit CMKB signature dimension
const N_EXPERTS: usize = 6;
const TOP_K_EXP: usize = 2;
const CONV_K: usize = 3;

// ============================================================================
// SIMD (AVX2 + FMA) & Batched Tensor Kernels
// ============================================================================

fn has_avx2_fma() -> bool {
    static DET: OnceLock<bool> = OnceLock::new();
    *DET.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(pa.add(i));
        let vb0 = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        let va1 = _mm256_loadu_ps(pa.add(i + 8));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let va = _mm256_loadu_ps(pa.add(i));
        let vb = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let sum8 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum8, 1);
    let lo = _mm256_castps256_ps128(sum8);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum4);
    let sums = _mm_add_ps(sum4, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut s = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        s += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_row_avx2(
    w: *const f32,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    cols: usize,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut c = 0usize;
    while c + 8 <= cols {
        let vw = _mm256_loadu_ps(w.add(c));
        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0.add(c)), a0);
        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1.add(c)), a1);
        a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2.add(c)), a2);
        a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3.add(c)), a3);
        c += 8;
    }
    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)))
    }
    let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
    while c < cols {
        let wv = *w.add(c);
        s0 += wv * *x0.add(c);
        s1 += wv * *x1.add(c);
        s2 += wv * *x2.add(c);
        s3 += wv * *x3.add(c);
        c += 1;
    }
    (s0, s1, s2, s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], x: &[f32], alpha: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let va = _mm256_set1_ps(alpha);
    let pd = dst.as_mut_ptr();
    let px = x.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_loadu_ps(pd.add(i));
        let d1 = _mm256_loadu_ps(pd.add(i + 8));
        _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(va, _mm256_loadu_ps(px.add(i)), d0));
        _mm256_storeu_ps(pd.add(i + 8), _mm256_fmadd_ps(va, _mm256_loadu_ps(px.add(i + 8)), d1));
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(pd.add(i));
        _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(va, _mm256_loadu_ps(px.add(i)), d0));
        i += 8;
    }
    while i < n {
        *pd.add(i) += alpha * *px.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy4_row_avx2(
    dw: *mut f32,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    g0: f32,
    g1: f32,
    g2: f32,
    g3: f32,
    cols: usize,
) {
    use std::arch::x86_64::*;
    let vg0 = _mm256_set1_ps(g0);
    let vg1 = _mm256_set1_ps(g1);
    let vg2 = _mm256_set1_ps(g2);
    let vg3 = _mm256_set1_ps(g3);
    let mut c = 0usize;
    while c + 8 <= cols {
        let mut acc = _mm256_loadu_ps(dw.add(c));
        acc = _mm256_fmadd_ps(vg0, _mm256_loadu_ps(x0.add(c)), acc);
        acc = _mm256_fmadd_ps(vg1, _mm256_loadu_ps(x1.add(c)), acc);
        acc = _mm256_fmadd_ps(vg2, _mm256_loadu_ps(x2.add(c)), acc);
        acc = _mm256_fmadd_ps(vg3, _mm256_loadu_ps(x3.add(c)), acc);
        _mm256_storeu_ps(dw.add(c), acc);
        c += 8;
    }
    while c < cols {
        *dw.add(c) += g0 * *x0.add(c) + g1 * *x1.add(c) + g2 * *x2.add(c) + g3 * *x3.add(c);
        c += 1;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe { return dot_f32_avx2(a, b); }
    }
    let n = a.len();
    let mut s = 0.0f32;
    for i in 0..n { s += a[i] * b[i]; }
    s
}

#[inline]
fn axpy_f32(dst: &mut [f32], x: &[f32], alpha: f32) {
    if alpha == 0.0 { return; }
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe { axpy_f32_avx2(dst, x, alpha); return; }
    }
    for i in 0..dst.len() { dst[i] += alpha * x[i]; }
}

#[inline]
fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        out[r] = dot_f32(&w[r * cols..(r + 1) * cols], x);
    }
}

#[inline]
fn matvec_add(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        out[r] += dot_f32(&w[r * cols..(r + 1) * cols], x);
    }
}

#[inline]
fn matvec_add_t(w: &[f32], dy: &[f32], dx: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let g = dy[r];
        if g != 0.0 {
            axpy_f32(dx, &w[r * cols..(r + 1) * cols], g);
        }
    }
}

#[inline]
fn outer_add(dw: &mut [f32], dy: &[f32], x: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let g = dy[r];
        if g != 0.0 {
            axpy_f32(&mut dw[r * cols..(r + 1) * cols], x, g);
        }
    }
}

/// Batched 4-token matrix multiply: Y[t, r] = sum_c W[r, c] * X[t, c]
fn matmul_nt_batch(w: &[f32], x: &[f32], out: &mut [f32], t_len: usize, rows: usize, cols: usize) {
    let mut t = 0usize;
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            while t + 4 <= t_len {
                let x0 = x.as_ptr().add(t * cols);
                let x1 = x.as_ptr().add((t + 1) * cols);
                let x2 = x.as_ptr().add((t + 2) * cols);
                let x3 = x.as_ptr().add((t + 3) * cols);
                let y0 = out.as_mut_ptr().add(t * rows);
                let y1 = out.as_mut_ptr().add((t + 1) * rows);
                let y2 = out.as_mut_ptr().add((t + 2) * rows);
                let y3 = out.as_mut_ptr().add((t + 3) * rows);
                for r in 0..rows {
                    let (v0, v1, v2, v3) = dot4_row_avx2(w.as_ptr().add(r * cols), x0, x1, x2, x3, cols);
                    *y0.add(r) = v0;
                    *y1.add(r) = v1;
                    *y2.add(r) = v2;
                    *y3.add(r) = v3;
                }
                t += 4;
            }
        }
    }
    while t < t_len {
        matvec(w, &x[t * cols..(t + 1) * cols], &mut out[t * rows..(t + 1) * rows], rows, cols);
        t += 1;
    }
}

/// Batched Y[t, r] += sum_c W[r, c] * X[t, c]
fn matmul_nt_add_batch(w: &[f32], x: &[f32], out: &mut [f32], t_len: usize, rows: usize, cols: usize) {
    let mut t = 0usize;
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            while t + 4 <= t_len {
                let x0 = x.as_ptr().add(t * cols);
                let x1 = x.as_ptr().add((t + 1) * cols);
                let x2 = x.as_ptr().add((t + 2) * cols);
                let x3 = x.as_ptr().add((t + 3) * cols);
                let y0 = out.as_mut_ptr().add(t * rows);
                let y1 = out.as_mut_ptr().add((t + 1) * rows);
                let y2 = out.as_mut_ptr().add((t + 2) * rows);
                let y3 = out.as_mut_ptr().add((t + 3) * rows);
                for r in 0..rows {
                    let (v0, v1, v2, v3) = dot4_row_avx2(w.as_ptr().add(r * cols), x0, x1, x2, x3, cols);
                    *y0.add(r) += v0;
                    *y1.add(r) += v1;
                    *y2.add(r) += v2;
                    *y3.add(r) += v3;
                }
                t += 4;
            }
        }
    }
    while t < t_len {
        matvec_add(w, &x[t * cols..(t + 1) * cols], &mut out[t * rows..(t + 1) * rows], rows, cols);
        t += 1;
    }
}

/// Batched dW[r, c] += sum_t dY[t, r] * X[t, c]
fn outer_add_batch(dw: &mut [f32], dy: &[f32], x: &[f32], t_len: usize, rows: usize, cols: usize) {
    let mut t = 0usize;
    if has_avx2_fma() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            while t + 4 <= t_len {
                let x0 = x.as_ptr().add(t * cols);
                let x1 = x.as_ptr().add((t + 1) * cols);
                let x2 = x.as_ptr().add((t + 2) * cols);
                let x3 = x.as_ptr().add((t + 3) * cols);
                let dy0 = dy.as_ptr().add(t * rows);
                let dy1 = dy.as_ptr().add((t + 1) * rows);
                let dy2 = dy.as_ptr().add((t + 2) * rows);
                let dy3 = dy.as_ptr().add((t + 3) * rows);
                for r in 0..rows {
                    let g0 = *dy0.add(r);
                    let g1 = *dy1.add(r);
                    let g2 = *dy2.add(r);
                    let g3 = *dy3.add(r);
                    if g0 != 0.0 || g1 != 0.0 || g2 != 0.0 || g3 != 0.0 {
                        axpy4_row_avx2(dw.as_mut_ptr().add(r * cols), x0, x1, x2, x3, g0, g1, g2, g3, cols);
                    }
                }
                t += 4;
            }
        }
    }
    while t < t_len {
        outer_add(dw, &dy[t * rows..(t + 1) * rows], &x[t * cols..(t + 1) * cols], rows, cols);
        t += 1;
    }
}

/// Batched dX[t, c] += sum_r dY[t, r] * W[r, c]
fn matmul_add_t_batch(w: &[f32], dy: &[f32], dx: &mut [f32], t_len: usize, rows: usize, cols: usize) {
    for t in 0..t_len {
        matvec_add_t(w, &dy[t * rows..(t + 1) * rows], &mut dx[t * cols..(t + 1) * cols], rows, cols);
    }
}

// ============================================================================
// Utilities & Deterministic RNG
// ============================================================================

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15)) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    #[inline]
    fn normal(&mut self, std: f32) -> f32 {
        let u1 = (self.next_f32()).max(1e-6);
        let u2 = self.next_f32();
        std * (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp()) }
#[inline]
fn silu(x: f32) -> f32 { x * sigmoid(x) }
#[inline]
fn silu_grad(x: f32) -> f32 {
    let s = sigmoid(x);
    s + x * s * (1.0 - s)
}

#[inline]
fn rmsnorm_fwd(x: &[f32], g: &[f32], out: &mut [f32]) -> f32 {
    let d = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / d as f32 + 1e-5).sqrt();
    for i in 0..d { out[i] = x[i] * inv * g[i]; }
    inv
}

#[inline]
fn rmsnorm_bwd(x: &[f32], g: &[f32], inv: f32, dy: &[f32], dx: &mut [f32], dg: &mut [f32]) {
    let d = x.len();
    let mut dot = 0.0f32;
    for i in 0..d {
        let xh = x[i] * inv;
        dg[i] += dy[i] * xh;
        dot += dy[i] * g[i] * xh;
    }
    let mean_dot = dot / d as f32;
    for i in 0..d {
        dx[i] += inv * (dy[i] * g[i] - x[i] * inv * mean_dot);
    }
}

#[inline]
fn engram_hash_pair(prev: usize, cur: usize, buckets: usize) -> usize {
    let mut h = (prev as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (cur as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 30;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    (h as usize) % buckets
}

#[inline]
fn engram_hash_tri(p2: usize, p1: usize, cur: usize, buckets: usize) -> usize {
    let mut h = (p2 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (p1 as u64).wrapping_mul(0xA076_1D64_78BD_642F)
        ^ (cur as u64).wrapping_mul(0xE703_7ED1_A0B4_28DB);
    h ^= h >> 31;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    (h as usize) % buckets
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn parse_arg(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() { return args[i + 1].clone(); }
    }
    default.to_string()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn pool_code_to_features(code: &[u64], bins: usize) -> Vec<f32> {
    let total_bits = code.len() * 64;
    let mut out = vec![0.0f32; bins];
    if total_bits == 0 { return out; }
    let per_bin = (total_bits / bins).max(1);
    for i in 0..bins {
        let mut ones = 0u32;
        for b in (i * per_bin)..((i + 1) * per_bin).min(total_bits) {
            let w = b / 64;
            let bit = b % 64;
            if ((code[w] >> bit) & 1) != 0 { ones += 1; }
        }
        out[i] = (ones as f32 / per_bin as f32) * 2.0 - 1.0;
    }
    out
}

fn get_rss_hwm_kb() -> u64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    return tok.parse::<u64>().unwrap_or(0);
                }
            }
        }
    }
    0
}

// ============================================================================
// Indonesian 4,096-token Subword Byte-BPE Tokenizer (0 <unk>)
// ============================================================================

#[derive(Clone)]
struct Bpe4k {
    vocab_size: usize,
    merges: Vec<(u16, u16, u16)>,
    merge_rank: HashMap<(u16, u16), (usize, u16)>,
    tok_bytes: Vec<Vec<u8>>,
}

impl Bpe4k {
    fn from_merges(vocab_size: usize, merges: Vec<(u16, u16, u16)>) -> Self {
        let mut merge_rank = HashMap::with_capacity(merges.len());
        let mut tok_bytes = Vec::with_capacity(vocab_size);
        for s in SPECIALS { tok_bytes.push(s.as_bytes().to_vec()); }
        for b in 0..=255u8 { tok_bytes.push(vec![b]); }
        for (idx, &(a, b, nid)) in merges.iter().enumerate() {
            merge_rank.insert((a, b), (idx, nid));
            let mut merged = tok_bytes[a as usize].clone();
            merged.extend_from_slice(&tok_bytes[b as usize]);
            if tok_bytes.len() == nid as usize {
                tok_bytes.push(merged);
            }
        }
        while tok_bytes.len() < vocab_size { tok_bytes.push(Vec::new()); }
        Self { vocab_size, merges, merge_rank, tok_bytes }
    }

    fn load_txt(path: &str) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let mut lines = raw.lines();
        let hdr = lines.next().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty bpe"))?;
        let mut parts = hdr.split_whitespace();
        let vocab_size: usize = parts.next().unwrap_or("4096").parse().unwrap_or(4096);
        let n_merges: usize = parts.next().unwrap_or("0").parse().unwrap_or(0);
        let mut merges = Vec::with_capacity(n_merges);
        for l in lines {
            let mut ps = l.split_whitespace();
            if let (Some(a), Some(b), Some(c)) = (ps.next(), ps.next(), ps.next()) {
                if let (Ok(ai), Ok(bi), Ok(ci)) = (a.parse::<u16>(), b.parse::<u16>(), c.parse::<u16>()) {
                    merges.push((ai, bi, ci));
                }
            }
        }
        Ok(Self::from_merges(vocab_size, merges))
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u16>) {
        if text.is_empty() { return; }
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let start = i;
            if bytes[i] == b' ' { i += 1; }
            if i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                while i < bytes.len() && bytes[i].is_ascii_alphanumeric() { i += 1; }
            } else if i < bytes.len() && bytes[i] >= 0x80 {
                while i < bytes.len() && bytes[i] >= 0x80 { i += 1; }
            } else if i < bytes.len() && bytes[i] != b' ' {
                while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() && bytes[i] < 0x80 && bytes[i] != b' ' {
                    i += 1;
                }
            }
            if i == start { i += 1; }
            let mut seq: Vec<u16> = bytes[start..i].iter().map(|&b| (BYTE_OFFSET as u16) + b as u16).collect();
            loop {
                if seq.len() < 2 { break; }
                let mut best: Option<(usize, usize, u16)> = None;
                for j in 0..seq.len() - 1 {
                    if let Some(&(rank, nid)) = self.merge_rank.get(&(seq[j], seq[j + 1])) {
                        if best.map(|(br, _, _)| rank < br).unwrap_or(true) {
                            best = Some((rank, j, nid));
                        }
                    }
                }
                let Some((_, pos, nid)) = best else { break; };
                let a = seq[pos];
                let b = seq[pos + 1];
                let mut next = Vec::with_capacity(seq.len() - 1);
                let mut j = 0;
                while j < seq.len() {
                    if j + 1 < seq.len() && seq[j] == a && seq[j + 1] == b {
                        next.push(nid);
                        j += 2;
                    } else {
                        next.push(seq[j]);
                        j += 1;
                    }
                }
                seq = next;
            }
            out.extend_from_slice(&seq);
        }
    }

    fn encode(&self, s: &str) -> Vec<u16> {
        let mut out = Vec::with_capacity(s.len() / 2 + 8);
        let mut rest = s;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, usize)> = None;
            for (sid, sp) in SPECIALS.iter().enumerate() {
                if let Some(pos) = rest.find(sp) {
                    if earliest.map(|(bp, _, _)| pos < bp).unwrap_or(true) {
                        earliest = Some((pos, sp.len(), sid));
                    }
                }
            }
            if let Some((pos, len, sid)) = earliest {
                if pos > 0 { self.encode_plain(&rest[..pos], &mut out); }
                out.push(sid as u16);
                rest = &rest[pos + len..];
                if rest.starts_with(' ') && (sid == MEM_OPEN_ID || sid == MEM_CLOSE_ID || sid == USR_ID || sid == BOT_ID || sid == THINK_OPEN_ID || sid == THINK_CLOSE_ID) {
                    rest = &rest[1..];
                }
            } else {
                self.encode_plain(rest, &mut out);
                break;
            }
        }
        out
    }

    fn decode(&self, ids: &[u16]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            let idx = id as usize;
            if idx < SPECIALS.len() { continue; }
            if idx < self.tok_bytes.len() {
                bytes.extend_from_slice(&self.tok_bytes[idx]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn is_numeric_or_punct(&self, id: usize) -> bool {
        if id < BYTE_OFFSET || id >= self.tok_bytes.len() { return false; }
        let bs = &self.tok_bytes[id];
        !bs.is_empty() && bs.iter().all(|&b| b.is_ascii_digit() || matches!(b, b'+'|b'-'|b'*'|b'/'|b'='|b'.'|b','|b';'|b':'|b'>'|b'<'|b'('|b')'))
    }
}

// ============================================================================
// Rq-V.0.5 Configuration & Weights (11.02M Parameters)
// ============================================================================

#[derive(Clone, Copy)]
struct RqV5Config {
    vocab_size: usize,
    d: usize,
    n_heads: usize,
    n_layers: usize,
    ffn_exp: usize,
    engram_buckets: usize,
    engram_dim: usize,
    seq_len: usize,
    loop_passes: usize,
}

impl RqV5Config {
    fn default_10m(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d: 256,
            n_heads: 4,
            n_layers: 4,      // L0=DN, L1=RoPE, L2=DN, L3=DN; (L1, L2) looped 2x => 6 effective layers
            ffn_exp: 256,     // 6 experts * top-2 active per token -> 4.72M MoE params
            engram_buckets: 8192,
            engram_dim: 224,  // 2.25x denser n-gram updates than 18K -> 3.79M Engram params
            seq_len: 192,     // fits <mem> + <usr> + <think>...</think> + full ID reply cleanly!
            loop_passes: 2,
        }
    }
    fn head_dim(&self) -> usize { self.d / self.n_heads }
    fn is_attn(&self, li: usize) -> bool { li % 4 == 1 }
}

#[derive(Clone)]
struct Expert {
    w_gate: Vec<f32>, // ffn_exp * d
    w_up: Vec<f32>,   // ffn_exp * d
    w_down: Vec<f32>, // d * ffn_exp
}

#[derive(Clone)]
struct Layer {
    is_attn: bool,
    norm1: Vec<f32>,
    conv_w: Vec<f32>, // CONV_K * d
    wq: Vec<f32>,     // d * d
    wk: Vec<f32>,     // d * d
    wv: Vec<f32>,     // d * d
    wo: Vec<f32>,     // d * d
    w_alpha: Vec<f32>, // d * d
    b_alpha: Vec<f32>, // d
    w_beta: Vec<f32>,  // n_heads * d
    b_beta: Vec<f32>,  // n_heads
    norm2: Vec<f32>,
    w_router: Vec<f32>,    // N_EXPERTS * d
    router_bias: Vec<f32>, // N_EXPERTS (DeepSeek-V3 aux-loss-free load balance bias!)
    experts: Vec<Expert>,
}

#[derive(Clone)]
struct RqV5Model {
    cfg: RqV5Config,
    tok_emb: Vec<f32>,
    engram_bg: Vec<f32>,
    engram_tg: Vec<f32>,
    engram_norm: Vec<f32>,
    w_ep: Vec<f32>,
    w_eg: Vec<f32>,
    b_eg: Vec<f32>,
    w_b2n: Vec<f32>,
    b_b2n: Vec<f32>,
    w_n2b: Vec<f32>,
    b_n2b: Vec<f32>,
    loop_gate1: Vec<f32>,
    loop_gate2: Vec<f32>,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    w_ptr: Vec<f32>,
    b_ptr: f32,
    w_ck: Vec<f32>,
    w_cp: Vec<f32>,
}

#[derive(Clone, Default)]
struct RqV5Meta {
    total_steps: usize,
    total_tokens: u64,
    last_train_loss: f64,
    last_val_loss: f64,
    last_cas_loss: f64,
    last_tok_per_sec: f64,
    experiment_id: String,
}

impl RqV5Model {
    fn new_init(cfg: RqV5Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d;
        let h = cfg.n_heads;
        let ff = cfg.ffn_exp;
        let ed = cfg.engram_dim;
        let emb_std = 0.025f32;
        let w_std = (1.0 / d as f32).sqrt() * 0.5;
        let ff_std = (1.0 / ff as f32).sqrt() * 0.5;
        let ed_std = (1.0 / ed as f32).sqrt() * 0.25;

        let tok_emb = (0..cfg.vocab_size * d).map(|_| rng.normal(emb_std)).collect();
        let engram_bg = (0..cfg.engram_buckets * ed).map(|_| rng.normal(ed_std)).collect();
        let engram_tg = (0..cfg.engram_buckets * ed).map(|_| rng.normal(ed_std)).collect();
        let engram_norm = vec![1.0f32; d];
        let w_ep = (0..d * ed).map(|_| rng.normal(ed_std)).collect();
        let w_eg = (0..d * d).map(|_| rng.normal(w_std * 0.5)).collect();
        let b_eg = vec![-0.4f32; d];

        let w_b2n = (0..2 * d * B_BINS).map(|_| rng.normal(0.02)).collect();
        let b_b2n = vec![0.0f32; 2 * d];
        let w_n2b = (0..B_BINS * d).map(|_| rng.normal(0.02)).collect();
        let b_n2b = vec![0.0f32; B_BINS];

        let loop_gate1 = vec![-0.5f32; d];
        let loop_gate2 = vec![-0.5f32; d];

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for li in 0..cfg.n_layers {
            let is_attn = cfg.is_attn(li);
            let conv_w = (0..CONV_K * d).map(|i| if i / d == CONV_K - 1 { 0.8 } else { 0.1 }).collect();
            let experts = (0..N_EXPERTS).map(|_| Expert {
                w_gate: (0..ff * d).map(|_| rng.normal(w_std)).collect(),
                w_up: (0..ff * d).map(|_| rng.normal(w_std)).collect(),
                w_down: (0..d * ff).map(|_| rng.normal(ff_std * 0.6)).collect(),
            }).collect();
            layers.push(Layer {
                is_attn,
                norm1: vec![1.0f32; d],
                conv_w,
                wq: (0..d * d).map(|_| rng.normal(w_std)).collect(),
                wk: (0..d * d).map(|_| rng.normal(w_std)).collect(),
                wv: (0..d * d).map(|_| rng.normal(w_std)).collect(),
                wo: (0..d * d).map(|_| rng.normal(w_std * 0.6)).collect(),
                w_alpha: if is_attn { Vec::new() } else { (0..d * d).map(|_| rng.normal(w_std * 0.25)).collect() },
                b_alpha: if is_attn { Vec::new() } else { vec![1.6f32; d] },
                w_beta: if is_attn { Vec::new() } else { (0..h * d).map(|_| rng.normal(w_std * 0.25)).collect() },
                b_beta: if is_attn { Vec::new() } else { vec![-0.8f32; h] },
                norm2: vec![1.0f32; d],
                w_router: (0..N_EXPERTS * d).map(|_| rng.normal(w_std * 0.5)).collect(),
                router_bias: vec![0.0f32; N_EXPERTS],
                experts,
            });
        }

        let final_norm = vec![1.0f32; d];
        let w_ptr = (0..d).map(|_| rng.normal(0.02)).collect();
        let b_ptr = -3.2f32; // conservative start (~4% copy) so fluency develops cleanly before copying
        let w_ck = (0..d * d).map(|_| rng.normal(w_std * 0.5)).collect();
        let w_cp = (0..d * d).map(|_| rng.normal(w_std * 0.5)).collect();

        Self {
            cfg, tok_emb, engram_bg, engram_tg, engram_norm, w_ep, w_eg, b_eg,
            w_b2n, b_b2n, w_n2b, b_n2b, loop_gate1, loop_gate2,
            layers, final_norm, w_ptr, b_ptr, w_ck, w_cp,
        }
    }

    fn zero_like(&self) -> Self {
        let cfg = self.cfg;
        let d = cfg.d;
        let h = cfg.n_heads;
        let ff = cfg.ffn_exp;
        let ed = cfg.engram_dim;
        let layers = (0..cfg.n_layers).map(|li| {
            let is_attn = cfg.is_attn(li);
            let experts = (0..N_EXPERTS).map(|_| Expert {
                w_gate: vec![0.0; ff * d],
                w_up: vec![0.0; ff * d],
                w_down: vec![0.0; d * ff],
            }).collect();
            Layer {
                is_attn,
                norm1: vec![0.0; d],
                conv_w: vec![0.0; CONV_K * d],
                wq: vec![0.0; d * d],
                wk: vec![0.0; d * d],
                wv: vec![0.0; d * d],
                wo: vec![0.0; d * d],
                w_alpha: if is_attn { Vec::new() } else { vec![0.0; d * d] },
                b_alpha: if is_attn { Vec::new() } else { vec![0.0; d] },
                w_beta: if is_attn { Vec::new() } else { vec![0.0; h * d] },
                b_beta: if is_attn { Vec::new() } else { vec![0.0; h] },
                norm2: vec![0.0; d],
                w_router: vec![0.0; N_EXPERTS * d],
                router_bias: vec![0.0; N_EXPERTS],
                experts,
            }
        }).collect();
        Self {
            cfg,
            tok_emb: vec![0.0; cfg.vocab_size * d],
            engram_bg: Vec::new(),
            engram_tg: Vec::new(),
            engram_norm: vec![0.0; d],
            w_ep: vec![0.0; d * ed],
            w_eg: vec![0.0; d * d],
            b_eg: vec![0.0; d],
            w_b2n: vec![0.0; 2 * d * B_BINS],
            b_b2n: vec![0.0; 2 * d],
            w_n2b: vec![0.0; B_BINS * d],
            b_n2b: vec![0.0; B_BINS],
            loop_gate1: vec![0.0; d],
            loop_gate2: vec![0.0; d],
            layers,
            final_norm: vec![0.0; d],
            w_ptr: vec![0.0; d],
            b_ptr: 0.0,
            w_ck: vec![0.0; d * d],
            w_cp: vec![0.0; d * d],
        }
    }

    fn zero_grads(&mut self) {
        for s in self.dense_slices_mut() { s.fill(0.0); }
        self.b_ptr = 0.0;
    }

    fn dense_slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = vec![
            &mut self.tok_emb,
            &mut self.engram_norm, &mut self.w_ep, &mut self.w_eg, &mut self.b_eg,
            &mut self.w_b2n, &mut self.b_b2n, &mut self.w_n2b, &mut self.b_n2b,
            &mut self.loop_gate1, &mut self.loop_gate2,
            &mut self.final_norm, &mut self.w_ptr, &mut self.w_ck, &mut self.w_cp,
        ];
        for l in &mut self.layers {
            v.push(&mut l.norm1);
            v.push(&mut l.conv_w);
            v.push(&mut l.wq);
            v.push(&mut l.wk);
            v.push(&mut l.wv);
            v.push(&mut l.wo);
            if !l.is_attn {
                v.push(&mut l.w_alpha);
                v.push(&mut l.b_alpha);
                v.push(&mut l.w_beta);
                v.push(&mut l.b_beta);
            }
            v.push(&mut l.norm2);
            v.push(&mut l.w_router);
            for e in &mut l.experts {
                v.push(&mut e.w_gate);
                v.push(&mut e.w_up);
                v.push(&mut e.w_down);
            }
        }
        v
    }

    fn dense_slices(&self) -> Vec<&[f32]> {
        let mut v: Vec<&[f32]> = vec![
            &self.tok_emb,
            &self.engram_norm, &self.w_ep, &self.w_eg, &self.b_eg,
            &self.w_b2n, &self.b_b2n, &self.w_n2b, &self.b_n2b,
            &self.loop_gate1, &self.loop_gate2,
            &self.final_norm, &self.w_ptr, &self.w_ck, &self.w_cp,
        ];
        for l in &self.layers {
            v.push(&l.norm1);
            v.push(&l.conv_w);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            if !l.is_attn {
                v.push(&l.w_alpha);
                v.push(&l.b_alpha);
                v.push(&l.w_beta);
                v.push(&l.b_beta);
            }
            v.push(&l.norm2);
            v.push(&l.w_router);
            for e in &l.experts {
                v.push(&e.w_gate);
                v.push(&e.w_up);
                v.push(&e.w_down);
            }
        }
        v
    }

    fn param_count_breakdown(&self) -> (usize, usize, usize, usize, usize) {
        let emb = self.tok_emb.len();
        let engram = self.engram_bg.len() + self.engram_tg.len() + self.engram_norm.len()
            + self.w_ep.len() + self.w_eg.len() + self.b_eg.len();
        let mut moe = 0usize;
        let mut mixer = 0usize;
        for l in &self.layers {
            mixer += l.norm1.len() + l.conv_w.len() + l.wq.len() + l.wk.len() + l.wv.len() + l.wo.len()
                + l.w_alpha.len() + l.b_alpha.len() + l.w_beta.len() + l.b_beta.len();
            moe += l.norm2.len() + l.w_router.len();
            for e in &l.experts { moe += e.w_gate.len() + e.w_up.len() + e.w_down.len(); }
        }
        let bridge = self.w_b2n.len() + self.b_b2n.len() + self.w_n2b.len() + self.b_n2b.len()
            + self.loop_gate1.len() + self.loop_gate2.len() + self.final_norm.len()
            + self.w_ptr.len() + 1 + self.w_ck.len() + self.w_cp.len();
        let total = emb + engram + mixer + moe + bridge;
        (total, emb, engram, mixer, moe + bridge)
    }

    fn param_count(&self) -> usize { self.param_count_breakdown().0 }

    fn decode_state_bytes(&self) -> usize {
        let d = self.cfg.d;
        let h = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let mut total = 0usize;
        for (li, l) in self.layers.iter().enumerate() {
            let passes = if (li == 1 || li == 2) && self.cfg.loop_passes > 1 { self.cfg.loop_passes } else { 1 };
            if l.is_attn {
                total += passes * (self.cfg.seq_len * d * 2 * 4 + CONV_K * d * 4);
            } else {
                total += passes * (h * hd * hd * 4 + CONV_K * d * 4);
            }
        }
        total + 2 * 4
    }

    fn save_ckpt(&self, path: &str, tok: &Bpe4k, meta: &RqV5Meta) -> io::Result<()> {
        if let Some(p) = Path::new(path).parent() { fs::create_dir_all(p)?; }
        let tmp = format!("{}.tmp", path);
        let mut f = File::create(&tmp)?;
        f.write_all(MAGIC_V5)?;
        let hdr_u32 = [
            2u32, // version 2 includes router_bias
            self.cfg.vocab_size as u32,
            self.cfg.d as u32,
            self.cfg.n_heads as u32,
            self.cfg.n_layers as u32,
            self.cfg.ffn_exp as u32,
            self.cfg.engram_buckets as u32,
            self.cfg.engram_dim as u32,
            self.cfg.seq_len as u32,
            self.cfg.loop_passes as u32,
            tok.merges.len() as u32,
        ];
        for v in hdr_u32 { f.write_all(&v.to_le_bytes())?; }
        f.write_all(&(meta.total_steps as u64).to_le_bytes())?;
        f.write_all(&meta.total_tokens.to_le_bytes())?;
        f.write_all(&meta.last_train_loss.to_le_bytes())?;
        f.write_all(&meta.last_val_loss.to_le_bytes())?;
        f.write_all(&meta.last_cas_loss.to_le_bytes())?;
        f.write_all(&meta.last_tok_per_sec.to_le_bytes())?;
        let eb = meta.experiment_id.as_bytes();
        f.write_all(&(eb.len() as u32).to_le_bytes())?;
        f.write_all(eb)?;
        for &(a, b, c) in &tok.merges {
            f.write_all(&a.to_le_bytes())?;
            f.write_all(&b.to_le_bytes())?;
            f.write_all(&c.to_le_bytes())?;
        }
        f.write_all(&self.b_ptr.to_le_bytes())?;
        let write_slice = |f: &mut File, s: &[f32]| -> io::Result<()> {
            let ptr = s.as_ptr() as *const u8;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, s.len() * 4) };
            f.write_all(bytes)
        };
        for s in self.dense_slices() { write_slice(&mut f, s)?; }
        write_slice(&mut f, &self.engram_bg)?;
        write_slice(&mut f, &self.engram_tg)?;
        for l in &self.layers { write_slice(&mut f, &l.router_bias)?; }
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load_ckpt(path: &str) -> io::Result<(Bpe4k, Self, RqV5Meta)> {
        let mut buf = Vec::new();
        File::open(path)?.read_to_end(&mut buf)?;
        let mut off = 0usize;
        fn read_bytes<'a>(b: &'a [u8], off: &mut usize, n: usize) -> io::Result<&'a [u8]> {
            if *off + n > b.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "ckpt truncated")); }
            let s = &b[*off..*off + n]; *off += n; Ok(s)
        }
        let magic = read_bytes(&buf, &mut off, 4)?;
        if magic != MAGIC_V5 { return Err(io::Error::new(io::ErrorKind::InvalidData, "bad RQV5 magic")); }
        let read_u32 = |b: &[u8], off: &mut usize| -> io::Result<u32> {
            Ok(u32::from_le_bytes(read_bytes(b, off, 4)?.try_into().unwrap()))
        };
        let read_u64 = |b: &[u8], off: &mut usize| -> io::Result<u64> {
            Ok(u64::from_le_bytes(read_bytes(b, off, 8)?.try_into().unwrap()))
        };
        let read_f64 = |b: &[u8], off: &mut usize| -> io::Result<f64> {
            Ok(f64::from_le_bytes(read_bytes(b, off, 8)?.try_into().unwrap()))
        };
        let ver = read_u32(&buf, &mut off)?;
        let cfg = RqV5Config {
            vocab_size: read_u32(&buf, &mut off)? as usize,
            d: read_u32(&buf, &mut off)? as usize,
            n_heads: read_u32(&buf, &mut off)? as usize,
            n_layers: read_u32(&buf, &mut off)? as usize,
            ffn_exp: read_u32(&buf, &mut off)? as usize,
            engram_buckets: read_u32(&buf, &mut off)? as usize,
            engram_dim: read_u32(&buf, &mut off)? as usize,
            seq_len: read_u32(&buf, &mut off)? as usize,
            loop_passes: read_u32(&buf, &mut off)? as usize,
        };
        let n_merges = read_u32(&buf, &mut off)? as usize;
        let total_steps = read_u64(&buf, &mut off)? as usize;
        let total_tokens = read_u64(&buf, &mut off)?;
        let last_train_loss = read_f64(&buf, &mut off)?;
        let last_val_loss = read_f64(&buf, &mut off)?;
        let last_cas_loss = read_f64(&buf, &mut off)?;
        let last_tok_per_sec = read_f64(&buf, &mut off)?;
        let exp_len = read_u32(&buf, &mut off)? as usize;
        let exp_id = String::from_utf8_lossy(read_bytes(&buf, &mut off, exp_len)?).into_owned();
        let meta = RqV5Meta { total_steps, total_tokens, last_train_loss, last_val_loss, last_cas_loss, last_tok_per_sec, experiment_id: exp_id };
        let mut merges = Vec::with_capacity(n_merges);
        for _ in 0..n_merges {
            let a = u16::from_le_bytes(read_bytes(&buf, &mut off, 2)?.try_into().unwrap());
            let b = u16::from_le_bytes(read_bytes(&buf, &mut off, 2)?.try_into().unwrap());
            let c = u16::from_le_bytes(read_bytes(&buf, &mut off, 2)?.try_into().unwrap());
            merges.push((a, b, c));
        }
        let tok = Bpe4k::from_merges(cfg.vocab_size, merges);
        let mut model = Self::new_init(cfg, 1);
        model.b_ptr = f32::from_le_bytes(read_bytes(&buf, &mut off, 4)?.try_into().unwrap());
        let read_slice = |b: &[u8], off: &mut usize, dst: &mut [f32]| -> io::Result<()> {
            let bytes = read_bytes(b, off, dst.len() * 4)?;
            for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                dst[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            Ok(())
        };
        for s in model.dense_slices_mut() { read_slice(&buf, &mut off, s)?; }
        read_slice(&buf, &mut off, &mut model.engram_bg)?;
        read_slice(&buf, &mut off, &mut model.engram_tg)?;
        if ver >= 2 {
            for l in &mut model.layers { read_slice(&buf, &mut off, &mut l.router_bias)?; }
        }
        Ok((tok, model, meta))
    }
}

// ============================================================================
// Sparse-Aware AdamW Optimizer State (persisted to `.opt`)
// ============================================================================

struct OptState {
    t: u64,
    m_dense: Vec<f32>,
    v_dense: Vec<f32>,
    m_bg: Vec<f32>,
    v_bg: Vec<f32>,
    m_tg: Vec<f32>,
    v_tg: Vec<f32>,
    t_bg: Vec<u32>,
    t_tg: Vec<u32>,
    m_bptr: f32,
    v_bptr: f32,
}

impl OptState {
    fn new(model: &RqV5Model) -> Self {
        let n_dense: usize = model.dense_slices().iter().map(|s| s.len()).sum();
        Self {
            t: 0,
            m_dense: vec![0.0; n_dense],
            v_dense: vec![0.0; n_dense],
            m_bg: vec![0.0; model.engram_bg.len()],
            v_bg: vec![0.0; model.engram_bg.len()],
            m_tg: vec![0.0; model.engram_tg.len()],
            v_tg: vec![0.0; model.engram_tg.len()],
            t_bg: vec![0u32; model.cfg.engram_buckets],
            t_tg: vec![0u32; model.cfg.engram_buckets],
            m_bptr: 0.0,
            v_bptr: 0.0,
        }
    }

    fn save(&self, path: &str) -> io::Result<()> {
        let tmp = format!("{}.tmp", path);
        let mut f = File::create(&tmp)?;
        f.write_all(MAGIC_OPT_V5)?;
        f.write_all(&self.t.to_le_bytes())?;
        f.write_all(&(self.m_dense.len() as u64).to_le_bytes())?;
        f.write_all(&(self.m_bg.len() as u64).to_le_bytes())?;
        f.write_all(&(self.t_bg.len() as u64).to_le_bytes())?;
        f.write_all(&self.m_bptr.to_le_bytes())?;
        f.write_all(&self.v_bptr.to_le_bytes())?;
        let wf = |f: &mut File, s: &[f32]| -> io::Result<()> {
            let b = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            f.write_all(b)
        };
        let wu = |f: &mut File, s: &[u32]| -> io::Result<()> {
            let b = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            f.write_all(b)
        };
        wf(&mut f, &self.m_dense)?;
        wf(&mut f, &self.v_dense)?;
        wf(&mut f, &self.m_bg)?;
        wf(&mut f, &self.v_bg)?;
        wf(&mut f, &self.m_tg)?;
        wf(&mut f, &self.v_tg)?;
        wu(&mut f, &self.t_bg)?;
        wu(&mut f, &self.t_tg)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load(path: &str, model: &RqV5Model) -> Option<Self> {
        let mut buf = Vec::new();
        File::open(path).ok()?.read_to_end(&mut buf).ok()?;
        if buf.len() < 40 || &buf[..4] != MAGIC_OPT_V5 { return None; }
        let mut off = 4usize;
        let ru64 = |b: &[u8], o: &mut usize| { let v = u64::from_le_bytes(b[*o..*o+8].try_into().unwrap()); *o += 8; v };
        let rf32 = |b: &[u8], o: &mut usize| { let v = f32::from_le_bytes(b[*o..*o+4].try_into().unwrap()); *o += 4; v };
        let t = ru64(&buf, &mut off);
        let nd = ru64(&buf, &mut off) as usize;
        let nb = ru64(&buf, &mut off) as usize;
        let nt = ru64(&buf, &mut off) as usize;
        let exp_d: usize = model.dense_slices().iter().map(|s| s.len()).sum();
        if nd != exp_d || nb != model.engram_bg.len() || nt != model.cfg.engram_buckets { return None; }
        let m_bptr = rf32(&buf, &mut off);
        let v_bptr = rf32(&buf, &mut off);
        let rf_vec = |b: &[u8], o: &mut usize, n: usize| -> Option<Vec<f32>> {
            if *o + n * 4 > b.len() { return None; }
            let mut out = vec![0.0f32; n];
            for (i, ch) in b[*o..*o + n * 4].chunks_exact(4).enumerate() { out[i] = f32::from_le_bytes(ch.try_into().unwrap()); }
            *o += n * 4; Some(out)
        };
        let ru_vec = |b: &[u8], o: &mut usize, n: usize| -> Option<Vec<u32>> {
            if *o + n * 4 > b.len() { return None; }
            let mut out = vec![0u32; n];
            for (i, ch) in b[*o..*o + n * 4].chunks_exact(4).enumerate() { out[i] = u32::from_le_bytes(ch.try_into().unwrap()); }
            *o += n * 4; Some(out)
        };
        Some(Self {
            t,
            m_dense: rf_vec(&buf, &mut off, nd)?,
            v_dense: rf_vec(&buf, &mut off, nd)?,
            m_bg: rf_vec(&buf, &mut off, nb)?,
            v_bg: rf_vec(&buf, &mut off, nb)?,
            m_tg: rf_vec(&buf, &mut off, nb)?,
            v_tg: rf_vec(&buf, &mut off, nb)?,
            t_bg: ru_vec(&buf, &mut off, nt)?,
            t_tg: ru_vec(&buf, &mut off, nt)?,
            m_bptr,
            v_bptr,
        })
    }
}

// ============================================================================
// Batched Forward + Exact Backward Pass (Zero Per-Step Weight Clone!)
// ============================================================================

struct StepRes {
    ce_loss: f64,
    align_loss: f64,
    n_toks: usize,
    mean_copy_gate: f64,
    expert_counts: Vec<[u32; N_EXPERTS]>,
}

struct BlockCache {
    li: usize,
    x_in: Vec<f32>,
    x_n1: Vec<f32>,
    inv1: Vec<f32>,
    x_conv: Vec<f32>,
    // Attn cache
    q_r: Vec<f32>,
    k_r: Vec<f32>,
    vv: Vec<f32>,
    attn_w: Vec<f32>,
    // DeltaNet cache
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    q_inv: Vec<f32>,
    k_inv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    states: Vec<f32>,
    delta_v: Vec<f32>,
    // Mixer output
    y_mix: Vec<f32>,
    x_mid: Vec<f32>,
    x_n2: Vec<f32>,
    inv2: Vec<f32>,
    // Sparse MoE cache (flat buffers for zero per-token allocation!)
    r_probs: Vec<f32>,
    top_idx: Vec<[usize; TOP_K_EXP]>,
    top_w: Vec<[f32; TOP_K_EXP]>,
    exp_g: Vec<f32>, // t_len * TOP_K_EXP * ff
    exp_u: Vec<f32>,
    exp_h: Vec<f32>,
    is_loop_pass2: bool,
    loop_g: Vec<f32>,
    loop_delta: Vec<f32>,
}

fn block_forward(
    model: &RqV5Model,
    li: usize,
    x_in: &[f32],
    t_len: usize,
    is_loop_pass2: bool,
    loop_gate_param: Option<&[f32]>,
    exp_counts: &mut [u32; N_EXPERTS],
) -> (Vec<f32>, BlockCache) {
    let cfg = &model.cfg;
    let d = cfg.d;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let ff = cfg.ffn_exp;
    let l = &model.layers[li];

    let mut x_n1 = vec![0.0f32; t_len * d];
    let mut inv1 = vec![0.0f32; t_len];
    for t in 0..t_len {
        inv1[t] = rmsnorm_fwd(&x_in[t * d..(t + 1) * d], &l.norm1, &mut x_n1[t * d..(t + 1) * d]);
    }

    let mut x_conv = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        for k in 0..CONV_K {
            let src_t = t as isize - (CONV_K as isize - 1 - k as isize);
            if src_t >= 0 {
                let s = &x_n1[src_t as usize * d..(src_t as usize + 1) * d];
                let cw = &l.conv_w[k * d..(k + 1) * d];
                let dst = &mut x_conv[t * d..(t + 1) * d];
                for c in 0..d { dst[c] += s[c] * cw[c]; }
            }
        }
    }

    let mut y_mix = vec![0.0f32; t_len * d];
    let mut q_r = Vec::new();
    let mut k_r = Vec::new();
    let mut vv = vec![0.0f32; t_len * d];
    let mut attn_w = Vec::new();
    let mut q_norm = Vec::new();
    let mut k_norm = Vec::new();
    let mut q_inv = Vec::new();
    let mut k_inv = Vec::new();
    let mut alpha = Vec::new();
    let mut beta = Vec::new();
    let mut states = Vec::new();
    let mut delta_v = Vec::new();

    if l.is_attn {
        q_r = vec![0.0f32; t_len * d];
        k_r = vec![0.0f32; t_len * d];
        matmul_nt_batch(&l.wq, &x_conv, &mut q_r, t_len, d, d);
        matmul_nt_batch(&l.wk, &x_conv, &mut k_r, t_len, d, d);
        matmul_nt_batch(&l.wv, &x_conv, &mut vv, t_len, d, d);
        for t in 0..t_len {
            for hi in 0..h {
                let off = t * d + hi * hd;
                for p in (0..hd).step_by(2) {
                    let ang = t as f32 / 10000.0f32.powf(p as f32 / hd as f32);
                    let (sn, cs) = ang.sin_cos();
                    let qa = q_r[off + p]; let qb = q_r[off + p + 1];
                    q_r[off + p] = qa * cs - qb * sn; q_r[off + p + 1] = qa * sn + qb * cs;
                    let ka = k_r[off + p]; let kb = k_r[off + p + 1];
                    k_r[off + p] = ka * cs - kb * sn; k_r[off + p + 1] = ka * sn + kb * cs;
                }
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        attn_w = vec![0.0f32; h * t_len * t_len];
        for hi in 0..h {
            for t in 0..t_len {
                let win_start = t.saturating_sub(cfg.seq_len - 1);
                let qv = &q_r[t * d + hi * hd..t * d + (hi + 1) * hd];
                let row_off = (hi * t_len + t) * t_len;
                let mut mx = -1e30f32;
                for j in win_start..=t {
                    let kv = &k_r[j * d + hi * hd..j * d + (hi + 1) * hd];
                    let sc = dot_f32(qv, kv) * scale;
                    attn_w[row_off + j] = sc;
                    if sc > mx { mx = sc; }
                }
                let mut sm = 0.0f32;
                for j in win_start..=t {
                    let e = (attn_w[row_off + j] - mx).exp();
                    attn_w[row_off + j] = e;
                    sm += e;
                }
                let inv_s = 1.0 / sm.max(1e-12);
                for j in win_start..=t { attn_w[row_off + j] *= inv_s; }
                let dst = &mut y_mix[t * d + hi * hd..t * d + (hi + 1) * hd];
                for j in win_start..=t {
                    let p = attn_w[row_off + j];
                    let vvx = &vv[j * d + hi * hd..j * d + (hi + 1) * hd];
                    for c in 0..hd { dst[c] += p * vvx[c]; }
                }
            }
        }
    } else {
        let mut q_raw = vec![0.0f32; t_len * d];
        let mut k_raw = vec![0.0f32; t_len * d];
        q_norm = vec![0.0f32; t_len * d];
        k_norm = vec![0.0f32; t_len * d];
        q_inv = vec![0.0f32; t_len * h];
        k_inv = vec![0.0f32; t_len * h];
        alpha = vec![0.0f32; t_len * d];
        beta = vec![0.0f32; t_len * h];
        matmul_nt_batch(&l.wq, &x_conv, &mut q_raw, t_len, d, d);
        matmul_nt_batch(&l.wk, &x_conv, &mut k_raw, t_len, d, d);
        matmul_nt_batch(&l.wv, &x_conv, &mut vv, t_len, d, d);
        matmul_nt_batch(&l.w_alpha, &x_conv, &mut alpha, t_len, d, d);
        matmul_nt_batch(&l.w_beta, &x_conv, &mut beta, t_len, h, d);

        states = vec![0.0f32; (t_len + 1) * h * hd * hd];
        delta_v = vec![0.0f32; t_len * d];
        let mut s_cur = vec![0.0f32; h * hd * hd];
        for t in 0..t_len {
            for i in 0..d { alpha[t * d + i] = sigmoid(alpha[t * d + i] + l.b_alpha[i]); }
            for hi in 0..h {
                beta[t * h + hi] = sigmoid(beta[t * h + hi] + l.b_beta[hi]);
                let hoff = t * d + hi * hd;
                let mut nq = 0.0f32; let mut nk = 0.0f32;
                for c in 0..hd {
                    nq += q_raw[hoff + c] * q_raw[hoff + c];
                    nk += k_raw[hoff + c] * k_raw[hoff + c];
                }
                let iq = 1.0 / (nq + 1e-5).sqrt();
                let ik = 1.0 / (nk + 1e-5).sqrt();
                q_inv[t * h + hi] = iq;
                k_inv[t * h + hi] = ik;
                for c in 0..hd {
                    q_norm[hoff + c] = q_raw[hoff + c] * iq;
                    k_norm[hoff + c] = k_raw[hoff + c] * ik;
                }
                let s_off = hi * hd * hd;
                let bt = beta[t * h + hi];
                for r in 0..hd {
                    let row = &mut s_cur[s_off + r * hd..s_off + (r + 1) * hd];
                    let a_r = alpha[hoff + r];
                    let mut pred = 0.0f32;
                    for c in 0..hd { pred += row[c] * k_norm[hoff + c]; }
                    let dv = vv[hoff + r] - pred;
                    delta_v[hoff + r] = dv;
                    let mut yv = 0.0f32;
                    for c in 0..hd {
                        let ns = a_r * row[c] + bt * dv * k_norm[hoff + c];
                        row[c] = ns;
                        yv += ns * q_norm[hoff + c];
                    }
                    y_mix[hoff + r] = yv;
                }
            }
            states[(t + 1) * h * hd * hd..(t + 2) * h * hd * hd].copy_from_slice(&s_cur);
        }
    }

    let mut x_mid = x_in.to_vec();
    matmul_nt_add_batch(&l.wo, &y_mix, &mut x_mid, t_len, d, d);

    let mut x_n2 = vec![0.0f32; t_len * d];
    let mut inv2 = vec![0.0f32; t_len];
    for t in 0..t_len {
        inv2[t] = rmsnorm_fwd(&x_mid[t * d..(t + 1) * d], &l.norm2, &mut x_n2[t * d..(t + 1) * d]);
    }
    let mut r_probs = vec![0.0f32; t_len * N_EXPERTS];
    matmul_nt_batch(&l.w_router, &x_n2, &mut r_probs, t_len, N_EXPERTS, d);

    let mut top_idx = vec![[0usize; TOP_K_EXP]; t_len];
    let mut top_w = vec![[0.0f32; TOP_K_EXP]; t_len];
    let mut exp_g = vec![0.0f32; t_len * TOP_K_EXP * ff];
    let mut exp_u = vec![0.0f32; t_len * TOP_K_EXP * ff];
    let mut exp_h = vec![0.0f32; t_len * TOP_K_EXP * ff];
    let mut delta_ffn = vec![0.0f32; t_len * d];

    for t in 0..t_len {
        let rp = &mut r_probs[t * N_EXPERTS..(t + 1) * N_EXPERTS];
        let mut mx = -1e30f32;
        for ei in 0..N_EXPERTS { if rp[ei] > mx { mx = rp[ei]; } }
        let mut sm = 0.0f32;
        for ei in 0..N_EXPERTS { rp[ei] = (rp[ei] - mx).exp(); sm += rp[ei]; }
        let inv_s = 1.0 / sm.max(1e-12);
        for ei in 0..N_EXPERTS { rp[ei] *= inv_s; }

        // DeepSeek-V3 Aux-Loss-Free selection: add router_bias ONLY for top-k ranking
        let mut order: [usize; N_EXPERTS] = [0, 1, 2, 3, 4, 5];
        order.sort_by(|&a, &b| {
            let sa = rp[a] + l.router_bias[a];
            let sb = rp[b] + l.router_bias[b];
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
        let i0 = order[0]; let i1 = order[1];
        exp_counts[i0] += 1;
        exp_counts[i1] += 1;
        let p0 = rp[i0]; let p1 = rp[i1];
        let psum = (p0 + p1).max(1e-12);
        top_idx[t] = [i0, i1];
        top_w[t] = [p0 / psum, p1 / psum];

        let xn = &x_n2[t * d..(t + 1) * d];
        for ki in 0..TOP_K_EXP {
            let ei = top_idx[t][ki];
            let wt = top_w[t][ki];
            let exp = &l.experts[ei];
            let goff = (t * TOP_K_EXP + ki) * ff;
            for r in 0..ff {
                let gv = dot_f32(&exp.w_gate[r * d..(r + 1) * d], xn);
                let uv = dot_f32(&exp.w_up[r * d..(r + 1) * d], xn);
                exp_g[goff + r] = gv;
                exp_u[goff + r] = uv;
                exp_h[goff + r] = silu(gv) * uv;
            }
            let h_slice = &exp_h[goff..goff + ff];
            let d_out = &mut delta_ffn[t * d..(t + 1) * d];
            for r in 0..d {
                d_out[r] += wt * dot_f32(&exp.w_down[r * ff..(r + 1) * ff], h_slice);
            }
        }
    }

    let mut loop_g = Vec::new();
    let mut loop_delta = Vec::new();
    let mut x_out = vec![0.0f32; t_len * d];
    if is_loop_pass2 {
        let gp = loop_gate_param.expect("loop_gate_param");
        loop_g = gp.iter().map(|&v| sigmoid(v)).collect();
        loop_delta = vec![0.0f32; t_len * d];
        for t in 0..t_len {
            for c in 0..d {
                let dv = (x_mid[t * d + c] - x_in[t * d + c]) + delta_ffn[t * d + c];
                loop_delta[t * d + c] = dv;
                x_out[t * d + c] = x_in[t * d + c] + loop_g[c] * dv;
            }
        }
    } else {
        for i in 0..(t_len * d) { x_out[i] = x_mid[i] + delta_ffn[i]; }
    }

    let cache = BlockCache {
        li, x_in: x_in.to_vec(), x_n1, inv1, x_conv,
        q_r, k_r, vv, attn_w,
        q_norm, k_norm, q_inv, k_inv, alpha, beta, states, delta_v,
        y_mix, x_mid, x_n2, inv2,
        r_probs, top_idx, top_w, exp_g, exp_u, exp_h,
        is_loop_pass2, loop_g, loop_delta,
    };
    (x_out, cache)
}

fn block_backward(
    model: &RqV5Model,
    cache: &BlockCache,
    dx_out: &[f32],
    grads: &mut RqV5Model,
    gw_scale: f32, // scales accumulated parameter grads in place -> zero per-seq model clone!
) -> Vec<f32> {
    let cfg = &model.cfg;
    let d = cfg.d;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let ff = cfg.ffn_exp;
    let t_len = dx_out.len() / d;
    let li = cache.li;
    let l = &model.layers[li];
    let gl = &mut grads.layers[li];

    let mut dx_in = vec![0.0f32; t_len * d];
    let mut dx_mid = vec![0.0f32; t_len * d];
    let mut d_delta_ffn = vec![0.0f32; t_len * d];

    if cache.is_loop_pass2 {
        let gp_grad = if li == 1 { &mut grads.loop_gate1 } else { &mut grads.loop_gate2 };
        for t in 0..t_len {
            for c in 0..d {
                let g = cache.loop_g[c];
                let dy = dx_out[t * d + c];
                dx_in[t * d + c] += dy * (1.0 - g);
                let ddv = dy * g;
                dx_mid[t * d + c] += ddv;
                d_delta_ffn[t * d + c] += ddv;
                gp_grad[c] += gw_scale * dy * cache.loop_delta[t * d + c] * g * (1.0 - g);
            }
        }
    } else {
        dx_mid.copy_from_slice(dx_out);
        d_delta_ffn.copy_from_slice(dx_out);
    }

    // Backprop Sparse Micro-MoE SwiGLU FFN (zero per-token vec allocs via fixed buffers!)
    let mut d_xn = vec![0.0f32; d];
    let mut d_h = vec![0.0f32; ff];
    let mut d_gv = vec![0.0f32; ff];
    let mut d_uv = vec![0.0f32; ff];
    let mut d_log_all = vec![0.0f32; t_len * N_EXPERTS];
    let mut d_xn2_all = vec![0.0f32; t_len * d];

    for t in 0..t_len {
        let xn = &cache.x_n2[t * d..(t + 1) * d];
        let d_out = &d_delta_ffn[t * d..(t + 1) * d];
        d_xn.fill(0.0);
        let mut d_tw = [0.0f32; TOP_K_EXP];
        for ki in 0..TOP_K_EXP {
            let ei = cache.top_idx[t][ki];
            let wt = cache.top_w[t][ki];
            let exp = &l.experts[ei];
            let goff = (t * TOP_K_EXP + ki) * ff;
            let h_sl = &cache.exp_h[goff..goff + ff];
            d_h.fill(0.0);
            let mut wt_g = 0.0f32;
            for r in 0..d {
                let dr = d_out[r];
                let row = &exp.w_down[r * ff..(r + 1) * ff];
                let y_e = dot_f32(row, h_sl);
                wt_g += dr * y_e;
                let scaled = dr * wt;
                axpy_f32(&mut d_h, row, scaled);
                axpy_f32(&mut gl.experts[ei].w_down[r * ff..(r + 1) * ff], h_sl, scaled * gw_scale);
            }
            d_tw[ki] = wt_g;
            for r in 0..ff {
                let gv = cache.exp_g[goff + r];
                let uv = cache.exp_u[goff + r];
                d_gv[r] = d_h[r] * uv * silu_grad(gv);
                d_uv[r] = d_h[r] * silu(gv);
            }
            matvec_add_t(&exp.w_gate, &d_gv, &mut d_xn, ff, d);
            matvec_add_t(&exp.w_up, &d_uv, &mut d_xn, ff, d);
            // Scale d_gv/d_uv in place for param grad update
            if gw_scale != 1.0 {
                for r in 0..ff { d_gv[r] *= gw_scale; d_uv[r] *= gw_scale; }
            }
            outer_add(&mut gl.experts[ei].w_gate, &d_gv, xn, ff, d);
            outer_add(&mut gl.experts[ei].w_up, &d_uv, xn, ff, d);
        }
        let i0 = cache.top_idx[t][0]; let i1 = cache.top_idx[t][1];
        let p0 = cache.r_probs[t * N_EXPERTS + i0];
        let p1 = cache.r_probs[t * N_EXPERTS + i1];
        let psum = (p0 + p1).max(1e-12);
        let mut dp = [0.0f32; N_EXPERTS];
        dp[i0] = (d_tw[0] * p1 - d_tw[1] * p1) / (psum * psum);
        dp[i1] = (d_tw[1] * p0 - d_tw[0] * p0) / (psum * psum);
        let dot_p: f32 = (0..N_EXPERTS).map(|e| cache.r_probs[t * N_EXPERTS + e] * dp[e]).sum();
        for e in 0..N_EXPERTS {
            let dl = cache.r_probs[t * N_EXPERTS + e] * (dp[e] - dot_p);
            d_log_all[t * N_EXPERTS + e] = dl * gw_scale;
            axpy_f32(&mut d_xn, &l.w_router[e * d..(e + 1) * d], dl);
        }
        d_xn2_all[t * d..(t + 1) * d].copy_from_slice(&d_xn);
    }
    outer_add_batch(&mut gl.w_router, &d_log_all, &cache.x_n2, t_len, N_EXPERTS, d);
    // Scale norm2 grad via temporary scaled d_xn2 or direct loop
    for t in 0..t_len {
        let mut dg_tmp = vec![0.0f32; d];
        rmsnorm_bwd(&cache.x_mid[t * d..(t + 1) * d], &l.norm2, cache.inv2[t], &d_xn2_all[t * d..(t + 1) * d], &mut dx_mid[t * d..(t + 1) * d], &mut dg_tmp);
        axpy_f32(&mut gl.norm2, &dg_tmp, gw_scale);
    }

    // Residual 1 + Batched Wo backward
    for i in 0..(t_len * d) { dx_in[i] += dx_mid[i]; }
    let mut dy_mix = vec![0.0f32; t_len * d];
    matmul_add_t_batch(&l.wo, &dx_mid, &mut dy_mix, t_len, d, d);
    if gw_scale == 1.0 {
        outer_add_batch(&mut gl.wo, &dx_mid, &cache.y_mix, t_len, d, d);
    } else {
        let mut dx_mid_sc = vec![0.0f32; t_len * d];
        for i in 0..dx_mid_sc.len() { dx_mid_sc[i] = dx_mid[i] * gw_scale; }
        outer_add_batch(&mut gl.wo, &dx_mid_sc, &cache.y_mix, t_len, d, d);
    }

    let mut d_xc = vec![0.0f32; t_len * d];
    if l.is_attn {
        let scale = 1.0 / (hd as f32).sqrt();
        let mut dq_r = vec![0.0f32; t_len * d];
        let mut dk_r = vec![0.0f32; t_len * d];
        let mut dvv = vec![0.0f32; t_len * d];
        let mut dp_buf = vec![0.0f32; t_len];
        for hi in 0..h {
            for t in 0..t_len {
                let win_start = t.saturating_sub(cfg.seq_len - 1);
                let row_off = (hi * t_len + t) * t_len;
                let dy = &dy_mix[t * d + hi * hd..t * d + (hi + 1) * hd];
                let mut dot_pd = 0.0f32;
                for j in win_start..=t {
                    let p = cache.attn_w[row_off + j];
                    let vvx = &cache.vv[j * d + hi * hd..j * d + (hi + 1) * hd];
                    let dv = &mut dvv[j * d + hi * hd..j * d + (hi + 1) * hd];
                    let mut dpi = 0.0f32;
                    for c in 0..hd { dv[c] += p * dy[c]; dpi += dy[c] * vvx[c]; }
                    dp_buf[j - win_start] = dpi;
                    dot_pd += p * dpi;
                }
                let qv = &cache.q_r[t * d + hi * hd..t * d + (hi + 1) * hd];
                for j in win_start..=t {
                    let p = cache.attn_w[row_off + j];
                    let ds = p * (dp_buf[j - win_start] - dot_pd) * scale;
                    let kv = &cache.k_r[j * d + hi * hd..j * d + (hi + 1) * hd];
                    for c in 0..hd {
                        dq_r[t * d + hi * hd + c] += ds * kv[c];
                        dk_r[j * d + hi * hd + c] += ds * qv[c];
                    }
                }
            }
        }
        for t in 0..t_len {
            for hi in 0..h {
                let off = t * d + hi * hd;
                for p in (0..hd).step_by(2) {
                    let ang = t as f32 / 10000.0f32.powf(p as f32 / hd as f32);
                    let (sn, cs) = ang.sin_cos();
                    let qa = dq_r[off + p]; let qb = dq_r[off + p + 1];
                    dq_r[off + p] = qa * cs + qb * sn; dq_r[off + p + 1] = -qa * sn + qb * cs;
                    let ka = dk_r[off + p]; let kb = dk_r[off + p + 1];
                    dk_r[off + p] = ka * cs + kb * sn; dk_r[off + p + 1] = -ka * sn + kb * cs;
                }
            }
        }
        matmul_add_t_batch(&l.wq, &dq_r, &mut d_xc, t_len, d, d);
        matmul_add_t_batch(&l.wk, &dk_r, &mut d_xc, t_len, d, d);
        matmul_add_t_batch(&l.wv, &dvv, &mut d_xc, t_len, d, d);
        if gw_scale != 1.0 {
            for v in dq_r.iter_mut() { *v *= gw_scale; }
            for v in dk_r.iter_mut() { *v *= gw_scale; }
            for v in dvv.iter_mut() { *v *= gw_scale; }
        }
        outer_add_batch(&mut gl.wq, &dq_r, &cache.x_conv, t_len, d, d);
        outer_add_batch(&mut gl.wk, &dk_r, &cache.x_conv, t_len, d, d);
        outer_add_batch(&mut gl.wv, &dvv, &cache.x_conv, t_len, d, d);
    } else {
        let mut ds_next = vec![0.0f32; h * hd * hd];
        let mut d_q_all = vec![0.0f32; t_len * d];
        let mut d_k_all = vec![0.0f32; t_len * d];
        let mut d_v_all = vec![0.0f32; t_len * d];
        let mut d_a_all = vec![0.0f32; t_len * d];
        let mut d_b_all = vec![0.0f32; t_len * h];
        let mut d_qn = vec![0.0f32; d];
        let mut d_kn = vec![0.0f32; d];

        for t in (0..t_len).rev() {
            d_qn.fill(0.0);
            d_kn.fill(0.0);
            let dv_out = &mut d_v_all[t * d..(t + 1) * d];
            let da_out = &mut d_a_all[t * d..(t + 1) * d];
            let db_out = &mut d_b_all[t * h..(t + 1) * h];
            let s_prev_all = &cache.states[t * h * hd * hd..(t + 1) * h * hd * hd];
            let s_cur_all = &cache.states[(t + 1) * h * hd * hd..(t + 2) * h * hd * hd];
            for hi in 0..h {
                let hoff = t * d + hi * hd;
                let s_off = hi * hd * hd;
                let bt = cache.beta[t * h + hi];
                let mut d_bt = 0.0f32;
                for r in 0..hd {
                    let dy_r = dy_mix[hoff + r];
                    let a_r = cache.alpha[hoff + r];
                    let dv_r = cache.delta_v[hoff + r];
                    let mut d_ar = 0.0f32;
                    let mut d_dv = 0.0f32;
                    for c in 0..hd {
                        let s_new = s_cur_all[s_off + r * hd + c];
                        let s_old = s_prev_all[s_off + r * hd + c];
                        let kn_c = cache.k_norm[hoff + c];
                        let qn_c = cache.q_norm[hoff + c];
                        d_qn[hi * hd + c] += dy_r * s_new;
                        let ds = ds_next[s_off + r * hd + c] + dy_r * qn_c;
                        d_ar += ds * s_old;
                        d_bt += ds * dv_r * kn_c;
                        d_dv += ds * bt * kn_c;
                        d_kn[hi * hd + c] += ds * bt * dv_r;
                        ds_next[s_off + r * hd + c] = ds * a_r;
                    }
                    dv_out[hi * hd + r] += d_dv;
                    for c in 0..hd {
                        let s_old = s_prev_all[s_off + r * hd + c];
                        ds_next[s_off + r * hd + c] += (-d_dv) * cache.k_norm[hoff + c];
                        d_kn[hi * hd + c] += (-d_dv) * s_old;
                    }
                    da_out[hi * hd + r] = d_ar * a_r * (1.0 - a_r);
                }
                db_out[hi] = d_bt * bt * (1.0 - bt);
            }
            for hi in 0..h {
                let hoff = t * d + hi * hd;
                let iq = cache.q_inv[t * h + hi];
                let ik = cache.k_inv[t * h + hi];
                let dot_q: f32 = (0..hd).map(|c| d_qn[hi * hd + c] * cache.q_norm[hoff + c]).sum();
                let dot_k: f32 = (0..hd).map(|c| d_kn[hi * hd + c] * cache.k_norm[hoff + c]).sum();
                for c in 0..hd {
                    d_q_all[hoff + c] = iq * (d_qn[hi * hd + c] - cache.q_norm[hoff + c] * dot_q);
                    d_k_all[hoff + c] = ik * (d_kn[hi * hd + c] - cache.k_norm[hoff + c] * dot_k);
                }
            }
        }
        matmul_add_t_batch(&l.wq, &d_q_all, &mut d_xc, t_len, d, d);
        matmul_add_t_batch(&l.wk, &d_k_all, &mut d_xc, t_len, d, d);
        matmul_add_t_batch(&l.wv, &d_v_all, &mut d_xc, t_len, d, d);
        matmul_add_t_batch(&l.w_alpha, &d_a_all, &mut d_xc, t_len, d, d);
        matmul_add_t_batch(&l.w_beta, &d_b_all, &mut d_xc, t_len, h, d);
        if gw_scale != 1.0 {
            for v in d_q_all.iter_mut() { *v *= gw_scale; }
            for v in d_k_all.iter_mut() { *v *= gw_scale; }
            for v in d_v_all.iter_mut() { *v *= gw_scale; }
            for v in d_a_all.iter_mut() { *v *= gw_scale; }
            for v in d_b_all.iter_mut() { *v *= gw_scale; }
        }
        outer_add_batch(&mut gl.wq, &d_q_all, &cache.x_conv, t_len, d, d);
        outer_add_batch(&mut gl.wk, &d_k_all, &cache.x_conv, t_len, d, d);
        outer_add_batch(&mut gl.wv, &d_v_all, &cache.x_conv, t_len, d, d);
        outer_add_batch(&mut gl.w_alpha, &d_a_all, &cache.x_conv, t_len, d, d);
        outer_add_batch(&mut gl.w_beta, &d_b_all, &cache.x_conv, t_len, h, d);
        for t in 0..t_len {
            for i in 0..d { gl.b_alpha[i] += d_a_all[t * d + i]; }
            for hi in 0..h { gl.b_beta[hi] += d_b_all[t * h + hi]; }
        }
    }

    let mut d_xn1 = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        for k in 0..CONV_K {
            let src_t = t as isize - (CONV_K as isize - 1 - k as isize);
            if src_t >= 0 {
                let s = &cache.x_n1[src_t as usize * d..(src_t as usize + 1) * d];
                let dst = &mut d_xn1[src_t as usize * d..(src_t as usize + 1) * d];
                let cw = &l.conv_w[k * d..(k + 1) * d];
                let gcw = &mut gl.conv_w[k * d..(k + 1) * d];
                let dxc = &d_xc[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += dxc[c] * cw[c];
                    gcw[c] += gw_scale * dxc[c] * s[c];
                }
            }
        }
    }
    let mut dg_n1 = vec![0.0f32; d];
    for t in 0..t_len {
        dg_n1.fill(0.0);
        rmsnorm_bwd(&cache.x_in[t * d..(t + 1) * d], &l.norm1, cache.inv1[t], &d_xn1[t * d..(t + 1) * d], &mut dx_in[t * d..(t + 1) * d], &mut dg_n1);
        axpy_f32(&mut gl.norm1, &dg_n1, gw_scale);
    }
    dx_in
}

struct GradAcc<'a> {
    dense: &'a mut RqV5Model,
    bg_map: &'a mut HashMap<usize, Vec<f32>>,
    tg_map: &'a mut HashMap<usize, Vec<f32>>,
    gw_scale: f32, // weight multiplier applied to accumulated parameter gradients
}

fn step_seq_acc(
    model: &RqV5Model,
    ids: &[u16],
    b_feat: &[f32],
    mkb_conf: f32,
    loss_start: usize,
    align_w: f32,
    _surprise_mul: f32, // reserved for future per-sample surprise weighting
    mut grad_acc: Option<GradAcc<'_>>,
) -> StepRes {
    let cfg = &model.cfg;
    let d = cfg.d;
    let ed = cfg.engram_dim;
    let v = cfg.vocab_size;
    let t_len = ids.len();
    let need_grads = grad_acc.is_some();
    if t_len < 3 {
        return StepRes {
            ce_loss: 0.0, align_loss: 0.0, n_toks: 0, mean_copy_gate: 0.0,
            expert_counts: vec![[0; N_EXPERTS]; cfg.n_layers],
        };
    }

    // 1. Token embeddings + O(1) Engram Multi-Scale N-Gram Hash Memory
    let mut x_emb = vec![0.0f32; t_len * d];
    let mut bg_idx = vec![0usize; t_len];
    let mut tg_idx = vec![0usize; t_len];
    let mut engram_f = vec![0.0f32; t_len * ed];
    let mut engram_p = vec![0.0f32; t_len * d];
    let mut engram_g = vec![0.0f32; t_len * d];
    let mut x_eng_in = vec![0.0f32; t_len * d];
    let mut engram_inv = vec![0.0f32; t_len];
    let mut x0 = vec![0.0f32; t_len * d];

    for t in 0..t_len {
        let tid = ids[t] as usize;
        let p1 = if t >= 1 { ids[t - 1] as usize } else { EOS_ID };
        let p2 = if t >= 2 { ids[t - 2] as usize } else { EOS_ID };
        let bi = engram_hash_pair(p1, tid, cfg.engram_buckets);
        let ti = engram_hash_tri(p2, p1, tid, cfg.engram_buckets);
        bg_idx[t] = bi;
        tg_idx[t] = ti;
        x_emb[t * d..(t + 1) * d].copy_from_slice(&model.tok_emb[tid * d..(tid + 1) * d]);
        let b_row = &model.engram_bg[bi * ed..(bi + 1) * ed];
        let t_row = &model.engram_tg[ti * ed..(ti + 1) * ed];
        for c in 0..ed { engram_f[t * ed + c] = 0.5 * (b_row[c] + t_row[c]); }
    }
    matmul_nt_batch(&model.w_ep, &engram_f, &mut engram_p, t_len, d, ed);
    matmul_nt_batch(&model.w_eg, &x_emb, &mut engram_g, t_len, d, d);
    for t in 0..t_len {
        for c in 0..d {
            let gv = sigmoid(engram_g[t * d + c] + model.b_eg[c]);
            engram_g[t * d + c] = gv;
            x_eng_in[t * d + c] = x_emb[t * d + c] + gv * engram_p[t * d + c];
        }
        engram_inv[t] = rmsnorm_fwd(&x_eng_in[t * d..(t + 1) * d], &model.engram_norm, &mut x0[t * d..(t + 1) * d]);
    }

    // 2. Bidirectional CMKB 1024-bit FiLM conditioning
    let mut g_raw = vec![0.0f32; d];
    let mut film_b = vec![0.0f32; d];
    matvec(&model.w_b2n[..d * B_BINS], b_feat, &mut g_raw, d, B_BINS);
    matvec(&model.w_b2n[d * B_BINS..], b_feat, &mut film_b, d, B_BINS);
    for c in 0..d {
        g_raw[c] = (g_raw[c] + model.b_b2n[c]).tanh();
        film_b[c] = (film_b[c] + model.b_b2n[d + c]).tanh() * mkb_conf;
    }
    let film_g: Vec<f32> = g_raw.iter().map(|&v| 1.0 + 0.35 * mkb_conf * v).collect();
    let mut x_cur = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        for c in 0..d { x_cur[t * d + c] = x0[t * d + c] * film_g[c] + film_b[c]; }
    }

    // 3. Hybrid Backbone with Looped Recurrent Depth Core (L0, L1, L2, [L1, L2], L3)
    let mut caches: Vec<BlockCache> = Vec::with_capacity(cfg.n_layers + 2);
    let mut exec_plan: Vec<(usize, bool)> = vec![(0, false), (1, false), (2, false)];
    if cfg.loop_passes >= 2 { exec_plan.push((1, true)); exec_plan.push((2, true)); }
    for li in 3..cfg.n_layers { exec_plan.push((li, false)); }

    let mut expert_counts = vec![[0u32; N_EXPERTS]; cfg.n_layers];
    for &(li, is_p2) in &exec_plan {
        let gp = if is_p2 { Some(if li == 1 { model.loop_gate1.as_slice() } else { model.loop_gate2.as_slice() }) } else { None };
        let (xn, cc) = block_forward(model, li, &x_cur, t_len, is_p2, gp, &mut expert_counts[li]);
        x_cur = xn;
        caches.push(cc);
    }

    // 4. Final RMSNorm
    let mut x_final = vec![0.0f32; t_len * d];
    let mut inv_f = vec![0.0f32; t_len];
    for t in 0..t_len {
        inv_f[t] = rmsnorm_fwd(&x_cur[t * d..(t + 1) * d], &model.final_norm, &mut x_final[t * d..(t + 1) * d]);
    }

    // 5. Copy-Pointer Key/Query projections
    let mut c_keys = vec![0.0f32; t_len * d];
    let mut c_queries = vec![0.0f32; t_len * d];
    let mut emb_seq = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        let tid = ids[t] as usize;
        emb_seq[t * d..(t + 1) * d].copy_from_slice(&model.tok_emb[tid * d..(tid + 1) * d]);
    }
    matmul_nt_batch(&model.w_ck, &emb_seq, &mut c_keys, t_len, d, d);
    matmul_nt_batch(&model.w_cp, &x_final, &mut c_queries, t_len, d, d);

    // 6. Batched Tied LM head + Copy-Pointer Loss!
    let ls = loss_start.clamp(1, t_len - 1);
    let act_start = ls - 1;
    let act_len = (t_len - 1) - act_start;
    let mut ce_sum = 0.0f64;
    let mut cp_sum = 0.0f64;
    let mut dx_final = vec![0.0f32; t_len * d];
    let mut d_w_ptr = vec![0.0f32; d];
    let mut d_b_ptr = 0.0f32;
    let mut d_c_keys = vec![0.0f32; t_len * d];
    let mut d_c_queries = vec![0.0f32; t_len * d];
    let cp_scale = 1.0 / (d as f32).sqrt();

    // Batched 4-token GEMM for logits over active prediction positions!
    let mut logits_all = vec![0.0f32; act_len * v];
    matmul_nt_batch(
        &model.tok_emb,
        &x_final[act_start * d..(t_len - 1) * d],
        &mut logits_all,
        act_len,
        v,
        d,
    );
    let mut d_z_all = if need_grads { vec![0.0f32; act_len * v] } else { Vec::new() };
    let mut c_scores = vec![0.0f32; t_len];

    for idx_t in 0..act_len {
        let t = act_start + idx_t;
        let tgt = ids[t + 1] as usize;
        let xf = &x_final[t * d..(t + 1) * d];
        let lg_row = &mut logits_all[idx_t * v..(idx_t + 1) * v];

        let mut mx = -1e30f32;
        for vi in 0..v { if lg_row[vi] > mx { mx = lg_row[vi]; } }
        let mut sm = 0.0f32;
        for vi in 0..v {
            let e = (lg_row[vi] - mx).exp();
            lg_row[vi] = e;
            sm += e;
        }
        let inv_s = 1.0 / sm.max(1e-12);
        for vi in 0..v { lg_row[vi] *= inv_s; }

        let pg = sigmoid(dot_f32(&model.w_ptr, xf) + model.b_ptr);
        cp_sum += pg as f64;

        let cq = &c_queries[t * d..(t + 1) * d];
        let mut cmx = -1e30f32;
        for j in 0..=t {
            let sc = dot_f32(cq, &c_keys[j * d..(j + 1) * d]) * cp_scale;
            c_scores[j] = sc;
            if sc > cmx { cmx = sc; }
        }
        let mut csm = 0.0f32;
        for j in 0..=t {
            let e = (c_scores[j] - cmx).exp();
            c_scores[j] = e;
            csm += e;
        }
        let cinv = 1.0 / csm.max(1e-12);
        let mut p_copy_tgt = 0.0f32;
        for j in 0..=t {
            c_scores[j] *= cinv;
            if ids[j] as usize == tgt { p_copy_tgt += c_scores[j]; }
        }

        let p_lm_tgt = lg_row[tgt];
        let p_mix = ((1.0 - pg) * p_lm_tgt + pg * p_copy_tgt).max(1e-9);
        ce_sum += -(p_mix as f64).ln();

        if need_grads {
            let inv_mix = 1.0 / p_mix;
            let d_pg_pre = -(p_copy_tgt - p_lm_tgt) * inv_mix * pg * (1.0 - pg);
            d_b_ptr += d_pg_pre;
            axpy_f32(&mut d_w_ptr, xf, d_pg_pre);
            axpy_f32(&mut dx_final[t * d..(t + 1) * d], &model.w_ptr, d_pg_pre);

            let w_lm = (1.0 - pg) * p_lm_tgt * inv_mix;
            let dz_row = &mut d_z_all[idx_t * v..(idx_t + 1) * v];
            for vi in 0..v { dz_row[vi] = w_lm * lg_row[vi]; }
            dz_row[tgt] -= w_lm;

            if p_copy_tgt > 0.0 {
                let w_cp = pg * inv_mix;
                for j in 0..=t {
                    let ind = if ids[j] as usize == tgt { 1.0f32 } else { 0.0f32 };
                    let d_sc = -w_cp * c_scores[j] * (ind - p_copy_tgt) * cp_scale;
                    if d_sc != 0.0 {
                        axpy_f32(&mut d_c_queries[t * d..(t + 1) * d], &c_keys[j * d..(j + 1) * d], d_sc);
                        axpy_f32(&mut d_c_keys[j * d..(j + 1) * d], cq, d_sc);
                    }
                }
            }
        }
    }

    // 7. Reverse CMKB alignment MSE loss
    let last_xf = &x_final[(t_len - 1) * d..t_len * d];
    let mut z_raw = vec![0.0f32; B_BINS];
    let mut mse = 0.0f32;
    for i in 0..B_BINS {
        let z = (dot_f32(&model.w_n2b[i * d..(i + 1) * d], last_xf) + model.b_n2b[i]).tanh();
        z_raw[i] = z;
        let diff = z - b_feat[i];
        mse += diff * diff;
    }
    let align_loss = (align_w * mse / B_BINS as f32) as f64;
    let ce_mean = ce_sum / act_len.max(1) as f64;

    let Some(ga) = grad_acc.as_mut() else {
        return StepRes {
            ce_loss: ce_mean, align_loss, n_toks: act_len,
            mean_copy_gate: cp_sum / act_len.max(1) as f64, expert_counts,
        };
    };

    let gw_seq = ga.gw_scale;
    let inv_n = 1.0 / act_len.max(1) as f32;
    let ce_scale = inv_n * gw_seq;
    let g = &mut *ga.dense;

    // 6b. Batched LM head backward BEFORE dividing dx_final by act_len (so both copy-gate & LM-head get exact 1/act_len!)
    matmul_add_t_batch(
        &model.tok_emb,
        &d_z_all,
        &mut dx_final[act_start * d..(t_len - 1) * d],
        act_len,
        v,
        d,
    );
    for x in dx_final.iter_mut() { *x *= inv_n; }
    for x in d_c_keys.iter_mut() { *x *= inv_n; }
    for x in d_c_queries.iter_mut() { *x *= inv_n; }

    for v_idx in 0..d_z_all.len() { d_z_all[v_idx] *= ce_scale; }
    outer_add_batch(
        &mut g.tok_emb,
        &d_z_all,
        &x_final[act_start * d..(t_len - 1) * d],
        act_len,
        v,
        d,
    );

    // Copy gate grad
    axpy_f32(&mut g.w_ptr, &d_w_ptr, ce_scale);
    g.b_ptr += d_b_ptr * ce_scale;

    // Copy-Pointer Key/Query backward
    matmul_add_t_batch(&model.w_cp, &d_c_queries, &mut dx_final, t_len, d, d);
    let mut d_emb_seq = vec![0.0f32; t_len * d];
    matmul_add_t_batch(&model.w_ck, &d_c_keys, &mut d_emb_seq, t_len, d, d);
    for t in 0..t_len {
        let tid = ids[t] as usize;
        axpy_f32(&mut g.tok_emb[tid * d..(tid + 1) * d], &d_emb_seq[t * d..(t + 1) * d], gw_seq);
    }
    if gw_seq != 1.0 {
        for x in d_c_queries.iter_mut() { *x *= gw_seq; }
        for x in d_c_keys.iter_mut() { *x *= gw_seq; }
    }
    outer_add_batch(&mut g.w_cp, &d_c_queries, &x_final, t_len, d, d);
    outer_add_batch(&mut g.w_ck, &d_c_keys, &emb_seq, t_len, d, d);

    // 7b. Reverse CMKB alignment MSE backward
    let align_scale = 2.0 * align_w / B_BINS as f32;
    let mut dz_pre = vec![0.0f32; B_BINS];
    for i in 0..B_BINS {
        dz_pre[i] = align_scale * (z_raw[i] - b_feat[i]) * (1.0 - z_raw[i] * z_raw[i]);
    }
    matvec_add_t(&model.w_n2b, &dz_pre, &mut dx_final[(t_len - 1) * d..t_len * d], B_BINS, d);
    for i in 0..B_BINS {
        let gs = dz_pre[i] * gw_seq;
        g.b_n2b[i] += gs;
        axpy_f32(&mut g.w_n2b[i * d..(i + 1) * d], last_xf, gs);
    }

    // 8. Final RMSNorm backward
    let mut dx_cur = vec![0.0f32; t_len * d];
    let mut dg_f = vec![0.0f32; d];
    for t in 0..t_len {
        rmsnorm_bwd(&x_cur[t * d..(t + 1) * d], &model.final_norm, inv_f[t], &dx_final[t * d..(t + 1) * d], &mut dx_cur[t * d..(t + 1) * d], &mut dg_f);
    }
    axpy_f32(&mut g.final_norm, &dg_f, gw_seq);

    // 9. Hybrid Backbone backward (reverse execution order)
    for cc in caches.iter().rev() {
        dx_cur = block_backward(model, cc, &dx_cur, g, gw_seq);
    }

    // 10. CMKB FiLM backward
    let mut dx0 = vec![0.0f32; t_len * d];
    let mut d_fg = vec![0.0f32; d];
    let mut d_fb = vec![0.0f32; d];
    for t in 0..t_len {
        for c in 0..d {
            let dy = dx_cur[t * d + c];
            dx0[t * d + c] = dy * film_g[c];
            d_fg[c] += dy * x0[t * d + c];
            d_fb[c] += dy;
        }
    }
    for c in 0..d {
        let dg_pre = d_fg[c] * 0.35 * mkb_conf * (1.0 - g_raw[c] * g_raw[c]) * gw_seq;
        let fb_t = if mkb_conf.abs() > 1e-12 { film_b[c] / mkb_conf } else { 0.0 };
        let db_pre = d_fb[c] * mkb_conf * (1.0 - fb_t * fb_t) * gw_seq;
        g.b_b2n[c] += dg_pre;
        axpy_f32(&mut g.w_b2n[c * B_BINS..(c + 1) * B_BINS], b_feat, dg_pre);
        g.b_b2n[d + c] += db_pre;
        axpy_f32(&mut g.w_b2n[(d + c) * B_BINS..(d + c + 1) * B_BINS], b_feat, db_pre);
    }

    // 11. Engram Norm + Gate + Projection + Sparse Buckets + Input TokEmb backward
    let mut dx_eng_in = vec![0.0f32; t_len * d];
    let mut dg_en = vec![0.0f32; d];
    for t in 0..t_len {
        rmsnorm_bwd(&x_eng_in[t * d..(t + 1) * d], &model.engram_norm, engram_inv[t], &dx0[t * d..(t + 1) * d], &mut dx_eng_in[t * d..(t + 1) * d], &mut dg_en);
    }
    axpy_f32(&mut g.engram_norm, &dg_en, gw_seq);

    let mut dx_emb = dx_eng_in.clone();
    let mut d_ep = vec![0.0f32; t_len * d];
    let mut d_eg_pre = vec![0.0f32; t_len * d];
    for t in 0..t_len {
        for c in 0..d {
            let de = dx_eng_in[t * d + c];
            let gv = engram_g[t * d + c];
            d_ep[t * d + c] = de * gv;
            d_eg_pre[t * d + c] = de * engram_p[t * d + c] * gv * (1.0 - gv);
        }
    }
    matmul_add_t_batch(&model.w_eg, &d_eg_pre, &mut dx_emb, t_len, d, d);
    let mut d_ef = vec![0.0f32; t_len * ed];
    matmul_add_t_batch(&model.w_ep, &d_ep, &mut d_ef, t_len, d, ed);

    if gw_seq != 1.0 {
        for x in d_ep.iter_mut() { *x *= gw_seq; }
        for x in d_eg_pre.iter_mut() { *x *= gw_seq; }
    }
    outer_add_batch(&mut g.w_ep, &d_ep, &engram_f, t_len, d, ed);
    outer_add_batch(&mut g.w_eg, &d_eg_pre, &x_emb, t_len, d, d);
    for t in 0..t_len {
        axpy_f32(&mut g.b_eg, &d_eg_pre[t * d..(t + 1) * d], 1.0);
    }

    let eff_scale = 0.5 * gw_seq;
    for t in 0..t_len {
        let tid = ids[t] as usize;
        axpy_f32(&mut g.tok_emb[tid * d..(tid + 1) * d], &dx_emb[t * d..(t + 1) * d], gw_seq);
        let de_row = &d_ef[t * ed..(t + 1) * ed];
        let bg_slot = ga.bg_map.entry(bg_idx[t]).or_insert_with(|| vec![0.0; ed]);
        axpy_f32(bg_slot, de_row, eff_scale);
        let tg_slot = ga.tg_map.entry(tg_idx[t]).or_insert_with(|| vec![0.0; ed]);
        axpy_f32(tg_slot, de_row, eff_scale);
    }

    StepRes {
        ce_loss: ce_mean,
        align_loss,
        n_toks: act_len,
        mean_copy_gate: cp_sum / act_len.max(1) as f64,
        expert_counts,
    }
}

// ============================================================================
// Sparse-Aware AdamW Optimizer + DeepSeek-V3 Router Bias Load Balancer
// ============================================================================

fn grad_global_norm_sq(
    grad: &RqV5Model,
    bg_map: &HashMap<usize, Vec<f32>>,
    tg_map: &HashMap<usize, Vec<f32>>,
) -> f64 {
    let mut s = (grad.b_ptr as f64) * (grad.b_ptr as f64);
    for sl in grad.dense_slices() {
        for &v in sl {
            let fv = v as f64;
            if fv.is_finite() { s += fv * fv; }
        }
    }
    for v in bg_map.values() {
        for &x in v {
            let fx = x as f64;
            if fx.is_finite() { s += fx * fx; }
        }
    }
    for v in tg_map.values() {
        for &x in v {
            let fx = x as f64;
            if fx.is_finite() { s += fx * fx; }
        }
    }
    s
}

fn adamw_update_sparse(
    model: &mut RqV5Model,
    grad: &RqV5Model,
    bg_map: &HashMap<usize, Vec<f32>>,
    tg_map: &HashMap<usize, Vec<f32>>,
    opt: &mut OptState,
    lr: f32,
    wd: f32,
    clip_norm: f32,
) -> f64 {
    let g_norm = grad_global_norm_sq(grad, bg_map, tg_map).sqrt();
    let clip = if g_norm > clip_norm as f64 && g_norm.is_finite() {
        (clip_norm as f64 / g_norm) as f32
    } else {
        1.0f32
    };

    opt.t += 1;
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;
    let step_i = (opt.t.min(500_000)) as i32;
    let bc1 = 1.0 - b1.powi(step_i);
    let bc2 = 1.0 - b2.powi(step_i);
    let d_dim = model.cfg.d;

    let mut off = 0usize;
    let grad_slices = grad.dense_slices();
    let mut param_slices = model.dense_slices_mut();
    for (p_sl, g_sl) in param_slices.iter_mut().zip(grad_slices.iter()) {
        let len = p_sl.len();
        let decay = if len > d_dim { wd } else { 0.0 };
        let m_sl = &mut opt.m_dense[off..off + len];
        let v_sl = &mut opt.v_dense[off..off + len];
        for i in 0..len {
            let mut gi = g_sl[i] * clip;
            if !gi.is_finite() { gi = 0.0; }
            let m = b1 * m_sl[i] + (1.0 - b1) * gi;
            let v = b2 * v_sl[i] + (1.0 - b2) * gi * gi;
            m_sl[i] = m;
            v_sl[i] = v;
            let mh = m / bc1;
            let vh = v / bc2;
            p_sl[i] -= lr * (mh / (vh.sqrt() + eps) + decay * p_sl[i]);
        }
        off += len;
    }

    // Copy gate bias scalar (mild LR so copy behavior converges cleanly without runaway)
    let mut gb = grad.b_ptr * clip * 0.5;
    if !gb.is_finite() { gb = 0.0; }
    opt.m_bptr = b1 * opt.m_bptr + (1.0 - b1) * gb;
    opt.v_bptr = b2 * opt.v_bptr + (1.0 - b2) * gb * gb;
    model.b_ptr = (model.b_ptr - lr * (opt.m_bptr / bc1) / ((opt.v_bptr / bc2).sqrt() + eps)).clamp(-5.0, 1.5);

    // Lazy sparse AdamW for Engram Bigram & Trigram rows
    let ed = model.cfg.engram_dim;
    let sparse_lr = lr * 1.4;
    let sparse_wd = wd * 0.1;
    for (&bi, g_row) in bg_map {
        opt.t_bg[bi] = opt.t_bg[bi].saturating_add(1);
        let u = (opt.t_bg[bi].min(500_000)) as i32;
        let b1u = 1.0 - b1.powi(u);
        let b2u = 1.0 - b2.powi(u);
        let r0 = bi * ed;
        let p_row = &mut model.engram_bg[r0..r0 + ed];
        let m_row = &mut opt.m_bg[r0..r0 + ed];
        let v_row = &mut opt.v_bg[r0..r0 + ed];
        for c in 0..ed {
            let mut gi = g_row[c] * clip;
            if !gi.is_finite() { gi = 0.0; }
            m_row[c] = b1 * m_row[c] + (1.0 - b1) * gi;
            v_row[c] = b2 * v_row[c] + (1.0 - b2) * gi * gi;
            let mh = m_row[c] / b1u;
            let vh = v_row[c] / b2u;
            p_row[c] -= sparse_lr * (mh / (vh.sqrt() + eps) + sparse_wd * p_row[c]);
        }
    }
    for (&ti, g_row) in tg_map {
        opt.t_tg[ti] = opt.t_tg[ti].saturating_add(1);
        let u = (opt.t_tg[ti].min(500_000)) as i32;
        let b1u = 1.0 - b1.powi(u);
        let b2u = 1.0 - b2.powi(u);
        let r0 = ti * ed;
        let p_row = &mut model.engram_tg[r0..r0 + ed];
        let m_row = &mut opt.m_tg[r0..r0 + ed];
        let v_row = &mut opt.v_tg[r0..r0 + ed];
        for c in 0..ed {
            let mut gi = g_row[c] * clip;
            if !gi.is_finite() { gi = 0.0; }
            m_row[c] = b1 * m_row[c] + (1.0 - b1) * gi;
            v_row[c] = b2 * v_row[c] + (1.0 - b2) * gi * gi;
            let mh = m_row[c] / b1u;
            let vh = v_row[c] / b2u;
            p_row[c] -= sparse_lr * (mh / (vh.sqrt() + eps) + sparse_wd * p_row[c]);
        }
    }

    g_norm
}

fn update_router_bias(model: &mut RqV5Model, counts: &[[u32; N_EXPERTS]]) {
    let target = 1.0f32 / N_EXPERTS as f32;
    let gamma = 0.002f32;
    for (li, l) in model.layers.iter_mut().enumerate() {
        let tot: u32 = counts[li].iter().sum();
        if tot == 0 { continue; }
        let inv_tot = 1.0 / tot as f32;
        for ei in 0..N_EXPERTS {
            let frac = counts[li][ei] as f32 * inv_tot;
            let delta = if frac < target - 0.01 {
                gamma
            } else if frac > target + 0.01 {
                -gamma
            } else {
                0.0
            };
            l.router_bias[ei] = (l.router_bias[ei] + delta).clamp(-1.2, 1.2);
        }
    }
}

// ============================================================================
// True O(1) Incremental Stateful Decoder (`DecodeState`)
// ============================================================================

struct SlotDecodeState {
    li: usize,
    is_loop_pass2: bool,
    conv_hist: Vec<f32>, // (CONV_K - 1) * d
    k_buf: Vec<f32>,     // Attn: seq_len * d
    v_buf: Vec<f32>,     // Attn: seq_len * d
    s_cur: Vec<f32>,     // DeltaNet: h * hd * hd
}

struct DecodeState {
    exec_slots: Vec<SlotDecodeState>,
    film_g: Vec<f32>,
    film_b: Vec<f32>,
    cp_ids: Vec<u16>,
    cp_keys: Vec<f32>,
    prev1: usize,
    prev2: usize,
    pos: usize,
}

impl DecodeState {
    fn new(model: &RqV5Model, b_feat: &[f32], mkb_conf: f32) -> Self {
        let cfg = &model.cfg;
        let d = cfg.d;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();

        let mut g_raw = vec![0.0f32; d];
        let mut film_b = vec![0.0f32; d];
        matvec(&model.w_b2n[..d * B_BINS], b_feat, &mut g_raw, d, B_BINS);
        matvec(&model.w_b2n[d * B_BINS..], b_feat, &mut film_b, d, B_BINS);
        let mut film_g = vec![0.0f32; d];
        for c in 0..d {
            film_g[c] = 1.0 + 0.35 * mkb_conf * (g_raw[c] + model.b_b2n[c]).tanh();
            film_b[c] = (film_b[c] + model.b_b2n[d + c]).tanh() * mkb_conf;
        }

        let mut plan: Vec<(usize, bool)> = vec![(0, false), (1, false), (2, false)];
        if cfg.loop_passes >= 2 { plan.push((1, true)); plan.push((2, true)); }
        for li in 3..cfg.n_layers { plan.push((li, false)); }

        let exec_slots = plan.into_iter().map(|(li, is_p2)| {
            let is_attn = model.layers[li].is_attn;
            SlotDecodeState {
                li,
                is_loop_pass2: is_p2,
                conv_hist: vec![0.0; (CONV_K - 1) * d],
                k_buf: if is_attn { vec![0.0; cfg.seq_len * d] } else { Vec::new() },
                v_buf: if is_attn { vec![0.0; cfg.seq_len * d] } else { Vec::new() },
                s_cur: if is_attn { Vec::new() } else { vec![0.0; h * hd * hd] },
            }
        }).collect();

        Self {
            exec_slots,
            film_g,
            film_b,
            cp_ids: Vec::with_capacity(cfg.seq_len + 32),
            cp_keys: Vec::with_capacity((cfg.seq_len + 32) * d),
            prev1: EOS_ID,
            prev2: EOS_ID,
            pos: 0,
        }
    }

    fn step_token(&mut self, model: &RqV5Model, tid: usize, need_probs: bool) -> (Vec<f32>, f32) {
        self.step_token_capped(model, tid, need_probs, None)
    }

    fn step_token_capped(
        &mut self,
        model: &RqV5Model,
        tid: usize,
        need_probs: bool,
        copy_cap: Option<f32>,
    ) -> (Vec<f32>, f32) {
        let cfg = &model.cfg;
        let d = cfg.d;
        let h = cfg.n_heads;
        let hd = cfg.head_dim();
        let ed = cfg.engram_dim;
        let ff = cfg.ffn_exp;
        let v = cfg.vocab_size;

        // 1. O(1) Engram N-gram lookup + gate + FiLM
        let bi = engram_hash_pair(self.prev1, tid, cfg.engram_buckets);
        let ti = engram_hash_tri(self.prev2, self.prev1, tid, cfg.engram_buckets);
        let x_emb = &model.tok_emb[tid * d..(tid + 1) * d];
        let b_row = &model.engram_bg[bi * ed..(bi + 1) * ed];
        let t_row = &model.engram_tg[ti * ed..(ti + 1) * ed];
        let mut ef = vec![0.0f32; ed];
        for c in 0..ed { ef[c] = 0.5 * (b_row[c] + t_row[c]); }
        let mut ep = vec![0.0f32; d];
        let mut eg = vec![0.0f32; d];
        matvec(&model.w_ep, &ef, &mut ep, d, ed);
        matvec(&model.w_eg, x_emb, &mut eg, d, d);
        let mut x_eng = vec![0.0f32; d];
        for c in 0..d {
            let gv = sigmoid(eg[c] + model.b_eg[c]);
            x_eng[c] = x_emb[c] + gv * ep[c];
        }
        let mut x0 = vec![0.0f32; d];
        rmsnorm_fwd(&x_eng, &model.engram_norm, &mut x0);
        let mut x_cur = vec![0.0f32; d];
        for c in 0..d { x_cur[c] = x0[c] * self.film_g[c] + self.film_b[c]; }

        self.prev2 = self.prev1;
        self.prev1 = tid;

        // Reuse scratch buffers across slots
        let mut x_n1 = vec![0.0f32; d];
        let mut x_conv = vec![0.0f32; d];
        let mut qv = vec![0.0f32; d];
        let mut kv = vec![0.0f32; d];
        let mut vv = vec![0.0f32; d];
        let mut y_mix = vec![0.0f32; d];
        let mut x_mid = vec![0.0f32; d];
        let mut x_n2 = vec![0.0f32; d];
        let mut r_probs = [0.0f32; N_EXPERTS];
        let mut exp_g = vec![0.0f32; ff];
        let mut exp_u = vec![0.0f32; ff];
        let mut exp_h = vec![0.0f32; ff];
        let mut delta_ffn = vec![0.0f32; d];
        let mut a_vec = vec![0.0f32; d];
        let mut b_vec = vec![0.0f32; h];

        let pos = self.pos;
        let ring_slot = pos % cfg.seq_len;

        // 2. Execute each layer slot in O(1) incremental state
        for slot in &mut self.exec_slots {
            let l = &model.layers[slot.li];
            rmsnorm_fwd(&x_cur, &l.norm1, &mut x_n1);

            // Causal 1D depthwise conv (CONV_K = 3)
            for c in 0..d {
                x_conv[c] = l.conv_w[c] * slot.conv_hist[c]
                    + l.conv_w[d + c] * slot.conv_hist[d + c]
                    + l.conv_w[2 * d + c] * x_n1[c];
            }
            slot.conv_hist.copy_within(d..2 * d, 0);
            slot.conv_hist[d..2 * d].copy_from_slice(&x_n1);

            y_mix.fill(0.0);
            if l.is_attn {
                matvec(&l.wq, &x_conv, &mut qv, d, d);
                matvec(&l.wk, &x_conv, &mut kv, d, d);
                matvec(&l.wv, &x_conv, &mut vv, d, d);
                for hi in 0..h {
                    let off = hi * hd;
                    for p in (0..hd).step_by(2) {
                        let ang = pos as f32 / 10000.0f32.powf(p as f32 / hd as f32);
                        let (sn, cs) = ang.sin_cos();
                        let qa = qv[off + p]; let qb = qv[off + p + 1];
                        qv[off + p] = qa * cs - qb * sn; qv[off + p + 1] = qa * sn + qb * cs;
                        let ka = kv[off + p]; let kb = kv[off + p + 1];
                        kv[off + p] = ka * cs - kb * sn; kv[off + p + 1] = ka * sn + kb * cs;
                    }
                }
                slot.k_buf[ring_slot * d..(ring_slot + 1) * d].copy_from_slice(&kv);
                slot.v_buf[ring_slot * d..(ring_slot + 1) * d].copy_from_slice(&vv);

                let win_start = pos.saturating_sub(cfg.seq_len - 1);
                let win_len = pos - win_start + 1;
                let scale = 1.0 / (hd as f32).sqrt();
                let mut scores = vec![0.0f32; win_len];
                for hi in 0..h {
                    let qh = &qv[hi * hd..(hi + 1) * hd];
                    let mut mx = -1e30f32;
                    for (wi, j) in (win_start..=pos).enumerate() {
                        let rs = j % cfg.seq_len;
                        let kh = &slot.k_buf[rs * d + hi * hd..rs * d + (hi + 1) * hd];
                        let sc = dot_f32(qh, kh) * scale;
                        scores[wi] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut sm = 0.0f32;
                    for sc in scores.iter_mut() { *sc = (*sc - mx).exp(); sm += *sc; }
                    let inv_s = 1.0 / sm.max(1e-12);
                    let dst = &mut y_mix[hi * hd..(hi + 1) * hd];
                    for (wi, j) in (win_start..=pos).enumerate() {
                        let p = scores[wi] * inv_s;
                        let rs = j % cfg.seq_len;
                        let vh = &slot.v_buf[rs * d + hi * hd..rs * d + (hi + 1) * hd];
                        for c in 0..hd { dst[c] += p * vh[c]; }
                    }
                }
            } else {
                matvec(&l.wq, &x_conv, &mut qv, d, d);
                matvec(&l.wk, &x_conv, &mut kv, d, d);
                matvec(&l.wv, &x_conv, &mut vv, d, d);
                matvec(&l.w_alpha, &x_conv, &mut a_vec, d, d);
                matvec(&l.w_beta, &x_conv, &mut b_vec, h, d);
                for i in 0..d { a_vec[i] = sigmoid(a_vec[i] + l.b_alpha[i]); }
                for hi in 0..h {
                    let bt = sigmoid(b_vec[hi] + l.b_beta[hi]);
                    let hoff = hi * hd;
                    let iq = 1.0 / (dot_f32(&qv[hoff..hoff + hd], &qv[hoff..hoff + hd]) + 1e-5).sqrt();
                    let ik = 1.0 / (dot_f32(&kv[hoff..hoff + hd], &kv[hoff..hoff + hd]) + 1e-5).sqrt();
                    for c in 0..hd {
                        qv[hoff + c] *= iq;
                        kv[hoff + c] *= ik;
                    }
                    let s_off = hi * hd * hd;
                    for r in 0..hd {
                        let row = &mut slot.s_cur[s_off + r * hd..s_off + (r + 1) * hd];
                        let a_r = a_vec[hoff + r];
                        let pred = dot_f32(row, &kv[hoff..hoff + hd]);
                        let dv = vv[hoff + r] - pred;
                        let mut yv = 0.0f32;
                        for c in 0..hd {
                            let ns = a_r * row[c] + bt * dv * kv[hoff + c];
                            row[c] = ns;
                            yv += ns * qv[hoff + c];
                        }
                        y_mix[hoff + r] = yv;
                    }
                }
            }

            x_mid.copy_from_slice(&x_cur);
            matvec_add(&l.wo, &y_mix, &mut x_mid, d, d);

            rmsnorm_fwd(&x_mid, &l.norm2, &mut x_n2);
            matvec(&l.w_router, &x_n2, &mut r_probs, N_EXPERTS, d);
            let mut mx = -1e30f32;
            for ei in 0..N_EXPERTS { if r_probs[ei] > mx { mx = r_probs[ei]; } }
            let mut sm = 0.0f32;
            for ei in 0..N_EXPERTS { r_probs[ei] = (r_probs[ei] - mx).exp(); sm += r_probs[ei]; }
            let inv_s = 1.0 / sm.max(1e-12);
            for ei in 0..N_EXPERTS { r_probs[ei] *= inv_s; }

            let mut order: [usize; N_EXPERTS] = [0, 1, 2, 3, 4, 5];
            order.sort_by(|&a, &b| {
                let sa = r_probs[a] + l.router_bias[a];
                let sb = r_probs[b] + l.router_bias[b];
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
            let (i0, i1) = (order[0], order[1]);
            let psum = (r_probs[i0] + r_probs[i1]).max(1e-12);
            let top_w = [r_probs[i0] / psum, r_probs[i1] / psum];

            delta_ffn.fill(0.0);
            for &(ei, wt) in [(i0, top_w[0]), (i1, top_w[1])].iter() {
                let exp = &l.experts[ei];
                matvec(&exp.w_gate, &x_n2, &mut exp_g, ff, d);
                matvec(&exp.w_up, &x_n2, &mut exp_u, ff, d);
                for r in 0..ff { exp_h[r] = silu(exp_g[r]) * exp_u[r]; }
                for r in 0..d {
                    delta_ffn[r] += wt * dot_f32(&exp.w_down[r * ff..(r + 1) * ff], &exp_h);
                }
            }

            if slot.is_loop_pass2 {
                let gp = if slot.li == 1 { &model.loop_gate1 } else { &model.loop_gate2 };
                for c in 0..d {
                    let lg = sigmoid(gp[c]);
                    let dv = (x_mid[c] - x_cur[c]) + delta_ffn[c];
                    x_cur[c] += lg * dv;
                }
            } else {
                for c in 0..d { x_cur[c] = x_mid[c] + delta_ffn[c]; }
            }
        }

        // 3. Copy-Pointer Key cache (must update on every token so future copy pointer matches full forward!)
        let mut ck = vec![0.0f32; d];
        matvec(&model.w_ck, x_emb, &mut ck, d, d);
        self.cp_ids.push(tid as u16);
        self.cp_keys.extend_from_slice(&ck);
        self.pos += 1;

        if !need_probs {
            return (Vec::new(), 0.0);
        }

        // 4. Final RMSNorm + Tied LM Head + Copy-Pointer Mixture Probabilities
        let mut x_final = vec![0.0f32; d];
        rmsnorm_fwd(&x_cur, &model.final_norm, &mut x_final);

        let mut logits = vec![0.0f32; v];
        matvec(&model.tok_emb, &x_final, &mut logits, v, d);
        let mut mx = -1e30f32;
        for &lv in &logits { if lv > mx { mx = lv; } }
        let mut sm = 0.0f32;
        for lv in logits.iter_mut() { *lv = (*lv - mx).exp(); sm += *lv; }
        let inv_s = 1.0 / sm.max(1e-12);
        for lv in logits.iter_mut() { *lv *= inv_s; }

        let mut pg = sigmoid(dot_f32(&model.w_ptr, &x_final) + model.b_ptr);
        if let Some(cap) = copy_cap {
            if pg > cap { pg = cap; }
        }
        let mut cq = vec![0.0f32; d];
        matvec(&model.w_cp, &x_final, &mut cq, d, d);

        let n_cp = self.cp_ids.len();
        let cp_scale = 1.0 / (d as f32).sqrt();
        let mut cs = vec![0.0f32; n_cp];
        let mut cmx = -1e30f32;
        for j in 0..n_cp {
            let sc = dot_f32(&cq, &self.cp_keys[j * d..(j + 1) * d]) * cp_scale;
            cs[j] = sc;
            if sc > cmx { cmx = sc; }
        }
        let mut csm = 0.0f32;
        for v_c in cs.iter_mut() { *v_c = (*v_c - cmx).exp(); csm += *v_c; }
        let cinv = 1.0 / csm.max(1e-12);

        for lv in logits.iter_mut() { *lv *= 1.0 - pg; }
        for j in 0..n_cp {
            let tid_j = self.cp_ids[j] as usize;
            if tid_j < v {
                logits[tid_j] += pg * cs[j] * cinv;
            }
        }
        (logits, pg)
    }
}

// ============================================================================
// Autoregressive Reply Generator (O(1) Decode + Thinking Mode)
// ============================================================================

struct GenOutput {
    reply: String,
    think_trace: String,
    abstained: bool,
    mean_copy_gate: f64,
    decode_tok_per_sec: f64,
    gen_tokens: usize,
}

fn sample_from_probs(
    probs: &[f32],
    temp: f32,
    top_k: usize,
    rng: &mut Rng,
) -> usize {
    let v = probs.len();
    let mut best_id = 0usize;
    let mut best_p = -1.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_p { best_p = p; best_id = i; }
    }
    if temp <= 0.02 || top_k <= 1 {
        return best_id;
    }
    let mut cands: Vec<(usize, f32)> = probs.iter().enumerate()
        .filter(|&(_, &p)| p > 1e-8)
        .map(|(i, &p)| (i, p))
        .collect();
    if cands.is_empty() { return best_id; }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    cands.truncate(top_k.min(v));

    let inv_t = 1.0 / temp;
    let mut w_sum = 0.0f32;
    let mut weights = Vec::with_capacity(cands.len());
    for &(id, p) in &cands {
        let w = p.ln().mul_add(inv_t, 0.0).exp();
        weights.push((id, w));
        w_sum += w;
    }
    if w_sum <= 0.0 || !w_sum.is_finite() { return best_id; }
    let mut r = rng.next_f32() * w_sum;
    for &(id, w) in &weights {
        r -= w;
        if r <= 0.0 { return id; }
    }
    weights[0].0
}

fn generate_reply(
    model: &RqV5Model,
    tok: &Bpe4k,
    prompt_str: &str,
    b_feat: &[f32],
    mkb_conf: f32,
    max_new: usize,
    temp: f32,
    top_k: usize,
    seed: u64,
    thinking_mode: &str, // "auto" | "on" | "off"
) -> GenOutput {
    let ids_u16 = tok.encode(prompt_str);
    if ids_u16.is_empty() {
        return GenOutput {
            reply: String::new(), think_trace: String::new(), abstained: false,
            mean_copy_gate: 0.0, decode_tok_per_sec: 0.0, gen_tokens: 0,
        };
    }

    let has_mem = !prompt_str.contains("<mem> </mem>");
    let copy_cap = Some(if has_mem { 0.45 } else { 0.30 });

    let t0 = Instant::now();
    let mut st = DecodeState::new(model, b_feat, mkb_conf);
    let n_prompt = ids_u16.len();
    for i in 0..n_prompt - 1 {
        st.step_token_capped(model, ids_u16[i] as usize, false, copy_cap);
    }
    let (mut cur_probs, mut cur_pg) = st.step_token_capped(model, ids_u16[n_prompt - 1] as usize, true, copy_cap);

    let mut rng = Rng::new(seed);
    let mut think_ids: Vec<u16> = Vec::new();
    let mut ans_ids: Vec<u16> = Vec::new();
    let mut recent_ans: Vec<usize> = Vec::new();
    let mut in_think = false;
    let mut finished_think = false;
    let mut abstained = false;
    let mut pg_sum = 0.0f64;
    let mut n_gen = 0usize;
    let max_think = 84usize;
    let total_budget = max_new + if thinking_mode == "off" { 0 } else { max_think };

    // Optional forced Thinking Mode start
    if thinking_mode == "on" {
        in_think = true;
        pg_sum += cur_pg as f64;
        n_gen += 1;
        let (np, npg) = st.step_token_capped(model, THINK_OPEN_ID, true, copy_cap);
        cur_probs = np;
        cur_pg = npg;
    }

    for step in 0..total_budget {
        if st.pos + 2 >= model.cfg.seq_len && !in_think { break; }
        let mut probs = cur_probs;
        // Mask structural prompt tags from generation
        probs[USR_ID] = 0.0;
        probs[BOT_ID] = 0.0;
        probs[MEM_OPEN_ID] = 0.0;
        probs[MEM_CLOSE_ID] = 0.0;

        if in_think {
            probs[THINK_OPEN_ID] = 0.0;
            probs[IDK_ID] = 0.0;
            probs[EOS_ID] = 0.0; // must close </think> before stopping!
            if think_ids.len() < 4 { probs[THINK_CLOSE_ID] = 0.0; }
        } else {
            probs[THINK_CLOSE_ID] = 0.0;
            if finished_think || thinking_mode == "off" || step > 0 {
                probs[THINK_OPEN_ID] = 0.0;
            }
            if ans_ids.is_empty() { probs[EOS_ID] = 0.0; }
        }

        // Mild repetition penalty & trigram cycle suppression on non-numeric answer tokens
        let history = if in_think { &think_ids } else { &ans_ids };
        let hlen = history.len();
        if !in_think {
            let win = hlen.saturating_sub(24);
            for &prev_id in &history[win..] {
                let pi = prev_id as usize;
                if !tok.is_numeric_or_punct(pi) && pi >= BYTE_OFFSET {
                    probs[pi] *= 0.82;
                }
            }
        }
        if hlen >= 2 {
            let a = history[hlen - 2];
            let b = history[hlen - 1];
            for k in 0..hlen - 2 {
                if history[k] == a && history[k + 1] == b {
                    let cyc = history[k + 2] as usize;
                    if cyc >= BYTE_OFFSET && !tok.is_numeric_or_punct(cyc) {
                        probs[cyc] *= 0.15;
                    }
                }
            }
        }
        // Prevent immediate identical consecutive repeat of multi-char word outside numbers
        if let Some(&last_id) = history.last() {
            let li = last_id as usize;
            if li >= BYTE_OFFSET && !tok.is_numeric_or_punct(li) {
                probs[li] *= 0.45;
            }
        }

        let step_temp = if in_think {
            if temp > 0.01 { temp.min(0.20) } else { 0.0 }
        } else {
            temp
        };
        let step_topk = if in_think { top_k.min(8) } else { top_k };

        let next_id = if in_think && (think_ids.len() >= max_think || st.pos + 12 >= model.cfg.seq_len) {
            THINK_CLOSE_ID
        } else {
            sample_from_probs(&probs, step_temp, step_topk, &mut rng)
        };

        pg_sum += cur_pg as f64;
        n_gen += 1;

        if next_id == EOS_ID { break; }
        if next_id == THINK_OPEN_ID {
            in_think = true;
        } else if next_id == THINK_CLOSE_ID {
            in_think = false;
            finished_think = true;
        } else if next_id == IDK_ID {
            abstained = true;
            break;
        } else if in_think {
            think_ids.push(next_id as u16);
        } else {
            ans_ids.push(next_id as u16);
            recent_ans.push(next_id);
            if ans_ids.len() >= max_new { break; }
        }

        let (np, npg) = st.step_token_capped(model, next_id, true, copy_cap);
        cur_probs = np;
        cur_pg = npg;
    }

    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let reply = tok.decode(&ans_ids).trim().to_string();
    let think_trace = tok.decode(&think_ids).trim().to_string();
    GenOutput {
        reply,
        think_trace,
        abstained,
        mean_copy_gate: pg_sum / n_gen.max(1) as f64,
        decode_tok_per_sec: n_gen as f64 / dt,
        gen_tokens: n_gen,
    }
}

// ============================================================================
// Corpus Loader & Exact CMKB Precomputation
// ============================================================================

struct SeqSample {
    ids: Vec<u16>,
    loss_start: usize,
    b_feat: Vec<f32>,
    mkb_conf: f32,
}

fn clean_cmkb_trace_for_mem(raw: &str) -> String {
    raw.replace('_', " ").replace(':', " : ").trim().to_string()
}

fn load_corpus_lines(
    path: &str,
    tok: &Bpe4k,
    cmkb: &CognitiveMkb,
    max_seq: usize,
) -> io::Result<Vec<SeqSample>> {
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() { continue; }
        let mut ids = tok.encode(l);
        if ids.len() < 4 { continue; }
        if ids.len() > max_seq {
            ids.truncate(max_seq);
            *ids.last_mut().unwrap() = EOS_ID as u16;
        }
        let loss_start = if let Some(bp) = ids.iter().position(|&x| x as usize == BOT_ID) {
            (bp + 1).clamp(1, ids.len() - 1)
        } else {
            1
        };
        let query_slice = if let (Some(u), Some(b)) = (
            l.find("<usr>"),
            l.find("<bot>"),
        ) {
            if u + 5 < b { l[u + 5..b].trim() } else { l }
        } else {
            l
        };
        let ctx = cmkb.query_cognitive_context(query_slice, 0.67, 0.60);
        let b_feat = pool_code_to_features(&ctx.code, B_BINS);
        out.push(SeqSample {
            ids,
            loss_start,
            b_feat,
            mkb_conf: ctx.confidence as f32,
        });
    }
    Ok(out)
}

// ============================================================================
// Modes: grad-check (Gradients + DecodeState Parity), init, train, eval, status, chat
// ============================================================================

fn mode_grad_check(tok_path: &str, cmkb_path: &str) {
    let tok = Bpe4k::load_txt(tok_path).unwrap_or_else(|_| Bpe4k::from_merges(4096, Vec::new()));
    let cmkb = CognitiveMkb::load_bin(cmkb_path).unwrap_or_else(|_| {
        let mut m = CognitiveMkb::new();
        m.seed_foundational_ontology();
        m
    });
    let mut cfg = RqV5Config::default_10m(tok.vocab_size);
    cfg.d = 16;
    cfg.n_heads = 2;
    cfg.ffn_exp = 16;
    cfg.engram_buckets = 64;
    cfg.engram_dim = 16;
    cfg.seq_len = 32;
    let model = RqV5Model::new_init(cfg, 42);

    let text = "<mem> kucing mamalia </mem> <usr> hitung 3 + 4 <bot> <think> 3 + 4 = 7 </think> 7 <eos>";
    let ids = tok.encode(text);
    let loss_start = ids.iter().position(|&x| x as usize == BOT_ID).map(|p| p + 1).unwrap_or(1);
    let ctx = cmkb.query_cognitive_context("kucing mamalia hitung 3 + 4", 0.67, 0.60);
    let b_feat = pool_code_to_features(&ctx.code, B_BINS);
    let mkb_conf = (ctx.confidence as f32).max(0.55);
    let align_w = 0.08f32;

    // 1. Exact DecodeState vs Full Forward Prob Parity Check!
    let mut ds = DecodeState::new(&model, &b_feat, mkb_conf);
    let last_t = ids.len() - 1;
    for t in 0..last_t {
        ds.step_token(&model, ids[t] as usize, false);
    }
    let (ds_probs, ds_pg) = ds.step_token(&model, ids[last_t] as usize, true);

    // Full forward probabilities at position `last_t`
    // Compare negative log-likelihood on every probe token via a sequence ending at `[.., probe]`?
    // Wait: simpler & direct! Evaluate `step_seq_acc` on `[ids..., EOS]` (loss_start = ids.len()) for 4 candidate target tokens
    // and check `-ln(ds_probs[tgt]) == ce_loss`!
    let mut max_ce_diff = 0.0f64;
    for &probe_tgt in &[EOS_ID as u16, THINK_OPEN_ID as u16, (BYTE_OFFSET + b'a' as usize) as u16, (BYTE_OFFSET + b'7' as usize) as u16] {
        let mut ext = ids.clone();
        ext.push(probe_tgt);
        let r = step_seq_acc(&model, &ext, &b_feat, mkb_conf, ext.len() - 1, align_w, 1.0, None);
        let ce_ds = -(ds_probs[probe_tgt as usize].max(1e-9) as f64).ln();
        let diff = (r.ce_loss - ce_ds).abs();
        if diff > max_ce_diff { max_ce_diff = diff; }
    }
    let parity_ok = max_ce_diff < 1e-4 && ds_pg.is_finite();

    // 2. Finite-Difference Gradient Check across all 20 architectural groups
    let mut grad_dense = model.zero_like();
    let mut bg_map = HashMap::new();
    let mut tg_map = HashMap::new();
    let _res = step_seq_acc(
        &model, &ids, &b_feat, mkb_conf, loss_start, align_w, 1.0,
        Some(GradAcc { dense: &mut grad_dense, bg_map: &mut bg_map, tg_map: &mut tg_map, gw_scale: 1.0 }),
    );

    let eps = 2e-3f32;
    let mut m_mut = model.clone();
    let eval_loss = |m: &RqV5Model| -> f64 {
        let r = step_seq_acc(m, &ids, &b_feat, mkb_conf, loss_start, align_w, 1.0, None);
        r.ce_loss + r.align_loss
    };

    let bg0 = engram_hash_pair(ids[0] as usize, ids[1] as usize, cfg.engram_buckets);
    let tg0 = engram_hash_tri(ids[0] as usize, ids[1] as usize, ids[2] as usize, cfg.engram_buckets);
    let tid0 = ids[1] as usize;

    let mut checks: Vec<(&str, f32, f32)> = Vec::new();
    macro_rules! check_param {
        ($name:expr, $p:expr, $g:expr) => {{
            let orig = $p;
            $p = orig + eps;
            let lp = eval_loss(&m_mut);
            $p = orig - eps;
            let lm = eval_loss(&m_mut);
            $p = orig;
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            checks.push(($name, $g, fd));
        }};
    }

    check_param!("tok_emb", m_mut.tok_emb[tid0 * 16 + 3], grad_dense.tok_emb[tid0 * 16 + 3]);
    let bg_g = bg_map.get(&bg0).map(|v| v[2]).unwrap_or(0.0);
    check_param!("engram_bg", m_mut.engram_bg[bg0 * 16 + 2], bg_g);
    let tg_g = tg_map.get(&tg0).map(|v| v[4]).unwrap_or(0.0);
    check_param!("engram_tg", m_mut.engram_tg[tg0 * 16 + 4], tg_g);
    check_param!("engram_norm", m_mut.engram_norm[5], grad_dense.engram_norm[5]);
    check_param!("w_ep", m_mut.w_ep[2 * 16 + 3], grad_dense.w_ep[2 * 16 + 3]);
    check_param!("w_eg", m_mut.w_eg[4 * 16 + 1], grad_dense.w_eg[4 * 16 + 1]);
    check_param!("b_eg", m_mut.b_eg[4], grad_dense.b_eg[4]);
    check_param!("w_b2n", m_mut.w_b2n[3 * B_BINS + 7], grad_dense.w_b2n[3 * B_BINS + 7]);
    check_param!("b_b2n", m_mut.b_b2n[3], grad_dense.b_b2n[3]);
    check_param!("w_n2b", m_mut.w_n2b[5 * 16 + 2], grad_dense.w_n2b[5 * 16 + 2]);
    check_param!("b_n2b", m_mut.b_n2b[5], grad_dense.b_n2b[5]);
    check_param!("loop_gate1", m_mut.loop_gate1[3], grad_dense.loop_gate1[3]);
    check_param!("loop_gate2", m_mut.loop_gate2[3], grad_dense.loop_gate2[3]);
    check_param!("deltanet_wq", m_mut.layers[0].wq[2 * 16 + 5], grad_dense.layers[0].wq[2 * 16 + 5]);
    check_param!("deltanet_alpha", m_mut.layers[0].b_alpha[4], grad_dense.layers[0].b_alpha[4]);
    check_param!("deltanet_conv", m_mut.layers[0].conv_w[16 + 4], grad_dense.layers[0].conv_w[16 + 4]);
    check_param!("attn_wq", m_mut.layers[1].wq[3 * 16 + 7], grad_dense.layers[1].wq[3 * 16 + 7]);
    check_param!("moe_router", m_mut.layers[0].w_router[0 * 16 + 2], grad_dense.layers[0].w_router[0 * 16 + 2]);
    check_param!("b_ptr", m_mut.b_ptr, grad_dense.b_ptr);
    check_param!("w_ck", m_mut.w_ck[3 * 16 + 5], grad_dense.w_ck[3 * 16 + 5]);
    check_param!("w_cp", m_mut.w_cp[3 * 16 + 5], grad_dense.w_cp[3 * 16 + 5]);
    check_param!("final_norm", m_mut.final_norm[4], grad_dense.final_norm[4]);

    let mut passed = 0usize;
    let mut details = Vec::new();
    for (name, ga, fd) in &checks {
        let denom = ga.abs().max(fd.abs()).max(1e-4);
        let rel = (ga - fd).abs() / denom;
        let ok = rel < 0.08 || (ga - fd).abs() < 5e-4;
        if ok { passed += 1; }
        details.push(format!("{{\"name\":\"{}\",\"ana\":{:.6},\"fd\":{:.6},\"rel\":{:.4},\"ok\":{}}}",
            name, ga, fd, rel, ok));
    }
    let all_ok = passed == checks.len() && parity_ok;
    println!(
        "{{\"ok\":{},\"passed\":{},\"total\":{},\"decodeParityOk\":{},\"decodeMaxCeDiff\":{:.8},\"checks\":[{}]}}",
        all_ok, passed, checks.len(), parity_ok, max_ce_diff, details.join(",")
    );
}

fn mode_init(bpe_path: &str, out_path: &str, seed: u64) {
    let tok = Bpe4k::load_txt(bpe_path).expect("load bpe_4k.txt");
    let cfg = RqV5Config::default_10m(tok.vocab_size);
    let model = RqV5Model::new_init(cfg, seed);
    let meta = RqV5Meta {
        total_steps: 0,
        total_tokens: 0,
        last_train_loss: 8.3178,
        last_val_loss: 8.3178,
        last_cas_loss: 8.3178,
        last_tok_per_sec: 0.0,
        experiment_id: "rq-v0.5-init".to_string(),
    };
    model.save_ckpt(out_path, &tok, &meta).expect("save init ckpt");
    let (tot, emb, eng, mix, moeb) = model.param_count_breakdown();
    println!(
        "{{\"ok\":true,\"ckpt\":\"{}\",\"params\":{},\"emb\":{},\"engram\":{},\"mixer\":{},\"moeBridge\":{},\"decodeStateBytes\":{}}}",
        json_escape(out_path), tot, emb, eng, mix, moeb, model.decode_state_bytes()
    );
}

fn mode_status(ckpt_path: &str) {
    let (tok, model, meta) = RqV5Model::load_ckpt(ckpt_path).expect("load ckpt");
    let (tot, emb, eng, mix, moeb) = model.param_count_breakdown();
    let ckpt_bytes = fs::metadata(ckpt_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "{{\"exists\":true,\"vocab\":{},\"dModel\":{},\"nLayers\":{},\"nHeads\":{},\"loopPasses\":{},\"engramBuckets\":{},\"engramDim\":{},\"nExperts\":{},\"topK\":{},\"seqLen\":{},\"params\":{},\"embParams\":{},\"engramParams\":{},\"mixerParams\":{},\"moeBridgeParams\":{},\"ckptBytes\":{},\"decodeStateBytes\":{},\"totalSteps\":{},\"totalTokensSeen\":{},\"trainLoss\":{:.4},\"valLoss\":{:.4},\"valPpl\":{:.2},\"trainTokPerSec\":{:.1},\"experimentId\":\"{}\"}}",
        tok.vocab_size, model.cfg.d, model.cfg.n_layers, model.cfg.n_heads, model.cfg.loop_passes,
        model.cfg.engram_buckets, model.cfg.engram_dim, N_EXPERTS, TOP_K_EXP, model.cfg.seq_len,
        tot, emb, eng, mix, moeb, ckpt_bytes, model.decode_state_bytes(),
        meta.total_steps, meta.total_tokens, meta.last_train_loss, meta.last_val_loss,
        meta.last_val_loss.min(18.0).exp(), meta.last_tok_per_sec, json_escape(&meta.experiment_id)
    );
}

fn eval_split_loss(model: &RqV5Model, samples: &[SeqSample], limit: usize) -> (f64, f64, usize) {
    let n = samples.len().min(limit);
    if n == 0 { return (0.0, 1.0, 0); }
    let mut ce_tot = 0.0f64;
    let mut tok_tot = 0usize;
    for s in &samples[..n] {
        let r = step_seq_acc(model, &s.ids, &s.b_feat, s.mkb_conf, s.loss_start, 0.0, 1.0, None);
        ce_tot += r.ce_loss * r.n_toks as f64;
        tok_tot += r.n_toks;
    }
    let mean_ce = ce_tot / tok_tot.max(1) as f64;
    (mean_ce, mean_ce.min(18.0).exp(), tok_tot)
}

fn mode_train(args: &[String]) {
    let ckpt_path = parse_arg(args, "--ckpt", "data/checkpoints/rq_v05.bin");
    let train_path = parse_arg(args, "--train", "data/rq_v05/pretrain.txt");
    let val_id_path = parse_arg(args, "--val-id", "data/rq_v05/val_id.txt");
    let val_cas_path = parse_arg(args, "--val-cas", "data/rq_v05/val_casual.txt");
    let cmkb_path = parse_arg(args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
    let out_log = parse_arg(args, "--out", "data/rq_v05/train_log.json");
    let exp_id = parse_arg(args, "--exp", "rq-v0.5-train");
    let steps: usize = parse_arg(args, "--steps", "200").parse().unwrap_or(200);
    let batch_size: usize = parse_arg(args, "--batch", "8").parse().unwrap_or(8).max(1);
    let lr_max: f32 = parse_arg(args, "--lr", "0.0014").parse().unwrap_or(0.0014);
    let lr_min: f32 = parse_arg(args, "--lr-min", "0.00025").parse().unwrap_or(0.00025);
    let eval_every: usize = parse_arg(args, "--eval-every", "40").parse().unwrap_or(40).max(1);
    let n_threads: usize = parse_arg(args, "--threads", "4").parse().unwrap_or(4).clamp(1, 8);
    let reset_opt = has_flag(args, "--reset-opt");
    let align_w: f32 = parse_arg(args, "--align-w", "0.03").parse().unwrap_or(0.03);

    let (tok, mut model, mut meta) = RqV5Model::load_ckpt(&ckpt_path).expect("load ckpt");
    let cmkb = CognitiveMkb::load_bin(&cmkb_path).expect("load cmkb");
    let opt_path = format!("{}.opt", ckpt_path);
    let mut opt = if reset_opt {
        OptState::new(&model)
    } else {
        OptState::load(&opt_path, &model).unwrap_or_else(|| OptState::new(&model))
    };

    let train_data = load_corpus_lines(&train_path, &tok, &cmkb, model.cfg.seq_len).expect("load train");
    let val_id = load_corpus_lines(&val_id_path, &tok, &cmkb, model.cfg.seq_len).expect("load val_id");
    let val_cas = load_corpus_lines(&val_cas_path, &tok, &cmkb, model.cfg.seq_len).expect("load val_cas");
    let n_tr = train_data.len();

    // Deterministic epoch-shuffled permutation across ENTIRE corpus (never stuck in first 3%!)
    let mut perm: Vec<usize> = (0..n_tr).collect();
    let reshuffle = |p: &mut Vec<usize>, ep_seed: u64| {
        let mut r = Rng::new(ep_seed ^ 0xA5A5_1234_5678_9BCD);
        let len = p.len();
        for i in (1..len).rev() {
            let j = (r.next_u64() as usize) % (i + 1);
            p.swap(i, j);
        }
    };
    let mut epoch = (meta.total_steps * batch_size) / n_tr.max(1);
    reshuffle(&mut perm, epoch as u64 + 1);
    let mut cursor = (meta.total_steps * batch_size) % n_tr.max(1);

    // Pre-allocate worker GradAcc buffers ONCE for zero per-step allocation!
    let mut worker_dense: Vec<RqV5Model> = (0..n_threads).map(|_| model.zero_like()).collect();
    let mut worker_bg: Vec<HashMap<usize, Vec<f32>>> = (0..n_threads).map(|_| HashMap::with_capacity(512)).collect();
    let mut worker_tg: Vec<HashMap<usize, Vec<f32>>> = (0..n_threads).map(|_| HashMap::with_capacity(512)).collect();

    let mut curve_json: Vec<String> = Vec::new();
    let mut win_loss_sum = 0.0f64;
    let mut win_toks = 0usize;
    let mut win_steps = 0usize;
    let mut tok_since_log = 0u64;
    let mut t_win = Instant::now();
    let t_total = Instant::now();
    let warmup = (steps / 10).clamp(4, 24);
    let mut best_val = meta.last_val_loss;
    let mut total_toks_run = 0u64;

    for st_i in 1..=steps {
        let mut batch_idxs = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            if cursor >= n_tr {
                epoch += 1;
                reshuffle(&mut perm, epoch as u64 + 1);
                cursor = 0;
            }
            batch_idxs.push(perm[cursor]);
            cursor += 1;
        }

        // Token-weighted sequence normalization (with gentle surprise emphasis on informative tokens)
        let mut batch_tok_sum = 0usize;
        for &idx in &batch_idxs {
            let s = &train_data[idx];
            batch_tok_sum += s.ids.len().saturating_sub(s.loss_start).max(1);
        }
        let inv_batch_tok = 1.0f32 / batch_tok_sum.max(1) as f32;

        // Zero pre-allocated worker gradient buffers
        for w in 0..n_threads {
            worker_dense[w].zero_grads();
            worker_bg[w].clear();
            worker_tg[w].clear();
        }

        let chunk_sz = (batch_size + n_threads - 1) / n_threads;
        let step_results: Vec<StepRes> = std::thread::scope(|scope| {
            let m_ref = &model;
            let td_ref = &train_data;
            let mut handles = Vec::with_capacity(n_threads);
            let mut dense_rest = worker_dense.as_mut_slice();
            let mut bg_rest = worker_bg.as_mut_slice();
            let mut tg_rest = worker_tg.as_mut_slice();

            for wi in 0..n_threads {
                let (d_head, d_tail) = dense_rest.split_at_mut(1);
                let (b_head, b_tail) = bg_rest.split_at_mut(1);
                let (t_head, t_tail) = tg_rest.split_at_mut(1);
                dense_rest = d_tail;
                bg_rest = b_tail;
                tg_rest = t_tail;
                let start = (wi * chunk_sz).min(batch_size);
                let end = ((wi + 1) * chunk_sz).min(batch_size);
                let slice_idxs = &batch_idxs[start..end];
                let d_mut = &mut d_head[0];
                let bg_mut = &mut b_head[0];
                let tg_mut = &mut t_head[0];

                handles.push(scope.spawn(move || {
                    let mut ce_sum = 0.0f64;
                    let mut n_toks = 0usize;
                    let mut cp_sum = 0.0f64;
                    let mut exp_c = vec![[0u32; N_EXPERTS]; m_ref.cfg.n_layers];
                    for &sidx in slice_idxs {
                        let s = &td_ref[sidx];
                        let seq_n = s.ids.len().saturating_sub(s.loss_start).max(1) as f32;
                        let r = step_seq_acc(
                            m_ref,
                            &s.ids,
                            &s.b_feat,
                            s.mkb_conf,
                            s.loss_start,
                            align_w,
                            1.0,
                            Some(GradAcc {
                                dense: d_mut,
                                bg_map: bg_mut,
                                tg_map: tg_mut,
                                gw_scale: seq_n * inv_batch_tok,
                            }),
                        );
                        ce_sum += r.ce_loss * r.n_toks as f64;
                        n_toks += r.n_toks;
                        cp_sum += r.mean_copy_gate * r.n_toks as f64;
                        for li in 0..m_ref.cfg.n_layers {
                            for ei in 0..N_EXPERTS {
                                exp_c[li][ei] += r.expert_counts[li][ei];
                            }
                        }
                    }
                    StepRes {
                        ce_loss: ce_sum,
                        align_loss: 0.0,
                        n_toks,
                        mean_copy_gate: cp_sum,
                        expert_counts: exp_c,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Reduce worker grads into worker 0
        for wi in 1..n_threads {
            let (left, right) = worker_dense.split_at_mut(wi);
            let mut dst = left[0].dense_slices_mut();
            let src = right[0].dense_slices();
            for (d_sl, s_sl) in dst.iter_mut().zip(src.iter()) {
                axpy_f32(d_sl, s_sl, 1.0);
            }
            left[0].b_ptr += right[0].b_ptr;

            let (bg_left, bg_right) = worker_bg.split_at_mut(wi);
            for (bi, g_row) in bg_right[0].iter() {
                let slot = bg_left[0].entry(*bi).or_insert_with(|| vec![0.0; model.cfg.engram_dim]);
                axpy_f32(slot, g_row, 1.0);
            }
            let (tg_left, tg_right) = worker_tg.split_at_mut(wi);
            for (ti, g_row) in tg_right[0].iter() {
                let slot = tg_left[0].entry(*ti).or_insert_with(|| vec![0.0; model.cfg.engram_dim]);
                axpy_f32(slot, g_row, 1.0);
            }
        }

        // Cosine LR schedule with warmup
        let lr = if st_i <= warmup {
            lr_min + (lr_max - lr_min) * (st_i as f32 / warmup as f32)
        } else {
            let prog = (st_i - warmup) as f32 / (steps - warmup).max(1) as f32;
            lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (std::f32::consts::PI * prog).cos())
        };

        let _gnorm = adamw_update_sparse(
            &mut model,
            &worker_dense[0],
            &worker_bg[0],
            &worker_tg[0],
            &mut opt,
            lr,
            0.01,
            1.0,
        );

        let mut step_exp = vec![[0u32; N_EXPERTS]; model.cfg.n_layers];
        let mut step_ce = 0.0f64;
        let mut step_toks = 0usize;
        for r in &step_results {
            step_ce += r.ce_loss;
            step_toks += r.n_toks;
            for li in 0..model.cfg.n_layers {
                for ei in 0..N_EXPERTS { step_exp[li][ei] += r.expert_counts[li][ei]; }
            }
        }
        update_router_bias(&mut model, &step_exp);

        win_loss_sum += step_ce;
        win_toks += step_toks;
        win_steps += 1;
        tok_since_log += step_toks as u64;
        total_toks_run += step_toks as u64;
        meta.total_steps += 1;
        meta.total_tokens += step_toks as u64;

        if st_i % eval_every == 0 || st_i == steps {
            let elapsed = t_win.elapsed().as_secs_f64().max(1e-6);
            let tps = tok_since_log as f64 / elapsed;
            let tr_loss = win_loss_sum / win_toks.max(1) as f64;
            let (vl_id, ppl_id, _) = eval_split_loss(&model, &val_id, 64);
            let (vl_cas, ppl_cas, _) = eval_split_loss(&model, &val_cas, 48);

            meta.last_train_loss = tr_loss;
            meta.last_val_loss = vl_id;
            meta.last_cas_loss = vl_cas;
            meta.last_tok_per_sec = tps;
            meta.experiment_id = exp_id.clone();
            if vl_id < best_val { best_val = vl_id; }

            model.save_ckpt(&ckpt_path, &tok, &meta).expect("save ckpt");
            opt.save(&opt_path).expect("save opt");

            curve_json.push(format!(
                "{{\"step\":{},\"tokens\":{},\"train_loss\":{:.4},\"val_loss\":{:.4},\"ppl\":{:.2},\"cas_loss\":{:.4},\"cas_ppl\":{:.2},\"tok_s\":{:.1},\"lr\":{:.6}}}",
                meta.total_steps, meta.total_tokens, tr_loss, vl_id, ppl_id, vl_cas, ppl_cas, tps, lr
            ));
            eprintln!(
                "[{}] step {}/{} (tot {}) | tr_loss={:.4} | val_id={:.4} (ppl {:.2}) | val_cas={:.4} (ppl {:.2}) | {:.1} tok/s | b_ptr={:.2}",
                exp_id, st_i, steps, meta.total_steps, tr_loss, vl_id, ppl_id, vl_cas, ppl_cas, tps, model.b_ptr
            );

            win_loss_sum = 0.0;
            win_toks = 0;
            win_steps = 0;
            tok_since_log = 0;
            t_win = Instant::now();
        }
    }
    let _ = win_steps;

    let wall_s = t_total.elapsed().as_secs_f64().max(1e-6);
    let avg_tps = total_toks_run as f64 / wall_s;
    let out_str = format!(
        "{{\"ok\":true,\"experiment_id\":\"{}\",\"steps_added\":{},\"total_steps\":{},\"tokens_added\":{},\"total_tokens\":{},\"avg_tok_per_sec\":{:.1},\"last_train_loss\":{:.4},\"last_val_loss\":{:.4},\"last_val_ppl\":{:.2},\"last_cas_loss\":{:.4},\"last_cas_ppl\":{:.2},\"rss_hwm_kb\":{},\"curve\":[{}]}}",
        json_escape(&exp_id), steps, meta.total_steps, total_toks_run, meta.total_tokens, avg_tps,
        meta.last_train_loss, meta.last_val_loss, meta.last_val_loss.min(18.0).exp(),
        meta.last_cas_loss, meta.last_cas_loss.min(18.0).exp(), get_rss_hwm_kb(), curve_json.join(",")
    );
    if let Some(p) = Path::new(&out_log).parent() { let _ = fs::create_dir_all(p); }
    fs::write(&out_log, &out_str).expect("write train log");
    println!("{}", out_str);
}

fn extract_expected_answer(raw_line: &str) -> (String, String, bool) {
    let prompt_part = if let Some(b) = raw_line.find("<bot>") {
        format!("{} <bot>", raw_line[..b].trim())
    } else {
        raw_line.to_string()
    };
    let tail = raw_line.split("<bot>").nth(1).unwrap_or("").replace("<eos>", "").trim().to_string();
    let is_idk = tail.contains("<idk>");
    let ans = if let Some(tc) = tail.find("</think>") {
        tail[tc + 8..].trim().to_string()
    } else {
        tail
    };
    (prompt_part, ans, is_idk)
}

fn extract_last_num_or_norm(s: &str) -> String {
    let nums: Vec<String> = s.split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
        .filter(|x| !x.is_empty() && x.chars().any(|c| c.is_ascii_digit()))
        .map(|x| x.trim_matches('.').to_string())
        .filter(|x| !x.is_empty())
        .collect();
    if let Some(last) = nums.last() {
        return last.clone();
    }
    s.to_lowercase()
        .replace(|c: char| !c.is_alphanumeric() && c != ' ', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn mode_eval(args: &[String]) {
    let ckpt_path = parse_arg(args, "--ckpt", "data/checkpoints/rq_v05.bin");
    let cmkb_path = parse_arg(args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
    let val_id_path = parse_arg(args, "--val-id", "data/rq_v05/val_id.txt");
    let val_cas_path = parse_arg(args, "--val-cas", "data/rq_v05/val_casual.txt");
    let val_think_path = parse_arg(args, "--val-think", "data/rq_v05/val_think.txt");
    let out_path = parse_arg(args, "--out", "data/rq_v05/eval_latest.json");

    let (tok, model, meta) = RqV5Model::load_ckpt(&ckpt_path).expect("load ckpt");
    let cmkb = CognitiveMkb::load_bin(&cmkb_path).expect("load cmkb");

    let val_id = load_corpus_lines(&val_id_path, &tok, &cmkb, model.cfg.seq_len).expect("val_id");
    let val_cas = load_corpus_lines(&val_cas_path, &tok, &cmkb, model.cfg.seq_len).expect("val_cas");
    let val_think = load_corpus_lines(&val_think_path, &tok, &cmkb, model.cfg.seq_len).expect("val_think");

    let (l_id, ppl_id, _) = eval_split_loss(&model, &val_id, val_id.len());
    let (l_cas, ppl_cas, _) = eval_split_loss(&model, &val_cas, val_cas.len());
    let (l_thk, ppl_thk, _) = eval_split_loss(&model, &val_think, val_think.len());

    // Generative Reasoning + Abstention eval on val_think lines
    let raw_think = fs::read_to_string(&val_think_path).unwrap_or_default();
    let mut thk_n = 0usize;
    let mut thk_exact = 0usize;
    let mut thk_trace = 0usize;
    let mut idk_n = 0usize;
    let mut idk_ok = 0usize;
    let mut eval_speed_sum = 0.0f64;
    let mut eval_cnt = 0usize;

    for line in raw_think.lines() {
        let l = line.trim();
        if l.is_empty() { continue; }
        let (prompt_part, expected_ans, is_idk) = extract_expected_answer(l);
        if is_idk {
            if idk_n >= 30 { continue; }
            let ctx = cmkb.query_cognitive_context(&prompt_part, 0.67, 0.60);
            let bf = pool_code_to_features(&ctx.code, B_BINS);
            let g = generate_reply(&model, &tok, &prompt_part, &bf, ctx.confidence as f32, 48, 0.0, 1, 101 + idk_n as u64, "auto");
            idk_n += 1;
            if g.abstained { idk_ok += 1; }
            eval_speed_sum += g.decode_tok_per_sec;
            eval_cnt += 1;
        } else {
            if thk_n >= 30 { continue; }
            let ctx = cmkb.query_cognitive_context(&prompt_part, 0.67, 0.60);
            let bf = pool_code_to_features(&ctx.code, B_BINS);
            let g = generate_reply(&model, &tok, &prompt_part, &bf, ctx.confidence as f32, 48, 0.0, 1, 201 + thk_n as u64, "on");
            thk_n += 1;
            if !g.think_trace.is_empty() { thk_trace += 1; }
            let exp_key = extract_last_num_or_norm(&expected_ans);
            let got_key = extract_last_num_or_norm(&g.reply);
            if !exp_key.is_empty() && (got_key == exp_key || g.reply.to_lowercase().contains(&exp_key)) {
                thk_exact += 1;
            }
            eval_speed_sum += g.decode_tok_per_sec;
            eval_cnt += 1;
        }
        if thk_n >= 30 && idk_n >= 30 { break; }
    }

    let thk_acc = if thk_n > 0 { thk_exact as f64 / thk_n as f64 } else { 0.0 };
    let thk_rate = if thk_n > 0 { thk_trace as f64 / thk_n as f64 } else { 0.0 };
    let idk_rate = if idk_n > 0 { idk_ok as f64 / idk_n as f64 } else { 0.0 };
    let mean_decode_tps = eval_speed_sum / eval_cnt.max(1) as f64;

    let (tot, _, _, _, _) = model.param_count_breakdown();
    let out_str = format!(
        "{{\"params\":{},\"steps\":{},\"total_tokens\":{},\"val_id_loss\":{:.4},\"val_id_ppl\":{:.2},\"val_casual_loss\":{:.4},\"val_casual_ppl\":{:.2},\"val_think_loss\":{:.4},\"val_think_ppl\":{:.2},\"think_n\":{},\"think_exact\":{},\"think_acc\":{:.4},\"think_trace_rate\":{:.4},\"idk_n\":{},\"idk_ok\":{},\"idk_rate\":{:.4},\"decode_tok_per_sec\":{:.1}}}",
        tot, meta.total_steps, meta.total_tokens,
        l_id, ppl_id, l_cas, ppl_cas, l_thk, ppl_thk,
        thk_n, thk_exact, thk_acc, thk_rate, idk_n, idk_ok, idk_rate, mean_decode_tps
    );
    if let Some(p) = Path::new(&out_path).parent() { let _ = fs::create_dir_all(p); }
    fs::write(&out_path, &out_str).expect("write eval");
    println!("{}", out_str);
}

fn mode_chat(args: &[String]) {
    let ckpt_path = parse_arg(args, "--ckpt", "data/checkpoints/rq_v05.bin");
    let cmkb_path = parse_arg(args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
    let prompt = parse_arg(args, "--prompt", "halo bro apa kabar nih?");
    let mem_override = parse_arg(args, "--mem", "");
    let history_ctx = parse_arg(args, "--history", "");
    let thinking_mode = parse_arg(args, "--thinking", "auto");
    let temp: f32 = parse_arg(args, "--temp", "0.35").parse().unwrap_or(0.35);
    let top_k: usize = parse_arg(args, "--top-k", "16").parse().unwrap_or(16);
    let max_new: usize = parse_arg(args, "--max-new", "80").parse().unwrap_or(80);
    let seed: u64 = parse_arg(args, "--seed", "42").parse().unwrap_or(42);

    let (tok, model, _) = RqV5Model::load_ckpt(&ckpt_path).expect("load ckpt");
    let cmkb = CognitiveMkb::load_bin(&cmkb_path).expect("load cmkb");

    let ctx = cmkb.query_cognitive_context(&prompt, 0.67, 0.60);
    let b_feat = pool_code_to_features(&ctx.code, B_BINS);

    let mem_text = if !mem_override.trim().is_empty() {
        mem_override.trim().to_string()
    } else if !history_ctx.trim().is_empty() {
        history_ctx.trim().to_string()
    } else if ctx.provenance == "fact_match" && ctx.confidence >= 0.85 && !ctx.fact_a.is_empty() {
        clean_cmkb_trace_for_mem(&ctx.fact_a)
    } else {
        String::new()
    };

    let full_prompt = if mem_text.is_empty() {
        format!("<mem> </mem> <usr> {} <bot>", prompt.trim())
    } else {
        format!("<mem> {} </mem> <usr> {} <bot>", mem_text, prompt.trim())
    };

    let g = generate_reply(
        &model, &tok, &full_prompt, &b_feat, ctx.confidence as f32,
        max_new, temp, top_k, seed, &thinking_mode,
    );

    println!(
        "{{\"reply\":\"{}\",\"thinkTrace\":\"{}\",\"abstained\":{},\"meanCopyGate\":{:.4},\"decodeTokPerSec\":{:.1},\"genTokens\":{},\"decodeStateBytes\":{},\"mkbProvenance\":\"{}\",\"mkbConfidence\":{:.4},\"mkbTrace\":\"{}\"}}",
        json_escape(&g.reply), json_escape(&g.think_trace), g.abstained, g.mean_copy_gate,
        g.decode_tok_per_sec, g.gen_tokens, model.decode_state_bytes(),
        json_escape(&ctx.provenance), ctx.confidence, json_escape(&clean_cmkb_trace_for_mem(&ctx.trace))
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = parse_arg(&args, "--mode", "status");
    match mode.as_str() {
        "grad-check" => {
            let bpe = parse_arg(&args, "--bpe", "data/rq_v05/bpe_4k.txt");
            let cmkb = parse_arg(&args, "--cmkb", "data/v4_corpus/v4_curated_knowledge.cmkb");
            mode_grad_check(&bpe, &cmkb);
        }
        "init" => {
            let bpe = parse_arg(&args, "--bpe", "data/rq_v05/bpe_4k.txt");
            let out = parse_arg(&args, "--out", "data/checkpoints/rq_v05.bin");
            let seed: u64 = parse_arg(&args, "--seed", "2026").parse().unwrap_or(2026);
            mode_init(&bpe, &out, seed);
        }
        "status" => {
            let ckpt = parse_arg(&args, "--ckpt", "data/checkpoints/rq_v05.bin");
            mode_status(&ckpt);
        }
        "train" => mode_train(&args),
        "eval" => mode_eval(&args),
        "chat" => mode_chat(&args),
        other => {
            eprintln!("Unknown --mode {}", other);
            std::process::exit(2);
        }
    }
}

