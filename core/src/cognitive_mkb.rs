//! Red Queen v4 — Cognitive Binary Knowledge Memory (CMKB v1)
//!
//! MKB is NOT merely a passive vector/text database. This module implements a
//! 1024-bit factorized hyperdimensional binary memory supporting:
//!   1. Semantic 4-subspace binary encoding (taxonomy | relation | property | causal)
//!   2. VSA XOR relational triple binding `perm(subj, 1) ^ perm(rel, 7) ^ obj`
//!   3. Weighted concept bundles with balanced tie-breaking (`bundle_refined`)
//!   4. Bayesian Beta-Bernoulli confidence from independent sources (NOT raw frequency)
//!   5. Contradiction detection, negation/exception override, & evidence-based correction
//!   6. Multi-hop binary composition (is_a inheritance, transitivity, causal chains, VSA unbind)
//!   7. Plasticity: decay, pruning, deduplication, prototype consolidation
//!   8. Binary persistence (`CMKB` v1) with FNV-64 checksum & atomic write
//!   9. Active 1024-bit binary conditioning output directly consumable by neural layers

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use crate::{hamming_best, Rng};

pub const CMKB_BITS: usize = 1024;
pub const CMKB_WORDS: usize = CMKB_BITS / 64; // 16 x u64 = 128 bytes
pub const SUBSPACE_WORDS: usize = 4; // 256 bits per subspace

#[inline]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
pub fn deterministic_code_1024(seed_hash: u64) -> [u64; CMKB_WORDS] {
    let mut rng = Rng::new(seed_hash ^ 0x517C_C1B7_2722_0A95);
    let mut out = [0u64; CMKB_WORDS];
    for w in &mut out {
        *w = rng.next_u64();
    }
    out
}

#[inline]
pub fn xor_code(a: &[u64; CMKB_WORDS], b: &[u64; CMKB_WORDS]) -> [u64; CMKB_WORDS] {
    let mut out = [0u64; CMKB_WORDS];
    for i in 0..CMKB_WORDS {
        out[i] = a[i] ^ b[i];
    }
    out
}

/// Circular left rotation by `word_shift` words + `bit_shift` bits over 1024 bits.
#[inline]
pub fn permute_code(a: &[u64; CMKB_WORDS], bit_shift: usize) -> [u64; CMKB_WORDS] {
    let s = bit_shift % CMKB_BITS;
    if s == 0 {
        return *a;
    }
    let ws = s / 64;
    let bs = s % 64;
    let mut out = [0u64; CMKB_WORDS];
    for i in 0..CMKB_WORDS {
        let dst = (i + ws) % CMKB_WORDS;
        if bs == 0 {
            out[dst] = a[i];
        } else {
            out[dst] |= a[i] << bs;
            let dst2 = (dst + 1) % CMKB_WORDS;
            out[dst2] |= a[i] >> (64 - bs);
        }
    }
    out
}

#[inline]
pub fn hamming_dist_1024(a: &[u64; CMKB_WORDS], b: &[u64; CMKB_WORDS]) -> u32 {
    hamming_best(a, b)
}

#[inline]
pub fn hamming_sim_1024(a: &[u64; CMKB_WORDS], b: &[u64; CMKB_WORDS]) -> f64 {
    1.0 - (hamming_dist_1024(a, b) as f64 / CMKB_BITS as f64)
}

/// Normalized cosine-equivalent correlation in `[-1, +1]` between bipolar vectors.
#[inline]
pub fn bipolar_cos_1024(a: &[u64; CMKB_WORDS], b: &[u64; CMKB_WORDS]) -> f64 {
    2.0 * hamming_sim_1024(a, b) - 1.0
}

/// Convert packed 1024-bit vector into `n_bins` pooled bipolar features in `[-1, +1]`
/// (for compact fixed-size Binary-to-Neural projection with zero matrix bloat).
pub fn pool_code_to_features(code: &[u64; CMKB_WORDS], n_bins: usize) -> Vec<f32> {
    assert!(n_bins > 0 && CMKB_BITS % n_bins == 0);
    let bits_per_bin = CMKB_BITS / n_bins;
    let mut out = vec![0.0f32; n_bins];
    for (bin, slot) in out.iter_mut().enumerate() {
        let start = bin * bits_per_bin;
        let mut ones = 0i32;
        for b in start..(start + bits_per_bin) {
            if ((code[b / 64] >> (b % 64)) & 1) == 1 {
                ones += 1;
            }
        }
        *slot = (2 * ones - bits_per_bin as i32) as f32 / bits_per_bin as f32;
    }
    out
}

/// Majority-vote weighted bundling of 1024-bit vectors with deterministic balanced tie-breaking.
pub fn bundle_codes_1024(items: &[([u64; CMKB_WORDS], f32)], tie_seed: u64) -> [u64; CMKB_WORDS] {
    if items.is_empty() {
        return [0u64; CMKB_WORDS];
    }
    let mut acc = [0.0f32; CMKB_BITS];
    for (code, wt) in items {
        let w = *wt;
        if w.abs() < 1e-9 {
            continue;
        }
        for wi in 0..CMKB_WORDS {
            let mut word = code[wi];
            let base = wi * 64;
            for b in 0..64 {
                acc[base + b] += if (word & 1) == 1 { w } else { -w };
                word >>= 1;
            }
        }
    }
    let mut rng = Rng::new(tie_seed ^ 0xD1B5_4A32_D192_ED03);
    let mut out = [0u64; CMKB_WORDS];
    for wi in 0..CMKB_WORDS {
        let mut word = 0u64;
        let base = wi * 64;
        for b in 0..64 {
            let v = acc[base + b];
            let bit = if v > 1e-6 {
                true
            } else if v < -1e-6 {
                false
            } else {
                (rng.next_u64() & 1) == 1
            };
            if bit {
                word |= 1u64 << b;
            }
        }
        out[wi] = word;
    }
    out
}

pub fn normalize_token(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_us = false;
    for ch in s.trim().chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_us = false;
        } else if !last_us && !out.is_empty() {
            out.push('_');
            last_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    out
}

pub fn normalize_words_list(s: &str) -> Vec<String> {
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

pub fn extract_math_signature(s: &str) -> Vec<String> {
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

/// Encode text into a 4-subspace factorized 1024-bit signature:
/// - Subspace 0 (words 0..4): content word identity hashes
/// - Subspace 1 (words 4..8): character trigram robustness subspace
/// - Subspace 2 (words 8..12): bigram / order-sensitive relational subspace
/// - Subspace 3 (words 12..16): domain/numeric/intent cue subspace
pub fn encode_text_factorized_1024(text: &str) -> [u64; CMKB_WORDS] {
    let words = normalize_words_list(text);
    let mut acc = [0.0f32; CMKB_BITS];
    let mut add_subspace = |sub: usize, h: u64, wt: f32| {
        let code = deterministic_code_1024(h);
        let w_start = sub * SUBSPACE_WORDS;
        for wi in w_start..(w_start + SUBSPACE_WORDS) {
            let mut cw = code[wi];
            let base = wi * 64;
            for b in 0..64 {
                acc[base + b] += if (cw & 1) == 1 { wt } else { -wt };
                cw >>= 1;
            }
        }
    };

    for (idx, w) in words.iter().enumerate() {
        let filler = matches!(
            w.as_str(),
            "apa" | "itu" | "ini" | "yang" | "dan" | "di" | "ke" | "dari" | "adalah" | "arti"
                | "kata" | "gaul" | "dengan" | "untuk" | "pada" | "saya" | "kamu" | "what"
                | "is" | "the" | "of" | "a" | "an" | "in" | "to" | "apakah" | "siapa" | "dimana"
                | "bagaimana" | "jelaskan" | "tentang" | "bro" | "gw" | "aku"
        );
        let wt = if filler { 0.8 } else { 4.0 };
        let wh = fnv1a_64(w.as_bytes());
        add_subspace(0, wh ^ 0xA11CE_001, wt);
        if !filler && w.len() >= 3 {
            for tri in w.as_bytes().windows(3) {
                add_subspace(1, fnv1a_64(tri) ^ 0xB0B_002, 1.0);
            }
        }
        if idx + 1 < words.len() {
            let mut pair = Vec::with_capacity(w.len() + words[idx + 1].len() + 1);
            pair.extend_from_slice(w.as_bytes());
            pair.push(b'|');
            pair.extend_from_slice(words[idx + 1].as_bytes());
            add_subspace(2, fnv1a_64(&pair) ^ 0xC0D_003, 2.2);
        }
        let is_cue = w.bytes().all(|c| c.is_ascii_digit())
            || matches!(
                w.as_str(),
                "tidak" | "bukan" | "kecuali" | "semua" | "jika" | "maka" | "lebih" | "paling"
                    | "tinggi" | "pendek" | "besar" | "kecil" | "cepat" | "lambat" | "mamalia"
                    | "burung" | "logam" | "ikan" | "hewan" | "mkb" | "deltanet" | "transformer"
            );
        if is_cue {
            add_subspace(3, wh ^ 0xD0E_004, 3.5);
        } else {
            add_subspace(3, wh ^ 0xD0E_005, 0.7);
        }
    }

    let mut out = [0u64; CMKB_WORDS];
    for wi in 0..CMKB_WORDS {
        let mut word = 0u64;
        let base = wi * 64;
        for b in 0..64 {
            if acc[base + b] >= 0.0 {
                word |= 1u64 << b;
            }
        }
        out[wi] = word;
    }
    out
}

/// Bind a structured triple `(subj, rel, obj)` into a 1024-bit VSA edge vector.
#[inline]
pub fn bind_triple(subj: &[u64; CMKB_WORDS], rel: &[u64; CMKB_WORDS], obj: &[u64; CMKB_WORDS]) -> [u64; CMKB_WORDS] {
    let ps = permute_code(subj, 17);
    let pr = permute_code(rel, 193);
    xor_code(&xor_code(&ps, &pr), obj)
}

/// Exact inverse unbinding to recover candidate `obj` vector from `edge_vec`.
#[inline]
pub fn unbind_object(edge: &[u64; CMKB_WORDS], subj: &[u64; CMKB_WORDS], rel: &[u64; CMKB_WORDS]) -> [u64; CMKB_WORDS] {
    let ps = permute_code(subj, 17);
    let pr = permute_code(rel, 193);
    xor_code(&xor_code(edge, &ps), &pr)
}

/// Evidence-quality weighted relation category for contradiction detection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConflictKind {
    None,
    NegationConflict,
    FunctionalOverride,
    AntisymmetryViolation,
}

#[derive(Clone, Debug)]
pub struct KnowledgeEdge {
    pub id: u32,
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub negated: bool,
    pub domain: String,
    pub bound_code: [u64; CMKB_WORDS],
    /// Independent source IDs supporting this edge (prevents 1-source spam frequency inflation!)
    pub support_sources: BTreeSet<u64>,
    /// Sum of independent source quality weights (each in (0, 1])
    pub evidence_weight: f64,
    /// Raw observation count (tracked separately to prove confidence != frequency)
    pub raw_observations: u32,
    /// Number of contradicting observations weighted by quality
    pub contradiction_weight: f64,
    /// Beta-Bernoulli posterior confidence in [0, 1]
    pub confidence: f64,
    /// Associative activation strength (decays when unused/weakened)
    pub assoc_strength: f64,
    pub last_step: u64,
    pub active: bool,
    pub superseded_by: Option<u32>,
}

impl KnowledgeEdge {
    pub fn recompute_confidence(&mut self) {
        // Prior Beta(alpha=1.2, beta=1.2) -> neutral start, strongly respects independent evidence quality
        let alpha = 1.2 + self.evidence_weight;
        let beta = 1.2 + self.contradiction_weight;
        self.confidence = (alpha / (alpha + beta)).clamp(0.01, 0.999);
    }
}

#[derive(Clone, Debug)]
pub struct FactEntry {
    pub domain: String,
    pub q: String,
    pub a: String,
    pub code: [u64; CMKB_WORDS],
    pub q_words: HashSet<String>,
    pub confidence: f32,
    pub support_count: u16,
    pub active: bool,
}

#[derive(Clone, Debug)]
pub struct InferenceResult {
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub confidence: f64,
    pub hops: usize,
    pub mode: &'static str, // "direct" | "inherited" | "transitive" | "causal" | "vsa_composed" | "exception_override"
    pub trace: String,
    pub binary_code: [u64; CMKB_WORDS],
}

#[derive(Clone, Debug)]
pub struct CognitiveContext {
    pub code: [u64; CMKB_WORDS],
    pub confidence: f32,
    pub provenance: &'static str, // "empty" | "fact_direct" | "triple_direct" | "composed" | "contradicted"
    pub fact_domain: String,
    pub fact_q: String,
    pub fact_a: String,
    pub fact_sim: f64,
    pub fact_idf: f64,
    pub trace: String,
}

#[derive(Clone, Debug)]
pub struct ConsolidationStats {
    pub edges_before: usize,
    pub edges_after: usize,
    pub duplicates_merged: usize,
    pub pruned_weak: usize,
    pub prototypes_built: usize,
    pub contradictions_resolved: usize,
}

#[derive(Clone, Debug)]
pub struct IngestOutcome {
    pub edge_id: u32,
    pub conflict: ConflictKind,
    pub action: &'static str, // "inserted" | "reinforced_new_source" | "duplicate_source_capped" | "corrected" | "rejected_weak_contradiction"
    pub confidence: f64,
}

pub struct CognitiveMkb {
    /// Concept symbol -> 1024-bit semantic vector
    pub concepts: BTreeMap<String, [u64; CMKB_WORDS]>,
    /// Subject -> consolidated prototype bundle of its outgoing bound triples
    pub prototypes: BTreeMap<String, [u64; CMKB_WORDS]>,
    /// Structured relational knowledge graph backed by VSA 1024-bit vectors
    pub edges: Vec<KnowledgeEdge>,
    /// Fast adjacency index: subject -> edge indices
    by_subject: HashMap<String, Vec<usize>>,
    /// Fast adjacency index: (subject, relation) -> edge indices
    by_sr: HashMap<(String, String), Vec<usize>>,
    /// Exact key dedup: (subject, relation, object, negated) -> edge idx
    edge_lookup: HashMap<(String, String, String, bool), usize>,
    /// Functional relations where a subject normally has only one active value
    functional_rels: HashSet<String>,
    /// Transitive ordering relations
    transitive_rels: HashSet<String>,
    /// Causal relations
    causal_rels: HashSet<String>,
    /// Optional migrated textual facts (with 1024-bit factorized codes & IDF)
    pub facts: Vec<FactEntry>,
    pub idf: HashMap<String, f64>,
    pub step: u64,
    pub contradictions_logged: usize,
    pub corrections_applied: usize,
    pub duplicates_merged: usize,
}

impl Default for CognitiveMkb {
    fn default() -> Self {
        Self::new()
    }
}

impl CognitiveMkb {
    pub fn new() -> Self {
        let mut functional_rels = HashSet::new();
        for r in ["capital_of", "ibu_kota", "color_of", "warna", "lokasi", "habitat_utama", "penemu", "nilai", "status_orbit"] {
            functional_rels.insert(r.to_string());
        }
        let mut transitive_rels = HashSet::new();
        for r in ["is_a", "lebih_besar", "lebih_tinggi", "lebih_cepat", "lebih_berat", "lebih_tua", "gt", "subkelas"] {
            transitive_rels.insert(r.to_string());
        }
        let mut causal_rels = HashSet::new();
        for r in ["menyebabkan", "causes", "memicu", "menghasilkan"] {
            causal_rels.insert(r.to_string());
        }
        Self {
            concepts: BTreeMap::new(),
            prototypes: BTreeMap::new(),
            edges: Vec::new(),
            by_subject: HashMap::new(),
            by_sr: HashMap::new(),
            edge_lookup: HashMap::new(),
            functional_rels,
            transitive_rels,
            causal_rels,
            facts: Vec::new(),
            idf: HashMap::new(),
            step: 0,
            contradictions_logged: 0,
            corrections_applied: 0,
            duplicates_merged: 0,
        }
    }

    pub fn concept_code(&mut self, name: &str) -> [u64; CMKB_WORDS] {
        let key = normalize_token(name);
        if let Some(&c) = self.concepts.get(&key) {
            return c;
        }
        // Build factorized semantic code: base orthogonal hash + subspace stability
        let code = deterministic_code_1024(fnv1a_64(key.as_bytes()) ^ 0x9E37_79B9_7F4A_7C15);
        self.concepts.insert(key, code);
        code
    }

    pub fn get_concept_code(&self, name: &str) -> Option<[u64; CMKB_WORDS]> {
        self.concepts.get(&normalize_token(name)).copied()
    }

    /// Assign a hierarchical concept vector inheriting taxonomy subspace (bits 0..256) from parent!
    pub fn ensure_hierarchical_concept(&mut self, child: &str, parent: &str) -> [u64; CMKB_WORDS] {
        let ck = normalize_token(child);
        let pk = normalize_token(parent);
        let p_code = self.concept_code(&pk);
        let mut c_code = self.concepts.get(&ck).copied().unwrap_or_else(|| {
            deterministic_code_1024(fnv1a_64(ck.as_bytes()) ^ 0x9E37_79B9_7F4A_7C15)
        });
        // Inherit macro taxonomy bits (words 0..3) and mutate 1 micro word (word 3) for child identity
        c_code[0] = p_code[0];
        c_code[1] = p_code[1];
        c_code[2] = p_code[2];
        let mut rng = Rng::new(fnv1a_64(ck.as_bytes()) ^ fnv1a_64(pk.as_bytes()));
        c_code[3] = p_code[3] ^ (rng.next_u64() & 0x0F0F_0F0F_0F0F_0F0F); // small micro residual
        self.concepts.insert(ck, c_code);
        c_code
    }

    /// Register a triple with independent source ID and evidence quality in `(0, 1]`.
    /// Crucial anti-spam property: repeating the same `source_id` 100 times does NOT
    /// boost `evidence_weight` beyond diminishing returns, so a repeated single-source
    /// falsehood CANNOT override multi-source verified knowledge!
    pub fn learn_triple(
        &mut self,
        subject: &str,
        relation: &str,
        object: &str,
        negated: bool,
        domain: &str,
        source_id: u64,
        evidence_quality: f64,
    ) -> IngestOutcome {
        self.step += 1;
        let subj = normalize_token(subject);
        let rel = normalize_token(relation);
        let obj = normalize_token(object);
        let q_wt = evidence_quality.clamp(0.05, 1.0);

        if rel == "is_a" || rel == "subkelas" {
            self.ensure_hierarchical_concept(&subj, &obj);
        }
        let s_vec = self.concept_code(&subj);
        let r_vec = self.concept_code(&rel);
        let o_vec = self.concept_code(&obj);
        let bound = bind_triple(&s_vec, &r_vec, &o_vec);

        let key = (subj.clone(), rel.clone(), obj.clone(), negated);
        if let Some(&idx) = self.edge_lookup.get(&key) {
            self.duplicates_merged += 1;
            let e = &mut self.edges[idx];
            e.raw_observations += 1;
            e.last_step = self.step;
            let was_suppressed = !e.active && e.contradiction_weight > e.evidence_weight;
            if e.support_sources.insert(source_id) {
                e.evidence_weight += q_wt;
                e.assoc_strength = (e.assoc_strength + 0.18 * q_wt).min(2.0);
                e.recompute_confidence();
                if e.evidence_weight >= e.contradiction_weight {
                    e.active = true;
                    return IngestOutcome {
                        edge_id: e.id,
                        conflict: ConflictKind::None,
                        action: "reinforced_new_source",
                        confidence: e.confidence,
                    };
                }
                return IngestOutcome {
                    edge_id: e.id,
                    conflict: ConflictKind::None,
                    action: "rejected_weak_contradiction",
                    confidence: e.confidence,
                };
            } else {
                // Same source repeating itself: cap reinforcement strictly (prevents spam/frequency bias!)
                if !was_suppressed {
                    e.active = true;
                }
                e.recompute_confidence();
                return IngestOutcome {
                    edge_id: e.id,
                    conflict: ConflictKind::None,
                    action: "duplicate_source_capped",
                    confidence: e.confidence,
                };
            }
        }

        // Check contradictions against existing active edges
        let mut conflict = ConflictKind::None;
        let mut conflicting_indices: Vec<(usize, ConflictKind)> = Vec::new();

        // 1. Direct negation conflict: (S, R, O, !negated)
        let neg_key = (subj.clone(), rel.clone(), obj.clone(), !negated);
        if let Some(&opp_idx) = self.edge_lookup.get(&neg_key) {
            if self.edges[opp_idx].active {
                conflict = ConflictKind::NegationConflict;
                conflicting_indices.push((opp_idx, ConflictKind::NegationConflict));
            }
        }

        // 2. Functional relation override: (S, R, other_O)
        if !negated && self.functional_rels.contains(&rel) {
            if let Some(idxs) = self.by_sr.get(&(subj.clone(), rel.clone())) {
                for &i in idxs {
                    if self.edges[i].active && !self.edges[i].negated && self.edges[i].object != obj {
                        conflict = ConflictKind::FunctionalOverride;
                        conflicting_indices.push((i, ConflictKind::FunctionalOverride));
                    }
                }
            }
        }

        // 3. Antisymmetry check for transitive ordering: if (O, R, S) exists with R != is_a
        if !negated && self.transitive_rels.contains(&rel) && rel != "is_a" && rel != "subkelas" {
            let rev_key = (obj.clone(), rel.clone(), subj.clone(), false);
            if let Some(&rev_idx) = self.edge_lookup.get(&rev_key) {
                if self.edges[rev_idx].active {
                    conflict = ConflictKind::AntisymmetryViolation;
                    conflicting_indices.push((rev_idx, ConflictKind::AntisymmetryViolation));
                }
            }
        }

        let mut new_sources = BTreeSet::new();
        new_sources.insert(source_id);
        let new_id = self.edges.len() as u32;
        let mut new_edge = KnowledgeEdge {
            id: new_id,
            subject: subj.clone(),
            relation: rel.clone(),
            object: obj.clone(),
            negated,
            domain: domain.to_string(),
            bound_code: bound,
            support_sources: new_sources,
            evidence_weight: q_wt,
            raw_observations: 1,
            contradiction_weight: 0.0,
            confidence: 0.5,
            assoc_strength: 0.8 + 0.2 * q_wt,
            last_step: self.step,
            active: true,
            superseded_by: None,
        };
        new_edge.recompute_confidence();

        let mut action: &'static str = "inserted";
        if !conflicting_indices.is_empty() {
            self.contradictions_logged += 1;
            let mut max_opp_ev = 0.0f64;
            for &(oi, _) in &conflicting_indices {
                max_opp_ev = max_opp_ev.max(self.edges[oi].evidence_weight);
            }
            if q_wt >= max_opp_ev || (q_wt >= 0.85 && max_opp_ev < 0.85) {
                // New higher-quality evidence corrects old edge(s)
                self.corrections_applied += 1;
                for &(oi, _) in &conflicting_indices {
                    let old = &mut self.edges[oi];
                    old.contradiction_weight += q_wt;
                    old.assoc_strength *= 0.25;
                    old.active = false;
                    old.superseded_by = Some(new_id);
                    old.recompute_confidence();
                }
                new_edge.contradiction_weight = max_opp_ev * 0.2;
                new_edge.recompute_confidence();
                action = "corrected";
            } else {
                // Existing verified multi-source knowledge resists weaker contradictory claim
                for &(oi, _) in &conflicting_indices {
                    let old = &mut self.edges[oi];
                    old.contradiction_weight += q_wt * 0.25;
                    old.recompute_confidence();
                }
                new_edge.contradiction_weight = max_opp_ev;
                new_edge.assoc_strength *= 0.3;
                new_edge.active = false;
                new_edge.recompute_confidence();
                action = "rejected_weak_contradiction";
            }
        }

        let conf_out = new_edge.confidence;
        let idx = self.edges.len();
        self.edges.push(new_edge);
        self.edge_lookup.insert(key, idx);
        self.by_subject.entry(subj.clone()).or_default().push(idx);
        self.by_sr.entry((subj, rel)).or_default().push(idx);

        IngestOutcome {
            edge_id: new_id,
            conflict,
            action,
            confidence: conf_out,
        }
    }

    /// Direct query for active `(subject, relation, object)` status (positive or negated).
    pub fn query_direct(&self, subject: &str, relation: &str, object: &str) -> Option<(bool, f64)> {
        let s = normalize_token(subject);
        let r = normalize_token(relation);
        let o = normalize_token(object);
        let mut best: Option<(bool, f64)> = None;
        if let Some(idxs) = self.by_sr.get(&(s, r)) {
            for &i in idxs {
                let e = &self.edges[i];
                if e.active && e.object == o {
                    if best.map(|(_, c)| e.confidence > c).unwrap_or(true) {
                        best = Some((!e.negated, e.confidence));
                    }
                }
            }
        }
        best
    }

    /// Compositional & Multi-Hop Inference Engine over binary knowledge graph:
    /// 1) Direct active edge (highest priority; handles exception overrides like `penguin NOT can_fly`)
    /// 2) Ontology `is_a` inheritance (BFS up taxonomy up to `max_hops`, checking child exceptions!)
    /// 3) Transitive ordering chains (`lebih_besar`, `lebih_tinggi`, `gt`, etc.)
    /// 4) Causal chaining (`menyebabkan` -> `menyebabkan`)
    /// 5) Pure VSA algebraic unbinding recovery from subject prototype bundle
    pub fn infer(&self, subject: &str, relation: &str, max_hops: usize) -> Vec<InferenceResult> {
        let subj = normalize_token(subject);
        let rel = normalize_token(relation);
        let mut results: Vec<InferenceResult> = Vec::new();
        let mut seen_obj: HashMap<String, usize> = HashMap::new();

        // Check direct positive and negated edges on subject (for exception overrides!)
        let mut blocked_objs: HashSet<String> = HashSet::new();
        if let Some(idxs) = self.by_sr.get(&(subj.clone(), rel.clone())) {
            for &i in idxs {
                let e = &self.edges[i];
                if !e.active {
                    continue;
                }
                if e.negated {
                    blocked_objs.insert(e.object.clone());
                    let idx = results.len();
                    seen_obj.insert(e.object.clone(), idx);
                    results.push(InferenceResult {
                        subject: subj.clone(),
                        relation: rel.clone(),
                        object: format!("tidak_{}", e.object),
                        confidence: e.confidence,
                        hops: 1,
                        mode: "exception_override",
                        trace: format!("!({},{},{})[conf={:.2}]", subj, rel, e.object, e.confidence),
                        binary_code: e.bound_code,
                    });
                } else {
                    let idx = results.len();
                    seen_obj.insert(e.object.clone(), idx);
                    results.push(InferenceResult {
                        subject: subj.clone(),
                        relation: rel.clone(),
                        object: e.object.clone(),
                        confidence: e.confidence,
                        hops: 1,
                        mode: "direct",
                        trace: format!("({},{},{})[conf={:.2}]", subj, rel, e.object, e.confidence),
                        binary_code: e.bound_code,
                    });
                }
            }
        }

        // Multi-hop transitive traversal for `is_a`, ordering, and causal relations
        if self.transitive_rels.contains(&rel) || self.causal_rels.contains(&rel) {
            let mut visited: HashSet<String> = HashSet::new();
            visited.insert(subj.clone());
            let mut frontier: Vec<(String, f64, usize, String, [u64; CMKB_WORDS])> = Vec::new();
            if let Some(idxs) = self.by_sr.get(&(subj.clone(), rel.clone())) {
                for &i in idxs {
                    let e = &self.edges[i];
                    if e.active && !e.negated {
                        visited.insert(e.object.clone());
                        frontier.push((e.object.clone(), e.confidence, 1, format!("{} -> {}", subj, e.object), e.bound_code));
                    }
                }
            }
            let mut head = 0;
            while head < frontier.len() {
                let (cur, cur_conf, hops, path, acc_code) = frontier[head].clone();
                head += 1;
                if hops >= max_hops {
                    continue;
                }
                if let Some(idxs) = self.by_sr.get(&(cur.clone(), rel.clone())) {
                    for &i in idxs {
                        let e = &self.edges[i];
                        if !e.active || e.negated || visited.contains(&e.object) {
                            continue;
                        }
                        visited.insert(e.object.clone());
                        let next_conf = (cur_conf * e.confidence).max(0.05);
                        let next_path = format!("{} -> {}", path, e.object);
                        let next_code = xor_code(&permute_code(&acc_code, 3), &e.bound_code);
                        let mode = if self.causal_rels.contains(&rel) { "causal" } else { "transitive" };
                        if !seen_obj.contains_key(&e.object) && !blocked_objs.contains(&e.object) {
                            seen_obj.insert(e.object.clone(), results.len());
                            results.push(InferenceResult {
                                subject: subj.clone(),
                                relation: rel.clone(),
                                object: e.object.clone(),
                                confidence: next_conf,
                                hops: hops + 1,
                                mode,
                                trace: format!("{} [conf={:.2}]", next_path, next_conf),
                                binary_code: next_code,
                            });
                        }
                        frontier.push((e.object.clone(), next_conf, hops + 1, next_path, next_code));
                    }
                }
            }
        }

        // Ontology inheritance: walk `is_a` ancestors of `subj` and inherit their `rel` properties
        if rel != "is_a" && rel != "subkelas" {
            let mut ancestors: Vec<(String, f64, usize, String)> = Vec::new();
            let mut seen_anc: HashSet<String> = HashSet::new();
            seen_anc.insert(subj.clone());
            let mut q: Vec<(String, f64, usize, String)> = vec![(subj.clone(), 1.0, 0, subj.clone())];
            let mut qi = 0;
            while qi < q.len() {
                let (cur, c_conf, depth, path) = q[qi].clone();
                qi += 1;
                if depth >= max_hops {
                    continue;
                }
                if let Some(idxs) = self.by_sr.get(&(cur, "is_a".to_string())) {
                    for &i in idxs {
                        let e = &self.edges[i];
                        if e.active && !e.negated && seen_anc.insert(e.object.clone()) {
                            let nc = c_conf * e.confidence;
                            let np = format!("{} is_a {}", path, e.object);
                            ancestors.push((e.object.clone(), nc, depth + 1, np.clone()));
                            q.push((e.object.clone(), nc, depth + 1, np));
                        }
                    }
                }
            }

            // Inherit properties from closest ancestor first; respect child exception overrides!
            for (anc, anc_conf, depth, path) in ancestors {
                if let Some(idxs) = self.by_sr.get(&(anc.clone(), rel.clone())) {
                    for &i in idxs {
                        let e = &self.edges[i];
                        if !e.active || e.negated {
                            continue;
                        }
                        if blocked_objs.contains(&e.object) {
                            // Explicitly overridden by exception on child (e.g., penguin cannot fly)
                            continue;
                        }
                        if !seen_obj.contains_key(&e.object) {
                            let total_conf = anc_conf * e.confidence;
                            seen_obj.insert(e.object.clone(), results.len());
                            let s_vec = self.get_concept_code(&subj).unwrap_or([0u64; CMKB_WORDS]);
                            let r_vec = self.get_concept_code(&rel).unwrap_or([0u64; CMKB_WORDS]);
                            let o_vec = self.get_concept_code(&e.object).unwrap_or([0u64; CMKB_WORDS]);
                            results.push(InferenceResult {
                                subject: subj.clone(),
                                relation: rel.clone(),
                                object: e.object.clone(),
                                confidence: total_conf,
                                hops: depth + 1,
                                mode: "inherited",
                                trace: format!("({}), {}={}[conf={:.2}]", path, rel, e.object, total_conf),
                                binary_code: bind_triple(&s_vec, &r_vec, &o_vec),
                            });
                        }
                    }
                }
            }
        }

        results.sort_by(|a, b| b.confidence.partial_cmp(&a.confidence).unwrap_or(std::cmp::Ordering::Equal));
        results
    }

    /// Check whether `(subject, relation, object)` is entailed (directly or multi-hop).
    /// Returns `Some((is_positive, confidence, mode, trace))`.
    pub fn entails(&self, subject: &str, relation: &str, object: &str, max_hops: usize) -> Option<(bool, f64, &'static str, String)> {
        let obj = normalize_token(object);
        let neg_obj = format!("tidak_{}", obj);
        for res in self.infer(subject, relation, max_hops) {
            if res.object == neg_obj && res.mode == "exception_override" {
                return Some((false, res.confidence, res.mode, res.trace));
            }
            if res.object == obj {
                return Some((true, res.confidence, res.mode, res.trace));
            }
        }
        None
    }

    /// Pure VSA Algebraic Unbinding Recall from a consolidated 1024-bit subject bundle.
    /// Zero pointer chasing — recovers object directly via `XOR` + hardware `POPCNT`/`AVX2`!
    pub fn vsa_unbind_query(&self, subject: &str, relation: &str) -> Option<(String, f64)> {
        let subj = normalize_token(subject);
        let rel = normalize_token(relation);
        let proto = self.prototypes.get(&subj)?;
        let s_vec = self.concepts.get(&subj)?;
        let r_vec = self.concepts.get(&rel)?;
        let probe = unbind_object(proto, s_vec, r_vec);
        let mut best: Option<(String, f64)> = None;
        for (cname, cvec) in &self.concepts {
            if cname == &subj || cname == &rel {
                continue;
            }
            let sim = hamming_sim_1024(&probe, cvec);
            if best.as_ref().map(|(_, s)| sim > *s).unwrap_or(true) {
                best = Some((cname.clone(), sim));
            }
        }
        best
    }

    /// Consolidation pass: decays unused weak links, prunes superseded low-confidence edges,
    /// and rebuilds compact 1024-bit bundled prototype vectors per subject!
    pub fn consolidate(&mut self, min_strength: f64, decay_factor: f64) -> ConsolidationStats {
        let before = self.edges.iter().filter(|e| e.active).count();
        let mut pruned = 0usize;
        for e in &mut self.edges {
            if e.active {
                if self.step.saturating_sub(e.last_step) > 50 {
                    e.assoc_strength *= decay_factor;
                }
                if e.assoc_strength < min_strength || e.confidence < 0.25 {
                    e.active = false;
                    pruned += 1;
                }
            }
        }

        // Rebuild subject prototype bundles strictly from active high-confidence triples
        self.prototypes.clear();
        let mut groups: HashMap<String, Vec<([u64; CMKB_WORDS], f32)>> = HashMap::new();
        for e in &self.edges {
            if e.active && !e.negated {
                let wt = (e.confidence * e.assoc_strength) as f32;
                groups.entry(e.subject.clone()).or_default().push((e.bound_code, wt));
            }
        }
        let mut proto_count = 0usize;
        for (subj, items) in groups {
            let bundled = bundle_codes_1024(&items, fnv1a_64(subj.as_bytes()) ^ 0xCAFE_BABE);
            self.prototypes.insert(subj, bundled);
            proto_count += 1;
        }
        let after = self.edges.iter().filter(|e| e.active).count();
        ConsolidationStats {
            edges_before: before,
            edges_after: after,
            duplicates_merged: self.duplicates_merged,
            pruned_weak: pruned,
            prototypes_built: proto_count,
            contradictions_resolved: self.corrections_applied,
        }
    }

    /// Build IDF table from stored facts.
    pub fn rebuild_idf(&mut self) {
        let mut df: HashMap<String, usize> = HashMap::new();
        for f in &self.facts {
            for w in &f.q_words {
                *df.entry(w.clone()).or_insert(0) += 1;
            }
        }
        let n_doc = self.facts.len().max(1) as f64;
        self.idf.clear();
        for (w, c) in df {
            self.idf.insert(w, ((n_doc + 1.0) / (c as f64 + 1.0)).ln() + 1.0);
        }
    }

    /// Ingest a textual fact corpus (`jsonl` format used in v3) into factorized 1024-bit CMKB.
    pub fn ingest_facts_jsonl(&mut self, path: &str, dedup: bool) -> io::Result<(usize, usize)> {
        let content = fs::read_to_string(path)?;
        let mut seen: HashSet<String> = HashSet::new();
        let mut added = 0usize;
        let mut skipped = 0usize;
        for line in content.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let domain = json_extract_str(line, "domain");
            let q = json_extract_str(line, "q");
            let a = json_extract_str(line, "a");
            if q.is_empty() || a.is_empty() {
                skipped += 1;
                continue;
            }
            if dedup {
                let norm_q = normalize_words_list(&q).join(" ");
                if !seen.insert(norm_q) {
                    skipped += 1;
                    continue;
                }
            }
            let code = encode_text_factorized_1024(&q);
            let q_words: HashSet<String> = normalize_words_list(&q).into_iter().collect();
            self.facts.push(FactEntry {
                domain,
                q,
                a,
                code,
                q_words,
                confidence: 0.78,
                support_count: 1,
                active: true,
            });
            added += 1;
        }
        self.rebuild_idf();
        Ok((added, skipped))
    }

    /// Query active textual facts using 4-subspace factorized 1024-bit Hamming + IDF + math operator guard.
    pub fn query_fact(&self, text: &str, tau_h: f64, tau_idf: f64) -> Option<(&FactEntry, f64, f64)> {
        if self.facts.is_empty() {
            return None;
        }
        let q_code = encode_text_factorized_1024(text);
        let q_words: HashSet<String> = normalize_words_list(text).into_iter().collect();
        if q_words.is_empty() {
            return None;
        }
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(self.facts.len());
        for (i, f) in self.facts.iter().enumerate() {
            if !f.active {
                continue;
            }
            scored.push((i, hamming_sim_1024(&q_code, &f.code)));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_k = scored.len().min(48);
        let q_idf_sum: f64 = q_words.iter().map(|w| *self.idf.get(w).unwrap_or(&4.5)).sum::<f64>().max(1e-6);
        let q_sig = extract_math_signature(text);

        let mut best: Option<(&FactEntry, f64, f64)> = None;
        let mut best_c = -1.0f64;
        for &(idx, sim) in &scored[..top_k] {
            let f = &self.facts[idx];
            if !q_sig.is_empty() && q_sig != extract_math_signature(&f.q) {
                continue;
            }
            let mut inter = 0.0f64;
            let mut uni = 0.0f64;
            for w in &q_words {
                let wt = *self.idf.get(w).unwrap_or(&4.5);
                uni += wt;
                if f.q_words.contains(w) {
                    inter += wt;
                }
            }
            for w in &f.q_words {
                if !q_words.contains(w) {
                    uni += *self.idf.get(w).unwrap_or(&4.5);
                }
            }
            let idf_s = 0.55 * (inter / q_idf_sum) + 0.45 * (inter / uni.max(1e-6));
            let comb = 0.45 * sim + 0.55 * idf_s;
            if comb > best_c {
                best_c = comb;
                best = Some((f, sim, idf_s));
            }
        }
        if let Some((f, sim, idf_s)) = best {
            if sim >= tau_h && idf_s >= tau_idf {
                return Some((f, sim, idf_s));
            }
        }
        None
    }

    /// Produce an ACTIVE 1024-bit Binary Cognitive Context vector for direct
    /// Binary-to-Neural conditioning in Red Queen v4!
    pub fn query_cognitive_context(&self, text: &str, tau_h: f64, tau_idf: f64) -> CognitiveContext {
        let words = normalize_words_list(text);
        let mut active_bundles: Vec<([u64; CMKB_WORDS], f32)> = Vec::new();
        let mut trace_parts: Vec<String> = Vec::new();
        let mut max_conf = 0.0f32;
        let mut provenance: &'static str = "empty";

        // 1. Activate structured binary concepts & 1-2 hop inferred relations mentioned in prompt
        let mut candidate_keys: Vec<String> = Vec::with_capacity(words.len() * 2);
        for (idx, w) in words.iter().enumerate() {
            if w.len() >= 3 {
                candidate_keys.push(w.clone());
            }
            if idx + 1 < words.len() {
                candidate_keys.push(format!("{}_{}", w, words[idx + 1]));
            }
        }
        for w in &candidate_keys {
            if let Some(&cvec) = self.concepts.get(w) {
                active_bundles.push((cvec, 0.8));
                if let Some(&proto) = self.prototypes.get(w) {
                    active_bundles.push((proto, 1.0));
                    provenance = "triple_direct";
                    max_conf = max_conf.max(0.75);
                }
                if let Some(idxs) = self.by_subject.get(w) {
                    for &i in idxs.iter().take(4) {
                        let e = &self.edges[i];
                        if e.active {
                            active_bundles.push((e.bound_code, e.confidence as f32));
                            max_conf = max_conf.max(e.confidence as f32);
                            if trace_parts.len() < 3 {
                                let neg_pfx = if e.negated { "!" } else { "" };
                                trace_parts.push(format!("{}{}:{}:{}", neg_pfx, e.subject, e.relation, e.object));
                            }
                        }
                    }
                }
                // Also pull 2-hop inherited `is_a` concept activation
                for inf in self.infer(w, "is_a", 2).into_iter().take(2) {
                    if inf.hops >= 2 {
                        active_bundles.push((inf.binary_code, inf.confidence as f32));
                        provenance = "composed";
                        max_conf = max_conf.max(inf.confidence as f32);
                        if trace_parts.len() < 4 {
                            trace_parts.push(inf.trace);
                        }
                    }
                }
            }
        }

        // 2. Check textual factorized MKB facts (guarded by operator+number consistency)
        let mut fact_domain = String::new();
        let mut fact_q = String::new();
        let mut fact_a = String::new();
        let mut fact_sim = 0.0f64;
        let mut fact_idf = 0.0f64;
        if let Some((f, sim, idf_s)) = self.query_fact(text, tau_h, tau_idf) {
            fact_domain = f.domain.clone();
            fact_q = f.q.clone();
            fact_a = f.a.clone();
            fact_sim = sim;
            fact_idf = idf_s;
            active_bundles.push((f.code, (1.4 * sim) as f32));
            let a_code = encode_text_factorized_1024(&f.a);
            active_bundles.push((a_code, (1.1 * f.confidence as f64) as f32));
            max_conf = max_conf.max((sim * 0.6 + idf_s * 0.4) as f32);
            provenance = "fact_direct";
        }

        // 3. Fallback: always emit the factorized query binary encoding so neural layers see consistent geometry
        if active_bundles.is_empty() {
            let qcode = encode_text_factorized_1024(text);
            return CognitiveContext {
                code: qcode,
                confidence: 0.0,
                provenance: "empty",
                fact_domain,
                fact_q,
                fact_a,
                fact_sim,
                fact_idf,
                trace: String::new(),
            };
        }

        let code = bundle_codes_1024(&active_bundles, fnv1a_64(text.as_bytes()));
        CognitiveContext {
            code,
            confidence: max_conf.clamp(0.0, 1.0),
            provenance,
            fact_domain,
            fact_q,
            fact_a,
            fact_sim,
            fact_idf,
            trace: trace_parts.join(" | "),
        }
    }

    pub fn binary_vector_bytes(&self) -> usize {
        (self.concepts.len() + self.prototypes.len() + self.edges.len() + self.facts.len()) * CMKB_WORDS * 8
    }

    pub fn active_edge_count(&self) -> usize {
        self.edges.iter().filter(|e| e.active).count()
    }

    /// Atomic binary serialization (`CMKB` v1) with trailing FNV-64 integrity checksum.
    pub fn save_bin(&self, path: &str) -> io::Result<()> {
        if let Some(p) = Path::new(path).parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p)?;
            }
        }
        let mut buf: Vec<u8> = Vec::with_capacity(64 + self.binary_vector_bytes());
        buf.extend_from_slice(b"CMKB");
        buf.extend_from_slice(&1u32.to_le_bytes()); // version 1
        buf.extend_from_slice(&self.step.to_le_bytes());
        buf.extend_from_slice(&(self.concepts.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.prototypes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.edges.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.facts.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.idf.len() as u32).to_le_bytes());

        let write_str = |b: &mut Vec<u8>, s: &str| {
            let sb = s.as_bytes();
            b.extend_from_slice(&(sb.len() as u32).to_le_bytes());
            b.extend_from_slice(sb);
        };
        let write_code = |b: &mut Vec<u8>, c: &[u64; CMKB_WORDS]| {
            for &w in c {
                b.extend_from_slice(&w.to_le_bytes());
            }
        };

        for (k, c) in &self.concepts {
            write_str(&mut buf, k);
            write_code(&mut buf, c);
        }
        for (k, c) in &self.prototypes {
            write_str(&mut buf, k);
            write_code(&mut buf, c);
        }
        for e in &self.edges {
            buf.extend_from_slice(&e.id.to_le_bytes());
            write_str(&mut buf, &e.subject);
            write_str(&mut buf, &e.relation);
            write_str(&mut buf, &e.object);
            buf.push(if e.negated { 1 } else { 0 });
            buf.push(if e.active { 1 } else { 0 });
            write_str(&mut buf, &e.domain);
            write_code(&mut buf, &e.bound_code);
            buf.extend_from_slice(&(e.support_sources.len() as u32).to_le_bytes());
            for &sid in &e.support_sources {
                buf.extend_from_slice(&sid.to_le_bytes());
            }
            buf.extend_from_slice(&e.evidence_weight.to_le_bytes());
            buf.extend_from_slice(&e.raw_observations.to_le_bytes());
            buf.extend_from_slice(&e.contradiction_weight.to_le_bytes());
            buf.extend_from_slice(&e.confidence.to_le_bytes());
            buf.extend_from_slice(&e.assoc_strength.to_le_bytes());
            buf.extend_from_slice(&e.last_step.to_le_bytes());
            buf.extend_from_slice(&e.superseded_by.unwrap_or(u32::MAX).to_le_bytes());
        }
        for f in &self.facts {
            write_code(&mut buf, &f.code);
            write_str(&mut buf, &f.domain);
            write_str(&mut buf, &f.q);
            write_str(&mut buf, &f.a);
            buf.extend_from_slice(&f.confidence.to_le_bytes());
            buf.extend_from_slice(&f.support_count.to_le_bytes());
            buf.push(if f.active { 1 } else { 0 });
        }
        for (w, &v) in &self.idf {
            write_str(&mut buf, w);
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let checksum = fnv1a_64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());

        let tmp = format!("{}.tmp", path);
        let mut f = File::create(&tmp)?;
        f.write_all(&buf)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Strict checksum-verified loader for `CMKB` v1 files.
    pub fn load_bin(path: &str) -> io::Result<Self> {
        let data = fs::read(path)?;
        if data.len() < 44 || &data[0..4] != b"CMKB" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid CMKB magic"));
        }
        let body_len = data.len() - 8;
        let expected_sum = u64::from_le_bytes([
            data[body_len], data[body_len + 1], data[body_len + 2], data[body_len + 3],
            data[body_len + 4], data[body_len + 5], data[body_len + 6], data[body_len + 7],
        ]);
        let actual_sum = fnv1a_64(&data[..body_len]);
        if actual_sum != expected_sum {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "CMKB checksum mismatch"));
        }
        let d = &data[..body_len];
        let mut pos = 4usize;
        let read_u32 = |s: &[u8], p: &mut usize| -> io::Result<u32> {
            if *p + 4 > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof u32")); }
            let v = u32::from_le_bytes([s[*p], s[*p + 1], s[*p + 2], s[*p + 3]]);
            *p += 4;
            Ok(v)
        };
        let read_u64 = |s: &[u8], p: &mut usize| -> io::Result<u64> {
            if *p + 8 > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof u64")); }
            let v = u64::from_le_bytes([s[*p], s[*p + 1], s[*p + 2], s[*p + 3], s[*p + 4], s[*p + 5], s[*p + 6], s[*p + 7]]);
            *p += 8;
            Ok(v)
        };
        let read_f64 = |s: &[u8], p: &mut usize| -> io::Result<f64> {
            Ok(f64::from_bits(read_u64(s, p)?))
        };
        let read_f32 = |s: &[u8], p: &mut usize| -> io::Result<f32> {
            Ok(f32::from_bits(read_u32(s, p)?))
        };
        let read_str = |s: &[u8], p: &mut usize| -> io::Result<String> {
            let n = read_u32(s, p)? as usize;
            if *p + n > s.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof str")); }
            let out = String::from_utf8_lossy(&s[*p..*p + n]).into_owned();
            *p += n;
            Ok(out)
        };
        let read_code = |s: &[u8], p: &mut usize| -> io::Result<[u64; CMKB_WORDS]> {
            let mut c = [0u64; CMKB_WORDS];
            for w in &mut c {
                *w = read_u64(s, p)?;
            }
            Ok(c)
        };

        let ver = read_u32(d, &mut pos)?;
        if ver != 1 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Unsupported CMKB version"));
        }
        let step = read_u64(d, &mut pos)?;
        let n_concepts = read_u32(d, &mut pos)? as usize;
        let n_protos = read_u32(d, &mut pos)? as usize;
        let n_edges = read_u32(d, &mut pos)? as usize;
        let n_facts = read_u32(d, &mut pos)? as usize;
        let n_idf = read_u32(d, &mut pos)? as usize;

        let mut mk = Self::new();
        mk.step = step;
        for _ in 0..n_concepts {
            let k = read_str(d, &mut pos)?;
            let c = read_code(d, &mut pos)?;
            mk.concepts.insert(k, c);
        }
        for _ in 0..n_protos {
            let k = read_str(d, &mut pos)?;
            let c = read_code(d, &mut pos)?;
            mk.prototypes.insert(k, c);
        }
        for _ in 0..n_edges {
            let id = read_u32(d, &mut pos)?;
            let subject = read_str(d, &mut pos)?;
            let relation = read_str(d, &mut pos)?;
            let object = read_str(d, &mut pos)?;
            if pos + 2 > d.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof flags")); }
            let negated = d[pos] != 0;
            let active = d[pos + 1] != 0;
            pos += 2;
            let domain = read_str(d, &mut pos)?;
            let bound_code = read_code(d, &mut pos)?;
            let ns = read_u32(d, &mut pos)? as usize;
            let mut support_sources = BTreeSet::new();
            for _ in 0..ns {
                support_sources.insert(read_u64(d, &mut pos)?);
            }
            let evidence_weight = read_f64(d, &mut pos)?;
            let raw_observations = read_u32(d, &mut pos)?;
            let contradiction_weight = read_f64(d, &mut pos)?;
            let confidence = read_f64(d, &mut pos)?;
            let assoc_strength = read_f64(d, &mut pos)?;
            let last_step = read_u64(d, &mut pos)?;
            let sup = read_u32(d, &mut pos)?;
            let superseded_by = if sup == u32::MAX { None } else { Some(sup) };

            let idx = mk.edges.len();
            mk.edge_lookup.insert((subject.clone(), relation.clone(), object.clone(), negated), idx);
            mk.by_subject.entry(subject.clone()).or_default().push(idx);
            mk.by_sr.entry((subject.clone(), relation.clone())).or_default().push(idx);
            mk.edges.push(KnowledgeEdge {
                id, subject, relation, object, negated, domain, bound_code,
                support_sources, evidence_weight, raw_observations, contradiction_weight,
                confidence, assoc_strength, last_step, active, superseded_by,
            });
        }
        for _ in 0..n_facts {
            let code = read_code(d, &mut pos)?;
            let domain = read_str(d, &mut pos)?;
            let q = read_str(d, &mut pos)?;
            let a = read_str(d, &mut pos)?;
            let confidence = read_f32(d, &mut pos)?;
            if pos + 3 > d.len() { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof fact tail")); }
            let support_count = u16::from_le_bytes([d[pos], d[pos + 1]]);
            let active = d[pos + 2] != 0;
            pos += 3;
            let q_words: HashSet<String> = normalize_words_list(&q).into_iter().collect();
            mk.facts.push(FactEntry { domain, q, a, code, q_words, confidence, support_count, active });
        }
        for _ in 0..n_idf {
            let w = read_str(d, &mut pos)?;
            let v = read_f64(d, &mut pos)?;
            mk.idf.insert(w, v);
        }
        Ok(mk)
    }

    /// Seed a rich bilingual foundational cognitive ontology (taxonomy, physical, causal,
    /// exception overrides, and ordering) into MKB without storing derived multi-hop answers.
    pub fn seed_foundational_ontology(&mut self) {
        let triples: &[(&str, &str, &str, bool, &str, u64, f64)] = &[
            // Taxonomy chain (NEVER stores kucing->bernapas_paru directly — must be INFERRED!)
            ("kucing", "is_a", "felidae", false, "biologi", 1, 0.95),
            ("harimau", "is_a", "felidae", false, "biologi", 1, 0.95),
            ("singa", "is_a", "felidae", false, "biologi", 1, 0.95),
            ("felidae", "is_a", "mamalia", false, "biologi", 1, 0.95),
            ("paus", "is_a", "mamalia", false, "biologi", 1, 0.95),
            ("lumba_lumba", "is_a", "mamalia", false, "biologi", 1, 0.95),
            ("anjing", "is_a", "mamalia", false, "biologi", 1, 0.95),
            ("mamalia", "is_a", "hewan", false, "biologi", 1, 0.95),
            ("hewan", "is_a", "makhluk_hidup", false, "biologi", 1, 0.95),
            ("mamalia", "bernapas", "paru_paru", false, "biologi", 2, 0.95),
            ("mamalia", "darah", "panas", false, "biologi", 2, 0.95),
            ("hewan", "butuh", "energi", false, "biologi", 2, 0.95),
            // Birds + exception override (penguin is a bird that CANNOT fly!)
            ("elang", "is_a", "burung", false, "biologi", 1, 0.95),
            ("merpati", "is_a", "burung", false, "biologi", 1, 0.95),
            ("penguin", "is_a", "burung", false, "biologi", 1, 0.95),
            ("burung", "is_a", "hewan", false, "biologi", 1, 0.95),
            ("burung", "bisa", "terbang", false, "biologi", 2, 0.90),
            ("penguin", "bisa", "terbang", true, "biologi", 3, 0.98), // NEGATED EXCEPTION!
            ("penguin", "bisa", "berenang", false, "biologi", 3, 0.95),
            // Physics & materials
            ("tembaga", "is_a", "logam", false, "fisika", 1, 0.95),
            ("aluminium", "is_a", "logam", false, "fisika", 1, 0.95),
            ("besi", "is_a", "logam", false, "fisika", 1, 0.95),
            ("logam", "menghantarkan", "listrik", false, "fisika", 2, 0.95),
            ("logam", "menghantarkan", "panas", false, "fisika", 2, 0.95),
            // Causal chains (NEVER stores hujan->rawan_kecelakaan directly)
            ("hujan", "menyebabkan", "jalan_basah", false, "kausal", 1, 0.92),
            ("jalan_basah", "menyebabkan", "jalan_licin", false, "kausal", 1, 0.92),
            ("jalan_licin", "menyebabkan", "rawan_kecelakaan", false, "kausal", 2, 0.90),
            ("suhu_bawah_nol", "menyebabkan", "air_membeku", false, "kausal", 1, 0.95),
            ("baterai_habis", "menyebabkan", "ponsel_mati", false, "kausal", 1, 0.95),
            // AI / Architecture concepts
            ("red_queen", "is_a", "arsitektur_o1", false, "ai", 1, 0.95),
            ("deltanet", "is_a", "arsitektur_o1", false, "ai", 1, 0.95),
            ("arsitektur_o1", "memakai", "memori_konstan", false, "ai", 2, 0.95),
            ("mkb", "is_a", "representasi_biner", false, "ai", 1, 0.95),
            ("representasi_biner", "memakai", "hamming_avx2", false, "ai", 2, 0.95),
            // Functional facts (used for testing correction & contradiction)
            ("indonesia", "ibu_kota", "jakarta", false, "geografi", 1, 0.95),
            ("jepang", "ibu_kota", "tokyo", false, "geografi", 1, 0.95),
            ("perancis", "ibu_kota", "paris", false, "geografi", 1, 0.95),
        ];
        for &(s, r, o, neg, dom, src, q) in triples {
            self.learn_triple(s, r, o, neg, dom, src, q);
        }
        self.consolidate(0.15, 0.98);
    }
}

fn json_extract_str(line: &str, key: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_is_exact_involution_and_permute_invertible() {
        let s = deterministic_code_1024(11);
        let r = deterministic_code_1024(22);
        let o = deterministic_code_1024(33);
        let bound = bind_triple(&s, &r, &o);
        let rec = unbind_object(&bound, &s, &r);
        assert_eq!(rec, o);
    }

    #[test]
    fn inference_composes_multihop_and_respects_exceptions() {
        let mut mk = CognitiveMkb::new();
        mk.seed_foundational_ontology();
        // Derived 3-hop: kucing -> felidae -> mamalia -> bernapas paru_paru (NEVER stored directly!)
        let ans = mk.entails("kucing", "bernapas", "paru_paru", 4).expect("should infer");
        assert!(ans.0 && ans.2 == "inherited");
        // Exception override: penguin is_a burung, burung bisa terbang, penguin NOT bisa terbang
        let p = mk.entails("penguin", "bisa", "terbang", 4).expect("should override");
        assert!(!p.0 && p.2 == "exception_override");
        // Causal 3-hop: hujan -> jalan_basah -> jalan_licin -> rawan_kecelakaan
        let c = mk.entails("hujan", "menyebabkan", "rawan_kecelakaan", 4).expect("should chain");
        assert!(c.0 && c.2 == "causal");
    }

    #[test]
    fn repeated_single_source_lie_cannot_override_verified_truth() {
        let mut mk = CognitiveMkb::new();
        // Two independent high-quality sources verify jakarta
        mk.learn_triple("indonesia", "ibu_kota", "jakarta", false, "geo", 101, 0.90);
        mk.learn_triple("indonesia", "ibu_kota", "jakarta", false, "geo", 102, 0.90);
        // One low-quality spam source repeats a contradiction 50 times
        let mut rejected = 0;
        for _ in 0..50 {
            let res = mk.learn_triple("indonesia", "ibu_kota", "mars", false, "spam", 999, 0.25);
            if res.action == "rejected_weak_contradiction" || res.action == "duplicate_source_capped" {
                rejected += 1;
            }
        }
        assert_eq!(rejected, 50);
        let truth = mk.entails("indonesia", "ibu_kota", "jakarta", 2).unwrap();
        assert!(truth.0);
        assert!(mk.entails("indonesia", "ibu_kota", "mars", 2).is_none());
    }

    #[test]
    fn cmkb_binary_roundtrip_and_checksum_detects_corruption() {
        let mut mk = CognitiveMkb::new();
        mk.seed_foundational_ontology();
        let path = "/tmp/test_red_queen_v4.cmkb";
        mk.save_bin(path).unwrap();
        let loaded = CognitiveMkb::load_bin(path).unwrap();
        assert_eq!(loaded.edges.len(), mk.edges.len());
        assert!(loaded.entails("kucing", "bernapas", "paru_paru", 4).is_some());

        // Corrupt 1 byte -> checksum must reject!
        let mut raw = fs::read(path).unwrap();
        raw[16] ^= 0xFF;
        fs::write(path, raw).unwrap();
        assert!(CognitiveMkb::load_bin(path).is_err());
        let _ = fs::remove_file(path);
    }
}
