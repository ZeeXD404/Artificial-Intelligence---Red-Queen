//! Deterministic PRNG (SplitMix64 + Xoshiro256**), bitvector storage,
//! hardware-accelerated POPCNT / AVX2 Hamming distance, prefix-free lexical
//! coder, and MKB Dual (Hierarchical Factorized Subspace + VSA Spatter Codes).

use std::collections::BTreeMap;

pub mod cognitive_mkb;

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed ^ 0x9E37_79B9_7F4A_7C15 }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1)
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn next_normal(&mut self) -> f64 {
        // Box-Muller transform
        let u1 = (self.next_f64()).max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Fixed-dimension packed binary vector (multiple of 64 bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitVec {
    pub dim: usize,
    pub words: Vec<u64>,
}

impl BitVec {
    pub fn zeros(dim: usize) -> Self {
        assert!(dim % 64 == 0 && dim > 0, "dim must be a positive multiple of 64");
        Self {
            dim,
            words: vec![0u64; dim / 64],
        }
    }

    pub fn random(dim: usize, rng: &mut Rng) -> Self {
        assert!(dim % 64 == 0 && dim > 0);
        let mut words = Vec::with_capacity(dim / 64);
        for _ in 0..(dim / 64) {
            words.push(rng.next_u64());
        }
        Self { dim, words }
    }

    #[inline]
    pub fn get_bit(&self, idx: usize) -> bool {
        ((self.words[idx / 64] >> (idx % 64)) & 1) == 1
    }

    #[inline]
    pub fn set_bit(&mut self, idx: usize, val: bool) {
        let w = idx / 64;
        let b = idx % 64;
        if val {
            self.words[w] |= 1u64 << b;
        } else {
            self.words[w] &= !(1u64 << b);
        }
    }

    /// Flip approximately `rate` fraction of bits (for controlled inheritance/delta).
    pub fn mutate(&self, rate: f64, rng: &mut Rng) -> Self {
        let mut out = self.clone();
        for i in 0..self.dim {
            if rng.next_f64() < rate {
                let b = out.get_bit(i);
                out.set_bit(i, !b);
            }
        }
        out
    }

    /// Slice copy from `other` into `[bit_start..bit_end]`.
    pub fn copy_range_from(&mut self, other: &BitVec, bit_start: usize, bit_end: usize) {
        debug_assert!(bit_end <= self.dim && bit_end <= other.dim);
        for i in bit_start..bit_end {
            self.set_bit(i, other.get_bit(i));
        }
    }

    /// VSA Binding via bitwise XOR (exact involution: (a ^ b) ^ b == a).
    pub fn bind(&self, other: &BitVec) -> BitVec {
        debug_assert_eq!(self.dim, other.dim);
        let words = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(a, b)| a ^ b)
            .collect();
        BitVec {
            dim: self.dim,
            words,
        }
    }

    /// Circular left bit-shift (permutation operator for sequence/role ordering).
    pub fn permute(&self, shift: usize) -> BitVec {
        let n = self.dim;
        let s = shift % n;
        if s == 0 {
            return self.clone();
        }
        let mut out = BitVec::zeros(n);
        for i in 0..n {
            if self.get_bit(i) {
                out.set_bit((i + s) % n, true);
            }
        }
        out
    }

    /// Inverse circular shift.
    pub fn unpermute(&self, shift: usize) -> BitVec {
        let s = shift % self.dim;
        self.permute((self.dim - s) % self.dim)
    }

    /// Naive scalar bit-by-bit Hamming distance (baseline for SIMD benchmark).
    #[inline(never)]
    pub fn hamming_scalar_bits(&self, other: &BitVec) -> u32 {
        let mut dist = 0u32;
        for (&a, &b) in self.words.iter().zip(other.words.iter()) {
            let mut x = a ^ b;
            while x != 0 {
                dist += (x & 1) as u32;
                x >>= 1;
            }
        }
        dist
    }

    /// Hardware POPCNT Hamming distance (`u64::count_ones()`).
    #[inline]
    pub fn hamming(&self, other: &BitVec) -> u32 {
        let mut dist = 0u32;
        for (&a, &b) in self.words.iter().zip(other.words.iter()) {
            dist += (a ^ b).count_ones();
        }
        dist
    }

    /// Hamming distance restricted to a bit range `[bit_start..bit_end)`.
    pub fn hamming_slice(&self, other: &BitVec, bit_start: usize, bit_end: usize) -> u32 {
        let mut dist = 0u32;
        let mut pos = bit_start;
        while pos < bit_end {
            if pos % 64 == 0 && pos + 64 <= bit_end {
                let w = pos / 64;
                dist += (self.words[w] ^ other.words[w]).count_ones();
                pos += 64;
            } else {
                if self.get_bit(pos) != other.get_bit(pos) {
                    dist += 1;
                }
                pos += 1;
            }
        }
        dist
    }

    pub fn normalized_hamming(&self, other: &BitVec) -> f64 {
        self.hamming(other) as f64 / self.dim as f64
    }

    pub fn popcount(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    pub fn to_bit_preview(&self, bits: usize) -> String {
        let take = bits.min(self.dim);
        let mut s = String::with_capacity(take);
        for i in 0..take {
            s.push(if self.get_bit(i) { '1' } else { '0' });
        }
        s
    }

    pub fn to_hex(&self, bytes: usize) -> String {
        let max_bytes = (self.dim / 8).min(bytes);
        let mut s = String::with_capacity(max_bytes * 2);
        for b in 0..max_bytes {
            let w = self.words[b / 8];
            let byte = ((w >> ((b % 8) * 8)) & 0xFF) as u8;
            s.push_str(&format!("{:02x}", byte));
        }
        s
    }
}

/// Fast AVX2 Hamming distance using Harley-Seal style lookup popcount on 256-bit lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn hamming_avx2_slice(a: &[u64], b: &[u64]) -> u32 {
    use std::arch::x86_64::*;

    let len = a.len().min(b.len());
    let byte_len = len * 8;
    let pa = a.as_ptr() as *const u8;
    let pb = b.as_ptr() as *const u8;

    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;

    while i + 32 <= byte_len {
        let va = _mm256_loadu_si256(pa.add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(pb.add(i) as *const __m256i);
        let vx = _mm256_xor_si256(va, vb);
        let lo = _mm256_and_si256(vx, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16(vx, 4), low_mask);
        let cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
        i += 32;
    }

    let mut tmp = [0u64; 4];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let mut total = (tmp[0] + tmp[1] + tmp[2] + tmp[3]) as u32;

    let words_done = i / 8;
    for w in words_done..len {
        total += (a[w] ^ b[w]).count_ones();
    }
    total
}

/// Dispatches best available Hamming kernel for slice of u64 words.
#[inline]
pub fn hamming_best(a: &[u64], b: &[u64]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && a.len() >= 16 {
            return unsafe { hamming_avx2_slice(a, b) };
        }
    }
    let mut d = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        d += (x ^ y).count_ones();
    }
    d
}

/// Naive majority-vote bundling (even count ties broken strictly to 0).
pub fn bundle_naive(items: &[&BitVec], dim: usize) -> BitVec {
    let mut counts = vec![0i32; dim];
    for item in items {
        for i in 0..dim {
            counts[i] += if item.get_bit(i) { 1 } else { -1 };
        }
    }
    let mut out = BitVec::zeros(dim);
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            out.set_bit(i, true);
        }
    }
    out
}

/// Refined majority-vote bundling:
/// 1) Supports optional importance weighting (`weights`),
/// 2) Breaks exact ties (`c == 0`) deterministically with balanced pseudo-random bits
///    instead of biasing all tied bits to 0 (which hurts capacity when `k` is even!).
pub fn bundle_refined(items: &[(&BitVec, f32)], dim: usize, tie_seed: u64) -> BitVec {
    let mut counts = vec![0.0f32; dim];
    for (item, w) in items {
        let weight = *w;
        for i in 0..dim {
            counts[i] += if item.get_bit(i) { weight } else { -weight };
        }
    }
    let mut rng = Rng::new(tie_seed);
    let mut out = BitVec::zeros(dim);
    for (i, &c) in counts.iter().enumerate() {
        let bit = if c > 1e-6 {
            true
        } else if c < -1e-6 {
            false
        } else {
            (rng.next_u64() & 1) == 1
        };
        out.set_bit(i, bit);
    }
    out
}

/// Prefix-free Canonical Huffman Coder (Lexical/Orthographic layer — kept strictly separate from MKB semantic codes!).
#[derive(Clone, Debug)]
pub struct PrefixFreeCoder {
    pub codes: BTreeMap<u8, (u32, u8)>, // byte -> (bits_msb_first, length)
}

impl PrefixFreeCoder {
    pub fn from_corpus(data: &[u8]) -> Self {
        let mut freq = [0usize; 256];
        for &b in data {
            freq[b as usize] += 1;
        }
        // Build Huffman tree using a simple sorted vector (tiny 256-symbol alphabet).
        #[derive(Clone)]
        enum Node {
            Leaf { sym: u8, f: usize },
            Inner { left: Box<Node>, right: Box<Node>, f: usize },
        }
        impl Node {
            fn freq(&self) -> usize {
                match self {
                    Node::Leaf { f, .. } | Node::Inner { f, .. } => *f,
                }
            }
        }
        let mut nodes: Vec<Node> = Vec::new();
        for (sym, &f) in freq.iter().enumerate() {
            if f > 0 {
                nodes.push(Node::Leaf { sym: sym as u8, f });
            }
        }
        if nodes.is_empty() {
            return Self { codes: BTreeMap::new() };
        }
        if nodes.len() == 1 {
            let mut codes = BTreeMap::new();
            if let Node::Leaf { sym, .. } = nodes[0] {
                codes.insert(sym, (0u32, 1u8));
            }
            return Self { codes };
        }
        while nodes.len() > 1 {
            nodes.sort_by_key(|n| n.freq());
            let a = nodes.remove(0);
            let b = nodes.remove(0);
            let f = a.freq() + b.freq();
            nodes.push(Node::Inner {
                left: Box::new(a),
                right: Box::new(b),
                f,
            });
        }
        let mut codes = BTreeMap::new();
        fn walk(node: &Node, prefix: u32, depth: u8, out: &mut BTreeMap<u8, (u32, u8)>) {
            match node {
                Node::Leaf { sym, .. } => {
                    out.insert(*sym, (prefix, depth));
                }
                Node::Inner { left, right, .. } => {
                    walk(left, prefix << 1, depth + 1, out);
                    walk(right, (prefix << 1) | 1, depth + 1, out);
                }
            }
        }
        walk(&nodes[0], 0, 0, &mut codes);
        Self { codes }
    }

    pub fn encode(&self, data: &[u8]) -> (Vec<u8>, usize) {
        let mut bytes = Vec::new();
        let mut cur = 0u8;
        let mut bits_in_cur = 0u8;
        let mut total_bits = 0usize;

        for &sym in data {
            let &(code, len) = self.codes.get(&sym).expect("symbol missing in prefix-free table");
            for i in (0..len).rev() {
                let bit = ((code >> i) & 1) as u8;
                cur = (cur << 1) | bit;
                bits_in_cur += 1;
                total_bits += 1;
                if bits_in_cur == 8 {
                    bytes.push(cur);
                    cur = 0;
                    bits_in_cur = 0;
                }
            }
        }
        if bits_in_cur > 0 {
            cur <<= 8 - bits_in_cur;
            bytes.push(cur);
        }
        (bytes, total_bits)
    }

    pub fn decode(&self, encoded: &[u8], total_bits: usize) -> Vec<u8> {
        let mut rev: BTreeMap<(u32, u8), u8> = BTreeMap::new();
        for (&sym, &pair) in &self.codes {
            rev.insert(pair, sym);
        }
        let mut out = Vec::new();
        let mut cur_code = 0u32;
        let mut cur_len = 0u8;
        let mut consumed = 0usize;

        for &byte in encoded {
            for i in (0..8).rev() {
                if consumed >= total_bits {
                    return out;
                }
                let bit = ((byte >> i) & 1) as u32;
                cur_code = (cur_code << 1) | bit;
                cur_len += 1;
                consumed += 1;
                if let Some(&sym) = rev.get(&(cur_code, cur_len)) {
                    out.push(sym);
                    cur_code = 0;
                    cur_len = 0;
                }
            }
        }
        out
    }

    pub fn empirical_entropy_bits_per_byte(data: &[u8]) -> f64 {
        if data.is_empty() {
            return 0.0;
        }
        let mut freq = [0usize; 256];
        for &b in data {
            freq[b as usize] += 1;
        }
        let n = data.len() as f64;
        let mut h = 0.0;
        for &f in &freq {
            if f > 0 {
                let p = f as f64 / n;
                h -= p * p.log2();
            }
        }
        h
    }
}

/// Approximate complementary error function / normal CDF for theoretical VSA bundling accuracy.
pub fn normal_cdf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 approximation for erf
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-z * z).exp();
    0.5 * (1.0 + sign * y)
}

/// Exact probability that a single bit matches a target vector in an unbiased majority-vote bundle of `k` bipolar vectors.
pub fn exact_vsa_bit_agreement(k: usize) -> f64 {
    if k <= 1 {
        return 1.0;
    }
    let m = k - 1;
    let even_m = if m % 2 == 0 { m } else { m - 1 };
    let half = even_m / 2;
    // Compute C(even_m, half) / 2^even_m safely in log-space/multiplicatively to avoid overflow
    let mut prob_tie = 1.0f64;
    for i in 1..=half {
        prob_tie *= ((half + i) as f64 / (i as f64)) * 0.25;
    }
    0.5 + 0.5 * prob_tie
}

/// Theoretical Top-1 retrieval accuracy among `vocab_size` orthogonal bipolar fillers
/// when `k` role-filler bindings are bundled into `dim` bits (Kanerva Binary Spatter Code integral).
/// Uses trapezoidal numerical integration over the target similarity distribution N(mu, sig_t^2).
pub fn theoretical_vsa_item_accuracy(dim: usize, k: usize, vocab_size: usize) -> f64 {
    if k <= 1 {
        return 1.0;
    }
    let p = exact_vsa_bit_agreement(k);
    let mu = 2.0 * p - 1.0;
    let sig_t = (4.0 * p * (1.0 - p) / dim as f64).sqrt().max(1e-9);
    let sig_d = (1.0 / dim as f64).sqrt();
    let n_distractors = vocab_size.saturating_sub(1) as i32;

    let steps = 120usize;
    let a = mu - 5.0 * sig_t;
    let b = mu + 5.0 * sig_t;
    let h = (b - a) / steps as f64;
    let inv_norm = 1.0 / (sig_t * (2.0 * std::f64::consts::PI).sqrt());

    let mut total = 0.0f64;
    for i in 0..=steps {
        let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
        let x = a + i as f64 * h;
        let z = (x - mu) / sig_t;
        let pdf = inv_norm * (-0.5 * z * z).exp();
        let p_beat_all = normal_cdf(x / sig_d).powi(n_distractors);
        total += w * h * pdf * p_beat_all;
    }
    total.clamp(0.0, 1.0)
}

/// Factorized Hierarchical Subspace Concept (separating taxonomy, physical, functional, causal).
#[derive(Clone, Debug)]
pub struct MkbConcept {
    pub id: String,
    pub lexical_id: String,
    pub lexical_en: String,
    pub taxonomy_path: Vec<String>,
    pub attributes: Vec<String>,
    pub code: BitVec,
}

/// Build a factorized hierarchical MKB ontology code layout for a given `dim` (multiple of 64):
/// - Subspace 0 (0..25%): Taxonomy hierarchy (coarse macro -> fine sub-branch inherited prefix)
/// - Subspace 1 (25..50%): Physical morphology/properties (superposed VSA property bundle)
/// - Subspace 2 (50..75%): Functional / behavioral role (superposed VSA)
/// - Subspace 3 (75..100%): Causal / contextual domain (superposed VSA)
pub fn build_demo_ontology(dim: usize, seed: u64) -> Vec<MkbConcept> {
    assert!(dim >= 256 && dim % 64 == 0);
    let q = dim / 4;
    let mut rng = Rng::new(seed);

    // Sub-level prototype vectors for orthogonal taxonomy branches
    let proto_entity = BitVec::random(dim, &mut rng);
    let proto_living = proto_entity.mutate(0.28, &mut rng);
    let proto_nonliving = proto_entity.mutate(0.45, &mut rng);

    let proto_animal = proto_living.mutate(0.25, &mut rng);
    let proto_plant = proto_living.mutate(0.42, &mut rng);
    let proto_mammal = proto_animal.mutate(0.22, &mut rng);
    let proto_felidae = proto_mammal.mutate(0.18, &mut rng);
    let proto_canidae = proto_mammal.mutate(0.28, &mut rng);
    let proto_bird = proto_animal.mutate(0.36, &mut rng);
    let proto_grain = proto_plant.mutate(0.24, &mut rng);
    let proto_tree = proto_plant.mutate(0.24, &mut rng);
    let proto_compute = proto_nonliving.mutate(0.26, &mut rng);

    // Attribute atomic bipolar vectors for physical / functional / causal subspaces
    let mut attr_vecs: BTreeMap<&str, BitVec> = BTreeMap::new();
    let attrs = [
        "berbulu", "berkaki_empat", "karnivora", "bercakar", "berkumis",
        "berdarah_panas", "bernapas_paru", "domestik", "liar", "besar", "kecil",
        "bersayap", "berparuh", "terbang", "biji", "dimakan", "tumbuh_tanah",
        "berkayu", "berdaun", "elektronik", "menghitung", "memori", "portabel",
        "berbunyi", "mengeong", "menggonggong", "mengaum", "mencakar",
        "fotosintesis", "air", "panas", "komputer", "berjalan", "berburu",
        "menyimpan_data", "energi_listrik",
    ];
    for a in attrs {
        attr_vecs.insert(a, BitVec::random(dim, &mut rng));
    }

    struct Spec<'a> {
        id: &'a str,
        lex_id: &'a str,
        lex_en: &'a str,
        path: &'a [&'a str],
        tax_base: &'a BitVec,
        tax_delta: f64,
        phys: &'a [&'a str],
        func: &'a [&'a str],
        caus: &'a [&'a str],
    }

    let specs = vec![
        Spec {
            id: "kucing",
            lex_id: "KUCING",
            lex_en: "CAT",
            path: &["Entitas", "MakhlukHidup", "Hewan", "Mamalia", "Felidae"],
            tax_base: &proto_felidae,
            tax_delta: 0.04,
            phys: &["berbulu", "berkaki_empat", "bercakar", "berkumis", "berdarah_panas", "kecil"],
            func: &["karnivora", "domestik", "berjalan", "berburu", "mengeong", "mencakar"],
            caus: &["bernapas_paru", "berbunyi", "domestik"],
        },
        Spec {
            id: "cat_en",
            lex_id: "CAT",
            lex_en: "CAT",
            path: &["Entitas", "MakhlukHidup", "Hewan", "Mamalia", "Felidae"],
            tax_base: &proto_felidae,
            tax_delta: 0.01, // identical essence, distinct lexical spelling!
            phys: &["berbulu", "berkaki_empat", "bercakar", "berkumis", "berdarah_panas", "kecil"],
            func: &["karnivora", "domestik", "berjalan", "berburu", "mengeong", "mencakar"],
            caus: &["bernapas_paru", "berbunyi", "domestik"],
        },
        Spec {
            id: "harimau",
            lex_id: "HARIMAU",
            lex_en: "TIGER",
            path: &["Entitas", "MakhlukHidup", "Hewan", "Mamalia", "Felidae"],
            tax_base: &proto_felidae,
            tax_delta: 0.08,
            phys: &["berbulu", "berkaki_empat", "bercakar", "berkumis", "berdarah_panas", "besar"],
            func: &["karnivora", "liar", "berjalan", "berburu", "mengaum", "mencakar"],
            caus: &["bernapas_paru", "berbunyi", "liar"],
        },
        Spec {
            id: "anjing",
            lex_id: "ANJING",
            lex_en: "DOG",
            path: &["Entitas", "MakhlukHidup", "Hewan", "Mamalia", "Canidae"],
            tax_base: &proto_canidae,
            tax_delta: 0.05,
            phys: &["berbulu", "berkaki_empat", "bercakar", "berdarah_panas", "kecil"],
            func: &["karnivora", "domestik", "berjalan", "berburu", "menggonggong"],
            caus: &["bernapas_paru", "berbunyi", "domestik"],
        },
        Spec {
            id: "elang",
            lex_id: "ELANG",
            lex_en: "EAGLE",
            path: &["Entitas", "MakhlukHidup", "Hewan", "Aves", "Accipitridae"],
            tax_base: &proto_bird,
            tax_delta: 0.05,
            phys: &["berbulu", "bersayap", "berparuh", "bercakar", "berdarah_panas"],
            func: &["karnivora", "liar", "terbang", "berburu"],
            caus: &["bernapas_paru", "liar"],
        },
        Spec {
            id: "kacang",
            lex_id: "KACANG",
            lex_en: "PEANUT",
            path: &["Entitas", "MakhlukHidup", "Tumbuhan", "Legume"],
            tax_base: &proto_grain,
            tax_delta: 0.05,
            phys: &["biji", "kecil", "tumbuh_tanah"],
            func: &["dimakan", "fotosintesis"],
            caus: &["air", "panas", "tumbuh_tanah"],
        },
        Spec {
            id: "mangga",
            lex_id: "MANGGA",
            lex_en: "MANGO",
            path: &["Entitas", "MakhlukHidup", "Tumbuhan", "Pohon"],
            tax_base: &proto_tree,
            tax_delta: 0.05,
            phys: &["berkayu", "berdaun", "besar", "tumbuh_tanah"],
            func: &["dimakan", "fotosintesis"],
            caus: &["air", "panas", "tumbuh_tanah"],
        },
        Spec {
            id: "laptop",
            lex_id: "LAPTOP",
            lex_en: "LAPTOP",
            path: &["Entitas", "NonHidup", "Elektronik", "Komputer"],
            tax_base: &proto_compute,
            tax_delta: 0.04,
            phys: &["elektronik", "portabel", "komputer"],
            func: &["menghitung", "memori", "menyimpan_data"],
            caus: &["energi_listrik", "panas"],
        },
        Spec {
            id: "ponsel",
            lex_id: "PONSEL",
            lex_en: "PHONE",
            path: &["Entitas", "NonHidup", "Elektronik", "Komputer"],
            tax_base: &proto_compute,
            tax_delta: 0.08,
            phys: &["elektronik", "portabel", "kecil", "komputer"],
            func: &["menghitung", "memori", "menyimpan_data", "berbunyi"],
            caus: &["energi_listrik", "panas"],
        },
    ];

    let mut out = Vec::with_capacity(specs.len());
    for (idx, s) in specs.iter().enumerate() {
        let mut code = BitVec::zeros(dim);
        // Subspace 0: hierarchical taxonomy with small micro delta
        let tax_vec = s.tax_base.mutate(s.tax_delta, &mut rng);
        code.copy_range_from(&tax_vec, 0, q);

        // Subspace 1: physical properties bundled via refined tie-breaking
        let phys_refs: Vec<(&BitVec, f32)> = s.phys.iter().map(|a| (attr_vecs.get(a).unwrap(), 1.0)).collect();
        let phys_vec = bundle_refined(&phys_refs, dim, seed.wrapping_add(100 + idx as u64));
        code.copy_range_from(&phys_vec, q, q * 2);

        // Subspace 2: functional behavior
        let func_refs: Vec<(&BitVec, f32)> = s.func.iter().map(|a| (attr_vecs.get(a).unwrap(), 1.0)).collect();
        let func_vec = bundle_refined(&func_refs, dim, seed.wrapping_add(200 + idx as u64));
        code.copy_range_from(&func_vec, q * 2, q * 3);

        // Subspace 3: causal context
        let caus_refs: Vec<(&BitVec, f32)> = s.caus.iter().map(|a| (attr_vecs.get(a).unwrap(), 1.0)).collect();
        let caus_vec = bundle_refined(&caus_refs, dim, seed.wrapping_add(300 + idx as u64));
        code.copy_range_from(&caus_vec, q * 3, dim);

        let mut all_attrs: Vec<String> = Vec::new();
        for a in s.phys.iter().chain(s.func.iter()).chain(s.caus.iter()) {
            all_attrs.push((*a).to_string());
        }

        out.push(MkbConcept {
            id: s.id.to_string(),
            lexical_id: s.lex_id.to_string(),
            lexical_en: s.lex_en.to_string(),
            taxonomy_path: s.path.iter().map(|p| (*p).to_string()).collect(),
            attributes: all_attrs,
            code,
        });
    }
    out
}

/// Normalized character Levenshtein-based orthography distance for contrasting against semantic MKB Hamming.
pub fn lexical_distance(a: &str, b: &str) -> f64 {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let (m, n) = (ac.len(), bc.len());
    if m == 0 && n == 0 {
        return 0.0;
    }
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in 0..=m {
        dp[i][0] = i;
    }
    for j in 0..=n {
        dp[0][j] = j;
    }
    for i in 1..=m {
        for j in 1..=n {
            let cost = if ac[i - 1] == bc[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[m][n] as f64 / m.max(n) as f64
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}
