use std::hint::black_box;
use std::time::Instant;

use mkb_lab_core::{
    build_demo_ontology, bundle_naive, bundle_refined, hamming_best, json_escape,
    lexical_distance, theoretical_vsa_item_accuracy, BitVec, PrefixFreeCoder, Rng,
};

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let active_dim = parse_arg_usize(&args, "--dim", 2048).clamp(256, 8192);
    let active_dim = (active_dim / 64) * 64;
    let seed = parse_arg_u64(&args, "--seed", 42);
    let trials = parse_arg_usize(&args, "--trials", 40).clamp(10, 200);
    let vocab_size = parse_arg_usize(&args, "--vocab", 32).clamp(16, 128);

    // ------------------------------------------------------------------
    // 0. Exact Mathematical & Hardware Invariant Checks
    // ------------------------------------------------------------------
    let mut inv_rng = Rng::new(seed ^ 0xA5A5);
    let a = BitVec::random(active_dim, &mut inv_rng);
    let b = BitVec::random(active_dim, &mut inv_rng);
    let c = BitVec::random(active_dim, &mut inv_rng);
    let xor_involution_ok = a.bind(&b).bind(&b) == a;
    let ham_sym_ok = a.hamming(&b) == b.hamming(&a);
    let ham_tri_ok = a.hamming(&c) <= a.hamming(&b) + b.hamming(&c);
    let perm_inv_ok = a.permute(137).unpermute(137) == a;

    let sample_corpus = b"kucing mengeong berbulu mamalia felidae harimau mengaum anjing menggonggong elang terbang laptop menghitung memori ponsel portabel kacang tumbuhan";
    let coder = PrefixFreeCoder::from_corpus(sample_corpus);
    let (encoded, total_bits) = coder.encode(sample_corpus);
    let decoded = coder.decode(&encoded, total_bits);
    let huffman_lossless_ok = decoded == sample_corpus;

    let scalar_dist = a.hamming_scalar_bits(&b);
    let popcnt_dist = a.hamming(&b);
    let best_dist = hamming_best(&a.words, &b.words);
    let simd_parity_ok = scalar_dist == popcnt_dist && popcnt_dist == best_dist;

    let has_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let has_avx512_vpopcnt = {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("avx512vpopcntdq")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let has_popcnt = {
        #[cfg(target_arch = "x86_64")]
        {
            is_x86_feature_detected!("popcnt")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    // ------------------------------------------------------------------
    // 1. MKB-1: Compression vs Empirical Entropy & Float Embeddings
    // ------------------------------------------------------------------
    let entropy_bpb = PrefixFreeCoder::empirical_entropy_bits_per_byte(sample_corpus);
    let huffman_bpb = total_bits as f64 / sample_corpus.len() as f64;
    let mkb_bytes_per_concept = active_dim / 8;
    let f32_bytes_per_concept = active_dim * 4;
    let f16_bytes_per_concept = active_dim * 2;
    let i8_bytes_per_concept = active_dim;

    // Also measure standard 384-d float32 embedding comparison
    let emb384_f32_bytes = 384 * 4;

    // ------------------------------------------------------------------
    // 2. MKB-2: Cross-Talk Capacity vs Dimension D (Naive vs Refined)
    // ------------------------------------------------------------------
    let dims = [128usize, 256, 512, 1024, 2048];
    let k_list = [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64];
    let mut capacity_json = Vec::new();

    for &dim in &dims {
        let mut cap_rng = Rng::new(seed ^ (dim as u64 * 1337));
        let roles: Vec<BitVec> = (0..64).map(|_| BitVec::random(dim, &mut cap_rng)).collect();
        let fillers: Vec<BitVec> = (0..vocab_size).map(|_| BitVec::random(dim, &mut cap_rng)).collect();

        for &k in &k_list {
            let mut naive_hits = 0usize;
            let mut refined_hits = 0usize;
            let mut naive_target_dist_sum = 0.0f64;
            let mut refined_target_dist_sum = 0.0f64;
            let mut total_queries = 0usize;

            for t in 0..trials {
                let mut f_idxs: Vec<usize> = (0..vocab_size).collect();
                cap_rng.shuffle(&mut f_idxs);

                let mut bound_items: Vec<BitVec> = Vec::with_capacity(k);
                let mut expected: Vec<usize> = Vec::with_capacity(k);
                for j in 0..k {
                    let f_idx = f_idxs[j % vocab_size];
                    bound_items.push(roles[j].bind(&fillers[f_idx]));
                    expected.push(f_idx);
                }

                let refs_naive: Vec<&BitVec> = bound_items.iter().collect();
                let refs_refined: Vec<(&BitVec, f32)> = bound_items.iter().map(|v| (v, 1.0)).collect();

                let mem_naive = bundle_naive(&refs_naive, dim);
                let mem_refined = bundle_refined(&refs_refined, dim, seed.wrapping_add(t as u64 * 997 + k as u64));

                // Test query on up to 4 roles per trial for stable variance
                let q_count = k.min(4);
                for j in 0..q_count {
                    let probe_naive = mem_naive.bind(&roles[j]);
                    let probe_refined = mem_refined.bind(&roles[j]);

                    let mut best_n = 0usize;
                    let mut best_nd = u32::MAX;
                    let mut best_r = 0usize;
                    let mut best_rd = u32::MAX;

                    for (fi, fv) in fillers.iter().enumerate() {
                        let dn = hamming_best(&probe_naive.words, &fv.words);
                        if dn < best_nd {
                            best_nd = dn;
                            best_n = fi;
                        }
                        let dr = hamming_best(&probe_refined.words, &fv.words);
                        if dr < best_rd {
                            best_rd = dr;
                            best_r = fi;
                        }
                    }

                    if best_n == expected[j] {
                        naive_hits += 1;
                    }
                    if best_r == expected[j] {
                        refined_hits += 1;
                    }
                    naive_target_dist_sum += hamming_best(&probe_naive.words, &fillers[expected[j]].words) as f64 / dim as f64;
                    refined_target_dist_sum += hamming_best(&probe_refined.words, &fillers[expected[j]].words) as f64 / dim as f64;
                    total_queries += 1;
                }
            }

            let theo_acc = theoretical_vsa_item_accuracy(dim, k, vocab_size);
            capacity_json.push(format!(
                "{{\"dim\":{},\"k\":{},\"naiveAcc\":{:.4},\"refinedAcc\":{:.4},\"theoreticalAcc\":{:.4},\"naiveAvgDist\":{:.4},\"refinedAvgDist\":{:.4}}}",
                dim,
                k,
                naive_hits as f64 / total_queries as f64,
                refined_hits as f64 / total_queries as f64,
                theo_acc,
                naive_target_dist_sum / total_queries as f64,
                refined_target_dist_sum / total_queries as f64
            ));
        }
    }

    // ------------------------------------------------------------------
    // 3. MKB-3: Hierarchical Factorized Ontology (Lexical vs Semantic)
    // ------------------------------------------------------------------
    let concepts = build_demo_ontology(active_dim, seed);
    let q_slice = active_dim / 4;
    let mut pair_json = Vec::new();
    let pairs = [
        ("kucing", "cat_en"),
        ("kucing", "harimau"),
        ("kucing", "anjing"),
        ("kucing", "elang"),
        ("kucing", "kacang"),
        ("kucing", "laptop"),
        ("kacang", "mangga"),
        ("laptop", "ponsel"),
    ];
    for &(id_a, id_b) in &pairs {
        let ca = concepts.iter().find(|c| c.id == id_a).unwrap();
        let cb = concepts.iter().find(|c| c.id == id_b).unwrap();
        let lex_d = lexical_distance(&ca.lexical_id, &cb.lexical_id);
        let sem_full = ca.code.normalized_hamming(&cb.code);
        let sem_tax = ca.code.hamming_slice(&cb.code, 0, q_slice) as f64 / q_slice as f64;
        let sem_phys = ca.code.hamming_slice(&cb.code, q_slice, q_slice * 2) as f64 / q_slice as f64;
        let sem_func = ca.code.hamming_slice(&cb.code, q_slice * 2, q_slice * 3) as f64 / q_slice as f64;
        let sem_caus = ca.code.hamming_slice(&cb.code, q_slice * 3, active_dim) as f64 / q_slice as f64;
        pair_json.push(format!(
            "{{\"a\":\"{}\",\"b\":\"{}\",\"lexicalDist\":{:.4},\"semanticFull\":{:.4},\"taxDist\":{:.4},\"physDist\":{:.4},\"funcDist\":{:.4},\"causDist\":{:.4}}}",
            json_escape(&ca.lexical_id),
            json_escape(&cb.lexical_id),
            lex_d,
            sem_full,
            sem_tax,
            sem_phys,
            sem_func,
            sem_caus
        ));
    }

    // Live VSA compositional binding demo:
    // Episode = (PERAN_OBJEK ⊕ KUCING) + (PERAN_WARNA ⊕ HITAM) + (PERAN_AKSI ⊕ BERBURU)
    let mut comp_rng = Rng::new(seed ^ 0xCAFE);
    let r_obj = BitVec::random(active_dim, &mut comp_rng);
    let r_loc = BitVec::random(active_dim, &mut comp_rng);
    let r_act = BitVec::random(active_dim, &mut comp_rng);
    let f_hunt = BitVec::random(active_dim, &mut comp_rng);
    let f_home = BitVec::random(active_dim, &mut comp_rng);
    let f_code = BitVec::random(active_dim, &mut comp_rng);

    let kucing = concepts.iter().find(|c| c.id == "kucing").unwrap();
    let e1 = r_obj.bind(&kucing.code);
    let e2 = r_loc.bind(&f_home);
    let e3 = r_act.bind(&f_hunt);
    let episode = bundle_refined(&[(&e1, 1.0), (&e2, 1.0), (&e3, 1.0)], active_dim, seed + 55);
    let unbind_obj = episode.bind(&r_obj);
    let mut obj_ranks: Vec<(String, f64)> = concepts
        .iter()
        .map(|c| (c.lexical_id.clone(), unbind_obj.normalized_hamming(&c.code)))
        .collect();
    obj_ranks.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap());
    let unbind_act_hunt = episode.bind(&r_act).normalized_hamming(&f_hunt);
    let unbind_act_code = episode.bind(&r_act).normalized_hamming(&f_code);
    let binding_demo_ok = obj_ranks[0].0 == "KUCING" || obj_ranks[0].0 == "CAT";

    let mut concept_json = Vec::new();
    for c in &concepts {
        let path_str = c
            .taxonomy_path
            .iter()
            .map(|p| format!("\"{}\"", json_escape(p)))
            .collect::<Vec<_>>()
            .join(",");
        let attr_str = c
            .attributes
            .iter()
            .map(|p| format!("\"{}\"", json_escape(p)))
            .collect::<Vec<_>>()
            .join(",");
        concept_json.push(format!(
            "{{\"id\":\"{}\",\"lexicalId\":\"{}\",\"lexicalEn\":\"{}\",\"taxonomy\":[{}],\"attributes\":[{}],\"bitPreview\":\"{}\",\"hexPrefix\":\"{}\",\"popcount\":{}}}",
            json_escape(&c.id),
            json_escape(&c.lexical_id),
            json_escape(&c.lexical_en),
            path_str,
            attr_str,
            c.code.to_bit_preview(128),
            c.code.to_hex(16),
            c.code.popcount()
        ));
    }

    // ------------------------------------------------------------------
    // 4. MKB-4: SIMD Throughput Benchmark on Real Host CPU
    // ------------------------------------------------------------------
    let db_count = 4096usize;
    let queries_bench = 64usize;
    let mut bench_rng = Rng::new(seed ^ 0xBEEF);
    let db: Vec<BitVec> = (0..db_count).map(|_| BitVec::random(active_dim, &mut bench_rng)).collect();
    let qs: Vec<BitVec> = (0..queries_bench).map(|_| BitVec::random(active_dim, &mut bench_rng)).collect();
    let total_pairs = (db_count * queries_bench) as f64;
    let total_bytes_scanned = total_pairs * (active_dim as f64 / 8.0) * 2.0; // both vectors read

    // Scalar bit-loop (run fewer queries to keep latency fast & crisp)
    let scalar_q = 4usize;
    let t0 = Instant::now();
    let mut acc_s = 0u64;
    for q in &qs[..scalar_q] {
        for item in &db {
            acc_s = acc_s.wrapping_add(black_box(q.hamming_scalar_bits(item)) as u64);
        }
    }
    let dt_scalar = t0.elapsed().as_secs_f64();
    let scalar_pairs = (db_count * scalar_q) as f64;
    let scalar_bytes = scalar_pairs * (active_dim as f64 / 8.0) * 2.0;
    let scalar_ns = (dt_scalar * 1e9) / scalar_pairs;
    let scalar_gbs = scalar_bytes / dt_scalar / 1e9;

    // Hardware POPCNT (`u64::count_ones`)
    let t1 = Instant::now();
    let mut acc_p = 0u64;
    let mut acc_p_first4 = 0u64;
    for (qi, q) in qs.iter().enumerate() {
        for item in &db {
            let d = black_box(q.hamming(item)) as u64;
            acc_p = acc_p.wrapping_add(d);
            if qi < scalar_q {
                acc_p_first4 = acc_p_first4.wrapping_add(d);
            }
        }
    }
    let dt_popcnt = t1.elapsed().as_secs_f64();
    let popcnt_ns = (dt_popcnt * 1e9) / total_pairs;
    let popcnt_gbs = total_bytes_scanned / dt_popcnt / 1e9;

    // AVX2 Harley-Seal (if supported) or fallback best
    let t2 = Instant::now();
    let mut acc_a = 0u64;
    for q in &qs {
        for item in &db {
            acc_a = acc_a.wrapping_add(black_box(hamming_best(&q.words, &item.words)) as u64);
        }
    }
    let dt_avx2 = t2.elapsed().as_secs_f64();
    let avx2_ns = (dt_avx2 * 1e9) / total_pairs;
    let avx2_gbs = total_bytes_scanned / dt_avx2 / 1e9;
    // Prevent dead-code elimination while verifying bit-exact parity across ALL 3 kernels
    assert_eq!(acc_s, acc_p_first4, "Scalar and POPCNT checksum mismatch!");
    assert_eq!(acc_p, acc_a, "POPCNT and AVX2 checksum mismatch!");

    let ranks_json = obj_ranks
        .iter()
        .take(5)
        .map(|(lbl, d)| format!("{{\"label\":\"{}\",\"dist\":{:.4}}}", json_escape(lbl), d))
        .collect::<Vec<_>>()
        .join(",");

    // Emit clean single JSON payload
    println!(
        "{{\"engine\":\"rust-mkb-core\",\"dim\":{},\"seed\":{},\"trials\":{},\"vocabSize\":{},\"cpuFeatures\":{{\"popcnt\":{},\"avx2\":{},\"avx512vpopcntdq\":{}}},\"invariants\":{{\"xorInvolution\":{},\"hammingSymmetry\":{},\"hammingTriangle\":{},\"permutationInverse\":{},\"huffmanLossless\":{},\"simdParity\":{},\"bindingDemoRecovered\":{}}},\"compression\":{{\"sampleBytes\":{},\"huffmanBytes\":{},\"huffmanTotalBits\":{},\"empiricalEntropyBpb\":{:.4},\"huffmanBpb\":{:.4},\"mkbBytesPerConcept\":{},\"i8BytesPerConcept\":{},\"f16BytesPerConcept\":{},\"f32BytesPerConcept\":{},\"ratioVsF32\":{:.2},\"ratioVsF16\":{:.2},\"ratioVsEmb384F32\":{:.2}}},\"capacityCurve\":[{}],\"ontology\":{{\"subspaceBits\":{},\"concepts\":[{}],\"pairs\":[{}],\"bindingDemo\":{{\"episodePreview\":\"{}\",\"topObjectMatches\":[{}],\"actionHuntDist\":{:.4},\"actionUnrelatedCodeDist\":{:.4}}}}},\"simdBench\":{{\"dbCount\":{},\"dim\":{},\"scalar\":{{\"nsPerPair\":{:.2},\"gbPerSec\":{:.3},\"checksum\":{}}},\"popcnt\":{{\"nsPerPair\":{:.2},\"gbPerSec\":{:.3},\"speedupVsScalar\":{:.2},\"checksum\":{}}},\"avx2\":{{\"nsPerPair\":{:.2},\"gbPerSec\":{:.3},\"speedupVsScalar\":{:.2},\"checksum\":{}}}}}}}",
        active_dim,
        seed,
        trials,
        vocab_size,
        has_popcnt,
        has_avx2,
        has_avx512_vpopcnt,
        xor_involution_ok,
        ham_sym_ok,
        ham_tri_ok,
        perm_inv_ok,
        huffman_lossless_ok,
        simd_parity_ok,
        binding_demo_ok,
        sample_corpus.len(),
        encoded.len(),
        total_bits,
        entropy_bpb,
        huffman_bpb,
        mkb_bytes_per_concept,
        i8_bytes_per_concept,
        f16_bytes_per_concept,
        f32_bytes_per_concept,
        f32_bytes_per_concept as f64 / mkb_bytes_per_concept as f64,
        f16_bytes_per_concept as f64 / mkb_bytes_per_concept as f64,
        emb384_f32_bytes as f64 / mkb_bytes_per_concept as f64,
        capacity_json.join(","),
        q_slice,
        concept_json.join(","),
        pair_json.join(","),
        episode.to_bit_preview(128),
        ranks_json,
        unbind_act_hunt,
        unbind_act_code,
        db_count,
        active_dim,
        scalar_ns,
        scalar_gbs,
        acc_s,
        popcnt_ns,
        popcnt_gbs,
        scalar_ns / popcnt_ns,
        acc_p,
        avx2_ns,
        avx2_gbs,
        scalar_ns / avx2_ns,
        acc_a,
    );
}
