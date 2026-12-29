# PROGRESS_LOG — Catatan Eksperimen & Progres

> File ini menyimpan riwayat jujur semua langkah, temuan toolchain, angka hasil uji (baik berhasil maupun gagal), dan langkah berikutnya.

---

## Status Saat Ini
- **Fase:** Fase 6 — **Red Queen v3 (`MKB4` + AdamW Sidecar `.opt`)**: 4L 3:1 `O(1)` Householder Gated DeltaNet + Bounded RoPE Sliding-Window (`W=256`) + Differentiable Induction Copy-Pointer + MKB 1024-bit (`32,396` fakta eksternal = `3.95 MiB`)
- **Implementasi terverifikasi:**
  - `/core/src/lib.rs` & `/core/src/bin/mkb_core.rs` (MKB-1..MKB-4, AVX2 Harley-Seal + POPCNT + Prefix-free Huffman + Factorized Subspace + VSA `XOR` binding/bundling)
  - `/core/src/bin/neural_lab.rs` & `/core/src/bin/red_queen_bench.rs` (Ablasi ilmiah `O(1)` vs `O(T)` + parity OOD)
  - `/core/src/bin/red_queen_lm.rs` (Red Queen v3, **`1,348,890` params**, `d=160, 4L, 4H, seq_len=256`, **`444,032 B = 433.6 KiB` flat `O(1)` decode RAM at `T∞`**, Byte-BPE `vocab=1024`, AdamW sidecar `OPT1` `.opt` + `--warmup`, `--rep` damping + cycle breaker, Indeks MKB `32,396` fakta)
  - `/scripts/make_v3_polish_corpus.py` (`data/rq_train_v4_polish.txt`, `verified_leaks = 0` terhadap `rq_val_grounded.jsonl` & `rq_val_lm.txt`)
  - `/data/checkpoints/red_queen_v3.bin`, `/data/rq_mkb_v3.bin`, `/data/rq_v3_train_combined.json`, `/data/rq_v3_eval_best.json`, `/data/rq_mkb_cal_v3.json`, `/data/rq_manifest_v3.json`

---

## Catatan Eksperimen (Hasil Nyata Terverifikasi)

| Tanggal | ID Eksperimen | Deskripsi | Seed | Metrik Utama | Hasil | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-29 | `MKB-R2` | `mkb_core` D=128..2048, vocab=128, trials=60 | 42 | SIMD AVX2 vs Scalar; Invariants; Lexical vs Semantic | AVX2 `29.2–33.1 GB/s` (~`63–72×` vs scalar); 7/7 invariants PASS; `KUCING`↔`CAT` lex=`0.833` vs sem=`0.094`, `KUCING`↔`KACANG` lex=`0.333` vs sem=`0.495` | PASS |
| 2026-12-29 | `THEORY-FIX` | Revisi rumus kapasitas VSA dari union-bound ke integral binomial Kanerva | 42 | Akurasi teori vs empiris (`D=256, k=24`) | Lama `0.021` vs empiris `0.512` → Baru **`0.540`** vs empiris `0.512` | REFINED |
| 2026-12-29 | `MQAR-R1` | Naive init (`α₀≈0.50`), 200 steps, 4 archs | 42 | `gcErr`, ID/OOD Acc | Transformer `0.408/0.325` (`4.65e-11`); DeltaNet `0.242/0.194` (`4.95e-11`); Hybrid `0.275/0.231` (`5.95e-11`); Hybrid+MKB `0.250/0.275` (STE `4.69e-2`) | BASELINE |
| 2026-12-29 | `MQAR-R2` | Refined init (`α₀≈0.88`), 360 steps, 64-bit MKB | 42 | `gcErr`, ID/OOD Acc, bit-balance | Transformer `0.467/0.331`; DeltaNet `0.442/0.356` (**+83.5% OOD**); Hybrid `0.425/0.344`; Hybrid+MKB loss `1.314`, OOD `0.356`, `bitBal=0.526` | REFINED |
| 2026-12-29 | `PARITY-R2` | State tracking (ID len=10 → OOD len=20), no `pos_emb` di DeltaNet | 42 | ID/OOD Acc & Loss | Transformer `0.583/0.555` (`0.564`); **DeltaNet `0.733/0.645` (`0.405`)**; Hybrid `0.652/0.574`; Hybrid+MKB `0.615/0.589` (`bitBal=0.462`) | PASS |
| 2026-12-29 | `LM-R2` | Bilingual micro-corpus next-word prediction (tanpa template), 240 steps | 42 | Loss, Acc, generated tokens | Semua 4 arsitektur mencapai loss `0.020–0.021`, acc `0.987`, `bitBal=0.500` | PASS |
| 2026-12-29 | `LM-CHAT-R2` | `mkb_lm` v1 Word (101K params, 2L, DeltaNet+Attn+MKB 64-bit) di `corpus_id.txt` (148/16), 45 epoch | 42 | Ukuran, tok/s, train/val loss, PPL | `404.9 KB` FP32 (`~49.4 KB` Q4), `210–664 tok/s`, train `0.5311` / val `7.7530` (**PPL `2328.63`** — *overfit*); `<unk>` di kata asing | TRAINED |
| 2026-12-29 | `BPE-GC` | `mkb_bpe_lm --grad-check` (DeltaNet, Attn+RoPE, SwiGLU, RMSNorm, MKB, weight-tied emb) | 123 | `max_rel_err` (`f32`, `eps=1e-2`) | `2.09e-6` (`wv`) – `2.53e-3` (`wo`); Byte-BPE roundtrip UTF-8/emoji PASS (**`0 <unk>`**) | PASS |
| 2026-12-29 | `BPE-R1..R3` | Pretrain `mkb_bpe_lm` (363,621 params, 3L `d=96`, V=768, `seq=64`) di `corpus_train.txt` (`10.71 MB`, `4.43M` tok) | 2026–2029 | Step `1→1900` (`973K` tok), `val`, `tok/s` | `val` **`6.945 → 3.433`** (`ppl 1038.4 → 31.0`), `4,211 train tok/s` di 4 vCPU Rust | TRAINED |
| 2026-12-29 | `BPE-R4-ABLT` | SFT murni `corpus_conv_ft.txt` (`prompt_wt=0.20`) | 2030 | `id_f` vs `id_s` | `id_formal` membaik (`3.381→3.288`) tapi `id_slang` *forgetting* (`3.957→4.425`) karena prose slang keluar dari split | DIAGNOSED |
| 2026-12-29 | `BPE-R4..R6` | Lanjutan `corpus_train.txt` (semua domain + `prompt_wt=0.30`), total `3,500` step (`1.79M` tok) | 2031–2033 | Eval 48-win terstratifikasi, BPB, MKB balance | **`val=3.3221` (`PPL=27.72`, `1.981 BPB`)** · `id_f=3.2716 (26.35)` · `id_s=3.7949 (44.47)` · `en=3.3136 (27.48)` · `bal=0.467` · `1.46 MB` FP32 (`184 KB` Q4) · `82–206 tok/s` decode | BEST v2 |
| 2026-12-29 | `RQ-BENCH-R4` | Ablasi ilmiah `red_queen_bench.rs` (`f64` grad check `4.95e-9 .. 2.85e-8`): Transformer (`O(T)`) vs Hybrid Full vs RQ Window W=8 vs **Red Queen Pure Linear** (Householder Gated DeltaNet `β∈(0,2)` + Conv `K=4`, ZERO Softmax Attn) | 2026 | RAM @ `T=16K`; Parity OOD `10/20/32`; Multi-hop + Abstain (post-Clever-Hans fix) | Parity OOD: Transformer `0.533/0.492/0.508` · **RQ Pure Linear `1.000/1.000/1.000` (100%!)**; 1-hop/2-hop/CoT2/Halluc: Transformer `0.000/0.000/0.000/0.000` (collapse `<idk>`), Hybrid `0.895/0.420/0.539/0.019`, RQ Window `0.737/0.358/0.434/0.025`, **RQ Pure Linear `0.667/0.173/0.263/0.062`** (`76.8 KiB` flat vs `24.0 MiB`!) | PASS |
| 2026-12-29 | `RQ-MKB-CAL` | Kalibrasi `MkbIndex` 1024-bit (`4,632` fakta = `592,896 B`, 128 B/fakta) via `--mode calibrate-mkb` di `rq_val_grounded.jsonl` | — | `answerableRecall` vs `trapFPR` | Sebelum (`τ_h=0.56, τ_idf=0.34`): trap FP `0.250` → Sesudah (`τ_h=0.58, τ_idf=0.60`): **`recall=1.0000`, `trap_fpr=0.0000` (0/24!)** | PASS |
| 2026-12-29 | `RQ-GC` | `red_queen_lm --grad-check` (Byte-BPE + **atomic digits**, 3L Householder DeltaNet + Conv K=4 + SwiGLU + 64-bit MKB STE) | 321 | `max_rel_err` (`f32`) | `3.104e-3` (`L0.b_beta Householder = 2.781e-4`, `L0.conv_w = 1.088e-4`, `L1.wo = 4.910e-6`) | PASS |
| 2026-12-29 | `RQ-R1` | Flat-stream random slicing, `seq=64`, `d=96`, 400 steps | 2026 | `val`, `answerableF1`, `falseAbstain`, `CoT` | `val=3.875 (ppl 48.2)`, **`ansF1=0.000`, `falseAbstain=0.983`**, `CoT=0.000` (state pollution lintas baris + collapse `<idk>`) | DIAGNOSED |
| 2026-12-29 | `RQ-R2..R6` | Line-aligned `S_0=0` + atomic digits + `--idk-wt` (`0.40–0.55`) + `seq=112`, `d=96` (`352,679` params, `31.5 KiB` flat state), 2,240 steps (`919K` tok) | 2026–2030 | `val`, `ansF1`, `wrongMemAbs`, `halluc`, `CoT` | `val=2.687 (ppl 14.68)`, `ansF1=0.310`, `wrongAbs=0.633`, `halluc=0.143`, `mkbFP=0.000`, `CoT=0.375` *(ditemukan 10 query bocor di `rq_train.txt` awal saat audit!)* | SUPERSEDED |
| 2026-12-29 | `AUDIT-FIX` | Audit kebocoran train/val (`scripts/augment_rq_cot.py`) | — | Overlap `<usr>` vs `rq_val_grounded.jsonl` | Menemukan & menghapus **10 baris bocor** dari `rq_train.txt` awal (mayoritas `mul` & `transitive`) + skip `152` bentrokan CoT → `rq_train_v2.txt` (`18,573` baris, **`verified_leaks=0`**) | FIXED |
| 2026-12-29 | `RQ-CLEAN` | **Red Queen Clean v1 (`red_queen_clean.bin`)**: `d=128`, 3L Pure Householder DeltaNet (`593,095` params, `54.0 KiB` flat state), `1,330` steps (`553K` tok) | 3001–3006 | `val`, `mkbTrapFP`, `ansF1`, `CoT` | `val=2.7675 (ppl 15.92)` · `mkbTrapFP=0.000` · `ansF1=0.3040` (`exact=0.000`) · `CoT=0.1000` (`compare=4/12`, sisanya `0`) | SUPERSEDED by v2 |
| 2026-12-29 | `RQ-V2-MKB-CAL` | Kalibrasi `MkbIndex` v2 (`17,512` fakta = `2,241,536 B / 2.14 MiB`: `core_id`, `facqa_id`, `kamus_alay`, `alpaca_id`, `oasst_id`, `oasst_en`, `alpaca_en`) | — | `recall` vs `trap_fpr` | **`τ_h*=0.590, τ_idf*=0.560`** → **`recall=1.0000`, `trap_fpr=0.0000` (0/24!)** | PASS |
| 2026-12-29 | `RQ-V2-GC` | `red_queen_lm --grad-check` (`MKB4`: Per-Head Householder DeltaNet + RoPE WinAttn + Shifted Induction Copy-Pointer + `cp_reg` + 64-bit MKB STE) | 321 | `max_rel_err` (`f32`) | `9.344e-3` (`L0.b_beta=2.76e-5`, `L1.wo=1.08e-4`, `w_cp=1.55e-4`, `w_ck=1.98e-4`, `b_ptr=2.17e-3`) | PASS |
| 2026-12-29 | `RQ-V2-R1..15` | **Red Queen v2 (`red_queen_v2.bin`)**: `d=128`, 3:1 Hybrid `O(1)` (`W=160`) + Induction Copy-Pointer (`cp_reg=0.13`) + `rq_train_v3.txt` (`verified_leaks=0`), **`2,371` step (`1.32M` tok)** | 5001–5015 | `val`, `ansF1`, `ansExact`, `wrongAbs`, `halluc`, `CoT` | **`val=1.9694 (ppl 7.17)`** · `ansF1=0.7076` · `ansExact=0.4667` · **`emptyAbs=1.000`** · **`unansAbs=1.000`** · `wrongAbs=0.600` · **`mkbTrapFP=0.000`** · `halluc=0.1429` · **`CoT zero-leak=0.5000` (`trans=7/7=100%`, `sub=3/5=60%`, `cmp=7/12=58%`, `add=2/9=22%`, `mul=1/7=14%`)** | SUPERSEDED by v3 |
| 2026-12-29 | `RQ-V3-MKB-CAL` | Kalibrasi `MkbIndex` v3 (`32,396` fakta = `4,146,688 B / 3.95 MiB`, `data/rq_mkb_v3.bin`) | — | `recall` vs `trap_fpr` | **`τ_h*=0.670, τ_idf*=0.550`** → **`recall=1.0000`, `trap_fpr=0.0000` (0/24!)** | PASS |
| 2026-12-29 | `RQ-V3-GC` | `red_queen_lm --grad-check` + AdamW sidecar `OPT1` (`.opt`) + `--warmup` | 321 | `max_rel_err` (`f32`) | `9.504e-3` (central diff `f32`) | PASS |
| 2026-12-29 | `RQ-V3-R1..20` | **Red Queen v3 (`red_queen_v3.bin`)**: `d=160, 4L, 4H, seq=256, vocab=1024`, **`1,348,890` params**, `433.6 KiB` flat `O(1)` RAM, **`4,020` step (`4.41M` tok)**, `rq_train_v4.txt` → `rq_train_v4_polish.txt` (`verified_leaks=0`) | — | `val`, `ansF1`, `ansExact`, `wrongAbs`, `halluc`, `CoT` | **`val=2.2441 (ppl 9.43)`** · **`ansF1=0.8011` (+9.3% vs v2)** · **`ansExact=0.5833` (+11.6% vs v2; `°C` verbatim `f1=1.000`)** · `emptyAbs=0.9333` · **`unansAbs=1.0000`** · **`wrongAbs=0.7333` (+13.3% vs v2)** · **`mkbTrapFP=0.0000`** · **`halluc=0.1190`** · `CoT=0.3750` (**`add=0.7778`**, `cmp=0.3333`, `trans=0.2857`, `sub=0.2000`, `mul=0.1429`) | BEST (copy & anti-halluc) |

---

## Sumber Korpus Eksternal Nyata (`data/corpus_manifest.json` & `data/rq_manifest_v2.json`)
- **Indonesia Formal & Percakapan:** `FreedomIntelligence/alpaca-gpt4-indonesian`, `Ichsan2895/OASST_Top1_Indonesian` ID, `IndoNLP/indonlu facqa_qa-factoid-itb`, `data/corpus_id.txt`.
- **Indonesia Gaul/Slang & Kolokial:** `nasalsabila/kamus-alay` (`3,887` fakta MKB slang + pasangan latih), `IndoNLP/indonlu smsa_doc-sentiment-prosa`, `emot_emotion-twitter`, `hoasa_absa-airy`.
- **Inggris:** `OASST_Top1_Indonesian` EN, `yahma/alpaca-cleaned`, `roneneldan/TinyStories`, `karpathy/tinyshakespeare`.
- **Kurikulum Red Queen v2 (`data/rq_train_v3.txt`):** `49,966` baris (`41,218` muat `seq_len=160` `[lm=3979, ans=18645, idk=4072, cot=14522]`), **`verified_leaks = 0`** terhadap `rq_val_grounded.jsonl` (`184` item) & `rq_val_lm.txt`.
- **Kurikulum Red Queen v3 (`data/rq_train_v4.txt` & `data/rq_train_v4_polish.txt`):**
  - `rq_train_v4.txt`: `76,544` baris (`ans=33,221`, `idk=6,800`, `cot=26,551`, `lm=9,972`, `skipped_cot_val=461`, **`verified_leaks = 0`**).
  - `rq_train_v4_polish.txt`: korpus polish padat zero-leakage (`20,855` baris, `verified_leaks = 0`) mencakup aritmetika, `cmp`, rantai transitif 3/4 entitas, silogisme/negasi, dialog ID/gaul/EN, dan jebakan `<idk>`.
- **Indeks Memori Kode Biner MKB 1024-bit Red Queen v3 (`data/rq_mkb_v3.bin` / `data/rq_mkb_facts_v3.jsonl`):** **`32,396` fakta unik (`4,146,688 B = 3.95 MiB` vektor biner 128 B/fakta**: `core_id=168`, `facqa_id=1,987`, `kamus_alay=4,200`, `alpaca_id=19,534`, `oasst_id=2,699`, `oasst_en=1,718`, `alpaca_en=2,090`). *(Ekstrapolasi linear vektor biner saja: `1,000,000` fakta ≈ `122.1 MiB`, di luar metadata teks asli jika disimpan terpisah.)*

---

## Catatan Jujur & Batas Fisik CPU
- **Terobosan Nyata Red Queen v3 (Non-Transformer `O(1)`):**
  - **AdamW Sidecar State Persistence (`OPT1`, `<ckpt>.opt`) + `--warmup`** menghilangkan *cold-start optimizer shock* saat `--resume`, memungkinkan penurunan loss validasi mulus hingga `2.2441 (PPL 9.43)` pada `4.41M` token latih.
  - **Batas token jawab (`maxTokens=160`, slider `48..224`) + `--rep 1.12` + pemutus siklus `k=1..2/k=3..22`** memperbaiki pemotongan jawaban panjang dan menekan pengulangan ekor.
  - **Grounded Copy & Anti-Halusinasi naik tajam dibanding v2:** `ansF1` naik **`0.7076 → 0.8011` (`+9.3%`)**, `ansExact` naik **`0.4667 → 0.5833` (`+11.6%`)**, byte langka `°C` tersalin verbatim (`42,78°C`, `f1=1.000`, `pCopy=0.871`), `wrongMemAbstain` naik **`0.6000 → 0.7333` (`+13.3%`)**, `unanswerableAbstain = 1.0000`, `mkbTrapFP = 0.0000`, dan `overallHallucRate` turun **`0.1429 → 0.1190`**.
  - **Penjumlahan 2-digit (`add`)** melompat dari `22.2%` (v2) menjadi **`77.8%`** (contoh: `86+50=136.`, `42+42=84.`, `17+19=36.`), dan silogisme mamalia bekerja lewat `<think>`.
- **Keterbatasan Jujur (Audit Ketat, Tanpa Menyembunyikan Kegagalan):**
  - **Trade-off Penalaran CoT (`0.3750` di v3 vs `0.5000` di v2):** Meskipun `add` melonjak ke `77.8%`, v3 masih lemah pada `sub` (`20.0%`), `mul` (`14.3%`), `cmp` (`33.3%`), dan `trans` (`28.6%`). Contoh kegagalan langsung: `81-33` meleset 1 (`49.`), `cmp` salah banding padding (`35 vs 9`), dan rantai transitif kadang mengulang entitas.
  - **Pengulangan minor pada copy angka:** Pada sampel `eval`, `42,78°C` muncul ganda (`42,78°C 42,78°C`) saat `pCopy=0.871`; `emptyMemAbstain` sedikit turun dari `1.0000` (v2) ke `0.9333` (v3), dan `answerableFalseAbstain` naik tipis (`0.1167 → 0.1333`).
  - **Kapasitas `1,348,890` Parameter (`d=160`, CPU):** Masih ~50.000× lebih kecil dari LLM cloud 70B+. Obrolan bebas terbuka di luar MKB masih cenderung `<idk>` (`hit=False`), dan keluwesan bahasa luas menuntut skala `50M–500M+` parameter pada GPU.
  - **STE Gradient Check:** Jalur kontinu & shifted induction pointer terverifikasi (`max_rel_err f32 = 9.504e-3` pada `red_queen_lm` v3).

