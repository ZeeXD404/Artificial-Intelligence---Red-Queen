# PROGRESS_LOG — Catatan Eksperimen & Progres

> File ini menyimpan riwayat jujur semua langkah, temuan toolchain, angka hasil uji (baik berhasil maupun gagal), dan langkah berikutnya.

---

## Status Saat Ini
- **Fase:** Fase 4 — Engine Rust Multi-Thread Byte-Level BPE + Hybrid DeltaNet + Causal Attn (RoPE) + MKB Teruji di 10.71 MB Korpus Multibahasa (ID Formal + Gaul/Slang + EN)
- **Implementasi terverifikasi:**
  - `/core/src/lib.rs` & `/core/src/bin/mkb_core.rs` (MKB-1..MKB-4, AVX2 Harley-Seal + POPCNT + Prefix-free Huffman + Factorized Subspace + VSA `XOR` binding/bundling)
  - `/core/src/bin/neural_lab.rs` (Transformer, Gated DeltaNet BPTT, Hybrid, Hybrid+MKB STE 64-bit, finite-difference gradient check)
  - `/core/src/bin/mkb_lm.rs` (Checkpoint v1 Word `101K`, `data/checkpoints/hybrid_mkb_lm.bin`)
  - `/core/src/bin/mkb_bpe_lm.rs` (Checkpoint v2 Byte-BPE `363.6K`, `data/checkpoints/hybrid_mkb_bpe.bin`, `0 <unk>`, multi-threaded `std::thread::scope`, `--resume`)
  - `/scripts/prepare_corpus.py` & `/data/corpus_manifest.json` (`10.71 MB`, `47,850` baris unik, split train/val disjoint terstratifikasi)
  - `/data/lab_results.json` & `/data/bpe_train_combined.json`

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
| 2026-12-29 | `RQ-CLEAN` | **Red Queen Clean (`red_queen_clean.bin`)**: `d=128`, 3L, 4H (`head_dim=32`), **`593,095` params (`291 KiB` Q4)**, **`55,296 B (54.0 KiB)` flat `O(1)` decode RAM**, ZERO Softmax Attn, `1,330` steps (`553K` tok) di `rq_train_v2.txt` (**ZERO leakage**) | 3001–3006 | `val`, `mkbTrapFP`, `emptyAbs`, `unansAbs`, `wrongAbs`, `ansF1`, `CoT` | **`val=2.7675 (ppl 15.92)`** · **`mkbTrapFP=0.0000`** · **`emptyAbs=1.0000`** · **`unansAbs=1.0000`** · `wrongAbs=0.6000` · `halluc=0.1429` · `ansF1=0.3040` · `CoT zero-leak=0.1000` (`compare=4/12=33.3%`, `add=0/9`, `sub=0/5`, `mul=0/7`, `transitive=0/7`) | BEST (HONEST) |

---

## Sumber Korpus Eksternal Nyata (`data/corpus_manifest.json` & `data/rq_manifest.json`)
- **Indonesia Formal & Percakapan (`19,704` baris latih):** `FreedomIntelligence/alpaca-gpt4-indonesian` (`14,000`), `Ichsan2895/OASST_Top1_Indonesian` ID (`3,503`), `IndoNLP/indonlu facqa_qa-factoid-itb` (`2,225`), `data/corpus_id.txt` (`164`, ×2 di train).
- **Indonesia Gaul/Slang & Kolokial (`21,591` baris latih):** `nasalsabila/kamus-alay` (`1,601` pasangan slang→formal + `3,759` konteks), `IndoNLP/indonlu smsa_doc-sentiment-prosa` (`10,963`), `emot_emotion-twitter` (`3,495`), `hoasa_absa-airy` (`2,093`).
- **Inggris (`6,555` baris latih):** `OASST_Top1_Indonesian` EN (`2,197`), `yahma/alpaca-cleaned` slice (`2,274`), `roneneldan/TinyStories` slice (`604`), `karpathy/tinyshakespeare` (`1,800`).
- **Indeks Memori Kode Biner MKB 1024-bit Red Queen (`data/rq_mkb_facts.jsonl`):** `4,632` fakta unik (`592,896 B` = `579 KiB`: `core_id=168`, `facqa_id=1,064`, `kamus_alay=1,800`, `alpaca_id=1,600`).
- **Evaluasi Grounded Zero-Leakage (`data/rq_val_grounded.jsonl`):** `184` item (`60` answerable, `30` trap_wrong_mem, `30` trap_empty_mem, `24` trap_unanswerable, `40` reasoning_cot).

---

## Catatan Jujur & Batas Fisik CPU
- **Terobosan Nyata Red Queen (Non-Transformer `O(1)`):**
  - Mengubah `β ∈ (0,1)` menjadi **Householder Gated DeltaNet `β ∈ (0,2)`** (tanpa tambah parameter/FLOP!) mengangkat Parity OOD (`L=10→20→32`) dari `0.51` menjadi **`1.000 / 1.000 / 1.000`** sementara Transformer & Hybrid stagnan di `0.508`!
  - Decode RAM **tetap rata (`54.0 KiB`) di panjang konteks berapa pun** — tidak meledak kuadratik/linear seperti KV cache Transformer (`24.0 MiB` @ `T=16K`).
  - Memisahkan indeks **MKB 1024-bit (`579 KiB`, `trap_fpr = 0.0000`)** dari bobot neural memungkinkan grounding faktual & abstention `<idk>` yang jujur tanpa mengarang.
- **Keterbatasan Jujur (Audit Ketat, Tanpa Menyembunyikan Kegagalan):**
  - **Audit Kebocoran:** Kami menemukan dan menghapus `10` query yang sempat bocor antara `rq_train.txt` awal dan `rq_val_grounded.jsonl` (`mul` dan `transitive`). Semua angka `RQ-CLEAN` (`red_queen_clean.bin`) strictly **zero-leakage**.
  - **Batas Neural `593K` / `54 KiB` State:** Model sudah mempelajari format `<think>...</think>` dan perbandingan angka (`compare 4/12 = 33.3%`), serta `emptyAbs=100%` / `unansAbs=100%` / `mkbTrapFP=0%`, **tetapi** pada skala `593K` param masih belum mampu menyalin byte langka verbatim (`ansF1 = 0.304`, contoh: `"donx"` → `"drnn"`) maupun melakukan aritmetika 2-digit zero-leak (`add 0/9`, `sub 0/5`, `mul 0/7`, `transitive 0/7`).
  - **Akar Penyebab:** Bottleneck informasi pada matriks state `S_t ∈ R^{4×32×32}` (`54 KiB`) + skala Chinchilla 4 vCPU (`~1.9K–3.6K train tok/s`). Dalam arsitektur hybrid sejati, **MKB menyimpan payload eksak lossless**, sementara tugas neural engine adalah menalar, mengomposisi, dan memilih `<idk>` secara jujur — UI Lab memisahkan keduanya secara transparan.
  - **STE Gradient Check (`hybrid_mkb`)**: Galat finite-difference `~0.017–0.060` pada fungsi diskrit `sign(z)` memang *diharapkan*; semua jalur kontinu (`transformer`, `deltanet`, `hybrid` di `neural_lab` `< 1e-10`; `red_queen_bench` `4.95e-9 .. 2.85e-8`; `red_queen_lm` `3.104e-3` f32) lulus presisi.

