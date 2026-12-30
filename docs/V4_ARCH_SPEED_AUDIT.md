# Red Queen V4.1 — Audit Arsitektur, Perbaikan Gradien & Optimasi Kecepatan CPU 4-Core

Status verifikasi: **VERIFIED** (seluruh temuan diuji ulang via finite-difference check, benchmark CPU nyata, dan evaluasi held-out tanpa heuristik/template).

## 1. Audit Matematika Gradien (`VERIFIED`)

Saat melakukan audit baris demi baris pada `core/src/bin/red_queen_v4.rs` sebelum pelatihan ulang, ditemukan **5 cacat kritis** yang sebelumnya menghambat konvergensi dan menyebabkan ledakan gradien (`grad_norm = 12.489` pada R4 lama):

1. **Bug Turunan Softmax-Copy-Mixture (`lm_step_seq_weighted`) — KRITIS**
   - Kode lama menghitung `d_logit_tgt * logits[vi] * (δ_{i,tgt} - logits[vi])`.
   - Turunan analitis eksak dari $-\ln((1 - g) q_{\text{tgt}} + g c_{\text{tgt}})$ terhadap logit $z_i$ adalah:
     $$\frac{\partial \mathcal{L}}{\partial z_i} = \left(-\frac{1}{p_{\text{tgt}}}\right) (1 - g)\, q_{\text{tgt}}\, (\delta_{i,\text{tgt}} - q_i)$$
   - Bug lama menggunakan $q_i$ alih-alih $q_{\text{tgt}}$, sehingga mematahkan properti jumlah-nol gradien softmax dan memperkuat gradien token yang salah secara masif.

2. **Bug Skala `1 / n_toks` Tidak Seragam — KRITIS**
   - Sebelumnya hanya `dx_final` yang dibagi `n_toks`, sedangkan gradien kepala output (`tok_emb`), gerbang pointer (`w_ptr`, `b_ptr`), dan proyeksi copy (`w_cp`, `w_ck`) dijumlahkan tanpa pembagian `n_toks` (hingga ~120× terlalu besar dibanding trunk neural).
   - **Perbaikan**: `total_loss_toks` dihitung sebelum loop utama sehingga seluruh jalur kepala output, pointer gate, copy keys, dan trunk berbagi faktor skala `inv_n` yang identik.

3. **Jalur Backprop `copy_k -> tok_emb` Hilang — KRITIS**
   - `copy_k[j] = W_ck * x_l0[j]` sebelumnya tidak mempropagasi `dck` kembali ke `g.tok_emb[ids[j]]`. Ambang skip juga diturunkan dari `1e-6` ke `1e-12`.

4. **Bias Pembobotan Token Pendek (`<idk>` 20× Over-Weighting) — KRITIS**
   - Rata-rata loss per urutan memberi bobot `50%` pada token pertama contoh `<idk>` (2 token) dibanding `2.5%` pada jawaban 40 token.
   - **Perbaikan**: Menambahkan mode **Exact Batch Token-Weighted MLE** (`inv_n = 1.0 / total_batch_loss_toks`) pada `lm_step_seq_weighted` dan `run_preencoded_steps`, sesuai standar Maximum Likelihood Estimation (GPT/Llama/Chinchilla).

5. **State Optimizer Adam (`.opt`) Hilang Setiap `--resume` — TINGGI**
   - Momentum `m_opt` dan varians `v_opt` selalu di-reset ke nol setiap lanjut training, memicu lonjakan `grad_norm`.
   - **Perbaikan**: Format biner persisten `RQO4` (`<ckpt>.opt`) lengkap dengan checksum FNV-1a (`fnv1a_64`).

### Bukti Pengujian Central Finite-Difference (`VERIFIED`)

Perintah: `./core/target/release/red_queen_v4 --mode self-test`

| Pengujian | Hasil | Status |
|---|---|---|
| CoreModel `grad_check` (480 param) | `grad_max_rel_err = 2.568e-6` | **VERIFIED** |
| Full `LmModel` FD check (130 param: DeltaNet L0, RoPE Attn L1, SwiGLU, FiLM, Copy-Pointer, N2B, `tok_emb`) | `lm_grad_max_rel_err = 8.966e-3`, `lm_grad_max_abs_err = 8.959e-4` (worst: `L1.b_kgate`) | **VERIFIED** |
| Konvergensi $O(h^2)$ pada `tok_emb[114]` | `h=5e-3: 7.33e-2 → h=2e-3: 1.27e-2 → h=1e-3: 3.25e-3 → h=5e-4: 6.82e-4` | **VERIFIED** |
| Paritas `V4DecodeState::step` O(1) vs full-seq | `decode_parity_max_diff = 3.725e-9` | **VERIFIED** |
| AVX2 POPCNT vs scalar | `avx2_mismatches = 0` | **VERIFIED** |
| VSA involution, multi-hop, exception, causal, antispam | `true` semua | **VERIFIED** |

---

## 2. Audit & Optimasi Kecepatan CPU 4-Core (`VERIFIED`)

Spesifikasi perangkat keras terukur: **4 core fisik** (`Thread(s) per core: 1`), mendukung **`avx2`, `fma`, `avx512f/dq/bw/vl/vnni`**.

Optimasi rekayasa yang diterapkan tanpa jalan pintas:
1. **Kernel SIMD AVX2+FMA** (`dot_f32_avx2`, `axpy_f32_avx2`) dengan runtime CPU dispatch di `matvec`, `matvec_add_t`, output head, FFN SwiGLU outer-product, proyeksi `wo`/`wq`/`wk`/`wv`, dan reduksi gradien lintas thread.
2. **Pre-tokenisasi & Pre-query CMKB Paralel di RAM** (`pre_encode_parallel`, 4 thread): `22.675` baris kurikulum dikodekan sekali dalam **`2.44 detik`** (sebelumnya diulang setiap langkah training).
3. **Zero-Clone Gradient Norm & Adam Step**: Menghapus `.clone()` penuh atas struct `LmModel` (`2.6 MB`–`8.1 MB`) di setiap langkah training.
4. **Reuse Scratch Buffer di Hot Loop**: Menghapus ribuan alokasi heap `vec![0.0; v/d/f]` per urutan di dalam `lm_step_seq_weighted`.
5. **Data-Parallel 4 Thread (`std::thread::scope`)**: `bs=8` dibagi ke 4 thread pekerja dengan buffer `g_locals` terpisah dan akumulasi deterministik.

### Hasil Pengukuran Kecepatan Nyata (`VERIFIED`)

| Konfigurasi | Parameter | Thread / BS | Training `tok/s` | Decode `tok/s` | Speedup Training |
|---|---:|---|---:|---:|---:|
| Baseline V4 Lama (scalar, 1 thread, clone, re-tokenize) | 652.121 | 1t / bs=2 | ~590,6 | ~1.099,9 | 1,00× |
| **V4.1 Optimized (AVX2+FMA, zero-clone, pre-enc, 4t)** | **652.121** | **4t / bs=8** | **3.749,7–4.081,4** | **2.956,7** (eval buku+grounded) | **6,91×** (peak) |
| **V4.1 Scaled Mobile (AVX2+FMA, 4t)** | **2.016.689** | **4t / bs=8** | **1.245,8–1.299,6** | **1.024,4–2.068,7** | **3,1× param ≈ 3,1× compute** |

---

## 3. Audit Distribusi Dataset & Interface CMKB (`VERIFIED`)

Dua bug struktural penting ditemukan lewat inspeksi statistik data + uji obrolan tiap 300 langkah:

1. **Ketidakcocokan Distribusi `<mem> </mem>` (Empty-Mem Collapse)**
   - Audit menemukan **`empty_mem_ans = 0`** di `v4_train_hybrid.txt` maupun `rq_train_v5.txt`. Artinya seluruh jawaban normal punya `<mem> terisi </mem>`, sedangkan `<mem> </mem>` **hanya** muncul pada `<idk>` dan `<think>` matematika.
   - Padahal saat inferensi (`generate_v4`), pertanyaan umum tanpa hit CMKB selalu dikirim sebagai `<mem> </mem> <usr> ... <bot>`. Akibatnya model secara Bayes-optimal memprediksi `<idk>` atau `<think>` untuk hampir semua sapaan!
   - **Perbaikan (`scripts/build_v4_curriculum.py`)**: Menerapkan *mem-dropout* terukur pada Q&A *self-contained* sehingga V4.1.1 memiliki **`5.111` jawaban normal dengan `<mem> </mem>`**, sambil menghapus **`269` baris boilerplate AI**, **`297` baris kebocoran evaluasi**, dan **`11.648` duplikat** (`post_verify_leak_hits = 0`).

2. **Verbalisasi Trace CMKB (`verbalize_cmkb_trace`)**
   - Sebelumnya `generate_v4` menyuntikkan format mentah `penguin:is_a:burung | !penguin:bisa:terbang [conf=0.41]` ke `<mem>`, sehingga copy-pointer head menyalin bracket `[1` langsung ke jawaban.
   - **Perbaikan**: Mengonversi struct/trace menjadi kalimat triple bersih (`penguin adalah burung. penguin tidak bisa terbang.`) hanya untuk input `<mem>`, sementara `mkbTrace` mentah tetap utuh untuk audit telemetri.

---

## 4. Keterbatasan Teknis Tersisa (`IMPLEMENTED` / `OPEN`)

- **Dominasi Copy-Pointer Gate (`cp = 0.42–0.74`)**: Pada 652K–2M param, copy-pointer gate masih sering menyalin fragmen kata/subword dari prompt saat menjawab pertanyaan terbuka.
- **Akurasi Aritmetika & Multi-Hop Neural**: Trace `<think>` sudah terbentuk konsisten (`satuan ... puluhan ...`), namun pada anggaran `< 3M` token digit perhitungan masih meleset (`14+27 -> 44`).
- **Jarak dari Skala LLM Frontier**: Kapasitas `652K`–`2.02M` parameter (`0.36–1.11 MiB` Q4) sangat ringan untuk ponsel, tetapi belum cukup untuk percakapan bahasa alami yang luwes seperti GPT multi-miliar parameter.
