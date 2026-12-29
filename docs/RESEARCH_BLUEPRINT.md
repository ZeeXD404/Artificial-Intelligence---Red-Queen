# RESEARCH_BLUEPRINT — Hybrid Transformer / Non-Transformer + MKB (v0.1)

> **Status:** Fase 0 — Fondasi & Spesifikasi Formal (belum ada implementasi neural/MKB yang diklaim selesai).  
> **Prinsip Riset:** Tidak ada mock, tidak ada template statis, tidak ada heuristik kaku sebagai pengganti pembelajaran. Setiap klaim harus dibuktikan lewat matematika, unit test (*numerical gradient check*), dan *ablation benchmark* yang adil & dapat direproduksi.

---

## 1. Tujuan Utama Riset

Membangun dan menguji secara ilmiah arsitektur AI lokal yang:
1. **Super ringan di CPU** (target lintas perangkat: laptop x86_64 AVX2/AVX-512 & mobile ARM NEON).
2. **Menggabungkan arsitektur Hybrid**: mayoritas layer **Non-Transformer** (kompleksitas $O(1)$ memori/token saat decode) + segelintir layer **Sparse Attention** (untuk *exact associative recall*).
3. **Menggunakan MKB (Memori Kode Biner)** sebagai representasi memori terstruktur makro→mikro dan aljabar lintas konsep berbasis operasi bitwise murah (`XOR`, `AND`, `SHIFT`, `POPCOUNT`).
4. **Belajar end-to-end tanpa template**: encoder, penalaran/hipotesis laten, dan decoder kata seluruhnya dijalankan oleh jaringan neural yang dilatih dengan gradien (*differentiable*).

### Batasan Realistis (Wajib Diingat)
- **Mungkin:** membuktikan secara jujur *parameter-for-parameter* dan *byte-for-byte* apakah Hybrid + MKB mengalahkan baseline Transformer murni maupun Non-Transformer murni pada skala riset kecil–menengah.
- **Tidak mungkin tanpa cluster GPU & data masif:** menyamai pengetahuan umum model frontier ratusan miliar parameter dari nol di mesin lokal/sandbox.

---

## 2. Arsitektur Konseptual & Formulasi Matematika

### 2.1 Pemisahan Layer Ortografis vs Semantik (Aturan Kritis MKB)
- **Layer Leksikal / Ortografis (Ejaan):** token/byte dipetakan menggunakan encoding *prefix-free* (mis. byte-level / Huffman / subword) agar deterministik dan bebas ambiguitas *decoding*.
- **Layer Semantik MKB (Makna / Hakikat):** **TIDAK** diturunkan dari penggabungan bit huruf mentah (karena `KUCING` dan `KACANG` dekat secara ejaan namun jauh secara hakikat; `KUCING` dan `CAT` jauh secara ejaan namun sama secara hakikat).

### 2.2 Struktur MKB — Dual Design (Kandidat untuk Diuji Ablasi)
Dua mekanisme yang saling melengkapi (bukan saling meniadakan):

1. **Hierarchical Factorized Binary Code (Makro → Mikro)**
   - Kode biner dipecah menjadi beberapa *subspace* ortogonal agar mendukung **polihierarki** (bukan pohon tunggal yang kaku):
     $$b = [b_{\text{taksonomi}} \;\|\; b_{\text{fisik}} \;\|\; b_{\text{fungsi}} \;\|\; b_{\text{kausal}} \;\|\; b_{\text{konteks}}]$$
   - Level makro diwariskan lewat *prefix* bersama; detail mikro disimpan sebagai **residual/delta** agar memanfaatkan redundansi pengetahuan dunia nyata.
   - Pencarian & filtering dijalankan dengan **Hamming distance**:
     $$d_H(x, y) = \mathrm{POPCOUNT}(x \oplus y)$$

2. **Hyperdimensional Computing / Vector Symbolic Architecture (VSA — Binary Spatter Codes)**
   - Untuk penggabungan bebas lintas konsep dalam dimensi tetap $D$ (kandidat uji: $D \in \{512, 1024, 2048, 4096\}$ bit):
     - **Binding (mengikat relasi/peran):** $r = a \oplus b$, dengan invers eksak $r \oplus b = a$.
     - **Bundling (superposisi fakta):** $s = \mathrm{sign}\left(\sum_{i=1}^{k} v_i\right)$ (majority vote bitwise).
     - **Permutation (urutan/hierarki):** $\rho^m(v)$ (circular bit-shift).
   - **Batas kapasitas noise (*cross-talk floor*):** jumlah item $k$ yang masih dapat di-*unbind* andal dibatasi kira-kira oleh $k \lesssim \frac{D}{2 \ln N}$ (harus diukur empiris di benchmark MKB, bukan ditebak).

### 2.3 Otak Neural Hybrid (End-to-End Differentiable)
1. **Input Embedding:** token/byte $\rightarrow x_t \in \mathbb{R}^{d}$.
2. **Backbone Hybrid (rasio awal untuk diuji: mis. 3:1 atau 4:1):**
   - **Blok Non-Transformer (kandidat utama: Gated DeltaNet / Linear Attention dengan *delta rule*):**
     $$S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad y_t = S_t q_t$$
     Memori konstan $O(d_k d_v)$ dan komputasi $O(1)$ per token saat *decode*.
   - **Blok Sparse / Sliding-Window Grouped-Query Attention (GQA):**
     Menambal kelemahan *associative recall* eksak (*needle-in-a-haystack*, *copying*) pada state rekuren.
   - **Normalisasi & Aktivasi:** RMSNorm, QK-Norm (menjaga stabilitas training hybrid), SwiGLU / gated FFN.
3. **Jembatan Neural ↔ MKB (Differentiable Binary Projection):**
   - Representasi kontinu $z_t \in \mathbb{R}^{d}$ diproyeksikan ke kode biner MKB $b_t \in \{-1, +1\}^D$ menggunakan *Straight-Through Estimator (STE)* atau *Finite Scalar Quantization (FSQ) / Gumbel-Sigmoid* saat training, dan bit-packing `u64` saat inference.
4. **Penalaran Laten & Pembentukan Hipotesis:**
   - **Looped / Recurrent Depth:** bobot blok yang sama dapat diiterasi $R$ kali (*weight-tying*) untuk menaikkan kedalaman komputasi tanpa membengkakkan ukuran file di RAM.
   - **Energy / Prediction-Error Scoring:** kandidat hipotesis state/kode MKB dievaluasi terhadap konsistensi memori MKB (Hamming coherence & prediksi langkah berikut) sebelum state dikomit.
   - **Attention-over-MKB:** hasil *retrieval* / *unbinding* MKB diproyeksikan kembali ke ruang kontinu sebagai *key/value* dinamis untuk layer Attention.
5. **Decoder Bahasa (Tanpa Template):**
   - $h_t = \mathrm{Fuse}(z_t, W_{\text{dec}} b_t) \implies \mathrm{logits}_t = W_{\text{vocab}} h_t \implies p(w_t \mid w_{<t}) = \mathrm{softmax}(\mathrm{logits}_t)$.
   - Semua tata bahasa, pemilihan kata, dan penjelasan dipelajari lewat *cross-entropy loss* dari data.

### 2.4 Prinsip Efisiensi CPU & Hukum Fisika
- **Memory-Bandwidth Bound:** kecepatan decode batch-1 di CPU dibatasi oleh kecepatan baca bobot dari DRAM/LPDDR5, bukan hanya FLOPs.
- **Target Presisi Masa Depan:** *Quantization-Aware Training (QAT)* untuk INT4 group-wise / ternary $\{-1, 0, +1\}$ (BitNet-style) agar operasi perkalian bobot tergantikan oleh `ADD/SUB` dan bandwidth turun drastis.

---

## 3. Spesifikasi Lingkungan & Toolchain Terverifikasi (2026-12-29)

| Komponen | Status | Lokasi / Versi |
| :--- | :--- | :--- |
| OS / Kernel | OK | Linux `4.19.0-gvisor` `x86_64` |
| CPU | OK | 4 vCPU, flags penting: **`popcnt`, `fma`, `avx`, `avx2`, `bmi1`, `bmi2`, `avx512f`, `avx512dq`, `avx512cd`, `avx512bw`, `avx512vl`, `avx512_vnni`, `f16c`** |
| RAM / Disk | OK | 4.0 GiB total (~3.5 GiB available), 378 GiB disk free |
| Node.js / npm | OK | `v22.24.0` / `10.9.9` (`/usr/local/bin/node`) |
| TypeScript | OK | `tsx v4.23.15` global; local `tsc` **`7.1.2`** (`./node_modules/.bin/tsc`) |
| C / C++ | OK | `gcc` & `g++` **`12.2.0`** (Debian), `make` `4.3` |
| Rust / Cargo | OK (baru dipasang via `rustup`) | `rustc` & `cargo` **`1.101.0`** (`$HOME/.cargo/bin`, belum di `PATH` default — pakai `. "$HOME/.cargo/env"` atau full path) |
| Python | Parsial | `python3` **`3.11.2`** (`math`, `struct`, `ctypes` ada; `pip3`, `numpy`, `scipy`, `torch` **belum ada**) |
| Tidak tersedia | — | `clang`/`clang++`, `cmake`, `wasm-pack` |

---

## 4. Tata Letak Repository yang Direncanakan

```text
/                         # Sama dengan /app/applet di shell Linux
├── docs/
│   ├── RESEARCH_BLUEPRINT.md   # Dokumen jangkar utama (file ini)
│   ├── BENCHMARK_PROTOCOL.md   # Aturan uji ilmiah & metrik
│   └── PROGRESS_LOG.md         # Log eksperimen & keputusan kronologis
├── core/                       # (Rencana) Engine Rust/C++ untuk MKB SIMD & inference CPU
├── src/
│   ├── core/                   # (Rencana) Implementasi TS/WASM bridge & prototipe riset
│   ├── bench/                  # (Rencana) Runner benchmark & ablation
│   ├── tests/                  # (Rencana) Unit test matematis & gradient check
│   └── App.tsx                 # (Rencana) UI Research Lab interaktif
├── server.ts                   # (Rencana) API lokal untuk menjalankan eksperimen/native binary
└── package.json
```

---

## 5. Architecture Decision Records (ADR)

- **ADR-001 (2026-12-29):** Memisahkan kode ejaan (leksikal) dari kode semantik MKB agar jarak Hamming mencerminkan kemiripan makna, bukan kemiripan huruf.
- **ADR-002 (2026-12-29):** Mengadopsi Rust (`1.101.0`) / C++ (`12.2.0`) untuk core bitwise SIMD (`POPCOUNT`, `AVX2`/`AVX-512`) dan engine CPU berkinerja tinggi; TypeScript/React/Node.js sebagai lapisan orkestrasi lab & visualisasi web.
- **ADR-003 (2026-12-29):** Semua klaim performa dan kecerdasan wajib melalui *fair ablation* (baseline Transformer murni vs Non-Transformer murni vs Hybrid + MKB) dengan *fixed seed* dan tanpa data dummy.
- **ADR-004 (2026-12-29):** Dokumen di `/docs/` adalah **Single Source of Truth** untuk menjaga konteks riset tetap utuh lintas percakapan panjang.

---

## 6. Pertanyaan Riset Terbuka (Wajib Diuji)
1. Untuk struktur MKB, berapa dimensi bit $D$ optimal agar *cross-talk error* < 1% pada ukuran kamus $N$ konsep, dengan rasio kompresi tetap jauh mengalahkan embedding `f32`/`f16`?
2. Apakah **MKB Dual (Hierarchical Subspace + VSA Binding)** mengalahkan VSA murni maupun kode hierarkis murni pada tugas relasi lintas domain (*multi-hop composition*)?
3. Pada anggaran parameter dan *byte-read* yang sama, apakah **Gated DeltaNet + Sparse GQA + MKB** benar-benar mengalahkan Transformer murni & DeltaNet murni pada MQAR dan *state tracking*?
4. Seberapa jauh *Quantization-Aware Training* (INT4 / ternary) menurunkan akurasi *unbinding* MKB dan *associative recall* di CPU nyata?
