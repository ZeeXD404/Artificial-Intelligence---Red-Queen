# BENCHMARK_PROTOCOL — Standar Pengujian Ilmiah (v0.1)

> **Aturan Keras:** Jangan pernah melaporkan angka hasil tebakan atau data sintetis palsu. Setiap hasil benchmark yang masuk ke `PROGRESS_LOG.md` wajib berasal dari eksekusi nyata dan menyertakan *seed*, jumlah parameter/byte, konfigurasi, serta versi kode.

---

## 1. Validasi Kebenaran Matematis (Wajib Sebelum Training)

1. **Deterministic Seed Check:** dua run dengan *seed* sama menghasilkan loss dan bobot identik (selisih bit-exact atau `< 1e-6`).
2. **Numerical Gradient Check (Finite Differences):**
   $$\frac{\left|\,\nabla_{\theta}^{\text{analytic}} \mathcal{L} - \frac{\mathcal{L}(\theta + \epsilon) - \mathcal{L}(\theta - \epsilon)}{2\epsilon}\,\right|}{\max\left(1, |\nabla^{\text{analytic}}|, |\nabla^{\text{numeric}}|\right)} < 10^{-4}$$
   Diwajibkan untuk: RMSNorm, Linear, Gated DeltaNet recurrence, Softmax Attention, dan jembatan *differentiable* ke MKB (untuk STE, uji *straight-through contract* dan stabilitas norma gradien).
3. **Bitwise Algebra Exactness (MKB):**
   - Involusi `XOR`: `(a ^ b) ^ b === a` (100% lulus).
   - Simetri & segitiga Hamming: $d_H(a,b) = d_H(b,a)$ dan $d_H(a,c) \le d_H(a,b) + d_H(b,c)$.
   - Kepatuhan *prefix-free* pada encoder leksikal: `decode(encode(s)) === s` untuk semua input UTF-8/ASCII.

---

## 2. Suite Uji Khusus MKB (Teori Informasi & Kapasitas)

| Tes | Tujuan | Metrik |
| :--- | :--- | :--- |
| **MKB-1: Compression vs Entropy** | Mengukur ukuran byte MKB vs raw / UTF-8 / `f32` embedding / `f16` embedding | Bytes/konsep, rasio kompresi, selisih terhadap entropi empiris |
| **MKB-2: Cross-Talk Capacity** | Menggabungkan $k$ pasangan `role ⊕ filler` dalam satu vektor $D$ bit lalu meng-*unbind* | Akurasi retrieval Top-1 vs $k$ untuk $D \in \{512, 1024, 2048, 4096, 8192\}$ |
| **MKB-3: Hierarchical Filtering** | Pencarian makro → mikro pada taksonomi + sifat lintas domain | Recall@1/5, jumlah operasi bitwise per query |
| **MKB-4: SIMD Throughput** | Kecepatan `XOR` + `POPCOUNT` batch di CPU lokal | GB/s, nanoseconds per query (scalar vs AVX2 vs AVX-512) |

---

## 3. Suite Ablation Otak Neural (3-Way Fair Comparison)

Setiap eksperimen membandingkan minimal **3 arsitektur** dengan **anggaran parameter, data, token budget, optimizer, dan *seed* yang setara**:
- **Model A (Baseline):** Standard Transformer (Softmax GQA + RoPE + SwiGLU + RMSNorm).
- **Model B (Non-Transformer):** Gated DeltaNet / Linear Recurrence murni (tanpa Softmax Attention).
- **Model C (Hybrid + MKB):** Gated DeltaNet + Sparse Attention + MKB memory/binding (dengan dan tanpa *looped depth*).

### Tugas Uji (Jangan Cuma Perplexity!)
1. **MQAR (Multi-Query Associative Recall):** menguji memori asosiatif multi-pasangan pada konteks makin panjang ($L = 64 \to 1024+$).
2. **State Tracking & Algoritmik:** paritas, aritmetika modular, *bracket matching*, dan *copying* — wajib diuji **length generalization** (dilatih di panjang pendek, diuji di panjang lebih besar).
3. **Multi-Hop Relational Composition:** pertanyaan relasi lintas fakta (mis. `A -> rel1 -> B -> rel2 -> C`) untuk membuktikan apakah MKB benar-benar membantu penalaran komposisional.
4. **Next-Token Prediction (Language Modeling kecil):** membuktikan decoder tetap belajar menghasilkan urutan token nyata tanpa template.

---

## 4. Metrik Sistem CPU Nyata

- **Peak RSS (RAM)** saat prefill & decode.
- **Bytes-read per generated token** (teoretis & diukur).
- **TTFT** (*Time To First Token*) dan **Decode Throughput** (`tokens/sec` pada batch size 1).
- **Akurasi vs Ukuran Model (Pareto Frontier):** plot akurasi tugas terhadap ukuran file bobot (MB) & latensi (ms/token).
