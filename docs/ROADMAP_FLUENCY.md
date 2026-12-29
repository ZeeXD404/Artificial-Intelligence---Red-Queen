# ROADMAP_FLUENCY — Jalur Nyata Menuju AI Lokal yang Luwes Berbicara

> Dokumen ini menjelaskan secara **jujur dan kuantitatif** posisi model saat ini dibandingkan target percakapan luwes setara manusia, tanpa melebih-lebihkan hasil sandbox CPU.

---

## 1. Posisi Saat Ini (Checkpoint Lokal `data/checkpoints/hybrid_mkb_lm.bin`)

| Metrik | Nilai Aktual Terukur |
| :--- | :--- |
| Arsitektur | Hybrid 2-Layer (Gated DeltaNet + Causal Softmax Attention) + MKB 64-bit STE + Weight-Tied Embeddings |
| Parameter | `101,139` (`404.9 KB` FP32 · est. `49.4 KB` INT4) |
| Kosakata | `1,108` token kata & tanda baca (hasil belajar dari korpus) |
| Korpus latih | `148` dialog latih / `16` dialog validasi (`data/corpus_id.txt`) |
| Kecepatan decode CPU | **`210 – 664 tokens/sec`** (latensi `35 – 85 ms` per balasan) |
| Train Loss / Val Loss | `0.5311` / `7.7530` (**`val PPL = 2,328.63`** — *overfitting* klasik data kecil!) |
| Uji *in-domain* & multi-turn | Menjawab koheren dan menjaga konteks antar giliran (*kucing → harimau*, *transformer/deltanet → hybrid*), berhenti otomatis di `<eos>` / `<usr>` |
| Uji *out-of-domain* (`makan pisang goreng`) | `3` token `<unk>` → output tidak bermakna (membuktikan **tidak ada template / API luar**) |

---

## 2. Mengapa Model 101K Param Belum Bisa Luwes di Topik Terbuka?

Batasnya bukan pada kerumitan kode, melainkan **teori informasi & hukum skala**:
- Bahasa Indonesia terbuka membutuhkan minimal **32K–64K subword BPE** (bukan 1,108 kata utuh) agar tidak pernah menemui `<unk>`.
- Kefasihan percakapan alami menuntut **puluhan hingga ratusan miliar token** dialog + teks ensiklopedis agar distribusi probabilitas generalisasi (*val PPL* turun dari `2,300` → `< 15`).
- Pelatihan skala itu tidak mungkin selesai di 4 vCPU CPU-only (4 GiB RAM).

---

## 3. Tangga Penskalaan Konkret (Arsitektur Tetap Sama)

| Tahap | Skala Model | Data | Hardware Latih | Target `val PPL` | Target Ukuran INT4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tahap 3 (Selesai)** | `101K` (2L, d=48) | `164` dialog lokal | 4 vCPU Rust | `~2,328` (domain sempit) | `~50 KB` |
| **Tahap 4 — BPE + Skala Mini** | `5M – 25M` (6–8L, d=256–384, Gated DeltaNet 3:1 + Sparse GQA + MKB) | `50M – 500M` token (Wikipedia ID, OSCAR bersih, dialog terbuka) | 1× GPU (L4/T4/A10G via PyTorch/Candle) | `25 – 60` | `3 – 15 MB` |
| **Tahap 5 — Kefasihan Lokal** | `100M – 500M` (12–24L, QAT INT4 / BitNet b1.58, MKB eksternal *episodic index*) | `5B – 50B` token + SFT multi-turn & DPO | Multi-GPU (cloud / workstation) | **`8 – 18`** | `50 – 250 MB` |
| **Tahap 6 — Deploy Mobile/Laptop** | Export bobot terkuantisasi ke engine **Rust/C++ (`NEON`/`AVX2`)** | — | Hape ARM / Laptop x86 | — | Target `> 25 tok/s` batch-1 |

---

## 4. Langkah Berikutnya yang Langsung Bisa Dikerjakan di Repo Ini
1. **Ganti tokenizer kata → Byte-Level BPE** agar `<unk>` turun ke **`0`** di semua kalimat bahasa Indonesia.
2. **Perbesar & diversifikasi `data/corpus_id.txt`** atau siapkan script ekspor **PyTorch/GPU training script** yang memiliki persamaan eksak identik dengan `core/src/bin/mkb_lm.rs` (siap di-push ke GitHub dan dilatih di GPU).
3. **Tambahkan Quantization-Aware Training (INT4/ternary)** serta *exporter* bobot `MKB1` terkuantisasi untuk mengukur akurasi vs ukuran file nyata.
