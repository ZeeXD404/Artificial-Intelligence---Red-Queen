# ROADMAP_FLUENCY — Jalur Nyata Menuju AI Lokal yang Luwes Berbicara

> Dokumen ini menjelaskan secara **jujur dan kuantitatif** posisi model saat ini dibandingkan target percakapan luwes setara manusia, tanpa melebih-lebihkan hasil sandbox CPU.

---

## 1. Posisi Saat Ini (Perbandingan Nyata v1 Word vs v2 Byte-BPE)

| Metrik | v1 Word (`hybrid_mkb_lm.bin`) | v2 Byte-BPE (`hybrid_mkb_bpe.bin`) |
| :--- | :--- | :--- |
| Arsitektur | 2L (`d=48`): DeltaNet + Causal Attn + MKB 64-bit | 3L (`d=96`, 4H): DeltaNet + RoPE Attn + DeltaNet + SwiGLU + MKB 64-bit |
| Parameter / Ukuran | `101,139` (`405 KB` FP32 · `49 KB` Q4) | `363,621` (`1.46 MB` FP32 · `184 KB` Q4) |
| Kosakata & `<unk>` | `1,108` kata (banyak `<unk>` di kata asing) | `768` Byte-Level BPE (**`0 <unk>`**, lossless UTF-8) |
| Korpus latih | `164` dialog lokal | **`10.71 MB`** (`47,850` baris / `4.43M` tok: ID formal, gaul/slang, EN) |
| Langkah & Token Latih | `45` epoch (~`148` dialog) | **`3,500` step (`1.79M` token)** @ `~3,825 train tok/s` (4 vCPU Rust) |
| Validation Loss / PPL | `7.753` / **`2,328.6`** (overfit) | **`3.322` / `27.7` (`1.981 BPB`)** (48-win disjoint) |
| Rincian Domain (48-win) | — | ID Formal `3.272 (26.4)` · ID Slang `3.795 (44.5)` · EN `3.314 (27.5)` |
| Kecepatan decode CPU | `210 – 664 tok/s` | **`82 – 206 tok/s`** |
| Kemampuan nyata | Hafal domain sempit | Memisahkan ID vs EN, bebas `<unk>`, mulai menangkap pola kalimat & kamus gaul |
| Batas jujur | Gagal total di kata baru | **Belum fasih faktual** (*"apa itu AI?" → "Saya adalah puisi."*) |

---

## 2. Mengapa Model 364K Param Belum Bisa Luwes Berdialog Faktual?

Batasnya bukan kode atau template — melainkan **hukum skala Chinchilla & teori informasi**:
- Pada `363,621` parameter dan `1.79M` token (`0.4` epoch), kapasitas representasi terlalu kecil untuk menyimpan fakta dunia sekaligus penalaran bahasa Indonesia formal + gaul + Inggris.
- Pelatihan menuju kefasihan manusia menuntut **`50M – 500M+` parameter** dan **`5B – 50B+` token** di GPU — ~1,000×–10,000× lebih besar dari daya hitung 4 vCPU container (`3.8K train tok/s`).

---

## 3. Tangga Penskalaan Konkret (Arsitektur Tetap Sama)

| Tahap | Skala Model | Data | Hardware Latih | Target `val PPL` | Target Ukuran INT4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tahap 3 (Selesai)** | `101K` (2L, d=48, Word) | `164` dialog lokal | 4 vCPU Rust | `2,328.6` | `49 KB` |
| **Tahap 4a (Selesai)** | **`364K` (3L, d=96, Byte-BPE)** | **`10.71 MB` ID+Slang+EN** | **4 vCPU Rust** | **`27.7` (`1.98 BPB`)** | **`184 KB`** |
| **Tahap 4b — Skala Mini GPU** | `5M – 25M` (6–8L, d=256–384, Gated DeltaNet 3:1 + RoPE GQA + MKB) | `50M – 500M` token (Wikipedia ID, OSCAR bersih, dialog terbuka) | 1× GPU (L4/T4/A10G via PyTorch/Candle) | `18 – 35` | `3 – 15 MB` |
| **Tahap 5 — Kefasihan Lokal** | `100M – 500M` (12–24L, QAT INT4 / BitNet b1.58, MKB eksternal *episodic index*) | `5B – 50B` token + SFT multi-turn & DPO | Multi-GPU (cloud / workstation) | **`8 – 15`** | `50 – 250 MB` |
| **Tahap 6 — Deploy Mobile/Laptop** | Export bobot terkuantisasi ke engine **Rust/C++ (`NEON`/`AVX2`)** | — | Hape ARM / Laptop x86 | — | Target `> 25 tok/s` batch-1 |

---

## 4. Langkah Selanjutnya yang Paling Bernilai Tinggi
1. **Lanjutkan training `mkb_bpe_lm --resume` atau perluas ke GPU**: repo ini sudah punya `MKB2` binary checkpoint + `--resume` + split disjoint terstratifikasi.
2. **Buat trainer PyTorch/CUDA paritas eksak** dengan `mkb_bpe_lm.rs` (3:1 Gated DeltaNet + RoPE Causal Attn + SwiGLU + MKB 64–256 bit STE) agar bisa dilatih di GPU 100M–500M+ token lalu diekspor kembali ke `MKB2` INT4 untuk jalan cepat di CPU hape/laptop.
3. **Tambahkan Quantization-Aware Training (INT4/ternary)** serta *episodic MKB vector index* eksternal untuk memori jangka panjang bebas halusinasi.
