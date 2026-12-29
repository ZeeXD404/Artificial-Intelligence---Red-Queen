# ROADMAP_FLUENCY — Jalur Nyata Menuju AI Lokal yang Luwes Berbicara

> Dokumen ini menjelaskan secara **jujur dan kuantitatif** posisi model saat ini dibandingkan target percakapan luwes setara manusia, tanpa melebih-lebihkan hasil sandbox CPU.

---

## 1. Posisi Saat Ini (Perbandingan Nyata v1 Word vs v2 Byte-BPE vs Red Queen `O(1)`)

| Metrik | v1 Word (`hybrid_mkb_lm.bin`) | v2 Byte-BPE (`hybrid_mkb_bpe.bin`) | **Red Queen Clean (`red_queen_clean.bin`)** |
| :--- | :--- | :--- | :--- |
| Arsitektur | 2L (`d=48`): DeltaNet + Causal Attn + MKB 64b | 3L (`d=96`, 4H): DeltaNet + RoPE Attn + DeltaNet + MKB 64b | **3L (`d=128`, 4H): Householder DeltaNet (`β∈(0,2)`) + Conv K=4 + MKB 64b · ZERO Softmax Attn** |
| Parameter / Ukuran | `101,139` (`405 KiB` FP32 · `49 KiB` Q4) | `363,621` (`1.46 MiB` FP32 · `184 KiB` Q4) | **`593,095` (`2.3 MiB` FP32 · `291 KiB` Q4)** |
| Memori State Decode | `O(T)` KV cache | `O(T)` KV cache | **`54.0 KiB` FLAT `O(1)` di panjang konteks berapa pun (`T∞`)** |
| Kosakata & `<unk>` | `1,108` kata (banyak `<unk>`) | `768` Byte-BPE (`0 <unk>`) | **`640` Byte-BPE + Atomic Digits (`0 <unk>`)** |
| Memori Eksternal MKB | — | — | **`4,632` fakta × `1024-bit` (`579 KiB`, `trap_fpr=0.0%`)** |
| Langkah & Token Latih | `45` epoch (~`148` dialog) | `3,500` step (`1.79M` tok) | **`1,330` step (`553K` tok) · Zero-Leakage (`rq_train_v2.txt`)** |
| Validation Loss / PPL | `7.753` / `2,328.6` (overfit) | `3.322` / `27.7` (`1.981 BPB`) | **`2.768` / `15.92`** (disjoint) |
| Parity OOD (`L=32`) | — | — | **`1.000`** vs Transformer `0.508` (`red_queen_bench_r4.json`) |
| Anti-Halusinasi (`eval-rq`) | — | — | **`emptyAbs=100%`, `unansAbs=100%`, `mkbTrapFP=0%`, `wrongAbs=60%`, `halluc=14.3%`** |
| Batas jujur | Gagal di kata baru | Belum fasih faktual | **Neural copy F1 `0.304`, CoT zero-leak `10%` (`compare 33.3%`, `add/sub/mul/trans 0%`)** — perlu skala GPU untuk penalaran simbolik/bahasa terbuka |

---

## 2. Mengapa Model 364K–593K Param Belum Bisa Luwes Berdialog Faktual & Berhitung?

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
