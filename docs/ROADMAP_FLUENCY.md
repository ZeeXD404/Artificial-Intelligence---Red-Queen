# ROADMAP_FLUENCY — Jalur Nyata Menuju AI Lokal yang Luwes Berbicara

> Dokumen ini menjelaskan secara **jujur dan kuantitatif** posisi model saat ini dibandingkan target percakapan luwes setara manusia, tanpa melebih-lebihkan hasil sandbox CPU.

---

## 1. Posisi Saat Ini (Perbandingan Nyata Red Queen v1 Clean vs v2 vs **Red Queen v3**)

| Metrik | Red Queen v1 Clean (`red_queen_clean.bin`) | Red Queen v2 (`red_queen_v2.bin`) | **Red Queen v3 (`red_queen_v3.bin`)** |
| :--- | :--- | :--- | :--- |
| Arsitektur | 3L (`d=128`, 4H): Householder DeltaNet + Conv K=4 + MKB 64b | 3:1 (`d=128`, 4H): Householder DeltaNet + RoPE Win (`W=160`) + Copy-Pointer + MKB 64b | **4L 3:1 (`d=160`, 4H): Householder DeltaNet + RoPE Win (`W=256`) + Copy-Pointer + AdamW `.opt`** |
| Parameter / Ukuran | `593,095` (`2.3 MiB` FP32 · `291 KiB` Q4) | `626,770` (`2.4 MiB` FP32 · `308 KiB` Q4) | **`1,348,890` (`5.1 MiB` FP32 · `~660 KiB` Q4)** |
| Memori State Decode | `54.0 KiB` FLAT `O(1)` | `215.6 KiB` FLAT `O(1)` | **`433.6 KiB` FLAT `O(1)` di panjang konteks berapa pun (`T∞`)** |
| Kosakata & `<unk>` | `640` Byte-BPE + Atomic Digits (`0 <unk>`) | `832` Space+Digit Invariant Byte-BPE (`0 <unk>`) | **`1,024` Byte-BPE + Atomic Digits (`0 <unk>`)** |
| Memori Eksternal MKB | `4,632` fakta × `1024-bit` (`579 KiB`) | `17,512` fakta × `1024-bit` (`2.14 MiB`) | **`32,396` fakta × `1024-bit` (`3.95 MiB`, `trap_fpr=0.0%`)** |
| Langkah & Token Latih | `1,330` step (`553K` tok) | `2,371` step (`1.32M` tok) | **`4,020` step (`4.41M` tok) · Zero-Leakage** |
| Validation Loss / PPL | `2.768` / `15.92` | `1.969` / `7.17` | **`2.244` / `9.43`** (korpus v4 lebih luas & disjoint) |
| Neural Copy (`eval-rq`) | F1 `0.304` · Exact `0.0%` | F1 `0.708` · Exact `46.7%` | **F1 `0.801` · Exact `58.3%`** (`42,78°C` verbatim, `pCopy=0.871`) |
| Anti-Halusinasi (`eval-rq`) | `emptyAbs=100%`, `unansAbs=100%`, `mkbFP=0%`, `wrongAbs=60%` | `emptyAbs=100%`, `unansAbs=100%`, `mkbFP=0%`, `wrongAbs=60%`, `halluc=14.3%` | **`emptyAbs=93.3%`, `unansAbs=100%`, `mkbFP=0%`, `wrongAbs=73.3%`, `halluc=11.9%`** |
| Penalaran CoT (Zero-Leak) | `10.0%` (`cmp 33.3%`, sisanya `0%`) | **`50.0%`** (`trans 100%`, `sub 60%`, `cmp 58%`, `add 22%`, `mul 14%`) | `37.5%` (**`add 77.8%`**, `cmp 33.3%`, `trans 28.6%`, `sub 20.0%`, `mul 14.3%`) |

*(Baseline awal v2 Byte-BPE `363,621` params, `val=3.322 / PPL 27.7` disimpan di `PROGRESS_LOG.md`.)*

---

## 2. Mengapa Model 1.35M Param Tetap Belum Setara Model Besar 70B+ di Obrolan Terbuka?

Batasnya bukan kode atau template — melainkan **hukum skala Chinchilla & teori informasi**:
- Lompatan Red Queen v3 membuktikan bahwa **arsitektur non-Transformer `O(1)`-state + MKB 1024-bit sangat efisien**: `32,396` fakta hanya memakan **`3.95 MiB`** vektor biner (ekstrapolasi linear 1 juta fakta vektor biner saja ≈ `122.1 MiB`), copy F1 mencapai **`80.1%`**, `exact` **`58.3%`**, `wrongMemAbstain` **`73.3%`**, `overallHallucRate` turun ke **`11.9%`**, dan `add` 2-digit melonjak ke **`77.8%`**.
- Namun secara jujur pada `1,348,890` parameter dan `4.41M` token di 4 vCPU, **penalaran CoT total turun dari `50.0%` (v2) ke `37.5%` (v3)** (`sub 20%`, `mul 14.3%`, `cmp 33.3%`, `trans 28.6%`), dan obrolan bebas terbuka tanpa hit MKB masih terbatas. Keluwesan percakapan penuh setara model besar menuntut **`50M – 500M+` parameter** dan **`5B – 50B+` token** di GPU (~1,000×–10,000× lebih besar dari daya hitung CPU lokal).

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
