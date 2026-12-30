# RED QUEEN V4 — ARSITEKTUR SISTEM

Tanggal laporan: 2026-12-30
Status dokumen: Aktif (eksperimen nyata CPU, tanpa API model eksternal, tanpa template/heuristik jawaban)

## 1. Ringkasan Eksekutif & Status Klaim

Red Queen V4 dirancang ulang sebagai arsitektur kognitif hibrida **Neural Core Ringkas + Memori Kode Biner Kognitif (`CMKB v1`, 1024-bit)** dalam Rust murni tanpa ketergantungan pada Transformer raksasa.

| Komponen / Klaim | Status | Bukti Disk / Pengukuran |
| --- | --- | --- |
| Format biner `CMKB v1` 1024-bit (4 sub-ruang, XOR binding, bundling, FNV-64 checksum) | `VERIFIED` | `data/rq_v4_knowledge.cmkb` (`12.213.317 B`), `roundtrip_checksum_ok: true` |
| Akselerasi SIMD AVX2 POPCNT dengan verifikasi paritas skalar | `VERIFIED` | `9,63 ns` vs `485,96 ns` per 1024-bit (`50,47x`), `avx2_mismatches: 0` |
| Penalaran simbolik biner multi-hop, pengecualian, kausalitas, anti-spam | `VERIFIED` | `15/15` (`1,0000`) multi-hop, `100/100` spam ditolak, `11/11` holdout CMKB |
| Integrasi dua arah Neural ↔ CMKB (`W_b2n`, FiLM gate, `W_n2b` STE, `L_align`) | `IMPLEMENTED` | `core/src/bin/red_queen_v4.rs`, `grad_max_rel_err: 9,523e-6` (`467` uji gradien) |
| Model bahasa `RqV4Lm` (`652.121` param, `51,7%` lebih kecil dari v3) | `EXPERIMENTAL` | `data/checkpoints/red_queen_v4.bin` (`2.611.663 B`), `1.200` step (`223.858` tok), `PPL 50,70` |
| Dual-consolidation continual learning (`CMKB` + EWC-lite diagonal Fisher) | `VERIFIED` | Forgetting turun `0,5000 -> 0,2361` (`-52,8%`), plastisitas koreksi `1,0000` |
| Loop peningkatan otonom di sandbox dengan guard rollback | `VERIFIED` | Kandidat A (`0,7143`) dipromosikan; kandidat B (`0,4464`) di-rollback |
| Decode inkremental `O(1)` penuh pada `generate_v4` | `BLOCKED` | Saat ini masih menghitung ulang jendela sekuens (`24,69 tok/s` vs `372,4 tok/s` v3) |

## 2. Diagram Aliran Kognitif Dua Arah

```text
Prompt / Input Teks
   │
   ├─► Byte-BPE + Digit Split (vocab = 1024, seq = 160)
   │        │
   │        ▼
   │   [Layer 0] Gated DeltaNet (state matriks O(1))
   │   [Layer 1] Bounded RoPE Sliding-Window Attention (4 head)
   │   [Layer 2] Gated DeltaNet (state matriks O(1))
   │        │  ▲
   │        │  │  W_b2n + FiLM Gate (gamma, beta) dari konteks CMKB 1024-bit
   │        ▼  │
   │   W_n2b (STE binarization) ──► alignment loss (L_align)
   │        │
   │        ▼
   │   Copy-Pointer Gate (w_ck) + Output Projection (vocab 1024)
   │
   └─► CMKB v1 (1024-bit, 32.362 fakta + 37 edge ontologi + 30 prototipe)
            ├─ Aktivasi konsep (termasuk bigram seperti red_queen, lumba_lumba)
            ├─ Inferensi multi-hop (`is_a`, transitivitas, rantai kausal)
            ├─ Resolusi pengecualian (`!penguin:bisa:terbang`)
            └─ Estimasi kepercayaan Beta-Bernoulli berbasis sumber independen
```

## 3. Perbandingan Spesifikasi Inti Neural: V3 vs V4

| Metrik Arsitektur | Red Queen V3 (`red_queen_v3.bin`) | Red Queen V4 (`red_queen_v4.bin`) | Perubahan |
| --- | --- | --- | --- |
| Jumlah parameter | `1.348.890` | `652.121` | `-51,7%` |
| Ukuran file checkpoint | `5.398.964 B` (`5,15 MiB`) | `2.611.663 B` (`2,49 MiB`) | `-51,6%` |
| Dimensi model (`d_model`) | `160` | `128` | `-20,0%` |
| Jumlah layer | `4` | `3` (`DeltaNet`, `RoPE Win`, `DeltaNet`) | `-1` layer |
| Jumlah head | `4` | `4` | Tetap |
| Panjang jendela (`seq_len`) | `256` | `160` | `-37,5%` |
| Ukuran kosakata | `1.024` | `1.024` | Tetap |
| Dimensi vektor biner MKB | `1024-bit` (`128 B`) | `1024-bit` (`128 B`, 4 sub-ruang) | Terstruktur |
| Ukuran *decode state* tetap | `444.032 B` (`433,6 KiB`) | `218.432 B` (`213,3 KiB`) | `-50,8%` |
| File basis pengetahuan | `data/rq_mkb_v3.bin` (`11.977.652 B`) | `data/rq_v4_knowledge.cmkb` (`12.213.317 B`) | `+1,97%` |
| Langkah / token pelatihan | `5.800` step (`5,54M` tok) | `1.200` step (`223.858` tok) | `24,75x` lebih sedikit |

## 4. Pemisahan Tegas Komponen Memori

Sesuai prinsip efisiensi sumber daya, kami **tidak** mengklaim seluruh proses `O(1)`. Pembagian memori aktual yang terukur:

1. **Memori Parameter Neural** (`2.611.663 B` / `2,49 MiB` untuk `red_queen_v4.bin`): tetap untuk arsitektur `652K`.
2. **Memori Recurrent State** (`218.432 B` / `213,3 KiB`): konstan terhadap panjang percakapan pada konfigurasi tetap.
3. **Penyimpanan Pengetahuan Biner (`CMKB v1`)**:
   - Payload vektor biner murni: `4.157.824 B` (`3,97 MiB`, `128 B/fakta` untuk `32.362` fakta).
   - File `.cmkb` lengkap (vektor + teks UTF-8 + metadata sumber/provenans + graf ontologi + indeks IDF + checksum FNV-64): `12.213.317 B` (`11,65 MiB`).
   - Tumbuh linear `O(N)` terhadap jumlah fakta, bukan terhadap panjang konteks.
4. **Total Peak RSS Proses**:
   - Subproses eksperimen `ablation`: `4.956 KiB` (`4,84 MiB`).
   - Subproses `continual`: `5.564 KiB` (`5,43 MiB`).
   - Subproses `mkb-eval` (dengan `32.362` fakta aktif): `60.592 KiB` (`59,17 MiB`).
   - Subproses `eval-v4-lm` R3: `63.060 KiB` (`61,58 MiB`).
   - Subproses `train-v4-lm` R3: `81.864 KiB` (`79,95 MiB`).

## 5. Integritas Checkpoint & Registrasi

Seluruh checkpoint lama dipertahankan utuh tanpa ditimpa dan dicatat dalam `data/checkpoints/registry.json`:
- Aktif V4: `data/checkpoints/red_queen_v4.bin` (`rq4-r3-wckfix`, `652.121` param, `1.200` step, `best_val_loss: 3,9259`, `best_ppl: 50,70`).
- Legacy terpelihara: `data/checkpoints/red_queen_v3.bin` (`5.398.964 B`), `data/checkpoints/red_queen_v2.bin` (`2.509.656 B`), serta file `hybrid_mkb_*.bin` dan `red_queen*.bin`.
