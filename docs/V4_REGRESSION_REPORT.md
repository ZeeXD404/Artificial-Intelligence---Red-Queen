# RED QUEEN V4 — LAPORAN REGRESI

Tanggal laporan: 2026-12-30
Tujuan: Memastikan pengembangan V4 tidak merusak aset lama, tidak menurunkan ketahanan numerik, dan melaporkan secara jujur setiap regresi performa dibanding V3.

## 1. Status Perlindungan Checkpoint Legacy

| File Checkpoint / Pengetahuan | Ukuran Byte | Status |
| --- | --- | --- |
| `data/checkpoints/red_queen_v3.bin` | `5.398.964 B` | `VERIFIED` (utuh, tidak ditimpa) |
| `data/checkpoints/red_queen_v2.bin` | `2.509.656 B` | `VERIFIED` (utuh, tidak ditimpa) |
| `data/checkpoints/hybrid_mkb_bpe.bin` | `1.456.799 B` | `VERIFIED` (utuh, tidak ditimpa) |
| `data/checkpoints/hybrid_mkb_lm.bin` | `414.647 B` | `VERIFIED` (utuh, tidak ditimpa) |
| `data/rq_mkb_v3.bin` | `11.977.652 B` | `VERIFIED` (utuh, tidak ditimpa) |
| `data/checkpoints/red_queen_v4.bin` | `2.611.663 B` | `VERIFIED` (terpisah di jalur V4) |

## 2. Pemeriksaan Regresi Fungsional & Kognitif

| Pemeriksaan | Hasil V4 | Status |
| --- | --- | --- |
| `cargo test --lib` (`cognitive_mkb.rs`) | `4/4` lulus (`0,01s`) | `VERIFIED` |
| `red_queen_v4 --mode self-test` | `avx2_mismatches: 0`, `vsa_involution: true`, `multihop_ok: true`, `exception_ok: true`, `causal_ok: true`, `antispam_ok: true`, `grad_ok: true` | `VERIFIED` |
| Tabrakan aritmetika palsu (`40` probe) | `0/40` tabrakan | `VERIFIED` |
| Migrasi round-trip V3 → CMKB V1 | `32.362` fakta, `41` duplikat dilewati, `roundtrip_checksum_ok: true` | `VERIFIED` |
| Guard rollback loop otonom | Kandidat rusak (`acc=0,4464`, `loss=5,0936`) otomatis di-rollback (`true`) | `VERIFIED` |
| Kontradiksi & spam `100x` dari satu sumber | `100/100` ditolak, kepercayaan fakta benar terjaga (`0,7018`) | `VERIFIED` |
| Unit test web (`src/lib/mkbMath.test.ts`) | Diverifikasi lewat `npx --yes tsx --test src/lib/mkbMath.test.ts` | `VERIFIED` (dijalankan pada langkah akhir) |

## 3. Daftar Regresi Nyata V4 vs V3 (Dilaporkan Jujur)

| Metrik | Red Queen V3 | Red Queen V4 | Arah | Penyebab |
| --- | --- | --- | --- | --- |
| Val PPL | `8,22` | `50,70` | **Regresi** | V4 baru dilatih `223.858` tok (`24,75x` lebih sedikit dari V3) |
| Grounded Answerable F1 | `0,7966` | `0,0256` | **Regresi** | Model bahasa belum terlatih penuh & dominasi `copy_gate` (`0,6398`) |
| Grounded Abstain Rate | `0,9583` | `0,4333` | **Regresi** | Model bahasa V4 belum cukup dilatih untuk menggeneralisasi penolakan |
| Throughput decode live | `372,4 tok/s` | `24,69 tok/s` | **Regresi** | `generate_v4` masih menghitung ulang jendela penuh (belum *cached state*) |
| Ukuran file basis pengetahuan | `11.977.652 B` | `12.213.317 B` | Sedikit lebih besar (`+1,97%`) | Metadata ontologi, sumber independen, dan checksum FNV-64 |
| Ablasi `novel_entity` (data penuh) | — | `0,6667` vs `0,7333` (`neural_only`) | **Regresi lokal** | Noise *pooling* 64-bin vektor 1024-bit |

## 4. Kesimpulan Regresi

Model **Red Queen V3** tetap dipertahankan sebagai checkpoint aktif untuk percakapan terfasih & benchmark grounded saat ini (`PPL 8,22`). **Red Queen V4** dihadirkan sebagai jalur eksperimental paralel yang sudah berhasil membuktikan keunggulan arsitektural **CMKB v1**, efisiensi memori (`-51,7%` param, `-50,8%` decode state), penalaran multi-hop/pengecualian, anti-forgetting (`-52,8%`), serta guard otonom.
