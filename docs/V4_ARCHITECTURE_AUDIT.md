# RED QUEEN V4 — AUDIT ARSITEKTUR & EFISIENSI

Tanggal laporan: 2026-12-30
Status: Audit teknis objektif berdasarkan sumber kode aktual dan pengukuran CPU

## 1. Apa yang Sudah Benar Secara Arsitektural

1. **Kompresi parameter nyata (`VERIFIED`)**: `red_queen_v4.bin` hanya memiliki `652.121` parameter (`51,7%` lebih kecil dari v3) dan `decode_state_bytes` turun menjadi `218.432 B` (`213,3 KiB`, `-50,8%`).
2. **Representasi biner yang dapat menalar (`VERIFIED`)**: CMKB v1 berhasil memisahkan `is_a`, transitivitas, kausalitas, koreksi fungsional (`status_orbit`), pengecualian (`!penguin:bisa:terbang`), dan penolakan spam satu sumber (`100/100`).
3. **Gradien terverifikasi (`VERIFIED`)**: jalur *backward* RoPE, DeltaNet, `W_b2n`, FiLM, `W_n2b` STE, dan `w_ck` copy-pointer telah diverifikasi numerik (`grad_max_rel_err: 9,523e-6`).
4. **Efisiensi SIMD nyata (`VERIFIED`)**: POPCNT AVX2 berjalan `50,47x` lebih cepat dibanding skalar bit-per-bit (`9,63 ns` vs `485,96 ns` per 1024-bit).

## 2. Kelemahan & Hutang Teknis Utama (Ditemukan Saat Audit)

| Masalah Arsitektural | Dampak Nyata | Bukti | Status |
| --- | --- | --- | --- |
| **`generate_v4` belum memakai *cached incremental state*** | Kecepatan decode hanya `24,69 tok/s` karena menghitung ulang jendela penuh tiap token (vs v3 `372,4 tok/s`, **15× lebih lambat**) | Uji chat live `red_queen_v4` | `BLOCKED` |
| **Noise *pooling* 64-bin pada vektor 1024-bit** | Pada ablasi `100%` data, `neural_plus_mkb_reasoning` (`0,7143`) sedikit di bawah `neural_only` (`0,7262`), terutama di `novel_entity` (`0,6667` vs `0,7333`) | `data/rq_v4_ablation.json` | `EXPERIMENTAL` |
| **Model bahasa `red_queen_v4.bin` masih *undertrained*** | `PPL 50,70`, `F1 0,0256`, `holdout_neural_exact 0/19`, pengulangan copy-pointer (`meanCopyGate: 0,6398`) | `data/rq_v4_eval_r3.json` | `FAILED` (target kefasihan belum tercapai) |
| **Overhead metadata file `.cmkb`** | File `rq_v4_knowledge.cmkb` berukuran `12.213.317 B`, padahal vektor biner mentah hanya `4.157.824 B` (`34,0%` dari total ukuran file; `66,0%` adalah teks UTF-8, metadata sumber, dan graf) | `data/rq_v4_migrate.json` | `VERIFIED` |
| **Cold-start CLI per permintaan chat** | Setiap permintaan chat memuat ulang `.bin` (`2,6 MB`) dan `.cmkb` (`12,2 MB`) | `server.ts` | `IMPLEMENTED` (mitigasi: semafor `2` proses) |
| **11 warning minor *unused import / dead code*** | Tidak mengganggu eksekusi, namun perlu dirapikan pada iterasi berikutnya | Output kompilasi `red_queen_v4` | `IMPLEMENTED` |

## 3. Audit Biaya Komputasi & Memori Menyeluruh

| Kategori Memori | V4 Ablasi (Mini) | V4 LM + CMKB (`32.362` fakta) | Skala Pertumbuhan |
| --- | --- | --- | --- |
| Parameter neural | `29.208 – 77.912 B` | `2.611.663 B` (`2,49 MiB`) | `O(1)` terhadap konteks & fakta |
| Recurrent state inferensi | `4.608 B` | `218.432 B` (`213,3 KiB`) | `O(1)` terhadap panjang percakapan |
| Vektor biner mentah CMKB | `24.704 B` | `4.157.824 B` (`3,97 MiB`) | `O(N)` terhadap jumlah fakta |
| File `.cmkb` lengkap di disk | — | `12.213.317 B` (`11,65 MiB`) | `O(N)` terhadap jumlah fakta |
| Peak RSS proses | `4,84 – 5,43 MiB` | `59,17 – 79,95 MiB` | Dipengaruhi buffer pelatihan & string CMKB |

## 4. Prioritas Perbaikan Teknis Berikutnya

1. **Decode Inkremental `O(1)`** pada `red_queen_v4.rs` (cache state matriks DeltaNet `S_t` + ring-buffer RoPE terbatas) agar kecepatan decode kembali mendekati `>300 tok/s`.
2. **Skala Pelatihan V4 LM** menuju `5M+` token dengan regulasi `copy_gate` agar kefasihan bahasa mengejar dan melampaui V3.
3. **Proyeksi Biner Adaptif (mengganti *mean pooling* 64-bin)** dengan *learned low-rank bottleneck* ter-gate agar integrasi CMKB meningkatkan **semua** bucket ablasi termasuk `novel_entity`.
4. **Indeks Hierarkis / LSH** pada `CMKB v1` untuk menurunkan latensi pencarian fakta bebas dari `2,03 ms` ke `<0,2 ms`.
5. **Mode daemon/worker persisten** untuk menghindari *cold-start* muat file `.cmkb` di setiap permintaan chat.
