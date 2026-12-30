# RED QUEEN V4 — LOG EKSPERIMEN KRONOLOGIS

Tanggal laporan: 2026-12-30
Catatan: Setiap kegagalan, bug kode, dan shortcut yang terdeteksi dicatat apa adanya beserta perbaikannya.

## 1. Kronologi Eksekusi & Perbaikan

| Tahap | Deskripsi Eksperimen / Audit | Temuan / Hasil Kunci | Keputusan / Perbaikan | Status |
| --- | --- | --- | --- | --- |
| E01 | Audit baseline `red_queen_v3.bin` | `1.348.890` param, `5.800` step, `PPL 8,22`, `F1 0,7966`, namun gagal pada *"apakah penguin bisa terbang?"* (`reply: "2."`, `mkbHit: false`) | Tetapkan V3 sebagai baseline tetap tanpa ditimpa | `VERIFIED` |
| E02 | Implementasi `CMKB v1` (`core/src/cognitive_mkb.rs`) + bug audit | Ditemukan bug di `learn_triple`: lookup duplikat menyetel `e.active = true` sehingga dapat menghidupkan kembali edge kontradiksi lemah | Tambahkan penjaga `was_suppressed = !e.active && e.contradiction_weight > e.evidence_weight` | `VERIFIED` |
| E03 | Audit query konteks `CMKB v1` | Multi-kata (`red_queen`) terpecah dan `trace_parts` tidak menampilkan prefiks negasi `!` | Tambahkan ekstraksi kunci bigram dan prefiks `!` untuk edge ternegasi | `VERIFIED` |
| E04 | Uji awal `continual` (`status_orbit`) | `correction_plasticity` bernilai `0,0000` karena `status_orbit` belum masuk daftar `functional_rels` | Tambahkan `"status_orbit"` ke `functional_rels` → naik menjadi **`1,0000`** | `VERIFIED` |
| E05 | Audit awal ablasi (`polarity_vec` shortcut) | Run awal memakai vektor polaritas sintetis sehingga `neural_plus_mkb` runtuh (`0,5238 < 0,7262`) dan loop otonom jenuh di `1,0000` | Hapus shortcut seluruhnya; jalankan ulang ablasi 3-seed jujur dengan vektor struktural 1024-bit murni (`transitive: 0,9583`, `50% sample eff: +5,96 poin`) | `VERIFIED` |
| E06 | Migrasi V3 → CMKB V1 (`migrate-v3`) | `32.362` fakta termigrasi, `41` duplikat dilewati, `12.213.317 B`, `roundtrip_checksum_ok: true`, `2.551,10 ms` | Simpan ke `data/rq_v4_knowledge.cmkb` | `VERIFIED` |
| E07 | Benchmark CMKB V1 (`mkb-eval`) | `multihop 15/15`, `exception 1,0000`, `causal 1,0000`, `spam_100x_rejected: 100`, `AVX2 50,47x` (`9,63 ns`), `spurious_math_collisions_40: 0`, `fact_probe 4/5` | Catat latensi `2,03 ms/q` sebagai target indeks masa depan | `VERIFIED` |
| E08 | Pelatihan `RqV4Lm` Probe (`rq4-probe`) | `0 → 40` step (`7.943` tok), `val_loss 5,2132 → 4,3372` (`PPL 76,50`), `L_align 0,0175` | Lanjut ke R1 | `VERIFIED` |
| E09 | Pelatihan `RqV4Lm` R1 (`rq4-r1`) + eval | `40 → 400` step (`67.272` tok), `val_loss 4,1132` (`PPL 61,14`), `eval_r1` masih belum terstratifikasi (`unans_n: 0`) | Catat bug evaluasi & lanjut ke R2 | `VERIFIED` |
| E10 | Pelatihan `RqV4Lm` R2 (`rq4-r2`) + audit backward | `400 → 1000` step (`111.226` tok), `val_loss` melandai di `4,0477` (`PPL 57,26`); ditemukan *backward* RoPE Q/K, `w_ck`, dan penghitung token perlu diperbaiki | Perbaiki backward RoPE Q/K, `w_ck`, dan penghitung token + stratifikasi eval (`30 ans / 30 unans`) | `VERIFIED` |
| E11 | Pelatihan `RqV4Lm` R3 (`rq4-r3-wckfix`) + eval | `1000 → 1200` step (`37.417` tok), **`val_loss 4,0477 → 3,9259` (`PPL 50,70`)**, `grounded_abstain_rate: 0,4333`, `holdout_cmkb_entails_ok: 11/11`, `holdout_neural_exact: 0/19` | Simpan `red_queen_v4.bin` & `registry.json` | `EXPERIMENTAL` |
| E12 | Loop otonom sandbox (`autonomous`) | Baseline `0,6429` (`inherited: 0,4762`); Kandidat A `0,7143` (`PROMOTE`, namun loss naik `0,6832 → 0,9585`); Kandidat B `0,4464` (`ROLLBACK`) | Guard rollback terverifikasi (`true`) | `VERIFIED` |
| E13 | Hardening `server.ts` & integrasi Web Lab | Header keamanan, Origin guard, rate-limit `40/60s`, semafor `2` proses, sanitasi prompt, hitungan `totalTokensSeen` dinamis (`223.858`), tab 8 dokumen V4 & pemilih model `rq4` | Verifikasi unit test, build, lint, `curl`, dan `playwright-cli` | `IMPLEMENTED` |

## 2. Daftar Eksperimen yang Direncanakan Selanjutnya

1. **E14**: Implementasi *incremental cached decode* pada `generate_v4` (`DeltaNet` `S_t` cache).
2. **E15**: Pelatihan lanjutan `red_queen_v4.bin` menuju `5M+` token dengan regularisasi `copy_gate`.
3. **E16**: Penggantian *mean pooling* 64-bin CMKB dengan *gated low-rank adapter* teruji ablasi.
4. **E17**: Penambahan guard *loss/ECE* pada promosi loop otonom sandbox.
