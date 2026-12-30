# RED QUEEN V4 — LAPORAN UJI REGRESI PASCA-REKONSTRUKSI DATASET

Tanggal laporan: 2026-12-30  
Status verifikasi keseluruhan: **`VERIFIED` (dengan 1 catatan penurunan kalibrasi `<idk>`)**  
Pembanding sebelum: `data/backups/legacy_v3_snapshot/red_queen_v4_pre_corpus.bin` (`1.200` step, `rq_v4_knowledge.cmkb`)  
Sesudah rekonstruksi: `data/checkpoints/red_queen_v4.bin` (`2.400` step, `v4_curated_knowledge.cmkb`).

---

## 1. Uji Integritas Arsitektur, Matematika & Keamanan (`self-test`)

| Pemeriksaan | Nilai Sebelum | Nilai Sesudah | Status |
| --- | --- | --- | --- |
| Kesetaraan SIMD AVX2 vs Skalar (`avx2_mismatches`) | `0` | **`0`** | `VERIFIED` |
| VSA Involution, Multihop, Exception, Causal, Anti-Spam | `true` semua | **`true` semua** | `VERIFIED` |
| Verifikasi Gradien Central FD (`grad_checked` / `max_rel_err`) | `467` / `9,523e-6` | **`480` / `2,568e-6`** | `VERIFIED` |
| Kesetaraan Decode O(1) vs `lm_step_seq` (`decode_parity_max_diff`) | Tidak diuji (masih lambat) | **`5,588e-9` (`true`)** | `VERIFIED` |
| Unit Test Rust `cognitive_mkb::tests` (`cargo test --lib`) | `4 passed` | **`4 passed, 0 failed`** | `VERIFIED` |
| Preservasi Checkpoint & Dataset Warisan | Ada | **Utuh 100% di `data/checkpoints/` & `data/backups/`** | `VERIFIED` |

---

## 2. Uji Regresi Evaluasi Model LM (`eval_legacy_baseline.json` vs `rq_v4_eval_r5.json`)

| Metrik Evaluasi | Baseline Pra-Korpus (`1.200` step) | Sesudah Rekonstruksi (`2.400` step) | Perubahan | Status Regresi |
| --- | --- | --- | --- | --- |
| `v4_books_val_ppl` *(tak terlihat)* | `130,68` | **`65,85`** | **`-49,6%` (lebih baik)** | `VERIFIED` |
| `books_test_overall_f1` *(`n=72`)* | `0,0311` | **`0,0817`** | **`+162,7%` (`2,63×`)** | `VERIFIED` |
| `grounded_answerable_f1` *(`n=30`)* | `0,1202` | **`0,1396`** | **`+16,1%` (lebih baik)** | `VERIFIED` |
| `holdout_neural_exact` *(`n=19`)* | `0 / 19` | **`1 / 19`** | **`+1` soal tepat** | `VERIFIED` |
| `holdout_cmkb_entails_ok` *(`n=19`)* | `11 / 19` | **`11 / 19`** | `0` regresi | `VERIFIED` |
| `decode_tok_per_sec` *(CPU 4 vCPU)* | `1.156,6` *(dengan V4DecodeState)* | **`1.099,9 – 1.218,6`** | `~58×` vs mesin lama `~19 tok/s` | `VERIFIED` |
| `rss_hwm_kb` saat evaluasi | `63.800 KiB` | **`14.280 KiB`** | **`-77,6%` konsumsi RAM** | `VERIFIED` |
| `grounded_abstain_rate` *(`n=30` unans.)* | `0,0333` *(R3: `0,4333`)* | **`0,0000`** | **Regresi kalibrasi `<idk>`** | `FAILED` *(jujur)* |

---

## 3. Regresi Eksperimen Kognitif Terkontrol (`ablation`, `continual`, `autonomous`)

- **Ablasi Kognitif (`data/rq_v4_ablation.json`)**: `neural_plus_mkb_reasoning` (`0,7202`) mengungguli `neural_only` (`0,7024`), dan mencapai `0,8155` vs `0,7917` pada `100%` data serta `0,7500` vs `0,6131` pada `50%` data.
- **Pembelajaran Berkelanjutan (`data/rq_v4_continual.json`)**: Strategi *dual consolidation* menurunkan *forgetting* dari `0,5139` (*naive*) dan `0,4444` (*replay+EWC*) menjadi **`0,2222`** dengan plastisitas koreksi **`1,0000`**.
- **Loop Otonom (`data/rq_v4_autonomous.json`)**: Kandidat A (`0,8214`, `loss 0,7882`) otomatis dipromosikan dari baseline (`0,6607`), sementara kandidat B stres LR tinggi (`0,4107`, `loss 8,2951`) otomatis di-*rollback* (`rollback_guard_verified: true`).

---

## 4. Kesimpulan Regresi

Rekonstruksi dataset dan perbaikan mesin V4 **berhasil tanpa regresi kinerja pada seluruh kemampuan inti**, menaikkan generalisasi literatur `2,63×`, memangkas RAM eval `4,46×`, dan mempercepat decode `58×`. Satu regresi spesifik yang dicatat jujur adalah turunnya `grounded_abstain_rate` ke `0,0000` karena proporsi contoh `<idk>` pada campuran hibrida R4–R5 lebih sedikit dibanding R3 — perlu diseimbangkan ulang dengan menaikkan bobot sampel `<idk>` di fase pelatihan berikutnya.
