# RED QUEEN V4 — LAPORAN PELATIHAN & EVOLUSI MESIN NYATA

Tanggal laporan: 2026-12-30  
Checkpoint aktif: `data/checkpoints/red_queen_v4.bin` (`2.611.664 B`, `652.121` param, `2.400` step kumulatif)  
Backup pra-korpus: `data/backups/legacy_v3_snapshot/red_queen_v4_pre_corpus.bin` (`1.200` step warisan V3)  
Sumber log: `data/rq_v4_train.json`, `data/rq_v4_train_r1.json`..`r5.json`, `data/rq_v4_eval_r3.json`, `data/rq_v4_eval_r5.json`.

---

## 1. Perbaikan Tiga Keterbatasan Arsitektur Red Queen V4 (`VERIFIED`)

Sebelum pelatihan korpus e-book baru dijalankan, tiga keterbatasan mekanis pada `core/src/bin/red_queen_v4.rs` diselesaikan dan diverifikasi secara matematis:

1. **Exact `O(1)` Incremental Decode (`V4DecodeState::step`) — `VERIFIED`**:
   - Menggantikan pemanggilan ulang seluruh jendela `lm_step_seq` per token pada `generate_v4` (~19 tok/s) dengan cache berstatus persisten `S_t` DeltaNet, buffer konvolusi sirkular `K=4`, ring buffer RoPE K/V terbatas `seq_len=160`, dan ring buffer copy-pointer `cp_k` (`218.432 B` konstan).
   - Memperbaiki bug tersembunyi pada `generate_v4` lama yang tidak menyisipkan token terakhir ke `lm_step_seq` (`t_len = ids.len() - 1` tertinggal 1 posisi).
   - Verifikasi kesetaraan numerik terhadap `lm_step_seq`: **`decode_parity_max_diff = 5,588e-9`** (`decode_parity_ok: true`).
   - Kecepatan generasi nyata meningkat **`~58×` (`~19 tok/s → 1.099,9 – 1.218,6 tok/s`)**, disertai peredam pengulangan 3-gram dan penutupan otomatis `<think>` pada batas 32 token.
2. **Eliminasi Drift Pooling 64-Bin di `CoreModel` — `VERIFIED`**:
   - Menambahkan *learned scalar relevance gate* `g_rel = sigmoid(w_rg·h_seq + u_rg·k_vec + b_rg)` (`b_rg = -0.6` init) dan menurunkan lantai kepercayaan pasangan tidak dikenal (`0,15`) pada `CoreModel`.
   - Verifikasi gradien analitik vs numerik *central finite difference* (`480` parameter diuji): **`grad_max_rel_err = 2,568e-6`** (`grad_ok: true`).
   - Hasil ablasi kognitif 3-seed (`data/rq_v4_ablation.json`): `neural_plus_mkb_reasoning` (`0,7202` mean, `0,8155` pada 100% data) kembali mengungguli `neural_only` (`0,7024` mean, `0,7917` pada 100% data), sekaligus menurunkan *forgetting* di `continual` menjadi `0,2222` (vs `0,5139` *naive*) dengan `correction_plasticity = 1,0000`.
3. **Dukungan Pelatihan Prosa Buku (`<doc> ... </hdr> ... <eos>`) — `VERIFIED`**:
   - Memperluas `encode_train_line_scaled` & `train_v4_lm_core` agar melatih prosa buku ekspositori dengan *loss mask* tepat sesudah `</hdr>` sekaligus mempertahankan format dialog `<mem>/<usr>/<bot>`.

---

## 2. Riwayat Lengkap Putaran Pelatihan (`0 → 2.400` Step)

| Putaran | Korpus & CMKB | Step | Token Run | Throughput | Val Loss (Awal → Akhir) | Best PPL | `L_align` | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Probe..R3 (Warisan) | `rq_train_v5` + CMKB lama | `0 → 1200` | `223.858` | `544,4 tok/s` | `5,2132 → 3,9259` *(val lama)* | `50,70` *(lama)* | `0,0122` | `VERIFIED` |
| **R4 (`rq4-curated-r4`)** | `v4_train_hybrid` + CMKB kurasi | `1200 → 1800` | `190.282` | `597,2 tok/s` | `4,8682 → 4,2361` *(val buku)* | `69,14` | `0,0102` | `VERIFIED` |
| **R5 (`rq4-curated-r5`)** | `v4_train_hybrid` + CMKB kurasi | `1800 → 2400` | `190.048` | `590,6 tok/s` | `4,2361 → 4,1875` *(val buku)* | **`65,85`** | `0,0097` | `VERIFIED` |
| **Kumulatif V4** | **Gabungan Warisan + Kurasi** | **`2.400`** | **`604.188`** | **`590,6 tok/s`** | **Val buku `130,68 → 65,85` PPL** | **`65,85`** | **`0,0097`** | `EXPERIMENTAL` |

---

## 3. Uji Inferensi Langsung & Penilaian Jujur (`EXPERIMENTAL`)

- **Pencapaian Terbukti**:
  - Perpleksitas pada korpus buku tak terlihat turun hampir separuh (`130,68 → 65,85`).
  - `holdout_neural_exact` naik dari `0/19 → 1/19`, `grounded_answerable_f1` naik dari `0,1202 → 0,1396`, dan `books_test_overall_f1` naik **`2,63×`** (`0,0311 → 0,0817`).
  - Loop `<think> bisa bisabisa` pada kueri ontologi **hilang sepenuhnya** dan CMKB mengembalikan `kucing -> felidae -> mamalia` serta `indonesia:ibu_kota:jakarta` secara akurat di `1.164–1.218 tok/s`.
- **Keterbatasan Jujur (`FAILED` pada kefasihan obrolan bebas)**:
  - Model `652K` parameter ini baru mengonsumsi `~380K` token korpus kurasi (`<10%` dari satu epoch penuh korpus `3,98M` token). Akibatnya, keluaran generatif terbuka pada `--mode chat` masih cenderung memecah suku kata byte-BPE (`"dengan f f- fe par ff..."`). Mencapai kelancaran generasi selevel V3 memerlukan pelatihan lanjutan skala multi-juta token pada korpus kurasi yang sama.
