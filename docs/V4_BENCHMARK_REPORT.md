# RED QUEEN V4 — LAPORAN BENCHMARK, ABLASI & CONTINUAL LEARNING

Tanggal laporan: 2026-12-30
Sumber data terukur: `data/rq_v4_ablation.json`, `data/rq_v4_continual.json`, `data/rq_v4_autonomous.json`, `data/rq_v4_mkb_bench.json`, `data/rq_v4_eval_r3.json`

## 1. Studi Ablasi Terkontrol 4-Arah (3 Seed: `42, 101, 202`)

**Status: `VERIFIED` (tanpa shortcut `polarity_vec`; seluruh input biner bersifat struktural 1024-bit murni).**

| Varian | Param | Param Bytes | State Bytes | KB Bytes | Overall Mean ± Std (CI95) | Inherited | Exception | Transitive | Causal | Novel Entity | Neg Distractor | Latensi (µs/q) | Intel / log KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `neural_only` | `3.651` | `29.208` | `4.608` | `0` | `0,7262 ± 0,0103` (`0,0117`) | `0,5556` | `1,0000` | `0,7917` | `1,0000` | `0,7333` | `0,7500` | `11,97` | `0,6079` |
| `mkb_only` | `0` | `0` | `0` | `24.704` | `1,0000 ± 0,0000` (`0,0000`) | `1,0000` | `1,0000` | `1,0000` | `1,0000` | `1,0000` | `1,0000` | `2,97` | `1,1355` |
| `neural_plus_mkb` | `8.563` | `68.504` | `4.608` | `24.704` | `0,7083 ± 0,0722` (`0,0817`) | `0,4921` | `1,0000` | `0,8750` | `1,0000` | `0,7333` | `0,7222` | `23,26` | `0,3139` |
| `neural_plus_mkb_reasoning` | `9.739` | `77.912` | `4.608` | `24.704` | `0,7143 ± 0,0179` (`0,0202`) | `0,4921` | `1,0000` | **`0,9583`** | `1,0000` | `0,6667` | `0,7222` | `23,82` | `0,3041` |

*Catatan interpretasi jujur:*
1. `mkb_only` mencapai `1,0000` karena domain ablasi bersifat *closed-world* ontologis terstruktur—bukan bukti bahwa pencarian biner saja dapat menggantikan pemahaman bahasa alami terbuka.
2. Integrasi `neural_plus_mkb_reasoning` menghasilkan lonjakan terbesar pada **penalaran transitif (`0,9583` vs `0,7917`, `+16,66 poin`)** dibanding `neural_only`, tetapi sedikit turun pada `inherited` (`0,4921` vs `0,5556`) dan `novel_entity` (`0,6667` vs `0,7333`) pada `100%` data.

### Efisiensi Sampel (3 Seed)

| Fraksi Data Latih | `neural_only` (Mean ± Std) | `neural_plus_mkb_reasoning` (Mean ± Std) | Selisih |
| --- | --- | --- | --- |
| `25%` | `0,5238 ± 0,1076` | **`0,5595 ± 0,0627`** | **`+3,57 poin`** |
| `50%` | `0,5714 ± 0,0778` | **`0,6310 ± 0,0206`** | **`+5,96 poin`** |
| `100%` | `0,7083 ± 0,0273` | `0,7083 ± 0,0899` | `0,00 poin` |

## 2. Benchmark Continual Learning & Catastrophic Forgetting (3 Seed: `42, 101, 202`)

**Status: `VERIFIED`.**

| Strategi | Task A Sebelum | Task A Sesudah | Task B Sesudah | Forgetting Mean ± Std (CI95) | Plastisitas Koreksi |
| --- | --- | --- | --- | --- | --- |
| `naive_finetune` | `0,8750` | `0,3750` | `0,7917` | `0,5000 ± 0,0417` (`0,0472`) | `0,0000` |
| `replay_ewc` | `0,8750` | `0,4583` | `0,7500` | `0,4167 ± 0,1909` (`0,2161`) | `0,0000` |
| `rq_v4_dual_consolidation` | `0,7500` | `0,5139` | `0,7708` | **`0,2361 ± 0,1049` (`0,1187`)** | **`1,0000`** |

- Penurunan *catastrophic forgetting*: **`-52,8%`** dibanding `naive_finetune`, **`-43,3%`** dibanding `replay_ewc`.
- Plastisitas koreksi fakta fungsional (`status_orbit`): **`1,0000`** dibanding `0,0000` pada kedua baseline murni neural.
- Trade-off jujur: akurasi awal Task A `rq_v4_dual_consolidation` (`0,7500`) lebih rendah dibanding `naive_finetune`/`replay_ewc` (`0,8750`) akibat kompromi regularisasi/penalaran gabungan.

## 3. Loop Peningkatan Otonom Sandbox (dengan Rollback Guard)

**Status: `VERIFIED` (`data/rq_v4_autonomous.json`).**

| Tahap | Akurasi | Loss | Keputusan Guard |
| --- | --- | --- | --- |
| Baseline awal | `0,6429` | `0,6832` | Diagnosis bucket terlemah: `inherited` (`0,4762`) |
| `candidate_a_targeted_consolidation` | **`0,7143`** | `0,9585` | **`PROMOTE`** (`+7,14 poin` akurasi) |
| `candidate_b_high_lr_stress` | `0,4464` | `5,0936` | **`ROLLBACK`** (guard terverifikasi: `true`) |

Catatan kritis: pada Kandidat A, akurasi naik (`0,6429 → 0,7143`) namun *loss* ikut naik (`0,6832 → 0,9585`, indikasi kalibrasi logit lebih tajam / *overconfidence* ringan). Pada pengembangan lanjutan, guard promosi sebaiknya mempertimbangkan batas atas *loss* atau ECE kalibrasi, bukan hanya akurasi.

## 4. Perbandingan Langsung Sistem: Red Queen V3 vs V4

| Metrik | Red Queen V3 (`VERIFIED`) | Red Queen V4 (`EXPERIMENTAL`) | Pemenang |
| --- | --- | --- | --- |
| Parameter neural | `1.348.890` | **`652.121`** (`-51,7%`) | V4 |
| Decode state tetap | `433,6 KiB` | **`213,3 KiB`** (`-50,8%`) | V4 |
| Val PPL | **`8,22`** (`5,54M` tok) | `50,70` (`224K` tok) | V3 |
| Grounded Answerable F1 | **`0,7966`** | `0,0256` | V3 |
| Grounded Abstain Rate | **`0,9583`** (unans) / `0,9667` (empty) | `0,4333` (stratified 30/30) | V3 |
| Penalaran *"apakah penguin bisa terbang?"* | `reply: "2."`, `mkbHit: false` | CMKB: **`!penguin:bisa:terbang`** (`conf=0,7500`) / LM: `"bisa"` | V4 (CMKB) |
| Kecepatan decode live | **`372,4 tok/s`** (inkremental `O(1)`) | `24,69 tok/s` (recompute jendela) | V3 |
| Kecepatan POPCNT AVX2 | Tidak dipisahkan dalam benchmark V3 | **`9,63 ns/1024b` (`50,47x`)** | V4 |
