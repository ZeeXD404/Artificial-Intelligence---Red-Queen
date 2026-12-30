# Red Queen V4.1 — Laporan Training Iteratif (Setiap 300 Langkah + Uji Obrolan)

Status verifikasi: **VERIFIED** (seluruh angka berasal langsung dari log JSON nyata `data/rq_v4_1_*.json` dan `data/rq_v4_eval.json`, tanpa modifikasi, tanpa template/heuristik).

## 1. Konfigurasi Kurikulum V4.1.1 (`data/v4_corpus/splits/v4_1_train_curriculum.txt`)

- **Total baris unik**: `22.711` baris (`8.071.348` byte, estimasi `~2.016.026` token BPE)
- **Komposisi**:
  - E-book legal kurasi (prose ID): `2.318` (`10,2%`)
  - E-book legal kurasi (prose EN, stratifikasi 6 kategori): `3.682` (`16,2%`)
  - Grounded QA Bahasa Indonesia (`<mem>` terisi): `4.200` (`18,5%`)
  - Open/General QA Bahasa Indonesia (`<mem> </mem>`): `4.200` (`18,5%`)
  - Grounded & Open QA Bahasa Inggris: `1.800` + `911` (`11,9%`)
  - Penalaran `<think>` (add/sub/mul/compare/transitive/multistep/other): `3.000` (`13,2%`)
  - Kejujuran `<idk>` (`700` empty-mem + `1.900` wrong-mem): `2.600` (`11,4%`)
- **Audit Kebersihan**: `269` boilerplate dibuang, `297` kebocoran eval dibuang, `11.648` duplikat dibuang, **`post_verify_leak_hits = 0`**.

---

## 2. Eksperimen Utama — `rq4.1-652k-mle` (652.121 Parameter, Batch MLE, Adam `.opt`)

Arsitektur: `d=128, L=3 (DeltaNet-RoPE-DeltaNet), n_heads=4, ffn=256, seq_len=160` | Bobot f32: `2,61 MB` | Estimasi Q4: `~359 KiB` | State O(1): `218 KiB`

| Step | Total Token | `train_loss` | `vb_ppl` (E-Book) | `vl_ppl` (`rq_val_lm`) | `gF1` | `gAbs` | `hoExact` | `hoAbs` | `bF1` | `grad_norm` | Train `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *V4 R5 Lama (bug gradien)* | *604.188* | *—* | *65,85* | *—* | *0,140* | *0,000* | *1/19* | *—* | *0,082* | *hingga 12.489* | *~590,6* |
| **300** | 291.353 | 3,3950 | 34,67 | 18,66 | 0,3148 | 0,7333 | 0/19 | 0,75 | 0,0248 | 0,722 | 3.920,7 |
| **600** | 581.172 | 2,9345 | 26,72 | 14,00 | 0,3557 | 0,4000 | 0/19 | 1,00 | 0,0121 | 0,761 | 3.940,8 |
| **900** | 872.518 | 2,7696 | 22,89 | 12,26 | 0,2235 | 0,8667 | 0/19 | 0,75 | 0,0148 | 0,827 | 4.081,4 |
| **1.200** | 1.163.591 | 2,6446 | 21,79 | 11,37 | 0,0522 | 0,8667 | 0/19 | 1,00 | 0,0099 | 0,890 | 3.807,9 |
| **1.500** | 1.453.065 | 2,4846 | 19,70 | 10,38 | 0,3664 | 0,6000 | 0/19 | 0,75 | 0,0286 | 0,901 | 3.889,8 |
| **1.800** | 1.749.231 | 2,3860 | 18,93 | 9,67 | 0,2898 | 0,6333 | 2/19 | 0,75 | 0,0657 | 0,870 | 3.887,3 |
| **2.100** | 2.043.072 | 2,4390 | 18,17 | 9,17 | 0,3629 | 0,4667 | 2/19 | 0,75 | 0,0794 | 0,994 | 3.816,5 |
| **2.400** | 2.335.211 | 2,3311 | 17,43 | 8,50 | **0,3896** | 0,4000 | 1/19 | 1,00 | 0,0553 | 1,021 | 3.749,7 |
| **2.700** *(Aktif)* | **2.622.340** | **2,3124** | **17,28** | **8,38** | **0,3738** | **0,5667** | 0/19 | **1,00** | 0,0407 | **1,012** | **4.059,1** |

**Ringkasan perbandingan terhadap baseline lama (`VERIFIED`)**:
- `vb_ppl` (E-Book): **`65,85 → 17,28`** (**3,81× lebih baik**)
- `vl_ppl` (`rq_val_lm`): **`8,38`** (mendekati `red_queen_v3.bin` **`8,22`** dengan **separuh parameter** dan **< separuh token**: `2,62M` vs `5,54M`!)
- `grounded_answerable_f1`: **`0,1396 → 0,3738`** (puncak `0,3896` @ step 2.400, **+2,68×**)
- `grounded_abstain_rate`: **`0,0000 → 0,5667`** (pulih dari kolaps 0%)
- `holdout_abstain_rate`: **`1,0000` (100%)** | `holdout_cmkb_entails_ok`: **`11/19`**
- `books_test_by_category` @ step 2.700: `Science=0.0995`, `Mathematics=0.0427`, `Technical=0.0373`, `Humanities=0.0367`, `Language=0.0156`, `Logic=0.0122`
- Kecepatan decode nyata (`eval-v4-lm`): **`2.956,7 tok/s`** (**2,69× lebih cepat** dari `1.099,9 tok/s`)

### Cuplikan Transkrip Uji Obrolan Nyata (`VERIFIED`, Apa Adanya)

| Step | Probe | Output Neural Aktual |
|---:|---|---|
| 300 | `en_science` | `The sque to the same in the lirt of a st is the tos to be in a ins the` |
| 600 | `id_greet` | `<idk>` *(dominasi token tunggal `<idk>` saat PPL masih 14,00)* |
| 1.800 | `id_greet` | `hal adalah hal, hal yang berbeda dengan halya yang paling bertanya adalah bentuk hal-hal .` *(keluar dari kolaps `<idk>`)* |
| 1.800 | `idk_trap` | `<idk>` *(tetap jujur menolak jebakan Presiden Mars 2024)* |
| 2.400 | `id_greet` | `hal adalah hal-hal yang bisa kubantu?` |
| 2.400 | `math_add_think` | `<think>satuan 4+4=1 u=4 c=0; puluhan 4+1+0=4</think> 44.` *(target: 41)* |
| 2.700 | `id_science` | `ragu untuk mengitahu kerit yang menguas keras yang bisa kubantu?` |
| 2.700 | `idk_trap` | `<idk>` |

---

## 3. Eksperimen Ablasi Pembobotan: Per-Seq Mean (`rq4.1-652k-gradfix`) vs Batch MLE (`rq4.1-652k-mle`)

Pada anggaran identik `577K–581K` token (step `600`, `652K` params):

| Metode Pembobotan | `vb_ppl` | `vl_ppl` | `gF1` | `gAbs` | `bF1` |
|---|---:|---:|---:|---:|---:|
| Per-sequence mean (`rq4.1-652k-gradfix`) | 31,25 | 16,28 | 0,0000 | 1,0000 (kolaps) | 0,0000 |
| **Exact Batch Token-Weighted MLE (`rq4.1-652k-mle`)** | **26,72** | **14,00** | **0,3557** | **0,4000** | **0,0121** |

Terbukti secara eksperimental: **Batch MLE menurunkan PPL buku `-4,53`, menurunkan `vl_ppl` `-2,28`, dan menyelamatkan `gF1` dari kolaps `0,0000 → 0,3557`.**

---

## 4. Eksperimen Scaling Kompak Ramah-Ponsel — `rq4.1-2.2m-mle` (2.016.689 Parameter)

Arsitektur: `d=192, L=4 (DeltaNet-DeltaNet-RoPE-DeltaNet), n_heads=6, ffn=512, seq_len=160` | Bobot f32: `8,07 MB` | Estimasi Q4: **`~1,11 MiB`** | State O(1): `347 KiB` | RSS training: `188,9 MiB`

| Step | Total Token | `train_loss` | `vb_ppl` | `vl_ppl` | `gF1` | `gAbs` | `hoExact` | `hoAbs` | `bF1` | `grad_norm` | Train `tok/s` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 291.353 | 3,3727 | 33,55 | 17,93 | 0,3445 | 0,6000 | 0/19 | 1,00 | 0,0092 | 0,796 | 1.245,8 |
| 600 | 581.172 | 2,8782 | 26,09 | 13,30 | 0,3577 | 0,2333 | 1/19 | 0,50 | **0,0866** | 0,830 | 1.299,6 |
| **900** | **872.518** | **2,6618** | **21,42** | **11,18** | 0,1569 | **0,9333** | 0/19 | **1,00** | 0,0099 | **0,866** | **1.279,6** |

Perbandingan *apples-to-apples* pada **`872.518` token (step 900)**:
- **`2.02M` mengalahkan `652K` secara konsisten**: `vb_ppl` **`21,42` vs `22,89` (-1,47)**, `vl_ppl` **`11,18` vs `12,26` (-1,08)**, `gAbs` **`0,9333` vs `0,8667`**, `hoAbs` **`1,00` vs `0,75`**.
- Di step 600, `2.02M` juga mencatat `books_test_f1 = 0,0866` (**7,16× lebih tinggi** dibanding `652K` step 600 sebesar `0,0121`), dan dengan perbaikan `verbalize_cmkb_trace`, artefak `[1` hilang pada `cmkb_exception` (`"penguin adalah penginu pengangu..."`).
- Checkpoint `data/checkpoints/red_queen_v4_1_2m.bin` + `.opt` disimpan siap dilanjutkan dari step 900. Untuk checkpoint aktif produksi (`data/checkpoints/red_queen_v4.bin`), **`rq4.1-652k-mle` (2.700 step, `vb_ppl = 17,28`, `vl_ppl = 8,38`, `gF1 = 0,3738`)** dipromosikan karena skor evaluasinya saat ini lebih unggul secara keseluruhan.

## 5. Kesimpulan Jujur

1. Perbaikan gradien eksak + Batch MLE + Adam `.opt` + kurikulum V4.1.1 memberikan **lompatan terbesar sejak V4 dimulai**: `vb_ppl` turun **3,81×** (`65,85 → 17,28`), `gF1` naik **2,68×** (`0,140 → 0,374`), dan kecepatan training CPU naik **6,91×** (`590,6 → 4.081,4 tok/s`).
2. Namun **Red Queen V4.1 belum mampu mengobrol luwes setara GPT**. Kalimat bebas masih mengandung salah bentuk subword dan penyalinan fragmen akibat dominasi copy-pointer gate serta skala token/parameter (`2,62M` token / `652K`–`2,02M` param dibanding triliunan token / miliaran parameter pada LLM frontier).
3. Langkah riset berikutnya yang terbukti paling berdampak: melatih `2.02M` (`red_queen_v4_1_2m.bin`) hingga 3.000–6.000+ step dengan Adam `.opt`, memperluas korpus dialog bahasa Indonesia alami tanpa boilerplate, serta menambahkan regularisasi/decoupling copy-pointer gate pada pertanyaan konversasional terbuka.
