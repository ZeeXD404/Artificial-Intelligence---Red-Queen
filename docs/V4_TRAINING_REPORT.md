# RED QUEEN V4 — LAPORAN PELATIHAN NYATA

Tanggal laporan: 2026-12-30
Checkpoint aktif: `data/checkpoints/red_queen_v4.bin` (`2.611.663 B`, `652.121` param)
Sumber log: `data/rq_v4_train.json`, `data/rq_v4_train_r1.json`, `data/rq_v4_train_r2.json`, `data/rq_v4_train_r3.json`, `data/rq_v4_eval_r1.json`..`r3.json`

## 1. Ringkasan Pelatihan & Perbandingan dengan V3

**Status pelatihan V4 LM: `EXPERIMENTAL` (kurva loss turun nyata dan terverifikasi, namun masih *undertrained* dibanding V3).**

- Total langkah kumulatif: **`1.200` step** (dibanding V3: `5.800` step).
- Total token kumulatif (termasuk probe awal 40 step): **`223.858` token** (`7.943 + 67.272 + 111.226 + 37.417`), yaitu **`24,75x` lebih sedikit** daripada pelatihan V3 (`5,54M` token).
- Total waktu pelatihan kumulatif: **`407,16` detik** (`6,79` menit) di CPU murni (`4 vCPU`).
- Puncak RSS selama pelatihan: `81.620 – 82.292 KiB` (`~80 MiB`).

## 2. Riwayat Putaran Pelatihan (`RqV4Lm`)

| Putaran | Eksperimen ID | Rentang Step | Token | Throughput | Waktu (s) | Val Loss (Awal → Akhir) | Best PPL | Final `L_align` | RSS HWM (KiB) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Probe | `rq4-probe` | `0 → 40` | `7.943` | `416,3 tok/s` | `19,08` | `5,2132 → 4,3372` | `76,50` | `0,0175` | `82.264` | `VERIFIED` |
| R1 | `rq4-r1` | `40 → 400` | `67.272` | `548,5 tok/s` | `122,65` | `4,3372 → 4,1132` | `61,14` | `0,0136` | `81.620` | `VERIFIED` |
| R2 | `rq4-r2` | `400 → 1000` | `111.226` | `565,5 tok/s` | `196,70` | `4,1132 → 4,0477` | `57,26` | `0,0127` | `82.292` | `VERIFIED` |
| R3 | `rq4-r3-wckfix` | `1000 → 1200` | `37.417` | `544,4 tok/s` | `68,73` | `4,0477 → 3,9259` | `50,70` | `0,0122` | `81.864` | `VERIFIED` |

### Detail Kurva Perbaikan Terbesar (R3 setelah perbaikan backward `w_ck`)

Sebelum R3, gradien *copy-pointer key* (`w_ck`) belum merambat mundur sehingga `val_loss` melandai di `4,0477` (`PPL 57,26`). Setelah perbaikan backward `w_ck`, dalam `200` step saja:
- Step `1050`: `train_loss 2,7827`, `val_loss 4,0262` (`PPL 56,05`), `L_align 0,0150`
- Step `1100`: `train_loss 2,3910`, `val_loss 4,0312` (`PPL 56,33`), `L_align 0,0146`
- Step `1150`: `train_loss 2,6074`, `val_loss 3,9306` (`PPL 50,94`), `L_align 0,0126`
- Step `1200`: `train_loss 2,2302`, `val_loss 3,9259` (`PPL 50,70`), `L_align 0,0122`

Penurunan `PPL` pada R3 (`-6,56` poin hanya dalam `200` step) membuktikan bahwa perbaikan *backward pass* nyata dan bukan kebetulan.

## 3. Verifikasi Gradien Analitik vs Numerik

Sebelum melanjutkan pelatihan R1–R3, seluruh jalur diferensiasi diuji dengan *finite difference*:
- `grad_checked`: `467` parameter uji
- `grad_max_rel_err`: `9,523e-6`
- Status: `VERIFIED` (`grad_ok: true`)

## 4. Evaluasi Grounded & Holdout Pasca-Putaran

| Evaluasi | Step | Best PPL | `grounded_ans_n` / `F1` | `grounded_unans_n` / `Abstain` | `holdout_neural_exact` | `holdout_cmkb_entails_ok` | `holdout_abstain_rate` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R1 (`rq_v4_eval_r1.json`) | `400` | `61,14` | `48` / `0,0083` | `0` / `0,0000` (*) | `0/19` | `11/11` | `0,7500` |
| R2 (`rq_v4_eval_r2.json`) | `1000` | `57,26` | `48` / `0,0207` | `0` / `0,0000` (*) | `0/19` | `11/11` | `0,0000` |
| R3 (`rq_v4_eval_r3.json`) | `1200` | `50,70` | `30` / `0,0256` | `30` / `0,4333` (**) | `0/19` | `11/11` | `0,0000` |

(*) Bug evaluasi yang ditemukan & diperbaiki: skrip R1–R2 sebelumnya hanya membaca 48 baris pertama `rq_val_grounded.jsonl` yang kebetulan seluruhnya *answerable*, sehingga tidak mengukur abstensi (`n=0`).
(**) Pada R3, evaluasi diperbaiki menjadi terstratifikasi (`30` *answerable* + `30` *unanswerable*), menghasilkan pengukuran jujur `grounded_abstain_rate = 0,4333`.

## 5. Penilaian Jujur & Langkah Berikutnya

- `FAILED` (target kefasihan percakapan belum tercapai): `grounded_answerable_f1 = 0,0256` dan `holdout_neural_exact = 0/19`. Uji inferensi langsung pada *"apakah penguin bisa terbang?"* menghasilkan `reply: "bisa"` dan `thinkTrace: "bisa  bisabisa ..."` dengan `meanCopyGate = 0,6398` (masih mengalami pengulangan token copy-pointer), meskipun **CMKB v1** sudah tepat mengembalikan `mkbProvenance: "composed"`, `mkbConfidence: 0,7500`, dan jejak `!penguin:bisa:terbang | penguin:bisa:berenang | penguin -> burung -> hewan [conf=0.41]`.
- Untuk menyamai atau melampaui kefasihan V3 (`PPL 8,22`, `F1 0,7966`), pelatihan `red_queen_v4.bin` perlu diperpanjang mendekati skala token V3 (`~5M+` token) disertai regulasi *copy-gate* dan decode inkremental ter-cache.
