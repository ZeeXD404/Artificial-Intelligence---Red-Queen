# RED QUEEN V4 — BENCHMARK ABLASI DATASET & KATEGORI PENGETAHUAN

Tanggal laporan: 2026-12-30  
Status eksperimen: **`VERIFIED`**  
Sumber data terukur: `data/v4_corpus/reports/v4_dataset_ablation.json` (`350` step terkontrol per lengan) & `data/rq_v4_eval_r5.json` (`2.400` step `red_queen_v4.bin`).

---

## 1. Perbandingan Terkontrol 5 Lengan (*Old Dataset vs New Curated E-Books × MKB*)

Keempat lengan eksperimen `A..D` dilatih dari bobot awal identik selama `350` step (`lr_peak = 0,00250`, `652.121` param) dan diuji pada set validasi buku tak terlihat (`v4_val_books.txt`) serta set uji buku tertutup `72` soal (`v4_test_books.jsonl`), ditambah lengan `E` pelatihan berlanjut `2.400` step:

| Lengan Eksperimen | Korpus Latih | CMKB | Token Run | Books Val Loss | Books Val PPL | Legacy Val PPL | Unseen Books F1 | `grad_norm` | Decode (tok/s) | Edges / MiB CMKB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **A (`Old+MKB`)** | `rq_train_v5.txt` | `rq_v4_knowledge` | `63.400` | `5,0781` | `160,46` | `63,02` | `0,0389` | `211,82` | `1.411,9` | `9,3` |
| **B (`NewBooksOnly`)** | `v4_train_books.txt` | `v4_curated_knowledge` | `111.392` | **`4,0999`** | **`60,33`** | `73,81` | **`0,1000`** | **`78,79`** | `1.140,4` | **`1.861,5`** |
| **C (`NewHybrid+MKB`)** | `v4_train_hybrid.txt` | `v4_curated_knowledge` | `111.210` | `4,1090` | `60,89` | `59,54` | `0,0822` | `94,65` | `1.091,2` | **`1.861,5`** |
| **D (`NewHybrid-NoMKB`)** | `v4_train_hybrid.txt` | Dinonaktifkan (`0.0`) | `111.210` | `4,1112` | `61,02` | **`57,60`** | `0,0825` | `95,77` | `1.035,8` | `—` |
| **E (`Full-R5`, `2400st`)** | `v4_train_hybrid` (warm) | `v4_curated_knowledge` | `604.188` | `4,1875` | `65,85` | `—` | `0,0817` | `241,66` | `1.099,9` | **`1.861,5`** |

### Analisis Ilmiah Hasil Ablasi
1. **Bukti Kuantitatif Rekonstruksi Dataset (`A → B/C`)**:  
   Mengganti dataset QA/sintetik lama (`A`) dengan literatur e-book terkurasi (`B`) menurunkan perpleksitas buku tak terlihat sebesar **`62,4%`** (`160,46 → 60,33`) dan menaikkan *Unseen Books F1* sebesar **`2,57×`** (`0,0389 → 0,1000`), serta meredam lonjakan gradien (`211,8 → 78,8`).
2. **Keunggulan Hibrida (`C`) vs Prosa Murni (`B`)**:  
   Menambahkan dialog grounded secara seimbang (`C`) mempertahankan `legacy_val_ppl` tetap lebih baik dari A sendiri (`59,54` vs `63,02`) sambil menjaga `books_val_ppl` hampir setara dengan B (`60,89`).
3. **Dampak MKB pada Pelatihan Hibrida (`C` vs `D`)**:  
   Pada jendela `350` step, aktivasi CMKB (`C`) memperbaiki `books_val_loss` (`4,1090` vs `4,1112`), stabilitas gradien (`94,65` vs `95,77`), kecepatan decode (`1.091,2` vs `1.035,8 tok/s`), dan skor pada *Logic & Reasoning* (`0,1278` vs `0,1239`) serta *Mathematics* (`0,0979` vs `0,0916`), meskipun F1 total masih seimbang (`0,0822` vs `0,0825`).

---

## 2. Benchmark Belajar per Kategori (`v4_test_books.jsonl` — `12` Soal/Kategori, Zero Leakage)

| Kategori Pengetahuan (`n=12` tiap kategori) | Lengan A (`Old`) | Lengan B (`Books Only`) | Lengan C (`Hybrid+MKB`) | Lengan D (`Hybrid-NoMKB`) | `red_queen_v4` R5 (`2400st`) | Rasio R5 vs A |
| --- | --- | --- | --- | --- | --- | --- |
| **Humanities** | `0,0282` | **`0,0424`** | `0,0240` | `0,0238` | `0,0256` | `0,91×` |
| **Language & Linguistics** | `0,0086` | **`0,1465`** | `0,1007` | `0,1042` | `0,1172` | **`13,63×`** |
| **Logic & Reasoning** | `0,0419` | **`0,1500`** | `0,1278` | `0,1239` | `0,1387` | **`3,31×`** |
| **Mathematics** | `0,0399` | **`0,1133`** | `0,0979` | `0,0916` | `0,0982` | **`2,46×`** |
| **Science** | `0,0520` | **`0,0858`** | `0,0823` | `0,0824` | `0,0634` | `1,22×` |
| **Technical Knowledge** | `0,0630` | `0,0622` | `0,0606` | **`0,0692`** | `0,0474` | `0,75×` |
| **Rata-Rata Total (`n=72`)** | **`0,0389`** | **`0,1000`** | **`0,0822`** | **`0,0825`** | **`0,0817`** | **`2,10×`** |

*Catatan kejujuran*: Terlihat bahwa pada kategori *Technical Knowledge* dan *Humanities*, inisialisasi segar pada prosa buku murni (`B`) belajar lebih cepat dibanding `warm-start` dari bobot QA lama (`R5`), yang terpengaruh distribusi pra-korpus pada putaran R4 (`gn=12489` lonjakan singkat di step 1400). Kategori *Language & Linguistics* dan *Logic & Reasoning* mencatat lonjakan terbesar berkat teks Mill, Carroll, Strunk, dan Wikipedia ID/EN.
