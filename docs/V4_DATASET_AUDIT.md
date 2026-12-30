# RED QUEEN V4 — AUDIT DATASET LAMA (`docs/V4_DATASET_AUDIT.md`)

Tanggal audit: 2026-12-30  
Snapshot backup tersimpan di: `data/backups/legacy_v3_snapshot/` (seluruh dataset lama dipertahankan utuh tanpa dihapus; metrik terukur di `data/backups/legacy_v3_snapshot/legacy_audit_metrics.json`).

## 1. Ringkasan Temuan Kritis

Audit empiris atas seluruh korpus pelatihan (`data/*.txt`, `data/*.jsonl`, `data/external/*`) membuktikan bahwa dataset Red Queen generasi v1–v3 memiliki kelemahan struktural mendasar:

1. **Dominasi format tanya-jawab pendek & template sintetis (`VERIFIED`)**: Pada `data/rq_train_v5.txt`, **`95,8%`** baris berformat `<usr>...<bot>`, **`26,6%`** merupakan template aritmetika sintetis (`berapa A + B?` / `satuan ... puluhan ...`), dan **`7,1%`** berupa template kamus gaul (`apa arti kata gaul X?`). Di `data/rq_train_v4.txt`, proporsi QA mencapai **`93,4%`** dengan **`26,1%`** template aritmetika.
2. **Duplikasi tinggi akibat pengulangan sampling (`VERIFIED`)**: Duplikasi ternormalisasi (*normalized line duplication*) pada `data/rq_train_v5.txt` mencapai **`30,3%`** (`27.268` unik dari `39.120` baris), pada `data/rq_train_v4.txt` **`19,3%`** (`61.776` unik dari `76.544` baris), dan pada `data/rq_train_v3.txt` **`14,1%`**.
3. **Kebocoran prompt `<usr>` antara training dan validation (`VERIFIED`)**:
   - `data/rq_train.txt`: `113` baris bocor penuh ternormalisasi dan `268` kecocokan prompt `<usr>` terhadap set validasi.
   - `data/corpus_id.txt`: `16` baris bocor penuh dan `22` kecocokan prompt `<usr>`.
   - `data/rq_train_v4.txt`: `1.203` kecocokan prompt `<usr>` (meski full-line overlap `0` karena perbedaan kolom `<mem>`/`<think>`).
   - `data/rq_train_v5.txt`: `691` kecocokan prompt `<usr>` terhadap set validasi.
4. **Ketidakjelasan lisensi & ketergantungan output LLM eksternal (`VERIFIED`)**: `66,7%` fakta di `data/rq_mkb_facts_v3.jsonl` (`21.624` dari `32.403`) berasal dari `alpaca_id` dan `alpaca_en` (hasil generasi model GPT-4 tanpa berkas lisensi eksplisit di repositori; berkas `alpaca_id.json` sendiri tidak ada lagi di `data/external/`). `tinystories_4mb.txt` dan `alpaca_en_4mb.json` juga terpotong mentah tepat di batas `4,0 MiB`.
5. **Ketiadaan literatur / buku teks ilmiah (`VERIFIED`)**: Hampir tidak ada teks ekspositori berstruktur (bab, subbab, definisi konsep, pembuktian matematika, metode ilmiah, filsafat, sejarah, ilmu komputer). Sebaliknya, terdapat ratusan ribu byte ulasan hotel (`hoasa_id.csv`), emosi tweet (`emot_id.csv`), dan prosa sentimen (`smsa_id.tsv`).

## 2. Tabel Audit Sumber & Berkas Dataset Lama

| Berkas | Ukuran | Baris / Item | Est. Token BPE | Duplikasi Norm | Komposisi Utama | Kebocoran vs Val (`full` / `<usr>`) | Asal / Lisensi | Status Audit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `data/rq_train_v5.txt` | `9,77 MB` | `39.120` | `~2,95M` | **`30,3%`** | `95,8%` QA, `26,6%` math, `7,1%` gaul | `0 / 691` | Turunan lokal script v5 | **`REPLACE`** |
| `data/rq_train_v4.txt` | `17,95 MB` | `76.544` | `~5,41M` | **`19,3%`** | `93,4%` QA, `26,1%` math, `8,8%` gaul | `0 / 1.203` | Turunan script v3 | **`REPLACE`** |
| `data/rq_train_v4_polish.txt` | `5,61 MB` | `20.855` | `~1,69M` | `15,3%` | `93,7%` QA, `17,4%` math | `0 / 423` | Turunan lokal | **`REPLACE`** |
| `data/rq_train_v3.txt` | `10,40 MB` | `49.966` | `~3,13M` | `14,1%` | `92,0%` QA, `21,1%` math | `0 / 876` | Turunan script v2 | **`REMOVE`** (arsip saja) |
| `data/rq_train_v2.txt` | `3,47 MB` | `18.573` | `~1,05M` | `7,7%` | `86,3%` QA, `22,9%` math | `0 / 114` | Turunan script v1 | **`REMOVE`** (arsip saja) |
| `data/rq_train.txt` | `3,14 MB` | `15.525` | `~946K` | `5,2%` | `83,6%` QA, `12,4%` math | **`113 / 268`** | Turunan script awal | **`REMOVE`** (bocor) |
| `data/corpus_train.txt` | `10,71 MB` | `47.850` | `~3,23M` | `0,3%` | `53,4%` QA campuran ID/EN | `0 / 127` | Campuran `external/*` | **`REPROCESS`** |
| `data/corpus_conv_ft.txt` | `7,00 MB` | `25.552` | `~2,11M` | `0,6%` | `100%` QA percakapan | `0 / 127` | Campuran `external/*` | **`REPROCESS`** |
| `data/corpus_id.txt` | `30,2 KB` | `164` | `~9,1K` | `0,0%` | `100%` QA inti ID | **`16 / 22`** | Lokal `corpus_id.txt` | **`REPROCESS`** (pisahkan dr val) |
| `data/rq_mkb_facts_v3.jsonl` | `8,49 MB` | `32.403` | `~2,56M` | `0,0%` | `66,7%` Alpaca, `13%` gaul, `6,1%` FacQA | `0 / 600` (*) | Campuran | **`REPROCESS`** + **`REVIEW_LICENSE`** |
| `data/rq_mkb_facts_v2.jsonl` | `3,90 MB` | `17.512` | `~1,18M` | `0,0%` | Subset awal v3 | `0 / 410` | Campuran | **`REMOVE`** (superseded) |
| `data/rq_mkb_facts.jsonl` | `977 KB` | `4.632` | `~295K` | `0,0%` | Subset awal v1 | `0 / 180` | Campuran | **`REMOVE`** (superseded) |
| `data/external/alpaca_en_4mb.json` | `4,19 MB` | `25.725` baris JSON | `~1,21M` | `52,1%` baris | Output sintetis GPT-4 (terpotong 4MB) | `0 / 0` | `yahma/alpaca-cleaned` (NC/ToS risk) | **`REVIEW_LICENSE`** / **`REPLACE`** |
| `data/external/oasst_id.csv` | `14,29 MB` | `65.596` | `~4,28M` | `14,1%` | Terjemahan OpenAssistant ID/EN | `0 / 0` | Apache-2.0 / CC-BY (perlu bersih & cek) | **`REPROCESS`** |
| `data/external/facqa_id.csv` | `2,07 MB` | `2.496` | `~628K` | `0,1%` | Tanya-jawab fakta berita ITB | `0 / 0` | IndoNLU (open academic) | **`REPROCESS`** (hanya bacaan faktual) |
| `data/external/kamus_alay.csv` | `3,09 MB` | `15.397` | `~931K` | `10,0%` | Pemetaan slang → formal Indonesia | `0 / 0` | `nasalsabila/kamus-alay` (MIT/CC) | **`REPROCESS`** (untuk leksikal, bukan spam LM) |
| `data/external/smsa_id.tsv` | `2,19 MB` | `11.000` | `~659K` | `0,6%` | Klasifikasi sentimen prosa ID | `0 / 0` | IndoNLU | **`REMOVE`** (bukan pengetahuan konseptual) |
| `data/external/emot_id.csv` | `675 KB` | `3.524` | `~203K` | `0,2%` | Tweet emosi Twitter | `0 / 0` | IndoNLU | **`REMOVE`** (noise media sosial) |
| `data/external/hoasa_id.csv` | `381 KB` | `2.284` | `~115K` | `0,7%` | Ulasan hotel Airy | `0 / 0` | IndoNLU | **`REMOVE`** (bukan pengetahuan ilmiah) |
| `data/external/tinystories_4mb.txt` | `4,19 MB` | `28.923` | `~1,26M` | `18,2%` | Cerita anak sintetis (terpotong 4MB) | `0 / 0` | TinyStories (MIT/sintetis) | **`REPLACE`** |
| `data/external/tinyshakespeare.txt` | `1,12 MB` | `32.777` | `~326K` | `21,8%` | Drama Shakespeare (Early Modern EN) | `0 / 0` | Public Domain | **`REPROCESS`** (kategori Literatur saja, porsi kecil) |
| `data/rq_val_grounded.jsonl` | `42,2 KB` | `184` | `~12,7K` | `0,0%` | Uji grounded QA + trap + CoT | — | Patokan v3/v4 | **`KEEP`** (beku/regresi) |
| `data/rq_val_lm.txt` | `80,7 KB` | `350` | `~24,3K` | `0,0%` | Uji LM perplexity v3/v4 | — | Patokan v3/v4 | **`KEEP`** (beku/regresi) |
| `data/rq_test_v4_holdout.jsonl` | `2,8 KB` | `19` | `~843` | `0,0%` | Uji holdout penalaran relasional V4 | — | Patokan v4 | **`KEEP`** (beku/regresi) |
| `data/corpus_val*.txt` | `452 KB` | `1.952` | `~136K` | `0,0%` | Uji val lintas domain v2 | — | Patokan v2 | **`KEEP`** (beku/regresi) |

(*) Pada `rq_mkb_facts_v3.jsonl`, kecocokan dengan `rq_val_grounded` sebagian disengaja untuk menguji mekanisme *retrieval* `<mem>`, namun untuk pelatihan LM neural hal ini tidak boleh bocor ke bobot neural saat evaluasi kemampuan generalisasi tanpa memori.

## 3. Kesimpulan & Rencana Rekonstruksi V4

Dataset pelatihan lama **tidak layak** dijadikan fondasi evolusi kognitif Red Queen V4 karena terlalu dangkal, repetitif (`19–30%`), penuh template aritmetika/slang, mengandung kebocoran `<usr>`, dan minim pengetahuan buku teks. Seluruh dataset lama dibiarkan utuh di disk sebagai arsip/baseline pembanding (`Ablasi A`), sementara korpus **Red Queen V4 Master Knowledge Corpus** dibangun bersih dari e-book & literatur legal berlisensi jelas (`Project Gutenberg Public Domain`, `Wikibooks CC BY-SA 4.0`, `Wikipedia Featured/Textbook Articles CC BY-SA 4.0`, `arXiv Open-Access Abstracts/Text`) lengkap dengan karantina QC, pemisahan dokumen tanpa kebocoran, dan ekstraksi graf konsep ke **CMKB v1**.
