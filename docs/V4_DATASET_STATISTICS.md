# RED QUEEN V4 — STATISTIK LENGKAP KORPUS & SPLIT

Tanggal laporan: 2026-12-30  
Status verifikasi: **`VERIFIED`**  
Sumber data: `data/v4_corpus/manifests/dataset_manifest.json` & `data/v4_corpus/manifests/splits_manifest.json`.

---

## 1. Statistik Global Korpus Kurasi V4

| Metrik | Nilai Terukur |
| --- | --- |
| Total sumber terverifikasi (`VERIFIED`) | **`136`** dokumen |
| Total sumber dikarantina (`QUARANTINED`) | **`4`** dokumen |
| Total *chunk* bersih lolos (*kept*) | **`28.982`** *chunk* |
| Total *chunk* dikarantina | **`1.506`** *chunk* |
| Total estimasi token Byte-BPE (`vocab=1024`) | **`3.981.191`** token |
| Ekstraksi triple terstruktur (khusus split *train*) | **`1.731`** triple (`1.351 is_a`, `380 menyebabkan`) |
| Ekstraksi fakta CMKB (khusus split *train*) | **`21.405`** kandidat fakta |
| Kebocoran *work_group* antar split (`train` $\cap$ `val` $\cap$ `test`) | **`0`** (`leakage_verified_doc_overlap: 0`) |

---

## 2. Distribusi per Kategori Pengetahuan (`28.982` Chunk)

| Kategori | Jumlah Chunk | Persentase Chunk | Estimasi Token BPE | Persentase Token | Rata-Rata Token/Chunk |
| --- | --- | --- | --- | --- | --- |
| **Humanities** | `11.714` | `40,42%` | `1.605.806` | `40,33%` | `137,1` |
| **Logic & Reasoning** | `6.428` | `22,18%` | `890.374` | `22,36%` | `138,5` |
| **Science** | `5.957` | `20,55%` | `820.980` | `20,62%` | `137,8` |
| **Technical Knowledge** | `2.539` | `8,76%` | `340.646` | `8,56%` | `134,2` |
| **Mathematics** | `1.606` | `5,54%` | `219.420` | `5,51%` | `136,6` |
| **Language & Linguistics** | `738` | `2,55%` | `103.965` | `2,61%` | `140,9` |
| **Total** | **`28.982`** | **`100,00%`** | **`3.981.191`** | **`100,00%`** | **`137,4`** |

---

## 3. Distribusi Bahasa & Format Sumber

| Bahasa | Jumlah Sumber (`140` total) | Chunk Lolos | Persentase Chunk | Estimasi Token BPE |
| --- | --- | --- | --- | --- |
| **Inggris (`en`)** | `80` dokumen | `26.111` | `90,09%` | `3.595.452` (`90,31%`) |
| **Indonesia (`id`)** | `60` dokumen | `2.871` | `9,91%` | `385.739` (`9,69%`) |

Distribusi format berkas mentah (`140` entri): `mediawiki_extract` (`89`), `xml_atom` (`30`), `txt` (`17`), `epub` (`2`), `html` (`1`), `pdf` (`1`).

---

## 4. Spesifikasi Berkas Split Resmi (`data/v4_corpus/splits/`)

| Berkas Split | Baris | Ukuran (Byte) | SHA-256 (Prefix) | Isi & Fungsi |
| --- | --- | --- | --- | --- |
| `v4_train_books.txt` | `7.278` | `3.987.381` | `3c12a974a1891c83...` | Prosa buku murni (`<doc>...</hdr>...<eos>`) dari 94 *work_group* train. |
| `v4_train_hybrid.txt` | `11.978` | `7.052.268` | `c0583652e0984426...` | Campuran seimbang prosa buku + dialog grounded (`<mem>/<usr>/<bot>`) khusus train. |
| `v4_val_books.txt` | `300` | `155.532` | `22cb416ceee58ff1...` | Validasi prosa murni dari `15` *work_group* terpisah. |
| `v4_test_books.jsonl` | `72` | `53.901` | `fd93b019c9b429a2...` | Uji tertutup tanpa kebocoran: `12` soal × `6` kategori (`37 EN`, `35 ID`) dari `15` *work_group* test. |
