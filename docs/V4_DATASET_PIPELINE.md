# RED QUEEN V4 — PIPELINE EKSTRAKSI, PEMBERSIHAN & KARANTINA

Tanggal laporan: 2026-12-30  
Status implementasi: **`VERIFIED`**  
Skrip pipeline deterministik: `scripts/v4_ebook_pipeline.py` (seed `20261230`, runtime end-to-end `56,27` detik).

---

## 1. Alur Tahapan Pipeline (`v4_ebook_pipeline.py`)

Pipeline dijalankan secara *idempotent* dengan *caching* lokal di `data/v4_corpus/raw/` dan menulis seluruh keluaran terstruktur ke `data/v4_corpus/`:

```text
[1. Multi-Format Ingestion]
   ├── Project Gutenberg (EPUB ZIP XML, HTML strip, TXT header/footer Gutenberg removal)
   ├── Wikibooks & Wikipedia ID/EN (MediaWiki Action API + throttling + JSON cache)
   ├── arXiv Open Access (OAI/Atom XML feed parser)
   ├── Pure-Python PDF Extractor (/FlateDecode zlib stream verifier)
   └── QC Adversarial Stress Probes (4 fixture uji korup, lisensi ilegal, spam, kosong)
          │
          ▼
[2. License & Provenance Gate]
   ├── Tolak lisensi non-terbuka ("All Rights Reserved (Rejected)") -> quarantine
   └── Catat SHA-256 mentah + URL + lisensi ke license_manifest.json & source_provenance_manifest.json
          │
          ▼
[3. Boilerplate Cleaning, Segmentasi & Chunking]
   ├── Hapus header/footer Gutenberg, nomor halaman yatim, navigasi wiki, referensi berulang
   ├── Segmentasi batas kalimat (min_chunk_chars=110, max_chunk_chars=620)
   └── Pertahankan konteks judul karya & bab/subbab pada setiap chunk
          │
          ▼
[4. Quality Gate, Shingle Deduplication & Quarantine]
   ├── Exact SHA-256 deduplication
   ├── Near-duplicate 5-shingle inverted index Jaccard >= 0.78 (kompleksitas O(1) per shingle)
   ├── Cek rasio karakter non-alfabet (> 0.42), noise OCR, pengulangan kata (> 0.48), fragmen putus
   └── Simpan chunk ditolak beserta alasan eksak ke data/v4_corpus/quarantine/
          │
          ▼
[5. Document-Group Disjoint Splitting & CMKB Extraction]
   ├── Split train (94 work_groups) / val (15 work_groups) / test (15 work_groups), overlap = 0
   ├── Ekstrak relasi taksonomi/kausal (canonical is_a & menyebabkan) HANYA dari train
   └── Bangun v4_train_books.txt, v4_train_hybrid.txt, v4_val_books.txt, v4_test_books.jsonl
```

---

## 2. Parameter Prapemrosesan Deterministik (`preprocess_config.json`)

| Parameter | Nilai | Tujuan |
| --- | --- | --- |
| `seed` | `20261230` | Penjadwalan sampling & pembagian split yang sepenuhnya dapat direproduksi. |
| `min_doc_chars` | `400` | Menolak dokumen rintisan atau halaman kosong. |
| `min_chunk_chars` | `110` | Mencegah fragmen tanpa konteks menjadi contoh latih utama. |
| `max_chunk_chars` | `620` | Sesuai batas jendela `seq_len = 160` token byte-BPE Red Queen V4. |
| `near_dup_shingle_k` | `5` | Panjang 5-gram kata untuk indeks *inverted shingle*. |
| `near_dup_jaccard_threshold` | `0.78` | Ambang deteksi duplikat dekat lintas bagian bab atau artikel. |
| `max_non_alpha_ratio` | `0.42` | Menyaring tabel simbol rusak / hasil OCR kacau. |
| `max_repeat_word_ratio` | `0.48` | Menyaring teks spam atau pengulangan mekanis. |
| `tokenizer_compat` | `byte-bpe-digits (1024)` | Kompatibel langsung dengan checkpoint `red_queen_v3.bin` dan `red_queen_v4.bin`. |

---

## 3. Perbaikan Bug Pipeline Selama Pengembangan

1. **Optimasi Deduplikasi `O(1)` Inverted Shingle**: Implementasi awal pembandingan Jaccard $O(N^2)$ melambat saat korpus melampaui puluhan ribu *chunk*; diganti dengan indeks terbalik `5-shingle` sehingga pemrosesan `30.488` kandidat *chunk* selesai dalam hitungan detik.
2. **Throttling & Caching MediaWiki API**: Pengambilan 89 halaman Wikipedia/Wikibooks diamankan dengan jeda permintaan dan penyimpanan cache mentah di `data/v4_corpus/raw/` sehingga *rerun* penuh selesai dalam `56,27` detik tanpa melebihi batas *rate limit*.
3. **Kanonisasi Relasi & Pembersihan Frasa Triple**: Pola bahasa Indonesia `"X adalah Y"` dikanonisasi menjadi `is_a` agar langsung terhubung dengan mesin inferensi transitif `CognitiveMkb`, serta ditambahkan filter `BAD_SUBJ_WORDS` & `TAIL_STOPS` untuk memangkas kata ganti/stopword pada subjek triple.
