# RED QUEEN V4 — INGESTION PENGETAHUAN LITERATUR KE CMKB 1024-BIT

Tanggal laporan: 2026-12-30  
Status implementasi & verifikasi: **`VERIFIED`**  
Artefak CMKB kurasi: `data/v4_corpus/v4_curated_knowledge.cmkb` (`1.626.318` B / `1,55 MiB`)  
Laporan mesin: `data/v4_corpus/reports/cmkb_ingestion_report.json` & `data/v4_corpus/reports/v4_cmkb_eval.json`.

---

## 1. Proses Ekstraksi & Ingesti (`--mode ingest-cmkb`)

Berbeda dari CMKB V3 warisan (`rq_v4_knowledge.cmkb`, `11,65 MiB`, berisi `32.362` baris fakta generik & sintetik), `v4_curated_knowledge.cmkb` dibangun dari nol di atas ontologi dasar (`54` konsep, `37` *edge* transitif & pengecualian) ditambah ekstraksi literatur khusus split **train** (`0` kebocoran *val/test*):

| Metrik Ingesti (`cmkb_ingestion_report.json`) | Nilai Terukur |
| --- | --- |
| Triple terstruktur diproses (`cmkb_extracted_triples.jsonl`) | `1.731` (`1.351 is_a`, `380 menyebabkan`) |
| Kandidat fakta diproses (`cmkb_extracted_facts.jsonl`) | `21.405` |
| Total konsep aktif (`total_concepts`) | **`3.123`** |
| Total prototipe biner (`total_prototypes`) | **`1.541`** |
| Total *edge* aktif (`active_edges`) | **`1.759`** (`9` duplikat digabungkan) |
| Fakta teringesti unik (`facts_ingested`) | **`1.318`** (`20.087` dilewati oleh dedup Hamming) |
| Ukuran total vektor biner murni (`binary_vector_bytes`) | **`990.848` B (`0,94 MiB`)** |
| Ukuran total berkas `.cmkb` (`dst_bytes`) | **`1.626.318` B (`1,55 MiB`)** |
| Kepadatan pengetahuan biner (`edges / MiB` vektor) | **`1.861,5` edge/MiB** (vs `9,3` di CMKB lama) |
| Waktu build + konsolidasi + verifikasi checksum | **`179,97 ms`** (RSS puncak `19.792 KiB`) |

---

## 2. Validasi Kognitif & Kecepatan AVX2 (`v4_cmkb_eval.json`)

| Uji Verifikasi CMKB | Hasil Terukur | Status |
| --- | --- | --- |
| Multi-hop entailment (`15/15` komposisi + pewarisan) | **`1,0000`** (`15 / 15`) | `VERIFIED` |
| Penimpaan pengecualian (`!penguin:bisa:terbang`) | **`1,0000`** | `VERIFIED` |
| Rantai kausalitas (`causal_chain_accuracy`) | **`1,0000`** | `VERIFIED` |
| Ketahanan anti-spam `100x` pengulangan tunggal | **`100 / 100` ditolak**, kebenaran terjaga (`conf 0,7018`) | `VERIFIED` |
| Koreksi fungsional & penguatan asosiasi (`functional_correction_ok`) | **`true`** | `VERIFIED` |
| Akurasi unbinding VSA 1024-bit ($K=1..21$ bundel) | `K=1..13: 1,0000`, `K=21: 0,9992` | `VERIFIED` |
| Benchmark POPCNT AVX2 vs skalar bit | **`9,69 ns`** vs `549,50 ns` (**`56,69×` lebih cepat**) | `VERIFIED` |
| Integritas *round-trip* biner + CRC checksum | **`true`** (`0` kolisi matematika palsu) | `VERIFIED` |
| Latensi rata-rata retrieval fakta per kueri | **`0,13 ms`** | `VERIFIED` |

---

## 3. Penemuan Penting & Batasan Jujur (*Honest Audit*)

1. **Mengapa `20.087` dari `21.405` Fakta Terdeduplikasi?**  
   Pipeline ekstraksi fakta sebelumnya mengisi field pertanyaan `"q"` seragam per bab (mis. `"summarize calculus made easy on calculus"`). Karena `ingest_fact` menyaring duplikasi berbasis kedekatan kode vektor `"q"`, hanya ~1–2 fakta per subjudul bab yang disimpan (`1.318` fakta unik). Menjadikan `"q"` lebih spesifik ke subbagian/konsep akan meningkatkan granularitas fakta di riset lanjutan.
2. **`fact_probe_hits: 0 / 5` pada `v4_cmkb_eval.json`**:  
   Kelima probe pada mode `mkb-eval` adalah pertanyaan V3 lama (*ibu kota Indonesia*, dll.) berbentuk fakta teks V3 yang memang sengaja tidak dimuat ulang ke `v4_curated_knowledge.cmkb` (sementara fakta struktur `indonesia:ibu_kota:jakarta` tetap ada pada ontologi inti sehingga uji obrolan langsung menemukan `triple_direct` dengan confidence `0,7500`).
3. **Kualitas Triple Regex Tanpa Parser Sintaksis**:  
   Ditemukan beberapa triple bising hasil pola regex leksikal pada buku matematika/Wikipedia (contoh: `obviously_1_minute:is_a:very_small_quantity`, `if_y:is_a:whole_distance`, `indonesia:menyebabkan:masalah`). Penggantian ekstraktor regex dengan parser ketergantungan (*dependency parser*) menjadi rekomendasi utama V4.1 agar tidak ada *edge* kondisional yang masuk sebagai taksonomi.
