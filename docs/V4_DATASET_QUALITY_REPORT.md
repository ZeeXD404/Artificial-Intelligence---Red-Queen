# RED QUEEN V4 — LAPORAN KUALITAS & KARANTINA DATA

Tanggal laporan: 2026-12-30  
Status verifikasi: **`VERIFIED`**  
Sumber data: `data/v4_corpus/manifests/quality_report.json` & `data/v4_corpus/quarantine/`.

---

## 1. Ringkasan Hasil Quality Gate

Dari total **`30.488`** kandidat *chunk* yang diekstrak dari `140` dokumen mentah (termasuk `4` probe stres *adversarial*):
- **Chunk Lolos (*Kept*)**: **`28.982`** (`95,06%`)
- **Chunk Dikarantina (*Quarantined*)**: **`1.506`** (`4,94%`)
- **Sumber Ditolak di Gerbang Awal**: **`4` / `4` probe stres** berhasil terdeteksi dan dikarantina seluruhnya (`0` kebocoran masuk ke korpus bersih).

---

## 2. Metrik Kualitas Rata-Rata Korpus Bersih (`28.982` Chunk)

| Dimensi Kualitas | Skor Rata-Rata (`0.0 – 1.0`) | Keterangan Pengukuran |
| --- | --- | --- |
| **Readability** | **`0,9390`** | Konsistensi panjang kalimat, tanda baca akhir kalimat, dan proporsi kata wajar. |
| **Information Density** | **`0,9355`** | Rasio leksikal bermakna terhadap stopword/pengisi kosong. |
| **Noise Integrity** | **`0,9479`** | Kebersihan dari simbol rusak, artefak HTML/Markdown, atau karakter kontrol. |
| **Source Credibility** | **`0,9451`** | Bobot sumber terkurasi (Gutenberg klasik, Wikibooks, Wikipedia, arXiv) + lisensi sah. |

---

## 3. Rincian Alasan Karantina (`1.506` Chunk)

Satu *chunk* dapat memicu lebih dari satu pelanggaran aturan kualitas secara bersamaan. Berikut frekuensi terukur setiap pemicu karantina:

| Kategori Pemicu Karantina | Jumlah Kejadian | Contoh Kasus Terdeteksi |
| --- | --- | --- |
| `empty_or_too_short` | `1.093` | Baris judul bab pendek, keterangan gambar (`"Fig. 1."`), kalimat tunggal < 110 karakter. |
| `fragment_without_context` | `911` | Potongan catatan kaki/daftar penerbit (`"MACMILLAN AND CO., Limited LONDON..."`). |
| `truncated_sentence_fragment` | `245` | Potongan kalimat yang terputus di tengah tanpa penutup gramatikal yang utuh. |
| `repetitive_or_spam_content` | `142` | Pengulangan token identik melebihi ambang (`ttr`/rasio pengulangan kata > 0,48). |
| `high_symbol_noise` | `93` | Rasio angka/tanda baca/simbol terisolasi melampaui batas wajar. |
| `ocr_or_corrupted_text_noise` | `83` | Teks korup seperti karakter pengganti acak dan hasil OCR patah. |
| `quality_threshold` | `55` | Skor komposit di bawah ambang batas minimal penerimaan. |
| `near_duplicate` | `10` | Kemiripan 5-shingle Jaccard $\ge 0,78$ terhadap *chunk* lain yang sudah tersimpan. |
| `exact_duplicate` | `6` | Hash SHA-256 identik 100%. |
| `language_mismatch` | `1` | Konten menyimpang dari label bahasa sumber yang dideklarasikan. |
| `invalid_or_missing_license` | `1` | Probe hak cipta tertutup (`All Rights Reserved (Rejected)`). |

---

## 4. Uji Coba Probe Stres (*Adversarial Quarantine Verification*)

Keempat probe stres yang disuntikkan ke pipeline berhasil diblokir **100% (`4/4 VERIFIED`)**:
1. `qc_probe_corrupt_ocr` -> diblokir oleh detektor noise OCR.
2. `qc_probe_bad_license` (`All Rights Reserved`) -> diblokir di gerbang lisensi sebelum masuk ke *cleaned chunks*.
3. `qc_probe_spam_repeat` -> diblokir oleh filter rasio pengulangan kata.
4. `qc_probe_empty` -> ditolak karena panjang dokumen < `min_doc_chars` (`400`).

---

## 5. Catatan Kejujuran (*Known Limitations*)

- Beberapa bagian pembuka edisi Project Gutenberg yang lolos panjang minimal (`> 110` karakter), seperti kata pengantar editor atau metadata terbitan di awal buku (`"Title: Calculus Made Easy..."`), tetap lolos sebagai *chunk* pertama/kedua jika kalimatnya bersih secara gramatikal.
- Ekstraktor triple heuristik berbasis pola leksikal masih menghasilkan sebagian kecil subjek frasa kondisional (mis. `if_y is_a whole_distance`) saat membaca narasi pembuktian matematika — lihat rincian lengkap di `docs/V4_MKB_KNOWLEDGE_INGESTION.md`.
