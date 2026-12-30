# RED QUEEN V4 — ARSITEKTUR DATASET & TAKSONOMI 6 KATEGORI

Tanggal laporan: 2026-12-30  
Status implementasi: **`VERIFIED`**  
Berkas terkait: `scripts/v4_ebook_pipeline.py`, `data/v4_corpus/splits/*`, `data/v4_corpus/manifests/splits_manifest.json`.

---

## 1. Tujuan Rekonstruksi Arsitektur Dataset

Dataset lama Red Queen V3/awal V4 (lihat `docs/V4_DATASET_AUDIT.md`) memiliki ketimpangan berat ke QA pendek (`avg_chars` ~220–272), template *slang* (`6,2%` di `corpus_conv_ft.txt`), boilerplate AI (`166` kemunculan), kebocoran *user-prompt* ke set validasi (`127–385` baris), dan aritmetika sintetik (`33,3%` pada `rq_train_v5.txt`).

Arsitektur V4 memisahkan pembelajaran menjadi dua representasi pelengkap tanpa mengorbankan memori atau kompatibilitas tokenizer (`byte-bpe-digits`, `vocab = 1024` dari `red_queen_v3.bin`):

1. **Format Prosa Ekspositori Berbasis Buku (`<doc> ... </hdr> ... <eos>`)**:
   ```text
   <doc> [EN | Humanities | The Nicomachean Ethics | BOOK X] </hdr> The _Ethics_ of Aristotle ... <eos>
   ```
   - `encode_train_line_scaled` menghitung panjang token hingga penutup `</hdr>` sebagai `loss_start`, sehingga model belajar memprediksi aliran argumen, sintaksis panjang, definisi ilmiah, dan struktur bab dari isi buku tanpa menghafal tag pembuka.
2. **Format Grounded & Dialog (`<mem> ... </mem> <usr> ... <bot> ... <eos>`)**:
   - Mempertahankan kemampuan dialog tanya-jawab, `<idk>` *abstention*, *copy-pointer* kontekstual, dan memori kerja `<mem>` untuk menjawab pertanyaan berbasis bukti tanpa template atau heuristik jawaban.

---

## 2. Taksonomi Enam Kategori Terstruktur

Seluruh `28.982` *chunk* terverifikasi dipetakan ke 6 kategori domain utama dan subkategori terstruktur:

| Kode | Kategori | Cakupan Subtopik & Contoh Sumber | Target Pembelajaran |
| --- | --- | --- | --- |
| **A** | **Language & Linguistics** | Tata bahasa ID/EN, sintaksis, semantik, morfologi, gaya penulisan (*Elements of Style*, artikel linguistik Wikipedia ID/EN, *English in Use*). | Struktur kalimat formal & komposisi paragraf dwibahasa. |
| **B** | **Mathematics** | Kalkulus (*Calculus Made Easy*, Wikibooks Calculus), aljabar linear, teori bilangan, himpunan (*Discrete Math*), probabilitas, pembuktian. | Penalaran simbolik, definisi formal, langkah pembuktian. |
| **C** | **Science** | Fisika (*Opticks*, *Relativity*, *Treatise on Light*), kimia (*Chemical History of a Candle*), biologi (*Origin of Species*), astronomi, metode ilmiah. | Hubungan sebab-akibat fisis, observasi empiris, mekanisme alam. |
| **D** | **Logic & Reasoning** | Deduksi, induksi (*System of Logic* J.S. Mill), logika simbolik (*Symbolic Logic* Carroll), silogisme, *Discourse on Method*, abduksi & inferensi. | Transitivitas logika, syarat cukup/perlu, konsistensi argumen. |
| **E** | **Humanities** | Filsafat (*The Republic*, *Nicomachean Ethics*, *Problems of Philosophy*, Locke), ekonomi (*Wealth of Nations*), sejarah, sosiologi, psikologi. | Pemikiran kritis, analisis konseptual, wacana abstrak. |
| **F** | **Technical Knowledge** | Mesin & komputasi (*Economy of Machinery* Babbage), algoritma, struktur data (array, stack, tree, hash, graph), OS, kriptografi, rekayasa perangkat lunak. | Pemodelan sistem, kompleksitas, arsitektur perangkat lunak. |

---

## 3. Strategi Split Anti-Kebocoran (*Document-Group Disjoint*)

Untuk memastikan **0 kebocoran pengetahuan lintas split** (*zero document leakage*), pembagian `80% / 10% / 10%` dilakukan berdasarkan **`work_group`** (keseluruhan buku/karya), **bukan** per baris atau per paragraf acak:

- **Train (`94` *work_group*)**: Menghasilkan `v4_train_books.txt` (`7.278` baris prosa buku terpilih) dan `v4_train_hybrid.txt` (`11.978` baris: prosa buku + dialog grounded terpilih).
- **Validation (`15` *work_group*)**: Menghasilkan `v4_val_books.txt` (`300` baris prosa dari karya terpisah seperti *A System of Logic*, *Opticks*, *Wealth of Nations*, *Software Engineering*).
- **Test (`15` *work_group*)**: Menghasilkan `v4_test_books.jsonl` (`72` pertanyaan evaluasi tertutup — tepat `12` soal per kategori × `6` kategori; `37 EN` + `35 ID`) dari karya yang tidak pernah muncul di train maupun val (seperti Locke *Human Understanding*, *Discrete Mathematics/Set Theory*, *English in Use*).
- **Hasil Verifikasi Overlap (`splits_manifest.json`)**: `leakage_verified_doc_overlap = 0`.
- **Isolasi Ekstraksi CMKB**: Triple (`1.731`) dan fakta (`21.405`) yang diekstrak ke `v4_curated_knowledge.cmkb` **hanya** berasal dari *work_group* split `train` (`0` dokumen val/test masuk ke CMKB).
