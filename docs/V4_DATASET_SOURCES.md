# RED QUEEN V4 — SUMBER PENGETAHUAN & PROVENANCE LEGAL

Tanggal laporan: 2026-12-30  
Status verifikasi akuisisi & provenance: **`VERIFIED`**  
Manifest sumber lengkap: `data/v4_corpus/manifests/source_provenance_manifest.json` (`140` entri: `136 VERIFIED`, `4 QUARANTINED`), `data/v4_corpus/manifests/license_manifest.json`.

---

## 1. Kebijakan Legalitas & Filter Izin

Seluruh sumber diunduh dan diverifikasi secara eksplisit melalui daftar izin legal (`allowed_licenses`) di `preprocess_config.json`:
1. **`Public Domain (US)`**: E-book klasik terbitan pra-1929 dari **Project Gutenberg** (`16` buku penuh) + `1` fixture uji PDF & `1` probe korup yang tetap dikarantina.
2. **`CC BY-SA 4.0`**: **Wikibooks** (`19` bab buku teks terbuka berbahasa Inggris) dan **Wikipedia** (`70` artikel ensiklopedis terstruktur: Bahasa Indonesia & Inggris).
3. **`arXiv.org perpetual non-exclusive license`**: **30** metadata + abstrak makalah ilmiah open-access terbaru pada bidang logika formal, matematika komputasional, fisika, dan ilmu komputer (`OAI/Atom API`).
4. **`Synthetic Verification Fixture (Internal)`**: `1` berkas PDF FlateDecode internal untuk membuktikan ekstraktor PDF murni-Python (`zlib.decompress`) berjalan tanpa pustaka eksternal.
5. **Penolakan Keras (`All Rights Reserved (Rejected)`)**: Setiap sumber berhak cipta tertutup atau tanpa lisensi valid otomatis masuk karantina (`qc_probe_bad_license`) dan **tidak pernah masuk** ke berkas `train`/`val`/`test`/`CMKB`.

---

## 2. Daftar Lengkap E-Book Project Gutenberg (`VERIFIED` — 16 Buku Penuh)

| Doc ID | Judul Buku | Penulis | Kategori | Format Asli | Chunk Lolos | Est. Token BPE | Lisensi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pg33283` | *Calculus Made Easy* | Silvanus P. Thompson | Mathematics | `epub` | `847` | `116.902` | Public Domain (US) |
| `pg5827` | *The Problems of Philosophy* | Bertrand Russell | Humanities | `epub` | `543` | `73.401` | Public Domain (US) |
| `pg14474` | *The Chemical History of a Candle* | Michael Faraday | Science | `html` | `459` | `66.064` | Public Domain (US) |
| `pg33504` | *Opticks* | Isaac Newton | Science | `txt` | `1.199` | `165.864` | Public Domain (US) |
| `pg14725` | *Treatise on Light* | Christiaan Huygens | Science | `txt` | `470` | `61.961` | Public Domain (US) |
| `pg30155` | *Relativity: The Special and General Theory* | Albert Einstein | Science | `txt` | `403` | `54.115` | Public Domain (US) |
| `pg2009` | *On the Origin of Species* | Charles Darwin | Science | `txt` | `2.680` | `373.599` | Public Domain (US) |
| `pg28696` | *Symbolic Logic* | Lewis Carroll | Logic & Reasoning | `txt` | `500` | `78.062` | Public Domain (US) |
| `pg27942` | *A System of Logic, Ratiocinative and Inductive* | John Stuart Mill | Logic & Reasoning | `txt` | `5.272` | `716.280` | Public Domain (US) |
| `pg59` | *Discourse on the Method* | René Descartes | Logic & Reasoning | `txt` | `235` | `38.693` | Public Domain (US) |
| `pg8438` | *The Nicomachean Ethics* | Aristotle | Humanities | `txt` | `1.422` | `187.157` | Public Domain (US) |
| `pg1497` | *The Republic* | Plato | Humanities | `txt` | `2.455` | `351.750` | Public Domain (US) |
| `pg37134` | *The Elements of Style* | William Strunk Jr. | Language & Linguistics | `txt` | `161` | `24.350` | Public Domain (US) |
| `pg4238` | *On the Economy of Machinery and Manufactures* | Charles Babbage | Technical Knowledge | `txt` | `1.373` | `181.961` | Public Domain (US) |
| `pg3300` | *The Wealth of Nations* | Adam Smith | Humanities | `txt` | `4.873` | `664.664` | Public Domain (US) |
| `pg10615` | *An Essay Concerning Humane Understanding Vol 1* | John Locke | Humanities | `txt` | `1.791` | `243.635` | Public Domain (US) |

---

## 3. Sumber Terbuka Lainnya (`Wikibooks`, `Wikipedia ID/EN`, `arXiv`, `PDF Verifier`)

| Sumber | Jumlah Dokumen | Bahasa | Format Asli | Kategori Dominan | Lisensi | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **Wikibooks** | `19` modul | `en` | `mediawiki_extract` | Mathematics (`9`), Technical Knowledge (`8`), Logic (`1`), Linguistics (`1`) | CC BY-SA 4.0 | `VERIFIED` |
| **Wikipedia** | `70` artikel | `id` (`59`), `en` (`11`) | `mediawiki_extract` | Linguistics, Math, Science, Logic, Humanities, Technical | CC BY-SA 4.0 | `VERIFIED` |
| **arXiv Open Access** | `30` makalah | `en` | `xml_atom` | Logika formal, AI/matematika, sains | arXiv perpetual license | `VERIFIED` |
| **Internal PDF Verifier** | `1` dokumen | `en` | `pdf` (FlateDecode) | Mathematics | Internal Verification Fixture | `VERIFIED` |
| **QC Stress Probes** | `4` probe | `en`/`id` | `txt` | Uji korup OCR, hak cipta terlarang, spam, kosong | Campuran (ditolak/karantina) | `QUARANTINED` |

Total seluruh entri yang diproses pipeline: **`140` dokumen (`136 VERIFIED`, `4 QUARANTINED`)**. Daftar lengkap URL, *work_group*, hash SHA-256 mentah, serta jumlah token setiap dokumen tercatat permanen di `data/v4_corpus/manifests/source_provenance_manifest.json`.
