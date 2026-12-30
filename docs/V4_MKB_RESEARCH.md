# RED QUEEN V4 — RISET MEMORI KODE BINER KOGNITIF (CMKB v1)

Tanggal laporan: 2026-12-30
Sumber utama: `core/src/cognitive_mkb.rs`, `data/rq_v4_migrate.json`, `data/rq_v4_mkb_bench.json`, `data/rq_v4_ablation.json`

## 1. Tujuan Redesign MKB

Pada generasi sebelumnya (`v3`), MKB terutama berfungsi sebagai pencarian fakta terindeks. Pada **Red Queen V4**, MKB ditingkatkan menjadi **CMKB v1 (`Cognitive Memory Kernel — Binary v1`)** agar dapat merepresentasikan konsep dan relasi secara konsisten, membentuk pengetahuan turunan, menilai kepercayaan secara statistik, menangani kontradiksi serta pengecualian, dan terhubung langsung ke neural core melalui proyeksi dua arah.

## 2. Desain Representasi 1024-bit

| Properti | Status | Keterangan & Bukti |
| --- | --- | --- |
| Encoding 4-subruang 1024-bit (`concept`, `relation`, `context`, `binding`) | `VERIFIED` | Diuji dalam `cargo test --lib` (`4/4` lulus) dan `red_queen_v4 --mode self-test` |
| VSA `XOR` Triple Binding & Involution (`A ⊕ B ⊕ B = A`) | `VERIFIED` | `vsa_involution: true` |
| Weighted bundling & unbinding pada `k` item superposisi | `VERIFIED` | `k=1..13: 1,0000`, `k=21: 0,9992` pada 1024-bit |
| POPCNT SIMD AVX2 vs skalar bit-per-bit | `VERIFIED` | `9,63 ns` vs `485,96 ns` per 1024-bit (`50,47x`), `parity_sink_match: true`, `avx2_mismatches: 0` |
| Pengkodean faktual ke `128 B/fakta` | `VERIFIED` | `32.362` fakta = `4.157.824 B` vektor biner mentah |

### Kurva Kapasitas VSA Unbinding (1024-bit)

Dari `data/rq_v4_mkb_bench.json`:

| Jumlah item terikat (`k`) | Akurasi Unbinding |
| --- | --- |
| `1` | `1,0000` |
| `3` | `1,0000` |
| `5` | `1,0000` |
| `9` | `1,0000` |
| `13` | `1,0000` |
| `21` | `0,9992` |

## 3. Penguatan Pengetahuan, Kontradiksi & Anti-Spam

CMKB v1 **tidak** menganggap pengulangan frekuensi sebagai kebenaran. Setiap relasi menyimpan parameter bukti Beta-Bernoulli (`evidence_weight`, `contradiction_weight`) dan daftar **sumber independen** (`support_sources`).

| Mekanisme | Status | Bukti Pengukuran |
| --- | --- | --- |
| Anti-spam 100× pengulangan dari satu sumber | `VERIFIED` | `spam_100x_rejected: 100`, `truth_preserved_under_spam: true`, `truth_posterior_confidence: 0,7018` |
| Koreksi fungsional (`functional_rels` termasuk `status_orbit`) | `VERIFIED` | `functional_correction_ok: true`, `correction_plasticity: 1,0000` |
| Perbaikan bug reaktivasi edge yang sudah ditekan | `VERIFIED` | `was_suppressed = !e.active && e.contradiction_weight > e.evidence_weight` mencegah pengulangan spam menghidupkan kembali fakta salah |
| Konsolidasi & pemangkasan relasi lemah | `VERIFIED` | `consolidation_pruned_weak: 20`, `consolidation_prototypes_built: 30` |

## 4. Pembentukan Pengetahuan, Multi-Hop & Pengecualian

| Uji Kognitif | Status | Hasil |
| --- | --- | --- |
| Multi-hop inheritance & transitivitas (`is_a` chain) | `VERIFIED` | `15/15` (`1,0000`) |
| Exception override (mis. `penguin` sebagai `burung`, namun `!penguin:bisa:terbang`) | `VERIFIED` | `1,0000`, trace menampilkan prefiks negasi `!penguin:bisa:terbang` |
| Rantai kausal (`causal_chain`) | `VERIFIED` | `1,0000` |
| Holdout CMKB entailment (`data/rq_test_v4_holdout.jsonl`) | `VERIFIED` | `11/11` kasus relasional terjawab benar oleh CMKB |
| Uji tabrakan aritmetika/angka palsu (`40` probe) | `VERIFIED` | `spurious_math_collisions_40: 0` |
| Probe pencarian fakta tekstual bebas (`5` probe) | `EXPERIMENTAL` | `4/5` hit (`fact_retrieval_ms_per_query: 2,03 ms`) |

Catatan jujur: satu probe fakta tekstual meleset pada pencarian terbuka (`4/5`), dan latensi `2,03 ms/query` pada `32.362` fakta masih dapat ditekan lagi dengan indeks hierarkis/LSH terstruktur.

## 5. Migrasi Pengetahuan V3 → CMKB V1

Dari `data/rq_v4_migrate.json`:
- Sumber: `data/rq_mkb_facts_v3.jsonl` (`8.490.992 B`).
- Tujuan: `data/rq_v4_knowledge.cmkb` (`12.213.317 B`).
- Fakta termigrasi: `32.362` (duplikat dilewati: `41`).
- Graf ontologi dasar: `37` edge aktif, `54` konsep, `30` prototipe.
- Waktu migrasi end-to-end: `2.551,10 ms`.
- Integritas muat ulang biner: `roundtrip_checksum_ok: true`.

## 6. Apakah Integrasi CMKB Terbukti Membantu Neural?

Dari hasil ablasi jujur 3-seed (`data/rq_v4_ablation.json`) **tanpa** shortcut polaritas:
- **YA secara terukur pada penalaran transitif**: `neural_plus_mkb_reasoning` mencapai `0,9583` dibanding `neural_only` `0,7917` (**`+16,66 poin`**).
- **YA pada efisiensi sampel rendah**: pada `25%` data (`0,5595` vs `0,5238`, `+3,57 poin`) dan `50%` data (`0,6310` vs `0,5714`, `+5,96 poin`).
- **YA pada retensi continual learning**: *forgetting* turun dari `0,5000` (`naive_finetune`) dan `0,4167` (`replay_ewc`) menjadi `0,2361` (`-52,8%`), sementara plastisitas koreksi naik dari `0,0000` ke `1,0000`.
- **BELUM pada akurasi keseluruhan data penuh (`100%`) untuk model pooling kecil (`d=24`)**: `neural_plus_mkb_reasoning` (`0,7143 ± 0,0179`) sedikit di bawah `neural_only` (`0,7262 ± 0,0103`), terutama akibat penurunan pada `novel_entity` (`0,6667` vs `0,7333`) karena noise *pooling* 64-bin dari vektor 1024-bit.

Temuan ini menjadi bukti empiris penting: CMKB sangat unggul sebagai lapisan penalaran relasional & retensi memori (`mkb_only` mencapai `1,0000` pada dunia tertutup), tetapi mekanisme penggabungan neural-ke-vektor biner perlu *gating* yang lebih tajam atau kapasitas pelatihan lebih panjang agar tidak mengganggu generalisasi entitas baru.
