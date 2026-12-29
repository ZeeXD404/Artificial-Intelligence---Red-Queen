# PROGRESS_LOG — Catatan Eksperimen & Progres

> File ini menyimpan riwayat jujur semua langkah, temuan toolchain, angka hasil uji (baik berhasil maupun gagal), dan langkah berikutnya.

---

## Status Saat Ini
- **Fase:** Fase 2 — Engine Rust MKB Core + Neural Ablation Selesai & Teruji (Round 1 → Round 2)
- **Implementasi terverifikasi:**
  - `/core/src/lib.rs` & `/core/src/bin/mkb_core.rs` (MKB-1..MKB-4, AVX2 Harley-Seal + POPCNT + Prefix-free Huffman + Factorized Subspace + VSA `XOR` binding/bundling)
  - `/core/src/bin/neural_lab.rs` (Transformer, Gated DeltaNet BPTT, Hybrid, Hybrid+MKB STE 64-bit, finite-difference gradient check)
  - `/data/lab_results.json` (kumpulan hasil nyata Round 1 & Round 2)

---

## Catatan Eksperimen (Hasil Nyata Terverifikasi)

| Tanggal | ID Eksperimen | Deskripsi | Seed | Metrik Utama | Hasil | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-29 | `MKB-R2` | `mkb_core` D=128..2048, vocab=128, trials=60 | 42 | SIMD AVX2 vs Scalar; Invariants; Lexical vs Semantic | AVX2 `29.2–33.1 GB/s` (~`63–72×` vs scalar); 7/7 invariants PASS; `KUCING`↔`CAT` lex=`0.833` vs sem=`0.094`, `KUCING`↔`KACANG` lex=`0.333` vs sem=`0.495` | PASS |
| 2026-12-29 | `THEORY-FIX` | Revisi rumus kapasitas VSA dari union-bound ke integral binomial Kanerva | 42 | Akurasi teori vs empiris (`D=256, k=24`) | Lama `0.021` vs empiris `0.512` → Baru **`0.540`** vs empiris `0.512` | REFINED |
| 2026-12-29 | `MQAR-R1` | Naive init (`α₀≈0.50`), 200 steps, 4 archs | 42 | `gcErr`, ID/OOD Acc | Transformer `0.408/0.325` (`4.65e-11`); DeltaNet `0.242/0.194` (`4.95e-11`); Hybrid `0.275/0.231` (`5.95e-11`); Hybrid+MKB `0.250/0.275` (STE `4.69e-2`) | BASELINE |
| 2026-12-29 | `MQAR-R2` | Refined init (`α₀≈0.88`), 360 steps, 64-bit MKB | 42 | `gcErr`, ID/OOD Acc, bit-balance | Transformer `0.467/0.331`; DeltaNet `0.442/0.356` (**+83.5% OOD**); Hybrid `0.425/0.344`; Hybrid+MKB loss `1.314`, OOD `0.356`, `bitBal=0.526` | REFINED |
| 2026-12-29 | `PARITY-R2` | State tracking (ID len=10 → OOD len=20), no `pos_emb` di DeltaNet | 42 | ID/OOD Acc & Loss | Transformer `0.583/0.555` (`0.564`); **DeltaNet `0.733/0.645` (`0.405`)**; Hybrid `0.652/0.574`; Hybrid+MKB `0.615/0.589` (`bitBal=0.462`) | PASS |
| 2026-12-29 | `LM-R2` | Bilingual micro-corpus next-word prediction (tanpa template), 240 steps | 42 | Loss, Acc, generated tokens | Semua 4 arsitektur mencapai loss `0.020–0.021`, acc `0.987`, `bitBal=0.500` | PASS |
| 2026-12-29 | `LM-CHAT-R2` | `mkb_lm` (101K params, weight-tied, DeltaNet+Attn+MKB 64-bit) di `corpus_id.txt` (148/16), 45 epoch | 42 | Ukuran, tok/s, train/val loss, PPL | `404.9 KB` FP32 (`~49.4 KB` Q4), `210–664 tok/s`, train `0.5311` / val `7.7530` (**PPL `2328.63`** — *overfitting* data kecil); multi-turn *in-domain* koheren, `<unk>` jujur gagal | TRAINED |

---

## Catatan Jujur & Langkah Berikutnya
- **STE Gradient Check (`hybrid_mkb`)**: Galat finite-difference `~0.017–0.060` memang *diharapkan* karena forward memakai fungsi tangga diskrit `sign(z)` sedangkan backward memakai *Straight-Through Estimator* `1.5·(1 - tanh²(1.5z))`. Tiga arsitektur kontinu (`transformer`, `deltanet`, `hybrid`) seluruhnya lulus **`< 1e-10`**.
- **Batas kefasihan bahasa lokal:** Lihat `/docs/ROADMAP_FLUENCY.md` — checkpoint lokal `101K` parameter sudah bisa berdialog multi-turn dalam domainnya secara murni neural (tanpa template/API luar), tetapi kefasihan bahasa terbuka membutuhkan tokenizer Byte-Level BPE, korpus miliaran token, dan pelatihan GPU sebelum dikuantisasi kembali ke CPU.
