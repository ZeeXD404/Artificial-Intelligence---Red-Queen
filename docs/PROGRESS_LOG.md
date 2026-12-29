# PROGRESS_LOG — Catatan Eksperimen & Progres

> File ini menyimpan riwayat jujur semua langkah, temuan toolchain, angka hasil uji (baik berhasil maupun gagal), dan langkah berikutnya.

---

## Status Saat Ini
- **Fase:** Fase 4 — Engine Rust Multi-Thread Byte-Level BPE + Hybrid DeltaNet + Causal Attn (RoPE) + MKB Teruji di 10.71 MB Korpus Multibahasa (ID Formal + Gaul/Slang + EN)
- **Implementasi terverifikasi:**
  - `/core/src/lib.rs` & `/core/src/bin/mkb_core.rs` (MKB-1..MKB-4, AVX2 Harley-Seal + POPCNT + Prefix-free Huffman + Factorized Subspace + VSA `XOR` binding/bundling)
  - `/core/src/bin/neural_lab.rs` (Transformer, Gated DeltaNet BPTT, Hybrid, Hybrid+MKB STE 64-bit, finite-difference gradient check)
  - `/core/src/bin/mkb_lm.rs` (Checkpoint v1 Word `101K`, `data/checkpoints/hybrid_mkb_lm.bin`)
  - `/core/src/bin/mkb_bpe_lm.rs` (Checkpoint v2 Byte-BPE `363.6K`, `data/checkpoints/hybrid_mkb_bpe.bin`, `0 <unk>`, multi-threaded `std::thread::scope`, `--resume`)
  - `/scripts/prepare_corpus.py` & `/data/corpus_manifest.json` (`10.71 MB`, `47,850` baris unik, split train/val disjoint terstratifikasi)
  - `/data/lab_results.json` & `/data/bpe_train_combined.json`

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
| 2026-12-29 | `LM-CHAT-R2` | `mkb_lm` v1 Word (101K params, 2L, DeltaNet+Attn+MKB 64-bit) di `corpus_id.txt` (148/16), 45 epoch | 42 | Ukuran, tok/s, train/val loss, PPL | `404.9 KB` FP32 (`~49.4 KB` Q4), `210–664 tok/s`, train `0.5311` / val `7.7530` (**PPL `2328.63`** — *overfit*); `<unk>` di kata asing | TRAINED |
| 2026-12-29 | `BPE-GC` | `mkb_bpe_lm --grad-check` (DeltaNet, Attn+RoPE, SwiGLU, RMSNorm, MKB, weight-tied emb) | 123 | `max_rel_err` (`f32`, `eps=1e-2`) | `2.09e-6` (`wv`) – `2.53e-3` (`wo`); Byte-BPE roundtrip UTF-8/emoji PASS (**`0 <unk>`**) | PASS |
| 2026-12-29 | `BPE-R1..R3` | Pretrain `mkb_bpe_lm` (363,621 params, 3L `d=96`, V=768, `seq=64`) di `corpus_train.txt` (`10.71 MB`, `4.43M` tok) | 2026–2029 | Step `1→1900` (`973K` tok), `val`, `tok/s` | `val` **`6.945 → 3.433`** (`ppl 1038.4 → 31.0`), `4,211 train tok/s` di 4 vCPU Rust | TRAINED |
| 2026-12-29 | `BPE-R4-ABLT` | SFT murni `corpus_conv_ft.txt` (`prompt_wt=0.20`) | 2030 | `id_f` vs `id_s` | `id_formal` membaik (`3.381→3.288`) tapi `id_slang` *forgetting* (`3.957→4.425`) karena prose slang keluar dari split | DIAGNOSED |
| 2026-12-29 | `BPE-R4..R6` | Lanjutan `corpus_train.txt` (semua domain + `prompt_wt=0.30`), total `3,500` step (`1.79M` tok) | 2031–2033 | Eval 48-win terstratifikasi, BPB, MKB balance | **`val=3.3221` (`PPL=27.72`, `1.981 BPB`)** · `id_f=3.2716 (26.35)` · `id_s=3.7949 (44.47)` · `en=3.3136 (27.48)` · `bal=0.467` · `1.46 MB` FP32 (`184 KB` Q4) · `82–206 tok/s` decode | BEST |

---

## Sumber Korpus Eksternal Nyata (`data/corpus_manifest.json`)
- **Indonesia Formal & Percakapan (`19,704` baris latih):** `FreedomIntelligence/alpaca-gpt4-indonesian` (`14,000`), `Ichsan2895/OASST_Top1_Indonesian` ID (`3,503`), `IndoNLP/indonlu facqa_qa-factoid-itb` (`2,225`), `data/corpus_id.txt` (`164`, ×2 di train).
- **Indonesia Gaul/Slang & Kolokial (`21,591` baris latih):** `nasalsabila/kamus-alay` (`1,601` pasangan slang→formal + `3,759` konteks), `IndoNLP/indonlu smsa_doc-sentiment-prosa` (`10,963`), `emot_emotion-twitter` (`3,495`), `hoasa_absa-airy` (`2,093`).
- **Inggris (`6,555` baris latih):** `OASST_Top1_Indonesian` EN (`2,197`), `yahma/alpaca-cleaned` slice (`2,274`), `roneneldan/TinyStories` slice (`604`), `karpathy/tinyshakespeare` (`1,800`).
- **Validasi Terstratifikasi Disjoint (`976` baris, `226 KB`):** `val_id_formal` (`336`), `val_id_slang` (`320`), `val_en` (`320`).

---

## Catatan Jujur & Batas Fisik CPU
- **Yang sudah terbukti nyata (tanpa template / tanpa API luar):** `0 <unk>` di semua bahasa/slang/emoji UTF-8, `val PPL` turun **`37.5×`** (`1038.4 → 27.7`), model memisahkan bahasa Indonesia vs Inggris dari bobot neural dan menangkap pola sintaksis percakapan (contoh: *`"bgthi itu bahasa gaul dari toko."`* untuk tanya-jawab kamus gaul).
- **Yang BELUM tercapai (jujur):** Model `364K` parameter yang baru melihat `1.79M` token (`~0.4` epoch) **belum fasih dan masih berhalusinasi fakta** (contoh: *`"Jelaskan apa itu kecerdasan buatan." → "Saya adalah puisi."`*, *`"Apa itu MKB?" → "Saya berdampak Mailion."`*).
- **Akar penyebab fisik:** Hukum skala Chinchilla — percakapan faktual terbuka yang luwes membutuhkan model `~50M–1B+` parameter dan `1B–100B+` token di GPU, jauh di luar batas daya 4 vCPU container (`~3.8K train tok/s`).
- **STE Gradient Check (`hybrid_mkb`)**: Galat finite-difference `~0.017–0.060` pada fungsi diskrit `sign(z)` memang *diharapkan*; semua jalur kontinu (`transformer`, `deltanet`, `hybrid` di `neural_lab` `< 1e-10`; `mkb_bpe_lm` tanpa STE `2.09e-6 .. 2.53e-3`) lulus presisi.
