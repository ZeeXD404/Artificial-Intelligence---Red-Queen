# Red Queen V4.2 — Predictive Coding Equilibrium (PCE), Bahasa Indonesia Murni & Gaul, Zero-`<idk>`

## 1. Ringkasan Riset & Inspirasi Arsitektur

Berdasarkan riset langsung pada repository `ZeeXD404/Red-Queen-C-Project` (`PredictiveCodingNetwork`, `WorkingMemory` bergaya Go/NoGo, VSA, revisi hipotesis) serta literatur *latent recurrent reasoning* (Rao & Ballard 1999 *Predictive Coding*, O'Reilly & Frank 2006 *basal ganglia Go/NoGo gating*, Geiping et al. 2025 *recurrent depth*), **Red Queen V4.2 (`RQV5`)** menambahkan loop penalaran kortikal **Predictive Coding Equilibrium (PCE)** yang diikat bobotnya (*weight-tied*) tepat sebelum `rms_final`.

- **Format checkpoint**: `RQV5` (mundur-kompatibel penuh dengan `RQV4` dengan `pce_steps = 0`).
- **Mekanisme PCE**: Selama `K=2` iterasi ekuilibrium pada representasi tersembunyi `h`:
  - Prediksi sensorik/bawah-ke-atas: `p = tanh(W_pred * h + b_pred)`
  - Galat prediksi (*free energy*): `e = x_l0 - p`, diberi rugi bantu `pc_w * mean(e^2)` pada iterasi akhir
  - Pembaruan Go/NoGo bergerbang: `g = sigmoid(w_gate * h + u_gate * e + b_gate)`, `u = tanh(W_upd * h + W_err * e + b_upd)`, `h <- h + g * u`
- **Biaya parameter**: hanya `+49,792` bobot (`+7.6%`, dari `652,121` menjadi `701,913` parameter; ukuran fp32 `2.68 MiB`, estimasi Q4 `~377 KiB`, state dekode tetap `213 KiB`).
- **Copy-Pointer Regularization (`cp_reg`)**: penalti diferensiabel `cp_reg * p_copy^2` **hanya** pada contoh obrolan terbuka dengan `<mem>` kosong (`mkb_conf <= 0.25`) agar model menyusun kalimat Indonesia alami, bukan menyalin byte prompt mentah; sementara jalur membaca `<mem>` (CMKB maupun Wikipedia ID langsung) tetap bebas menyalin fakta.
- **Verifikasi matematis (`--mode self-test`)**:
  - `avx2_mismatches = 0`
  - `grad_ok = true` (`grad_max_rel_err = 2.568e-6`)
  - `lm_grad_ok = true` (`154` pengecekan central finite-difference mencakup seluruh 8 tensor PCE, `pc_loss`, `cp_reg_loss`, dan `tok_emb`; `max_abs_err = 9.046e-4`)
  - `decode_parity_max_diff = 7.451e-9`, `pce_parity_max_diff = 7.451e-9`

## 2. Rekonstruksi Korpus Bahasa Indonesia Murni (Zero-`<idk>`)

Seluruh baris `<idk>` (`4,880` baris) dan kebocoran evaluasi (`1,064` baris terhadap 7 berkas uji) dibuang dari `data/v4_corpus/splits/v4_2_id_curriculum.txt` (`28,694` baris, `6.14 MB`, `~1.53M` token BPE):
- `LorthGyu/indonesian-chat` (obrolan santai/campuran/formal multi-giliran; `75` percakapan ditahan untuk validasi `v4_2_val_id_chat.txt`)
- `dataset-rewriter/Synthetic-Persona-Chat-1k-casual-ID` (MIT, obrolan kasual berkontraksi)
- `LorthGyu/indonesian-slang-lexicon` (MIT, `520` istilah gaul + arti + contoh; `52` ditahan untuk validasi `v4_2_val_id_slang.txt`)
- `haryoa/indo-collex` (ACL-IJCNLP 2021) + `data/external/kamus_alay.csv`
- `Lyon28/kamus-besar-bahasa-indonesia` (Apache-2.0, `146,280` entri KBBI; dipilih `3,800` entri terbaik berisi contoh pemakaian)
- Wikipedia Indonesia lokal (`2,600` paragraf) + `facqa_id.csv` (`1,526` QA pemahaman bacaan `<mem>`) + QA & `<think>` penalaran dari `rq_train_v5.txt` (`4,248` baris `<think>`).

**Dataset yang sengaja ditolak**: `FreedomIntelligence/alpaca-gpt4-indonesian` karena hasil inspeksi langsung menunjukkan boilerplate robotik `"Sebagai AI..."`.

**Verifikasi pasca-rakit**: `post_verify_idk_hits = 0`, `post_verify_leak_hits = 0`.

## 3. Ablasi Ilmiah: `pce=0` vs `pce=2` (Budget, Seed, dan Korpus Sama Persis)

Seed `202642`, `d=128, L=3, heads=4, ffn=256, bs=8, seq=160, threads=4, cp_reg=0.06, lr=0.0028 -> 0.0007`:

| Metrik (Held-out) | `pce=0` (`652,121` param) | `pce=2` (`701,913` param, +7.6%) | Selisih |
|---|---:|---:|---:|
| Train loss (step 300) | 2.465 | **2.448** | -0.017 |
| Train loss (step 600) | 2.217 | **2.199** | -0.018 |
| Chat ID PPL (`vb_ppl`, step 300) | 58.52 | **56.75** | -1.77 (-3.0%) |
| Chat ID PPL (`vb_ppl`, step 600) | 45.81 | **42.70** | **-3.11 (-6.8%)** |
| Slang ID PPL (`vl_ppl`, step 600) | 2.52 | **2.48** | -0.04 (-1.6%) |
| Grounded F1 (`gF1`, step 300) | 0.120 | **0.175** | +0.055 (+45.8%) |
| Grounded F1 (`gF1`, step 600) | 0.323 | **0.356** | **+0.033 (+10.2%)** |
| Books Test F1 (`bF1`, step 600) | 0.043 | **0.044** | +0.001 |

**Kesimpulan ablasi**: Di seluruh metrik held-out yang diuji, loop Predictive Coding Equilibrium (`pce=2`) mengungguli baseline `pce=0` pada budget langkah dan seed yang identik, dengan jarak keunggulan chat PPL yang melebar dari step 300 (`-1.77`) ke step 600 (`-3.11`).

## 4. Kurva Training Iteratif V4.2 (Setiap 300 Langkah Diuji Obrolan Langsung)

| Round | Step | Total Tokens | Train Loss | Held-out Chat ID PPL (`vb_ppl`) | Held-out Slang PPL (`vl_ppl`) | Grounded F1 (`gF1`) | Books F1 (`bF1`) | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 300 | 226,393 | 2.448 | 56.75 | 2.58 | 0.175 | 0.042 | *BEST* |
| 2 | 600 | 454,862 | 2.199 | 42.70 | 2.48 | 0.356 | 0.044 | *BEST* |
| 3 | 900 | 680,426 | 2.250 | 40.87 | 2.45 | 0.371 | 0.052 | *BEST* |
| 4 | 1,200 | 909,814 | 2.263 | 35.80 | 2.59 | 0.394 | 0.047 | *BEST* |
| 5 | 1,500 | 1,137,650 | 1.958 | 33.23 | 2.41 | 0.396 | 0.060 | *BEST* |
| 6 | 1,800 | 1,363,443 | 1.959 | 30.89 | 2.46 | 0.384 | 0.068 | *BEST* |
| 7 | 2,100 | 1,592,585 | 2.079 | 29.31 | 2.41 | 0.400 | 0.058 | *BEST* |
| 8 | 2,400 | 1,817,355 | 2.082 | 31.39 | 2.44 | 0.410 | 0.086 | *BEST* |
| 9 | 2,700 | 2,048,394 | 1.953 | 29.75 | **2.15** | 0.407 | 0.074 | *BEST* |
| 10 | **3,000** | **2,272,451** | **1.909** | **28.04** | 2.23 | **0.415** | 0.064 | **Dipromosikan (`red_queen_v4.bin`)** |

Eksperimen lanjutan yang **juga** diuji secara jujur dan **tidak** dipromosikan:
- **Stage-2 Refinement (`rq4.2b-pce-702k-stage2`, korpus `v4_2b_id_clean.txt` tanpa `|` & boilerplate AI, step 3,600)**: `train=1.744`, `vl_ppl=2.20`, tetapi `vb_ppl=30.51` (lebih tinggi dari `28.04`) dan `gF1=0.405` (lebih rendah dari `0.415`) — indikasi *overfitting* ringan pada subset kasual kecil.
- **Kandidat `1.83M + PCE` (`d=192, L=4, heads=6, ffn=384, pce=2`, step 600)**: `vb_ppl=47.36`, `vl_ppl=2.45`, `gF1=0.274`, kecepatan `1,285 train_tok/s` (`2.6x` lebih lambat dari 702K). Belum dilatih cukup panjang sehingga belum mengalahkan `702K + PCE` step 3,000.

## 5. Pencarian Fakta Web Langsung (Wikipedia Indonesia — Tanpa LLM Eksternal)

Di `server.ts` (`/api/lab/chat` untuk `rq4`), jika CMKB lokal tidak menemukan fakta untuk pertanyaan faktual dan opsi **Cari Fakta Web (Wikipedia ID)** aktif, backend mengambil ringkasan resmi dari `https://id.wikipedia.org` (host tetap, timeout 4 detik, sanitasi teks polos maks. 280 karakter) lalu meneruskannya lewat `--mem-override` langsung ke model neural `red_queen_v4`. Sumber (`title` + `url` + kutipan ringkas) ditampilkan transparan di UI. Tidak ada API AI/LLM eksternal sama sekali.

## 6. Transkrip Jujur & Keterbatasan Nyata Saat Ini

Hasil uji langsung pada checkpoint aktif `red_queen_v4.bin` (`rq4.2-pce-702k`, step 3,000, tanpa template/heuristik):
- `"bre, lagi santuy apa nih? gw gabut banget wkwk"` -> `"anjir mahal banget sih, gw juga nih bikin nunggu gak ke sana jam 10 doang, gas aja bre."` (`cp=0.293`, gaya gaul sangat kena, namun koherensi topik masih melenceng ke `jam 10`).
- `"bro gw bingung nih temen gw tiba-tiba nge-ghosting, enaknya gimana ya?"` -> `"santai bre, gw udah nanti gym jam 8 malem gila sih. lu udah cek homestay gak"` (tidak memahami maksud `nge-ghosting`).
- `"apa sih artinya baper sama mager dalam bahasa gaul?"` -> `"Aku suka bermain game dan berenang sekali bisa bersenang-senang."` (bocor dari gaya terjemahan `persona_casual_chat`).
- `"berapa 14 + 27?"` -> `<think>satuan 1+7=1 u=1 c=0; puluhan 7+1+0=11</think> 117.` (masih salah membaca & menjumlahkan digit).
- `"jika semua mamalia bernapas dan kucing adalah mamalia, apakah kucing bernapas?"` -> `prov=composed`, namun teks keluaran masih tercampur fragmen copy-pointer (`"adalah mampu adalah partai masis..."`).
- `"siapa penemu lampu pijar?"` dengan `--mem-override` Wikipedia ID -> masih menghasilkan fragmen subword copy-pointer (`"Eprubang adalah penembangan lampu..."`) meskipun `meanCopyGate = 0.639`.

**Keterbatasan jujur dibanding manusia Indonesia / model GPT**:
1. **Belum setara** percakapan manusia Indonesia maupun model GPT besar. Tata bahasa dan kosakata gaul (`anjir`, `bre`, `gw`, `lu`, `santai aja`) sudah mulai natural dan `vb_ppl` turun separuh (`56.75 -> 28.04`), serta `gF1` naik di atas V4.1 (`0.3738 -> 0.415`), tetapi **pemahaman semantik mendalam, konsistensi topik, pembacaan `<mem>` panjang, dan penalaran `<think>` aritmetika/logika masih lemah**.
2. **Akar masalah**: 702K parameter dan `2.27M` token latih CPU (hanya ~3.2 token/parameter pada 10 ronde) serta variasi percakapan Indonesia asli yang masih terbatas (`863` percakapan unik `LorthGyu`).
3. **Langkah riset berikutnya yang nyata**: memperbesar korpus percakapan Indonesia asli (non-terjemahan, tanpa artefak `|`/`Aku suka`), memperbaiki mekanisme copy-pointer agar menyalin *rentang kata utuh* (bukan subword acak), serta melatih `1.83M+PCE` di GPU/komputasi lebih panjang dengan kurikulum `<think>` verbal dan bacaan `<mem>` kalimat penuh.
