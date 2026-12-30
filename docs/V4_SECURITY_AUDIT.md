# RED QUEEN V4 — AUDIT KEAMANAN

Tanggal laporan: 2026-12-30
Lingkup: `server.ts`, komponen frontend (`ChatView.tsx`, `DocsView.tsx`), binari Rust (`core/src/lib.rs`, `core/src/cognitive_mkb.rs`, `core/src/bin/red_queen_v4.rs`), dan penyimpanan checkpoint.

## 1. Ringkasan Temuan & Status Mitigasi

| Area / Risiko | Tingkat Awal | Mitigasi yang Diterapkan | Status |
| --- | --- | --- | --- |
| Eksposur header server & batas ukuran JSON | Rendah | `app.disable('x-powered-by')` dan `express.json({ limit: '256kb' })` | `VERIFIED` |
| Header keamanan respons HTTP | Rendah–Sedang | `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cross-Origin-Resource-Policy: same-origin` | `VERIFIED` |
| Perlindungan permintaan lintas-origin | Sedang | Pemeriksaan `Origin` vs `Host` di `server.ts` (mengembalikan HTTP `403` untuk origin asing tanpa memblokir embedding iframe preview) | `VERIFIED` |
| DoS / kelelahan CPU akibat subproses Rust paralel | Tinggi | Rate limiter *sliding-window* per-IP (`40` req / `60` dtk → HTTP `429`) + semafor subproses (`MAX_CONCURRENT_PROCS = 2` → HTTP `503`) | `IMPLEMENTED` |
| Sanitasi karakter kontrol & tag HTML pada prompt | Sedang | Fungsi `sanitizePromptText()` menghapus karakter kontrol ASCII (`0x00–0x1F`, `0x7F`), karakter `<` / `>`, memotong panjang maks `200` karakter | `IMPLEMENTED` |
| Eksekusi perintah shell & path traversal | Tinggi | Menggunakan `execFile` dengan array argumen tetap (tanpa shell string interpolation) dan `DOCS_ALLOWLIST` tertutup | `VERIFIED` |
| Kebocoran stack trace internal ke klien | Rendah–Sedang | Error internal dicatat ke `console.error`, klien hanya menerima pesan umum bahasa Indonesia | `IMPLEMENTED` |
| Kode `unsafe` di Rust SIMD | Sedang | Satu blok `unsafe` di `core/src/lib.rs` (`hamming_avx2_slice`), dijaga pemeriksaan `is_x86_feature_detected!("avx2") && a.len() >= 16` | `VERIFIED` |
| Integritas file biner pengetahuan `.cmkb` | Sedang | Checksum FNV-64 terverifikasi saat `save_bin`/`load_bin` (`roundtrip_checksum_ok: true`) | `VERIFIED` |
| Autentikasi pengguna / otorisasi multi-user | Sedang (lingkungan lokal) | Belum ada autentikasi karena aplikasi berjalan sebagai lab riset lokal pengguna tunggal | `BLOCKED` (di luar cakupan lokal) |

## 2. Verifikasi Keamanan Praktis

- **Tidak ada API key eksternal atau panggilan LLM pihak ketiga**: seluruh inferensi dieksekusi oleh binari lokal Rust di CPU.
- **Perlindungan file warisan**: file `red_queen_v3.bin`, `red_queen_v2.bin`, dan `hybrid_mkb_*.bin` tidak disentuh atau ditimpa oleh jalur `v4`.
- **Verifikasi HTTP langsung**: header keamanan (`nosniff`, `no-referrer`, tanpa `X-Powered-By`) dan penolakan `Origin` asing (`403`) diuji dengan `curl` ke `http://localhost:3000`.

## 3. Sisa Risiko yang Jujur

1. **Biaya *cold-start* subproses**: setiap panggilan `/api/lab/chat` masih menjalankan proses baru `red_queen_v4`, yang memuat `.bin` (`2,6 MB`) dan `.cmkb` (`12,2 MB`). Meskipun dilindungi semafor `2` proses konkuren, lonjakan permintaan lokal tetap berpotensi terkena `503`.
2. **Rate limiter berbasis memori proses**: map `rateBuckets` hanya berada di RAM proses Node.js tunggal dan tidak persisten lintas restart.
3. **Batas `unsafe` AVX2**: meski sudah teruji `0` mismatch terhadap implementasi skalar, audit memori formal (seperti Miri untuk jalur aman) belum dijalankan di mesin ini.
4. **Input JSONL migrasi / pelatihan lokal**: skrip pelatihan berasumsi file `data/*.jsonl` berasal dari repositori lokal terpercaya.
