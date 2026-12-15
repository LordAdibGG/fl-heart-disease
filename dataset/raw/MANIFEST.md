# MANIFEST Dataset Mentah (UCI Heart Disease)

Dokumen ini mencatat asal-usul (*provenance*), integritas hash SHA-256, jumlah baris, 
dan verifikasi awal keempat berkas data mentah yang digunakan dalam proyek 
**Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID**.

> **Aturan Integritas:** Seluruh berkas di direktori `dataset/raw/` adalah berkas asli dari UCI 
> Machine Learning Repository dan **TIDAK BOLEH DIUBAH**.

## 1. Informasi Sumber
- **Nama Dataset:** Heart Disease (4 Institusi Medis, versi 14 atribut standar)
- **Repositori:** UCI Machine Learning Repository
- **Halaman Resmi:** https://archive.ics.uci.edu/dataset/45/heart+disease
- **DOI:** https://doi.org/10.24432/C52P4X
- **Lisensi:** CC BY 4.0
- **Tanggal Pencatatan / Unduh:** 2026-12-15
- **Sitasi Resmi:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.

## 2. Daftar Berkas Aktif (4 Client Federated — Versi 14 Atribut)

| Client | Institusi Medis | Nama Berkas | Ukuran (Byte) | Jumlah Baris | Validasi `num` (0–4) | SHA-256 |
|---|---|---|---:|---:|---|---|
| `cleveland` | Cleveland Clinic Foundation | `processed.cleveland.data` | 18461 | 303 | COCOK | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |
| `hungarian` | Hungarian Institute of Cardiology, Budapest | `reprocessed.hungarian.data` | 11058 | 294 | COCOK | `b699122ef9f81fd06363083ab2646bcb225a3775abe801edb81c3093c8f92819` |
| `switzerland` | University Hospital, Zurich, Switzerland | `processed.switzerland.data` | 4109 | 123 | COCOK | `834a405ccf5b66ab4056bb77794adc8df0b7125186454c0a1d002d33c6c3b314` |
| `va_long_beach` | V.A. Medical Center, Long Beach | `processed.va.data` | 6737 | 200 | COCOK | `e7c93d8d0d2acdadfa4c5e8de768e2191e7f618b952e29623f1f0d5949ff6b8f` |

**Total baris gabungan (4 institusi):** 920 baris.

## 3. Catatan Format & Audit Pemilihan Berkas
- **`processed.cleveland.data` (cleveland):** CSV tanpa header, pemisah koma, missing ditandai '?'.
- **`reprocessed.hungarian.data` (hungarian):** Teks tanpa header, pemisah spasi, missing ditandai '-9' (1 baris spasi kosong di akhir file diabaikan).
- **`processed.switzerland.data` (switzerland):** CSV tanpa header, pemisah koma, missing ditandai '?'.
- **`processed.va.data` (va_long_beach):** CSV tanpa header, pemisah koma, missing ditandai '?'.
- `processed.hungarian.data` (ukuran: 10263 byte, baris: 294, SHA-256: `d1ad108f785768cd3d7e82dc522e6f5a61eea93cccfb3a46ee8076f73fc3d796`) tersedia di arsip UCI, tetapi label `num` pada file tersebut hanya berisi nilai `0` (188 baris) dan `1` (106 baris) karena kelas 1–4 telah digabung. Sebaliknya, `reprocessed.hungarian.data` mempertahankan distribusi asli `num` 0–4 (188, 37, 26, 28, 15) yang 100% sesuai dokumentasi `heart-disease.names`.
- Arsip UCI juga memuat salinan 76 atribut (`cleveland.data`, `hungarian.data`, `switzerland.data`, `long-beach-va.data`). Sesuai praktik literatur standar dan berkas `WARNING` dari donor (David Aha) yang menyatakan `cleveland.data` versi 76 atribut sempat rusak, proyek ini menggunakan salinan resmi **14 atribut standar**.

## 4. Ucapan Terima Kasih kepada Peneliti Utama (Sesuai Permintaan Penyedia Dataset)
- Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest)
- William Steinbrunn, M.D. (University Hospital, Zurich)
- Matthias Pfisterer, M.D. (University Hospital, Basel)
- Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach dan Cleveland Clinic Foundation)
