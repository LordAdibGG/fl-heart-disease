# Kamus Data (*Data Dictionary*) — UCI Heart Disease (14 Atribut Standar)

Dokumen ini mendefinisikan 14 atribut standar dari dataset *Heart Disease* (UCI Machine Learning Repository; Janosi et al., 1989; DOI: https://doi.org/10.24432/C52P4X) beserta kolom target biner turunan (`target`) yang digunakan dalam proyek **Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID**.

Definisi medis mengacu langsung pada berkas dokumentasi resmi UCI `dataset/raw/heart-disease.names`.

---

## 1. Tabel Kamus Data (14 Atribut Asli + 1 Target Biner)

| No | Nama Kolom | Arti Medis Singkat | Tipe Data (Konseptual) | Rentang / Nilai Valid yang Dikenal | Satuan | Catatan Temuan Fase 2 (Data Mentah) |
|---:|---|---|---|---|---|---|
| 1 | `age` | Usia pasien saat pemeriksaan | Numerik (kontinu/diskrit) | Dewasa; pada dataset: `28`–`77` | Tahun | Lengkap (0% *missing*) di semua 4 *client*. Rata-rata berbeda antar RS (Hungarian 47,83 th vs VA Long Beach 59,35 th). |
| 2 | `sex` | Jenis kelamin biologis pasien | Biner | `0` = perempuan; `1` = laki-laki | Kode biner | Lengkap (0% *missing*) di semua 4 *client*. |
| 3 | `cp` | Tipe nyeri dada (*chest pain type*) | Kategorikal (nominal) | `1` = *typical angina*; `2` = *atypical angina*; `3` = *non-anginal pain*; `4` = *asymptomatic* | Kode kategori | Lengkap (0% *missing*) di semua 4 *client*; seluruh kode berada di `{1, 2, 3, 4}`. |
| 4 | `trestbps` | Tekanan darah sistolik saat istirahat ketika masuk rumah sakit (*resting blood pressure*) | Numerik (kontinu) | Fisiologis manusia hidup > 0 (umumnya ~70–250); pada data non-nol: `80`–`200` | mm Hg | *Missing* tinggi di VA Long Beach (28,00%). Ditemukan **1 nilai `0`** di VA Long Beach (mustahil secara fisiologis -> diverifikasi di Fase 4). |
| 5 | `chol` | Kadar kolesterol serum (*serum cholesterol*) | Numerik (kontinu) | Fisiologis manusia hidup > 0 (umumnya ~70–650); pada data non-nol: `85`–`603` | mg/dl | **Anomali besar:** 123/123 baris (100%) di Switzerland dan 49/200 baris (24,50%) di VA Long Beach bernilai `0` (indikasi *missing* terselubung -> diverifikasi di Fase 4). |
| 6 | `fbs` | Gula darah puasa > 120 mg/dl (*fasting blood sugar*) | Biner | `0` = salah (≤ 120 mg/dl); `1` = benar (> 120 mg/dl) | Kode biner (ambang mg/dl) | *Missing* 60,98% di Switzerland; rendah di *client* lain (0%–3,50%). |
| 7 | `restecg` | Hasil elektrokardiografi saat istirahat (*resting electrocardiographic results*) | Kategorikal (nominal) | `0` = normal; `1` = abnormalitas gelombang ST-T (inversi gelombang T dan/atau elevasi/depresi ST > 0,05 mV); `2` = hipertrofi ventrikel kiri (*probable/definite* menurut kriteria Estes) | Kode kategori | *Missing* sangat rendah (0%–0,81%); nilai unik valid di `{0, 1, 2}`. |
| 8 | `thalach` | Denyut jantung maksimum yang dicapai saat uji latih (*maximum heart rate achieved*) | Numerik (kontinu) | Fisiologis ~50–220; pada dataset: `60`–`202` | bpm (denyut/menit) | *Missing* 26,50% di VA Long Beach; ≤ 0,81% di *client* lain. |
| 9 | `exang` | Angina yang dipicu oleh latihan fisik (*exercise induced angina*) | Biner | `0` = tidak; `1` = ya | Kode biner | *Missing* 26,50% di VA Long Beach; ≤ 0,81% di *client* lain. |
| 10 | `oldpeak` | Depresi segmen ST yang dipicu latihan relatif terhadap kondisi istirahat | Numerik (kontinu) | Umumnya ≥ 0 hingga ~6,5; pada dataset: `-2.6` hingga `6.2` | mm (milimeter pada EKG) | *Missing* 28,00% di VA Long Beach, 4,88% di Switzerland. Ditemukan nilai negatif di Switzerland (`min = -2.6`) dan VA Long Beach (`min = -0.5`) -> akan diverifikasi di Fase 4. |
| 11 | `slope` | Kemiringan segmen ST pada puncak latihan (*slope of peak exercise ST segment*) | Kategorikal (ordinal/nominal) | `1` = *upsloping*; `2` = *flat*; `3` = *downsloping* | Kode kategori | *Missing* tinggi di Hungarian (64,63%) dan VA Long Beach (51,00%), sedang di Switzerland (13,82%), 0% di Cleveland. |
| 12 | `ca` | Jumlah pembuluh darah utama yang terwarnai fluoroskopi (*number of major vessels colored by fluoroscopy*) | Kategorikal / diskrit | `0`, `1`, `2`, `3` | Jumlah pembuluh darah | *Missing* sangat ekstrem di luar Cleveland: Hungarian 98,64%, Switzerland 95,93%, VA Long Beach 99,00% (vs Cleveland 1,32%). Ditemukan **1 nilai `9.0`** tidak valid di Hungarian -> dibersihkan di Fase 4. |
| 13 | `thal` | Hasil pemindaian talium (*thallium stress test*) | Kategorikal (nominal) | `3` = normal; `6` = *fixed defect*; `7` = *reversible defect* | Kode kategori | *Missing* tinggi di Hungarian (90,48%), VA Long Beach (83,00%), dan Switzerland (42,28%), dibanding Cleveland (0,66%). |
| 14 | `num` | Diagnosis penyakit jantung berdasarkan angiografi (*angiographic disease status*) — **target asli** | Target ordinal (0–4) | `0` = penyempitan diameter < 50% (tidak ada penyakit); `1`–`4` = penyempitan > 50% dengan tingkat keparahan meningkat | Kelas diagnosis (0–4) | Lengkap (0% *missing*) di semua 4 *client*. Distribusi 100% cocok dengan dokumentasi UCI. |
| 15 | `target` *(turunan Fase 4)* | Label klasifikasi biner keberadaan penyakit jantung | Target biner | `0` = tidak ada penyakit (`num == 0`); `1` = ada penyakit (`num in {1, 2, 3, 4}`) | Kelas biner | Akan ditambahkan pada `dataset/clean/<client>.csv` di Fase 4. Tidak dipakai sebagai fitur input. |

---

## 2. Catatan Penting Pengelompokan Fitur untuk Prapemrosesan
1. **Fitur Numerik (5):** `age`, `trestbps`, `chol`, `thalach`, `oldpeak` — akan diimputasi dengan median (berbasis data *train*) dan distandardisasi menggunakan agregasi statistik global *federated* pada Fase 5 & 7.
2. **Fitur Biner (3):** `sex`, `fbs`, `exang` — memiliki nilai valid `{0, 1}`. Karena `fbs` (60,98% *missing* di Switzerland) dan `exang` (26,50% *missing* di VA Long Beach) memiliki *missing* substansial, penanganan nilai kosong akan dirancang eksplisit pada Fase 5 agar tidak menimbulkan bias.
3. **Fitur Kategorikal (5):** `cp`, `restecg`, `slope`, `ca`, `thal` — meskipun tersimpan sebagai angka di berkas mentah, nilainya adalah kode kategori diskrit (misalnya `thal` = 3, 6, 7 bukan skala rasio). Oleh karena itu, seluruh fitur ini akan di-*one-hot encode* dengan daftar kategori tetap (termasuk kategori `"missing"`) lintas *client* pada Fase 5.
4. **Etika Penggunaan Data:** Data dikumpulkan pada era 1980-an dari pasien yang dirujuk untuk angiografi koroner; atribut dan model hanya untuk tujuan pendidikan dan penelitian, bukan alat diagnosis klinis.
