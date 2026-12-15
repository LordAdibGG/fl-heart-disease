# Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID

Studi Kasus Kelompok (*Case Based Method*) — Mata Kuliah **Pembelajaran Mesin (INF11123)**  
Program Studi Teknik Informatika, Universitas Maritim Raja Ali Haji

> **PERINGATAN ETIKA & MEDIS:** Model dan aplikasi ini dibangun menggunakan data historis era 1980-an semata-mata untuk tujuan pembelajaran dan penelitian akademik. Hasil prediksi **BUKAN merupakan alat diagnosis medis** dan tidak boleh digunakan untuk menggantikan evaluasi tenaga medis profesional.

---

## Ringkasan Proyek
Proyek ini mengimplementasikan klasifikasi biner risiko penyakit jantung (*supervised learning*) dengan arsitektur *Multi-Layer Perceptron* (MLP PyTorch: `36 -> 32 -> 16 -> 1`, 1.729 parameter) pada skema ***Federated Learning*** (**FedAvg** dan pembanding **FedProx**) lintas **empat institusi medis** dari dataset UCI Heart Disease tanpa memindahkan data mentah pasien ke server pusat:
1. **Cleveland Clinic Foundation** (303 baris mentah -> 303 bersih)
2. **Hungarian Institute of Cardiology, Budapest** (294 baris mentah -> 293 bersih)
3. **University Hospital, Zurich, Switzerland** (123 baris mentah -> 123 bersih)
4. **V.A. Medical Center, Long Beach** (200 baris mentah -> 199 bersih)

Eksperimen membandingkan tiga skenario utama—**(A) Local-only**, **(B) Centralized** (hanya sebagai batas atas teoretis karena melanggar privasi), dan **(C) Federated Learning (FedAvg & FedProx)**—pada **5 random seed** (`42, 123, 456, 789, 2024`) dengan protokol ketat anti-*data leakage* serta prapemrosesan terdesentralisasi melalui agregasi statistik ringkas `(n, sum, sum_sq)`.

---

## Struktur Folder
```text
fl-heart-disease/
├── dataset/
│   ├── raw/                  # Berkas asli UCI per RS (READ-ONLY, tidak diubah) + MANIFEST.md
│   ├── clean/                # Hasil cleaning per client (cleveland, hungarian, switzerland, va_long_beach)
│   └── docs/                 # kamus_data.md, cleaning_log.csv
├── src/
│   ├── config.py             # Konfigurasi seed, path, client, daftar fitur final, hyperparameter, sitasi
│   ├── utils.py              # set_seed, logger, save_table, save_figure, JSON I/O
│   ├── check_env.py          # Pemeriksaan versi Python, library, CPU/GPU, dan determinisme seed
│   ├── data_collect.py       # Verifikasi 4 berkas raw, hash SHA-256, MANIFEST.md, & loader
│   ├── data_understanding.py # Profil statistik deskriptif, missing value, validasi distribusi num 0..4
│   ├── eda.py                # 6 visualisasi EDA (200 dpi) & uji kuantitatif Non-IID (KS, Chi2, TVD/JSD)
│   ├── data_cleaning.py      # Pembersihan per client tanpa imputasi, cleaning_log.csv, analisis outlier
│   ├── preprocessing.py      # FederatedStatsClient, FederatedStatsServer, HeartDiseasePreprocessor (joblib)
│   ├── feature_selection.py  # Audit fitur bebas label (missing, variansi, VIF, kolinearitas) & fitur ablation
│   ├── data_splitting.py     # Stratified split 70/15/15 (5 seed), uji anti-leakage assert, simpan tensor .pt
│   ├── models.py             # Arsitektur HeartDiseaseMLP, pos_weight lokal, metrik biner aman
│   ├── federated.py          # Pemisahan kelas FederatedClient & FederatedServer (FedAvg & FedProx)
│   ├── train_all.py          # Grid tuning (Validation saja) + pelatihan 5 seed semua skenario + biaya komunikasi
│   ├── evaluate.py           # Evaluasi data TEST 5 seed, 4 ablation study, permutation importance, 6 gambar
│   └── inference.py          # Validasi input & fungsi inferensi tersimpan untuk aplikasi & smoke test
├── models/                   # Bobot model terbaik (.pt), preprocessor (.joblib), tensor terproses, hyperparams
├── reports/
│   ├── figures/              # 12 visualisasi PNG 200 dpi berlabel bahasa Indonesia (fig01–fig12)
│   └── tables/               # Seluruh tabel audit, Non-IID, tuning, evaluasi test, & ablation (CSV)
├── app/
│   ├── app.py                # Aplikasi web interaktif Streamlit (5 menu topbar, tema Kertas EKG)
│   └── ui_components.py      # Komponen visual inline (Canvas EKG, SVG Cara kerja, gauge, tabel HTML)
├── .streamlit/
│   └── config.toml           # Konfigurasi tema terang Kertas EKG (#F6F3F2, #1B1F3B, #D62839)
├── laporan/                  # Bab-bab laporan akademik lengkap (Markdown)
├── tests/
│   └── test_inference.py     # Smoke test pytest untuk inferensi, validasi input, & simulasi FL
├── requirements.txt
└── README.md
```

---

## Instalasi & Menjalankan Aplikasi Streamlit

### Prasyarat
- Python **3.10+** (diuji pada Python 3.14.6 CPU, Windows 11; berjalan lancar di laptop tanpa GPU maupun Google Colab).

### Langkah Instalasi
```bash
# 1. Masuk ke direktori proyek
cd fl-heart-disease

# 2. (Disarankan) Buat & aktifkan virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Instal PyTorch versi CPU (opsional agar unduhan lebih ringan) & seluruh dependensi
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Menjalankan Aplikasi Web (Satu Perintah)
```bash
streamlit run app/app.py
# Alternatif jika 'streamlit' belum masuk PATH:
python -m streamlit run app/app.py
```
Aplikasi akan terbuka di browser pada `http://localhost:8501` dengan 5 menu navigasi di bilah atas:
- **Beranda:** Monitor EKG kanvas interaktif (4 lajur RS + 1 model global rata-rata berbobot FedAvg), daftar proporsi 4 institusi, dan diagram SVG animasi alur *Federated Learning*.
- **Prediksi:** Form 13 fitur klinis dengan validasi rentang & opsi `"Tidak tahu"` (`ca`, `thal`, `slope`, `fbs`, `chol`), pilihan 7 model (*Global FedAvg*, *Global FedProx*, *Centralized*, dan *Local-only* 4 RS), visual pita probabilitas EKG, serta perbandingan lintas model.
- **Simulasi FL:** Simulasi interaktif CPU (*rounds*, *local epochs*, `mu`, *learning rate*) dengan kurva konvergensi & biaya komunikasi secara langsung.
- **Hasil & Dataset:** Tabel evaluasi 5 *seed* (dibaca dinamis dari `reports/tables/`), galeri 12 grafik 200 dpi (`reports/figures/`), informasi dataset, dan sitasi resmi.
- **Tentang:** Premis privasi, batas penggunaan & *disclaimer* etika medis, lisensi CC BY 4.0, dan ucapan terima kasih kepada 4 peneliti utama.

---

## Cara Mereproduksi Seluruh Eksperimen (Fase 0 – Fase 10)
Pastikan arsip asli UCI (`heart+disease.zip`) telah diekstrak utuh tanpa modifikasi ke `dataset/raw/`, lalu jalankan perintah berikut secara berurutan dari root proyek:

```bash
python -m src.check_env            # Fase 0: Verifikasi lingkungan & determinisme SEED=42
python -m src.data_collect         # Fase 1: Verifikasi 4 berkas UCI, SHA-256, & MANIFEST.md
python -m src.data_understanding   # Fase 2: Profil 4 client & validasi distribusi num (0..4)
python -m src.eda                  # Fase 3: 6 grafik EDA & uji kuantitatif Non-IID
python -m src.data_cleaning        # Fase 4: Pembersihan per client -> dataset/clean/*.csv
python -m src.preprocessing        # Fase 5: Uji sanity pipeline federated pada data dummy
python -m src.feature_selection    # Fase 6: Seleksi fitur bebas label (VIF, variansi, kolinearitas)
python -m src.data_splitting       # Fase 7: Stratified split 70/15/15 (5 seed) & uji anti-leakage
python -m src.train_all            # Fase 8: Tuning Validation + training 5 seed semua skenario
python -m src.evaluate             # Fase 9: Evaluasi TEST 5 seed, 4 ablation, permutation importance
python -m pytest -v tests/test_inference.py  # Fase 10: Smoke test inferensi & simulasi FL
```

---

## Ringkasan Hasil Utama pada Global Test (Mean ± Std, 5 Seed)
| Skenario | Accuracy | F1-Score | ROC-AUC | Specificity | Komunikasi Total |
|---|---:|---:|---:|---:|---:|
| A) Local-only (4 model) | 0,8187 ± 0,0303 | 0,8378 ± 0,0253 | 0,8941 ± 0,0199 | 0,7871 ± 0,0476 | 0,0 KB |
| C1) FedAvg (μ = 0) | 0,8101 ± 0,0242 | 0,8328 ± 0,0218 | 0,8911 ± 0,0176 | 0,7548 ± 0,0528 | 875,3 ± 188,7 KB |
| C2) FedProx (μ = 0,01) | 0,8158 ± 0,0247 | 0,8328 ± 0,0222 | 0,8963 ± 0,0145 | 0,8000 ± 0,0518 | 853,7 ± 145,0 KB |
| C3) FedProx (μ = 0,1) | 0,8101 ± 0,0219 | 0,8256 ± 0,0172 | **0,8980 ± 0,0138** | **0,8097 ± 0,0608** | 950,9 ± 81,9 KB |
| B) Centralized *(Upper Bound)* | **0,8374 ± 0,0166** | **0,8562 ± 0,0122** | **0,9147 ± 0,0157** | 0,7935 ± 0,0462 | *(kirim data mentah)* |

---

## Panduan Opsional Deploy Gratis ke Streamlit Community Cloud
1. Unggah folder `fl-heart-disease/` (beserta `models/*.pt`, `models/*.joblib`, `models/preprocessed_seed42.pt`, `reports/figures/`, `reports/tables/`, `requirements.txt`, dan `app/app.py`) ke repositori GitHub publik.
2. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
3. Klik **New app**, pilih repositori dan branch (misal `main`), lalu isi **Main file path** dengan `app/app.py`.
4. Klik **Deploy** — Streamlit Cloud otomatis memasang dependensi dari `requirements.txt` dan menjalankan aplikasi secara gratis.

---

## Sitasi Dataset & Ucapan Terima Kasih Peneliti
- **Sitasi Dataset:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Lisensi: CC BY 4.0.
- **Ucapan Terima Kasih kepada Peneliti Utama Pengumpul Data:**
  - Andras Janosi, M.D. (*Hungarian Institute of Cardiology, Budapest*)
  - William Steinbrunn, M.D. (*University Hospital, Zurich*)
  - Matthias Pfisterer, M.D. (*University Hospital, Basel*)
  - Robert Detrano, M.D., Ph.D. (*V.A. Medical Center, Long Beach dan Cleveland Clinic Foundation*)
