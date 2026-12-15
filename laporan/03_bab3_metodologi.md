# BAB III METODOLOGI

Bab ini merinci rancangan metodologis seluruh sepuluh tahap *Data Science* (dari Tahap 1 *Data Collection* hingga Tahap 10 *Deployment*, diawali Fase 0 *Setup Proyek*), arsitektur simulasi *Federated Learning* (*Client*–*Server*), konfigurasi perangkat lunak serta *hyperparameter*, dan protokol perbandingan tiga skenario eksperimen yang bermuara pada pemenuhan keempat produk akhir wajib (Dataset, *Source Code*, Aplikasi Streamlit, dan Laporan *Project*).

## 3.1 Alur 10 Tahap Data Science

Pelaksanaan proyek mengikuti alur sepuluh tahap *Data Science* yang terstruktur dan berfase agar setiap keputusan prapemrosesan, pemodelan, maupun evaluasi dapat diaudit secara objektif. Pemisahan fase ini sekaligus menegakkan disiplin anti-*data leakage*, yakni seluruh statistik imputasi dan standardisasi baru di-fit pada Tahap 7 setelah partisi *train/validation/test* terbentuk, sedangkan data uji (*test set*) dikunci sepenuhnya hingga Tahap 9. Visualisasi alur menyeluruh beserta pemetaannya ke empat produk akhir disajikan pada Gambar 3.1.


`[GAMBAR DIAGRAM]` *(File hitam-putih siap pakai: `reports/figures/fig3_1_alur_10_tahap.png`)*

```mermaid
flowchart TD
    F0["Fase 0: Setup Proyek (config.py, utils.py, SEED=42)"] --> T1["Tahap 1: Data Collection (4 file raw UCI, SHA-256, MANIFEST)"]
    T1 --> T2["Tahap 2: Data Understanding (Validasi num 0-4, kamus_data.md)"]
    T2 --> T3["Tahap 3: EDA & Bukti Non-IID (6 grafik, KS, Chi2, TVD/JSD)"]
    T3 --> T4["Tahap 4: Data Cleaning (Per-client tanpa imputasi, cleaning_log.csv)"]
    T4 --> T5["Tahap 5: Data Preprocessing (Pipeline federated n, sum, sum_sq)"]
    T5 --> T6["Tahap 6: Feature Selection (Audit bebas label: VIF, variansi)"]
    T6 --> T7["Tahap 7: Data Splitting (Stratified 70/15/15, fit train, assert anti-leakage)"]
    T7 --> T8["Tahap 8: Model Training (Local-only, Centralized, FedAvg, FedProx)"]
    T8 --> T9["Tahap 9: Model Evaluation (TEST 5 seed, Ablation, Perm. Importance)"]
    T9 --> T10["Tahap 10: Deployment (Aplikasi Streamlit 5 menu & pytest)"]
    T4 --> P1["Produk 1: DATASET"]
    T8 --> P2["Produk 2: SOURCE CODE"]
    T10 --> P3["Produk 3: APLIKASI STREAMLIT"]
    T9 --> P4["Produk 4: LAPORAN PROJECT"]
```

`[TEMPEL GAMBAR: reports/figures/fig3_1_alur_10_tahap.png, Diagram alur hitam-putih dari Fase 0 hingga Tahap 10 yang terhubung ke Produk 1 (Dataset), Produk 2 (Source Code), Produk 3 (Aplikasi), dan Produk 4 (Laporan).]`

<p align="center"><strong>Gambar 3.1 Diagram Alur 10 Tahap Data Science dan Pemetaan ke Empat Produk Akhir Wajib</strong></p>

Sebagaimana ditunjukkan pada Gambar 3.1, alur kerja berjalan searah tanpa siklus umpan balik dari data uji ke tahap pelatihan. Tahap 1, 2, dan 4 menghasilkan Produk 1 berupa kumpulan data mentah asli (*read-only*), data bersih per institusi, kamus data, log pembersihan, dan *MANIFEST*. Seluruh implementasi kode modular dari Fase 0 sampai Tahap 10 membentuk Produk 2 (*Source Code*), antarmuka interaktif pada Tahap 10 membentuk Produk 3 (Aplikasi Streamlit), dan sintesis seluruh luaran menjadi Produk 4 (Laporan *Project*). Pemetaan operasional setiap tahap terhadap modul kode dan artefak utamanya diringkas pada Tabel 3.1.


**Tabel 3.1 Pemetaan 10 Tahap Data Science terhadap Modul Kode, Artefak, dan Produk Akhir**

| Tahap | Nama Tahap | Modul Kode Utama | Artefak Keluaran Utama | Produk Akhir |
| :---: | --- | --- | --- | :---: |
| Fase 0 | Setup Proyek | config.py, utils.py, check_env.py | Struktur folder, requirements.txt | 2 |
| Tahap 1 | Data Collection | src/data_collect.py | dataset/raw/*, MANIFEST.md | 1, 2, 4 |
| Tahap 2 | Data Understanding | src/data_understanding.py | kamus_data.md, 4 tabel profil CSV | 1, 2, 4 |
| Tahap 3 | Exploratory Data Analysis | src/eda.py | fig01–fig06 (PNG), 4 tabel Non-IID | 2, 4 |
| Tahap 4 | Data Cleaning | src/data_cleaning.py | dataset/clean/*.csv, cleaning_log.csv | 1, 2, 4 |
| Tahap 5 | Data Preprocessing | src/preprocessing.py | Pipeline federated & uji dummy | 2, 4 |
| Tahap 6 | Feature Selection | src/feature_selection.py | Daftar 13 fitur final, tabel VIF | 2, 4 |
| Tahap 7 | Data Splitting | src/data_splitting.py | Tensor .pt, preprocessor .joblib, assert | 2, 4 |
| Tahap 8 | Model Training | models.py, federated.py, train_all.py | 40 checkpoint .pt, 7 tabel training | 2, 3, 4 |
| Tahap 9 | Model Evaluation | src/evaluate.py | fig07–fig12 (PNG), 5 tabel evaluasi | 2, 3, 4 |
| Tahap 10 | Deployment | inference.py, app.py, test_inference.py | Aplikasi Streamlit 5 menu, README.md | 2, 3, 4 |

Tabel 3.1 memastikan keterlacakan penuh (*end-to-end traceability*) antara setiap skrip eksekusi, artefak yang disimpan pada disk, dan empat produk akhir yang dikumpulkan oleh kelompok.

## 3.2 Arsitektur Simulasi Federated

Walaupun dieksekusi dalam satu proses Python berbasis CPU demi efisiensi dan kemudahan reproduksi di laptop mahasiswa, struktur kode memisahkan secara tegas peran sisi *Client* dan sisi *Server* pada dua tahap kritis, yaitu prapemrosesan statistik (`FederatedStatsClient` dan `FederatedStatsServer` pada `src/preprocessing.py`) serta pelatihan bobot jaringan saraf (`FederatedClient` dan `FederatedServer` pada `src/federated.py`). Setiap objek `FederatedClient` menyimpan salinan terisolasi dari matriks fitur dan label miliknya dan tidak pernah mengekspos baris data mentah ke server. Rancangan arsitektur simulasi *Client*–*Server* beserta batas privasi institusinya diperlihatkan pada Gambar 3.2.


`[GAMBAR DIAGRAM]` *(File hitam-putih siap pakai: `reports/figures/fig3_2_arsitektur_client_server.png`)*

```mermaid
flowchart TB
    S["SERVER KOORDINATOR (FederatedServer & FederatedStatsServer)<br/>1. Agregasi (n_k, sum_k, sum_sq_k) -> mean & std global<br/>2. Distribusi bobot global w^(t) (MLP 36-32-16-1, 1.729 param)<br/>3. Agregasi FedAvg: w^(t+1) = Sum (n_k / N) * w_k^(t+1)"]
    subgraph PRIV["BATAS PRIVASI INSTITUSI — DATA MENTAH TETAP LOKAL"]
        C1["Client 1: Cleveland<br/>n_train=212, pos=45,87%"]
        C2["Client 2: Hungarian<br/>n_train=205, pos=36,05%"]
        C3["Client 3: Switzerland<br/>n_train=86, pos=93,50%"]
        C4["Client 4: VA Long Beach<br/>n_train=139, pos=74,50%"]
    end
    S -. "Downlink: w^(t) & scaler global" .-> C1
    S -. "Downlink" .-> C2
    S -. "Downlink" .-> C3
    S -. "Downlink" .-> C4
    C1 -- "Uplink: w_1, n_1, statistik ringkas" --> S
    C2 -- "Uplink: w_2, n_2" --> S
    C3 -- "Uplink: w_3, n_3" --> S
    C4 -- "Uplink: w_4, n_4" --> S
```

`[TEMPEL GAMBAR: reports/figures/fig3_2_arsitektur_client_server.png, Diagram arsitektur Client-Server hitam-putih menunjukkan FederatedServer di atas, garis batas privasi di tengah, 4 kotak FederatedClient di bawah dengan jumlah n_train serta pos_weight lokal, dan panah downlink/uplink bobot.]`

<p align="center"><strong>Gambar 3.2 Arsitektur Simulasi Federated Learning (Client–Server) pada Empat Institusi Medis</strong></p>

Berdasarkan Gambar 3.2, protokol pertukaran informasi terdiri atas dua fase. Pertama, pada tahap standardisasi numerik pra-pelatihan, masing-masing `FederatedStatsClient` hanya menghitung tiga ringkasan agregat dari data latih lokal yang valid (non-`NaN`), yakni cacah sampel *n_k*, jumlah nilai *S_k*, dan jumlah kuadrat *Q_k*. Server kemudian membentuk rata-rata global *mu_global = (Sum S_k) / (Sum n_k)* dan simpangan baku global *sigma_global = sqrt((Sum Q_k)/(Sum n_k) - mu_global^2)* yang secara aljabar identik dengan standardisasi terpusat tanpa memindahkan data mentah. Kedua, pada setiap ronde pelatihan, keempat `FederatedClient` berpartisipasi penuh (*full participation*) menjalankan `local_train()` dengan `pos_weight` lokal masing-masing, lalu mengirim pasangan `(state_dict, n_k)` ke `FederatedServer.aggregate()`. Biaya komunikasi total dihitung menggunakan Persamaan (3.1).


> *Biaya Komunikasi (byte) = R_exec * 2 * P * 4 byte * K*  **(3.1)**

Pada Persamaan (3.1), *R_exec* adalah jumlah ronde yang dieksekusi, faktor 2 merepresentasikan arah unduh (*downlink*) dan unggah (*uplink*), *P* = 1.729 adalah jumlah parameter *trainable* pada MLP (`36*32 + 32 + 32*16 + 16 + 16*1 + 1`), 4 byte adalah presisi *float32*, dan *K* = 4 adalah jumlah institusi peserta, sehingga biaya per ronde konstan sebesar **55.328 byte (54,03 KB/ronde)**.

## 3.3 Lingkungan dan Konfigurasi Eksperimen

Seluruh eksperimen dijalankan secara lokal di perangkat CPU tanpa GPU dan diverifikasi menggunakan skrip `python -m src.check_env`. Uji determinisme dengan `SEED = 42` mengonfirmasi konsistensi generator bilangan acak pada Python (`0,639427`), NumPy (`0,374540`), dan PyTorch (`0,882269`). Rincian spesifikasi perangkat keras serta versi pustaka Python yang digunakan tercatat pada Tabel 3.2.


**Tabel 3.2 Spesifikasi Lingkungan Komputasi dan Versi Pustaka Python Terverifikasi**

| Komponen | Spesifikasi / Versi Terverifikasi | Peran dalam Proyek |
| --- | --- | --- |
| Sistem Operasi & CPU | Windows 11 (AMD64, 12 logical core, CPU Only) | Eksekusi seluruh pipeline tanpa GPU |
| Bahasa Pemrograman | Python 3.14.6 (syarat proyek >= 3.10) | Runtime utama seluruh modul src/ & app/ |
| PyTorch | 2.15.0+cpu (`CUDA Available: False`) | Pelatihan MLP, FedAvg, FedProx, inferensi |
| NumPy & Pandas | NumPy 2.5.4; Pandas 3.0.6 | Manipulasi array, tabel CSV, statistik |
| SciPy & scikit-learn | SciPy 1.18.1; scikit-learn 1.9.1 | Uji KS, Chi-Square, stratified split, metrik |
| Matplotlib & Seaborn | Matplotlib 3.11.2; Seaborn 0.13.2 | Pembuatan 12 grafik 200 dpi & 2 diagram |
| Streamlit & Joblib | Streamlit 1.68.0; Joblib 1.4.2 | Aplikasi web interaktif & serialisasi pipeline |
| Pytest | Pytest 8.3.2 | Uji otomatis (smoke test) inferensi & simulasi |

*Sumber: Output nyata eksekusi `python -m src.check_env` pada perangkat lokal.*

Tabel 3.2 menunjukkan bahwa seluruh pustaka telah terverifikasi kompatibel dengan eksekusi CPU sehingga eksperimen dapat direplikasi penuh oleh tim atau penguji tanpa ketergantungan akselerator GPU. Selanjutnya, konfigurasi arsitektur MLP, protokol pengulangan *seed*, serta ruang pencarian *hyperparameter* pada tahap *tuning* dirangkum pada Tabel 3.3.


**Tabel 3.3 Konfigurasi Arsitektur Model, Seed Eksperimen, dan Grid Hyperparameter**

| Parameter | Nilai / Ruang Pencarian | Keterangan Teknis |
| --- | --- | --- |
| Arsitektur Model | MLP: 36 -> 32 -> 16 -> 1 | 2 hidden layer, ReLU, Dropout 0,2 (1.729 param) |
| Fungsi Loss | BCEWithLogitsLoss(pos_weight) | pos_weight = n_neg / n_pos dari TRAIN lokal |
| Optimizer & Regularisasi | Adam, weight_decay = 1e-4 | Tetap di seluruh skenario (A, B, C) |
| Seed Eksperimen | [42, 123, 456, 789, 2024] (5 seed) | Seed 42 untuk tuning; 5 seed untuk evaluasi |
| Rasio Split per Client | Stratified 70% / 15% / 15% | Train / Validation / Test saling lepas |
| Grid Tuning FedAvg (Val) | E={1, 3, 5}; lr={1e-3, 5e-3}; bs={16, 32} | 12 konfigurasi, maks 40 ronde, patience=8 |
| Grid Tuning Centralized | lr={1e-3, 5e-3}; bs={16, 32} | 4 konfigurasi, maks 120 epoch, patience=12 |
| Parameter FedProx (mu) | mu in {0,0; 0,01; 0,1} | mu=0 identik FedAvg; diuji 5 seed |
| Kriteria Early Stopping | Global Validation Loss (min_delta=1e-4) | Data TEST tidak disentuh saat tuning/training |

*Sumber: Konfigurasi `src/config.py`, `src/train_all.py`, dan `models/best_hyperparams.json`.*

Sebagaimana tercantum pada Tabel 3.3, seluruh pemilihan konfigurasi *hyperparameter* dan penghentian dini (*early stopping*) dikunci secara eksklusif menggunakan *Global Validation Loss* pada `SEED = 42`, kemudian konfigurasi optimal tersebut dijalankan ulang pada lima *seed* independen guna menghasilkan rata-rata dan simpangan baku yang adil.

## 3.4 Skenario Eksperimen A, B, dan C

Untuk menjawab rumusan masalah secara objektif, penelitian ini membandingkan tiga skenario pelatihan utama dengan arsitektur MLP, *seed*, dan partisi uji yang identik:

1. **Skenario A (*Local-only*):** Setiap institusi melatih model MLP dan *preprocessor* lokalnya sendiri hanya dari partisi *train* miliknya (`cleveland`: 212 baris, `hungarian`: 205 baris, `switzerland`: 86 baris, `va_long_beach`: 139 baris). Privasi data terjaga 100% tanpa biaya komunikasi, namun tidak ada transfer pengetahuan lintas rumah sakit. Pada evaluasi *Global Test*, tiap sampel uji diprediksi menggunakan model milik rumah sakit asalnya.
2. **Skenario B (*Centralized* — Batas Atas Teoretis):** Seluruh data *train* dari keempat institusi (642 baris per *seed*) digabungkan ke satu server pusat untuk melatih satu model MLP tunggal dengan *preprocessor* terpusat. **Skenario ini secara tegas melanggar premis privasi medis** karena memindahkan data mentah pasien lintas institusi, sehingga hanya digunakan sebagai batas atas teoretis (*upper bound*) untuk mengukur seberapa dekat kinerja *Federated Learning* terhadap kondisi ideal tanpa hambatan privasi.
3. **Skenario C (*Federated Learning* — *FedAvg* dan *FedProx*):** Keempat rumah sakit melatih satu model global bersama menggunakan prapemrosesan *federated* `(n, sum, sum_sq)` dan agregasi bobot berbobot jumlah sampel *n_k* tanpa pernah memindahkan data mentah pasien. Skenario ini mencakup **C1 (*FedAvg*, μ = 0,0)** sebagai algoritma inti serta dua varian regularisasi proksimal **C2 (*FedProx*, μ = 0,01)** dan **C3 (*FedProx*, μ = 0,1)** untuk menguji efektivitas pengendalian *client drift* pada data *Non-IID*.

Selain perbandingan tiga skenario utama, protokol evaluasi juga dilengkapi empat *ablation study* pada model *federated* (pengaruh *local epochs* `E ∈ {1, 3, 5}`, jumlah ronde tetap `R ∈ {5, 10, 20, 30, 40}` tanpa *early stopping*, parameter proksimal `μ ∈ {0; 0,01; 0,1}`, serta penambahan dua fitur turunan fisiologis `hr_pct_max` dan `rpp`) dan *grouped permutation importance* untuk interpretabilitas klinis model global.
