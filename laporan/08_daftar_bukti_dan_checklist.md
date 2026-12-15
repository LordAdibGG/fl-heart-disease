# OUTPUT TAMBAHAN: DAFTAR BUKTI DAN CHECKLIST FINAL PENGUMPULAN

Dokumen ini berisi dua luaran pendamping wajib sebelum Laporan Project (`laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx`) dan keempat produk akhir dikumpulkan.

---

## 1. DAFTAR BUKTI YANG HARUS SAYA AMBIL

> **Catatan Penting:** Seluruh **19 gambar (diagram metodologi, 12 grafik eksperimen, 4 tangkapan layar aplikasi Streamlit, dan 1 tangkapan layar terminal)** serta **24 tabel** beserta **Daftar Isi, Daftar Gambar, dan Daftar Tabel bernomor halaman akurat** telah **tertanam dan terisi otomatis** di dalam `laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx`. Yang tersisa untuk diisi manual hanyalah **Logo UMRAH** dan **identitas kelompok (nama/NIM/kota/tahun/tautan repo)**.

| No | Bab/Sub-bab | Nomor Gambar/Tabel | File sumber (`reports/figures` atau `reports/tables`) atau perintah | Apa yang terlihat | Status di `.docx` |
|---:|---|---|---|---|---|
| 1 | Bagian Awal / Sampul | `[TEMPEL LOGO UMRAH]` | Berkas logo resmi UMRAH (PNG/JPG transparan) | Logo resmi Universitas Maritim Raja Ali Haji di halaman sampul | **Perlu tempel manual** |
| 2 | Bab II / 2.4 | Tabel 2.1 | `dataset/raw/heart-disease.names` & `reports/tables/data_understanding_label_dist.csv` | Ringkasan 4 institusi medis dan distribusi referensi `num` 0–4 UCI | Sudah terisi otomatis |
| 3 | Bab III / 3.1 | Gambar 3.1 | `reports/figures/fig3_1_alur_10_tahap.png` (`python -m src.build_report_diagrams`) | Diagram alur hitam-putih 10 tahap Data Science & pemetaan ke 4 Produk Akhir | Sudah tertanam otomatis |
| 4 | Bab III / 3.1 | Tabel 3.1 | Pemetaan `src/*.py` & struktur proyek | Pemetaan 10 tahap Data Science ke modul kode, artefak, dan 4 Produk Akhir | Sudah terisi otomatis |
| 5 | Bab III / 3.2 | Gambar 3.2 | `reports/figures/fig3_2_arsitektur_client_server.png` (`python -m src.build_report_diagrams`) | Diagram hitam-putih arsitektur Client–Server, batas privasi, downlink/uplink bobot | Sudah tertanam otomatis |
| 6 | Bab III / 3.3 | Tabel 3.2 | Output `python -m src.check_env` | Spesifikasi Windows 11 CPU, Python 3.14.6, PyTorch 2.15.0+cpu, dan versi pustaka | Sudah terisi otomatis |
| 7 | Bab III / 3.3 | Tabel 3.3 | `src/config.py`, `src/train_all.py`, `models/best_hyperparams.json` | Arsitektur MLP (36-32-16-1), 5 seed, dan grid tuning hyperparameter | Sudah terisi otomatis |
| 8 | Bab IV / 4.1 | Tabel 4.1 | `dataset/raw/MANIFEST.md` (`python -m src.data_collect`) | 4 file raw UCI, ukuran byte, jumlah baris (303/294/123/200), hash SHA-256 | Sudah terisi otomatis |
| 9 | Bab IV / 4.1 | Tabel 4.2 | `reports/tables/data_understanding_label_dist.csv` (`python -m src.data_understanding`) | Validasi 100% COCOK distribusi `num` 0–4 dan persentase kelas biner | Sudah terisi otomatis |
| 10 | Bab IV / 4.1 | Tabel 4.3 | `reports/tables/data_understanding_client_comparison.csv` | Profil kualitas data mentah antar RS (missing, baris lengkap, duplikat, chol=0) | Sudah terisi otomatis |
| 11 | Bab IV / 4.2 | Gambar 4.1 | `reports/figures/fig01_label_skew_antar_client.png` (`python -m src.eda`) | Bar chart label skew (Hungarian 36,05% vs Switzerland 93,50% positif) | Sudah tertanam otomatis |
| 12 | Bab IV / 4.2 | Gambar 4.2 | `reports/figures/fig02_peta_missing_value.png` (`python -m src.eda`) | Heatmap persentase missing value per fitur & per RS | Sudah tertanam otomatis |
| 13 | Bab IV / 4.2 | Gambar 4.3 | `reports/figures/fig03_distribusi_numerik_overlay.png` (`python -m src.eda`) | Kurva KDE/histogram overlay 5 fitur numerik lintas 4 RS | Sudah tertanam otomatis |
| 14 | Bab IV / 4.2 | Gambar 4.4 | `reports/figures/fig04_distribusi_kategorikal_biner.png` (`python -m src.eda`) | Countplot/proporsi fitur kategorikal & biner lintas 4 RS | Sudah tertanam otomatis |
| 15 | Bab IV / 4.2 | Gambar 4.5 | `reports/figures/fig05_boxplot_fitur_vs_target.png` (`python -m src.eda`) | Boxplot fitur numerik menurut kelas target biner per RS | Sudah tertanam otomatis |
| 16 | Bab IV / 4.2 | Gambar 4.6 | `reports/figures/fig06_heatmap_korelasi_per_client.png` (`python -m src.eda`) | Heatmap matriks korelasi Spearman per institusi | Sudah tertanam otomatis |
| 17 | Bab IV / 4.2 | Tabel 4.4 | `reports/tables/eda_non_iid_label_distance.csv` | Jarak distribusi label (TVD dan JSD base 2) antar client & vs global | Sudah terisi otomatis |
| 18 | Bab IV / 4.2 | Tabel 4.5 | `reports/tables/eda_non_iid_ks_numerik.csv` | Ringkasan uji KS 2 sampel berkoreksi Bonferroni (termasuk sensitivitas `chol > 0`) | Sudah terisi otomatis |
| 19 | Bab IV / 4.2 | Tabel 4.6 | `reports/tables/eda_non_iid_chi2_kategorikal.csv` | Uji Chi-Square dan Cramér's V fitur kategorikal/biner (valid vs +missing) | Sudah terisi otomatis |
| 20 | Bab IV / 4.3 | Tabel 4.7 | `reports/tables/cleaning_before_after.csv` (`python -m src.data_cleaning`) | Perbandingan baris, duplikat, NaN, `chol=0`, `trestbps=0`, `ca=9` sebelum vs sesudah | Sudah terisi otomatis |
| 21 | Bab IV / 4.3 | Tabel 4.8 | `reports/tables/feature_selection_justification.csv` & `feature_selection_vif.csv` | Audit seleksi fitur bebas label, VIF, kolinearitas, dan keputusan 13 fitur final | Sudah terisi otomatis |
| 22 | Bab IV / 4.4 | Tabel 4.9 | `reports/tables/splitting_class_counts_seed42.csv` (`python -m src.data_splitting`) | Jumlah sampel & kelas per split 70/15/15 + peringatan `< 5` Switzerland | Sudah terisi otomatis |
| 23 | Bab IV / 4.4 | Tabel 4.10 | `reports/tables/splitting_federated_scaler_stats_seed42.csv` | Mean & std global federated hasil agregasi `(n, sum, sum_sq)` khusus TRAIN | Sudah terisi otomatis |
| 24 | Bab IV / 4.5 | Tabel 4.11 | `reports/tables/training_tuning_grid_val.csv` (`python -m src.train_all`) | Hasil 12 konfigurasi FedAvg & 4 Centralized pada Global Validation (SEED=42) | Sudah terisi otomatis |
| 25 | Bab IV / 4.5 | Tabel 4.12 | `reports/tables/training_val_summary_mean_std.csv` | Ringkasan performa Global Validation lintas 5 seed (mean ± std) | Sudah terisi otomatis |
| 26 | Bab IV / 4.5 | Tabel 4.13 | `reports/tables/training_communication_cost.csv` | Biaya komunikasi per ronde (54,03 KB) dan total KB lintas 5 seed | Sudah terisi otomatis |
| 27 | Bab IV / 4.5 | Gambar 4.7 | `reports/figures/fig07_kurva_konvergensi_fedavg.png` (`python -m src.evaluate`) | Kurva konvergensi Validation Loss & ROC-AUC FedAvg vs FedProx per ronde | Sudah tertanam otomatis |
| 28 | Bab IV / 4.6 | Tabel 4.14 | `reports/tables/eval_test_comparison_global_macro.csv` (`python -m src.evaluate`) | Perbandingan A vs B vs C pada Global Test Micro & Macro-Client (mean ± std, 5 seed) | Sudah terisi otomatis |
| 29 | Bab IV / 4.6 | Tabel 4.15 | `reports/tables/eval_test_per_client_mean_std.csv` | Perbandingan metrik TEST per institusi + catatan reliabilitas Switzerland | Sudah terisi otomatis |
| 30 | Bab IV / 4.6 | Gambar 4.8 | `reports/figures/fig08_perbandingan_skenario_per_client.png` | Bar chart F1-Score & ROC-AUC per institusi dengan error bar | Sudah tertanam otomatis |
| 31 | Bab IV / 4.6 | Gambar 4.9 | `reports/figures/fig09_confusion_matrix_global_test.png` | Confusion matrix kumulatif 5 seed (695 sampel) kelima skenario | Sudah tertanam otomatis |
| 32 | Bab IV / 4.6 | Gambar 4.10 | `reports/figures/fig10_kurva_roc_global_test.png` | Kurva ROC Global Test rata-rata 5 seed seluruh skenario | Sudah tertanam otomatis |
| 33 | Bab IV / 4.7 | Tabel 4.16 | `reports/tables/eval_ablation_study.csv` | Hasil 4 kelompok ablation (E, R, mu, fitur turunan) pada Global Test | Sudah terisi otomatis |
| 34 | Bab IV / 4.7 | Gambar 4.11 | `reports/figures/fig11_ablation_study.png` | Grafik 4 panel ablation study (F1, ROC-AUC, biaya komunikasi) | Sudah tertanam otomatis |
| 35 | Bab IV / 4.7 | Tabel 4.17 | `reports/tables/eval_permutation_importance.csv` | Peringkat grouped permutation importance 13 fitur asli (ΔAUC & ΔF1) | Sudah terisi otomatis |
| 36 | Bab IV / 4.7 | Gambar 4.12 | `reports/figures/fig12_permutation_importance.png` | Bar chart horizontal peringkat 13 fitur asli (top 5: cp, oldpeak, thal, exang, slope) | Sudah tertanam otomatis |
| 37 | Bab IV / 4.9 | Gambar 4.13 | `reports/figures/fig13_app_beranda.png` (`streamlit run app/app.py` -> Menu **Beranda**) | Bilah navigasi 5 menu, hero monitor EKG 4 RS + Model Global, daftar institusi, diagram Cara Kerja | Sudah tertanam otomatis |
| 38 | Bab IV / 4.9 | Gambar 4.14 | `reports/figures/fig14_app_prediksi.png` (`streamlit run app/app.py` -> Menu **Prediksi**) | Form 13 fitur 3 kolom, profil risiko tinggi, gauge probabilitas `94,57%`, & tabel lintas model | Sudah tertanam otomatis |
| 39 | Bab IV / 4.9 | Gambar 4.15 | `reports/figures/fig15_app_simulasi_fl.png` (`streamlit run app/app.py` -> Menu **Simulasi FL**) | Slider 12 ronde/E=1/mu=0, kurva konvergensi interaktif, & biaya komunikasi `648,4 KB` | Sudah tertanam otomatis |
| 40 | Bab IV / 4.9 | Gambar 4.16 | `reports/figures/fig16_app_hasil_tentang.png` (`streamlit run app/app.py` -> **Hasil & Dataset** & **Tentang**) | Tabel CSV evaluasi rapi, premis privasi, disclaimer medis, & kredit 4 peneliti utama | Sudah tertanam otomatis |
| 41 | Bab IV / 4.9 | Gambar 4.17 | `reports/figures/fig17_terminal_bukti_eksekusi.png` (`python -m src.data_collect` & `pytest`) | Keluaran sukses validasi 4 berkas UCI `COCOK` dan `6 passed` pada uji otomatis pytest | Sudah tertanam otomatis |
| 42 | Lampiran 3 | Tabel L.2 | `dataset/docs/kamus_data.md` | Kamus data lengkap 14 atribut standar UCI + target biner | Sudah terisi otomatis |
| 43 | Lampiran 4 | Tabel L.3 | `dataset/docs/cleaning_log.csv` | Log lengkap 22 baris aturan pembersihan data per institusi | Sudah terisi otomatis |
| 44 | Lampiran 5 | Kode L.2 & L.3 | `src/federated.py` | Cuplikan kode `FederatedClient.local_train` & `FederatedServer.aggregate` | Sudah terisi otomatis |

---

## 2. CHECKLIST FINAL SEBELUM DIKUMPULKAN

- [ ] **Format Dokumen Word (`.docx`):** Buka `laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx` di Microsoft Word dan pastikan kertas A4, margin kiri 4 cm & atas/kanan/bawah 3 cm, font Times New Roman 12 pt spasi 1,5, rata kanan-kiri (*justify*), blok kode Consolas 10 pt, serta seluruh tabel berwarna hitam-putih murni tanpa warna latar/font.
- [ ] **Nomor Halaman:** Verifikasi Halaman Sampul tanpa nomor, Lembar Pengesahan hingga Daftar Tabel memakai angka romawi kecil (`ii, iii, ...`), dan BAB I dimulai kembali pada angka Arab `1`.
- [ ] **Isi Seluruh Placeholder Identitas & Repository:** Ganti semua `[NAMA KELOMPOK]`, `[NAMA ANGGOTA 1] – [NIM 1]` sampai `[NAMA ANGGOTA 6] – [NIM 6]` (hapus baris yang tidak terpakai), `[KOTA]`, `[TAHUN]`, `[tambahkan dosen lain jika ada]`, dan `[ISI TAUTAN REPOSITORY]` pada Sampul, Pengesahan, Kata Pengantar, dan Lampiran 1–2.
- [ ] **Tempel Logo & 5 Screenshot:** Ganti kotak `[TEMPEL LOGO UMRAH]` dengan logo resmi UMRAH dan ganti 5 kotak `[TEMPEL SCREENSHOT: ...]` (`Gambar 4.13` s.d. `Gambar 4.17`) dengan tangkapan layar aplikasi Streamlit (`http://localhost:8501`) serta terminal uji `pytest`.
- [ ] **Update Otomatis Daftar Isi, Daftar Gambar, dan Daftar Tabel:** Di Microsoft Word tekan `Ctrl+A` lalu tekan `F9` (pilih *Update entire table* jika diminta) agar seluruh nomor halaman pada Daftar Isi, Daftar Gambar, dan Daftar Tabel terisi akurat.
- [ ] **Cek Caption dan Rujukan Teks:** Pastikan tidak ada *caption* tabel terpisah ke halaman berbeda dari tabelnya, tidak ada *caption* gambar terpisah dari gambarnya, dan seluruh `Tabel X.Y` serta `Gambar X.Y` dirujuk di paragraf terkait beserta interpretasinya.
- [ ] **Verifikasi Kejujuran & Sumber Angka:** Pastikan tidak ada angka yang dikarang atau diubah; seluruh angka berasal langsung dari `reports/tables/*.csv` dan `dataset/docs/*`.
- [ ] **Cek Referensi & Anti-Plagiarisme:** Periksa kelima referensi format IEEE di Daftar Pustaka (tidak ada tanda `[VERIFIKASI]` tersisa), pastikan sitasi UCI (DOI `10.24432/C52P4X`, CC BY 4.0) dan ucapan terima kasih kepada 4 peneliti utama (Janosi, Steinbrunn, Pfisterer, Detrano) tercantum utuh.
- [ ] **Verifikasi Kelengkapan 4 Produk Akhir sebelum ZIP:**
  1. **Produk 1 (Dataset):** `dataset/raw/` (tidak diubah + `MANIFEST.md`), `dataset/clean/*.csv`, `dataset/docs/kamus_data.md`, `dataset/docs/cleaning_log.csv`.
  2. **Produk 2 (Source Code):** `src/*.py`, `tests/test_inference.py`, `requirements.txt`, `README.md` (uji ulang `python -m pytest -v tests/test_inference.py` -> 6 passed).
  3. **Produk 3 (Aplikasi):** `app/app.py`, `app/ui_components.py`, `.streamlit/config.toml`, dan `models/` (uji ulang `streamlit run app/app.py`).
  4. **Produk 4 (Laporan):** `laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx` (dan ekspor PDF jika diminta dosen) beserta `laporan/*.md`.
