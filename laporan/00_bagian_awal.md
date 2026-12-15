# HALAMAN SAMPUL

**LAPORAN PROJECT**

**PREDIKSI PENYAKIT JANTUNG PADA EMPAT INSTITUSI MEDIS MENGGUNAKAN FEDERATED LEARNING (FEDAVG) PADA DATA NON-IID**

Disusun untuk Memenuhi Tugas Studi Kasus Kelompok (*Case Based Method*)  
Mata Kuliah Pembelajaran Mesin (INF11123)  
Dosen Pengampu: Marisha Pertiwi, S.Tr.Kom., M.Kom [tambahkan dosen lain jika ada]

`[TEMPEL LOGO UMRAH]`

Disusun oleh:  
**[NAMA KELOMPOK]**  
[NAMA ANGGOTA 1] – [NIM 1]  
[NAMA ANGGOTA 2] – [NIM 2]  
[NAMA ANGGOTA 3] – [NIM 3]  
[NAMA ANGGOTA 4] – [NIM 4]  
[NAMA ANGGOTA 5] – [NIM 5]  
[NAMA ANGGOTA 6] – [NIM 6] *(hapus yang tidak terpakai)*

**PROGRAM STUDI INFORMATIKA**  
**JURUSAN TEKNIK ELEKTRO DAN INFORMATIKA**  
**FAKULTAS TEKNIK DAN TEKNOLOGI KEMARITIMAN**  
**UNIVERSITAS MARITIM RAJA ALI HAJI**  
**[KOTA]**  
**[TAHUN]**

---

# LEMBAR PENGESAHAN

Laporan *Project* Studi Kasus Kelompok (*Case Based Method*) dengan judul **"Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID"** telah disusun dan disahkan untuk memenuhi persyaratan evaluasi pada Mata Kuliah Pembelajaran Mesin (INF11123), Program Studi Informatika, Jurusan Teknik Elektro dan Informatika, Fakultas Teknik dan Teknologi Kemaritiman, Universitas Maritim Raja Ali Haji.

| Keterangan | Isian |
|---|---|
| Nama Kelompok | [NAMA KELOMPOK] |
| Anggota 1 | [NAMA ANGGOTA 1] – [NIM 1] |
| Anggota 2 | [NAMA ANGGOTA 2] – [NIM 2] |
| Anggota 3 | [NAMA ANGGOTA 3] – [NIM 3] |
| Anggota 4 | [NAMA ANGGOTA 4] – [NIM 4] |
| Anggota 5 | [NAMA ANGGOTA 5] – [NIM 5] |
| Anggota 6 | [NAMA ANGGOTA 6] – [NIM 6] *(hapus yang tidak terpakai)* |
| Mata Kuliah | Pembelajaran Mesin (INF11123) |
| Program Studi | Informatika, Universitas Maritim Raja Ali Haji |


[KOTA], [TAHUN]

**Mengetahui / Mengesahkan,**  
Dosen Pengampu Mata Kuliah: **Marisha Pertiwi, S.Tr.Kom., M.Kom** [tambahkan dosen lain jika ada]  
Perwakilan Kelompok: **[NAMA ANGGOTA 1] – [NIM 1]** (`[NAMA KELOMPOK]`)

---

# KATA PENGANTAR

Puji dan syukur dipanjatkan ke hadirat Tuhan Yang Maha Esa karena atas rahmat dan karunia-Nya, Laporan *Project* studi kasus kelompok (*Case Based Method*) berjudul **"Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID"** dapat diselesaikan dengan baik dan tepat waktu. Laporan ini disusun sebagai salah satu dari empat produk akhir wajib pada Mata Kuliah Pembelajaran Mesin (INF11123), Program Studi Informatika, Fakultas Teknik dan Teknologi Kemaritiman, Universitas Maritim Raja Ali Haji.

Pelaksanaan proyek ini mengintegrasikan sepuluh tahapan alur kerja *Data Science* dan *Machine Learning* secara sistematis, mulai dari pengumpulan dan validasi data mentah empat rumah sakit dari repositori UCI, pembuktian kuantitatif sifat *Non-IID* lintas institusi, pembersihan dan prapemrosesan data terdesentralisasi yang menjaga privasi pasien, pelatihan serta evaluasi komparatif tiga skenario eksperimen (*Local-only*, *Centralized*, serta *Federated Learning* berbasis *FedAvg* dan *FedProx*), hingga penerapan aplikasi web interaktif berbasis Streamlit.

Tim penyusun menyampaikan terima kasih yang sebesar-besarnya kepada Ibu **Marisha Pertiwi, S.Tr.Kom., M.Kom** [tambahkan dosen lain jika ada] selaku Dosen Pengampu Mata Kuliah Pembelajaran Mesin (INF11123) atas arahan, bimbingan metodologis, dan kerangka evaluasi yang diberikan selama perkuliahan berlangsung. Ucapan terima kasih juga disampaikan kepada para peneliti utama pengumpul dataset *Heart Disease* UCI (Andras Janosi, M.D.; William Steinbrunn, M.D.; Matthias Pfisterer, M.D.; dan Robert Detrano, M.D., Ph.D.) yang telah menyediakan data terbuka berlisensi CC BY 4.0 bagi komunitas akademik.

Tim penyusun menyadari bahwa laporan ini masih memiliki keterbatasan, baik dari sisi skala data historis maupun simulasi komputasi dalam satu proses. Oleh karena itu, kritik dan saran yang membangun sangat diharapkan demi penyempurnaan penelitian lanjutan pada bidang pembelajaran mesin terdesentralisasi di ranah kesehatan.

[KOTA], [TAHUN]

[NAMA KELOMPOK]

# ABSTRAK

Pembangunan model prediksi penyakit jantung lintas rumah sakit sering terhambat oleh regulasi privasi rekam medis yang melarang pemindahan data mentah pasien ke server terpusat, sekaligus tantangan heterogenitas statistik (*Non-Independent and Identically Distributed* atau *Non-IID*) antar institusi. Proyek ini merancang, mengimplementasikan, dan mengevaluasi sistem klasifikasi biner risiko penyakit jantung berbasis *Federated Learning* menggunakan algoritma *Federated Averaging* (*FedAvg*) serta pembanding *Federated Proximal* (*FedProx*) pada empat institusi medis dalam dataset *Heart Disease* UCI (Cleveland Clinic Foundation, Hungarian Institute of Cardiology Budapest, University Hospital Zurich, dan V.A. Medical Center Long Beach; 920 baris mentah menjadi 918 baris bersih setelah penghapusan dua baris duplikat identik). Mengikuti sepuluh tahap *Data Science* yang ketat terhadap pencegahan *data leakage*, prapemrosesan numerik dijalankan secara terdesentralisasi melalui agregasi statistik ringkas (*n*, jumlah, dan jumlah kuadrat) dari partisi latih saja, menghasilkan 36 fitur masukan bagi arsitektur *Multilayer Perceptron* (MLP) PyTorch (`36 -> 32 -> 16 -> 1`, 1.729 parameter) yang dievaluasi pada lima *random seed* (`42, 123, 456, 789, 2024`). Pengujian kuantitatif membuktikan sifat *Non-IID* ekstrem antar rumah sakit, ditandai oleh *label skew* signifikan (Chi-Square = 157,38; *p* = 6,73×10⁻³⁴; Cramér's *V* = 0,4136; proporsi positif 36,05% di Hungarian hingga 93,50% di Switzerland) serta perbedaan pola nilai hilang yang tajam. Pada evaluasi data uji (*Global Test Micro* lintas lima *seed*), skenario *Centralized* sebagai batas atas teoretis yang melanggar privasi meraih *Accuracy* 0,8374 ± 0,0166, *F1-Score* 0,8562 ± 0,0122, dan *ROC-AUC* 0,9147 ± 0,0157. Skenario *FedAvg* memperoleh *Accuracy* 0,8101 ± 0,0242, *F1-Score* 0,8328 ± 0,0218, dan *ROC-AUC* 0,8911 ± 0,0176 (sedikit di bawah *Local-only* pada akurasi gabungan akibat *client drift*), sementara penambahan regularisasi proksimal *FedProx* (μ = 0,1) berhasil melampaui *Local-only* pada *ROC-AUC* (0,8980 ± 0,0138 vs 0,8941 ± 0,0199) dan *Specificity* (0,8097 ± 0,0608 vs 0,7871 ± 0,0476) dengan total biaya komunikasi kurang dari 1 MB (rata-rata 853,69–950,95 KB). Institusi dengan kualitas data mentah tersulit, yaitu V.A. Medical Center Long Beach, memperoleh manfaat terbesar dari *FedAvg* dengan lonjakan *Accuracy* +6,00 poin persentase (0,7067 menjadi 0,7667) dan *F1-Score* +5,91 poin persentase (0,7913 menjadi 0,8504). Seluruh model dan hasil telah diterapkan dalam aplikasi web interaktif Streamlit dengan *disclaimer* tegas bahwa sistem berbasis data historis era 1980-an ini bukan merupakan alat diagnosis medis.

**Kata Kunci:** *Federated Learning*, *FedAvg*, *FedProx*, *Non-IID*, Penyakit Jantung, *Multilayer Perceptron*, Privasi Medis.

# DAFTAR ISI

*Catatan Word: Daftar Isi pada berkas `.docx` telah menggunakan field dinamis `TOC`. Buka di Microsoft Word, tekan `Ctrl+A` lalu `F9` (atau klik kanan -> Update Field) untuk mengisi nomor halaman otomatis.*

- HALAMAN SAMPUL
- LEMBAR PENGESAHAN
- KATA PENGANTAR
- ABSTRAK
- DAFTAR ISI
- DAFTAR GAMBAR
- DAFTAR TABEL
- BAB I PENDAHULUAN (1.1, 1.2, 1.3)
- BAB II TINJAUAN PUSTAKA (2.1, 2.2, 2.3, 2.4)
- BAB III METODOLOGI (3.1, 3.2, 3.3, 3.4)
- BAB IV HASIL DAN PEMBAHASAN (4.1 s.d. 4.9)
- BAB V PENUTUP (5.1, 5.2, 5.3)
- DAFTAR PUSTAKA
- LAMPIRAN (Lampiran 1 s.d. Lampiran 6)

# DAFTAR GAMBAR

- **Gambar 3.1** Diagram Alur 10 Tahap Data Science dan Pemetaan ke Empat Produk Akhir Wajib
- **Gambar 3.2** Arsitektur Simulasi Federated Learning (Client–Server) pada Empat Institusi Medis
- **Gambar 4.1** Distribusi Label Skew Target Biner dan Keparahan num (0–4) Antar Empat Institusi
- **Gambar 4.2** Peta Persentase Missing Value per Fitur dan per Institusi (Data Mentah)
- **Gambar 4.3** Distribusi Overlay Lima Fitur Numerik Antar Empat Institusi Medis
- **Gambar 4.4** Distribusi Proporsi Fitur Kategorikal dan Biner Antar Empat Institusi
- **Gambar 4.5** Boxplot Fitur Numerik Menurut Kelas Target Biner pada Empat Institusi
- **Gambar 4.6** Heatmap Matriks Korelasi Spearman Antar Atribut pada Masing-Masing Institusi
- **Gambar 4.7** Kurva Konvergensi Global Validation Loss, ROC-AUC, dan Per-Client Loss FedAvg dan FedProx
- **Gambar 4.8** Perbandingan F1-Score dan ROC-AUC Data TEST Antar Skenario per Institusi (Mean ± Std, 5 Seed)
- **Gambar 4.9** Confusion Matrix Kumulatif Lintas Lima Seed pada Global Test (Total 695 Prediksi per Skenario)
- **Gambar 4.10** Kurva ROC Global Test Lintas Lima Seed untuk Seluruh Skenario Eksperimen
- **Gambar 4.11** Visualisasi Empat Kelompok Ablation Study pada Global Test (F1-Score, ROC-AUC, dan Komunikasi)
- **Gambar 4.12** Peringkat Grouped Permutation Importance Model Global FedAvg Berdasarkan Penurunan ROC-AUC dan F1-Score
- **Gambar 4.13** Tampilan Menu Beranda Aplikasi Streamlit (Monitor EKG Konseptual dan Diagram Cara Kerja)
- **Gambar 4.14** Tampilan Menu Prediksi Aplikasi Streamlit (Form 13 Atribut, Pilihan Model, dan Probabilitas)
- **Gambar 4.15** Tampilan Menu Simulasi FL Aplikasi Streamlit (Kontrol Parameter dan Kurva Konvergensi)
- **Gambar 4.16** Tampilan Menu Hasil & Dataset serta Menu Tentang Aplikasi Streamlit
- **Gambar 4.17** Bukti Eksekusi Perintah Terminal Pipeline Data Collection dan Smoke Test Pytest

# DAFTAR TABEL

- **Tabel 2.1** Ringkasan Empat Institusi Medis dan Distribusi Label Referensi Dokumentasi UCI
- **Tabel 3.1** Pemetaan 10 Tahap Data Science terhadap Modul Kode, Artefak, dan Produk Akhir
- **Tabel 3.2** Spesifikasi Lingkungan Komputasi dan Versi Pustaka Python Terverifikasi
- **Tabel 3.3** Konfigurasi Arsitektur Model, Seed Eksperimen, dan Grid Hyperparameter
- **Tabel 4.1** Inventarisasi Berkas Mentah UCI, Format, Jumlah Baris, dan Hash Integritas SHA-256
- **Tabel 4.2** Validasi Distribusi Label Asli num (0–4) dan Target Biner terhadap Dokumentasi UCI
- **Tabel 4.3** Perbandingan Profil Kualitas Data Mentah Antar Empat Institusi Medis
- **Tabel 4.4** Kuantifikasi Label Skew Antar Institusi Menggunakan TVD dan Jensen–Shannon Divergence
- **Tabel 4.5** Ringkasan Uji Kolmogorov–Smirnov Dua Sampel pada Fitur Numerik (Koreksi Bonferroni 6 Pasangan)
- **Tabel 4.6** Hasil Uji Chi-Square Independensi dan Cramér's V Fitur Kategorikal, Biner, dan Target
- **Tabel 4.7** Perbandingan Profil Dataset Sebelum dan Sesudah Data Cleaning per Institusi
- **Tabel 4.8** Audit Seleksi Fitur Bebas Label (Missing Rate, Variansi, VIF, Kolinearitas, dan Keputusan)
- **Tabel 4.9** Distribusi Jumlah Sampel dan Kelas Hasil Stratified Split 70/15/15 per Institusi (5 Seed Identik)
- **Tabel 4.10** Statistik Standardisasi Numerik Global Federated Hasil Fitting Eksklusif pada Partisi Train (SEED = 42)
- **Tabel 4.11** Hasil Grid Tuning Hyperparameter pada Global Validation (SEED = 42; Data Test Tidak Disentuh)
- **Tabel 4.12** Ringkasan Performa Global Validation Lintas Lima Seed (Mean ± Std)
- **Tabel 4.13** Ringkasan Biaya Komunikasi Skenario Federated Learning Lintas Lima Seed (4 Client, Float32)
- **Tabel 4.14** Perbandingan Kinerja Data TEST: Global Micro dan Macro-Client (Mean ± Std, 5 Seed)
- **Tabel 4.15** Perbandingan Kinerja Data TEST per Institusi Medis (Mean ± Std, 5 Seed)
- **Tabel 4.16** Hasil Ablation Study pada Global Test Lintas Lima Seed (Local Epochs, Ronde, FedProx mu, dan Fitur Turunan)
- **Tabel 4.17** Peringkat Grouped Permutation Importance Model Global FedAvg pada 13 Fitur Asli (5 Seed x 20 Ulang)
- **Tabel L.1** Matriks Kontribusi Anggota Kelompok [NAMA KELOMPOK]
- **Tabel L.2** Kamus Data 14 Atribut Standar UCI Heart Disease dan Target Biner
- **Tabel L.3** Log Pembersihan Data per Institusi (dataset/docs/cleaning_log.csv)
