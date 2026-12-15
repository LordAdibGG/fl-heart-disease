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

---

# BAB I PENDAHULUAN

Bab ini menetapkan fondasi konseptual dan ruang lingkup studi kasus yang mendasari seluruh sepuluh tahap *Data Science* serta mengarahkan penyusunan empat produk akhir wajib proyek, yaitu Produk 1 (Dataset terkurasi), Produk 2 (*Source Code* modular), Produk 3 (Aplikasi Streamlit yang dapat dijalankan), dan Produk 4 (Laporan *Project* akademik).

## 1.1 Latar Belakang

Penyakit jantung koroner merupakan salah satu penyebab utama morbiditas dan mortalitas global sehingga pemodelan prediktif berbasis rekaman klinis menjadi topik strategis dalam pembelajaran mesin medis. Metode *supervised learning* klasik seperti *Multilayer Perceptron* (MLP) umumnya mengasumsikan bahwa seluruh data pasien dari berbagai rumah sakit dapat dikumpulkan ke dalam satu server terpusat (*centralized learning*) sebelum proses pelatihan dijalankan. Namun, pada praktik klinis nyata, rekam medis pasien dilindungi oleh ketentuan etika dan regulasi privasi data kesehatan sehingga institusi medis tidak diperkenankan memindahkan atau menggabungkan data mentah pasien lintas rumah sakit.

Di sisi lain, melatih model secara terpisah di masing-masing rumah sakit (*local-only learning*) sering menghasilkan kemampuan generalisasi yang lemah, terutama pada fasilitas kesehatan dengan jumlah sampel terbatas, ketidakseimbangan kelas yang tajam, atau tingkat kekosongan atribut (*missing value*) yang tinggi. *Federated Learning* hadir sebagai paradigma pembelajaran mesin terdesentralisasi yang memungkinkan beberapa institusi (*client*) melatih model secara kolaboratif melalui pertukaran pembaruan parameter bobot model ke server koordinator tanpa memindahkan satu pun baris data mentah pasien [1]. Algoritma dasar *Federated Averaging* (*FedAvg*) mengagregasi bobot lokal secara proporsional terhadap jumlah sampel latih tiap institusi, sementara ekstensi *Federated Proximal* (*FedProx*) menambahkan suku regularisasi proksimal untuk menekan penyimpangan pembaruan lokal (*client drift*) pada kondisi data heterogen [2].

Dataset *Heart Disease* dari UCI Machine Learning Repository [4] merepresentasikan skenario kolaborasi lintas institusi yang realistis karena secara alami terdiri atas empat basis data independen dari empat pusat medis internasional, yakni Cleveland Clinic Foundation (303 baris), Hungarian Institute of Cardiology di Budapest (294 baris), University Hospital Zurich di Switzerland (123 baris), dan V.A. Medical Center di Long Beach (200 baris) [3]. Keempat institusi ini menunjukkan sifat *Non-Independent and Identically Distributed* (*Non-IID*) yang sangat mencolok, mulai dari ketimpangan distribusi kelas positif (*label skew*) hingga perbedaan drastis kelengkapan pemeriksaan klinis lanjutan. Oleh karena itu, studi kasus kelompok (*Case Based Method*) pada Mata Kuliah Pembelajaran Mesin (INF11123) ini dirancang untuk menginvestigasi secara empiris dan jujur kinerja *FedAvg* serta *FedProx* dibandingkan dengan skenario *Local-only* dan batas atas *Centralized* pada data medis *Non-IID*, sekaligus menghasilkan empat produk akhir terpadu yang dapat direproduksi.

## 1.2 Rumusan Masalah dan Tujuan

Berdasarkan uraian latar belakang di atas, permasalahan yang dikaji dalam proyek ini dirumuskan ke dalam empat pertanyaan penelitian utama sebagai berikut:

1. Bagaimana karakteristik statistik dan bukti kuantitatif sifat *Non-IID* (meliputi *label skew*, pergeseran distribusi fitur, dan pola *missing value*) pada keempat institusi medis dalam dataset *Heart Disease* UCI?
2. Bagaimana merancang alur *data cleaning*, prapemrosesan terdesentralisasi berbasis agregasi statistik ringkas, pemisahan data (*data splitting*), serta pemodelan *Federated Learning* (*FedAvg* dan *FedProx*) yang bebas dari kebocoran data (*data leakage*) tanpa menggabungkan data mentah pasien?
3. Bagaimana perbandingan kinerja klasifikasi biner risiko penyakit jantung antara skenario *Local-only*, *Centralized* (sebagai batas atas teoretis yang melanggar privasi), *FedAvg*, dan *FedProx* lintas lima *random seed* pada evaluasi *Global Test*, *Macro-Client*, dan per institusi, serta bagaimana pengaruh *local epochs*, jumlah ronde, parameter proksimal μ, dan fitur turunan terhadap performa serta biaya komunikasi?
4. Bagaimana mengemas model terlatih, simulasi *Federated Learning*, dan dokumentasi eksperimen ke dalam aplikasi web interaktif Streamlit yang mudah dijalankan serta memenuhi prinsip transparansi dan etika penggunaan data medis historis?

Sejalan dengan rumusan masalah tersebut, tujuan pelaksanaan proyek ini adalah sebagai berikut:

1. Mengidentifikasi dan membuktikan secara kuantitatif derajat heterogenitas *Non-IID* antar empat rumah sakit menggunakan uji Kolmogorov–Smirnov dua sampel, uji Chi-Square independensi, *Cramér's V*, *Total Variation Distance* (TVD), dan *Jensen–Shannon Divergence* (JSD).
2. Membangun pipa prapemrosesan terdesentralisasi (*FederatedStatsClient* dan *FederatedStatsServer*) dan simulasi *Client*–*Server* (*FederatedClient* dan *FederatedServer*) dengan validasi *assertion* anti-*data leakage* dan reproduksibilitas deterministik.
3. Mengevaluasi secara objektif dan komprehensif keunggulan, kelemahan, *client drift*, institusi yang paling diuntungkan, *ablation study*, *permutation importance*, serta *trade-off* biaya komunikasi dan privasi antar skenario eksperimen.
4. Membangun dan memverifikasi empat produk akhir wajib secara utuh, termasuk aplikasi Streamlit (`app/app.py`) yang dapat dijalankan dengan satu perintah beserta uji otomatis (*smoke test*) dan laporan akademik lengkap.

## 1.3 Batasan Masalah dan Manfaat

Agar pelaksanaan studi kasus terarah dan terukur, proyek ini menerapkan sejumlah batasan teknis dan metodologis sebagai berikut: (a) dataset dibatasi pada versi standar 14 atribut (13 fitur klinis dan 1 target `num` yang dipetakan menjadi target biner `0` untuk `num = 0` dan `1` untuk `num` 1–4) dari empat institusi resmi UCI [4]; (b) simulasi *Federated Learning* dijalankan dalam satu proses Python pada perangkat CPU lokal tanpa komunikasi jaringan fisik sungguhan, namun struktur kode memisahkan secara tegas objek data *Client* dan *Server*; (c) arsitektur model dibatasi pada *Multilayer Perceptron* (MLP) PyTorch (`input -> 32 -> 16 -> 1`, aktivasi ReLU, *dropout* 0,2) dengan fungsi *loss* `BCEWithLogitsLoss` berbobot `pos_weight` lokal; dan (d) seluruh eksperimen bersifat akademik menggunakan data historis era 1980-an sehingga model maupun aplikasi **bukan merupakan alat diagnosis medis**.

Secara akademik, proyek ini memberikan pemahaman menyeluruh bagi mahasiswa Informatika mengenai penerapan sepuluh tahap *Data Science* pada persoalan medis *Non-IID*, pencegahan kebocoran data secara disiplin, serta dinamika algoritma *FedAvg* dan *FedProx*. Secara praktis dan teknis, proyek ini menghasilkan repositori kode modular yang dapat direproduksi penuh (`SEED = 42` dan lima *seed* evaluasi), dokumentasi dataset yang transparan (termasuk *MANIFEST* SHA-256, kamus data, dan log pembersihan), serta prototipe antarmuka Streamlit interaktif yang dapat dimanfaatkan sebagai sarana demonstrasi edukatif konsep *Federated Learning* di lingkungan perkuliahan.

---

# BAB II TINJAUAN PUSTAKA

Bab ini menguraikan landasan teori yang menopang tahap *Data Understanding* (Tahap 2), *Exploratory Data Analysis* (Tahap 3), *Model Training* (Tahap 8), dan *Model Evaluation* (Tahap 9), yang berkontribusi langsung pada penyusunan Produk 2 (*Source Code*) dan Produk 4 (Laporan *Project*).

## 2.1 Supervised Classification dan Multilayer Perceptron

*Supervised classification* merupakan cabang pembelajaran mesin yang mempelajari fungsi pemetaan dari vektor fitur masukan *x* ke label kelas diskrit *y* berdasarkan himpunan data berlabel [5]. Pada klasifikasi biner risiko penyakit jantung, keluaran model berupa skor probabilitas terkalibrasi *p* dalam rentang [0, 1] yang merepresentasikan kemungkinan keberadaan penyempitan arteri koroner (*kelas 1*) terhadap kondisi tanpa penyempitan signifikan (*kelas 0*). Keputusan kelas diskrit diperoleh melalui perbandingan probabilitas terhadap ambang keputusan standar sebesar 0,50.

*Multilayer Perceptron* (MLP) atau *feedforward neural network* terdiri atas lapisan masukan, satu atau lebih lapisan tersembunyi (*hidden layer*) dengan transformasi afin diikuti fungsi aktivasi nonlinear, serta lapisan keluaran [5]. Aktivasi *Rectified Linear Unit* (ReLU), *f(z) = max(0, z)*, banyak dipilih karena menghindari saturasi gradien pada wilayah positif dan efisien secara komputasi di perangkat CPU. Untuk mencegah *overfitting* pada dataset medis berukuran kecil, teknik regularisasi *Dropout* menonaktifkan secara acak sebagian neuron (misalnya 20%) pada setiap langkah pelatihan, disertai regularisasi *weight decay* (L2) pada pengoptimal *Adam* [5].

Fungsi objektif yang digunakan pada klasifikasi biner berbasis logit mentah *z* adalah *Binary Cross-Entropy with Logits* (`BCEWithLogitsLoss`), yang menggabungkan fungsi sigmoid dan entropi silang secara stabil secara numerik. Guna mengatasi ketidakseimbangan kelas pada masing-masing rumah sakit, parameter pembobotan kelas positif `pos_weight` ditetapkan sebesar rasio jumlah sampel kelas negatif terhadap jumlah sampel kelas positif pada data latih lokal (`n_neg / n_pos`), seperti dinyatakan pada Persamaan (2.1).


> *L_BCE(z, y) = -[ w_pos * y * log(sigma(z)) + (1 - y) * log(1 - sigma(z)) ]*  **(2.1)**

Pada Persamaan (2.1), *sigma(z) = 1 / (1 + exp(-z))* adalah fungsi aktivasi sigmoid dan *w_pos = n_neg / n_pos* bertindak sebagai penyeimbang penalti kesalahan kelas minoritas di setiap institusi.

## 2.2 Federated Learning (FedAvg, FedProx, dan Data Non-IID)

*Federated Learning* (FL) adalah kerangka pembelajaran mesin terdesentralisasi yang melatih satu model global bersama lintas *K* institusi (*client*) di bawah koordinasi server pusat, sambil menjaga data mentah tetap tersimpan secara lokal di masing-masing *client* [1]. Secara matematis, FL meminimalkan fungsi objektif global berbentuk rata-rata berbobot dari fungsi objektif lokal *F_k(w)* pada setiap *client* *k* dengan jumlah sampel latih *n_k* dan total sampel *N = Sum_k n_k*, sebagaimana dinyatakan pada Persamaan (2.2).


> *min_w F(w) = Sum_{k=1..K} (n_k / N) * F_k(w)*  **(2.2)**

Algoritma *Federated Averaging* (*FedAvg*) yang diperkenalkan oleh McMahan *et al.* [1] menyelesaikan Persamaan (2.2) melalui serangkaian ronde komunikasi. Pada setiap ronde *t*, server menyebarkan bobot global terkini *w^(t)* ke *client* peserta; setiap *client* menjalankan pelatihan lokal berbasis gradien selama *E* *local epochs* pada data lokalnya menghasilkan bobot *w_k^(t+1)*; lalu server mengagregasi seluruh pembaruan bobot tersebut menggunakan rata-rata berbobot jumlah sampel seperti pada Persamaan (2.3).


> *w^(t+1) = Sum_{k=1..K} (n_k / N) * w_k^(t+1)*  **(2.3)**

Meskipun efisien secara komunikasi pada data homogen (*Independent and Identically Distributed* atau IID), *FedAvg* rentan mengalami degradasi konvergensi pada kondisi *Non-IID*, yaitu ketika distribusi bersama *P_k(x, y)* berbeda antar *client* [2]. Dalam konteks medis lintas rumah sakit, heterogenitas *Non-IID* muncul dalam empat wujud utama: (1) *label distribution skew* (perbedaan prevalensi penyakit antar rumah sakit), (2) *feature distribution skew* (perbedaan demografi usia atau profil fisiologis pasien), (3) *quantity skew* (perbedaan jumlah rekam pasien antar fasilitas), dan (4) *missingness skew* (perbedaan ketersediaan alat uji diagnostik lanjutan seperti fluoroskopi atau pemindaian talium). Ketika *local epochs* (*E*) terlalu besar pada data *Non-IID*, bobot lokal setiap *client* bergeser menuju optimum lokal masing-masing (*client drift*), sehingga rata-rata bobot di server melenceng dari optimum global [2].

Untuk meredam *client drift*, Li *et al.* [2] mengusulkan algoritma *Federated Proximal* (*FedProx*) yang menambahkan suku penalti proksimal kuadratik pada fungsi objektif lokal setiap *client* seperti pada Persamaan (2.4).


> *h_k(w; w^(t)) = F_k(w) + (mu / 2) * || w - w^(t) ||_2^2*  **(2.4)**

Parameter hiperparameter μ ≥ 0 mengatur seberapa kuat bobot lokal ditahan agar tidak menjauh dari bobot global *w^(t)*. Apabila μ = 0, *FedProx* secara matematis identik dengan *FedAvg*. Sebaliknya, nilai μ > 0 (misalnya 0,01 atau 0,1) membatasi penyimpangan pembaruan lokal tanpa menambah biaya komunikasi sedikit pun karena suku proksimal dihitung sepenuhnya di sisi *client* [2].

## 2.3 Metrik Evaluasi

Evaluasi klasifikasi biner pada domain medis tidak cukup bertumpu pada *accuracy* semata, terutama apabila prevalensi penyakit sangat timpang antar institusi seperti Switzerland (93,50% positif). Oleh sebab itu, proyek ini mengadopsi rangkaian metrik menyeluruh berbasis *confusion matrix* yang terdiri atas *True Positive* (TP), *True Negative* (TN), *False Positive* (FP), dan *False Negative* (FN):

- **Accuracy** = `(TP + TN) / (TP + TN + FP + FN)`: proporsi total prediksi benar di seluruh sampel uji.
- **Precision** = `TP / (TP + FP)`: proporsi pasien yang diprediksi berisiko dan benar-benar positif penyakit jantung.
- **Recall (Sensitivity)** = `TP / (TP + FN)`: kemampuan model mendeteksi pasien positif secara benar; sangat krusial di ranah klinis karena *False Negative* berarti kasus penyakit jantung terlewat.
- **Specificity** = `TN / (TN + FP)`: kemampuan model mengenali pasien sehat (kelas negatif) secara benar, mencegah *over-prediction* kelas mayoritas.
- **F1-Score** = `2 * (Precision * Recall) / (Precision + Recall)`: rata-rata harmonik antara *precision* dan *recall*.
- **ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*): ukuran kemampuan diskriminasi probabilitas model lintas seluruh ambang keputusan (*threshold-independent*), dihitung aman dengan penanganan `NaN` apabila suatu partisi uji hanya memuat satu kelas unik.

Pada evaluasi multi-*client*, proyek ini melaporkan tiga sudut pandang secara serempak: (1) *Global Test (Micro)* yang menggabungkan seluruh prediksi uji lintas empat rumah sakit untuk menilai performa populasi total secara stabil, (2) *Macro-Client* yang menghitung rata-rata aritmetika metrik keempat institusi agar institusi kecil mendapat bobot setara, dan (3) evaluasi *per-client* untuk memetakan institusi mana yang memperoleh manfaat atau justru mengalami *negative transfer*. Seluruh metrik dilaporkan sebagai *mean ± standard deviation* lintas lima *random seed* guna mengendalikan variansi sampel kecil.

## 2.4 Dataset Heart Disease UCI

Dataset *Heart Disease* dipublikasikan melalui UCI Machine Learning Repository oleh Janosi, Steinbrunn, Pfisterer, dan Detrano (1989) dengan pengenal objek digital (DOI) `https://doi.org/10.24432/C52P4X` di bawah lisensi terbuka **Creative Commons Attribution 4.0 International (CC BY 4.0)** [4]. Studi pionir mengenai penerapan algoritma probabilistik lintas negara pada kumpulan data ini dipublikasikan oleh Detrano *et al.* pada jurnal *American Journal of Cardiology* volume 64 halaman 304–310 tahun 1989 [3]. Meskipun arsip mentah memuat 76 atribut, literatur pembelajaran mesin secara konsisten memakai subset resmi 14 atribut standar (13 fitur klinis ditambah label angiografi `num` bernilai 0 hingga 4) karena salinan 76 atribut pada sebagian institusi diketahui pernah mengalami kerusakan catatan di repositori asli.

Distribusi referensi jumlah baris dan kelas `num` (0 sampai 4) menurut dokumentasi resmi UCI (`heart-disease.names`) yang dijadikan tolok ukur validasi integritas data disajikan pada Tabel 2.1.


**Tabel 2.1 Ringkasan Empat Institusi Medis dan Distribusi Label Referensi Dokumentasi UCI**

| Client | Institusi Medis | Total Baris | num=0 | num=1 | num=2 | num=3 | num=4 | Target=1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cleveland | Cleveland Clinic Foundation | 303 | 164 | 55 | 36 | 35 | 13 | 45,87% |
| hungarian | Hungarian Institute of Cardiology, Budapest | 294 | 188 | 37 | 26 | 28 | 15 | 36,05% |
| switzerland | University Hospital, Zurich, Switzerland | 123 | 8 | 48 | 32 | 30 | 5 | 93,50% |
| va_long_beach | V.A. Medical Center, Long Beach | 200 | 51 | 56 | 41 | 42 | 10 | 74,50% |
| Total | Gabungan Empat Institusi | 920 | 411 | 196 | 135 | 135 | 43 | 55,33% |

*Sumber: Dokumentasi resmi UCI Machine Learning Repository (Janosi et al., 1989; DOI: 10.24432/C52P4X).*

Tabel 2.1 memperlihatkan ketimpangan prevalensi kelas positif yang ekstrem sejak dokumentasi sumber: Switzerland memiliki 93,50% kasus positif (hanya 8 pasien kelas negatif dari 123 baris), sedangkan Hungarian hanya 36,05% positif. Ketimpangan ini merupakan tantangan inti *Non-IID* sekaligus alasan perlunya peringatan reliabilitas sampel kecil pada evaluasi *per-client* Switzerland.

Sesuai permintaan resmi penyedia dataset UCI *Heart Disease* [4], penulis menyampaikan penghargaan dan ucapan terima kasih kepada para peneliti utama pengumpul data klinis pada masing-masing institusi: **Andras Janosi, M.D.** (*Hungarian Institute of Cardiology, Budapest*), **William Steinbrunn, M.D.** (*University Hospital, Zurich*), **Matthias Pfisterer, M.D.** (*University Hospital, Basel*), serta **Robert Detrano, M.D., Ph.D.** (*V.A. Medical Center, Long Beach* dan *Cleveland Clinic Foundation*).

---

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

---

# BAB IV HASIL DAN PEMBAHASAN

Bab ini menyajikan hasil nyata dan pembahasan mendalam untuk seluruh rangkaian sepuluh tahap *Data Science*—mulai dari *Data Collection* (Tahap 1), *Data Understanding* (Tahap 2), *Exploratory Data Analysis* (Tahap 3), *Data Cleaning* (Tahap 4), *Data Preprocessing* (Tahap 5), *Feature Selection* (Tahap 6), *Data Splitting* (Tahap 7), *Model Training* (Tahap 8), *Model Evaluation* (Tahap 9), hingga *Deployment* aplikasi web (Tahap 10)—yang menghasilkan Produk 1 (Dataset), Produk 2 (*Source Code*), Produk 3 (Aplikasi Streamlit), dan Produk 4 (Laporan *Project*). Seluruh nilai numerik pada bab ini diambil langsung dari luaran eksekusi skrip proyek yang tersimpan pada `reports/tables/` dan `dataset/docs/`.

## 4.1 Data Collection dan Data Understanding

Tahap *Data Collection* (Tahap 1) dan *Data Understanding* (Tahap 2) bertujuan memastikan keutuhan arsip mentah empat institusi dari UCI Machine Learning Repository [4], memverifikasi kecocokan distribusi label `num` (0–4) terhadap dokumentasi resmi `heart-disease.names`, serta memetakan profil awal kualitas data lintas rumah sakit sebagai fondasi Produk 1 (Dataset). Verifikasi berkas mentah, pencatatan hash integritas SHA-256 ke `dataset/raw/MANIFEST.md`, dan pemrofilan statistik dijalankan melalui perintah `python -m src.data_collect` dilanjutkan `python -m src.data_understanding`.

Audit berkas pada direktori `dataset/raw/` menemukan dua versi berkas 14 atribut untuk institusi Hungarian, yaitu `processed.hungarian.data` dan `reprocessed.hungarian.data`. Pengujian kuantitatif membuktikan bahwa `processed.hungarian.data` telah menggabungkan kelas keparahan `1–4` menjadi kelas `1` (`{0: 188, 1: 106}`), sedangkan `reprocessed.hungarian.data` (pemisah spasi, penanda nilai hilang `-9`) mempertahankan distribusi asli `{0: 188, 1: 37, 2: 26, 3: 28, 4: 15}` yang 100% cocok dengan dokumentasi resmi UCI. Oleh karena itu, berkas `reprocessed.hungarian.data` ditetapkan sebagai sumber resmi *client* Hungarian. Ringkasan keempat berkas mentah terverifikasi disajikan pada Tabel 4.1.


**Tabel 4.1 Inventarisasi Berkas Mentah UCI, Format, Jumlah Baris, dan Hash Integritas SHA-256**

| Client | Nama Berkas Raw | Ukuran (B) | Baris | Penanda Hilang | SHA-256 (16 Karakter Awal) |
| --- | --- | ---: | ---: | --- | --- |
| cleveland | processed.cleveland.data | 18.461 | 303 | Koma; '?' | a74b7efa387bc9d1... |
| hungarian | reprocessed.hungarian.data | 11.058 | 294 | Spasi; '-9' | b699122ef9f81fd0... |
| switzerland | processed.switzerland.data | 4.109 | 123 | Koma; '?' | 834a405ccf5b66ab... |
| va_long_beach | processed.va.data | 6.737 | 200 | Koma; '?' | e7c93d8d0d2acdad... |

*Sumber: dataset/raw/MANIFEST.md hasil eksekusi python -m src.data_collect (hash penuh 64 heksadesimal tersimpan di MANIFEST.md).*

Tabel 4.1 membuktikan bahwa seluruh 920 baris data mentah tersedia utuh tanpa modifikasi berkas sumber. Selanjutnya, validasi distribusi kolom target asli `num` (0 sampai 4) serta hasil pemetaannya ke target biner (`0` = tidak ada penyakit; `1` = ada penyakit) dari `reports/tables/data_understanding_label_dist.csv` disajikan pada Tabel 4.2.


**Tabel 4.2 Validasi Distribusi Label Asli num (0–4) dan Target Biner terhadap Dokumentasi UCI**

| Client | Baris | num=0 | num=1 | num=2 | num=3 | num=4 | Validasi | Positif (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| cleveland | 303 | 164 | 55 | 36 | 35 | 13 | COCOK | 45,87% |
| hungarian | 294 | 188 | 37 | 26 | 28 | 15 | COCOK | 36,05% |
| switzerland | 123 | 8 | 48 | 32 | 30 | 5 | COCOK | 93,50% |
| va_long_beach | 200 | 51 | 56 | 41 | 42 | 10 | COCOK | 74,50% |
| TOTAL_4_CLIENT | 920 | 411 | 196 | 135 | 135 | 43 | COCOK | 55,33% |

*Sumber: reports/tables/data_understanding_label_dist.csv.*

Hasil validasi pada Tabel 4.2 menunjukkan status **COCOK 100%** di seluruh keempat institusi dengan total 920 baris (411 negatif [44,67%] dan 509 positif [55,33%]). Ketimpangan kelas langsung terlihat nyata: University Hospital Zurich (Switzerland) didominasi kasus positif sebesar 93,50% (hanya 8 pasien negatif), V.A. Medical Center Long Beach sebesar 74,50%, Cleveland relatif seimbang (45,87%), sedangkan Hungarian didominasi kelas negatif (36,05% positif). Perbandingan menyeluruh kondisi kualitas data mentah antar institusi dari `reports/tables/data_understanding_client_comparison.csv` disajikan pada Tabel 4.3.


**Tabel 4.3 Perbandingan Profil Kualitas Data Mentah Antar Empat Institusi Medis**

| Client | n | Positif | Sel Hilang (%) | Baris Lengkap (%) | Duplikat | chol=0 | trestbps=0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cleveland | 303 | 45,87% | 6 (0,15%) | 297 (98,02%) | 0 | 0 | 0 |
| hungarian | 294 | 36,05% | 781 (20,43%) | 1 (0,34%) | 1 | 0 | 0 |
| switzerland | 123 | 93,50% | 273 (17,07%) | 0 (0,00%) | 0 | 123 | 0 |
| va_long_beach | 200 | 74,50% | 698 (26,85%) | 1 (0,50%) | 1 | 49 | 1 |

*Sumber: reports/tables/data_understanding_client_comparison.csv. Total sel fitur mentah = 11.960 sel (1.758 sel hilang = 14,70%).*

Tabel 4.3 mengungkap tiga temuan kualitas data mentah yang kritis. Pertama, kelengkapan data sangat timpang antar rumah sakit: 98,02% baris Cleveland lengkap tanpa `NaN`, sementara baris lengkap pada Hungarian hanya 0,34%, VA Long Beach 0,50%, dan Switzerland 0,00%. Kedua, terdeteksi **172 nilai `chol = 0`** (123/123 atau 100% baris Switzerland dan 49/200 atau 24,50% baris VA Long Beach) serta **1 nilai `trestbps = 0`** di VA Long Beach yang mustahil secara fisiologis pada pasien hidup. Ketiga, ditemukan masing-masing 1 baris duplikat persis pada Hungarian dan VA Long Beach serta 1 nilai kode tidak valid `ca = 9,0` pada Hungarian yang seluruhnya diverifikasi untuk dibersihkan pada Tahap 4.

## 4.2 Exploratory Data Analysis dan Bukti Non-IID

Tahap *Exploratory Data Analysis* (Tahap 3) bertujuan memvisualisasikan perbedaan distribusi fitur, label, pola kekosongan, dan struktur korelasi antar keempat rumah sakit serta menyediakan pembuktian statistik kuantitatif atas sifat *Non-IID*. Seluruh visualisasi beresolusi 200 dpi dan tabel uji statistik dihasilkan melalui eksekusi perintah `python -m src.eda`. Gambaran ketimpangan proporsi kelas target (*label skew*) diperlihatkan pada Gambar 4.1.

`[TEMPEL GAMBAR: reports/figures/fig01_label_skew_antar_client.png, Diagram batang komparasi jumlah dan proporsi kelas negatif vs positif serta tingkat keparahan num 0–4 pada Cleveland, Hungarian, Switzerland, dan VA Long Beach.]`

<p align="center"><strong>Gambar 4.1 Distribusi Label Skew Target Biner dan Keparahan num (0–4) Antar Empat Institusi</strong></p>

Gambar 4.1 memperlihatkan kontras distribusi label yang tajam antara Hungarian (dominan kelas 0 sebesar 63,95%) dan Switzerland (dominan kelas 1 sebesar 93,50%). Pola ini berimplikasi langsung pada pelatihan *federated* karena setiap rumah sakit memiliki rasio `pos_weight` lokal yang sangat berlawanan arah. Selanjutnya, ketimpangan pola nilai hilang (*missingness skew*) per fitur dan per institusi ditunjukkan pada Gambar 4.2.

`[TEMPEL GAMBAR: reports/figures/fig02_peta_missing_value.png, Heatmap persentase nilai hilang eksplisit per atribut pada keempat rumah sakit yang menunjukkan missing ekstrem pada ca, thal, slope, dan fbs di luar Cleveland.]`

<p align="center"><strong>Gambar 4.2 Peta Persentase Missing Value per Fitur dan per Institusi (Data Mentah)</strong></p>

Gambar 4.2 menegaskan bahwa fitur pemeriksaan lanjutan seperti fluoroskopi pembuluh darah (`ca`), pemindaian talium (`thal`), dan kemiringan ST (`slope`) hampir lengkap di Cleveland (0%–1,32% hilang), tetapi mengalami tingkat kekosongan sangat tinggi di tiga rumah sakit lain (misalnya `ca` hilang 98,64% di Hungarian, 95,93% di Switzerland, dan 99,00% di VA Long Beach; `fbs` hilang 60,98% di Switzerland). Perbedaan ketersediaan protokol uji klinis ini memperkuat fenomena *Non-IID* struktural. Berikutnya, perbedaan sebaran lima fitur numerik antar institusi ditampilkan melalui kurva kepadatan (*overlay KDE*) pada Gambar 4.3.

`[TEMPEL GAMBAR: reports/figures/fig03_distribusi_numerik_overlay.png, Lima panel kurva KDE/histogram overlay fitur age, trestbps, chol, thalach, dan oldpeak lintas empat rumah sakit.]`

<p align="center"><strong>Gambar 4.3 Distribusi Overlay Lima Fitur Numerik Antar Empat Institusi Medis</strong></p>

Gambar 4.3 menampilkan pergeseran distribusi fitur (*covariate shift*) yang nyata: pasien VA Long Beach berusia jauh lebih tua (rata-rata 59,35 tahun) dibandingkan Hungarian (rata-rata 47,83 tahun), denyut jantung puncak (`thalach`) di Cleveland lebih tinggi dibandingkan VA Long Beach maupun Switzerland, serta puncak lonjakan artifisial pada nilai `0` di panel `chol` akibat penyandian nilai hilang terselubung di Switzerland dan VA Long Beach. Perbedaan komposisi fitur kategorikal dan biner disajikan pada Gambar 4.4.

`[TEMPEL GAMBAR: reports/figures/fig04_distribusi_kategorikal_biner.png, Diagram batang terkelompok proporsi kategori fitur sex, cp, fbs, restecg, exang, slope, ca, dan thal antar empat rumah sakit.]`

<p align="center"><strong>Gambar 4.4 Distribusi Proporsi Fitur Kategorikal dan Biner Antar Empat Institusi</strong></p>

Gambar 4.4 menunjukkan heterogenitas profil klinis dan demografis yang mencolok: pasien VA Long Beach didominasi laki-laki (97,0%), tipe nyeri dada asimtomatik (`cp = 4`) mendominasi Switzerland dan VA Long Beach, serta komposisi hasil EKG istirahat (`restecg`) bergeser kuat antara Cleveland (banyak kategori 2) dan rumah sakit lainnya. Hubungan antara fitur numerik dan kelas target diperlihatkan melalui *boxplot* pada Gambar 4.5, diikuti *heatmap* korelasi *per-client* pada Gambar 4.6.

`[TEMPEL GAMBAR: reports/figures/fig05_boxplot_fitur_vs_target.png, Boxplot perbandingan sebaran age, trestbps, chol, thalach, dan oldpeak antara kelas 0 (tidak ada penyakit) dan kelas 1 (ada penyakit) per rumah sakit.]`

<p align="center"><strong>Gambar 4.5 Boxplot Fitur Numerik Menurut Kelas Target Biner pada Empat Institusi</strong></p>

Gambar 4.5 memperlihatkan bahwa pada institusi dengan proporsi kelas cukup seimbang (Cleveland dan Hungarian), pasien positif penyakit jantung cenderung memiliki nilai `oldpeak` lebih tinggi dan `thalach` lebih rendah. Sebaliknya, pada Switzerland, kotak distribusi kelas 0 sangat sempit dan tidak stabil karena hanya diwakili 8 pasien.

`[TEMPEL GAMBAR: reports/figures/fig06_heatmap_korelasi_per_client.png, Empat panel matriks korelasi Spearman untuk Cleveland, Hungarian, Switzerland, dan VA Long Beach yang memperlihatkan variasi kekuatan hubungan fitur terhadap target.]`

<p align="center"><strong>Gambar 4.6 Heatmap Matriks Korelasi Spearman Antar Atribut pada Masing-Masing Institusi</strong></p>

Gambar 4.6 mengindikasikan terjadinya *concept/correlation shift* ringan antar institusi: atribut `cp`, `exang`, dan `oldpeak` berkorelasi positif kuat dengan target di Cleveland (`r = 0,41–0,47`) dan Hungarian (`r = 0,52–0,58`), namun melemah pada VA Long Beach (`r = 0,27–0,30`) dan sangat teredam di Switzerland akibat minimnya variansi label. Untuk membuktikan sifat *Non-IID* secara objektif, kuantifikasi jarak distribusi label (*Total Variation Distance* dan *Jensen–Shannon Divergence*) dari `reports/tables/eda_non_iid_label_distance.csv` disajikan pada Tabel 4.4.


**Tabel 4.4 Kuantifikasi Label Skew Antar Institusi Menggunakan TVD dan Jensen–Shannon Divergence**

| Cakupan | Pasangan Entitas | P(y=1) 1 | P(y=1) 2 | TVD | JSD (base 2) |
| --- | --- | ---: | ---: | ---: | ---: |
| Antar Client | cleveland vs hungarian | 0,4587 | 0,3605 | 0,0982 | 0,0072 |
| Antar Client | cleveland vs switzerland | 0,4587 | 0,9350 | 0,4762 | 0,2140 |
| Antar Client | cleveland vs va_long_beach | 0,4587 | 0,7450 | 0,2863 | 0,0627 |
| Antar Client | hungarian vs switzerland | 0,3605 | 0,9350 | 0,5744 | 0,2909 |
| Antar Client | hungarian vs va_long_beach | 0,3605 | 0,7450 | 0,3845 | 0,1108 |
| Antar Client | switzerland vs va_long_beach | 0,9350 | 0,7450 | 0,1900 | 0,0512 |
| Client vs Global | cleveland vs GLOBAL_GABUNGAN | 0,4587 | 0,5533 | 0,0945 | 0,0065 |
| Client vs Global | hungarian vs GLOBAL_GABUNGAN | 0,3605 | 0,5533 | 0,1927 | 0,0272 |
| Client vs Global | switzerland vs GLOBAL_GABUNGAN | 0,9350 | 0,5533 | 0,3817 | 0,1510 |
| Client vs Global | va_long_beach vs GLOBAL_GABUNGAN | 0,7450 | 0,5533 | 0,1917 | 0,0294 |

*Sumber: reports/tables/eda_non_iid_label_distance.csv. Uji Chi-Square label lintas 4 client: Chi2 = 157,3814; df = 3; p = 6,73e-34; Cramér's V = 0,4136.*

Tabel 4.4 mengonfirmasi penyimpangan distribusi label yang sangat ekstrem: pasangan paling bertolak belakang adalah Hungarian vs Switzerland (TVD = 0,5744; JSD = 0,2909), sedangkan bila dibandingkan terhadap populasi gabungan (55,33% positif), Switzerland paling menyimpang (TVD = 0,3817; JSD = 0,1510) dan Cleveland paling mendekati rata-rata global (TVD = 0,0945; JSD = 0,0065). Selanjutnya, pembuktian kuantitatif pergeseran fitur numerik menggunakan uji Kolmogorov–Smirnov dua sampel berkoreksi Bonferroni (6 pasangan per fitur, α = 0,05) dari `reports/tables/eda_non_iid_ks_numerik.csv` diringkas pada Tabel 4.5.


**Tabel 4.5 Ringkasan Uji Kolmogorov–Smirnov Dua Sampel pada Fitur Numerik (Koreksi Bonferroni 6 Pasangan)**

| Fitur Numerik | Pasangan Signifikan | Pasangan KS Terbesar | Statistik KS Maks | p-value Bonferroni |
| --- | :---: | --- | ---: | ---: |
| age | 5/6 | hungarian–va_long_beach | 0,5927 | 1,20e-38 |
| trestbps | 1/6 | hungarian–switzerland | 0,2009 | 0,0098 |
| chol | 5/6 | cleveland–switzerland | 1,0000 | 1,81e-109 |
| thalach | 5/6 | cleveland–va_long_beach | 0,5160 | 7,20e-24 |
| oldpeak | 5/6 | hungarian–va_long_beach | 0,3581 | 8,98e-11 |
| chol (nilai > 0) | 0/3 | cleveland–va_long_beach | 0,1241 | 0,5343 |

*Sumber: reports/tables/eda_non_iid_ks_numerik.csv. Total 21/30 (70,0%) pasangan fitur mentah signifikan pada α = 0,05.*

Tabel 4.5 menyajikan dua bukti ilmiah krusial. Pertama, 21 dari 30 pasangan uji numerik mentah (70,0%) berbeda signifikan secara statistik (`age` 5/6 dengan KS puncak 0,5927 antara Hungarian–VA; `thalach` 5/6 dengan KS puncak 0,5160 antara Cleveland–VA; `oldpeak` 5/6). Kedua, uji sensitivitas pada baris terakhir (`chol (nilai > 0)`) menunjukkan **0 dari 3 pasangan terukur yang signifikan** (`p_bonf` = 0,5343 hingga 1,0000), membuktikan secara kuantitatif bahwa anomali KS = 1,0000 pada `chol` mentah bukan disebabkan perbedaan biologis kadar kolesterol, melainkan akibat kode nilai hilang terselubung berupa angka `0`. Hasil uji Chi-Square independensi dan ukuran efek Cramér's *V* untuk fitur kategorikal/biner dari `reports/tables/eda_non_iid_chi2_kategorikal.csv` disajikan pada Tabel 4.6.


**Tabel 4.6 Hasil Uji Chi-Square Independensi dan Cramér's V Fitur Kategorikal, Biner, dan Target**

| Fitur | n Valid | Chi-Square | df | p-value | V (Valid) | V (+Missing) | Signifikan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| sex | 920 | 80,85 | 3 | 2,02e-17 | 0,2964 | 0,2964 | Ya |
| fbs | 830 | 69,37 | 3 | 5,81e-15 | 0,2891 | 0,5198 | Ya |
| exang | 865 | 56,28 | 3 | 3,67e-12 | 0,2551 | 0,3611 | Ya |
| cp | 920 | 125,30 | 9 | 1,09e-22 | 0,2131 | 0,2131 | Ya |
| restecg | 918 | 353,94 | 6 | 2,20e-73 | 0,4391 | 0,3600 | Ya |
| slope | 611 | 111,37 | 6 | 1,05e-21 | 0,3019 | 0,3914 | Ya |
| ca | 310 | 92,16 | 12 | 1,89e-14 | 0,3148 | 0,5589 | Ya |
| thal | 434 | 60,70 | 6 | 3,25e-11 | 0,2644 | 0,4776 | Ya |
| target | 920 | 157,38 | 3 | 6,73e-34 | 0,4136 | - | Ya |

*Sumber: reports/tables/eda_non_iid_chi2_kategorikal.csv. Catatan: pada 'ca' nilai valid, 80% sel memiliki frekuensi ekspektasi < 5 karena ekstremnya missing di 3 RS.*

Tabel 4.6 memperlihatkan bahwa seluruh 9 atribut kategorikal/biner dan target (100%) berbeda sangat signifikan antar rumah sakit (*p* < 10⁻¹⁰). Ketika status nilai hilang dimasukkan sebagai kategori terpisah, nilai Cramér's *V* melonjak tajam pada `ca` (0,3148 menjadi 0,5589), `fbs` (0,2891 menjadi 0,5198), dan `thal` (0,2644 menjadi 0,4776). Berdasarkan rangkaian Gambar 4.1–4.6 dan Tabel 4.4–4.6, dapat dirumuskan tujuh *insight* utama EDA: (1) *label skew* ekstrem (36,05% vs 93,50% positif) memaksa penggunaan `pos_weight` lokal yang bertolak belakang antar institusi; (2) pergeseran demografi usia dan `thalach` menuntut standardisasi global yang konsisten; (3) pola *missing* sangat asimetris sehingga atribut hilang tidak boleh dibuang melainkan direpresentasikan lewat kategori `'missing'` dan indikator eksplisit; (4) `chol = 0` di Switzerland dan VA Long Beach terbukti merupakan nilai hilang terselubung; (5) ukuran sampel tidak merata (*quantity skew*: 13,37% hingga 32,93%) membuat agregasi *FedAvg* didominasi bobot *n_k* Cleveland dan Hungarian; (6) variasi korelasi fitur-target antar rumah sakit memicu risiko *client drift* bila *local epochs* terlalu besar; dan (7) sedikitnya sampel negatif di Switzerland (8 baris) menuntut skema *repeated stratified split* lintas banyak *seed*.

## 4.3 Data Cleaning, Preprocessing, dan Feature Selection

Tahap *Data Cleaning* (Tahap 4), *Data Preprocessing* (Tahap 5), dan *Feature Selection* (Tahap 6) bertujuan membersihkan anomali data secara terpisah di masing-masing *client* tanpa memicu kebocoran data, mendefinisikan transformasi terdesentralisasi berdimensi seragam lintas institusi, serta mengaudit kelayakan 13 fitur standar tanpa menggunakan kolom target. Ketiga tahap ini dieksekusi berturut-turut melalui perintah `python -m src.data_cleaning`, `python -m src.preprocessing`, dan `python -m src.feature_selection`, menghasilkan berkas `dataset/clean/*.csv` dan `dataset/docs/cleaning_log.csv` (Produk 1 dan Produk 2).

Pada *Data Cleaning*, setiap aturan diverifikasi secara medis dan dicatat ke dalam 22 entri `cleaning_log.csv` (tersaji utuh pada Lampiran 4): (a) penanda `?` dan `-9` dikonversi menjadi `NaN`; (b) dua baris duplikat persis (indeks mentah 163 di Hungarian dan indeks mentah 187 di VA Long Beach) dihapus agar tidak memicu *leakage* bila baris identik terpecah ke *train* dan *test*; (c) 1 nilai tidak valid `ca = 9,0` di Hungarian diubah menjadi `NaN`; (d) 172 sel `chol = 0` (123 di Switzerland, 49 di VA Long Beach) dan 1 sel `trestbps = 0` (VA Long Beach) diubah menjadi `NaN` tanpa menghapus baris pasien; (e) 12 nilai negatif `oldpeak` (11 di Switzerland `[-2,6; -0,1]`, 1 di VA Long Beach `-0,5`) **dipertahankan** karena secara elektrokardiografis merepresentasikan elevasi segmen ST yang valid; (f) 69 *outlier* IQR numerik (Cleveland 20, Hungarian 30, Switzerland 6, VA Long Beach 13) ditandai di `cleaning_outlier_analysis.csv` namun **tidak dihapus** karena mencerminkan kondisi klinis ekstrem yang nyata; dan (g) imputasi **ditunda** hingga Tahap 7 pasca-*splitting*. Perbandingan kondisi dataset sebelum dan sesudah pembersihan dari `reports/tables/cleaning_before_after.csv` ditampilkan pada Tabel 4.7.


**Tabel 4.7 Perbandingan Profil Dataset Sebelum dan Sesudah Data Cleaning per Institusi**

| Client | Baris (Sbl->Ssd) | Dup | NaN Fitur (%) | chol=0 | trestbps=0 | ca=9 | Kelas 0/1 Akhir |
| --- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| cleveland | 303 -> 303 | 0 | 0,15% -> 0,15% | 0 -> 0 | 0 -> 0 | 0 -> 0 | 164/139 |
| hungarian | 294 -> 293 | 1 | 20,43% -> 20,43% | 0 -> 0 | 0 -> 0 | 1 -> 0 | 187/106 |
| switzerland | 123 -> 123 | 0 | 17,07% -> 24,77% | 123 -> 0 | 0 -> 0 | 0 -> 0 | 8/115 |
| va_long_beach | 200 -> 199 | 1 | 26,85% -> 28,80% | 49 -> 0 | 1 -> 0 | 0 -> 0 | 51/148 |

*Sumber: reports/tables/cleaning_before_after.csv. Total baris bersih = 918 (410 negatif [44,66%], 508 positif [55,34%]); total sel NaN = 1.925 (16,13%).*

Tabel 4.7 memperlihatkan peningkatan persentase `NaN` pada Switzerland (17,07% menjadi 24,77%) dan VA Long Beach (26,85% menjadi 28,80%) yang sepenuhnya berasal dari pengubahan nilai mustahil `chol = 0` dan `trestbps = 0` menjadi `NaN`, sehingga mencegah distorsi rata-rata maupun gradien MLP oleh angka nol artifisial.

Pada *Data Preprocessing* (`src/preprocessing.py`), dirancang kelas `HeartDiseasePreprocessor` bersama pasangan `FederatedStatsClient` dan `FederatedStatsServer` dengan keluaran tetap sebanyak **36 fitur masukan** di semua institusi: 5 fitur numerik terstandardisasi (diimputasi median latih lokal dengan *fallback* rata-rata global *federated* khusus kasus 100% `NaN` pada `chol` Switzerland), 3 fitur biner (imputasi modus latih lokal), 6 indikator *missing* eksplisit (`trestbps`, `chol`, `thalach`, `oldpeak`, `fbs`, `exang`), dan 22 kolom *one-hot encoding* berkategori tetap termasuk kategori `'missing'` untuk `cp`, `restecg`, `slope`, `ca`, dan `thal`. Pemilihan standardisasi global *federated* berbasis agregasi `(n, sum, sum_sq)` mengungguli standardisasi *per-client* karena pada *FedAvg* satu set bobot MLP global membutuhkan skala masukan yang konsisten lintas rumah sakit; standardisasi lokal justru memetakan usia 55 tahun menjadi z-score positif di Hungarian namun negatif di VA Long Beach sehingga merusak koherensi bobot global. Uji *sanity* pada data buatan membuktikan kesetaraan eksak standardisasi *federated* dengan standardisasi terpusat hingga toleransi `10⁻¹⁰` serta kelancaran serialisasi `joblib`.

Pada *Feature Selection* (`src/feature_selection.py`), dilakukan audit bebas label (dengan `assert` bahwa `num` dan `target` tidak pernah diakses) terhadap tingkat kekosongan, variansi fitur, *Variance Inflation Factor* (VIF), dan korelasi Spearman antar fitur. Hasil audit dari `reports/tables/feature_selection_justification.csv` dan `feature_selection_vif.csv` disajikan pada Tabel 4.8.


**Tabel 4.8 Audit Seleksi Fitur Bebas Label (Missing Rate, Variansi, VIF, Kolinearitas, dan Keputusan)**

| Fitur | Tipe | Missing Total | Var>0 | VIF | Korelasi Maks Antar Fitur | Keputusan |
| --- | --- | ---: | :---: | ---: | --- | :---: |
| age | numerik | 0,00% | 4/4 | 1,25 | thalach (hungarian, r=-0.42) | DIPERTAHANKAN |
| sex | biner | 0,00% | 4/4 | - | thal (cleveland, r=+0.37) | DIPERTAHANKAN |
| cp | kategorikal | 0,00% | 4/4 | - | exang (hungarian, r=+0.50) | DIPERTAHANKAN |
| trestbps | numerik | 6,54% | 4/4 | 1,10 | age (switzerland, r=+0.37) | DIPERTAHANKAN |
| chol | numerik | 21,90% | 3/4 | 1,01 | thal (hungarian, r=-0.30) | DIPERTAHANKAN |
| fbs | biner | 9,80% | 4/4 | - | exang (va_long_beach, r=-0.26) | DIPERTAHANKAN |
| restecg | kategorikal | 0,22% | 4/4 | - | age (switzerland, r=+0.25) | DIPERTAHANKAN |
| thalach | numerik | 5,99% | 4/4 | 1,18 | thal (va_long_beach, r=-0.53) | DIPERTAHANKAN |
| exang | biner | 5,99% | 4/4 | - | oldpeak (hungarian, r=+0.68) | DIPERTAHANKAN |
| oldpeak | numerik | 6,75% | 4/4 | 1,14 | exang (hungarian, r=+0.68) | DIPERTAHANKAN |
| slope | kategorikal | 33,44% | 4/4 | - | oldpeak (cleveland, r=+0.59) | DIPERTAHANKAN |
| ca | kategorikal | 66,34% | 2/4 | - | age (cleveland, r=+0.38) | DIPERTAHANKAN |
| thal | kategorikal | 52,72% | 4/4 | - | thalach (va_long_beach, r=-0.53) | DIPERTAHANKAN |

*Sumber: reports/tables/feature_selection_justification.csv & feature_selection_vif.csv. VIF tertinggi per-client = 1,3618 (thalach Hungarian) < ambang 5,0.*

Tabel 4.8 membuktikan bahwa tidak ada satu pun dari 13 fitur standar yang mengalami multikolinearitas berat (VIF tertinggi lintas institusi hanya 1,3618 jauh di bawah ambang 5,0; `|r|` maksimum antar fitur 0,68 pada `exang`–`oldpeak` di Hungarian di bawah 0,80) maupun konstan secara global. Oleh karena itu, seluruh **13 fitur standar dipertahankan** sebagai `FINAL_FEATURE_COLUMNS` pada `src/config.py`, sementara dua fitur turunan opsional berbasis fisiologi kardiovaskular (`hr_pct_max = thalach / (220 - age)` untuk kompetensi kronotropik dan `rpp = (trestbps * thalach) / 1000` untuk beban kerja miokard) dikunci hanya untuk pengujian *ablation* di Tahap 9.

## 4.4 Data Splitting dan Pencegahan Data Leakage

Tahap *Data Splitting* (Tahap 7) bertujuan memisahkan setiap institusi secara berstrata (*stratified*) menjadi partisi *train* (70%), *validation* (15%), dan *test* (15%) pada lima *seed* (`42, 123, 456, 789, 2024`), melakukan *fitting* pipa prapemrosesan secara eksklusif pada partisi *train*, serta memverifikasi pencegahan kebocoran data (*anti-data leakage*) secara programatik melalui eksekusi `python -m src.data_splitting`. *Global Validation* didefinisikan sebagai gabungan partisi validasi keempat rumah sakit (137 sampel per *seed*), sedangkan *Global Test* adalah gabungan partisi uji keempat rumah sakit (139 sampel per *seed*). Distribusi jumlah sampel dan proporsi kelas dari `reports/tables/splitting_class_counts_seed42.csv` (identik secara ukuran di seluruh 5 *seed*) disajikan pada Tabel 4.9.


**Tabel 4.9 Distribusi Jumlah Sampel dan Kelas Hasil Stratified Split 70/15/15 per Institusi (5 Seed Identik)**

| Client | Split | Total | Kelas 0 | Kelas 1 | Positif (%) | Peringatan (<5) |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| cleveland | train | 212 | 115 | 97 | 45,75% | TIDAK |
| cleveland | val | 45 | 24 | 21 | 46,67% | TIDAK |
| cleveland | test | 46 | 25 | 21 | 45,65% | TIDAK |
| hungarian | train | 205 | 131 | 74 | 36,10% | TIDAK |
| hungarian | val | 44 | 28 | 16 | 36,36% | TIDAK |
| hungarian | test | 44 | 28 | 16 | 36,36% | TIDAK |
| switzerland | train | 86 | 6 | 80 | 93,02% | TIDAK |
| switzerland | val | 18 | 1 | 17 | 94,44% | YA |
| switzerland | test | 19 | 1 | 18 | 94,74% | YA |
| va_long_beach | train | 139 | 36 | 103 | 74,10% | TIDAK |
| va_long_beach | val | 30 | 7 | 23 | 76,67% | TIDAK |
| va_long_beach | test | 30 | 8 | 22 | 73,33% | TIDAK |
| GLOBAL_GABUNGAN | train | 642 | 288 | 354 | 55,14% | TIDAK |
| GLOBAL_GABUNGAN | val | 137 | 60 | 77 | 56,20% | TIDAK |
| GLOBAL_GABUNGAN | test | 139 | 62 | 77 | 55,40% | TIDAK |

*Sumber: reports/tables/splitting_class_counts_seed42.csv & splitting_repeated_5seeds_summary.csv. Peringatan eksplisit: Switzerland hanya memiliki 1 sampel kelas 0 pada val dan 1 sampel kelas 0 pada test di setiap seed.*

Tabel 4.9 memicu **peringatan data kecil** pada University Hospital Zurich (Switzerland): karena hanya terdapat 8 pasien negatif pada seluruh basis data Switzerland, pembagian 70/15/15 menyisakan hanya **1 sampel kelas 0 pada *validation* dan 1 sampel kelas 0 pada *test*** di setiap *seed*. Kondisi ini membuat metrik *Specificity* (bernilai diskrit 0% atau 100% per *seed*) dan *ROC-AUC* *per-client* Switzerland tidak reliabel jika hanya dievaluasi pada satu *seed*. Sebagai mitigasi metodologis, proyek ini menerapkan *repeated stratified split* pada 5 *seed* independen (`42, 123, 456, 789, 2024`) serta mengutamakan interpretasi *Global Test* (62 kelas 0 dan 77 kelas 1 per *seed*) disertai catatan reliabilitas eksplisit pada setiap tabel *per-client*.

Setelah partisi terbentuk, `FederatedStatsClient` dan `FederatedStatsServer` mengekstrak statistik global numerik hanya dari 642 sampel *train* tanpa pernah mengakses 137 sampel *validation* maupun 139 sampel *test*. Parameter *scaler* hasil agregasi *federated* untuk `SEED = 42` dari `reports/tables/splitting_federated_scaler_stats_seed42.csv` ditunjukkan pada Tabel 4.10.


**Tabel 4.10 Statistik Standardisasi Numerik Global Federated Hasil Fitting Eksklusif pada Partisi Train (SEED = 42)**

| Fitur Numerik | n Train Valid | Mean Global | Std Global | Sumber Agregasi |
| --- | ---: | ---: | ---: | --- |
| age | 642 | 53,4486 | 9,2648 | Agregasi (n, sum, sum_sq) TRAIN 4 client |
| trestbps | 597 | 131,3702 | 18,1338 | Agregasi (n, sum, sum_sq) TRAIN 4 client |
| chol | 503 | 250,7058 | 60,7390 | Agregasi (n, sum, sum_sq) TRAIN 4 client |
| thalach | 601 | 137,7488 | 25,5103 | Agregasi (n, sum, sum_sq) TRAIN 4 client |
| oldpeak | 600 | 0,8457 | 1,0760 | Agregasi (n, sum, sum_sq) TRAIN 4 client |

*Sumber: reports/tables/splitting_federated_scaler_stats_seed42.csv.*

Seluruh **5 dari 5 *seed*** dinyatakan **LULUS** pemeriksaan *assertion* anti-*data leakage* pada `src/data_splitting.py`: (1) himpunan indeks *train*, *validation*, dan *test* di setiap institusi saling lepas (*intersection* = 0) dan jumlahnya persis sama dengan total baris bersih; (2) nilai *mean* dan *std* agregasi *federated* cocok hingga toleransi `10⁻¹⁰` terhadap statistik gabungan khusus partisi *train*, sekaligus terbukti berbeda secara numerik dari statistik seluruh data (`train+val+test`); dan (3) seluruh artefak tensor terproses (`models/preprocessed_seed42.pt`) serta *preprocessor* (`models/preprocessor_federated_seed42.joblib`) tersimpan tanpa nilai `NaN` atau tak hingga.

## 4.5 Model Training dan Tuning Hyperparameter

Tahap *Model Training* (Tahap 8) bertujuan menentukan kombinasi *hyperparameter* terbaik secara adil hanya berdasarkan *Global Validation Loss* (`SEED = 42`), melatih keempat skenario eksperimen (*Local-only*, *Centralized*, *FedAvg*, dan *FedProx* dengan μ = 0,01 serta μ = 0,1) pada seluruh lima *seed*, dan menghitung biaya komunikasi total. Seluruh tahapan dijalankan melalui perintah tunggal yang diringkas pada Kode 4.1, dengan bobot lokal `pos_weight` pada `SEED = 42` berturut-turut sebesar `1,1856` (Cleveland), `1,7703` (Hungarian), `0,0750` (Switzerland), `0,3495` (VA Long Beach), dan `0,8136` (Centralized).


**Kode 4.1 Perintah Eksekusi Pelatihan Multi-Seed dan Rekap Konfigurasi Optimal (models/best_hyperparams.json)**

```bash
# Menjalankan grid tuning Validation (SEED=42) dan pelatihan 5 seed semua skenario
python -m src.train_all

# Hasil pemilihan hyperparameter terbaik (Global Validation Loss terendah, SEED=42):
# - FedAvg / FedProx : local_epochs=1, lr=0.005, batch_size=16, max_rounds=40, patience=8
#                      (Best Global Val Loss = 0.3817 pada ronde ke-6)
# - Centralized      : lr=0.005, batch_size=16, max_epochs=120, patience=12
#                      (Best Global Val Loss = 0.3297 pada epoch ke-3)
# - Local-only       : lr=0.005, batch_size=16, max_epochs=120, patience=12 (4 model/seed)
```

Hasil lengkap *grid tuning* 12 konfigurasi *FedAvg* dan 4 konfigurasi *Centralized* pada *Global Validation* (`SEED = 42`) dari `reports/tables/training_tuning_grid_val.csv` disajikan pada Tabel 4.11.


**Tabel 4.11 Hasil Grid Tuning Hyperparameter pada Global Validation (SEED = 42; Data Test Tidak Disentuh)**

| Skenario | E | LR | BS | Best/Exec | Val Loss | Val F1 | Val AUC | Kom (KB) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| FedAvg | 1 | 0,001 | 16 | 32/40 | 0,3950 | 0,8667 | 0,8972 | 2.161,25 |
| FedAvg | 1 | 0,001 | 32 | 40/40 | 0,4028 | 0,8667 | 0,8948 | 2.161,25 |
| FedAvg | 1 | 0,005 | 16 | 6/14 | 0,3817 | 0,8816 | 0,9061 | 756,44 |
| FedAvg | 1 | 0,005 | 32 | 10/18 | 0,3925 | 0,8667 | 0,8972 | 972,56 |
| FedAvg | 3 | 0,001 | 16 | 10/18 | 0,3958 | 0,8667 | 0,8970 | 972,56 |
| FedAvg | 3 | 0,001 | 32 | 15/23 | 0,3995 | 0,8667 | 0,8952 | 1.242,72 |
| FedAvg | 3 | 0,005 | 16 | 3/11 | 0,3842 | 0,8571 | 0,9028 | 594,34 |
| FedAvg | 3 | 0,005 | 32 | 4/12 | 0,3918 | 0,8667 | 0,9011 | 648,38 |
| FedAvg | 5 | 0,001 | 16 | 6/14 | 0,3923 | 0,8667 | 0,8985 | 756,44 |
| FedAvg | 5 | 0,001 | 32 | 8/16 | 0,3986 | 0,8667 | 0,8963 | 864,50 |
| FedAvg | 5 | 0,005 | 16 | 2/10 | 0,3828 | 0,8774 | 0,9022 | 540,31 |
| FedAvg | 5 | 0,005 | 32 | 3/11 | 0,3839 | 0,8627 | 0,9011 | 594,34 |
| Centralized | 1 | 0,001 | 16 | 16/28 | 0,3373 | 0,8961 | 0,9199 | 0,00 |
| Centralized | 1 | 0,001 | 32 | 24/36 | 0,3400 | 0,8889 | 0,9201 | 0,00 |
| Centralized | 1 | 0,005 | 16 | 3/15 | 0,3297 | 0,9007 | 0,9169 | 0,00 |
| Centralized | 1 | 0,005 | 32 | 8/20 | 0,3328 | 0,8774 | 0,9208 | 0,00 |

*Sumber: reports/tables/training_tuning_grid_val.csv. Baris optimal FedAvg: E=1, lr=0,005, bs=16 (Val Loss=0,3817); Centralized: lr=0,005, bs=16 (Val Loss=0,3297).*

Tabel 4.11 menunjukkan bahwa *learning rate* `0,005` dengan *batch size* `16` secara konsisten mencapai *Global Validation Loss* terendah sekaligus mempercepat konvergensi secara drastis dibandingkan `0,001`. Pada *FedAvg*, `local_epochs = 1` mengungguli `E = 3` dan `E = 5` (Val Loss 0,3817 vs 0,3842 dan 0,3828; Val ROC-AUC 0,9061 vs 0,9028 dan 0,9022), yang mengindikasikan bahwa penyatuan bobot lebih sering membantu menekan *client drift* sejak fase validasi. Rekap performa *Global Validation* lintas lima *seed* (`mean ± std`) dari `reports/tables/training_val_summary_mean_std.csv` disajikan pada Tabel 4.12.


**Tabel 4.12 Ringkasan Performa Global Validation Lintas Lima Seed (Mean ± Std)**

| Skenario | Val Loss | Val Accuracy | Val F1-Score | Val ROC-AUC | Komunikasi (KB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local-only | 0,4158 ± 0,0392 | 0,8044 ± 0,0316 | 0,8235 ± 0,0296 | 0,8897 ± 0,0279 | 0,00 ± 0,00 |
| Centralized (Upper Bound) | 0,3733 ± 0,0304 | 0,8394 ± 0,0326 | 0,8584 ± 0,0281 | 0,9128 ± 0,0077 | 0,00 ± 0,00 |
| FedAvg | 0,4316 ± 0,0360 | 0,8146 ± 0,0408 | 0,8356 ± 0,0367 | 0,8812 ± 0,0217 | 875,31 ± 188,72 |
| FedProx (mu=0.01) | 0,4263 ± 0,0349 | 0,8073 ± 0,0286 | 0,8258 ± 0,0257 | 0,8862 ± 0,0189 | 853,69 ± 144,98 |
| FedProx (mu=0.1) | 0,4291 ± 0,0386 | 0,7985 ± 0,0349 | 0,8143 ± 0,0332 | 0,8830 ± 0,0215 | 950,95 ± 81,94 |

*Sumber: reports/tables/training_val_summary_mean_std.csv (5 seed: 42, 123, 456, 789, 2024).*

Tabel 4.12 memperlihatkan bahwa pada *validation set*, *FedAvg* mencatat rata-rata *Val F1* (0,8356) dan *Val Accuracy* (0,8146) sedikit di atas *Local-only* (0,8235 dan 0,8044), sementara *FedProx* (μ = 0,01) menurunkan *Val Loss* dari 0,4316 menjadi 0,4263 dan meningkatkan *Val ROC-AUC* dari 0,8812 menjadi 0,8862 dengan biaya komunikasi rata-rata lebih rendah (853,69 KB dibanding 875,31 KB). Rincian biaya komunikasi *Federated Learning* per *seed* dan rata-ratanya dari `reports/tables/training_communication_cost.csv` dirangkum pada Tabel 4.13.


**Tabel 4.13 Ringkasan Biaya Komunikasi Skenario Federated Learning Lintas Lima Seed (4 Client, Float32)**

| Skenario FL | Param | Biaya/Ronde | Ronde Terbaik | Ronde Total | KB ke Terbaik | KB Total Eksekusi |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| FedAvg | 1.729 | 55.328 B (54,03 KB) | 8,2 ± 3,5 | 16,2 ± 3,5 | 443,06 ± 188,72 | 875,31 ± 188,72 |
| FedProx (mu=0.01) | 1.729 | 55.328 B (54,03 KB) | 7,8 ± 2,7 | 15,8 ± 2,7 | 421,45 ± 144,98 | 853,69 ± 144,98 |
| FedProx (mu=0.1) | 1.729 | 55.328 B (54,03 KB) | 9,6 ± 1,5 | 17,6 ± 1,5 | 518,70 ± 81,94 | 950,95 ± 81,94 |

*Sumber: reports/tables/training_communication_cost.csv. Rumus: ronde x 2 arah x 1.729 parameter x 4 byte x 4 client = 55.328 B/ronde.*

Tabel 4.13 menegaskan efisiensi komunikasi arsitektur MLP 1.729 parameter: seluruh proses pelatihan *FedAvg* dan *FedProx* hingga berhenti (*early stopping*) hanya menukarkan **853,69 KB hingga 950,95 KB** (kurang dari 1 MB total di semua 4 rumah sakit), dan hanya membutuhkan **421,44 KB hingga 518,70 KB** untuk mencapai bobot terbaik. Dinamika penurunan *loss* dan kenaikan *ROC-AUC* validasi lintas ronde komunikasi divisualisasikan pada Gambar 4.7.

`[TEMPEL GAMBAR: reports/figures/fig07_kurva_konvergensi_fedavg.png, Kurva konvergensi rata-rata lintas 5 seed (dengan pita simpangan baku) untuk Global Validation Loss, Global ROC-AUC, dan per-client validation loss antara FedAvg dan FedProx.]`

<p align="center"><strong>Gambar 4.7 Kurva Konvergensi Global Validation Loss, ROC-AUC, dan Per-Client Loss FedAvg dan FedProx</strong></p>

Gambar 4.7 memperlihatkan pola konvergensi cepat pada ronde awal (ronde 1 sampai 8), diikuti kecenderungan *overfitting* atau kenaikan *validation loss* perlahan pada ronde lanjutan ketika `patience = 8` mulai bekerja. Terlihat pula bahwa kurva *FedProx* (μ = 0,01 dan μ = 0,1) memiliki fluktuasi *validation loss* lebih landai dibandingkan *FedAvg* polos, menandakan keberhasilan suku proksimal menahan penyimpangan bobot lokal.

## 4.6 Evaluasi Model

Tahap *Model Evaluation* (Tahap 9) bertujuan mengukur kinerja generalisasi final seluruh 40 *checkpoint* model terlatih pada partisi data **TEST** yang sama sekali belum pernah dilihat sebelumnya (139 sampel per *seed*; 695 evaluasi kumulatif lintas lima *seed*). Pengujian dieksekusi melalui perintah `python -m src.evaluate`. Perbandingan menyeluruh Skenario A (*Local-only*), Skenario B (*Centralized — Upper Bound*), dan Skenario C (*FedAvg*, *FedProx* μ = 0,01, dan *FedProx* μ = 0,1) pada cakupan *Global Test (Micro)* dan *Macro-Client* dari `reports/tables/eval_test_comparison_global_macro.csv` disajikan pada Tabel 4.14.


**Tabel 4.14 Perbandingan Kinerja Data TEST: Global Micro dan Macro-Client (Mean ± Std, 5 Seed)**

| Cakupan | Skenario | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Micro | Local-only | 0,8187 ± 0,0303 | 0,8318 ± 0,0335 | 0,8442 ± 0,0184 | 0,7871 ± 0,0476 | 0,8378 ± 0,0253 | 0,8941 ± 0,0199 |
| Global Micro | FedAvg | 0,8101 ± 0,0242 | 0,8135 ± 0,0299 | 0,8545 ± 0,0394 | 0,7548 ± 0,0528 | 0,8328 ± 0,0218 | 0,8911 ± 0,0176 |
| Global Micro | FedProx (mu=0.01) | 0,8158 ± 0,0247 | 0,8385 ± 0,0316 | 0,8286 ± 0,0360 | 0,8000 ± 0,0518 | 0,8328 ± 0,0222 | 0,8963 ± 0,0145 |
| Global Micro | FedProx (mu=0.1) | 0,8101 ± 0,0219 | 0,8429 ± 0,0383 | 0,8104 ± 0,0269 | 0,8097 ± 0,0608 | 0,8256 ± 0,0172 | 0,8980 ± 0,0138 |
| Global Micro | Centralized (Upper Bound) | 0,8374 ± 0,0166 | 0,8410 ± 0,0289 | 0,8727 ± 0,0169 | 0,7935 ± 0,0462 | 0,8562 ± 0,0122 | 0,9147 ± 0,0157 |
| Macro-Client* | Local-only | 0,8202 ± 0,0286 | 0,8334 ± 0,0323 | 0,8457 ± 0,0188 | 0,6042 ± 0,1202 | 0,8377 ± 0,0247 | 0,7947 ± 0,0791 |
| Macro-Client* | FedAvg | 0,7975 ± 0,0157 | 0,8250 ± 0,0313 | 0,8487 ± 0,0394 | 0,5538 ± 0,1271 | 0,8309 ± 0,0200 | 0,7890 ± 0,0857 |
| Macro-Client* | FedProx (mu=0.01) | 0,8017 ± 0,0138 | 0,8482 ± 0,0322 | 0,8258 ± 0,0344 | 0,6551 ± 0,1603 | 0,8307 ± 0,0198 | 0,7918 ± 0,0836 |
| Macro-Client* | FedProx (mu=0.1) | 0,7964 ± 0,0141 | 0,8495 ± 0,0374 | 0,8087 ± 0,0255 | 0,6698 ± 0,1703 | 0,8241 ± 0,0161 | 0,7908 ± 0,0771 |
| Macro-Client* | Centralized (Upper Bound) | 0,8404 ± 0,0075 | 0,8412 ± 0,0312 | 0,8684 ± 0,0213 | 0,5428 ± 0,0330 | 0,8525 ± 0,0165 | 0,7743 ± 0,0909 |

*Sumber: reports/tables/eval_test_comparison_global_macro.csv. *Macro-Client merupakan rata-rata 4 institusi termasuk Switzerland yang hanya memiliki 1 sampel kelas 0 di test/seed (variansi Specificity/AUC tinggi). Skenario Centralized melanggar premis privasi dan hanya berfungsi sebagai batas atas teoretis.*

Tabel 4.14 mengungkapkan hasil empiris yang sangat informatif dan dilaporkan secara jujur apa adanya. Pada *Global Test (Micro)*, skenario *Centralized* sebagai batas atas teoretis mencatat kinerja tertinggi pada *Accuracy* (0,8374 ± 0,0166), *F1-Score* (0,8562 ± 0,0122), *Recall* (0,8727 ± 0,0169), dan *ROC-AUC* (0,9147 ± 0,0157). Skenario *FedAvg* polos memperoleh *Accuracy* 0,8101 ± 0,0242, *F1-Score* 0,8328 ± 0,0218, dan *ROC-AUC* 0,8911 ± 0,0176—sedikit di bawah *Local-only* (`0,8187`, `0,8378`, `0,8941`), meskipun *FedAvg* meraih *Recall* lebih tinggi (`0,8545` vs `0,8442`) dan simpangan baku lebih kecil (`0,0242` vs `0,0303`). Menariknya, penerapan suku proksimal **FedProx** membalikkan tren tersebut pada metrik diskriminasi dan spesifisitas: **FedProx (μ = 0,01)** meraih *ROC-AUC* 0,8963 ± 0,0145 dan *Specificity* 0,8000 ± 0,0518 (melampaui *Local-only* dan *Centralized* pada *Specificity*), sedangkan **FedProx (μ = 0,1)** mencapai *ROC-AUC* *federated* tertinggi sebesar **0,8980 ± 0,0138** dan *Specificity* tertinggi di semua skenario sebesar **0,8097 ± 0,0608**. Untuk memahami dinamika di balik angka gabungan tersebut, evaluasi rinci *per-client* dari `reports/tables/eval_test_per_client_mean_std.csv` ditampilkan pada Tabel 4.15.


**Tabel 4.15 Perbandingan Kinerja Data TEST per Institusi Medis (Mean ± Std, 5 Seed)**

| Client | Skenario | Accuracy | Recall | Specificity | F1-Score | ROC-AUC | Reliabilitas |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| cleveland | Local-only | 0,8522 ± 0,0677 | 0,8857 ± 0,0797 | 0,8240 ± 0,0780 | 0,8456 ± 0,0713 | 0,9223 ± 0,0297 | Memadai |
| cleveland | FedAvg | 0,8304 ± 0,0563 | 0,8952 ± 0,0522 | 0,7760 ± 0,0727 | 0,8288 ± 0,0543 | 0,9101 ± 0,0405 | Memadai |
| cleveland | FedProx (mu=0.01) | 0,8522 ± 0,0563 | 0,8857 ± 0,0722 | 0,8240 ± 0,0876 | 0,8459 ± 0,0567 | 0,9223 ± 0,0322 | Memadai |
| cleveland | FedProx (mu=0.1) | 0,8609 ± 0,0626 | 0,8857 ± 0,0722 | 0,8400 ± 0,0938 | 0,8539 ± 0,0628 | 0,9253 ± 0,0330 | Memadai |
| cleveland | Centralized (Upper Bound) | 0,8783 ± 0,0451 | 0,8952 ± 0,0398 | 0,8640 ± 0,0537 | 0,8708 ± 0,0465 | 0,9215 ± 0,0329 | Memadai |
| hungarian | Local-only | 0,8273 ± 0,0498 | 0,8000 ± 0,0815 | 0,8429 ± 0,0479 | 0,7708 ± 0,0652 | 0,9094 ± 0,0268 | Memadai |
| hungarian | FedAvg | 0,8455 ± 0,0337 | 0,8125 ± 0,0625 | 0,8643 ± 0,0466 | 0,7927 ± 0,0434 | 0,9192 ± 0,0242 | Memadai |
| hungarian | FedProx (mu=0.01) | 0,8500 ± 0,0380 | 0,8125 ± 0,0988 | 0,8714 ± 0,0407 | 0,7959 ± 0,0563 | 0,9246 ± 0,0202 | Memadai |
| hungarian | FedProx (mu=0.1) | 0,8364 ± 0,0296 | 0,7875 ± 0,0559 | 0,8643 ± 0,0391 | 0,7777 ± 0,0388 | 0,9232 ± 0,0218 | Memadai |
| hungarian | Centralized (Upper Bound) | 0,8182 ± 0,0622 | 0,7500 ± 0,1250 | 0,8571 ± 0,0758 | 0,7486 ± 0,0841 | 0,9116 ± 0,0274 | Memadai |
| switzerland | Local-only | 0,8947 ± 0,0645 | 0,9333 ± 0,0609 | 0,2000 ± 0,4472 | 0,9431 ± 0,0367 | 0,6333 ± 0,2682 | Rendah (1 neg)* |
| switzerland | FedAvg | 0,7474 ± 0,0686 | 0,7778 ± 0,0878 | 0,2000 ± 0,4472 | 0,8515 ± 0,0476 | 0,5667 ± 0,2976 | Rendah (1 neg)* |
| switzerland | FedProx (mu=0.01) | 0,7579 ± 0,0798 | 0,7778 ± 0,1039 | 0,4000 ± 0,5477 | 0,8560 ± 0,0550 | 0,5556 ± 0,3356 | Rendah (1 neg)* |
| switzerland | FedProx (mu=0.1) | 0,7684 ± 0,0798 | 0,7889 ± 0,0994 | 0,4000 ± 0,5477 | 0,8632 ± 0,0546 | 0,5556 ± 0,3143 | Rendah (1 neg)* |
| switzerland | Centralized (Upper Bound) | 0,9053 ± 0,0235 | 0,9556 ± 0,0248 | 0,0000 ± 0,0000 | 0,9502 ± 0,0128 | 0,4778 ± 0,3635 | Rendah (1 neg)* |
| va_long_beach | Local-only | 0,7067 ± 0,0983 | 0,7636 ± 0,0874 | 0,5500 ± 0,1425 | 0,7913 ± 0,0721 | 0,7136 ± 0,1026 | Memadai |
| va_long_beach | FedAvg | 0,7667 ± 0,0236 | 0,9091 ± 0,0643 | 0,3750 ± 0,1250 | 0,8504 ± 0,0210 | 0,7602 ± 0,0461 | Memadai |
| va_long_beach | FedProx (mu=0.01) | 0,7467 ± 0,0506 | 0,8273 ± 0,1037 | 0,5250 ± 0,1630 | 0,8250 ± 0,0439 | 0,7648 ± 0,0443 | Memadai |
| va_long_beach | FedProx (mu=0.1) | 0,7200 ± 0,0183 | 0,7727 ± 0,0455 | 0,5750 ± 0,1425 | 0,8016 ± 0,0140 | 0,7591 ± 0,0354 | Memadai |
| va_long_beach | Centralized (Upper Bound) | 0,7600 ± 0,0723 | 0,8727 ± 0,0932 | 0,4500 ± 0,0685 | 0,8403 ± 0,0546 | 0,7864 ± 0,0914 | Memadai |

*Sumber: reports/tables/eval_test_per_client_mean_std.csv. *PERINGATAN: Switzerland hanya memiliki 1 sampel kelas 0 dari 19 sampel test per seed sehingga metrik per-client tidak reliabel bila dibaca terpisah.*

Tabel 4.15 menyingkap dampak kolaborasi *Federated Learning* yang sangat kontras di tiap rumah sakit. Pada **V.A. Medical Center Long Beach** (data mentah dengan *missing* tertinggi 28,80%), *FedAvg* mendongkrak *Accuracy* sebesar **+6,00 poin persentase** (`0,7067` menjadi `0,7667`), *F1-Score* **+5,91 poin persentase** (`0,7913` menjadi `0,8504`, bahkan mengungguli *Centralized* `0,8403`), *ROC-AUC* **+4,66 poin persentase** (`0,7136` menjadi `0,7602`), dan memangkas simpangan baku akurasi hingga 4× lipat (`0,0983` menjadi `0,0236`). Pada **Hungarian Institute of Cardiology**, *FedProx* (μ = 0,01) meraih performa terbaik melampaui *Local-only* maupun *Centralized* pada *Accuracy* (`0,8500` vs `0,8273` dan `0,8182`), *F1-Score* (`0,7959` vs `0,7708` dan `0,7486`), serta *ROC-AUC* (`0,9246` vs `0,9094` dan `0,9116`). Pada **Cleveland Clinic** (institusi berdata paling bersih), *FedAvg* polos sempat mengalami *negative transfer* ringan (`AUC 0,9223 -> 0,9101`), namun **FedProx (μ = 0,1)** memulihkan sekaligus melampaui *Local-only* (`Acc 0,8609`, `F1 0,8539`, `AUC 0,9253`). Sebaliknya, pada **Switzerland**, tingginya *Accuracy*/*F1* pada *Local-only* (`0,8947/0,9431`) dan *Centralized* (`0,9053/0,9502`) bersifat semu karena model hampir selalu menebak kelas positif (*Specificity* *Centralized* = `0,0000`, *AUC* = `0,4778 ± 0,3635`), sedangkan *FedProx* mampu menaikkan *Specificity* menjadi `0,4000`. Visualisasi perbandingan *per-client*, *confusion matrix* kumulatif 5 *seed*, dan kurva ROC gabungan disajikan pada Gambar 4.8, Gambar 4.9, dan Gambar 4.10.

`[TEMPEL GAMBAR: reports/figures/fig08_perbandingan_skenario_per_client.png, Diagram batang berkelompok dengan error bar untuk F1-Score dan ROC-AUC lintas lima skenario di Cleveland, Hungarian, Switzerland, VA Long Beach, dan Global Test.]`

<p align="center"><strong>Gambar 4.8 Perbandingan F1-Score dan ROC-AUC Data TEST Antar Skenario per Institusi (Mean ± Std, 5 Seed)</strong></p>

Gambar 4.8 memperlihatkan secara visual lonjakan stabilitas (*error bar* jauh lebih sempit) dan kenaikan metrik yang diperoleh VA Long Beach dan Hungarian ketika berpartisipasi dalam *Federated Learning*, sekaligus memperjelas lebarnya pita variansi pada Switzerland akibat minimnya sampel negatif.

`[TEMPEL GAMBAR: reports/figures/fig09_confusion_matrix_global_test.png, Lima matriks konfusi (TN, FP, FN, TP) untuk Local-only, FedAvg, FedProx mu=0.01, FedProx mu=0.1, dan Centralized pada total 695 prediksi uji.]`

<p align="center"><strong>Gambar 4.9 Confusion Matrix Kumulatif Lintas Lima Seed pada Global Test (Total 695 Prediksi per Skenario)</strong></p>

Berdasarkan Gambar 4.9, dari total 695 prediksi uji (310 sampel negatif dan 385 sampel positif), *FedAvg* menghasilkan 329 TP dan hanya 56 FN (sensitivitas kuat 85,45%, lebih baik dari *Local-only* 60 FN), tetapi mencatat 76 FP. Penambahan suku proksimal pada *FedProx* (μ = 0,1) berhasil menekan kesalahan positif palsu (*False Positive*) secara substansial dari 76 turun menjadi **59 FP** (terendah dari semua skenario, bahkan lebih rendah dari *Centralized* 64 FP dan *Local-only* 66 FP), dengan konsekuensi peningkatan ringan pada FN (73).

`[TEMPEL GAMBAR: reports/figures/fig10_kurva_roc_global_test.png, Kurva ROC rata-rata (True Positive Rate vs False Positive Rate) lintas 5 seed membandingkan Centralized, FedProx mu=0.1, FedProx mu=0.01, Local-only, dan FedAvg.]`

<p align="center"><strong>Gambar 4.10 Kurva ROC Global Test Lintas Lima Seed untuk Seluruh Skenario Eksperimen</strong></p>

Gambar 4.10 memperlihatkan seluruh kurva ROC berada jauh di atas garis acak diagonal (`AUC = 0,50`) dan saling berimpit rapat pada rentang `0,8911–0,9147`. Kurva *FedProx* (μ = 0,1 dan μ = 0,01) secara konsisten berada tepat di bawah batas atas *Centralized* dan mengungguli *Local-only* pada sebagian besar rentang *False Positive Rate*, membuktikan daya diskriminasi probabilitas yang sangat kompetitif tanpa melanggar privasi data.

## 4.7 Ablation dan Interpretasi Fitur

Sub-bab ini mengevaluasi sensitivitas model *federated* terhadap empat faktor desain utama—*local epochs* (`E`), jumlah ronde tetap (`R`), koefisien proksimal (`μ`), dan penambahan dua fitur turunan fisiologis (`hr_pct_max` dan `rpp`)—serta menginterpretasi kontribusi relatif ke-13 fitur klinis asli melalui *grouped permutation importance*. Seluruh pengujian dijalankan pada data *TEST* lintas 5 *seed* oleh `src/evaluate.py`. Hasil *ablation study* dari `reports/tables/eval_ablation_study.csv` disajikan pada Tabel 4.16.


**Tabel 4.16 Hasil Ablation Study pada Global Test Lintas Lima Seed (Local Epochs, Ronde, FedProx mu, dan Fitur Turunan)**

| Kelompok | Varian | Dim | Accuracy | F1-Score | ROC-AUC | Ronde | Kom (KB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local Epochs | E=1 | 36 | 0,8101 ± 0,0242 | 0,8328 ± 0,0218 | 0,8911 ± 0,0176 | 8,2 | 875,31 |
| Local Epochs | E=3 | 36 | 0,8129 ± 0,0244 | 0,8369 ± 0,0221 | 0,8894 ± 0,0150 | 2,2 | 551,12 |
| Local Epochs | E=5 | 36 | 0,7971 ± 0,0251 | 0,8215 ± 0,0225 | 0,8835 ± 0,0153 | 2,0 | 540,31 |
| Jumlah Ronde | R=5 | 36 | 0,8201 ± 0,0197 | 0,8401 ± 0,0193 | 0,8936 ± 0,0131 | 5,0 | 270,16 |
| Jumlah Ronde | R=10 | 36 | 0,8201 ± 0,0088 | 0,8420 ± 0,0050 | 0,8949 ± 0,0112 | 10,0 | 540,31 |
| Jumlah Ronde | R=20 | 36 | 0,8101 ± 0,0242 | 0,8328 ± 0,0218 | 0,8911 ± 0,0176 | 20,0 | 1.080,62 |
| Jumlah Ronde | R=30 | 36 | 0,7986 ± 0,0254 | 0,8215 ± 0,0212 | 0,8850 ± 0,0149 | 30,0 | 1.620,94 |
| Jumlah Ronde | R=40 | 36 | 0,7986 ± 0,0254 | 0,8215 ± 0,0212 | 0,8850 ± 0,0149 | 40,0 | 2.161,25 |
| FedProx Mu | mu=0.0 (FedAvg) | 36 | 0,8101 ± 0,0242 | 0,8328 ± 0,0218 | 0,8911 ± 0,0176 | 8,2 | 875,31 |
| FedProx Mu | mu=0.01 | 36 | 0,8158 ± 0,0247 | 0,8328 ± 0,0222 | 0,8963 ± 0,0145 | 7,8 | 853,69 |
| FedProx Mu | mu=0.1 | 36 | 0,8101 ± 0,0219 | 0,8256 ± 0,0172 | 0,8980 ± 0,0138 | 9,6 | 950,95 |
| Fitur Turunan | 13 Fitur Standar (36 dim) | 36 | 0,8101 ± 0,0242 | 0,8328 ± 0,0218 | 0,8911 ± 0,0176 | 8,2 | 875,31 |
| Fitur Turunan | + hr_pct_max & rpp (40 dim) | 40 | 0,8043 ± 0,0094 | 0,8274 ± 0,0073 | 0,8906 ± 0,0156 | 9,8 | 1.032,96 |

*Sumber: reports/tables/eval_ablation_study.csv. Nilai Accuracy, F1-Score, dan ROC-AUC merupakan mean ± std pada Global Test (5 seed).*

Tabel 4.16 dan visualisasinya pada Gambar 4.11 memberikan empat bukti empiris penting. Pertama, pada *ablation local epochs*, menaikkan `E` dari 1 ke 3 memangkas biaya komunikasi dari 875,31 KB menjadi 551,12 KB sambil mempertahankan F1 (0,8369 vs 0,8328), namun pada `E = 5` kinerja jatuh tajam (`Acc 0,7971`, `F1 0,8215`, `AUC 0,8835`) sebagai bukti langsung terjadinya *client drift* saat pelatihan lokal terlalu panjang pada data *Non-IID*. Kedua, pada jumlah ronde tetap tanpa *early stopping*, kinerja mencapai puncak optimal pada `R = 10` (`F1 0,8420 ± 0,0050`, `AUC 0,8949 ± 0,0112`, komunikasi hanya 540,31 KB) lalu terus menurun hingga `R = 30–40` (`F1 0,8215`, `AUC 0,8850`, biaya komunikasi membengkak 4× lipat menjadi 2.161,25 KB) akibat *overfitting* pada dataset kecil. Ketiga, penaikan `μ` dari 0 ke 0,01 dan 0,1 menaikkan *ROC-AUC* secara monoton (`0,8911 -> 0,8963 -> 0,8980`) dan *Specificity* (`0,7548 -> 0,8000 -> 0,8097`). Keempat, penambahan fitur turunan `hr_pct_max` dan `rpp` (dimensi masukan naik 36 -> 40) justru sedikit menurunkan seluruh metrik (`F1 0,8274`, `AUC 0,8906`) dan menaikkan komunikasi menjadi 1.032,96 KB karena bertambahnya parameter pada sampel kecil, sehingga keputusan mempertahankan 13 fitur standar terbukti optimal.

`[TEMPEL GAMBAR: reports/figures/fig11_ablation_study.png, Empat panel grafik perbandingan dampak local epochs (E), jumlah ronde tetap (R), parameter FedProx (mu), dan fitur turunan terhadap F1-Score, ROC-AUC, serta biaya komunikasi.]`

<p align="center"><strong>Gambar 4.11 Visualisasi Empat Kelompok Ablation Study pada Global Test (F1-Score, ROC-AUC, dan Komunikasi)</strong></p>

Gambar 4.11 memperjelas kurva *inverted-U* pada panel *local epochs* dan jumlah ronde serta peningkatan stabil *ROC-AUC* pada panel *FedProx*, memvalidasi seluruh pilihan desain arsitektur dan *early stopping*.

Untuk menginterpretasi fitur klinis yang paling berpengaruh pada keputusan model global *FedAvg*, dihitung *grouped permutation importance* dengan mengacak secara serentak seluruh kolom turunan (numerik/biner, indikator *missing*, dan *one-hot*) yang berasal dari satu fitur asli sebanyak 20 pengulangan per *seed* (total 100 permutasi per fitur). Peringkat hasil dari `reports/tables/eval_permutation_importance.csv` disajikan pada Tabel 4.17 dan divisualisasikan pada Gambar 4.12.


**Tabel 4.17 Peringkat Grouped Permutation Importance Model Global FedAvg pada 13 Fitur Asli (5 Seed x 20 Ulang)**

| Peringkat | Fitur Asli | Penurunan ROC-AUC (Mean ± Std) | Penurunan F1-Score (Mean ± Std) |
| :---: | --- | ---: | ---: |
| 1 | cp | 0,0497 ± 0,0139 | 0,0300 ± 0,0139 |
| 2 | oldpeak | 0,0326 ± 0,0085 | 0,0161 ± 0,0151 |
| 3 | thal | 0,0137 ± 0,0047 | 0,0113 ± 0,0092 |
| 4 | exang | 0,0097 ± 0,0072 | 0,0066 ± 0,0073 |
| 5 | slope | 0,0094 ± 0,0069 | 0,0052 ± 0,0095 |
| 6 | chol | 0,0048 ± 0,0045 | 0,0073 ± 0,0098 |
| 7 | thalach | 0,0037 ± 0,0053 | 0,0031 ± 0,0069 |
| 8 | sex | 0,0022 ± 0,0003 | 0,0056 ± 0,0073 |
| 9 | ca | 0,0019 ± 0,0008 | 0,0049 ± 0,0041 |
| 10 | fbs | 0,0010 ± 0,0016 | -0,0010 ± 0,0050 |
| 11 | trestbps | 0,0005 ± 0,0043 | -0,0014 ± 0,0061 |
| 12 | age | -0,0010 ± 0,0068 | -0,0021 ± 0,0085 |
| 13 | restecg | -0,0011 ± 0,0020 | 0,0009 ± 0,0025 |

*Sumber: reports/tables/eval_permutation_importance.csv.*

Tabel 4.17 memperlihatkan bahwa lima fitur klinis paling menentukan pada model global *FedAvg* adalah **`cp`** (tipe nyeri dada, ΔAUC = `+0,0497 ± 0,0139`; ΔF1 = `+0,0300`), **`oldpeak`** (depresi segmen ST, ΔAUC = `+0,0326`), **`thal`** (pemindaian talium, ΔAUC = `+0,0137`), **`exang`** (angina akibat latihan, ΔAUC = `+0,0097`), dan **`slope`** (kemiringan segmen ST, ΔAUC = `+0,0094`). Temuan ini sangat konsisten dengan fisiologi klinis penyakit jantung koroner [3] dan sifat ketersediaan data lintas institusi: atribut `cp` lengkap 100% di keempat rumah sakit, sedangkan `ca` hanya berada di peringkat ke-9 secara global (`+0,0019`) meskipun berkorelasi tinggi di Cleveland karena 95,93%–99,00% nilainya hilang pada tiga institusi lainnya.

`[TEMPEL GAMBAR: reports/figures/fig12_permutation_importance.png, Diagram batang horizontal peringkat 13 fitur asli dengan error bar penurunan ROC-AUC dan F1-Score yang menempatkan cp, oldpeak, thal, exang, dan slope di lima besar.]`

<p align="center"><strong>Gambar 4.12 Peringkat Grouped Permutation Importance Model Global FedAvg Berdasarkan Penurunan ROC-AUC dan F1-Score</strong></p>

Gambar 4.12 mengonfirmasi bahwa model *federated* secara alami belajar memprioritaskan prediktor kardiovaskular yang tersedia luas dan stabil lintas rumah sakit (`cp`, `oldpeak`, `exang`) sembari tetap memanfaatkan indikator diagnostik lanjutan (`thal`, `slope`) ketika tersedia.

## 4.8 Analisis Kritis

Evaluasi yang objektif pada studi kasus *Federated Learning* tidak berhenti pada perbandingan angka rata-rata, melainkan harus mengaitkan temuan empiris dengan mekanisme teoretis *FedAvg*, *FedProx*, dan *Non-IID* secara logis. Pertama, terkait pertanyaan **apakah *FedAvg* mengungguli *Local-only***, hasil pada Tabel 4.14 secara jujur menunjukkan bahwa *FedAvg* polos sedikit berada di bawah *Local-only* pada *Global Test Accuracy* (`0,8101` vs `0,8187`; selisih `-0,86` poin persentase), *F1-Score* (`0,8328` vs `0,8378`; `-0,50` poin persentase), dan *ROC-AUC* (`0,8911` vs `0,8941`; `-0,30` poin persentase). Penyebab utamanya dapat ditelusuri langsung dari data: keempat rumah sakit memakai `pos_weight` lokal yang sangat berlawanan arah (`0,0750` di Switzerland dan `0,3495` di VA Long Beach yang menekan prediksi positif, bertabrakan dengan `1,7703` di Hungarian dan `1,1856` di Cleveland yang mendorong prediksi positif). Ketika bobot hasil optimasi lokal yang berlawanan arah tersebut dirata-ratakan secara linier oleh *FedAvg*, timbul *client drift* yang menggeser batas keputusan global sehingga *Specificity* turun (`0,7548` vs `0,7871`). Namun, ketika regularisasi proksimal *FedProx* diaktifkan (μ = 0,01 dan μ = 0,1), penalti `(μ/2)||w - w^(t)||²` berhasil meredam tarikan gradien ekstrem antar institusi sehingga *FedProx* **mengungguli *Local-only*** pada *ROC-AUC* (`0,8980` vs `0,8941`) dan *Specificity* (`0,8097` vs `0,7871`) sekaligus menurunkan simpangan baku antar *seed* (`±0,0138` vs `±0,0199`).

Kedua, terkait **seberapa dekat kinerja *Federated Learning* terhadap batas atas *Centralized***, skenario *Centralized* meraih *ROC-AUC* `0,9147` dan *F1-Score* `0,8562` karena memiliki akses penuh terhadap seluruh 642 sampel latih dalam satu *mini-batch* tercampur dengan satu `pos_weight` global seragam (`0,8136`). Kesenjangan (*privacy-utility gap*) antara model *federated* terbaik (*FedProx* μ = 0,1) dan batas atas *Centralized* hanya sebesar **1,67 poin persentase pada *ROC-AUC*** (`0,8980` vs `0,9147`) dan **2,34 poin persentase pada *F1-Score*** (*FedAvg*/*FedProx* μ = 0,01: `0,8328` vs `0,8562`), sementara pada *Specificity*, *FedProx* justru mengungguli *Centralized* (`0,8097` vs `0,7935`). Pencapaian ini sangat berarti secara praktis mengingat *Centralized* **melanggar premis privasi medis** dan tidak layak diterapkan pada regulasi perlindungan rekam pasien lintas rumah sakit.

Ketiga, analisis *per-client* pada Tabel 4.15 membuktikan bahwa **manfaat *Federated Learning* tidak seragam, melainkan paling menguntungkan institusi yang memiliki keterbatasan kualitas data lokal**. V.A. Medical Center Long Beach (28,80% sel hilang, 139 sampel latih) menjadi penerima manfaat terbesar dengan kenaikan *Accuracy* `+6,00` poin persentase, *F1-Score* `+5,91` poin persentase, *ROC-AUC* `+4,66` poin persentase, dan pemangkasan variansi akurasi 4× lipat. Hungarian Institute of Cardiology (20,43% sel hilang, minim data `ca` dan `thal`) juga menikmati peningkatan stabil di semua metrik hingga melampaui batas atas *Centralized* pada *FedProx* μ = 0,01 (`Acc 0,8500` vs `0,8182`; `AUC 0,9246` vs `0,9116`). Di sisi lain, Cleveland Clinic yang memiliki data paling bersih (0,15% hilang) dan ukuran terbesar (`n_train = 212`, bobot agregasi 33,0%) mengalami sedikit *negative transfer* pada *FedAvg* polos sebelum kembali unggul pada *FedProx* μ = 0,1 (`AUC 0,9253` melampaui *Local-only* `0,9223`). Sementara itu, penurunan *Accuracy* tampak pada Switzerland dari `0,8947` (*Local-only*) menjadi `0,7474` (*FedAvg*) tidak boleh ditafsirkan sebagai kegagalan mutlak: pada *Local-only* dan *Centralized*, model memanfaatkan ketimpangan 94,74% kelas positif untuk hampir selalu menebak positif (*Specificity* `0,00–0,20`), sedangkan model global *federated* yang dipengaruhi bobot *n_k* Cleveland (33,0%) dan Hungarian (31,9%) memiliki batas keputusan lebih seimbang sehingga lebih mampu mendeteksi kelas negatif Switzerland (*Specificity* naik ke `0,40`), dengan catatan tetap bahwa hanya 1 sampel kelas 0 per *seed* membuat angka *per-client* Switzerland tidak reliabel.

Keempat, dari sudut pandang ***trade-off* biaya komunikasi dan privasi**, arsitektur MLP ringkas (1.729 parameter) menghasilkan beban jaringan yang amat ringan, yakni 54,03 KB per ronde dan kurang dari 1 MB untuk keseluruhan siklus pelatihan (853,69–950,95 KB). Dibandingkan pemindahan basis data rekam medis mentah lintas rumah sakit yang melanggar regulasi privasi dan rawan kebocoran identitas pasien, *Federated Learning* menawarkan efisiensi komunikasi yang sangat layak bahkan pada jaringan pita sempit. Meskipun demikian, secara keamanan kriptografis perlu dicatat bahwa pertukaran bobot *plaintext* tetap memerlukan penguatan *Differential Privacy* dan *Secure Aggregation* pada lingkungan produksi untuk memitigasi risiko serangan *gradient inversion*.

## 4.9 Aplikasi Streamlit (Deployment)

Tahap *Deployment* (Tahap 10) bertujuan mengemas seluruh artefak model terlatih (`models/*.pt`), pipa prapemrosesan tersimpan (`models/preprocessor_*.joblib`), simulasi interaktif *Federated Learning*, serta tabel dan grafik evaluasi ke dalam Produk 3 berupa aplikasi web Streamlit (`app/app.py` dan `app/ui_components.py`) yang dapat dijalankan dengan satu perintah. Pemisahan lapisan logika inferensi (`src/inference.py`) dan lapisan antarmuka (`app/app.py`) memastikan konsistensi prediksi serta memungkinkan pengujian otomatis menggunakan `pytest`. Perintah instalasi, pengujian otomatis (*smoke test*), dan eksekusi aplikasi dirangkum pada Kode 4.2.


**Kode 4.2 Perintah Instalasi, Smoke Test Otomatis, dan Menjalankan Aplikasi Streamlit**

```bash
# 1. Instalasi seluruh dependensi
pip install -r requirements.txt

# 2. Menjalankan uji otomatis (smoke test inferensi, validasi input, & simulasi FL)
python -m pytest -v tests/test_inference.py
# Hasil terverifikasi: 6 passed (100% lulus)

# 3. Menjalankan aplikasi web interaktif Streamlit
streamlit run app/app.py
```

Aplikasi dirancang dengan tema terang bergaya *kertas EKG* (`#F6F3F2`, `#1B1F3B`, `#D62839`, `#0F6B7A`) dan navigasi bilah atas lima menu (*Beranda*, *Prediksi*, *Simulasi FL*, *Hasil & Dataset*, serta *Tentang*) tanpa *sidebar* maupun *banner* peringatan mengganggu di bagian atas; *disclaimer* etika medis dan ucapan terima kasih peneliti tetap dicantumkan secara wajib pada menu *Tentang* dan satu baris *footer* di seluruh halaman. Aplikasi memanfaatkan mekanisme *caching* (`@st.cache_resource` dan `@st.cache_data`) sehingga memuat bobot dan *preprocessor* secara instan tanpa menjalankan ulang pelatihan berat saat awal dibuka. Seluruh 6 kasus uji pada `tests/test_inference.py` lulus 100% dan pengujian *Streamlit AppTest* memverifikasi 0 pengecualian (*exception*) di seluruh lima halaman dengan keluaran prediksi konsisten (misalnya profil *default* menghasilkan probabilitas `47,24%` pada model *Global FedAvg*). Bukti visual antarmuka aplikasi dan eksekusi terminal dicantumkan pada Gambar 4.13 hingga Gambar 4.17.

`[TEMPEL GAMBAR: reports/figures/fig13_app_beranda.png, Tangkapan layar menu Beranda dari streamlit run app/app.py (http://localhost:8501), memperlihatkan bilah navigasi 5 menu, hero kertas EKG 4 RS + Model Global FedAvg, proporsi 4 institusi, dan diagram SVG Cara Kerja.]`

<p align="center"><strong>Gambar 4.13 Tampilan Menu Beranda Aplikasi Streamlit (Monitor EKG Konseptual dan Diagram Cara Kerja)</strong></p>

Gambar 4.13 memperlihatkan halaman *Beranda* yang berfungsi sebagai ringkasan visual konsep *Federated Learning* melalui ilustrasi monitor EKG 4 institusi ditambah lajur agregasi berbobot global (dengan keterangan eksplisit bahwa grafik merupakan ilustrasi konseptual) serta diagram alur pertukaran bobot.

`[TEMPEL GAMBAR: reports/figures/fig14_app_prediksi.png, Tangkapan layar menu Prediksi dari streamlit run app/app.py, memperlihatkan dropdown 7 pilihan model, contoh profil cepat Risiko Tinggi, form 13 atribut dalam 3 kolom, pita gauge probabilitas 94,57%, dan tabel perbandingan lintas model.]`

<p align="center"><strong>Gambar 4.14 Tampilan Menu Prediksi Aplikasi Streamlit (Form 13 Atribut, Pilihan Model, dan Probabilitas)</strong></p>

Gambar 4.14 memperlihatkan fungsionalitas utama inferensi pada menu *Prediksi*, termasuk validasi rentang input, opsi "Tidak diketahui" untuk atribut yang kerap kosong (`ca`, `thal`, `slope`, `fbs`, `chol`), pita probabilitas bergaya EKG (`94,57%` pada contoh profil risiko tinggi), serta perbandingan keluaran probabilitas lintas ketujuh model (*Global FedAvg*, *Global FedProx*, *Centralized*, dan keempat model *Local-only*).

`[TEMPEL GAMBAR: reports/figures/fig15_app_simulasi_fl.png, Tangkapan layar menu Simulasi FL dari streamlit run app/app.py setelah menjalankan simulasi 12 ronde (FedAvg mu=0,0, selesai 4,36 detik, Val Loss 0,3817, Val ROC-AUC 0,9061, biaya komunikasi 648,4 KB).]`

<p align="center"><strong>Gambar 4.15 Tampilan Menu Simulasi FL Aplikasi Streamlit (Kontrol Parameter dan Kurva Konvergensi)</strong></p>

Gambar 4.15 membuktikan kemampuan simulasi langsung *FedAvg* dan *FedProx* di perangkat CPU dalam waktu sangat singkat (4,36 detik untuk 12 ronde, mencapai *Global Val Loss* 0,3817 dan *ROC-AUC* 0,9061 dengan biaya komunikasi 648,4 KB) sehingga pengguna dapat mengamati secara interaktif dampak *local epochs* dan parameter proksimal μ.

`[TEMPEL GAMBAR: reports/figures/fig16_app_hasil_tentang.png, Tangkapan layar berdampingan menu Hasil & Dataset (tabel CSV Fase 9) dan menu Tentang (premis privasi, disclaimer medis era 1980-an, DOI CC BY 4.0, dan ucapan terima kasih 4 peneliti utama).]`

<p align="center"><strong>Gambar 4.16 Tampilan Menu Hasil & Dataset serta Menu Tentang Aplikasi Streamlit</strong></p>

Gambar 4.16 menampilkan keterhubungan langsung antara aplikasi dan berkas hasil nyata (`reports/tables/*.csv` dan `reports/figures/*.png`) tanpa penulisan angka manual di kode, disertai transparansi etika dan kredit ilmiah penuh pada menu *Tentang*.

`[TEMPEL GAMBAR: reports/figures/fig17_terminal_bukti_eksekusi.png, Tangkapan layar terminal PowerShell yang memperlihatkan keluaran sukses python -m src.data_collect (validasi 4 berkas UCI 100% COCOK) serta python -m pytest -v tests/test_inference.py (6 passed).]`

<p align="center"><strong>Gambar 4.17 Bukti Eksekusi Perintah Terminal Pipeline Data Collection dan Smoke Test Pytest</strong></p>

Gambar 4.17 mendokumentasikan reproduksibilitas penuh seluruh modul *source code* (Produk 2) dari verifikasi berkas mentah hingga lulusnya seluruh pengujian otomatis.

---

# BAB V PENUTUP

Bab ini merangkum temuan kunci dari seluruh sepuluh tahap *Data Science* (Tahap 1 hingga Tahap 10) untuk menjawab setiap rumusan masalah secara lugas, menguraikan keterbatasan penelitian secara jujur, serta menyampaikan rekomendasi pengembangan lanjutan yang melengkapi keempat produk akhir wajib.

## 5.1 Kesimpulan

Berdasarkan seluruh rangkaian eksperimen dan analisis pada Bab IV, keempat rumusan masalah yang ditetapkan pada Sub-bab 1.2 dapat dijawab satu per satu sebagai berikut:

1. **Pembuktian Kuantitatif Sifat *Non-IID* (Menjawab Rumusan Masalah 1):** Keempat institusi medis dalam dataset *Heart Disease* UCI terbukti sangat *Non-IID* pada seluruh dimensi statistik. *Label skew* mencapai Chi-Square = 157,38 (*p* = 6,73×10⁻³⁴; Cramér's *V* = 0,4136) dengan rentang proporsi positif ekstrem dari 36,05% di Hungarian hingga 93,50% di Switzerland (TVD maksimum 0,5744; JSD 0,2909). Pada fitur numerik, 21 dari 30 pasangan uji KS dua sampel signifikan (*p*_Bonf < 0,05), sementara seluruh 9 fitur kategorikal/biner signifikan pada uji Chi-Square (*p* < 10⁻¹⁰). Selain itu, terdapat *missingness skew* ekstrem, di mana Cleveland memiliki 98,02% baris lengkap sedangkan tiga rumah sakit lainnya memiliki 99,50%–100% baris dengan minimal satu atribut hilang (termasuk 100% nilai `chol = 0` di Switzerland yang terbukti sebagai *missing* terselubung melalui uji sensitivitas `chol > 0`).
2. **Desain Pipeline Terdesentralisasi Bebas *Data Leakage* (Menjawab Rumusan Masalah 2):** Alur pembersihan per *client* berhasil menurunkan 920 baris mentah menjadi 918 baris bersih (menghapus 2 duplikat identik dan mengonversi nilai mustahil `chol = 0`, `trestbps = 0`, serta `ca = 9` menjadi `NaN`) tanpa imputasi dini. Pipa prapemrosesan `FederatedStatsClient` dan `FederatedStatsServer` menghasilkan 36 fitur terstandardisasi secara seragam lintas institusi hanya lewat pertukaran statistik ringkas `(n, sum, sum_sq)` dari partisi *train*. Uji *assertion* otomatis pada 5/5 *seed* membuktikan indeks *train/val/test* saling lepas dan statistik *scaler federated* identik hingga presisi numerik `10⁻¹⁰` dengan standardisasi *train-only* tanpa pernah menyentuh data *validation* maupun *test*.
3. **Perbandingan Kinerja Skenario A, B, C, *Ablation*, dan Biaya Komunikasi (Menjawab Rumusan Masalah 3):** Pada evaluasi *Global Test Micro* (5 *seed*), skenario *Centralized* (batas atas yang melanggar privasi) mencapai *Accuracy* 0,8374 ± 0,0166, *F1-Score* 0,8562 ± 0,0122, dan *ROC-AUC* 0,9147 ± 0,0157. Skenario *FedAvg* memperoleh *Accuracy* 0,8101 ± 0,0242, *F1-Score* 0,8328 ± 0,0218, dan *ROC-AUC* 0,8911 ± 0,0176—sedikit tertinggal dari *Local-only* pada akurasi gabungan (0,8187 ± 0,0303) akibat *client drift* dari perbedaan ekstrem `pos_weight` lokal (0,0750 di Switzerland hingga 1,7703 di Hungarian). Namun, penambahan suku proksimal *FedProx* (μ = 0,1) berhasil mengungguli *Local-only* pada *ROC-AUC* (0,8980 ± 0,0138 vs 0,8941 ± 0,0199) sekaligus mencatat *Specificity* tertinggi di seluruh skenario (0,8097 ± 0,0608), mendekati batas atas *Centralized* dalam jarak 1,67 poin persentase *ROC-AUC* tanpa memindahkan data mentah dan dengan biaya komunikasi sangat kecil (rata-rata 853,69–950,95 KB total). Pada level *per-client*, V.A. Medical Center Long Beach memperoleh manfaat terbesar (+6,00 poin persentase *Accuracy*, +5,91 poin persentase *F1-Score*, dan penurunan simpangan baku akurasi 4× lipat), diikuti Hungarian yang dengan *FedProx* μ = 0,01 bahkan melampaui *Centralized* (*Accuracy* 0,8500 vs 0,8182; *ROC-AUC* 0,9246 vs 0,9116). Studi *ablation* mengonfirmasi bahwa `E = 5` atau ronde berlebih (`R = 30–40`) menurunkan performa akibat *drift*/*overfitting*, dan 13 fitur standar lebih unggul dibandingkan penambahan fitur turunan `hr_pct_max` dan `rpp`.
4. **Implementasi Deployment Aplikasi Web dan Etika (Menjawab Rumusan Masalah 4):** Seluruh model terlatih, simulasi interaktif CPU *FedAvg*/*FedProx*, serta laporan grafik dan tabel telah diintegrasikan ke dalam aplikasi Streamlit (`app/app.py`) dengan 5 menu navigasi bilah atas bertema kertas EKG yang dapat dijalankan lewat satu perintah (`streamlit run app/app.py`). Seluruh 6 kasus uji otomatis pada `tests/test_inference.py` lulus 100%, serta *disclaimer* etika medis dan ucapan terima kasih kepada keempat peneliti utama UCI dicantumkan secara eksplisit pada menu Tentang dan *footer* aplikasi.

## 5.2 Keterbatasan

Sejalan dengan prinsip pelaporan ilmiah yang jujur, penelitian ini memiliki enam keterbatasan utama yang perlu menjadi perhatian dalam menafsirkan hasil:

1. **Ukuran Sampel Kecil dan Ketimpangan Ekstrem Switzerland:** Total data bersih hanya 918 pasien lintas empat rumah sakit. Khusus University Hospital Zurich (Switzerland), jumlah sampel kelas negatif hanya 8 pasien sehingga partisi *validation* dan *test* masing-masing hanya memuat **1 sampel kelas 0** per *seed*. Akibatnya, metrik *Specificity* dan *ROC-AUC* *per-client* pada Switzerland bervariansi sangat tinggi (`± 0,27` hingga `± 0,55`) dan tidak dapat ditafsirkan berdiri sendiri.
2. **Data Historis Era 1980-an dan Bias Kohort Rujukan:** Seluruh data dikumpulkan lebih dari tiga dekade lalu dari pasien yang dirujuk menjalani angiografi koroner, bukan sampel acak populasi umum modern. Prevalensi penyakit, protokol pemeriksaan, dan karakteristik demografis masa kini dapat berbeda jauh sehingga model tidak boleh dipakai sebagai alat diagnosis klinis.
3. **Simulasi Satu Proses CPU Tanpa Jaringan Fisik:** Pelatihan *Federated Learning* disimulasikan secara sekuensial dalam satu proses Python CPU dengan partisipasi penuh 4/4 *client* tiap ronde, sehingga belum memodelkan latensi jaringan nyata, *stragglers*, kegagalan koneksi (*client dropout*), maupun keterbatasan perangkat keras heterogen.
4. **Belum Diterapkannya Mekanisme Privasi Kriptografis Lanjutan:** Meskipun data mentah tidak pernah dikirim ke server, pertukaran gradien atau bobot model polos (*plaintext*) secara teoretis masih rentan terhadap serangan rekonstruksi data (*gradient inversion*) tanpa tambahan *Differential Privacy* (DP) atau *Secure Aggregation* (SecAgg).
5. **Tingkat Kekosongan Ekstrem pada Fitur Diagnostik Lanjutan:** Atribut `ca` (96%–99% hilang di tiga rumah sakit), `thal` (42%–90%), dan `chol` (100% hilang di Switzerland) memaksa model bergantung pada indikator *missing* dan imputasi statistik, yang dapat menyamarkan sinyal klinis asli di institusi selain Cleveland.
6. **Ruang Arsitektur Model Terbatas pada MLP Tabular Ringan:** Eksperimen difokuskan pada MLP 2 lapisan tersembunyi untuk menyamakan pembandingan lintas skenario; model *federated* berbasis *gradient-boosted trees* atau kalibrasi probabilitas khusus per institusi belum dieksplorasi.

## 5.3 Saran

Berdasarkan temuan analisis kritis dan keterbatasan yang teridentifikasi, saran pengembangan untuk penelitian maupun implementasi lanjutan meliputi:

1. **Eksplorasi *Personalized Federated Learning* (PFL):** Mengingat adanya ketimpangan distribusi kelas ekstrem seperti Switzerland dan Cleveland, penelitian selanjutnya disarankan membandingkan metode personalisasi seperti *FedBN*, *Ditto*, atau *local fine-tuning* pasca-agregasi guna meminimalkan *negative transfer* pada rumah sakit berdata lengkap sambil tetap membantu rumah sakit berdata minim.
2. **Penambahan *Differential Privacy* dan *Secure Aggregation*:** Sebelum diadopsi pada infrastruktur rumah sakit sungguhan, protokol pertukaran bobot perlu dilengkapi *Differential Privacy* (misal DP-SGD) dan *Secure Aggregation* beserta analisis *trade-off* antara anggaran privasi (ε) dan penurunan *ROC-AUC*.
3. **Validasi Eksternal pada Data Klinis Modern dan Kalibrasi Ambang Lokal:** Pengujian lanjutan sebaiknya menggunakan dataset klinis multi-sentra yang lebih besar dan mutakhir, disertai kalibrasi probabilitas (*Platt scaling* atau *temperature scaling*) dan penyesuaian ambang keputusan berbasis kebutuhan klinis lokal masing-masing institusi.
4. **Penerapan Kerangka Terdistribusi Nyata:** Memigrasikan arsitektur `FederatedClient` dan `FederatedServer` ke kerangka komunikasi terdistribusi seperti Flower (*flwr*) atau gRPC di atas kontainer terpisah untuk mengevaluasi latensi jaringan, ketahanan *dropout*, dan sinkronisasi asinkron secara realistis.

---

# DAFTAR PUSTAKA

[1] H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. Agüera y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data," in *Proc. Int. Conf. Artificial Intelligence and Statistics (AISTATS)*, 2017.
[2] T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated Optimization in Heterogeneous Networks," in *Proc. Machine Learning and Systems (MLSys)*, 2020.
[3] R. Detrano *et al.*, "International application of a new probability algorithm for the diagnosis of coronary artery disease," *American Journal of Cardiology*, vol. 64, pp. 304–310, 1989.
[4] A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, "Heart Disease [Dataset]," UCI Machine Learning Repository, 1989. [Online]. Available: https://archive.ics.uci.edu/dataset/45/heart+disease. doi: 10.24432/C52P4X.
[5] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.

---

# LAMPIRAN

## Lampiran 1: Kontribusi Anggota Kelompok

Pembagian peran dan kontribusi masing-masing anggota kelompok **[NAMA KELOMPOK]** pada penyelesaian sepuluh tahap *Data Science* serta empat produk akhir wajib dicatat pada Tabel L.1.


**Tabel L.1 Matriks Kontribusi Anggota Kelompok [NAMA KELOMPOK]**

| No | Nama Lengkap – NIM | Peran / Tahapan yang Dikerjakan | Produk Akhir | Persentase / Paraf |
| :---: | --- | --- | :---: | :---: |
| 1 | [NAMA ANGGOTA 1] – [NIM 1] | [ISI PERAN / TAHAP] | [1 / 2 / 3 / 4] | [ISI %] |
| 2 | [NAMA ANGGOTA 2] – [NIM 2] | [ISI PERAN / TAHAP] | [1 / 2 / 3 / 4] | [ISI %] |
| 3 | [NAMA ANGGOTA 3] – [NIM 3] | [ISI PERAN / TAHAP] | [1 / 2 / 3 / 4] | [ISI %] |
| 4 | [NAMA ANGGOTA 4] – [NIM 4] | [ISI PERAN / TAHAP] | [1 / 2 / 3 / 4] | [ISI %] |
| 5 | [NAMA ANGGOTA 5] – [NIM 5] | [ISI PERAN / TAHAP] | [1 / 2 / 3 / 4] | [ISI %] |
| 6 | [NAMA ANGGOTA 6] – [NIM 6] | [ISI PERAN / TAHAP] (hapus jika tidak terpakai) | [1 / 2 / 3 / 4] | [ISI %] |

## Lampiran 2: Tautan Repository dan Struktur Folder Final

Tautan repositori proyek (GitHub / Google Drive / Arsip Pengumpulan): **[ISI TAUTAN REPOSITORY]**

Struktur direktori final proyek `fl-heart-disease/` yang mencakup seluruh empat produk akhir wajib adalah sebagai berikut:


**Kode L.1 Struktur Direktori Final Proyek fl-heart-disease**

```text
fl-heart-disease/
├── dataset/
│   ├── raw/                        # Berkas asli UCI (READ-ONLY) + MANIFEST.md
│   │   ├── processed.cleveland.data
│   │   ├── reprocessed.hungarian.data
│   │   ├── processed.switzerland.data
│   │   ├── processed.va.data
│   │   └── MANIFEST.md
│   ├── clean/                      # Hasil data cleaning per client (918 baris total)
│   │   ├── cleveland.csv           # 303 baris
│   │   ├── hungarian.csv           # 293 baris
│   │   ├── switzerland.csv         # 123 baris
│   │   └── va_long_beach.csv       # 199 baris
│   └── docs/
│       ├── kamus_data.md           # Kamus data 14 atribut + target biner
│       └── cleaning_log.csv        # Log 22 baris aturan pembersihan per client
├── src/                            # Source code modular (SEED=42, 5 seed evaluasi)
│   ├── config.py, utils.py, check_env.py
│   ├── data_collect.py, data_understanding.py, eda.py
│   ├── data_cleaning.py, preprocessing.py, feature_selection.py
│   ├── data_splitting.py, models.py, federated.py
│   ├── train_all.py, evaluate.py, inference.py
│   └── build_report_diagrams.py, report_docx_utils.py, build_report_sections.py, build_report.py
├── models/                         # 40 checkpoint per seed, alias seed 42, preprocessor .joblib
├── reports/
│   ├── figures/                    # fig3_1, fig3_2 (diagram B&W) + fig01–fig12 (PNG 200 dpi)
│   └── tables/                     # 29 berkas tabel hasil eksperimen (CSV)
├── app/
│   ├── app.py                      # Aplikasi web Streamlit (5 menu bilah atas)
│   └── ui_components.py            # Visualisasi Canvas EKG, SVG Cara Kerja, tabel HTML
├── .streamlit/config.toml          # Konfigurasi tema terang Kertas EKG
├── laporan/                        # LAPORAN_PROJECT_FL_HEART_DISEASE.docx + bab Markdown
├── tests/test_inference.py         # 6 kasus uji otomatis pytest (6/6 lulus)
├── notebooks/                      # Direktori eksplorasi opsional
├── requirements.txt                # Daftar dependensi Python 3.10+ CPU
└── README.md                       # Panduan instalasi, reproduksi, dan penggunaan
```

## Lampiran 3: Kamus Data

Kamus data lengkap untuk keempat belas atribut standar UCI *Heart Disease* beserta kolom `target` biner turunan yang bersumber langsung dari `dataset/docs/kamus_data.md` disajikan pada Tabel L.2.


**Tabel L.2 Kamus Data 14 Atribut Standar UCI Heart Disease dan Target Biner**

| No | Kolom | Arti Medis Singkat | Tipe | Rentang / Nilai Valid | Satuan |
| :---: | --- | --- | --- | --- | --- |
| 1 | age | Usia pasien saat pemeriksaan | Numerik | 28–77 | Tahun |
| 2 | sex | Jenis kelamin biologis pasien | Biner | 0=perempuan; 1=laki-laki | Kode |
| 3 | cp | Tipe nyeri dada (chest pain type) | Kategorikal | 1=typical; 2=atypical; 3=non-anginal; 4=asymptomatic | Kode |
| 4 | trestbps | Tekanan darah sistolik istirahat | Numerik | >0 (non-nol: 80–200; 1 nilai 0 -> NaN) | mm Hg |
| 5 | chol | Kadar kolesterol serum | Numerik | >0 (non-nol: 85–603; 172 nilai 0 -> NaN) | mg/dl |
| 6 | fbs | Gula darah puasa > 120 mg/dl | Biner | 0=tidak (<=120); 1=ya (>120) | Kode |
| 7 | restecg | Hasil EKG saat istirahat | Kategorikal | 0=normal; 1=abnormal ST-T; 2=hipertrofi LV | Kode |
| 8 | thalach | Denyut jantung maksimum saat uji latih | Numerik | 60–202 | bpm |
| 9 | exang | Angina dipicu latihan fisik | Biner | 0=tidak; 1=ya | Kode |
| 10 | oldpeak | Depresi segmen ST akibat latihan | Numerik | -2,6 hingga 6,2 (negatif=elevasi ST) | mm |
| 11 | slope | Kemiringan segmen ST puncak latihan | Kategorikal | 1=upsloping; 2=flat; 3=downsloping | Kode |
| 12 | ca | Jumlah pembuluh darah terwarnai fluoroskopi | Kategorikal | 0, 1, 2, 3 (1 nilai 9,0 -> NaN) | Pembuluh |
| 13 | thal | Hasil pemindaian talium (thallium test) | Kategorikal | 3=normal; 6=fixed defect; 7=reversible defect | Kode |
| 14 | num | Status penyakit angiografi (target asli) | Ordinal | 0 (<50% penyempitan); 1–4 (>50%) | Kelas 0–4 |
| 15 | target | Label klasifikasi biner turunan Fase 4 | Biner | 0 (num=0); 1 (num in {1,2,3,4}) | Kelas 0/1 |

*Sumber: dataset/docs/kamus_data.md mengacu pada dokumentasi resmi UCI heart-disease.names.*

## Lampiran 4: Cleaning Log

Seluruh rekaman aturan pembersihan data yang diterapkan secara terpisah pada masing-masing institusi (*client*) dari berkas `dataset/docs/cleaning_log.csv` (22 catatan) disajikan pada Tabel L.3.


**Tabel L.3 Log Pembersihan Data per Institusi (dataset/docs/cleaning_log.csv)**

| Client | Aturan Pembersihan | Kolom | Terdampak | Ringkasan Tindakan |
| --- | --- | --- | --- | --- |
| cleveland | 1 konversi penanda missing ke NaN | seluruh_13_fitur | 6 sel | Penanda mentah (?) dikonversi menjadi NaN |
| cleveland | 2 hapus duplikat persis | seluruh_14_kolom | 0 baris | Tidak ada penghapusan |
| cleveland | 6 standarisasi tipe dan target biner | seluruh_13_fitur, num, target | 303 baris | Cast 13 fitur ke float64, num ke int64, tambah kolom target (0 jika num==0; 1 jika num 1..4) |
| hungarian | 1 konversi penanda missing ke NaN | seluruh_13_fitur | 781 sel | Penanda mentah (-9, -9.0) dikonversi menjadi NaN |
| hungarian | 2 hapus duplikat persis | seluruh_14_kolom | 1 baris | Hapus baris duplikat identik (indeks raw: [163], simpan kemunculan pertama) |
| hungarian | 3 kode kategori tidak valid ke NaN | ca | 1 sel | Ubah nilai di luar [0.0, 1.0, 2.0, 3.0] (ditemukan: [9.0]) menjadi NaN |
| hungarian | 6 standarisasi tipe dan target biner | seluruh_13_fitur, num, target | 293 baris | Cast 13 fitur ke float64, num ke int64, tambah kolom target (0 jika num==0; 1 jika num 1..4) |
| switzerland | 1 konversi penanda missing ke NaN | seluruh_13_fitur | 273 sel | Penanda mentah (?) dikonversi menjadi NaN |
| switzerland | 2 hapus duplikat persis | seluruh_14_kolom | 0 baris | Tidak ada penghapusan |
| switzerland | 4 nilai fisiologis mustahil ke NaN | chol | 123 sel | Ubah chol == 0 menjadi NaN (baris tetap dipertahankan) |
| switzerland | 5 verifikasi oldpeak negatif | oldpeak | 11 sel | Dipertahankan apa adanya (rentang -2.6 hingga -0.1 mm) |
| switzerland | 6 standarisasi tipe dan target biner | seluruh_13_fitur, num, target | 123 baris | Cast 13 fitur ke float64, num ke int64, tambah kolom target (0 jika num==0; 1 jika num 1..4) |
| va_long_beach | 1 konversi penanda missing ke NaN | seluruh_13_fitur | 698 sel | Penanda mentah (?) dikonversi menjadi NaN |
| va_long_beach | 2 hapus duplikat persis | seluruh_14_kolom | 1 baris | Hapus baris duplikat identik (indeks raw: [187], simpan kemunculan pertama) |
| va_long_beach | 4 nilai fisiologis mustahil ke NaN | chol | 49 sel | Ubah chol == 0 menjadi NaN (baris tetap dipertahankan) |
| va_long_beach | 4 nilai fisiologis mustahil ke NaN | trestbps | 1 sel | Ubah trestbps == 0 menjadi NaN (baris tetap dipertahankan) |
| va_long_beach | 5 verifikasi oldpeak negatif | oldpeak | 1 sel | Dipertahankan apa adanya (rentang -0.5 hingga -0.5 mm) |
| va_long_beach | 6 standarisasi tipe dan target biner | seluruh_13_fitur, num, target | 199 baris | Cast 13 fitur ke float64, num ke int64, tambah kolom target (0 jika num==0; 1 jika num 1..4) |
| cleveland | 7 analisis outlier IQR tanpa hapus | age, trestbps, chol, thalach, oldpeak | 20 sel_outlier | Ditandai di cleaning_outlier_analysis.csv; TIDAK dihapus |
| hungarian | 7 analisis outlier IQR tanpa hapus | age, trestbps, chol, thalach, oldpeak | 30 sel_outlier | Ditandai di cleaning_outlier_analysis.csv; TIDAK dihapus |
| switzerland | 7 analisis outlier IQR tanpa hapus | age, trestbps, chol, thalach, oldpeak | 6 sel_outlier | Ditandai di cleaning_outlier_analysis.csv; TIDAK dihapus |
| va_long_beach | 7 analisis outlier IQR tanpa hapus | age, trestbps, chol, thalach, oldpeak | 13 sel_outlier | Ditandai di cleaning_outlier_analysis.csv; TIDAK dihapus |

*Sumber: dataset/docs/cleaning_log.csv hasil eksekusi python -m src.data_cleaning.*

## Lampiran 5: Cuplikan Kode Penting (Client, Server, dan Agregasi FedAvg)

Cuplikan kode berikut diambil langsung dari berkas `src/federated.py` untuk memperlihatkan isolasi data pada sisi *Client* (`FederatedClient.local_train` beserta suku proksimal *FedProx*) dan mekanisme agregasi berbobot jumlah sampel *n_k* pada sisi *Server* (`FederatedServer.aggregate`).


**Kode L.2 Implementasi Kelas FederatedClient dan Pelatihan Lokal FedAvg/FedProx (src/federated.py)**

```python
class FederatedClient:
    """Representasi satu institusi medis (client) pada skema Federated Learning."""

    def __init__(
        self,
        client_id: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        input_dim: int,
    ) -> None:
        self.client_id = client_id
        self.X_train = np.asarray(X_train, dtype=np.float32).copy()
        self.y_train = np.asarray(y_train, dtype=np.int64).copy()
        self.X_val = np.asarray(X_val, dtype=np.float32).copy()
        self.y_val = np.asarray(y_val, dtype=np.int64).copy()
        self.input_dim = int(input_dim)
        self.n_samples = int(len(self.y_train))

        # pos_weight dihitung murni dari distribusi data TRAIN lokal client ini
        self.pos_weight: torch.Tensor = compute_pos_weight(self.y_train)

    def local_train(
        self,
        global_weights: OrderedDict,
        epochs: int,
        lr: float,
        batch_size: int,
        mu: float = 0.0,
        weight_decay: float = 1e-4,
        seed: Optional[int] = None,
    ) -> Tuple[OrderedDict, int, float]:
        """Melatih model lokal selama `epochs` dari bobot global terkini.

        Jika mu > 0.0, ditambahkan suku proksimal FedProx:
            (mu / 2) * sum_p || w_p - w_global_p ||_2^2
        """
        if seed is not None:
            set_seed(seed)

        model = HeartDiseaseMLP(input_dim=self.input_dim)
        model.load_state_dict(copy.deepcopy(global_weights))
        model.train()

        # Simpan referensi tensor bobot global untuk suku proksimal FedProx
        global_params_ref: Optional[Dict[str, torch.Tensor]] = None
        if mu > 0.0:
            global_params_ref = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
            }

        X_tensor = torch.from_numpy(self.X_train)
        y_tensor = torch.from_numpy(self.y_train.astype(np.float32))
        effective_bs = min(int(batch_size), self.n_samples)
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        epoch_losses: List[float] = []
        for _ in range(int(epochs)):
            perm = torch.randperm(self.n_samples, generator=generator)
            batch_loss_sum = 0.0
            batch_count = 0
            for start in range(0, self.n_samples, effective_bs):
                batch_idx = perm[start : start + effective_bs]
                xb = X_tensor[batch_idx]
                yb = y_tensor[batch_idx]

                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)

                if mu > 0.0 and global_params_ref is not None:
                    prox_term = torch.tensor(0.0, dtype=torch.float32)
                    for name, param in model.named_parameters():
                        prox_term = prox_term + torch.sum((param - global_params_ref[name]) ** 2)
                    loss = loss + 0.5 * float(mu) * prox_term

                loss.backward()
                optimizer.step()
                batch_loss_sum += float(loss.item()) * len(yb)
                batch_count += len(yb)

            epoch_losses.append(batch_loss_sum / max(batch_count, 1))

        updated_weights = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
        )
        mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        return updated_weights, self.n_samples, mean_train_loss
```


**Kode L.3 Implementasi Kelas FederatedServer, Metode aggregate() FedAvg, dan Biaya Komunikasi (src/federated.py)**

```python
class FederatedServer:
    """Server koordinator FedAvg / FedProx yang hanya mengagregasi bobot model."""

    def __init__(
        self,
        clients: List[FederatedClient],
        input_dim: int,
        seed: int = 42,
    ) -> None:
        self.clients = clients
        self.input_dim = int(input_dim)
        self.seed = int(seed)

        set_seed(self.seed)
        self.global_model = HeartDiseaseMLP(input_dim=self.input_dim)
        self.num_parameters = count_parameters(self.global_model)

        # Gabungan data validasi semua client (HANYA validasi, bukan train maupun test)
        self._X_global_val = np.vstack([c.X_val for c in self.clients])
        self._y_global_val = np.concatenate([c.y_val for c in self.clients])

    def get_global_weights(self) -> OrderedDict:
        """Mengambil salinan bobot model global saat ini."""
        return OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in self.global_model.state_dict().items()
        )

    @staticmethod
    def aggregate(client_updates: List[Tuple[OrderedDict, int]]) -> OrderedDict:
        """Agregasi FedAvg berbobot jumlah sampel n_k: w_global = sum((n_k / N) * w_k)."""
        total_samples = sum(n_k for _, n_k in client_updates)
        if total_samples <= 0:
            raise ValueError("Total sampel untuk agregasi FedAvg harus > 0.")

        first_weights = client_updates[0][0]
        aggregated: OrderedDict = OrderedDict()
        for key in first_weights.keys():
            weighted_sum = torch.zeros_like(first_weights[key], dtype=torch.float32)
            for weights, n_k in client_updates:
                weight_ratio = float(n_k) / float(total_samples)
                weighted_sum += weights[key].to(torch.float32) * weight_ratio
            aggregated[key] = weighted_sum
        return aggregated

    def compute_communication_cost(self, rounds_executed: int, bytes_per_param: int = 4) -> Dict[str, Any]:
        """Menghitung biaya komunikasi: ronde x 2 (down+up) x jumlah parameter x 4 byte x jumlah client."""
        n_clients = len(self.clients)
        bytes_per_round = 2 * self.num_parameters * bytes_per_param * n_clients
        total_bytes = int(rounds_executed) * bytes_per_round
        return {
            "num_parameters": self.num_parameters,
            "num_clients": n_clients,
            "bytes_per_param": bytes_per_param,
            "bytes_per_round": bytes_per_round,
            "rounds_executed": int(rounds_executed),
            "total_bytes": total_bytes,
            "total_kb": round(total_bytes / 1024.0, 2),
            "total_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        }
```

## Lampiran 6: Disclaimer Penggunaan dan Ucapan Terima Kasih Peneliti

**PERINGATAN ETIKA DAN MEDIS:** Seluruh model klasifikasi, hasil evaluasi, simulasi *Federated Learning*, serta aplikasi web Streamlit (`app/app.py`) dalam proyek ini dibangun menggunakan data klinis historis era 1980-an dari UCI Machine Learning Repository semata-mata untuk tujuan pembelajaran, praktik akademik, dan penelitian ilmu komputer pada Mata Kuliah Pembelajaran Mesin (INF11123). Keluaran probabilitas maupun klasifikasi risiko dari sistem ini **BUKAN merupakan alat diagnosis medis**, tidak menggantikan pemeriksaan dokter atau tenaga kesehatan profesional, dan tidak boleh dijadikan dasar keputusan klinis pada pasien nyata.

**SITASI DAN LISENSI DATASET:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Lisensi: Creative Commons Attribution 4.0 International (CC BY 4.0).

**UCAPAN TERIMA KASIH KEPADA PENELITI UTAMA PENGUMPUL DATA:**

- Andras Janosi, M.D. (*Hungarian Institute of Cardiology, Budapest*)
- William Steinbrunn, M.D. (*University Hospital, Zurich*)
- Matthias Pfisterer, M.D. (*University Hospital, Basel*)
- Robert Detrano, M.D., Ph.D. (*V.A. Medical Center, Long Beach* dan *Cleveland Clinic Foundation*)
