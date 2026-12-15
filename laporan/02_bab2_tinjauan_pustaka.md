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
