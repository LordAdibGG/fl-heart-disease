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
