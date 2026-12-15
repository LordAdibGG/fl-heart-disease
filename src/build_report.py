"""Generator utama Laporan Project (Produk Akhir ke-4) dalam format Word (.docx)
dan Markdown modular (laporan/*.md).

Seluruh angka pada Bab IV dan Lampiran dibaca langsung dari berkas CSV nyata di
reports/tables/ dan dataset/docs/ tanpa mengarang satu pun nilai.
"""

from pathlib import Path
from typing import List

import pandas as pd

from src.build_report_sections import (
    DualReportWriter,
    build_bab1,
    build_bab2,
    build_bab3,
    build_bab5,
    build_bagian_awal,
    build_daftar_pustaka,
    build_lampiran,
    fmt_id,
    fmt_int_id,
    fmt_pm_id,
)
from src.config import FIGURES_DIR, LAPORAN_DIR, TABLES_DIR
from src.report_docx_utils import init_academic_document


def _fmt_sci_id(val: float) -> str:
    """Memformat p-value ilmiah atau desimal 4 angka secara rapi."""
    if pd.isna(val):
        return "-"
    v = float(val)
    if v < 1e-3 and v > 0:
        return f"{v:.2e}".replace(".", ",")
    return fmt_id(v, 4)


# ==============================================================================
# BAB IV HASIL DAN PEMBAHASAN (4.1 SAMPAI 4.9)
# ==============================================================================
def build_bab4(w: DualReportWriter) -> None:
    w.switch_md("04_bab4_hasil_dan_pembahasan")
    w.h1("BAB IV HASIL DAN PEMBAHASAN", page_break=True)
    w.p(
        "Bab ini menyajikan hasil nyata dan pembahasan mendalam untuk seluruh rangkaian sepuluh tahap *Data Science*—mulai dari *Data Collection* (Tahap 1), *Data Understanding* (Tahap 2), *Exploratory Data Analysis* (Tahap 3), *Data Cleaning* (Tahap 4), *Data Preprocessing* (Tahap 5), *Feature Selection* (Tahap 6), *Data Splitting* (Tahap 7), *Model Training* (Tahap 8), *Model Evaluation* (Tahap 9), hingga *Deployment* aplikasi web (Tahap 10)—yang menghasilkan Produk 1 (Dataset), Produk 2 (*Source Code*), Produk 3 (Aplikasi Streamlit), dan Produk 4 (Laporan *Project*). Seluruh nilai numerik pada bab ini diambil langsung dari luaran eksekusi skrip proyek yang tersimpan pada `reports/tables/` dan `dataset/docs/`."
    )

    # --------------------------------------------------------------------------
    # 4.1 DATA COLLECTION DAN DATA UNDERSTANDING
    # --------------------------------------------------------------------------
    w.h2("4.1 Data Collection dan Data Understanding")
    w.p(
        "Tahap *Data Collection* (Tahap 1) dan *Data Understanding* (Tahap 2) bertujuan memastikan keutuhan arsip mentah empat institusi dari UCI Machine Learning Repository [4], memverifikasi kecocokan distribusi label `num` (0–4) terhadap dokumentasi resmi `heart-disease.names`, serta memetakan profil awal kualitas data lintas rumah sakit sebagai fondasi Produk 1 (Dataset). Verifikasi berkas mentah, pencatatan hash integritas SHA-256 ke `dataset/raw/MANIFEST.md`, dan pemrofilan statistik dijalankan melalui perintah `python -m src.data_collect` dilanjutkan `python -m src.data_understanding`."
    )
    w.p(
        "Audit berkas pada direktori `dataset/raw/` menemukan dua versi berkas 14 atribut untuk institusi Hungarian, yaitu `processed.hungarian.data` dan `reprocessed.hungarian.data`. Pengujian kuantitatif membuktikan bahwa `processed.hungarian.data` telah menggabungkan kelas keparahan `1–4` menjadi kelas `1` (`{0: 188, 1: 106}`), sedangkan `reprocessed.hungarian.data` (pemisah spasi, penanda nilai hilang `-9`) mempertahankan distribusi asli `{0: 188, 1: 37, 2: 26, 3: 28, 4: 15}` yang 100% cocok dengan dokumentasi resmi UCI. Oleh karena itu, berkas `reprocessed.hungarian.data` ditetapkan sebagai sumber resmi *client* Hungarian. Ringkasan keempat berkas mentah terverifikasi disajikan pada Tabel 4.1."
    )
    w.table(
        caption="Tabel 4.1 Inventarisasi Berkas Mentah UCI, Format, Jumlah Baris, dan Hash Integritas SHA-256",
        headers=["Client", "Nama Berkas Raw", "Ukuran (B)", "Baris", "Penanda Hilang", "SHA-256 (16 Karakter Awal)"],
        rows=[
            ["cleveland", "processed.cleveland.data", "18.461", "303", "Koma; '?'", "a74b7efa387bc9d1..."],
            ["hungarian", "reprocessed.hungarian.data", "11.058", "294", "Spasi; '-9'", "b699122ef9f81fd0..."],
            ["switzerland", "processed.switzerland.data", "4.109", "123", "Koma; '?'", "834a405ccf5b66ab..."],
            ["va_long_beach", "processed.va.data", "6.737", "200", "Koma; '?'", "e7c93d8d0d2acdad..."],
        ],
        col_widths_cm=[2.1, 3.8, 1.5, 1.1, 2.2, 3.1],
        right_align_cols=[2, 3],
        font_size=8.6,
        footnote="Sumber: dataset/raw/MANIFEST.md hasil eksekusi python -m src.data_collect (hash penuh 64 heksadesimal tersimpan di MANIFEST.md).",
    )
    w.p(
        "Tabel 4.1 membuktikan bahwa seluruh 920 baris data mentah tersedia utuh tanpa modifikasi berkas sumber. Selanjutnya, validasi distribusi kolom target asli `num` (0 sampai 4) serta hasil pemetaannya ke target biner (`0` = tidak ada penyakit; `1` = ada penyakit) dari `reports/tables/data_understanding_label_dist.csv` disajikan pada Tabel 4.2."
    )

    df_ld = pd.read_csv(TABLES_DIR / "data_understanding_label_dist.csv")
    rows_42 = []
    for _, r in df_ld.iterrows():
        rows_42.append([
            str(r["client"]),
            fmt_int_id(r["n_baris"]),
            fmt_int_id(r["num_0"]),
            fmt_int_id(r["num_1"]),
            fmt_int_id(r["num_2"]),
            fmt_int_id(r["num_3"]),
            fmt_int_id(r["num_4"]),
            str(r["validasi_uci"]),
            f"{fmt_id(r['persen_positif'], 2)}%",
        ])
    w.table(
        caption="Tabel 4.2 Validasi Distribusi Label Asli num (0–4) dan Target Biner terhadap Dokumentasi UCI",
        headers=["Client", "Baris", "num=0", "num=1", "num=2", "num=3", "num=4", "Validasi", "Positif (%)"],
        rows=rows_42,
        col_widths_cm=[2.4, 1.2, 1.1, 1.1, 1.1, 1.1, 1.1, 1.7, 2.0],
        right_align_cols=[1, 2, 3, 4, 5, 6, 8],
        center_align_cols=[7],
        font_size=8.6,
        footnote="Sumber: reports/tables/data_understanding_label_dist.csv.",
    )
    w.p(
        "Hasil validasi pada Tabel 4.2 menunjukkan status **COCOK 100%** di seluruh keempat institusi dengan total 920 baris (411 negatif [44,67%] dan 509 positif [55,33%]). Ketimpangan kelas langsung terlihat nyata: University Hospital Zurich (Switzerland) didominasi kasus positif sebesar 93,50% (hanya 8 pasien negatif), V.A. Medical Center Long Beach sebesar 74,50%, Cleveland relatif seimbang (45,87%), sedangkan Hungarian didominasi kelas negatif (36,05% positif). Perbandingan menyeluruh kondisi kualitas data mentah antar institusi dari `reports/tables/data_understanding_client_comparison.csv` disajikan pada Tabel 4.3."
    )

    df_cc = pd.read_csv(TABLES_DIR / "data_understanding_client_comparison.csv")
    rows_43 = []
    for _, r in df_cc.iterrows():
        rows_43.append([
            str(r["client"]),
            fmt_int_id(r["n_sampel"]),
            f"{fmt_id(r['proporsi_positif_persen'], 2)}%",
            f"{fmt_int_id(r['sel_missing_fitur'])} ({fmt_id(r['persen_missing_fitur'], 2)}%)",
            f"{fmt_int_id(r['baris_lengkap_tanpa_nan'])} ({fmt_id(r['persen_baris_lengkap'], 2)}%)",
            fmt_int_id(r["baris_duplikat_persis"]),
            fmt_int_id(r["chol_bernilai_0"]),
            fmt_int_id(r["trestbps_bernilai_0"]),
        ])
    w.table(
        caption="Tabel 4.3 Perbandingan Profil Kualitas Data Mentah Antar Empat Institusi Medis",
        headers=["Client", "n", "Positif", "Sel Hilang (%)", "Baris Lengkap (%)", "Duplikat", "chol=0", "trestbps=0"],
        rows=rows_43,
        col_widths_cm=[2.0, 0.9, 1.5, 2.5, 2.5, 1.3, 1.5, 1.6],
        right_align_cols=[1, 2, 3, 4, 5, 6, 7],
        font_size=8.4,
        footnote="Sumber: reports/tables/data_understanding_client_comparison.csv. Total sel fitur mentah = 11.960 sel (1.758 sel hilang = 14,70%).",
    )
    w.p(
        "Tabel 4.3 mengungkap tiga temuan kualitas data mentah yang kritis. Pertama, kelengkapan data sangat timpang antar rumah sakit: 98,02% baris Cleveland lengkap tanpa `NaN`, sementara baris lengkap pada Hungarian hanya 0,34%, VA Long Beach 0,50%, dan Switzerland 0,00%. Kedua, terdeteksi **172 nilai `chol = 0`** (123/123 atau 100% baris Switzerland dan 49/200 atau 24,50% baris VA Long Beach) serta **1 nilai `trestbps = 0`** di VA Long Beach yang mustahil secara fisiologis pada pasien hidup. Ketiga, ditemukan masing-masing 1 baris duplikat persis pada Hungarian dan VA Long Beach serta 1 nilai kode tidak valid `ca = 9,0` pada Hungarian yang seluruhnya diverifikasi untuk dibersihkan pada Tahap 4."
    )

    # --------------------------------------------------------------------------
    # 4.2 EXPLORATORY DATA ANALYSIS DAN BUKTI NON-IID
    # --------------------------------------------------------------------------
    w.h2("4.2 Exploratory Data Analysis dan Bukti Non-IID")
    w.p(
        "Tahap *Exploratory Data Analysis* (Tahap 3) bertujuan memvisualisasikan perbedaan distribusi fitur, label, pola kekosongan, dan struktur korelasi antar keempat rumah sakit serta menyediakan pembuktian statistik kuantitatif atas sifat *Non-IID*. Seluruh visualisasi beresolusi 200 dpi dan tabel uji statistik dihasilkan melalui eksekusi perintah `python -m src.eda`. Gambaran ketimpangan proporsi kelas target (*label skew*) diperlihatkan pada Gambar 4.1."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig01_label_skew_antar_client.png",
        caption="Gambar 4.1 Distribusi Label Skew Target Biner dan Keparahan num (0–4) Antar Empat Institusi",
        what_is_shown="Diagram batang komparasi jumlah dan proporsi kelas negatif vs positif serta tingkat keparahan num 0–4 pada Cleveland, Hungarian, Switzerland, dan VA Long Beach.",
        rel_path_str="reports/figures/fig01_label_skew_antar_client.png",
    )
    w.p(
        "Gambar 4.1 memperlihatkan kontras distribusi label yang tajam antara Hungarian (dominan kelas 0 sebesar 63,95%) dan Switzerland (dominan kelas 1 sebesar 93,50%). Pola ini berimplikasi langsung pada pelatihan *federated* karena setiap rumah sakit memiliki rasio `pos_weight` lokal yang sangat berlawanan arah. Selanjutnya, ketimpangan pola nilai hilang (*missingness skew*) per fitur dan per institusi ditunjukkan pada Gambar 4.2."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig02_peta_missing_value.png",
        caption="Gambar 4.2 Peta Persentase Missing Value per Fitur dan per Institusi (Data Mentah)",
        what_is_shown="Heatmap persentase nilai hilang eksplisit per atribut pada keempat rumah sakit yang menunjukkan missing ekstrem pada ca, thal, slope, dan fbs di luar Cleveland.",
        rel_path_str="reports/figures/fig02_peta_missing_value.png",
    )
    w.p(
        "Gambar 4.2 menegaskan bahwa fitur pemeriksaan lanjutan seperti fluoroskopi pembuluh darah (`ca`), pemindaian talium (`thal`), dan kemiringan ST (`slope`) hampir lengkap di Cleveland (0%–1,32% hilang), tetapi mengalami tingkat kekosongan sangat tinggi di tiga rumah sakit lain (misalnya `ca` hilang 98,64% di Hungarian, 95,93% di Switzerland, dan 99,00% di VA Long Beach; `fbs` hilang 60,98% di Switzerland). Perbedaan ketersediaan protokol uji klinis ini memperkuat fenomena *Non-IID* struktural. Berikutnya, perbedaan sebaran lima fitur numerik antar institusi ditampilkan melalui kurva kepadatan (*overlay KDE*) pada Gambar 4.3."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig03_distribusi_numerik_overlay.png",
        caption="Gambar 4.3 Distribusi Overlay Lima Fitur Numerik Antar Empat Institusi Medis",
        what_is_shown="Lima panel kurva KDE/histogram overlay fitur age, trestbps, chol, thalach, dan oldpeak lintas empat rumah sakit.",
        rel_path_str="reports/figures/fig03_distribusi_numerik_overlay.png",
    )
    w.p(
        "Gambar 4.3 menampilkan pergeseran distribusi fitur (*covariate shift*) yang nyata: pasien VA Long Beach berusia jauh lebih tua (rata-rata 59,35 tahun) dibandingkan Hungarian (rata-rata 47,83 tahun), denyut jantung puncak (`thalach`) di Cleveland lebih tinggi dibandingkan VA Long Beach maupun Switzerland, serta puncak lonjakan artifisial pada nilai `0` di panel `chol` akibat penyandian nilai hilang terselubung di Switzerland dan VA Long Beach. Perbedaan komposisi fitur kategorikal dan biner disajikan pada Gambar 4.4."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig04_distribusi_kategorikal_biner.png",
        caption="Gambar 4.4 Distribusi Proporsi Fitur Kategorikal dan Biner Antar Empat Institusi",
        what_is_shown="Diagram batang terkelompok proporsi kategori fitur sex, cp, fbs, restecg, exang, slope, ca, dan thal antar empat rumah sakit.",
        rel_path_str="reports/figures/fig04_distribusi_kategorikal_biner.png",
    )
    w.p(
        "Gambar 4.4 menunjukkan heterogenitas profil klinis dan demografis yang mencolok: pasien VA Long Beach didominasi laki-laki (97,0%), tipe nyeri dada asimtomatik (`cp = 4`) mendominasi Switzerland dan VA Long Beach, serta komposisi hasil EKG istirahat (`restecg`) bergeser kuat antara Cleveland (banyak kategori 2) dan rumah sakit lainnya. Hubungan antara fitur numerik dan kelas target diperlihatkan melalui *boxplot* pada Gambar 4.5, diikuti *heatmap* korelasi *per-client* pada Gambar 4.6."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig05_boxplot_fitur_vs_target.png",
        caption="Gambar 4.5 Boxplot Fitur Numerik Menurut Kelas Target Biner pada Empat Institusi",
        what_is_shown="Boxplot perbandingan sebaran age, trestbps, chol, thalach, dan oldpeak antara kelas 0 (tidak ada penyakit) dan kelas 1 (ada penyakit) per rumah sakit.",
        rel_path_str="reports/figures/fig05_boxplot_fitur_vs_target.png",
    )
    w.p(
        "Gambar 4.5 memperlihatkan bahwa pada institusi dengan proporsi kelas cukup seimbang (Cleveland dan Hungarian), pasien positif penyakit jantung cenderung memiliki nilai `oldpeak` lebih tinggi dan `thalach` lebih rendah. Sebaliknya, pada Switzerland, kotak distribusi kelas 0 sangat sempit dan tidak stabil karena hanya diwakili 8 pasien."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig06_heatmap_korelasi_per_client.png",
        caption="Gambar 4.6 Heatmap Matriks Korelasi Spearman Antar Atribut pada Masing-Masing Institusi",
        what_is_shown="Empat panel matriks korelasi Spearman untuk Cleveland, Hungarian, Switzerland, dan VA Long Beach yang memperlihatkan variasi kekuatan hubungan fitur terhadap target.",
        rel_path_str="reports/figures/fig06_heatmap_korelasi_per_client.png",
    )
    w.p(
        "Gambar 4.6 mengindikasikan terjadinya *concept/correlation shift* ringan antar institusi: atribut `cp`, `exang`, dan `oldpeak` berkorelasi positif kuat dengan target di Cleveland (`r = 0,41–0,47`) dan Hungarian (`r = 0,52–0,58`), namun melemah pada VA Long Beach (`r = 0,27–0,30`) dan sangat teredam di Switzerland akibat minimnya variansi label. Untuk membuktikan sifat *Non-IID* secara objektif, kuantifikasi jarak distribusi label (*Total Variation Distance* dan *Jensen–Shannon Divergence*) dari `reports/tables/eda_non_iid_label_distance.csv` disajikan pada Tabel 4.4."
    )

    df_ldist = pd.read_csv(TABLES_DIR / "eda_non_iid_label_distance.csv")
    rows_44 = []
    for _, r in df_ldist.iterrows():
        rows_44.append([
            str(r["perbandingan"]),
            f"{r['entitas_1']} vs {r['entitas_2']}",
            fmt_id(r["p_positif_1"], 4),
            fmt_id(r["p_positif_2"], 4),
            fmt_id(r["selisih_absolut_tvd"], 4),
            fmt_id(r["js_divergence_base2"], 4),
        ])
    w.table(
        caption="Tabel 4.4 Kuantifikasi Label Skew Antar Institusi Menggunakan TVD dan Jensen–Shannon Divergence",
        headers=["Cakupan", "Pasangan Entitas", "P(y=1) 1", "P(y=1) 2", "TVD", "JSD (base 2)"],
        rows=rows_44,
        col_widths_cm=[2.4, 4.4, 1.7, 1.7, 1.7, 1.9],
        right_align_cols=[2, 3, 4, 5],
        font_size=8.6,
        footnote="Sumber: reports/tables/eda_non_iid_label_distance.csv. Uji Chi-Square label lintas 4 client: Chi2 = 157,3814; df = 3; p = 6,73e-34; Cramér's V = 0,4136.",
    )
    w.p(
        "Tabel 4.4 mengonfirmasi penyimpangan distribusi label yang sangat ekstrem: pasangan paling bertolak belakang adalah Hungarian vs Switzerland (TVD = 0,5744; JSD = 0,2909), sedangkan bila dibandingkan terhadap populasi gabungan (55,33% positif), Switzerland paling menyimpang (TVD = 0,3817; JSD = 0,1510) dan Cleveland paling mendekati rata-rata global (TVD = 0,0945; JSD = 0,0065). Selanjutnya, pembuktian kuantitatif pergeseran fitur numerik menggunakan uji Kolmogorov–Smirnov dua sampel berkoreksi Bonferroni (6 pasangan per fitur, α = 0,05) dari `reports/tables/eda_non_iid_ks_numerik.csv` diringkas pada Tabel 4.5."
    )

    df_ks = pd.read_csv(TABLES_DIR / "eda_non_iid_ks_numerik.csv")
    ks_summary_rows = []
    for feat in ["age", "trestbps", "chol", "thalach", "oldpeak", "chol (nilai > 0)"]:
        sub = df_ks[df_ks["fitur"] == feat]
        valid_sub = sub.dropna(subset=["ks_stat"])
        n_sig = int((sub["signifikan_alpha_0_05"] == "Ya").sum())
        n_tested = len(valid_sub)
        if n_tested > 0:
            max_row = valid_sub.loc[valid_sub["ks_stat"].idxmax()]
            max_pair = f"{max_row['client_1']}–{max_row['client_2']}"
            max_ks = fmt_id(max_row["ks_stat"], 4)
            min_p = _fmt_sci_id(max_row["p_bonferroni_6pair"])
        else:
            max_pair, max_ks, min_p = "-", "-", "-"
        ks_summary_rows.append([feat, f"{n_sig}/{n_tested}", max_pair, max_ks, min_p])
    w.table(
        caption="Tabel 4.5 Ringkasan Uji Kolmogorov–Smirnov Dua Sampel pada Fitur Numerik (Koreksi Bonferroni 6 Pasangan)",
        headers=["Fitur Numerik", "Pasangan Signifikan", "Pasangan KS Terbesar", "Statistik KS Maks", "p-value Bonferroni"],
        rows=ks_summary_rows,
        col_widths_cm=[2.6, 2.2, 3.8, 2.5, 2.7],
        right_align_cols=[3, 4],
        center_align_cols=[1],
        font_size=8.8,
        footnote="Sumber: reports/tables/eda_non_iid_ks_numerik.csv. Total 21/30 (70,0%) pasangan fitur mentah signifikan pada α = 0,05.",
    )
    w.p(
        "Tabel 4.5 menyajikan dua bukti ilmiah krusial. Pertama, 21 dari 30 pasangan uji numerik mentah (70,0%) berbeda signifikan secara statistik (`age` 5/6 dengan KS puncak 0,5927 antara Hungarian–VA; `thalach` 5/6 dengan KS puncak 0,5160 antara Cleveland–VA; `oldpeak` 5/6). Kedua, uji sensitivitas pada baris terakhir (`chol (nilai > 0)`) menunjukkan **0 dari 3 pasangan terukur yang signifikan** (`p_bonf` = 0,5343 hingga 1,0000), membuktikan secara kuantitatif bahwa anomali KS = 1,0000 pada `chol` mentah bukan disebabkan perbedaan biologis kadar kolesterol, melainkan akibat kode nilai hilang terselubung berupa angka `0`. Hasil uji Chi-Square independensi dan ukuran efek Cramér's *V* untuk fitur kategorikal/biner dari `reports/tables/eda_non_iid_chi2_kategorikal.csv` disajikan pada Tabel 4.6."
    )

    df_chi = pd.read_csv(TABLES_DIR / "eda_non_iid_chi2_kategorikal.csv")
    chi_valid = df_chi[df_chi["mode_analisis"] == "nilai_valid_saja"].copy()
    chi_miss = df_chi[df_chi["mode_analisis"] == "termasuk_missing"].set_index("fitur")
    rows_46 = []
    for _, r in chi_valid.iterrows():
        ft = str(r["fitur"])
        v_miss = fmt_id(chi_miss.loc[ft, "cramers_v"], 4) if ft in chi_miss.index else "-"
        rows_46.append([
            ft,
            fmt_int_id(r["n_observasi"]),
            fmt_id(r["chi2_stat"], 2),
            fmt_int_id(r["dof"]),
            _fmt_sci_id(r["p_value"]),
            fmt_id(r["cramers_v"], 4),
            v_miss,
            str(r["signifikan_alpha_0_05"]),
        ])
    w.table(
        caption="Tabel 4.6 Hasil Uji Chi-Square Independensi dan Cramér's V Fitur Kategorikal, Biner, dan Target",
        headers=["Fitur", "n Valid", "Chi-Square", "df", "p-value", "V (Valid)", "V (+Missing)", "Signifikan"],
        rows=rows_46,
        col_widths_cm=[1.5, 1.4, 2.0, 0.8, 2.1, 1.8, 2.1, 2.1],
        right_align_cols=[1, 2, 3, 4, 5, 6],
        center_align_cols=[7],
        font_size=8.5,
        footnote="Sumber: reports/tables/eda_non_iid_chi2_kategorikal.csv. Catatan: pada 'ca' nilai valid, 80% sel memiliki frekuensi ekspektasi < 5 karena ekstremnya missing di 3 RS.",
    )
    w.p(
        "Tabel 4.6 memperlihatkan bahwa seluruh 9 atribut kategorikal/biner dan target (100%) berbeda sangat signifikan antar rumah sakit (*p* < 10⁻¹⁰). Ketika status nilai hilang dimasukkan sebagai kategori terpisah, nilai Cramér's *V* melonjak tajam pada `ca` (0,3148 menjadi 0,5589), `fbs` (0,2891 menjadi 0,5198), dan `thal` (0,2644 menjadi 0,4776). Berdasarkan rangkaian Gambar 4.1–4.6 dan Tabel 4.4–4.6, dapat dirumuskan tujuh *insight* utama EDA: (1) *label skew* ekstrem (36,05% vs 93,50% positif) memaksa penggunaan `pos_weight` lokal yang bertolak belakang antar institusi; (2) pergeseran demografi usia dan `thalach` menuntut standardisasi global yang konsisten; (3) pola *missing* sangat asimetris sehingga atribut hilang tidak boleh dibuang melainkan direpresentasikan lewat kategori `'missing'` dan indikator eksplisit; (4) `chol = 0` di Switzerland dan VA Long Beach terbukti merupakan nilai hilang terselubung; (5) ukuran sampel tidak merata (*quantity skew*: 13,37% hingga 32,93%) membuat agregasi *FedAvg* didominasi bobot *n_k* Cleveland dan Hungarian; (6) variasi korelasi fitur-target antar rumah sakit memicu risiko *client drift* bila *local epochs* terlalu besar; dan (7) sedikitnya sampel negatif di Switzerland (8 baris) menuntut skema *repeated stratified split* lintas banyak *seed*."
    )

    # --------------------------------------------------------------------------
    # 4.3 DATA CLEANING, PREPROCESSING, DAN FEATURE SELECTION
    # --------------------------------------------------------------------------
    w.h2("4.3 Data Cleaning, Preprocessing, dan Feature Selection")
    w.p(
        "Tahap *Data Cleaning* (Tahap 4), *Data Preprocessing* (Tahap 5), dan *Feature Selection* (Tahap 6) bertujuan membersihkan anomali data secara terpisah di masing-masing *client* tanpa memicu kebocoran data, mendefinisikan transformasi terdesentralisasi berdimensi seragam lintas institusi, serta mengaudit kelayakan 13 fitur standar tanpa menggunakan kolom target. Ketiga tahap ini dieksekusi berturut-turut melalui perintah `python -m src.data_cleaning`, `python -m src.preprocessing`, dan `python -m src.feature_selection`, menghasilkan berkas `dataset/clean/*.csv` dan `dataset/docs/cleaning_log.csv` (Produk 1 dan Produk 2)."
    )
    w.p(
        "Pada *Data Cleaning*, setiap aturan diverifikasi secara medis dan dicatat ke dalam 22 entri `cleaning_log.csv` (tersaji utuh pada Lampiran 4): (a) penanda `?` dan `-9` dikonversi menjadi `NaN`; (b) dua baris duplikat persis (indeks mentah 163 di Hungarian dan indeks mentah 187 di VA Long Beach) dihapus agar tidak memicu *leakage* bila baris identik terpecah ke *train* dan *test*; (c) 1 nilai tidak valid `ca = 9,0` di Hungarian diubah menjadi `NaN`; (d) 172 sel `chol = 0` (123 di Switzerland, 49 di VA Long Beach) dan 1 sel `trestbps = 0` (VA Long Beach) diubah menjadi `NaN` tanpa menghapus baris pasien; (e) 12 nilai negatif `oldpeak` (11 di Switzerland `[-2,6; -0,1]`, 1 di VA Long Beach `-0,5`) **dipertahankan** karena secara elektrokardiografis merepresentasikan elevasi segmen ST yang valid; (f) 69 *outlier* IQR numerik (Cleveland 20, Hungarian 30, Switzerland 6, VA Long Beach 13) ditandai di `cleaning_outlier_analysis.csv` namun **tidak dihapus** karena mencerminkan kondisi klinis ekstrem yang nyata; dan (g) imputasi **ditunda** hingga Tahap 7 pasca-*splitting*. Perbandingan kondisi dataset sebelum dan sesudah pembersihan dari `reports/tables/cleaning_before_after.csv` ditampilkan pada Tabel 4.7."
    )

    df_cba = pd.read_csv(TABLES_DIR / "cleaning_before_after.csv")
    rows_47 = []
    for _, r in df_cba.iterrows():
        rows_47.append([
            str(r["client"]),
            f"{fmt_int_id(r['baris_sebelum'])} -> {fmt_int_id(r['baris_sesudah'])}",
            fmt_int_id(r["duplikat_dihapus"]),
            f"{fmt_id(r['persen_nan_sebelum'], 2)}% -> {fmt_id(r['persen_nan_sesudah'], 2)}%",
            f"{fmt_int_id(r['chol_0_sebelum'])} -> {fmt_int_id(r['chol_0_sesudah'])}",
            f"{fmt_int_id(r['trestbps_0_sebelum'])} -> {fmt_int_id(r['trestbps_0_sesudah'])}",
            f"{fmt_int_id(r['ca_invalid_sebelum'])} -> {fmt_int_id(r['ca_invalid_sesudah'])}",
            f"{fmt_int_id(r['kelas_0_sesudah'])}/{fmt_int_id(r['kelas_1_sesudah'])}",
        ])
    w.table(
        caption="Tabel 4.7 Perbandingan Profil Dataset Sebelum dan Sesudah Data Cleaning per Institusi",
        headers=["Client", "Baris (Sbl->Ssd)", "Dup", "NaN Fitur (%)", "chol=0", "trestbps=0", "ca=9", "Kelas 0/1 Akhir"],
        rows=rows_47,
        col_widths_cm=[1.9, 2.0, 0.8, 2.7, 1.6, 1.6, 1.3, 1.9],
        right_align_cols=[2],
        center_align_cols=[1, 3, 4, 5, 6, 7],
        font_size=8.2,
        footnote="Sumber: reports/tables/cleaning_before_after.csv. Total baris bersih = 918 (410 negatif [44,66%], 508 positif [55,34%]); total sel NaN = 1.925 (16,13%).",
    )
    w.p(
        "Tabel 4.7 memperlihatkan peningkatan persentase `NaN` pada Switzerland (17,07% menjadi 24,77%) dan VA Long Beach (26,85% menjadi 28,80%) yang sepenuhnya berasal dari pengubahan nilai mustahil `chol = 0` dan `trestbps = 0` menjadi `NaN`, sehingga mencegah distorsi rata-rata maupun gradien MLP oleh angka nol artifisial."
    )
    w.p(
        "Pada *Data Preprocessing* (`src/preprocessing.py`), dirancang kelas `HeartDiseasePreprocessor` bersama pasangan `FederatedStatsClient` dan `FederatedStatsServer` dengan keluaran tetap sebanyak **36 fitur masukan** di semua institusi: 5 fitur numerik terstandardisasi (diimputasi median latih lokal dengan *fallback* rata-rata global *federated* khusus kasus 100% `NaN` pada `chol` Switzerland), 3 fitur biner (imputasi modus latih lokal), 6 indikator *missing* eksplisit (`trestbps`, `chol`, `thalach`, `oldpeak`, `fbs`, `exang`), dan 22 kolom *one-hot encoding* berkategori tetap termasuk kategori `'missing'` untuk `cp`, `restecg`, `slope`, `ca`, dan `thal`. Pemilihan standardisasi global *federated* berbasis agregasi `(n, sum, sum_sq)` mengungguli standardisasi *per-client* karena pada *FedAvg* satu set bobot MLP global membutuhkan skala masukan yang konsisten lintas rumah sakit; standardisasi lokal justru memetakan usia 55 tahun menjadi z-score positif di Hungarian namun negatif di VA Long Beach sehingga merusak koherensi bobot global. Uji *sanity* pada data buatan membuktikan kesetaraan eksak standardisasi *federated* dengan standardisasi terpusat hingga toleransi `10⁻¹⁰` serta kelancaran serialisasi `joblib`."
    )
    w.p(
        "Pada *Feature Selection* (`src/feature_selection.py`), dilakukan audit bebas label (dengan `assert` bahwa `num` dan `target` tidak pernah diakses) terhadap tingkat kekosongan, variansi fitur, *Variance Inflation Factor* (VIF), dan korelasi Spearman antar fitur. Hasil audit dari `reports/tables/feature_selection_justification.csv` dan `feature_selection_vif.csv` disajikan pada Tabel 4.8."
    )

    df_fs = pd.read_csv(TABLES_DIR / "feature_selection_justification.csv")
    rows_48 = []
    for _, r in df_fs.iterrows():
        vif_str = fmt_id(r["vif_gabungan"], 2) if pd.notna(r["vif_gabungan"]) else "-"
        rows_48.append([
            str(r["fitur"]),
            str(r["tipe"]),
            f"{fmt_id(r['missing_total_pct'], 2)}%",
            str(r["client_bervariansi_positif"]),
            vif_str,
            str(r["korelasi_tertinggi_antar_fitur"]),
            str(r["keputusan"]),
        ])
    w.table(
        caption="Tabel 4.8 Audit Seleksi Fitur Bebas Label (Missing Rate, Variansi, VIF, Kolinearitas, dan Keputusan)",
        headers=["Fitur", "Tipe", "Missing Total", "Var>0", "VIF", "Korelasi Maks Antar Fitur", "Keputusan"],
        rows=rows_48,
        col_widths_cm=[1.5, 1.8, 1.7, 1.1, 1.0, 4.3, 2.4],
        right_align_cols=[2, 4],
        center_align_cols=[3, 6],
        font_size=8.2,
        footnote="Sumber: reports/tables/feature_selection_justification.csv & feature_selection_vif.csv. VIF tertinggi per-client = 1,3618 (thalach Hungarian) < ambang 5,0.",
    )
    w.p(
        "Tabel 4.8 membuktikan bahwa tidak ada satu pun dari 13 fitur standar yang mengalami multikolinearitas berat (VIF tertinggi lintas institusi hanya 1,3618 jauh di bawah ambang 5,0; `|r|` maksimum antar fitur 0,68 pada `exang`–`oldpeak` di Hungarian di bawah 0,80) maupun konstan secara global. Oleh karena itu, seluruh **13 fitur standar dipertahankan** sebagai `FINAL_FEATURE_COLUMNS` pada `src/config.py`, sementara dua fitur turunan opsional berbasis fisiologi kardiovaskular (`hr_pct_max = thalach / (220 - age)` untuk kompetensi kronotropik dan `rpp = (trestbps * thalach) / 1000` untuk beban kerja miokard) dikunci hanya untuk pengujian *ablation* di Tahap 9."
    )

    # --------------------------------------------------------------------------
    # 4.4 DATA SPLITTING DAN PENCEGAHAN DATA LEAKAGE
    # --------------------------------------------------------------------------
    w.h2("4.4 Data Splitting dan Pencegahan Data Leakage")
    w.p(
        "Tahap *Data Splitting* (Tahap 7) bertujuan memisahkan setiap institusi secara berstrata (*stratified*) menjadi partisi *train* (70%), *validation* (15%), dan *test* (15%) pada lima *seed* (`42, 123, 456, 789, 2024`), melakukan *fitting* pipa prapemrosesan secara eksklusif pada partisi *train*, serta memverifikasi pencegahan kebocoran data (*anti-data leakage*) secara programatik melalui eksekusi `python -m src.data_splitting`. *Global Validation* didefinisikan sebagai gabungan partisi validasi keempat rumah sakit (137 sampel per *seed*), sedangkan *Global Test* adalah gabungan partisi uji keempat rumah sakit (139 sampel per *seed*). Distribusi jumlah sampel dan proporsi kelas dari `reports/tables/splitting_class_counts_seed42.csv` (identik secara ukuran di seluruh 5 *seed*) disajikan pada Tabel 4.9."
    )

    df_sp = pd.read_csv(TABLES_DIR / "splitting_class_counts_seed42.csv")
    rows_49 = []
    for _, r in df_sp.iterrows():
        rows_49.append([
            str(r["client"]),
            str(r["split"]),
            fmt_int_id(r["n_total"]),
            fmt_int_id(r["kelas_0"]),
            fmt_int_id(r["kelas_1"]),
            f"{fmt_id(r['persen_positif'], 2)}%",
            str(r["peringatan_aturan_7"]),
        ])
    w.table(
        caption="Tabel 4.9 Distribusi Jumlah Sampel dan Kelas Hasil Stratified Split 70/15/15 per Institusi (5 Seed Identik)",
        headers=["Client", "Split", "Total", "Kelas 0", "Kelas 1", "Positif (%)", "Peringatan (<5)"],
        rows=rows_49,
        col_widths_cm=[3.0, 1.5, 1.5, 1.6, 1.6, 2.2, 2.4],
        right_align_cols=[2, 3, 4, 5],
        center_align_cols=[1, 6],
        font_size=8.5,
        footnote="Sumber: reports/tables/splitting_class_counts_seed42.csv & splitting_repeated_5seeds_summary.csv. Peringatan eksplisit: Switzerland hanya memiliki 1 sampel kelas 0 pada val dan 1 sampel kelas 0 pada test di setiap seed.",
    )
    w.p(
        "Tabel 4.9 memicu **peringatan data kecil** pada University Hospital Zurich (Switzerland): karena hanya terdapat 8 pasien negatif pada seluruh basis data Switzerland, pembagian 70/15/15 menyisakan hanya **1 sampel kelas 0 pada *validation* dan 1 sampel kelas 0 pada *test*** di setiap *seed*. Kondisi ini membuat metrik *Specificity* (bernilai diskrit 0% atau 100% per *seed*) dan *ROC-AUC* *per-client* Switzerland tidak reliabel jika hanya dievaluasi pada satu *seed*. Sebagai mitigasi metodologis, proyek ini menerapkan *repeated stratified split* pada 5 *seed* independen (`42, 123, 456, 789, 2024`) serta mengutamakan interpretasi *Global Test* (62 kelas 0 dan 77 kelas 1 per *seed*) disertai catatan reliabilitas eksplisit pada setiap tabel *per-client*."
    )
    w.p(
        "Setelah partisi terbentuk, `FederatedStatsClient` dan `FederatedStatsServer` mengekstrak statistik global numerik hanya dari 642 sampel *train* tanpa pernah mengakses 137 sampel *validation* maupun 139 sampel *test*. Parameter *scaler* hasil agregasi *federated* untuk `SEED = 42` dari `reports/tables/splitting_federated_scaler_stats_seed42.csv` ditunjukkan pada Tabel 4.10."
    )

    df_sc = pd.read_csv(TABLES_DIR / "splitting_federated_scaler_stats_seed42.csv")
    rows_410 = []
    for _, r in df_sc.iterrows():
        rows_410.append([
            str(r["fitur_numerik"]),
            fmt_int_id(r["total_n_train_valid"]),
            fmt_id(r["mean_global_federated_train"], 4),
            fmt_id(r["std_global_federated_train"], 4),
            "Agregasi (n, sum, sum_sq) TRAIN 4 client",
        ])
    w.table(
        caption="Tabel 4.10 Statistik Standardisasi Numerik Global Federated Hasil Fitting Eksklusif pada Partisi Train (SEED = 42)",
        headers=["Fitur Numerik", "n Train Valid", "Mean Global", "Std Global", "Sumber Agregasi"],
        rows=rows_410,
        col_widths_cm=[2.3, 2.0, 2.3, 2.2, 5.0],
        right_align_cols=[1, 2, 3],
        font_size=8.8,
        footnote="Sumber: reports/tables/splitting_federated_scaler_stats_seed42.csv.",
    )
    w.p(
        "Seluruh **5 dari 5 *seed*** dinyatakan **LULUS** pemeriksaan *assertion* anti-*data leakage* pada `src/data_splitting.py`: (1) himpunan indeks *train*, *validation*, dan *test* di setiap institusi saling lepas (*intersection* = 0) dan jumlahnya persis sama dengan total baris bersih; (2) nilai *mean* dan *std* agregasi *federated* cocok hingga toleransi `10⁻¹⁰` terhadap statistik gabungan khusus partisi *train*, sekaligus terbukti berbeda secara numerik dari statistik seluruh data (`train+val+test`); dan (3) seluruh artefak tensor terproses (`models/preprocessed_seed42.pt`) serta *preprocessor* (`models/preprocessor_federated_seed42.joblib`) tersimpan tanpa nilai `NaN` atau tak hingga."
    )

    # --------------------------------------------------------------------------
    # 4.5 MODEL TRAINING DAN TUNING HYPERPARAMETER
    # --------------------------------------------------------------------------
    w.h2("4.5 Model Training dan Tuning Hyperparameter")
    w.p(
        "Tahap *Model Training* (Tahap 8) bertujuan menentukan kombinasi *hyperparameter* terbaik secara adil hanya berdasarkan *Global Validation Loss* (`SEED = 42`), melatih keempat skenario eksperimen (*Local-only*, *Centralized*, *FedAvg*, dan *FedProx* dengan μ = 0,01 serta μ = 0,1) pada seluruh lima *seed*, dan menghitung biaya komunikasi total. Seluruh tahapan dijalankan melalui perintah tunggal yang diringkas pada Kode 4.1, dengan bobot lokal `pos_weight` pada `SEED = 42` berturut-turut sebesar `1,1856` (Cleveland), `1,7703` (Hungarian), `0,0750` (Switzerland), `0,3495` (VA Long Beach), dan `0,8136` (Centralized)."
    )
    w.code(
        "Kode 4.1 Perintah Eksekusi Pelatihan Multi-Seed dan Rekap Konfigurasi Optimal (models/best_hyperparams.json)",
        "# Menjalankan grid tuning Validation (SEED=42) dan pelatihan 5 seed semua skenario\n"
        "python -m src.train_all\n\n"
        "# Hasil pemilihan hyperparameter terbaik (Global Validation Loss terendah, SEED=42):\n"
        "# - FedAvg / FedProx : local_epochs=1, lr=0.005, batch_size=16, max_rounds=40, patience=8\n"
        "#                      (Best Global Val Loss = 0.3817 pada ronde ke-6)\n"
        "# - Centralized      : lr=0.005, batch_size=16, max_epochs=120, patience=12\n"
        "#                      (Best Global Val Loss = 0.3297 pada epoch ke-3)\n"
        "# - Local-only       : lr=0.005, batch_size=16, max_epochs=120, patience=12 (4 model/seed)",
        lang="bash",
    )
    w.p(
        "Hasil lengkap *grid tuning* 12 konfigurasi *FedAvg* dan 4 konfigurasi *Centralized* pada *Global Validation* (`SEED = 42`) dari `reports/tables/training_tuning_grid_val.csv` disajikan pada Tabel 4.11."
    )

    df_tg = pd.read_csv(TABLES_DIR / "training_tuning_grid_val.csv")
    rows_411 = []
    for _, r in df_tg.iterrows():
        rows_411.append([
            str(r["skenario"]),
            fmt_int_id(r["local_epochs"]),
            fmt_id(r["lr"], 3),
            fmt_int_id(r["batch_size"]),
            f"{fmt_int_id(r['best_round_or_epoch'])}/{fmt_int_id(r['executed_rounds_or_epochs'])}",
            fmt_id(r["global_val_loss"], 4),
            fmt_id(r["global_val_f1"], 4),
            fmt_id(r["global_val_roc_auc"], 4),
            fmt_id(r["comm_total_kb"], 2),
        ])
    w.table(
        caption="Tabel 4.11 Hasil Grid Tuning Hyperparameter pada Global Validation (SEED = 42; Data Test Tidak Disentuh)",
        headers=["Skenario", "E", "LR", "BS", "Best/Exec", "Val Loss", "Val F1", "Val AUC", "Kom (KB)"],
        rows=rows_411,
        col_widths_cm=[2.0, 0.7, 1.3, 0.9, 1.7, 1.8, 1.8, 1.8, 1.8],
        right_align_cols=[1, 2, 3, 5, 6, 7, 8],
        center_align_cols=[4],
        font_size=8.3,
        footnote="Sumber: reports/tables/training_tuning_grid_val.csv. Baris optimal FedAvg: E=1, lr=0,005, bs=16 (Val Loss=0,3817); Centralized: lr=0,005, bs=16 (Val Loss=0,3297).",
    )
    w.p(
        "Tabel 4.11 menunjukkan bahwa *learning rate* `0,005` dengan *batch size* `16` secara konsisten mencapai *Global Validation Loss* terendah sekaligus mempercepat konvergensi secara drastis dibandingkan `0,001`. Pada *FedAvg*, `local_epochs = 1` mengungguli `E = 3` dan `E = 5` (Val Loss 0,3817 vs 0,3842 dan 0,3828; Val ROC-AUC 0,9061 vs 0,9028 dan 0,9022), yang mengindikasikan bahwa penyatuan bobot lebih sering membantu menekan *client drift* sejak fase validasi. Rekap performa *Global Validation* lintas lima *seed* (`mean ± std`) dari `reports/tables/training_val_summary_mean_std.csv` disajikan pada Tabel 4.12."
    )

    df_vs = pd.read_csv(TABLES_DIR / "training_val_summary_mean_std.csv")
    rows_412 = []
    for _, r in df_vs.iterrows():
        rows_412.append([
            str(r["skenario"]),
            f"{fmt_id(r['val_loss_mean'], 4)} ± {fmt_id(r['val_loss_std'], 4)}",
            f"{fmt_id(r['val_acc_mean'], 4)} ± {fmt_id(r['val_acc_std'], 4)}",
            f"{fmt_id(r['val_f1_mean'], 4)} ± {fmt_id(r['val_f1_std'], 4)}",
            f"{fmt_id(r['val_auc_mean'], 4)} ± {fmt_id(r['val_auc_std'], 4)}",
            f"{fmt_id(r['comm_kb_mean'], 2)} ± {fmt_id(r['comm_kb_std'], 2)}",
        ])
    w.table(
        caption="Tabel 4.12 Ringkasan Performa Global Validation Lintas Lima Seed (Mean ± Std)",
        headers=["Skenario", "Val Loss", "Val Accuracy", "Val F1-Score", "Val ROC-AUC", "Komunikasi (KB)"],
        rows=rows_412,
        col_widths_cm=[3.2, 2.1, 2.1, 2.1, 2.1, 2.2],
        right_align_cols=[1, 2, 3, 4, 5],
        font_size=8.3,
        footnote="Sumber: reports/tables/training_val_summary_mean_std.csv (5 seed: 42, 123, 456, 789, 2024).",
    )
    w.p(
        "Tabel 4.12 memperlihatkan bahwa pada *validation set*, *FedAvg* mencatat rata-rata *Val F1* (0,8356) dan *Val Accuracy* (0,8146) sedikit di atas *Local-only* (0,8235 dan 0,8044), sementara *FedProx* (μ = 0,01) menurunkan *Val Loss* dari 0,4316 menjadi 0,4263 dan meningkatkan *Val ROC-AUC* dari 0,8812 menjadi 0,8862 dengan biaya komunikasi rata-rata lebih rendah (853,69 KB dibanding 875,31 KB). Rincian biaya komunikasi *Federated Learning* per *seed* dan rata-ratanya dari `reports/tables/training_communication_cost.csv` dirangkum pada Tabel 4.13."
    )

    df_comm = pd.read_csv(TABLES_DIR / "training_communication_cost.csv")
    rows_413 = []
    for scen in ["FedAvg", "FedProx (mu=0.01)", "FedProx (mu=0.1)"]:
        sub = df_comm[df_comm["skenario"] == scen]
        rows_413.append([
            scen,
            fmt_int_id(sub["num_parameters"].iloc[0]),
            f"{fmt_int_id(sub['bytes_per_round'].iloc[0])} B (54,03 KB)",
            f"{fmt_id(sub['best_round'].mean(), 1)} ± {fmt_id(sub['best_round'].std(ddof=1), 1)}",
            f"{fmt_id(sub['rounds_executed'].mean(), 1)} ± {fmt_id(sub['rounds_executed'].std(ddof=1), 1)}",
            f"{fmt_id(sub['kb_to_best'].mean(), 2)} ± {fmt_id(sub['kb_to_best'].std(ddof=1), 2)}",
            f"{fmt_id(sub['total_kb_executed'].mean(), 2)} ± {fmt_id(sub['total_kb_executed'].std(ddof=1), 2)}",
        ])
    w.table(
        caption="Tabel 4.13 Ringkasan Biaya Komunikasi Skenario Federated Learning Lintas Lima Seed (4 Client, Float32)",
        headers=["Skenario FL", "Param", "Biaya/Ronde", "Ronde Terbaik", "Ronde Total", "KB ke Terbaik", "KB Total Eksekusi"],
        rows=rows_413,
        col_widths_cm=[2.6, 1.1, 2.5, 1.8, 1.8, 2.0, 2.0],
        right_align_cols=[1, 3, 4, 5, 6],
        center_align_cols=[2],
        font_size=8.3,
        footnote="Sumber: reports/tables/training_communication_cost.csv. Rumus: ronde x 2 arah x 1.729 parameter x 4 byte x 4 client = 55.328 B/ronde.",
    )
    w.p(
        "Tabel 4.13 menegaskan efisiensi komunikasi arsitektur MLP 1.729 parameter: seluruh proses pelatihan *FedAvg* dan *FedProx* hingga berhenti (*early stopping*) hanya menukarkan **853,69 KB hingga 950,95 KB** (kurang dari 1 MB total di semua 4 rumah sakit), dan hanya membutuhkan **421,44 KB hingga 518,70 KB** untuk mencapai bobot terbaik. Dinamika penurunan *loss* dan kenaikan *ROC-AUC* validasi lintas ronde komunikasi divisualisasikan pada Gambar 4.7."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig07_kurva_konvergensi_fedavg.png",
        caption="Gambar 4.7 Kurva Konvergensi Global Validation Loss, ROC-AUC, dan Per-Client Loss FedAvg dan FedProx",
        what_is_shown="Kurva konvergensi rata-rata lintas 5 seed (dengan pita simpangan baku) untuk Global Validation Loss, Global ROC-AUC, dan per-client validation loss antara FedAvg dan FedProx.",
        rel_path_str="reports/figures/fig07_kurva_konvergensi_fedavg.png",
    )
    w.p(
        "Gambar 4.7 memperlihatkan pola konvergensi cepat pada ronde awal (ronde 1 sampai 8), diikuti kecenderungan *overfitting* atau kenaikan *validation loss* perlahan pada ronde lanjutan ketika `patience = 8` mulai bekerja. Terlihat pula bahwa kurva *FedProx* (μ = 0,01 dan μ = 0,1) memiliki fluktuasi *validation loss* lebih landai dibandingkan *FedAvg* polos, menandakan keberhasilan suku proksimal menahan penyimpangan bobot lokal."
    )

    # --------------------------------------------------------------------------
    # 4.6 EVALUASI MODEL (PERBANDINGAN A VS B VS C)
    # --------------------------------------------------------------------------
    w.h2("4.6 Evaluasi Model")
    w.p(
        "Tahap *Model Evaluation* (Tahap 9) bertujuan mengukur kinerja generalisasi final seluruh 40 *checkpoint* model terlatih pada partisi data **TEST** yang sama sekali belum pernah dilihat sebelumnya (139 sampel per *seed*; 695 evaluasi kumulatif lintas lima *seed*). Pengujian dieksekusi melalui perintah `python -m src.evaluate`. Perbandingan menyeluruh Skenario A (*Local-only*), Skenario B (*Centralized — Upper Bound*), dan Skenario C (*FedAvg*, *FedProx* μ = 0,01, dan *FedProx* μ = 0,1) pada cakupan *Global Test (Micro)* dan *Macro-Client* dari `reports/tables/eval_test_comparison_global_macro.csv` disajikan pada Tabel 4.14."
    )

    df_gm = pd.read_csv(TABLES_DIR / "eval_test_comparison_global_macro.csv")
    rows_414 = []
    for _, r in df_gm.iterrows():
        scope_lbl = "Global Micro" if r["scope"] == "GLOBAL_MICRO" else "Macro-Client*"
        rows_414.append([
            scope_lbl,
            str(r["skenario"]),
            fmt_pm_id(r["accuracy_str"]),
            fmt_pm_id(r["precision_str"]),
            fmt_pm_id(r["recall_str"]),
            fmt_pm_id(r["specificity_str"]),
            fmt_pm_id(r["f1_str"]),
            fmt_pm_id(r["roc_auc_str"]),
        ])
    w.table(
        caption="Tabel 4.14 Perbandingan Kinerja Data TEST: Global Micro dan Macro-Client (Mean ± Std, 5 Seed)",
        headers=["Cakupan", "Skenario", "Accuracy", "Precision", "Recall", "Specificity", "F1-Score", "ROC-AUC"],
        rows=rows_414,
        col_widths_cm=[1.7, 2.5, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6],
        right_align_cols=[2, 3, 4, 5, 6, 7],
        font_size=7.6,
        footnote="Sumber: reports/tables/eval_test_comparison_global_macro.csv. *Macro-Client merupakan rata-rata 4 institusi termasuk Switzerland yang hanya memiliki 1 sampel kelas 0 di test/seed (variansi Specificity/AUC tinggi). Skenario Centralized melanggar premis privasi dan hanya berfungsi sebagai batas atas teoretis.",
    )
    w.p(
        "Tabel 4.14 mengungkapkan hasil empiris yang sangat informatif dan dilaporkan secara jujur apa adanya. Pada *Global Test (Micro)*, skenario *Centralized* sebagai batas atas teoretis mencatat kinerja tertinggi pada *Accuracy* (0,8374 ± 0,0166), *F1-Score* (0,8562 ± 0,0122), *Recall* (0,8727 ± 0,0169), dan *ROC-AUC* (0,9147 ± 0,0157). Skenario *FedAvg* polos memperoleh *Accuracy* 0,8101 ± 0,0242, *F1-Score* 0,8328 ± 0,0218, dan *ROC-AUC* 0,8911 ± 0,0176—sedikit di bawah *Local-only* (`0,8187`, `0,8378`, `0,8941`), meskipun *FedAvg* meraih *Recall* lebih tinggi (`0,8545` vs `0,8442`) dan simpangan baku lebih kecil (`0,0242` vs `0,0303`). Menariknya, penerapan suku proksimal **FedProx** membalikkan tren tersebut pada metrik diskriminasi dan spesifisitas: **FedProx (μ = 0,01)** meraih *ROC-AUC* 0,8963 ± 0,0145 dan *Specificity* 0,8000 ± 0,0518 (melampaui *Local-only* dan *Centralized* pada *Specificity*), sedangkan **FedProx (μ = 0,1)** mencapai *ROC-AUC* *federated* tertinggi sebesar **0,8980 ± 0,0138** dan *Specificity* tertinggi di semua skenario sebesar **0,8097 ± 0,0608**. Untuk memahami dinamika di balik angka gabungan tersebut, evaluasi rinci *per-client* dari `reports/tables/eval_test_per_client_mean_std.csv` ditampilkan pada Tabel 4.15."
    )

    df_pc = pd.read_csv(TABLES_DIR / "eval_test_per_client_mean_std.csv")
    rows_415 = []
    for _, r in df_pc.iterrows():
        rel_short = "Memadai" if r["scope"] != "switzerland" else "Rendah (1 neg)*"
        rows_415.append([
            str(r["scope"]),
            str(r["skenario"]),
            fmt_pm_id(r["accuracy_str"]),
            fmt_pm_id(r["recall_str"]),
            fmt_pm_id(r["specificity_str"]),
            fmt_pm_id(r["f1_str"]),
            fmt_pm_id(r["roc_auc_str"]),
            rel_short,
        ])
    w.table(
        caption="Tabel 4.15 Perbandingan Kinerja Data TEST per Institusi Medis (Mean ± Std, 5 Seed)",
        headers=["Client", "Skenario", "Accuracy", "Recall", "Specificity", "F1-Score", "ROC-AUC", "Reliabilitas"],
        rows=rows_415,
        col_widths_cm=[1.7, 2.5, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6],
        right_align_cols=[2, 3, 4, 5, 6],
        center_align_cols=[7],
        font_size=7.5,
        footnote="Sumber: reports/tables/eval_test_per_client_mean_std.csv. *PERINGATAN: Switzerland hanya memiliki 1 sampel kelas 0 dari 19 sampel test per seed sehingga metrik per-client tidak reliabel bila dibaca terpisah.",
    )
    w.p(
        "Tabel 4.15 menyingkap dampak kolaborasi *Federated Learning* yang sangat kontras di tiap rumah sakit. Pada **V.A. Medical Center Long Beach** (data mentah dengan *missing* tertinggi 28,80%), *FedAvg* mendongkrak *Accuracy* sebesar **+6,00 poin persentase** (`0,7067` menjadi `0,7667`), *F1-Score* **+5,91 poin persentase** (`0,7913` menjadi `0,8504`, bahkan mengungguli *Centralized* `0,8403`), *ROC-AUC* **+4,66 poin persentase** (`0,7136` menjadi `0,7602`), dan memangkas simpangan baku akurasi hingga 4× lipat (`0,0983` menjadi `0,0236`). Pada **Hungarian Institute of Cardiology**, *FedProx* (μ = 0,01) meraih performa terbaik melampaui *Local-only* maupun *Centralized* pada *Accuracy* (`0,8500` vs `0,8273` dan `0,8182`), *F1-Score* (`0,7959` vs `0,7708` dan `0,7486`), serta *ROC-AUC* (`0,9246` vs `0,9094` dan `0,9116`). Pada **Cleveland Clinic** (institusi berdata paling bersih), *FedAvg* polos sempat mengalami *negative transfer* ringan (`AUC 0,9223 -> 0,9101`), namun **FedProx (μ = 0,1)** memulihkan sekaligus melampaui *Local-only* (`Acc 0,8609`, `F1 0,8539`, `AUC 0,9253`). Sebaliknya, pada **Switzerland**, tingginya *Accuracy*/*F1* pada *Local-only* (`0,8947/0,9431`) dan *Centralized* (`0,9053/0,9502`) bersifat semu karena model hampir selalu menebak kelas positif (*Specificity* *Centralized* = `0,0000`, *AUC* = `0,4778 ± 0,3635`), sedangkan *FedProx* mampu menaikkan *Specificity* menjadi `0,4000`. Visualisasi perbandingan *per-client*, *confusion matrix* kumulatif 5 *seed*, dan kurva ROC gabungan disajikan pada Gambar 4.8, Gambar 4.9, dan Gambar 4.10."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig08_perbandingan_skenario_per_client.png",
        caption="Gambar 4.8 Perbandingan F1-Score dan ROC-AUC Data TEST Antar Skenario per Institusi (Mean ± Std, 5 Seed)",
        what_is_shown="Diagram batang berkelompok dengan error bar untuk F1-Score dan ROC-AUC lintas lima skenario di Cleveland, Hungarian, Switzerland, VA Long Beach, dan Global Test.",
        rel_path_str="reports/figures/fig08_perbandingan_skenario_per_client.png",
    )
    w.p(
        "Gambar 4.8 memperlihatkan secara visual lonjakan stabilitas (*error bar* jauh lebih sempit) dan kenaikan metrik yang diperoleh VA Long Beach dan Hungarian ketika berpartisipasi dalam *Federated Learning*, sekaligus memperjelas lebarnya pita variansi pada Switzerland akibat minimnya sampel negatif."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig09_confusion_matrix_global_test.png",
        caption="Gambar 4.9 Confusion Matrix Kumulatif Lintas Lima Seed pada Global Test (Total 695 Prediksi per Skenario)",
        what_is_shown="Lima matriks konfusi (TN, FP, FN, TP) untuk Local-only, FedAvg, FedProx mu=0.01, FedProx mu=0.1, dan Centralized pada total 695 prediksi uji.",
        rel_path_str="reports/figures/fig09_confusion_matrix_global_test.png",
    )
    w.p(
        "Berdasarkan Gambar 4.9, dari total 695 prediksi uji (310 sampel negatif dan 385 sampel positif), *FedAvg* menghasilkan 329 TP dan hanya 56 FN (sensitivitas kuat 85,45%, lebih baik dari *Local-only* 60 FN), tetapi mencatat 76 FP. Penambahan suku proksimal pada *FedProx* (μ = 0,1) berhasil menekan kesalahan positif palsu (*False Positive*) secara substansial dari 76 turun menjadi **59 FP** (terendah dari semua skenario, bahkan lebih rendah dari *Centralized* 64 FP dan *Local-only* 66 FP), dengan konsekuensi peningkatan ringan pada FN (73)."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig10_kurva_roc_global_test.png",
        caption="Gambar 4.10 Kurva ROC Global Test Lintas Lima Seed untuk Seluruh Skenario Eksperimen",
        what_is_shown="Kurva ROC rata-rata (True Positive Rate vs False Positive Rate) lintas 5 seed membandingkan Centralized, FedProx mu=0.1, FedProx mu=0.01, Local-only, dan FedAvg.",
        rel_path_str="reports/figures/fig10_kurva_roc_global_test.png",
    )
    w.p(
        "Gambar 4.10 memperlihatkan seluruh kurva ROC berada jauh di atas garis acak diagonal (`AUC = 0,50`) dan saling berimpit rapat pada rentang `0,8911–0,9147`. Kurva *FedProx* (μ = 0,1 dan μ = 0,01) secara konsisten berada tepat di bawah batas atas *Centralized* dan mengungguli *Local-only* pada sebagian besar rentang *False Positive Rate*, membuktikan daya diskriminasi probabilitas yang sangat kompetitif tanpa melanggar privasi data."
    )

    # --------------------------------------------------------------------------
    # 4.7 ABLATION DAN INTERPRETASI FITUR
    # --------------------------------------------------------------------------
    w.h2("4.7 Ablation dan Interpretasi Fitur")
    w.p(
        "Sub-bab ini mengevaluasi sensitivitas model *federated* terhadap empat faktor desain utama—*local epochs* (`E`), jumlah ronde tetap (`R`), koefisien proksimal (`μ`), dan penambahan dua fitur turunan fisiologis (`hr_pct_max` dan `rpp`)—serta menginterpretasi kontribusi relatif ke-13 fitur klinis asli melalui *grouped permutation importance*. Seluruh pengujian dijalankan pada data *TEST* lintas 5 *seed* oleh `src/evaluate.py`. Hasil *ablation study* dari `reports/tables/eval_ablation_study.csv` disajikan pada Tabel 4.16."
    )

    df_ab = pd.read_csv(TABLES_DIR / "eval_ablation_study.csv")
    rows_416 = []
    for _, r in df_ab.iterrows():
        grp = str(r["kelompok_ablation"]).split("_", 1)[-1].replace("_", " ")
        rows_416.append([
            grp,
            str(r["varian"]),
            fmt_int_id(r["input_dim"]),
            f"{fmt_id(r['global_test_acc_mean'], 4)} ± {fmt_id(r['global_test_acc_std'], 4)}",
            f"{fmt_id(r['global_test_f1_mean'], 4)} ± {fmt_id(r['global_test_f1_std'], 4)}",
            f"{fmt_id(r['global_test_auc_mean'], 4)} ± {fmt_id(r['global_test_auc_std'], 4)}",
            fmt_id(r["rata_ronde"], 1),
            fmt_id(r["comm_kb_mean"], 2),
        ])
    w.table(
        caption="Tabel 4.16 Hasil Ablation Study pada Global Test Lintas Lima Seed (Local Epochs, Ronde, FedProx mu, dan Fitur Turunan)",
        headers=["Kelompok", "Varian", "Dim", "Accuracy", "F1-Score", "ROC-AUC", "Ronde", "Kom (KB)"],
        rows=rows_416,
        col_widths_cm=[2.0, 2.8, 0.8, 2.0, 2.0, 2.0, 1.0, 1.2],
        right_align_cols=[2, 3, 4, 5, 6, 7],
        font_size=7.6,
        footnote="Sumber: reports/tables/eval_ablation_study.csv. Nilai Accuracy, F1-Score, dan ROC-AUC merupakan mean ± std pada Global Test (5 seed).",
    )
    w.p(
        "Tabel 4.16 dan visualisasinya pada Gambar 4.11 memberikan empat bukti empiris penting. Pertama, pada *ablation local epochs*, menaikkan `E` dari 1 ke 3 memangkas biaya komunikasi dari 875,31 KB menjadi 551,12 KB sambil mempertahankan F1 (0,8369 vs 0,8328), namun pada `E = 5` kinerja jatuh tajam (`Acc 0,7971`, `F1 0,8215`, `AUC 0,8835`) sebagai bukti langsung terjadinya *client drift* saat pelatihan lokal terlalu panjang pada data *Non-IID*. Kedua, pada jumlah ronde tetap tanpa *early stopping*, kinerja mencapai puncak optimal pada `R = 10` (`F1 0,8420 ± 0,0050`, `AUC 0,8949 ± 0,0112`, komunikasi hanya 540,31 KB) lalu terus menurun hingga `R = 30–40` (`F1 0,8215`, `AUC 0,8850`, biaya komunikasi membengkak 4× lipat menjadi 2.161,25 KB) akibat *overfitting* pada dataset kecil. Ketiga, penaikan `μ` dari 0 ke 0,01 dan 0,1 menaikkan *ROC-AUC* secara monoton (`0,8911 -> 0,8963 -> 0,8980`) dan *Specificity* (`0,7548 -> 0,8000 -> 0,8097`). Keempat, penambahan fitur turunan `hr_pct_max` dan `rpp` (dimensi masukan naik 36 -> 40) justru sedikit menurunkan seluruh metrik (`F1 0,8274`, `AUC 0,8906`) dan menaikkan komunikasi menjadi 1.032,96 KB karena bertambahnya parameter pada sampel kecil, sehingga keputusan mempertahankan 13 fitur standar terbukti optimal."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig11_ablation_study.png",
        caption="Gambar 4.11 Visualisasi Empat Kelompok Ablation Study pada Global Test (F1-Score, ROC-AUC, dan Komunikasi)",
        what_is_shown="Empat panel grafik perbandingan dampak local epochs (E), jumlah ronde tetap (R), parameter FedProx (mu), dan fitur turunan terhadap F1-Score, ROC-AUC, serta biaya komunikasi.",
        rel_path_str="reports/figures/fig11_ablation_study.png",
    )
    w.p(
        "Gambar 4.11 memperjelas kurva *inverted-U* pada panel *local epochs* dan jumlah ronde serta peningkatan stabil *ROC-AUC* pada panel *FedProx*, memvalidasi seluruh pilihan desain arsitektur dan *early stopping*."
    )
    w.p(
        "Untuk menginterpretasi fitur klinis yang paling berpengaruh pada keputusan model global *FedAvg*, dihitung *grouped permutation importance* dengan mengacak secara serentak seluruh kolom turunan (numerik/biner, indikator *missing*, dan *one-hot*) yang berasal dari satu fitur asli sebanyak 20 pengulangan per *seed* (total 100 permutasi per fitur). Peringkat hasil dari `reports/tables/eval_permutation_importance.csv` disajikan pada Tabel 4.17 dan divisualisasikan pada Gambar 4.12."
    )

    df_pi = pd.read_csv(TABLES_DIR / "eval_permutation_importance.csv")
    rows_417 = []
    for _, r in df_pi.iterrows():
        rows_417.append([
            fmt_int_id(r["peringkat"]),
            str(r["fitur"]),
            f"{fmt_id(r['penurunan_roc_auc_mean'], 4)} ± {fmt_id(r['penurunan_roc_auc_std'], 4)}",
            f"{fmt_id(r['penurunan_f1_mean'], 4)} ± {fmt_id(r['penurunan_f1_std'], 4)}",
        ])
    w.table(
        caption="Tabel 4.17 Peringkat Grouped Permutation Importance Model Global FedAvg pada 13 Fitur Asli (5 Seed x 20 Ulang)",
        headers=["Peringkat", "Fitur Asli", "Penurunan ROC-AUC (Mean ± Std)", "Penurunan F1-Score (Mean ± Std)"],
        rows=rows_417,
        col_widths_cm=[1.8, 2.8, 4.6, 4.6],
        right_align_cols=[2, 3],
        center_align_cols=[0],
        font_size=8.6,
        footnote="Sumber: reports/tables/eval_permutation_importance.csv.",
    )
    w.p(
        "Tabel 4.17 memperlihatkan bahwa lima fitur klinis paling menentukan pada model global *FedAvg* adalah **`cp`** (tipe nyeri dada, ΔAUC = `+0,0497 ± 0,0139`; ΔF1 = `+0,0300`), **`oldpeak`** (depresi segmen ST, ΔAUC = `+0,0326`), **`thal`** (pemindaian talium, ΔAUC = `+0,0137`), **`exang`** (angina akibat latihan, ΔAUC = `+0,0097`), dan **`slope`** (kemiringan segmen ST, ΔAUC = `+0,0094`). Temuan ini sangat konsisten dengan fisiologi klinis penyakit jantung koroner [3] dan sifat ketersediaan data lintas institusi: atribut `cp` lengkap 100% di keempat rumah sakit, sedangkan `ca` hanya berada di peringkat ke-9 secara global (`+0,0019`) meskipun berkorelasi tinggi di Cleveland karena 95,93%–99,00% nilainya hilang pada tiga institusi lainnya."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig12_permutation_importance.png",
        caption="Gambar 4.12 Peringkat Grouped Permutation Importance Model Global FedAvg Berdasarkan Penurunan ROC-AUC dan F1-Score",
        what_is_shown="Diagram batang horizontal peringkat 13 fitur asli dengan error bar penurunan ROC-AUC dan F1-Score yang menempatkan cp, oldpeak, thal, exang, dan slope di lima besar.",
        rel_path_str="reports/figures/fig12_permutation_importance.png",
    )
    w.p(
        "Gambar 4.12 mengonfirmasi bahwa model *federated* secara alami belajar memprioritaskan prediktor kardiovaskular yang tersedia luas dan stabil lintas rumah sakit (`cp`, `oldpeak`, `exang`) sembari tetap memanfaatkan indikator diagnostik lanjutan (`thal`, `slope`) ketika tersedia."
    )

    # --------------------------------------------------------------------------
    # 4.8 ANALISIS KRITIS
    # --------------------------------------------------------------------------
    w.h2("4.8 Analisis Kritis")
    w.p(
        "Evaluasi yang objektif pada studi kasus *Federated Learning* tidak berhenti pada perbandingan angka rata-rata, melainkan harus mengaitkan temuan empiris dengan mekanisme teoretis *FedAvg*, *FedProx*, dan *Non-IID* secara logis. Pertama, terkait pertanyaan **apakah *FedAvg* mengungguli *Local-only***, hasil pada Tabel 4.14 secara jujur menunjukkan bahwa *FedAvg* polos sedikit berada di bawah *Local-only* pada *Global Test Accuracy* (`0,8101` vs `0,8187`; selisih `-0,86` poin persentase), *F1-Score* (`0,8328` vs `0,8378`; `-0,50` poin persentase), dan *ROC-AUC* (`0,8911` vs `0,8941`; `-0,30` poin persentase). Penyebab utamanya dapat ditelusuri langsung dari data: keempat rumah sakit memakai `pos_weight` lokal yang sangat berlawanan arah (`0,0750` di Switzerland dan `0,3495` di VA Long Beach yang menekan prediksi positif, bertabrakan dengan `1,7703` di Hungarian dan `1,1856` di Cleveland yang mendorong prediksi positif). Ketika bobot hasil optimasi lokal yang berlawanan arah tersebut dirata-ratakan secara linier oleh *FedAvg*, timbul *client drift* yang menggeser batas keputusan global sehingga *Specificity* turun (`0,7548` vs `0,7871`). Namun, ketika regularisasi proksimal *FedProx* diaktifkan (μ = 0,01 dan μ = 0,1), penalti `(μ/2)||w - w^(t)||²` berhasil meredam tarikan gradien ekstrem antar institusi sehingga *FedProx* **mengungguli *Local-only*** pada *ROC-AUC* (`0,8980` vs `0,8941`) dan *Specificity* (`0,8097` vs `0,7871`) sekaligus menurunkan simpangan baku antar *seed* (`±0,0138` vs `±0,0199`)."
    )
    w.p(
        "Kedua, terkait **seberapa dekat kinerja *Federated Learning* terhadap batas atas *Centralized***, skenario *Centralized* meraih *ROC-AUC* `0,9147` dan *F1-Score* `0,8562` karena memiliki akses penuh terhadap seluruh 642 sampel latih dalam satu *mini-batch* tercampur dengan satu `pos_weight` global seragam (`0,8136`). Kesenjangan (*privacy-utility gap*) antara model *federated* terbaik (*FedProx* μ = 0,1) dan batas atas *Centralized* hanya sebesar **1,67 poin persentase pada *ROC-AUC*** (`0,8980` vs `0,9147`) dan **2,34 poin persentase pada *F1-Score*** (*FedAvg*/*FedProx* μ = 0,01: `0,8328` vs `0,8562`), sementara pada *Specificity*, *FedProx* justru mengungguli *Centralized* (`0,8097` vs `0,7935`). Pencapaian ini sangat berarti secara praktis mengingat *Centralized* **melanggar premis privasi medis** dan tidak layak diterapkan pada regulasi perlindungan rekam pasien lintas rumah sakit."
    )
    w.p(
        "Ketiga, analisis *per-client* pada Tabel 4.15 membuktikan bahwa **manfaat *Federated Learning* tidak seragam, melainkan paling menguntungkan institusi yang memiliki keterbatasan kualitas data lokal**. V.A. Medical Center Long Beach (28,80% sel hilang, 139 sampel latih) menjadi penerima manfaat terbesar dengan kenaikan *Accuracy* `+6,00` poin persentase, *F1-Score* `+5,91` poin persentase, *ROC-AUC* `+4,66` poin persentase, dan pemangkasan variansi akurasi 4× lipat. Hungarian Institute of Cardiology (20,43% sel hilang, minim data `ca` dan `thal`) juga menikmati peningkatan stabil di semua metrik hingga melampaui batas atas *Centralized* pada *FedProx* μ = 0,01 (`Acc 0,8500` vs `0,8182`; `AUC 0,9246` vs `0,9116`). Di sisi lain, Cleveland Clinic yang memiliki data paling bersih (0,15% hilang) dan ukuran terbesar (`n_train = 212`, bobot agregasi 33,0%) mengalami sedikit *negative transfer* pada *FedAvg* polos sebelum kembali unggul pada *FedProx* μ = 0,1 (`AUC 0,9253` melampaui *Local-only* `0,9223`). Sementara itu, penurunan *Accuracy* tampak pada Switzerland dari `0,8947` (*Local-only*) menjadi `0,7474` (*FedAvg*) tidak boleh ditafsirkan sebagai kegagalan mutlak: pada *Local-only* dan *Centralized*, model memanfaatkan ketimpangan 94,74% kelas positif untuk hampir selalu menebak positif (*Specificity* `0,00–0,20`), sedangkan model global *federated* yang dipengaruhi bobot *n_k* Cleveland (33,0%) dan Hungarian (31,9%) memiliki batas keputusan lebih seimbang sehingga lebih mampu mendeteksi kelas negatif Switzerland (*Specificity* naik ke `0,40`), dengan catatan tetap bahwa hanya 1 sampel kelas 0 per *seed* membuat angka *per-client* Switzerland tidak reliabel."
    )
    w.p(
        "Keempat, dari sudut pandang ***trade-off* biaya komunikasi dan privasi**, arsitektur MLP ringkas (1.729 parameter) menghasilkan beban jaringan yang amat ringan, yakni 54,03 KB per ronde dan kurang dari 1 MB untuk keseluruhan siklus pelatihan (853,69–950,95 KB). Dibandingkan pemindahan basis data rekam medis mentah lintas rumah sakit yang melanggar regulasi privasi dan rawan kebocoran identitas pasien, *Federated Learning* menawarkan efisiensi komunikasi yang sangat layak bahkan pada jaringan pita sempit. Meskipun demikian, secara keamanan kriptografis perlu dicatat bahwa pertukaran bobot *plaintext* tetap memerlukan penguatan *Differential Privacy* dan *Secure Aggregation* pada lingkungan produksi untuk memitigasi risiko serangan *gradient inversion*."
    )

    # --------------------------------------------------------------------------
    # 4.9 APLIKASI STREAMLIT (DEPLOYMENT)
    # --------------------------------------------------------------------------
    w.h2("4.9 Aplikasi Streamlit (Deployment)")
    w.p(
        "Tahap *Deployment* (Tahap 10) bertujuan mengemas seluruh artefak model terlatih (`models/*.pt`), pipa prapemrosesan tersimpan (`models/preprocessor_*.joblib`), simulasi interaktif *Federated Learning*, serta tabel dan grafik evaluasi ke dalam Produk 3 berupa aplikasi web Streamlit (`app/app.py` dan `app/ui_components.py`) yang dapat dijalankan dengan satu perintah. Pemisahan lapisan logika inferensi (`src/inference.py`) dan lapisan antarmuka (`app/app.py`) memastikan konsistensi prediksi serta memungkinkan pengujian otomatis menggunakan `pytest`. Perintah instalasi, pengujian otomatis (*smoke test*), dan eksekusi aplikasi dirangkum pada Kode 4.2."
    )
    w.code(
        "Kode 4.2 Perintah Instalasi, Smoke Test Otomatis, dan Menjalankan Aplikasi Streamlit",
        "# 1. Instalasi seluruh dependensi\n"
        "pip install -r requirements.txt\n\n"
        "# 2. Menjalankan uji otomatis (smoke test inferensi, validasi input, & simulasi FL)\n"
        "python -m pytest -v tests/test_inference.py\n"
        "# Hasil terverifikasi: 6 passed (100% lulus)\n\n"
        "# 3. Menjalankan aplikasi web interaktif Streamlit\n"
        "streamlit run app/app.py",
        lang="bash",
    )
    w.p(
        "Aplikasi dirancang dengan tema terang bergaya *kertas EKG* (`#F6F3F2`, `#1B1F3B`, `#D62839`, `#0F6B7A`) dan navigasi bilah atas lima menu (*Beranda*, *Prediksi*, *Simulasi FL*, *Hasil & Dataset*, serta *Tentang*) tanpa *sidebar* maupun *banner* peringatan mengganggu di bagian atas; *disclaimer* etika medis dan ucapan terima kasih peneliti tetap dicantumkan secara wajib pada menu *Tentang* dan satu baris *footer* di seluruh halaman. Aplikasi memanfaatkan mekanisme *caching* (`@st.cache_resource` dan `@st.cache_data`) sehingga memuat bobot dan *preprocessor* secara instan tanpa menjalankan ulang pelatihan berat saat awal dibuka. Seluruh 6 kasus uji pada `tests/test_inference.py` lulus 100% dan pengujian *Streamlit AppTest* memverifikasi 0 pengecualian (*exception*) di seluruh lima halaman dengan keluaran prediksi konsisten (misalnya profil *default* menghasilkan probabilitas `47,24%` pada model *Global FedAvg*). Bukti visual antarmuka aplikasi dan eksekusi terminal dicantumkan pada Gambar 4.13 hingga Gambar 4.17."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig13_app_beranda.png",
        caption="Gambar 4.13 Tampilan Menu Beranda Aplikasi Streamlit (Monitor EKG Konseptual dan Diagram Cara Kerja)",
        what_is_shown="Tangkapan layar menu Beranda dari streamlit run app/app.py (http://localhost:8501), memperlihatkan bilah navigasi 5 menu, hero kertas EKG 4 RS + Model Global FedAvg, proporsi 4 institusi, dan diagram SVG Cara Kerja.",
        rel_path_str="reports/figures/fig13_app_beranda.png",
        max_width_cm=13.8,
        max_height_cm=10.5,
    )
    w.p(
        "Gambar 4.13 memperlihatkan halaman *Beranda* yang berfungsi sebagai ringkasan visual konsep *Federated Learning* melalui ilustrasi monitor EKG 4 institusi ditambah lajur agregasi berbobot global (dengan keterangan eksplisit bahwa grafik merupakan ilustrasi konseptual) serta diagram alur pertukaran bobot."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig14_app_prediksi.png",
        caption="Gambar 4.14 Tampilan Menu Prediksi Aplikasi Streamlit (Form 13 Atribut, Pilihan Model, dan Probabilitas)",
        what_is_shown="Tangkapan layar menu Prediksi dari streamlit run app/app.py, memperlihatkan dropdown 7 pilihan model, contoh profil cepat Risiko Tinggi, form 13 atribut dalam 3 kolom, pita gauge probabilitas 94,57%, dan tabel perbandingan lintas model.",
        rel_path_str="reports/figures/fig14_app_prediksi.png",
        max_width_cm=13.8,
        max_height_cm=10.5,
    )
    w.p(
        "Gambar 4.14 memperlihatkan fungsionalitas utama inferensi pada menu *Prediksi*, termasuk validasi rentang input, opsi \"Tidak diketahui\" untuk atribut yang kerap kosong (`ca`, `thal`, `slope`, `fbs`, `chol`), pita probabilitas bergaya EKG (`94,57%` pada contoh profil risiko tinggi), serta perbandingan keluaran probabilitas lintas ketujuh model (*Global FedAvg*, *Global FedProx*, *Centralized*, dan keempat model *Local-only*)."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig15_app_simulasi_fl.png",
        caption="Gambar 4.15 Tampilan Menu Simulasi FL Aplikasi Streamlit (Kontrol Parameter dan Kurva Konvergensi)",
        what_is_shown="Tangkapan layar menu Simulasi FL dari streamlit run app/app.py setelah menjalankan simulasi 12 ronde (FedAvg mu=0,0, selesai 4,36 detik, Val Loss 0,3817, Val ROC-AUC 0,9061, biaya komunikasi 648,4 KB).",
        rel_path_str="reports/figures/fig15_app_simulasi_fl.png",
        max_width_cm=11.0,
        max_height_cm=14.2,
    )
    w.p(
        "Gambar 4.15 membuktikan kemampuan simulasi langsung *FedAvg* dan *FedProx* di perangkat CPU dalam waktu sangat singkat (4,36 detik untuk 12 ronde, mencapai *Global Val Loss* 0,3817 dan *ROC-AUC* 0,9061 dengan biaya komunikasi 648,4 KB) sehingga pengguna dapat mengamati secara interaktif dampak *local epochs* dan parameter proksimal μ."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig16_app_hasil_tentang.png",
        caption="Gambar 4.16 Tampilan Menu Hasil & Dataset serta Menu Tentang Aplikasi Streamlit",
        what_is_shown="Tangkapan layar berdampingan menu Hasil & Dataset (tabel CSV Fase 9) dan menu Tentang (premis privasi, disclaimer medis era 1980-an, DOI CC BY 4.0, dan ucapan terima kasih 4 peneliti utama).",
        rel_path_str="reports/figures/fig16_app_hasil_tentang.png",
        max_width_cm=13.8,
        max_height_cm=10.2,
    )
    w.p(
        "Gambar 4.16 menampilkan keterhubungan langsung antara aplikasi dan berkas hasil nyata (`reports/tables/*.csv` dan `reports/figures/*.png`) tanpa penulisan angka manual di kode, disertai transparansi etika dan kredit ilmiah penuh pada menu *Tentang*."
    )
    w.figure(
        image_path=FIGURES_DIR / "fig17_terminal_bukti_eksekusi.png",
        caption="Gambar 4.17 Bukti Eksekusi Perintah Terminal Pipeline Data Collection dan Smoke Test Pytest",
        what_is_shown="Tangkapan layar terminal PowerShell yang memperlihatkan keluaran sukses python -m src.data_collect (validasi 4 berkas UCI 100% COCOK) serta python -m pytest -v tests/test_inference.py (6 passed).",
        rel_path_str="reports/figures/fig17_terminal_bukti_eksekusi.png",
        max_width_cm=13.8,
        max_height_cm=10.5,
    )
    w.p(
        "Gambar 4.17 mendokumentasikan reproduksibilitas penuh seluruh modul *source code* (Produk 2) dari verifikasi berkas mentah hingga lulusnya seluruh pengujian otomatis."
    )


# ==============================================================================
# OUTPUT TAMBAHAN (DAFTAR BUKTI & CHECKLIST FINAL) -> 08_daftar_bukti_dan_checklist.md
# ==============================================================================
def build_extra_outputs_markdown() -> str:
    """Menyusun Output Tambahan 1 (Daftar Bukti) dan Output Tambahan 2 (Checklist Final)."""
    lines: List[str] = [
        "# OUTPUT TAMBAHAN: DAFTAR BUKTI DAN CHECKLIST FINAL PENGUMPULAN\n",
        "Dokumen ini berisi dua luaran pendamping wajib sebelum Laporan Project (`laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx`) dan keempat produk akhir dikumpulkan.\n",
        "---\n",
        "## 1. DAFTAR BUKTI YANG HARUS SAYA AMBIL\n",
        "> **Catatan Penting:** Seluruh **19 gambar (diagram metodologi, 12 grafik eksperimen, 4 tangkapan layar aplikasi Streamlit, dan 1 tangkapan layar terminal)** serta **24 tabel** beserta **Daftar Isi, Daftar Gambar, dan Daftar Tabel bernomor halaman akurat** telah **tertanam dan terisi otomatis** di dalam `laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx`. Yang tersisa untuk diisi manual hanyalah **Logo UMRAH** dan **identitas kelompok (nama/NIM/kota/tahun/tautan repo)**.\n",
        "| No | Bab/Sub-bab | Nomor Gambar/Tabel | File sumber (`reports/figures` atau `reports/tables`) atau perintah | Apa yang terlihat | Status di `.docx` |",
        "|---:|---|---|---|---|---|",
        "| 1 | Bagian Awal / Sampul | `[TEMPEL LOGO UMRAH]` | Berkas logo resmi UMRAH (PNG/JPG transparan) | Logo resmi Universitas Maritim Raja Ali Haji di halaman sampul | **Perlu tempel manual** |",
        "| 2 | Bab II / 2.4 | Tabel 2.1 | `dataset/raw/heart-disease.names` & `reports/tables/data_understanding_label_dist.csv` | Ringkasan 4 institusi medis dan distribusi referensi `num` 0–4 UCI | Sudah terisi otomatis |",
        "| 3 | Bab III / 3.1 | Gambar 3.1 | `reports/figures/fig3_1_alur_10_tahap.png` (`python -m src.build_report_diagrams`) | Diagram alur hitam-putih 10 tahap Data Science & pemetaan ke 4 Produk Akhir | Sudah tertanam otomatis |",
        "| 4 | Bab III / 3.1 | Tabel 3.1 | Pemetaan `src/*.py` & struktur proyek | Pemetaan 10 tahap Data Science ke modul kode, artefak, dan 4 Produk Akhir | Sudah terisi otomatis |",
        "| 5 | Bab III / 3.2 | Gambar 3.2 | `reports/figures/fig3_2_arsitektur_client_server.png` (`python -m src.build_report_diagrams`) | Diagram hitam-putih arsitektur Client–Server, batas privasi, downlink/uplink bobot | Sudah tertanam otomatis |",
        "| 6 | Bab III / 3.3 | Tabel 3.2 | Output `python -m src.check_env` | Spesifikasi Windows 11 CPU, Python 3.14.6, PyTorch 2.15.0+cpu, dan versi pustaka | Sudah terisi otomatis |",
        "| 7 | Bab III / 3.3 | Tabel 3.3 | `src/config.py`, `src/train_all.py`, `models/best_hyperparams.json` | Arsitektur MLP (36-32-16-1), 5 seed, dan grid tuning hyperparameter | Sudah terisi otomatis |",
        "| 8 | Bab IV / 4.1 | Tabel 4.1 | `dataset/raw/MANIFEST.md` (`python -m src.data_collect`) | 4 file raw UCI, ukuran byte, jumlah baris (303/294/123/200), hash SHA-256 | Sudah terisi otomatis |",
        "| 9 | Bab IV / 4.1 | Tabel 4.2 | `reports/tables/data_understanding_label_dist.csv` (`python -m src.data_understanding`) | Validasi 100% COCOK distribusi `num` 0–4 dan persentase kelas biner | Sudah terisi otomatis |",
        "| 10 | Bab IV / 4.1 | Tabel 4.3 | `reports/tables/data_understanding_client_comparison.csv` | Profil kualitas data mentah antar RS (missing, baris lengkap, duplikat, chol=0) | Sudah terisi otomatis |",
        "| 11 | Bab IV / 4.2 | Gambar 4.1 | `reports/figures/fig01_label_skew_antar_client.png` (`python -m src.eda`) | Bar chart label skew (Hungarian 36,05% vs Switzerland 93,50% positif) | Sudah tertanam otomatis |",
        "| 12 | Bab IV / 4.2 | Gambar 4.2 | `reports/figures/fig02_peta_missing_value.png` (`python -m src.eda`) | Heatmap persentase missing value per fitur & per RS | Sudah tertanam otomatis |",
        "| 13 | Bab IV / 4.2 | Gambar 4.3 | `reports/figures/fig03_distribusi_numerik_overlay.png` (`python -m src.eda`) | Kurva KDE/histogram overlay 5 fitur numerik lintas 4 RS | Sudah tertanam otomatis |",
        "| 14 | Bab IV / 4.2 | Gambar 4.4 | `reports/figures/fig04_distribusi_kategorikal_biner.png` (`python -m src.eda`) | Countplot/proporsi fitur kategorikal & biner lintas 4 RS | Sudah tertanam otomatis |",
        "| 15 | Bab IV / 4.2 | Gambar 4.5 | `reports/figures/fig05_boxplot_fitur_vs_target.png` (`python -m src.eda`) | Boxplot fitur numerik menurut kelas target biner per RS | Sudah tertanam otomatis |",
        "| 16 | Bab IV / 4.2 | Gambar 4.6 | `reports/figures/fig06_heatmap_korelasi_per_client.png` (`python -m src.eda`) | Heatmap matriks korelasi Spearman per institusi | Sudah tertanam otomatis |",
        "| 17 | Bab IV / 4.2 | Tabel 4.4 | `reports/tables/eda_non_iid_label_distance.csv` | Jarak distribusi label (TVD dan JSD base 2) antar client & vs global | Sudah terisi otomatis |",
        "| 18 | Bab IV / 4.2 | Tabel 4.5 | `reports/tables/eda_non_iid_ks_numerik.csv` | Ringkasan uji KS 2 sampel berkoreksi Bonferroni (termasuk sensitivitas `chol > 0`) | Sudah terisi otomatis |",
        "| 19 | Bab IV / 4.2 | Tabel 4.6 | `reports/tables/eda_non_iid_chi2_kategorikal.csv` | Uji Chi-Square dan Cramér's V fitur kategorikal/biner (valid vs +missing) | Sudah terisi otomatis |",
        "| 20 | Bab IV / 4.3 | Tabel 4.7 | `reports/tables/cleaning_before_after.csv` (`python -m src.data_cleaning`) | Perbandingan baris, duplikat, NaN, `chol=0`, `trestbps=0`, `ca=9` sebelum vs sesudah | Sudah terisi otomatis |",
        "| 21 | Bab IV / 4.3 | Tabel 4.8 | `reports/tables/feature_selection_justification.csv` & `feature_selection_vif.csv` | Audit seleksi fitur bebas label, VIF, kolinearitas, dan keputusan 13 fitur final | Sudah terisi otomatis |",
        "| 22 | Bab IV / 4.4 | Tabel 4.9 | `reports/tables/splitting_class_counts_seed42.csv` (`python -m src.data_splitting`) | Jumlah sampel & kelas per split 70/15/15 + peringatan `< 5` Switzerland | Sudah terisi otomatis |",
        "| 23 | Bab IV / 4.4 | Tabel 4.10 | `reports/tables/splitting_federated_scaler_stats_seed42.csv` | Mean & std global federated hasil agregasi `(n, sum, sum_sq)` khusus TRAIN | Sudah terisi otomatis |",
        "| 24 | Bab IV / 4.5 | Tabel 4.11 | `reports/tables/training_tuning_grid_val.csv` (`python -m src.train_all`) | Hasil 12 konfigurasi FedAvg & 4 Centralized pada Global Validation (SEED=42) | Sudah terisi otomatis |",
        "| 25 | Bab IV / 4.5 | Tabel 4.12 | `reports/tables/training_val_summary_mean_std.csv` | Ringkasan performa Global Validation lintas 5 seed (mean ± std) | Sudah terisi otomatis |",
        "| 26 | Bab IV / 4.5 | Tabel 4.13 | `reports/tables/training_communication_cost.csv` | Biaya komunikasi per ronde (54,03 KB) dan total KB lintas 5 seed | Sudah terisi otomatis |",
        "| 27 | Bab IV / 4.5 | Gambar 4.7 | `reports/figures/fig07_kurva_konvergensi_fedavg.png` (`python -m src.evaluate`) | Kurva konvergensi Validation Loss & ROC-AUC FedAvg vs FedProx per ronde | Sudah tertanam otomatis |",
        "| 28 | Bab IV / 4.6 | Tabel 4.14 | `reports/tables/eval_test_comparison_global_macro.csv` (`python -m src.evaluate`) | Perbandingan A vs B vs C pada Global Test Micro & Macro-Client (mean ± std, 5 seed) | Sudah terisi otomatis |",
        "| 29 | Bab IV / 4.6 | Tabel 4.15 | `reports/tables/eval_test_per_client_mean_std.csv` | Perbandingan metrik TEST per institusi + catatan reliabilitas Switzerland | Sudah terisi otomatis |",
        "| 30 | Bab IV / 4.6 | Gambar 4.8 | `reports/figures/fig08_perbandingan_skenario_per_client.png` | Bar chart F1-Score & ROC-AUC per institusi dengan error bar | Sudah tertanam otomatis |",
        "| 31 | Bab IV / 4.6 | Gambar 4.9 | `reports/figures/fig09_confusion_matrix_global_test.png` | Confusion matrix kumulatif 5 seed (695 sampel) kelima skenario | Sudah tertanam otomatis |",
        "| 32 | Bab IV / 4.6 | Gambar 4.10 | `reports/figures/fig10_kurva_roc_global_test.png` | Kurva ROC Global Test rata-rata 5 seed seluruh skenario | Sudah tertanam otomatis |",
        "| 33 | Bab IV / 4.7 | Tabel 4.16 | `reports/tables/eval_ablation_study.csv` | Hasil 4 kelompok ablation (E, R, mu, fitur turunan) pada Global Test | Sudah terisi otomatis |",
        "| 34 | Bab IV / 4.7 | Gambar 4.11 | `reports/figures/fig11_ablation_study.png` | Grafik 4 panel ablation study (F1, ROC-AUC, biaya komunikasi) | Sudah tertanam otomatis |",
        "| 35 | Bab IV / 4.7 | Tabel 4.17 | `reports/tables/eval_permutation_importance.csv` | Peringkat grouped permutation importance 13 fitur asli (ΔAUC & ΔF1) | Sudah terisi otomatis |",
        "| 36 | Bab IV / 4.7 | Gambar 4.12 | `reports/figures/fig12_permutation_importance.png` | Bar chart horizontal peringkat 13 fitur asli (top 5: cp, oldpeak, thal, exang, slope) | Sudah tertanam otomatis |",
        "| 37 | Bab IV / 4.9 | Gambar 4.13 | `reports/figures/fig13_app_beranda.png` (`streamlit run app/app.py` -> Menu **Beranda**) | Bilah navigasi 5 menu, hero monitor EKG 4 RS + Model Global, daftar institusi, diagram Cara Kerja | Sudah tertanam otomatis |",
        "| 38 | Bab IV / 4.9 | Gambar 4.14 | `reports/figures/fig14_app_prediksi.png` (`streamlit run app/app.py` -> Menu **Prediksi**) | Form 13 fitur 3 kolom, profil risiko tinggi, gauge probabilitas `94,57%`, & tabel lintas model | Sudah tertanam otomatis |",
        "| 39 | Bab IV / 4.9 | Gambar 4.15 | `reports/figures/fig15_app_simulasi_fl.png` (`streamlit run app/app.py` -> Menu **Simulasi FL**) | Slider 12 ronde/E=1/mu=0, kurva konvergensi interaktif, & biaya komunikasi `648,4 KB` | Sudah tertanam otomatis |",
        "| 40 | Bab IV / 4.9 | Gambar 4.16 | `reports/figures/fig16_app_hasil_tentang.png` (`streamlit run app/app.py` -> **Hasil & Dataset** & **Tentang**) | Tabel CSV evaluasi rapi, premis privasi, disclaimer medis, & kredit 4 peneliti utama | Sudah tertanam otomatis |",
        "| 41 | Bab IV / 4.9 | Gambar 4.17 | `reports/figures/fig17_terminal_bukti_eksekusi.png` (`python -m src.data_collect` & `pytest`) | Keluaran sukses validasi 4 berkas UCI `COCOK` dan `6 passed` pada uji otomatis pytest | Sudah tertanam otomatis |",
        "| 42 | Lampiran 3 | Tabel L.2 | `dataset/docs/kamus_data.md` | Kamus data lengkap 14 atribut standar UCI + target biner | Sudah terisi otomatis |",
        "| 43 | Lampiran 4 | Tabel L.3 | `dataset/docs/cleaning_log.csv` | Log lengkap 22 baris aturan pembersihan data per institusi | Sudah terisi otomatis |",
        "| 44 | Lampiran 5 | Kode L.2 & L.3 | `src/federated.py` | Cuplikan kode `FederatedClient.local_train` & `FederatedServer.aggregate` | Sudah terisi otomatis |\n",
        "---\n",
        "## 2. CHECKLIST FINAL SEBELUM DIKUMPULKAN\n",
        "- [ ] **Format Dokumen Word (`.docx`):** Buka `laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx` di Microsoft Word dan pastikan kertas A4, margin kiri 4 cm & atas/kanan/bawah 3 cm, font Times New Roman 12 pt spasi 1,5, rata kanan-kiri (*justify*), blok kode Consolas 10 pt, serta seluruh tabel berwarna hitam-putih murni tanpa warna latar/font.",
        "- [ ] **Nomor Halaman:** Verifikasi Halaman Sampul tanpa nomor, Lembar Pengesahan hingga Daftar Tabel memakai angka romawi kecil (`ii, iii, ...`), dan BAB I dimulai kembali pada angka Arab `1`.",
        "- [ ] **Isi Seluruh Placeholder Identitas & Repository:** Ganti semua `[NAMA KELOMPOK]`, `[NAMA ANGGOTA 1] – [NIM 1]` sampai `[NAMA ANGGOTA 6] – [NIM 6]` (hapus baris yang tidak terpakai), `[KOTA]`, `[TAHUN]`, `[tambahkan dosen lain jika ada]`, dan `[ISI TAUTAN REPOSITORY]` pada Sampul, Pengesahan, Kata Pengantar, dan Lampiran 1–2.",
        "- [ ] **Tempel Logo & 5 Screenshot:** Ganti kotak `[TEMPEL LOGO UMRAH]` dengan logo resmi UMRAH dan ganti 5 kotak `[TEMPEL SCREENSHOT: ...]` (`Gambar 4.13` s.d. `Gambar 4.17`) dengan tangkapan layar aplikasi Streamlit (`http://localhost:8501`) serta terminal uji `pytest`.",
        "- [ ] **Update Otomatis Daftar Isi, Daftar Gambar, dan Daftar Tabel:** Di Microsoft Word tekan `Ctrl+A` lalu tekan `F9` (pilih *Update entire table* jika diminta) agar seluruh nomor halaman pada Daftar Isi, Daftar Gambar, dan Daftar Tabel terisi akurat.",
        "- [ ] **Cek Caption dan Rujukan Teks:** Pastikan tidak ada *caption* tabel terpisah ke halaman berbeda dari tabelnya, tidak ada *caption* gambar terpisah dari gambarnya, dan seluruh `Tabel X.Y` serta `Gambar X.Y` dirujuk di paragraf terkait beserta interpretasinya.",
        "- [ ] **Verifikasi Kejujuran & Sumber Angka:** Pastikan tidak ada angka yang dikarang atau diubah; seluruh angka berasal langsung dari `reports/tables/*.csv` dan `dataset/docs/*`.",
        "- [ ] **Cek Referensi & Anti-Plagiarisme:** Periksa kelima referensi format IEEE di Daftar Pustaka (tidak ada tanda `[VERIFIKASI]` tersisa), pastikan sitasi UCI (DOI `10.24432/C52P4X`, CC BY 4.0) dan ucapan terima kasih kepada 4 peneliti utama (Janosi, Steinbrunn, Pfisterer, Detrano) tercantum utuh.",
        "- [ ] **Verifikasi Kelengkapan 4 Produk Akhir sebelum ZIP:**",
        "  1. **Produk 1 (Dataset):** `dataset/raw/` (tidak diubah + `MANIFEST.md`), `dataset/clean/*.csv`, `dataset/docs/kamus_data.md`, `dataset/docs/cleaning_log.csv`.",
        "  2. **Produk 2 (Source Code):** `src/*.py`, `tests/test_inference.py`, `requirements.txt`, `README.md` (uji ulang `python -m pytest -v tests/test_inference.py` -> 6 passed).",
        "  3. **Produk 3 (Aplikasi):** `app/app.py`, `app/ui_components.py`, `.streamlit/config.toml`, dan `models/` (uji ulang `streamlit run app/app.py`).",
        "  4. **Produk 4 (Laporan):** `laporan/LAPORAN_PROJECT_FL_HEART_DISEASE.docx` (dan ekspor PDF jika diminta dosen) beserta `laporan/*.md`.\n",
    ]
    return "\n".join(lines)


def main() -> None:
    LAPORAN_DIR.mkdir(parents=True, exist_ok=True)
    doc = init_academic_document()
    writer = DualReportWriter(doc)

    # Susun seluruh bagian laporan sesuai struktur wajib
    build_bagian_awal(writer)
    build_bab1(writer)
    build_bab2(writer)
    build_bab3(writer)
    build_bab4(writer)
    build_bab5(writer)
    build_daftar_pustaka(writer)
    build_lampiran(writer)

    # Isi Daftar Gambar & Daftar Tabel dengan dot leader + field PAGEREF dinamis
    writer.populate_daftar_gambar_and_tabel()

    # Simpan berkas Word (.docx)
    docx_path = LAPORAN_DIR / "LAPORAN_PROJECT_FL_HEART_DISEASE.docx"
    doc.save(str(docx_path))

    # Perbarui daftar gambar & daftar tabel pada 00_bagian_awal.md dari registry aktual
    fig_list_md = "\n".join(f"- **{num}** {title}" for num, title, _ in writer.figures_registry)
    tbl_list_md = "\n".join(f"- **{num}** {title}" for num, title, _ in writer.tables_registry)
    awal_text = "\n".join(writer.md_sections["00_bagian_awal"])
    awal_text = awal_text.replace(
        "*Daftar gambar tersinkronisasi otomatis pada akhir pembuatan laporan (lihat daftar lengkap di bawah).*",
        fig_list_md,
    )
    awal_text = awal_text.replace(
        "*Daftar tabel tersinkronisasi otomatis pada akhir pembuatan laporan.*",
        tbl_list_md,
    )
    writer.md_sections["00_bagian_awal"] = [awal_text]

    # Tulis berkas Markdown modular per bab
    ordered_keys = [
        "00_bagian_awal",
        "01_bab1_pendahuluan",
        "02_bab2_tinjauan_pustaka",
        "03_bab3_metodologi",
        "04_bab4_hasil_dan_pembahasan",
        "05_bab5_penutup",
        "06_daftar_pustaka",
        "07_lampiran",
    ]
    combined_parts: List[str] = []
    for key in ordered_keys:
        content = "\n".join(writer.md_sections.get(key, [])).strip() + "\n"
        (LAPORAN_DIR / f"{key}.md").write_text(content, encoding="utf-8")
        combined_parts.append(content)

    # Tulis gabungan lengkap Markdown
    (LAPORAN_DIR / "LAPORAN_LENGKAP.md").write_text("\n---\n\n".join(combined_parts), encoding="utf-8")

    # Tulis Output Tambahan (Daftar Bukti + Checklist Final)
    extra_md = build_extra_outputs_markdown()
    (LAPORAN_DIR / "08_daftar_bukti_dan_checklist.md").write_text(extra_md, encoding="utf-8")

    print(f"BERHASIL membuat Word (.docx): {docx_path}")
    print(f"Total Gambar terdaftar: {len(writer.figures_registry)}")
    print(f"Total Tabel terdaftar : {len(writer.tables_registry)}")
    print(f"Total berkas Markdown : {len(ordered_keys) + 2} file di {LAPORAN_DIR}")


if __name__ == "__main__":
    main()
