"""Fase 4 (Data Cleaning): Pembersihan data secara terpisah per client tanpa imputasi,
pencatatan lengkap ke dataset/docs/cleaning_log.csv, analisis outlier (tanpa penghapusan),
pembuatan dataset/clean/<client>.csv dengan kolom target biner, dan tabel sebelum vs sesudah.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    BINARY_FEATURES,
    CLEAN_DATA_DIR,
    CLIENT_DISPLAY_NAMES,
    CLIENT_NAMES,
    DOCS_DATA_DIR,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RAW_COLUMNS,
    RAW_DATA_DIR,
    RAW_FILE_SPECS,
    RAW_TARGET_COLUMN,
    SEED,
    TARGET_COLUMN,
)
from src.data_collect import load_raw_datasets
from src.utils import save_table, set_seed, setup_logger

# Daftar kode kategori valid berdasarkan dokumentasi resmi UCI (heart-disease.names)
VALID_CATEGORY_CODES: Dict[str, List[float]] = {
    "sex": [0.0, 1.0],
    "fbs": [0.0, 1.0],
    "exang": [0.0, 1.0],
    "cp": [1.0, 2.0, 3.0, 4.0],
    "restecg": [0.0, 1.0, 2.0],
    "slope": [1.0, 2.0, 3.0],
    "ca": [0.0, 1.0, 2.0, 3.0],
    "thal": [3.0, 6.0, 7.0],
}


def clean_single_client(
    client: str,
    raw_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
    """Menerapkan aturan pembersihan terverifikasi pada satu client secara independen.

    Prinsip:
    - Tidak menggabungkan data antar client.
    - Tidak melakukan imputasi (ditunda hingga setelah split di Fase 7 agar bebas leakage).
    - Outlier numerik yang masih valid secara fisiologis TIDAK dihapus.
    """
    df = raw_df.copy()
    log_entries: List[Dict[str, Any]] = []

    # Statistik SEBELUM pembersihan (setelah pembacaan penanda missing asli menjadi NaN)
    rows_before = len(df)
    nan_before = int(df[FEATURE_COLUMNS].isna().sum().sum())
    chol_zero_before = int((df["chol"] == 0).sum())
    bp_zero_before = int((df["trestbps"] == 0).sum())
    ca_invalid_before = int((df["ca"].notna() & (~df["ca"].isin(VALID_CATEGORY_CODES["ca"]))).sum())
    dup_before = int(df.duplicated().sum())
    neg_before = int((df[RAW_TARGET_COLUMN] == 0).sum())
    pos_before = int((df[RAW_TARGET_COLUMN] > 0).sum())

    # ATURAN 1: Konversi penanda missing mentah menjadi NaN (terjadi saat load dari raw)
    na_tokens = ", ".join(RAW_FILE_SPECS[client]["na_values"])
    log_entries.append(
        {
            "client": client,
            "aturan": "1_konversi_penanda_missing_ke_NaN",
            "kolom": "seluruh_13_fitur",
            "jumlah_terdampak": nan_before,
            "satuan": "sel",
            "tindakan": f"Penanda mentah ({na_tokens}) dikonversi menjadi NaN",
            "alasan": "Standardisasi penanda nilai hilang sesuai format asli berkas UCI tanpa mengubah file raw.",
        }
    )

    # ATURAN 2: Penghapusan duplikat persis (seluruh 14 kolom identik)
    if dup_before > 0:
        dup_indices = df[df.duplicated(keep="first")].index.tolist()
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        log_entries.append(
            {
                "client": client,
                "aturan": "2_hapus_duplikat_persis",
                "kolom": "seluruh_14_kolom",
                "jumlah_terdampak": dup_before,
                "satuan": "baris",
                "tindakan": f"Hapus baris duplikat identik (indeks raw: {dup_indices}, simpan kemunculan pertama)",
                "alasan": "Mencegah kebocoran data (data leakage) apabila dua baris kembar terpisah ke train dan test pada Fase 7.",
            }
        )
    else:
        log_entries.append(
            {
                "client": client,
                "aturan": "2_hapus_duplikat_persis",
                "kolom": "seluruh_14_kolom",
                "jumlah_terdampak": 0,
                "satuan": "baris",
                "tindakan": "Tidak ada penghapusan",
                "alasan": "Tidak ditemukan baris duplikat persis pada client ini.",
            }
        )

    # ATURAN 3: Validasi kode fitur biner & kategorikal terhadap domain resmi UCI
    for col, valid_codes in VALID_CATEGORY_CODES.items():
        invalid_mask = df[col].notna() & (~df[col].isin(valid_codes))
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            bad_vals = sorted(df.loc[invalid_mask, col].unique().tolist())
            df.loc[invalid_mask, col] = np.nan
            log_entries.append(
                {
                    "client": client,
                    "aturan": "3_kode_kategori_tidak_valid_ke_NaN",
                    "kolom": col,
                    "jumlah_terdampak": n_invalid,
                    "satuan": "sel",
                    "tindakan": f"Ubah nilai di luar {valid_codes} (ditemukan: {bad_vals}) menjadi NaN",
                    "alasan": (
                        f"Nilai {bad_vals} berada di luar domain valid dokumentasi UCI ({valid_codes}); "
                        "pada processed.hungarian.data baris tersebut tercatat sebagai missing ('?')."
                    ),
                }
            )

    # ATURAN 4: Nilai fisiologis mustahil -> NaN (chol == 0 dan trestbps == 0)
    chol_zero_mask = df["chol"] == 0
    n_chol_zero = int(chol_zero_mask.sum())
    if n_chol_zero > 0:
        df.loc[chol_zero_mask, "chol"] = np.nan
        log_entries.append(
            {
                "client": client,
                "aturan": "4_nilai_fisiologis_mustahil_ke_NaN",
                "kolom": "chol",
                "jumlah_terdampak": n_chol_zero,
                "satuan": "sel",
                "tindakan": "Ubah chol == 0 menjadi NaN (baris tetap dipertahankan)",
                "alasan": (
                    "Kolesterol serum 0 mg/dl mustahil secara fisiologis pada manusia hidup; "
                    "merupakan penyandian nilai hilang terselubung (terverifikasi pada Fase 2 dan uji sensitivitas Fase 3)."
                ),
            }
        )

    bp_zero_mask = df["trestbps"] == 0
    n_bp_zero = int(bp_zero_mask.sum())
    if n_bp_zero > 0:
        df.loc[bp_zero_mask, "trestbps"] = np.nan
        log_entries.append(
            {
                "client": client,
                "aturan": "4_nilai_fisiologis_mustahil_ke_NaN",
                "kolom": "trestbps",
                "jumlah_terdampak": n_bp_zero,
                "satuan": "sel",
                "tindakan": "Ubah trestbps == 0 menjadi NaN (baris tetap dipertahankan)",
                "alasan": "Tekanan darah sistolik istirahat 0 mm Hg mustahil secara fisiologis pada pasien hidup.",
            }
        )

    # ATURAN 5: Verifikasi nilai oldpeak < 0 (dipertahankan karena valid secara klinis EKG)
    oldpeak_neg_mask = df["oldpeak"] < 0
    n_oldpeak_neg = int(oldpeak_neg_mask.sum())
    if n_oldpeak_neg > 0:
        min_op = float(df.loc[oldpeak_neg_mask, "oldpeak"].min())
        max_op = float(df.loc[oldpeak_neg_mask, "oldpeak"].max())
        log_entries.append(
            {
                "client": client,
                "aturan": "5_verifikasi_oldpeak_negatif",
                "kolom": "oldpeak",
                "jumlah_terdampak": n_oldpeak_neg,
                "satuan": "sel",
                "tindakan": f"Dipertahankan apa adanya (rentang {min_op:.1f} hingga {max_op:.1f} mm)",
                "alasan": (
                    "Secara elektrokardiografis, nilai negatif pada oldpeak dapat merepresentasikan elevasi segmen ST "
                    "relatif terhadap kondisi istirahat dan masih dalam rentang fisiologis wajar, bukan kode missing."
                ),
            }
        )

    # ATURAN 6: Standarisasi tipe data dan pembuatan kolom target biner
    for col in FEATURE_COLUMNS:
        df[col] = df[col].astype("float64")
    df[RAW_TARGET_COLUMN] = df[RAW_TARGET_COLUMN].astype("int64")
    df[TARGET_COLUMN] = (df[RAW_TARGET_COLUMN] > 0).astype("int64")

    log_entries.append(
        {
            "client": client,
            "aturan": "6_standarisasi_tipe_dan_target_biner",
            "kolom": "seluruh_13_fitur, num, target",
            "jumlah_terdampak": len(df),
            "satuan": "baris",
            "tindakan": "Cast 13 fitur ke float64, num ke int64, tambah kolom target (0 jika num==0; 1 jika num 1..4)",
            "alasan": "Menyeragamkan skema tipe data lintas client dan menyiapkan label klasifikasi biner; imputasi ditunda ke Fase 7.",
        }
    )

    # Susun urutan kolom standar: 13 fitur + num + target
    ordered_cols = FEATURE_COLUMNS + [RAW_TARGET_COLUMN, TARGET_COLUMN]
    df = df[ordered_cols]

    # Statistik SESUDAH pembersihan
    rows_after = len(df)
    total_feat_cells_before = rows_before * len(FEATURE_COLUMNS)
    total_feat_cells_after = rows_after * len(FEATURE_COLUMNS)
    nan_after = int(df[FEATURE_COLUMNS].isna().sum().sum())
    chol_zero_after = int((df["chol"] == 0).sum())
    bp_zero_after = int((df["trestbps"] == 0).sum())
    ca_invalid_after = int((df["ca"].notna() & (~df["ca"].isin(VALID_CATEGORY_CODES["ca"]))).sum())
    neg_after = int((df[TARGET_COLUMN] == 0).sum())
    pos_after = int((df[TARGET_COLUMN] == 1).sum())

    summary = {
        "client": client,
        "institusi": CLIENT_DISPLAY_NAMES[client],
        "baris_sebelum": rows_before,
        "baris_sesudah": rows_after,
        "duplikat_dihapus": rows_before - rows_after,
        "nan_fitur_sebelum": nan_before,
        "persen_nan_sebelum": round(100.0 * nan_before / total_feat_cells_before, 2),
        "nan_fitur_sesudah": nan_after,
        "persen_nan_sesudah": round(100.0 * nan_after / total_feat_cells_after, 2),
        "chol_0_sebelum": chol_zero_before,
        "chol_0_sesudah": chol_zero_after,
        "trestbps_0_sebelum": bp_zero_before,
        "trestbps_0_sesudah": bp_zero_after,
        "ca_invalid_sebelum": ca_invalid_before,
        "ca_invalid_sesudah": ca_invalid_after,
        "kelas_0_sebelum": neg_before,
        "kelas_0_sesudah": neg_after,
        "kelas_1_sebelum": pos_before,
        "kelas_1_sesudah": pos_after,
    }

    return df, log_entries, summary


def analyze_outliers_iqr(clean_datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mendeteksi dan menganalisis outlier metode 1.5*IQR per client tanpa menghapus data."""
    rows: List[Dict[str, Any]] = []
    for client in CLIENT_NAMES:
        df = clean_datasets[client]
        for col in NUMERIC_FEATURES:
            s = df[col].dropna()
            n_valid = int(len(s))
            if n_valid < 4:
                rows.append(
                    {
                        "client": client,
                        "fitur": col,
                        "n_valid": n_valid,
                        "q1": np.nan,
                        "q3": np.nan,
                        "iqr": np.nan,
                        "batas_bawah": np.nan,
                        "batas_atas": np.nan,
                        "n_outlier_bawah": 0,
                        "n_outlier_atas": 0,
                        "total_outlier": 0,
                        "persen_outlier": np.nan,
                        "min_valid": np.nan,
                        "max_valid": np.nan,
                        "tindakan": "Tidak dapat dihitung (seluruh nilai NaN setelah cleaning)",
                    }
                )
                continue

            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            n_low = int((s < lower).sum())
            n_high = int((s > upper).sum())
            n_tot = n_low + n_high

            rows.append(
                {
                    "client": client,
                    "fitur": col,
                    "n_valid": n_valid,
                    "q1": round(q1, 2),
                    "q3": round(q3, 2),
                    "iqr": round(iqr, 2),
                    "batas_bawah": round(lower, 2),
                    "batas_atas": round(upper, 2),
                    "n_outlier_bawah": n_low,
                    "n_outlier_atas": n_high,
                    "total_outlier": n_tot,
                    "persen_outlier": round(100.0 * n_tot / n_valid, 2),
                    "min_valid": round(float(s.min()), 2),
                    "max_valid": round(float(s.max()), 2),
                    "tindakan": "Ditandai & dipertahankan (valid secara fisiologis)",
                }
            )
    return pd.DataFrame(rows)


def load_clean_datasets(clean_dir: Path = CLEAN_DATA_DIR) -> Dict[str, pd.DataFrame]:
    """Memuat keempat berkas hasil cleaning di dataset/clean/<client>.csv."""
    datasets: Dict[str, pd.DataFrame] = {}
    for client in CLIENT_NAMES:
        path = clean_dir / f"{client}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Berkas bersih tidak ditemukan: {path}. Jalankan 'python -m src.data_cleaning' terlebih dahulu."
            )
        datasets[client] = pd.read_csv(path)
    return datasets


def main() -> int:
    """Menjalankan seluruh tahapan pembersihan Fase 4 dan menyimpan artefak wajib."""
    set_seed(SEED)
    logger = setup_logger("data_cleaning")

    print("=" * 84)
    print("FASE 4: DATA CLEANING PER CLIENT (TANPA IMPUTASI / ANTI-LEAKAGE)")
    print("=" * 84)

    CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_datasets = load_raw_datasets()
    clean_datasets: Dict[str, pd.DataFrame] = {}
    all_logs: List[Dict[str, Any]] = []
    before_after_rows: List[Dict[str, Any]] = []

    for client in CLIENT_NAMES:
        clean_df, client_logs, summary = clean_single_client(client, raw_datasets[client])
        clean_datasets[client] = clean_df
        all_logs.extend(client_logs)
        before_after_rows.append(summary)

        out_csv = CLEAN_DATA_DIR / f"{client}.csv"
        clean_df.to_csv(out_csv, index=False, encoding="utf-8")
        logger.info("Dataset bersih tersimpan: %s (shape=%s)", out_csv, clean_df.shape)

    # Analisis outlier (ditandai & dianalisis, tidak dihapus)
    outlier_df = analyze_outliers_iqr(clean_datasets)
    for client in CLIENT_NAMES:
        c_out = int(outlier_df.loc[outlier_df["client"] == client, "total_outlier"].sum())
        all_logs.append(
            {
                "client": client,
                "aturan": "7_analisis_outlier_IQR_tanpa_hapus",
                "kolom": ", ".join(NUMERIC_FEATURES),
                "jumlah_terdampak": c_out,
                "satuan": "sel_outlier",
                "tindakan": "Ditandai di cleaning_outlier_analysis.csv; TIDAK dihapus",
                "alasan": "Outlier statistik pada rentang fisiologis valid (misal hipertensi/hiperkolesterolemia berat) merupakan sinyal klinis penting.",
            }
        )

    # Simpan cleaning_log.csv di dataset/docs/
    log_df = pd.DataFrame(all_logs)
    log_path = DOCS_DATA_DIR / "cleaning_log.csv"
    log_df.to_csv(log_path, index=False, encoding="utf-8")
    logger.info("Log pembersihan tersimpan: %s (baris=%d)", log_path, len(log_df))

    # Simpan tabel sebelum vs sesudah & analisis outlier ke reports/tables/
    before_after_df = pd.DataFrame(before_after_rows)
    save_table(before_after_df, "cleaning_before_after.csv")
    save_table(outlier_df, "cleaning_outlier_analysis.csv")

    # Uji sanity ketat pada hasil cleaning
    for client, df in clean_datasets.items():
        assert (df["chol"] == 0).sum() == 0, f"Masih ada chol == 0 di {client}!"
        assert (df["trestbps"] == 0).sum() == 0, f"Masih ada trestbps == 0 di {client}!"
        assert df.duplicated().sum() == 0, f"Masih ada duplikat persis di {client}!"
        assert set(df[TARGET_COLUMN].unique()).issubset({0, 1}), f"Target tidak biner di {client}!"
        assert df[TARGET_COLUMN].isna().sum() == 0, f"Ada NaN pada target di {client}!"
        for col, valid_codes in VALID_CATEGORY_CODES.items():
            invalid_cnt = int((df[col].notna() & (~df[col].isin(valid_codes))).sum())
            assert invalid_cnt == 0, f"Masih ada kode tidak valid pada {col} di {client}!"

    # Verifikasi ulang file raw tidak berubah (jumlah baris raw masih 920)
    raw_check = load_raw_datasets(RAW_DATA_DIR)
    assert sum(len(d) for d in raw_check.values()) == 920, "Dataset raw berubah!"

    print("\n--- TABEL 1: PERBANDINGAN SEBELUM VS SESUDAH CLEANING PER CLIENT ---")
    print(before_after_df.to_string(index=False))

    print("\n--- TABEL 2: LOG PEMBERSIHAN (dataset/docs/cleaning_log.csv) ---")
    print(log_df[["client", "aturan", "kolom", "jumlah_terdampak", "satuan", "tindakan"]].to_string(index=False))

    print("\n--- TABEL 3: ANALISIS OUTLIER METODE 1.5*IQR (DITANDAI, TIDAK DIHAPUS) ---")
    print(
        outlier_df[
            ["client", "fitur", "n_valid", "batas_bawah", "batas_atas", "n_outlier_bawah", "n_outlier_atas", "total_outlier", "persen_outlier", "min_valid", "max_valid"]
        ].to_string(index=False)
    )

    total_clean_rows = sum(len(df) for df in clean_datasets.values())
    print(f"\n[OK] Fase 4 selesai: 4 file dataset/clean/<client>.csv (total {total_clean_rows} baris), cleaning_log.csv, dan tabel audit tersimpan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
