"""Fase 2 (Data Understanding): Profil lengkap per client, validasi distribusi label num,
analisis missing value, statistik deskriptif, dan tabel perbandingan antar client.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLIENT_DISPLAY_NAMES,
    CLIENT_NAMES,
    EXPECTED_NUM_DISTRIBUTION,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RAW_COLUMNS,
    RAW_TARGET_COLUMN,
    SEED,
)
from src.data_collect import load_raw_datasets, validate_num_distributions
from src.utils import save_table, set_seed, setup_logger


def build_label_distribution_table(
    datasets: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Menyusun tabel distribusi label asli num (0..4), validasi UCI, dan target biner."""
    validation = validate_num_distributions(datasets)
    rows: List[Dict[str, object]] = []

    for client in CLIENT_NAMES:
        df = datasets[client]
        obs = validation[client]["observed"]
        exp = validation[client]["expected"]
        n_total = len(df)
        n_neg = obs[0]
        n_pos = obs[1] + obs[2] + obs[3] + obs[4]

        rows.append(
            {
                "client": client,
                "institusi": CLIENT_DISPLAY_NAMES[client],
                "n_baris": n_total,
                "num_0": obs[0],
                "num_1": obs[1],
                "num_2": obs[2],
                "num_3": obs[3],
                "num_4": obs[4],
                "uci_expected": str([exp[k] for k in range(5)]),
                "validasi_uci": "COCOK" if validation[client]["match"] else "BERBEDA",
                "target_0_negatif": n_neg,
                "target_1_positif": n_pos,
                "persen_negatif": round(100.0 * n_neg / n_total, 2),
                "persen_positif": round(100.0 * n_pos / n_total, 2),
            }
        )

    # Tambahkan baris ringkasan total (hanya untuk gambaran global, bukan penggabungan training)
    total_n = sum(int(r["n_baris"]) for r in rows)
    total_neg = sum(int(r["target_0_negatif"]) for r in rows)
    total_pos = sum(int(r["target_1_positif"]) for r in rows)
    rows.append(
        {
            "client": "TOTAL_4_CLIENT",
            "institusi": "Gabungan 4 Institusi (Referensi Statistik)",
            "n_baris": total_n,
            "num_0": sum(int(r["num_0"]) for r in rows),
            "num_1": sum(int(r["num_1"]) for r in rows),
            "num_2": sum(int(r["num_2"]) for r in rows),
            "num_3": sum(int(r["num_3"]) for r in rows),
            "num_4": sum(int(r["num_4"]) for r in rows),
            "uci_expected": "[411, 196, 135, 135, 43]",
            "validasi_uci": "COCOK" if all(r["validasi_uci"] == "COCOK" for r in rows) else "BERBEDA",
            "target_0_negatif": total_neg,
            "target_1_positif": total_pos,
            "persen_negatif": round(100.0 * total_neg / total_n, 2),
            "persen_positif": round(100.0 * total_pos / total_n, 2),
        }
    )

    return pd.DataFrame(rows)


def build_missing_table(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Menghitung jumlah dan persentase missing value per kolom untuk setiap client."""
    rows: List[Dict[str, object]] = []
    for client in CLIENT_NAMES:
        df = datasets[client]
        n_rows = len(df)
        for col in RAW_COLUMNS:
            n_miss = int(df[col].isna().sum())
            pct_miss = round(100.0 * n_miss / n_rows, 2)
            rows.append(
                {
                    "client": client,
                    "kolom": col,
                    "n_baris": n_rows,
                    "n_missing": n_miss,
                    "persen_missing": pct_miss,
                    "n_valid": n_rows - n_miss,
                }
            )
    return pd.DataFrame(rows)


def build_descriptive_table(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Menyusun statistik deskriptif, dtype, dan jumlah nilai unik per kolom per client."""
    rows: List[Dict[str, object]] = []
    for client in CLIENT_NAMES:
        df = datasets[client]
        n_rows = len(df)
        for col in RAW_COLUMNS:
            s = df[col]
            s_valid = s.dropna()
            n_valid = int(s_valid.shape[0])
            n_miss = int(s.isna().sum())
            nunique = int(s_valid.nunique())

            if col in NUMERIC_FEATURES:
                tipe = "numerik"
            elif col in BINARY_FEATURES:
                tipe = "biner"
            elif col in CATEGORICAL_FEATURES:
                tipe = "kategorikal"
            else:
                tipe = "target_asli"

            # Catat nilai unik berurutan untuk kolom non-kontinu (<= 10 nilai unik)
            if nunique <= 10:
                unique_vals_str = str([round(float(v), 3) for v in sorted(s_valid.unique())])
            else:
                unique_vals_str = f"{nunique} nilai unik"

            rows.append(
                {
                    "client": client,
                    "kolom": col,
                    "tipe_awal": tipe,
                    "dtype": str(s.dtype),
                    "count_valid": n_valid,
                    "n_missing": n_miss,
                    "persen_missing": round(100.0 * n_miss / n_rows, 2),
                    "nunique": nunique,
                    "mean": round(float(s_valid.mean()), 4) if n_valid > 0 else np.nan,
                    "std": round(float(s_valid.std(ddof=1)), 4) if n_valid > 1 else np.nan,
                    "min": round(float(s_valid.min()), 4) if n_valid > 0 else np.nan,
                    "q25": round(float(s_valid.quantile(0.25)), 4) if n_valid > 0 else np.nan,
                    "median": round(float(s_valid.median()), 4) if n_valid > 0 else np.nan,
                    "q75": round(float(s_valid.quantile(0.75)), 4) if n_valid > 0 else np.nan,
                    "max": round(float(s_valid.max()), 4) if n_valid > 0 else np.nan,
                    "nilai_unik_ringkas": unique_vals_str,
                }
            )
    return pd.DataFrame(rows)


def build_client_comparison_table(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Membuat tabel perbandingan tingkat client: ukuran, kelas positif, missing, duplikat, anomali awal."""
    rows: List[Dict[str, object]] = []
    total_all_rows = sum(len(df) for df in datasets.values())

    for client in CLIENT_NAMES:
        df = datasets[client]
        n_rows = len(df)
        feat_df = df[FEATURE_COLUMNS]
        total_feat_cells = n_rows * len(FEATURE_COLUMNS)
        missing_feat_cells = int(feat_df.isna().sum().sum())
        complete_rows = int(feat_df.dropna().shape[0])
        n_duplicates = int(df.duplicated().sum())

        target_bin = (df[RAW_TARGET_COLUMN] > 0).astype(int)
        n_pos = int(target_bin.sum())
        n_neg = int((target_bin == 0).sum())

        # Catat indikator awal nilai 0 pada fitur fisiologis vital (untuk diverifikasi lebih lanjut di Fase 4)
        n_chol_zero = int((df["chol"] == 0).sum())
        n_trestbps_zero = int((df["trestbps"] == 0).sum())

        rows.append(
            {
                "client": client,
                "institusi": CLIENT_DISPLAY_NAMES[client],
                "n_sampel": n_rows,
                "proporsi_total_persen": round(100.0 * n_rows / total_all_rows, 2),
                "n_kelas_0": n_neg,
                "n_kelas_1": n_pos,
                "proporsi_positif_persen": round(100.0 * n_pos / n_rows, 2),
                "total_sel_fitur": total_feat_cells,
                "sel_missing_fitur": missing_feat_cells,
                "persen_missing_fitur": round(100.0 * missing_feat_cells / total_feat_cells, 2),
                "baris_lengkap_tanpa_nan": complete_rows,
                "persen_baris_lengkap": round(100.0 * complete_rows / n_rows, 2),
                "baris_duplikat_persis": n_duplicates,
                "chol_bernilai_0": n_chol_zero,
                "trestbps_bernilai_0": n_trestbps_zero,
            }
        )

    return pd.DataFrame(rows)


def main() -> int:
    """Menjalankan seluruh profil Fase 2 dan menyimpan tabel ke reports/tables/."""
    set_seed(SEED)
    logger = setup_logger("data_understanding")

    print("=" * 80)
    print("FASE 2: DATA UNDERSTANDING — PROFIL 4 CLIENT UCI HEART DISEASE")
    print("=" * 80)

    datasets = load_raw_datasets()

    # 1. Profil ringkas per client (shape, dtypes, 5 baris pertama)
    for client in CLIENT_NAMES:
        df = datasets[client]
        print(f"\n{'-' * 80}")
        print(f"CLIENT: {client.upper()} ({CLIENT_DISPLAY_NAMES[client]})")
        print(f"Shape : {df.shape} | Duplikat persis: {int(df.duplicated().sum())}")
        print("Dtypes:", {c: str(dt) for c, dt in df.dtypes.items()})
        print("\n5 baris pertama:")
        print(df.head(5).to_string(index=True))

    # 2. Bangun 4 tabel utama
    label_df = build_label_distribution_table(datasets)
    missing_df = build_missing_table(datasets)
    desc_df = build_descriptive_table(datasets)
    comp_df = build_client_comparison_table(datasets)

    # Simpan ke reports/tables/
    p_comp = save_table(comp_df, "data_understanding_client_comparison.csv")
    p_label = save_table(label_df, "data_understanding_label_dist.csv")
    p_miss = save_table(missing_df, "data_understanding_missing.csv")
    p_desc = save_table(desc_df, "data_understanding_descriptive.csv")

    # 3. Cetak seluruh tabel penting agar dapat diaudit langsung
    print("\n" + "=" * 80)
    print("TABEL 1: VALIDASI DISTRIBUSI LABEL ASLI 'num' (0..4) & TARGET BINER")
    print("=" * 80)
    print(label_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("TABEL 2: PERBANDINGAN ANTAR CLIENT")
    print("=" * 80)
    print(comp_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("TABEL 3: PERSENTASE MISSING VALUE (%) PER KOLOM ANTAR CLIENT (PIVOT)")
    print("=" * 80)
    miss_pivot = missing_df.pivot(index="kolom", columns="client", values="persen_missing").loc[RAW_COLUMNS, CLIENT_NAMES]
    miss_cnt_pivot = missing_df.pivot(index="kolom", columns="client", values="n_missing").loc[RAW_COLUMNS, CLIENT_NAMES]
    combined_miss = pd.DataFrame(index=RAW_COLUMNS)
    for c in CLIENT_NAMES:
        combined_miss[c] = [
            f"{int(miss_cnt_pivot.loc[col, c])} ({miss_pivot.loc[col, c]:.2f}%)"
            for col in RAW_COLUMNS
        ]
    print(combined_miss.to_string())

    print("\n" + "=" * 80)
    print("TABEL 4: RINGKASAN STATISTIK FITUR NUMERIK PER CLIENT")
    print("=" * 80)
    num_desc = desc_df[desc_df["kolom"].isin(NUMERIC_FEATURES)][
        ["client", "kolom", "count_valid", "n_missing", "mean", "std", "min", "median", "max"]
    ]
    print(num_desc.to_string(index=False))

    print("\n" + "=" * 80)
    print("TABEL 5: NILAI UNIK FITUR BINER & KATEGORIKAL PER CLIENT")
    print("=" * 80)
    cat_desc = desc_df[desc_df["kolom"].isin(BINARY_FEATURES + CATEGORICAL_FEATURES)][
        ["client", "kolom", "n_missing", "persen_missing", "nunique", "nilai_unik_ringkas"]
    ]
    print(cat_desc.to_string(index=False))

    # Uji sanity otomatis
    assert (label_df["validasi_uci"] == "COCOK").all(), "Validasi distribusi num tidak cocok dengan dokumentasi UCI!"
    assert int(comp_df["n_sampel"].sum()) == 920, "Total sampel harus 920!"
    assert all(p.exists() for p in [p_comp, p_label, p_miss, p_desc]), "Ada tabel CSV yang gagal disimpan!"

    logger.info("Fase 2 selesai. Semua tabel tersimpan dan validasi lulus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
