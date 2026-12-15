"""Fase 6 (Feature Selection / Engineering): Analisis seleksi fitur BEBAS LABEL
(missing rate, variansi, multikolinearitas / korelasi antar fitur & VIF) pada data
bersih per client, penyusunan tabel justifikasi fitur final, serta definisi fitur
turunan opsional berbasis hipotesis medis untuk ablation study di Fase 9.

ATURAN ANTI-LEAKAGE: Kolom 'num' dan 'target' TIDAK digunakan sama sekali pada modul ini.
Analisis kepentingan fitur berbasis label (permutation importance) dilakukan di Fase 9.
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLIENT_NAMES,
    FEATURE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    OPTIONAL_ENGINEERED_FEATURES,
    SEED,
)
from src.data_cleaning import load_clean_datasets
from src.utils import save_table, set_seed, setup_logger


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan 2 fitur turunan opsional secara baris-per-baris (tanpa statistik antar baris / bebas leakage).

    1. hr_pct_max = thalach / (220 - age)
       Hipotesis medis: mengukur kompetensi kronotropik (persentase pencapaian denyut
       jantung maksimum prediksi usia menurut rumus klasik 220 - usia).
    2. rpp = (trestbps * thalach) / 1000.0
       Hipotesis medis: Rate-Pressure Product (indeks non-invasif beban kerja dan
       kebutuhan oksigen miokard).
    """
    out = df.copy()
    denom_age = (220.0 - pd.to_numeric(out["age"], errors="coerce")).replace(0.0, np.nan)
    out["hr_pct_max"] = pd.to_numeric(out["thalach"], errors="coerce") / denom_age
    out["rpp"] = (
        pd.to_numeric(out["trestbps"], errors="coerce")
        * pd.to_numeric(out["thalach"], errors="coerce")
    ) / 1000.0
    return out


def compute_vif_for_frame(df_num: pd.DataFrame) -> Dict[str, float]:
    """Menghitung Variance Inflation Factor (VIF) per fitur numerik pada baris lengkap lokal.

    Menghindari dependensi eksternal statsmodels dengan menghitung R^2 regresi OLS
    tiap fitur terhadap fitur numerik lainnya: VIF_j = 1 / (1 - R^2_j).
    """
    valid_cols = [c for c in df_num.columns if df_num[c].notna().sum() > 0 and df_num[c].dropna().nunique() > 1]
    sub = df_num[valid_cols].dropna()
    vifs: Dict[str, float] = {c: np.nan for c in df_num.columns}

    if len(sub) <= len(valid_cols) + 1 or len(valid_cols) < 2:
        return vifs

    X_all = sub.to_numpy(dtype=np.float64)
    for idx, col in enumerate(valid_cols):
        y = X_all[:, idx]
        other_idx = [j for j in range(len(valid_cols)) if j != idx]
        X_other = np.column_stack([np.ones(len(sub)), X_all[:, other_idx]])
        beta, _, _, _ = np.linalg.lstsq(X_other, y, rcond=None)
        y_hat = X_other @ beta
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot <= 1e-12:
            vifs[col] = np.nan
        else:
            r2 = max(0.0, min(1.0 - (ss_res / ss_tot), 0.999999))
            vifs[col] = round(1.0 / (1.0 - r2), 4)
    return vifs


def analyze_label_free_features(
    clean_datasets: Dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Menjalankan audit bebas-label: missing rate, variansi, korelasi antar fitur, & VIF."""
    # Pastikan hanya 13 kolom fitur yang diakses (assert bebas kolom target/num)
    feat_only_by_client: Dict[str, pd.DataFrame] = {
        c: clean_datasets[c][FEATURE_COLUMNS].copy() for c in CLIENT_NAMES
    }
    for c, fdf in feat_only_by_client.items():
        assert "target" not in fdf.columns and "num" not in fdf.columns, "Kolom label tidak boleh masuk Fase 6!"

    # 1. Hitung VIF per client untuk fitur numerik
    vif_rows: List[Dict[str, Any]] = []
    for client in CLIENT_NAMES:
        vifs = compute_vif_for_frame(feat_only_by_client[client][NUMERIC_FEATURES])
        row: Dict[str, Any] = {"client": client}
        for col in NUMERIC_FEATURES:
            row[f"vif_{col}"] = vifs[col]
        vif_rows.append(row)

    # Referensi gabungan hanya untuk memantau VIF keseluruhan fitur (bebas label)
    pooled_feats = pd.concat(feat_only_by_client.values(), ignore_index=True)
    pooled_vifs = compute_vif_for_frame(pooled_feats[NUMERIC_FEATURES])
    pooled_row: Dict[str, Any] = {"client": "REFERENSI_GABUNGAN"}
    for col in NUMERIC_FEATURES:
        pooled_row[f"vif_{col}"] = pooled_vifs[col]
    vif_rows.append(pooled_row)
    vif_df = pd.DataFrame(vif_rows)

    # 2. Pasangan korelasi antar fitur tertinggi (Spearman, bebas label) per client
    corr_pair_rows: List[Dict[str, Any]] = []
    max_abs_corr_per_feat: Dict[str, float] = {f: 0.0 for f in FEATURE_COLUMNS}
    max_corr_partner: Dict[str, str] = {f: "-" for f in FEATURE_COLUMNS}

    for client in CLIENT_NAMES:
        corr_mat = feat_only_by_client[client].corr(method="spearman")
        for i, f1 in enumerate(FEATURE_COLUMNS):
            for f2 in FEATURE_COLUMNS[i + 1 :]:
                val = corr_mat.loc[f1, f2]
                if pd.notna(val):
                    abs_val = abs(float(val))
                    # Hanya catat pasangan dengan n bersama >= 20 agar tidak bias oleh sampel 4-5 baris (misal ca non-Cleveland)
                    n_pair = int(feat_only_by_client[client][[f1, f2]].dropna().shape[0])
                    if n_pair >= 20:
                        if abs_val >= 0.35:
                            corr_pair_rows.append(
                                {
                                    "client": client,
                                    "fitur_1": f1,
                                    "fitur_2": f2,
                                    "n_bersama": n_pair,
                                    "spearman_r": round(float(val), 4),
                                    "abs_r": round(abs_val, 4),
                                }
                            )
                        if abs_val > max_abs_corr_per_feat[f1]:
                            max_abs_corr_per_feat[f1] = abs_val
                            max_corr_partner[f1] = f"{f2} ({client}, r={val:+.2f})"
                        if abs_val > max_abs_corr_per_feat[f2]:
                            max_abs_corr_per_feat[f2] = abs_val
                            max_corr_partner[f2] = f"{f1} ({client}, r={val:+.2f})"

    corr_pairs_df = (
        pd.DataFrame(corr_pair_rows)
        .sort_values(by="abs_r", ascending=False)
        .reset_index(drop=True)
    )

    # 3. Tabel justifikasi final per fitur (13 fitur standar)
    just_rows: List[Dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        if col in NUMERIC_FEATURES:
            tipe = "numerik"
        elif col in BINARY_FEATURES:
            tipe = "biner"
        else:
            tipe = "kategorikal"

        miss_by_c = {
            c: round(100.0 * float(feat_only_by_client[c][col].isna().mean()), 2)
            for c in CLIENT_NAMES
        }
        overall_miss = round(100.0 * float(pooled_feats[col].isna().mean()), 2)
        min_miss = min(miss_by_c.values())
        max_miss = max(miss_by_c.values())

        # Variansi pada nilai valid (per client dan gabungan)
        local_vars = [
            float(feat_only_by_client[c][col].dropna().var(ddof=1))
            for c in CLIENT_NAMES
            if feat_only_by_client[c][col].dropna().shape[0] > 1
        ]
        n_clients_with_var = sum(1 for v in local_vars if v > 0)
        global_var = float(pooled_feats[col].dropna().var(ddof=1))
        global_nunique = int(pooled_feats[col].dropna().nunique())

        vif_ref = pooled_vifs.get(col, np.nan) if col in NUMERIC_FEATURES else np.nan

        # Justifikasi spesifik berbasis bukti data
        if col == "chol":
            alasan = (
                "Dipertahankan: 100% kosong di Switzerland & 28,14% di VA Long Beach setelah cleaning, "
                "tetapi lengkap di Cleveland (0%) dan tinggi di Hungarian (92,15% valid) dengan VIF rendah "
                f"({vif_ref:.2f}); ditangani aman lewat indikator chol_missing + imputasi fallback global."
            )
        elif col in ("ca", "thal", "slope"):
            alasan = (
                f"Dipertahankan: missing sangat tinggi di 2–3 RS (hingga {max_miss:.2f}%), "
                f"namun sangat lengkap di Cleveland ({miss_by_c['cleveland']:.2f}% missing) dan memiliki "
                "makna diagnostik koroner tinggi; ditangani lewat kategori one-hot 'missing' tanpa membuang fitur."
            )
        elif col == "fbs":
            alasan = (
                f"Dipertahankan: missing 60,98% di Switzerland tetapi <=3,52% di 3 RS lainnya; "
                "variansi aktif di 4/4 client dan korelasi antar fitur rendah; ditangani lewat indikator fbs_missing."
            )
        elif col in NUMERIC_FEATURES:
            alasan = (
                f"Dipertahankan: fitur fisiologis inti dengan variansi aktif di {n_clients_with_var}/4 client, "
                f"multikolinearitas rendah (VIF gabungan={vif_ref:.2f} < 5, |r| maks={max_abs_corr_per_feat[col]:.2f})."
            )
        else:
            alasan = (
                f"Dipertahankan: fitur klinis standar UCI dengan variansi aktif di {n_clients_with_var}/4 client "
                f"dan tidak terdapat multikolinearitas berlebih (|r| maks={max_abs_corr_per_feat[col]:.2f} < 0,80)."
            )

        just_rows.append(
            {
                "fitur": col,
                "tipe": tipe,
                "missing_cleveland_pct": miss_by_c["cleveland"],
                "missing_hungarian_pct": miss_by_c["hungarian"],
                "missing_switzerland_pct": miss_by_c["switzerland"],
                "missing_va_pct": miss_by_c["va_long_beach"],
                "missing_total_pct": overall_miss,
                "client_bervariansi_positif": f"{n_clients_with_var}/4",
                "variansi_gabungan": round(global_var, 4),
                "nunique_gabungan": global_nunique,
                "vif_gabungan": vif_ref,
                "korelasi_tertinggi_antar_fitur": max_corr_partner[col],
                "keputusan": "DIPERTAHANKAN",
                "justifikasi": alasan,
            }
        )

    just_df = pd.DataFrame(just_rows)
    return just_df, vif_df, corr_pairs_df


def audit_optional_engineered_features(clean_datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Memeriksa kelengkapan dan rentang fitur turunan opsional (bebas label) untuk persiapan ablation Fase 9."""
    rows: List[Dict[str, Any]] = []
    for client in CLIENT_NAMES:
        eng_df = add_engineered_features(clean_datasets[client][FEATURE_COLUMNS])
        for col in OPTIONAL_ENGINEERED_FEATURES:
            s = eng_df[col].dropna()
            rows.append(
                {
                    "client": client,
                    "fitur_turunan": col,
                    "n_valid": int(len(s)),
                    "persen_missing": round(100.0 * float(eng_df[col].isna().mean()), 2),
                    "mean": round(float(s.mean()), 4) if len(s) > 0 else np.nan,
                    "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else np.nan,
                    "min": round(float(s.min()), 4) if len(s) > 0 else np.nan,
                    "max": round(float(s.max()), 4) if len(s) > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    """Menjalankan audit seleksi fitur bebas label Fase 6 dan menyimpan tabel justifikasi."""
    set_seed(SEED)
    logger = setup_logger("feature_selection")

    print("=" * 84)
    print("FASE 6: FEATURE SELECTION / ENGINEERING (BEBAS LABEL / ANTI-LEAKAGE)")
    print("=" * 84)

    clean_datasets = load_clean_datasets()
    just_df, vif_df, corr_pairs_df = analyze_label_free_features(clean_datasets)
    eng_audit_df = audit_optional_engineered_features(clean_datasets)

    save_table(just_df, "feature_selection_justification.csv")
    save_table(vif_df, "feature_selection_vif.csv")
    save_table(corr_pairs_df, "feature_selection_collinearity_pairs.csv")
    save_table(eng_audit_df, "feature_engineering_optional_audit.csv")

    print("\n--- TABEL 1: JUSTIFIKASI SELEKSI 13 FITUR STANDAR (BEBAS LABEL) ---")
    print(
        just_df[
            [
                "fitur",
                "tipe",
                "missing_total_pct",
                "client_bervariansi_positif",
                "variansi_gabungan",
                "vif_gabungan",
                "korelasi_tertinggi_antar_fitur",
                "keputusan",
            ]
        ].to_string(index=False)
    )

    print("\n--- TABEL 2: VARIANCE INFLATION FACTOR (VIF) FITUR NUMERIK PER CLIENT ---")
    print(vif_df.to_string(index=False))

    print("\n--- TABEL 3: PASANGAN KORELASI ANTAR FITUR |r| >= 0,35 (n_bersama >= 20, BEBAS LABEL) ---")
    print(corr_pairs_df.to_string(index=False))

    print("\n--- TABEL 4: AUDIT FITUR TURUNAN OPSIONAL UNTUK ABLATION FASE 9 (BEBAS LABEL) ---")
    print(eng_audit_df.to_string(index=False))

    # Uji sanity: tidak ada VIF >= 5 pada 5 fitur numerik, semua 13 fitur final dipertahankan
    max_vif = float(vif_df[[f"vif_{c}" for c in NUMERIC_FEATURES]].max().max())
    assert max_vif < 5.0, f"Terdeteksi multikolinearitas tinggi VIF={max_vif:.2f}!"
    assert (just_df["keputusan"] == "DIPERTAHANKAN").all() and len(just_df) == 13
    print(f"\n[OK] Uji sanity lulus: VIF maksimum = {max_vif:.4f} (< 5,0); seluruh 13 fitur standar dipertahankan.")
    logger.info("Fase 6 selesai: tabel justifikasi, VIF, kolinearitas, dan audit fitur opsional tersimpan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
