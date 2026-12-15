"""Fase 3 (Exploratory Data Analysis): Visualisasi lengkap per fitur dan per client
(PNG 200 dpi, label bahasa Indonesia) serta pengujian kuantitatif bukti Non-IID
(uji KS, uji Chi-Square + Cramer's V, dan jarak distribusi label TVD & JSD).
"""

from itertools import combinations
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Backend non-interaktif agar aman di terminal/Colab
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import jensenshannon

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLIENT_DISPLAY_NAMES,
    CLIENT_NAMES,
    FEATURE_COLUMNS,
    FIGURE_DPI,
    NUMERIC_FEATURES,
    RAW_TARGET_COLUMN,
    SEED,
    TARGET_COLUMN,
)
from src.data_collect import load_raw_datasets
from src.utils import save_figure, save_table, set_seed, setup_logger

# Label singkat bahasa Indonesia / standar untuk tampilan grafik yang rapi
CLIENT_SHORT_LABELS: Dict[str, str] = {
    "cleveland": "Cleveland\n(n=303)",
    "hungarian": "Hungarian\n(n=294)",
    "switzerland": "Switzerland\n(n=123)",
    "va_long_beach": "VA Long Beach\n(n=200)",
}

CLIENT_INLINE_LABELS: Dict[str, str] = {
    "cleveland": "Cleveland",
    "hungarian": "Hungarian",
    "switzerland": "Switzerland",
    "va_long_beach": "VA Long Beach",
}

CLIENT_PALETTE: Dict[str, str] = {
    "cleveland": "#1f77b4",
    "hungarian": "#2ca02c",
    "switzerland": "#d62728",
    "va_long_beach": "#ff7f0e",
}

FEATURE_LABELS_ID: Dict[str, str] = {
    "age": "Usia (tahun)",
    "sex": "Jenis Kelamin (0=P, 1=L)",
    "cp": "Tipe Nyeri Dada (cp)",
    "trestbps": "Tekanan Darah Istirahat (mm Hg)",
    "chol": "Kolesterol Serum (mg/dl)",
    "fbs": "Gula Darah Puasa >120 (fbs)",
    "restecg": "EKG Istirahat (restecg)",
    "thalach": "Denyut Jantung Maks. (bpm)",
    "exang": "Angina Saat Latihan (exang)",
    "oldpeak": "Depresi ST (oldpeak, mm)",
    "slope": "Kemiringan Segmen ST (slope)",
    "ca": "Jumlah Pembuluh Fluoroskopi (ca)",
    "thal": "Tes Talium (thal)",
}


def prepare_eda_frames(
    datasets: Dict[str, pd.DataFrame],
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Menambahkan kolom target biner (salinan memori saja, data mentah tidak diubah)."""
    per_client: Dict[str, pd.DataFrame] = {}
    frames: List[pd.DataFrame] = []
    for client in CLIENT_NAMES:
        df = datasets[client].copy()
        df[TARGET_COLUMN] = (df[RAW_TARGET_COLUMN] > 0).astype(int)
        per_client[client] = df
        df_with_id = df.copy()
        df_with_id["client"] = client
        frames.append(df_with_id)
    combined_for_plot = pd.concat(frames, ignore_index=True)
    return per_client, combined_for_plot


def plot_label_skew(per_client: Dict[str, pd.DataFrame]) -> None:
    """Gambar 1: Perbandingan jumlah sampel dan proporsi label biner antar client."""
    counts_0 = [int((per_client[c][TARGET_COLUMN] == 0).sum()) for c in CLIENT_NAMES]
    counts_1 = [int((per_client[c][TARGET_COLUMN] == 1).sum()) for c in CLIENT_NAMES]
    totals = [c0 + c1 for c0, c1 in zip(counts_0, counts_1)]
    pct_0 = [100.0 * c0 / tot for c0, tot in zip(counts_0, totals)]
    pct_1 = [100.0 * c1 / tot for c1, tot in zip(counts_1, totals)]

    x = np.arange(len(CLIENT_NAMES))
    labels = [CLIENT_SHORT_LABELS[c] for c in CLIENT_NAMES]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel kiri: Jumlah absolut (quantity & class count)
    width = 0.36
    b0 = axes[0].bar(x - width / 2, counts_0, width, label="Kelas 0 (Tidak Ada Penyakit)", color="#4c72b0")
    b1 = axes[0].bar(x + width / 2, counts_1, width, label="Kelas 1 (Ada Penyakit)", color="#c44e52")
    axes[0].set_title("Jumlah Pasien per Kelas Target di Tiap Institusi", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Jumlah Pasien")
    axes[0].set_ylim(0, max(counts_0 + counts_1) * 1.18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(frameon=True)
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    # Panel kanan: Proporsi 100% bertumpuk (label skew)
    axes[1].bar(x, pct_0, width=0.55, label="Kelas 0 (Tidak Ada Penyakit)", color="#4c72b0")
    axes[1].bar(x, pct_1, width=0.55, bottom=pct_0, label="Kelas 1 (Ada Penyakit)", color="#c44e52")
    axes[1].axhline(50.0, color="black", linestyle=":", linewidth=1.1, label="Batas Seimbang (50%)")
    axes[1].set_title("Proporsi Kelas Target Antar Institusi (Label Skew)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Persentase Pasien (%)")
    axes[1].set_ylim(0, 108)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)

    for i, (p0, p1) in enumerate(zip(pct_0, pct_1)):
        if p0 >= 10:
            axes[1].text(i, p0 / 2, f"{p0:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        else:
            axes[1].text(i, p0 + 2.0, f"{p0:.1f}%", ha="center", va="bottom", color="#1b365d", fontweight="bold", fontsize=8.5)
        axes[1].text(i, p0 + p1 / 2, f"{p1:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    fig.suptitle(
        "Distribusi Kelas Target dan Ketimpangan Label (Label Skew) Antar Empat Institusi Medis",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "fig01_label_skew_antar_client.png", dpi=FIGURE_DPI)


def plot_missing_pattern(per_client: Dict[str, pd.DataFrame]) -> None:
    """Gambar 2: Peta persentase missing value eksplisit dan missing terselubung (nilai 0)."""
    miss_explicit = pd.DataFrame(index=FEATURE_COLUMNS, columns=[CLIENT_INLINE_LABELS[c] for c in CLIENT_NAMES], dtype=float)
    miss_effective = pd.DataFrame(index=FEATURE_COLUMNS, columns=[CLIENT_INLINE_LABELS[c] for c in CLIENT_NAMES], dtype=float)

    for c in CLIENT_NAMES:
        col_label = CLIENT_INLINE_LABELS[c]
        df = per_client[c]
        n = len(df)
        for feat in FEATURE_COLUMNS:
            n_na = int(df[feat].isna().sum())
            miss_explicit.loc[feat, col_label] = 100.0 * n_na / n
            if feat in ("chol", "trestbps"):
                n_zero = int((df[feat] == 0).sum())
                miss_effective.loc[feat, col_label] = 100.0 * (n_na + n_zero) / n
            else:
                miss_effective.loc[feat, col_label] = 100.0 * n_na / n

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)

    sns.heatmap(
        miss_explicit,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Persentase Missing (%)"},
        ax=axes[0],
    )
    axes[0].set_title("Missing Value Eksplisit (NaN / '?' / '-9')", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Institusi Medis (Client)")
    axes[0].set_ylabel("Fitur Medis")

    sns.heatmap(
        miss_effective,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Persentase Missing Efektif (%)"},
        ax=axes[1],
    )
    axes[1].set_title("Termasuk Indikasi Missing Terselubung (chol=0, trestbps=0)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Institusi Medis (Client)")
    axes[1].set_ylabel("")

    fig.suptitle(
        "Peta Pola Missing Value Antar Institusi Medis (Bukti Heterogenitas Pengukuran)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_figure(fig, "fig02_peta_missing_value.png", dpi=FIGURE_DPI)


def plot_numeric_distributions(per_client: Dict[str, pd.DataFrame]) -> None:
    """Gambar 3: KDE / distribusi overlay 5 fitur numerik antar 4 client."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        for client in CLIENT_NAMES:
            series = per_client[client][feat].dropna()
            color = CLIENT_PALETTE[client]
            label = CLIENT_INLINE_LABELS[client]
            if series.nunique() > 1 and float(series.std()) > 0:
                sns.kdeplot(
                    data=series,
                    ax=ax,
                    color=color,
                    label=f"{label} (n={len(series)})",
                    linewidth=2.0,
                    fill=True,
                    alpha=0.12,
                )
            else:
                # Kasus khusus chol Switzerland (semua 123 baris bernilai 0)
                const_val = float(series.iloc[0])
                ax.axvline(
                    const_val,
                    color=color,
                    linestyle="--",
                    linewidth=2.4,
                    label=f"{label} (n={len(series)}, semua={const_val:.0f})",
                )
        ax.set_title(f"Distribusi {FEATURE_LABELS_ID[feat]}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(FEATURE_LABELS_ID[feat])
        ax.set_ylabel("Kepadatan (Density)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, frameon=True)

    # Panel ke-6: Distribusi chol khusus nilai > 0 (agar perbandingan antar RS valid terlihat)
    ax_extra = axes_flat[5]
    for client in CLIENT_NAMES:
        series_pos = per_client[client]["chol"].dropna()
        series_pos = series_pos[series_pos > 0]
        if len(series_pos) > 1:
            sns.kdeplot(
                data=series_pos,
                ax=ax_extra,
                color=CLIENT_PALETTE[client],
                label=f"{CLIENT_INLINE_LABELS[client]} (n={len(series_pos)})",
                linewidth=2.0,
                fill=True,
                alpha=0.12,
            )
    ax_extra.set_title("Kolesterol Serum Khusus Nilai > 0 mg/dl\n(Switzerland tidak memiliki nilai > 0)", fontsize=10.5, fontweight="bold")
    ax_extra.set_xlabel("Kolesterol Serum > 0 (mg/dl)")
    ax_extra.set_ylabel("Kepadatan (Density)")
    ax_extra.grid(True, linestyle="--", alpha=0.35)
    ax_extra.legend(fontsize=8, frameon=True)

    fig.suptitle(
        "Perbandingan Distribusi Fitur Numerik Antar Empat Institusi (Overlay KDE)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_figure(fig, "fig03_distribusi_numerik_overlay.png", dpi=FIGURE_DPI)


def plot_categorical_distributions(combined_df: pd.DataFrame) -> None:
    """Gambar 4: Countplot proporsi (%) fitur biner dan kategorikal antar client (termasuk Missing)."""
    cat_cols = BINARY_FEATURES + CATEGORICAL_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
    axes_flat = axes.flatten()

    for idx, feat in enumerate(cat_cols):
        ax = axes_flat[idx]
        temp = combined_df[["client", feat]].copy()
        temp["kategori"] = temp[feat].apply(lambda v: "Missing" if pd.isna(v) else f"{int(v)}")

        # Urutkan kategori numerik secara naik, dengan 'Missing' di akhir
        non_miss_cats = sorted(
            [k for k in temp["kategori"].unique() if k != "Missing"],
            key=lambda s: float(s),
        )
        cat_order = non_miss_cats + (["Missing"] if "Missing" in temp["kategori"].unique() else [])

        prop_table = (
            temp.groupby(["client", "kategori"], observed=False)
            .size()
            .unstack(fill_value=0)
            .reindex(index=CLIENT_NAMES, columns=cat_order, fill_value=0)
        )
        prop_pct = prop_table.div(prop_table.sum(axis=1), axis=0) * 100.0
        prop_long = prop_pct.reset_index().melt(id_vars="client", var_name="kategori", value_name="persen")
        prop_long["institusi"] = prop_long["client"].map(CLIENT_INLINE_LABELS)

        sns.barplot(
            data=prop_long,
            x="kategori",
            y="persen",
            hue="institusi",
            order=cat_order,
            palette={CLIENT_INLINE_LABELS[k]: v for k, v in CLIENT_PALETTE.items()},
            ax=ax,
        )
        ax.set_title(FEATURE_LABELS_ID[feat], fontsize=10, fontweight="bold")
        ax.set_xlabel("Nilai Kategori")
        ax.set_ylabel("Proporsi dalam Client (%)")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if idx == 0:
            ax.legend(title="Institusi", fontsize=7.5, title_fontsize=8, frameon=True)
        else:
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    fig.suptitle(
        "Distribusi Proporsi Fitur Biner & Kategorikal Antar Institusi (Termasuk Kategori Missing)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_figure(fig, "fig04_distribusi_kategorikal_biner.png", dpi=FIGURE_DPI)


def plot_boxplots_by_target(combined_df: pd.DataFrame) -> None:
    """Gambar 5: Boxplot fitur numerik menurut kelas target biner di masing-masing client."""
    plot_df = combined_df.copy()
    plot_df["Institusi"] = plot_df["client"].map(CLIENT_INLINE_LABELS)
    plot_df["Status Penyakit"] = plot_df[TARGET_COLUMN].map({0: "0: Tidak Ada", 1: "1: Ada Penyakit"})

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.0))
    axes_flat = axes.flatten()
    inst_order = [CLIENT_INLINE_LABELS[c] for c in CLIENT_NAMES]

    for idx, feat in enumerate(NUMERIC_FEATURES):
        ax = axes_flat[idx]
        sns.boxplot(
            data=plot_df,
            x="Institusi",
            y=feat,
            hue="Status Penyakit",
            order=inst_order,
            palette={"0: Tidak Ada": "#4c72b0", "1: Ada Penyakit": "#c44e52"},
            ax=ax,
            fliersize=3.5,
        )
        ax.set_title(f"{FEATURE_LABELS_ID[feat]} menurut Target", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(FEATURE_LABELS_ID[feat])
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if idx == 0:
            ax.legend(title="Target Biner", fontsize=8, title_fontsize=8.5)
        else:
            if ax.get_legend() is not None:
                ax.get_legend().remove()

    # Panel ke-6: catatan penjelasan singkat
    axes_flat[5].axis("off")
    note_text = (
        "Catatan Interpretasi Boxplot:\n\n"
        "• Pada Switzerland, kelas 0 hanya memiliki 8 pasien\n"
        "  sehingga sebaran boxplot kelas 0 kurang stabil.\n"
        "• Pada Switzerland, chol = 0 untuk 100% pasien;\n"
        "  pada VA Long Beach, 49 pasien memiliki chol = 0.\n"
        "• Secara umum, pasien dengan penyakit jantung\n"
        "  cenderung memiliki usia lebih tinggi, denyut\n"
        "  jantung maks. (thalach) lebih rendah, dan\n"
        "  depresi ST (oldpeak) lebih tinggi."
    )
    axes_flat[5].text(
        0.04,
        0.5,
        note_text,
        fontsize=10,
        va="center",
        ha="left",
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f5f7fa", "edgecolor": "#cbd5e1"},
    )

    fig.suptitle(
        "Perbandingan Sebaran Fitur Numerik Berdasarkan Kelas Target di Tiap Institusi",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_figure(fig, "fig05_boxplot_fitur_vs_target.png", dpi=FIGURE_DPI)


def plot_correlation_heatmaps(per_client: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Gambar 6: Heatmap korelasi Spearman per client + tabel korelasi fitur vs target."""
    corr_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    fig, axes = plt.subplots(2, 2, figsize=(16, 13.5))
    axes_flat = axes.flatten()

    target_corr_rows: List[Dict[str, object]] = []

    for idx, client in enumerate(CLIENT_NAMES):
        ax = axes_flat[idx]
        df = per_client[client][corr_cols]
        corr_mat = df.corr(method="spearman")

        mask_nan = corr_mat.isna()
        sns.heatmap(
            corr_mat,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.4,
            annot_kws={"size": 7},
            cbar_kws={"shrink": 0.78, "label": "Korelasi Spearman"},
            ax=ax,
        )
        # Beri latar abu-abu lembut untuk sel NaN (fitur konstan seperti chol di Switzerland)
        ax.set_facecolor("#e2e8f0")
        ax.set_title(
            f"{CLIENT_INLINE_LABELS[client]} (n={len(df)})",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.tick_params(axis="x", rotation=45, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, labelsize=8.5)

        row_dict: Dict[str, object] = {"client": client, "n_sampel": len(df)}
        for feat in FEATURE_COLUMNS:
            val = corr_mat.loc[feat, TARGET_COLUMN]
            row_dict[feat] = round(float(val), 4) if pd.notna(val) else np.nan
        target_corr_rows.append(row_dict)

    fig.suptitle(
        "Matriks Korelasi Spearman Antar Fitur dan Target Biner per Institusi\n"
        "(Sel abu-abu menandakan fitur konstan / variansi nol pada nilai valid di client terkait)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_figure(fig, "fig06_heatmap_korelasi_per_client.png", dpi=FIGURE_DPI)

    return pd.DataFrame(target_corr_rows)


def compute_non_iid_ks_table(per_client: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bukti Non-IID 1: Uji Kolmogorov-Smirnov dua sampel antar pasangan client (fitur numerik)."""
    pairs = list(combinations(CLIENT_NAMES, 2))
    rows: List[Dict[str, object]] = []

    # Uji pada 5 fitur numerik mentah + uji sensitivitas chol > 0 (tanpa nilai 0)
    feature_specs = [(f, False) for f in NUMERIC_FEATURES] + [("chol", True)]

    for feat, positive_only in feature_specs:
        feat_label = f"{feat} (nilai > 0)" if positive_only else feat
        for c1, c2 in pairs:
            s1 = per_client[c1][feat].dropna()
            s2 = per_client[c2][feat].dropna()
            if positive_only:
                s1 = s1[s1 > 0]
                s2 = s2[s2 > 0]

            if len(s1) == 0 or len(s2) == 0:
                rows.append(
                    {
                        "fitur": feat_label,
                        "client_1": c1,
                        "client_2": c2,
                        "n_1": int(len(s1)),
                        "n_2": int(len(s2)),
                        "ks_stat": np.nan,
                        "p_value": np.nan,
                        "p_bonferroni_6pair": np.nan,
                        "signifikan_alpha_0_05": "Tidak dapat diuji (sampel kosong)",
                    }
                )
                continue

            ks_res = stats.ks_2samp(s1.to_numpy(), s2.to_numpy(), alternative="two-sided")
            p_raw = float(ks_res.pvalue)
            p_bonf = min(1.0, p_raw * len(pairs))
            rows.append(
                {
                    "fitur": feat_label,
                    "client_1": c1,
                    "client_2": c2,
                    "n_1": int(len(s1)),
                    "n_2": int(len(s2)),
                    "ks_stat": round(float(ks_res.statistic), 4),
                    "p_value": float(f"{p_raw:.4e}"),
                    "p_bonferroni_6pair": float(f"{p_bonf:.4e}"),
                    "signifikan_alpha_0_05": "Ya" if p_bonf < 0.05 else "Tidak",
                }
            )

    return pd.DataFrame(rows)


def compute_non_iid_chi2_table(combined_df: pd.DataFrame) -> pd.DataFrame:
    """Bukti Non-IID 2: Uji Chi-Square & Cramer's V lintas 4 client untuk fitur kategorikal/biner."""
    cat_cols = BINARY_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    rows: List[Dict[str, object]] = []

    for mode in ("nilai_valid_saja", "termasuk_missing"):
        for col in cat_cols:
            if col == TARGET_COLUMN and mode == "termasuk_missing":
                continue

            sub = combined_df[["client", col]].copy()
            if mode == "nilai_valid_saja":
                sub = sub.dropna(subset=[col])
                vals = sub[col].astype(int).astype(str)
            else:
                vals = sub[col].apply(lambda v: "Missing" if pd.isna(v) else str(int(v)))

            ct = pd.crosstab(sub["client"], vals)
            n_total = int(ct.to_numpy().sum())
            chi2_stat, p_val, dof, expected = stats.chi2_contingency(ct)
            min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
            cramers_v = float(np.sqrt(chi2_stat / (n_total * min_dim))) if (n_total > 0 and min_dim > 0) else 0.0
            pct_low_exp = 100.0 * float((expected < 5).sum()) / float(expected.size)

            rows.append(
                {
                    "fitur": col,
                    "mode_analisis": mode,
                    "n_observasi": n_total,
                    "jumlah_kategori": int(ct.shape[1]),
                    "chi2_stat": round(float(chi2_stat), 4),
                    "dof": int(dof),
                    "p_value": float(f"{float(p_val):.4e}"),
                    "cramers_v": round(cramers_v, 4),
                    "persen_sel_expected_lt_5": round(pct_low_exp, 2),
                    "signifikan_alpha_0_05": "Ya" if p_val < 0.05 else "Tidak",
                }
            )

    return pd.DataFrame(rows)


def compute_label_distance_table(per_client: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bukti Non-IID 3: Total Variation Distance (TVD) dan Jensen-Shannon Divergence (JSD) distribusi label."""
    # Distribusi probabilitas label biner [P(y=0), P(y=1)] tiap client
    probs: Dict[str, np.ndarray] = {}
    for c in CLIENT_NAMES:
        y = per_client[c][TARGET_COLUMN]
        p1 = float(y.mean())
        probs[c] = np.array([1.0 - p1, p1], dtype=float)

    # Distribusi referensi gabungan (hanya untuk pengukuran metrik skew)
    all_y = pd.concat([per_client[c][TARGET_COLUMN] for c in CLIENT_NAMES], ignore_index=True)
    p1_global = float(all_y.mean())
    probs["GLOBAL_GABUNGAN"] = np.array([1.0 - p1_global, p1_global], dtype=float)

    rows: List[Dict[str, object]] = []
    # 1. Pasangan antar client
    for c1, c2 in combinations(CLIENT_NAMES, 2):
        p, q = probs[c1], probs[c2]
        tvd = 0.5 * float(np.abs(p - q).sum())
        # jensenshannon mengembalikan akar dari JSD (JS distance); kuadratkan untuk JS divergence (basis 2)
        js_dist = float(jensenshannon(p, q, base=2.0))
        js_div = js_dist ** 2
        rows.append(
            {
                "perbandingan": "Antar Client",
                "entitas_1": c1,
                "entitas_2": c2,
                "p_positif_1": round(float(p[1]), 4),
                "p_positif_2": round(float(q[1]), 4),
                "selisih_absolut_tvd": round(tvd, 4),
                "js_distance_base2": round(js_dist, 4),
                "js_divergence_base2": round(js_div, 4),
            }
        )

    # 2. Masing-masing client terhadap referensi global
    for c in CLIENT_NAMES:
        p, q = probs[c], probs["GLOBAL_GABUNGAN"]
        tvd = 0.5 * float(np.abs(p - q).sum())
        js_dist = float(jensenshannon(p, q, base=2.0))
        js_div = js_dist ** 2
        rows.append(
            {
                "perbandingan": "Client vs Global",
                "entitas_1": c,
                "entitas_2": "GLOBAL_GABUNGAN",
                "p_positif_1": round(float(p[1]), 4),
                "p_positif_2": round(float(q[1]), 4),
                "selisih_absolut_tvd": round(tvd, 4),
                "js_distance_base2": round(js_dist, 4),
                "js_divergence_base2": round(js_div, 4),
            }
        )

    return pd.DataFrame(rows)


def main() -> int:
    """Menjalankan seluruh rangkaian EDA Fase 3: 6 gambar & 4 tabel kuantitatif Non-IID."""
    set_seed(SEED)
    sns.set_theme(style="whitegrid", context="notebook")
    logger = setup_logger("eda")

    print("=" * 80)
    print("FASE 3: EXPLORATORY DATA ANALYSIS & BUKTI KUANTITATIF NON-IID")
    print("=" * 80)

    raw_datasets = load_raw_datasets()
    per_client, combined_df = prepare_eda_frames(raw_datasets)

    # 1. Visualisasi (6 gambar PNG 200 dpi di reports/figures/)
    plot_label_skew(per_client)
    plot_missing_pattern(per_client)
    plot_numeric_distributions(per_client)
    plot_categorical_distributions(combined_df)
    plot_boxplots_by_target(combined_df)
    corr_target_df = plot_correlation_heatmaps(per_client)

    # 2. Uji kuantitatif Non-IID (4 tabel CSV di reports/tables/)
    ks_df = compute_non_iid_ks_table(per_client)
    chi2_df = compute_non_iid_chi2_table(combined_df)
    label_dist_df = compute_label_distance_table(per_client)

    save_table(ks_df, "eda_non_iid_ks_numerik.csv")
    save_table(chi2_df, "eda_non_iid_chi2_kategorikal.csv")
    save_table(label_dist_df, "eda_non_iid_label_distance.csv")
    save_table(corr_target_df, "eda_korelasi_dengan_target.csv")

    # 3. Cetak seluruh hasil kuantitatif untuk audit & laporan
    print("\n--- TABEL A: UJI KS DUA SAMPEL ANTAR PASANGAN CLIENT (FITUR NUMERIK) ---")
    print(ks_df.to_string(index=False))

    print("\n--- TABEL B: UJI CHI-SQUARE & CRAMER'S V LINTAS 4 CLIENT (KATEGORIKAL, BINER, TARGET) ---")
    print(chi2_df.to_string(index=False))

    print("\n--- TABEL C: JARAK DISTRIBUSI LABEL BINER (TVD & JENSEN-SHANNON DIVERGENCE) ---")
    print(label_dist_df.to_string(index=False))

    print("\n--- TABEL D: KORELASI SPEARMAN FITUR TERHADAP TARGET PER CLIENT ---")
    print(corr_target_df.to_string(index=False))

    # Ringkasan persentase uji signifikan
    ks_raw_only = ks_df[~ks_df["fitur"].str.contains("nilai > 0")]
    n_ks_sig = int((ks_raw_only["signifikan_alpha_0_05"] == "Ya").sum())
    print(
        f"\nRingkasan KS (5 fitur numerik x 6 pasangan = {len(ks_raw_only)} uji): "
        f"{n_ks_sig}/{len(ks_raw_only)} pasangan berbeda signifikan (Bonferroni p < 0,05)."
    )

    chi2_valid = chi2_df[chi2_df["mode_analisis"] == "nilai_valid_saja"]
    n_chi2_sig = int((chi2_valid["signifikan_alpha_0_05"] == "Ya").sum())
    print(
        f"Ringkasan Chi-Square (nilai valid saja, {len(chi2_valid)} kolom termasuk target): "
        f"{n_chi2_sig}/{len(chi2_valid)} kolom berbeda signifikan (p < 0,05)."
    )

    logger.info("Fase 3 selesai: 6 gambar (200 dpi) dan 4 tabel bukti Non-IID tersimpan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
