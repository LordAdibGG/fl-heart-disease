"""Fase 5 (Data Preprocessing): Definisi pipeline prapemrosesan data untuk skenario
Local-only, Centralized, dan Federated Learning (BELUM di-fit pada data UCI asli;
fitting ke data train asli dilakukan setelah splitting pada Fase 7).

Komponen utama:
- FederatedStatsClient: menghitung statistik ringkas lokal (n, sum, sum_sq) tanpa
  pernah mengirimkan data mentah pasien.
- FederatedStatsServer: mengagregasi statistik ringkas lintas client untuk membentuk
  mean dan std global yang secara matematis setara dengan perhitungan terpusat.
- HeartDiseasePreprocessor: pipeline imputasi (median numerik, modus biner, kategori
  'missing' untuk kategorikal), kolom indikator missing, one-hot encoding dengan
  daftar kategori TETAP lintas client, standardisasi numerik, serta serialisasi joblib.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
)
from src.utils import set_seed, setup_logger

# Daftar kategori TETAP lintas semua client (berdasarkan kamus data resmi UCI)
# Kategori "missing" disertakan agar dimensi one-hot selalu identik di semua client
# sekaligus aman terhadap nilai kosong saat inferensi aplikasi Streamlit (Fase 10).
FIXED_CATEGORICAL_VALUES: Dict[str, List[str]] = {
    "cp": ["1", "2", "3", "4", "missing"],
    "restecg": ["0", "1", "2", "missing"],
    "slope": ["1", "2", "3", "missing"],
    "ca": ["0", "1", "2", "3", "missing"],
    "thal": ["3", "6", "7", "missing"],
}

# Kolom numerik & biner yang memiliki missing substansial di minimal satu institusi
# (fitur kategorikal sudah memiliki kolom indikator implisit berupa kategori "*_missing")
DEFAULT_MISSING_INDICATOR_FEATURES: List[str] = [
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "fbs",
    "exang",
]


@dataclass
class NumericSummaryStats:
    """Statistik ringkas sisi client yang aman dikirim ke server (tanpa data mentah)."""

    client_name: str
    counts: Dict[str, int]
    sums: Dict[str, float]
    sum_sqs: Dict[str, float]


@dataclass
class GlobalNumericParams:
    """Parameter standardisasi numerik global hasil agregasi di sisi server."""

    means: Dict[str, float]
    stds: Dict[str, float]
    total_counts: Dict[str, int]


class FederatedStatsClient:
    """Komponen sisi CLIENT: hanya menghitung statistik ringkas (n, sum, sum_sq)
    dari data TRAIN lokal pada nilai valid (non-NaN).
    """

    def __init__(self, client_name: str, numeric_features: Sequence[str] = NUMERIC_FEATURES) -> None:
        self.client_name = client_name
        self.numeric_features = list(numeric_features)

    def compute_local_numeric_stats(self, df_train: pd.DataFrame) -> NumericSummaryStats:
        """Menghitung (n, jumlah, jumlah kuadrat) per fitur numerik dari data train lokal."""
        counts: Dict[str, int] = {}
        sums: Dict[str, float] = {}
        sum_sqs: Dict[str, float] = {}

        for col in self.numeric_features:
            values = pd.to_numeric(df_train[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            counts[col] = int(values.size)
            sums[col] = float(np.sum(values)) if values.size > 0 else 0.0
            sum_sqs[col] = float(np.sum(values ** 2)) if values.size > 0 else 0.0

        return NumericSummaryStats(
            client_name=self.client_name,
            counts=counts,
            sums=sums,
            sum_sqs=sum_sqs,
        )


class FederatedStatsServer:
    """Komponen sisi SERVER: mengagregasi statistik ringkas (n, sum, sum_sq) dari seluruh
    client menjadi mean dan std global tanpa pernah menerima data mentah pasien.
    """

    def __init__(
        self,
        numeric_features: Sequence[str] = NUMERIC_FEATURES,
        min_std: float = 1e-8,
    ) -> None:
        self.numeric_features = list(numeric_features)
        self.min_std = min_std

    def aggregate_numeric_stats(
        self,
        client_summaries: Sequence[NumericSummaryStats],
    ) -> GlobalNumericParams:
        """Menghitung mean dan std populasi (ddof=0) global lewat agregasi statistik ringkas."""
        if not client_summaries:
            raise ValueError("Daftar statistik ringkas client tidak boleh kosong.")

        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        total_counts: Dict[str, int] = {}

        for col in self.numeric_features:
            total_n = sum(summary.counts[col] for summary in client_summaries)
            total_sum = sum(summary.sums[col] for summary in client_summaries)
            total_sum_sq = sum(summary.sum_sqs[col] for summary in client_summaries)

            total_counts[col] = int(total_n)
            if total_n == 0:
                means[col] = 0.0
                stds[col] = 1.0
            else:
                mean_val = total_sum / total_n
                # Guard non-negatif terhadap kesalahan pembulatan floating-point kecil
                variance = max((total_sum_sq / total_n) - (mean_val ** 2), 0.0)
                std_val = float(np.sqrt(variance))
                means[col] = float(mean_val)
                stds[col] = std_val if std_val >= self.min_std else 1.0

        return GlobalNumericParams(means=means, stds=stds, total_counts=total_counts)


class HeartDiseasePreprocessor:
    """Pipeline prapemrosesan tabular untuk model MLP PyTorch yang dapat disimpan (joblib).

    Alur transformasi:
    1. Kolom indikator missing (0/1) untuk fitur numerik & biner yang sering kosong.
    2. Imputasi numerik: median data train lokal (fallback mean global federated jika
       fitur 100% kosong di client, misal 'chol' pada Switzerland; fallback 0.0 pada Local-only).
    3. Standardisasi numerik (z-score): memakai statistik global federated (skenario C)
       atau statistik lokal/train sendiri (skenario A/B).
    4. Fitur biner: imputasi modus train lokal (fallback 0.0).
    5. Fitur kategorikal: NaN -> kategori 'missing', lalu one-hot encoding dengan daftar
       kategori TETAP lintas seluruh client.
    """

    def __init__(
        self,
        numeric_features: Sequence[str] = NUMERIC_FEATURES,
        binary_features: Sequence[str] = BINARY_FEATURES,
        categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
        missing_indicator_features: Sequence[str] = DEFAULT_MISSING_INDICATOR_FEATURES,
        fixed_categories: Optional[Dict[str, List[str]]] = None,
        min_std: float = 1e-8,
    ) -> None:
        self.numeric_features: List[str] = list(numeric_features)
        self.binary_features: List[str] = list(binary_features)
        self.categorical_features: List[str] = list(categorical_features)
        self.missing_indicator_features: List[str] = [
            col for col in missing_indicator_features
            if col in self.numeric_features or col in self.binary_features
        ]
        self.fixed_categories: Dict[str, List[str]] = (
            {k: list(v) for k, v in fixed_categories.items()}
            if fixed_categories is not None
            else {k: list(FIXED_CATEGORICAL_VALUES[k]) for k in self.categorical_features}
        )
        self.min_std: float = min_std

        # Parameter hasil fitting (hanya dari data TRAIN)
        self.numeric_medians_: Dict[str, float] = {}
        self.binary_modes_: Dict[str, float] = {}
        self.scaler_means_: Dict[str, float] = {}
        self.scaler_stds_: Dict[str, float] = {}
        self.scaling_mode_: str = "unfitted"
        self.feature_names_out_: List[str] = []
        self.is_fitted_: bool = False

    def _build_output_feature_names(self) -> List[str]:
        """Menyusun urutan nama fitur keluaran yang deterministik dan identik lintas client."""
        names: List[str] = []
        names.extend(self.numeric_features)
        names.extend([f"{col}_missing" for col in self.missing_indicator_features])
        names.extend(self.binary_features)
        for col in self.categorical_features:
            for cat in self.fixed_categories[col]:
                names.append(f"{col}_{cat}")
        return names

    def _fit_imputers_from_train(
        self,
        df_train: pd.DataFrame,
        fallback_numeric_means: Optional[Dict[str, float]] = None,
    ) -> None:
        """Mem-fit median numerik dan modus biner HANYA dari data train yang diberikan."""
        self.numeric_medians_ = {}
        for col in self.numeric_features:
            s = pd.to_numeric(df_train[col], errors="coerce").dropna()
            if len(s) > 0:
                self.numeric_medians_[col] = float(s.median())
            elif fallback_numeric_means is not None and col in fallback_numeric_means:
                # Kasus fitur 100% kosong di satu client (misal chol di Switzerland pada FL)
                self.numeric_medians_[col] = float(fallback_numeric_means[col])
            else:
                self.numeric_medians_[col] = 0.0

        self.binary_modes_ = {}
        for col in self.binary_features:
            s = pd.to_numeric(df_train[col], errors="coerce").dropna()
            if len(s) > 0:
                modes = s.mode()
                self.binary_modes_[col] = float(modes.iloc[0]) if len(modes) > 0 else 0.0
            else:
                self.binary_modes_[col] = 0.0

    def fit_local(self, df_train: pd.DataFrame) -> "HeartDiseasePreprocessor":
        """Fit imputer dan scaler hanya dari df_train lokal (untuk Local-only / Centralized)."""
        stats_client = FederatedStatsClient("local", self.numeric_features)
        local_summary = stats_client.compute_local_numeric_stats(df_train)
        local_params = FederatedStatsServer(self.numeric_features, self.min_std).aggregate_numeric_stats(
            [local_summary]
        )

        self._fit_imputers_from_train(df_train, fallback_numeric_means=local_params.means)
        self.scaler_means_ = dict(local_params.means)
        self.scaler_stds_ = dict(local_params.stds)
        self.scaling_mode_ = "local"
        self.feature_names_out_ = self._build_output_feature_names()
        self.is_fitted_ = True
        return self

    def fit_with_global_stats(
        self,
        df_train: pd.DataFrame,
        global_params: GlobalNumericParams,
    ) -> "HeartDiseasePreprocessor":
        """Fit imputer secara lokal pada df_train client, sementara standardisasi numerik
        memakai mean & std global hasil agregasi federated server.
        """
        self._fit_imputers_from_train(df_train, fallback_numeric_means=global_params.means)
        self.scaler_means_ = {col: float(global_params.means[col]) for col in self.numeric_features}
        self.scaler_stds_ = {col: float(global_params.stds[col]) for col in self.numeric_features}
        self.scaling_mode_ = "federated_global"
        self.feature_names_out_ = self._build_output_feature_names()
        self.is_fitted_ = True
        return self

    @classmethod
    def from_global_stats_only(
        cls,
        global_params: GlobalNumericParams,
        numeric_features: Sequence[str] = NUMERIC_FEATURES,
        binary_features: Sequence[str] = BINARY_FEATURES,
        categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
        missing_indicator_features: Sequence[str] = DEFAULT_MISSING_INDICATOR_FEATURES,
        fixed_categories: Optional[Dict[str, List[str]]] = None,
    ) -> "HeartDiseasePreprocessor":
        """Membuat preprocessor inferensi global (untuk deployment Streamlit Fase 10)
        murni dari statistik ringkas global tanpa menyentuh data mentah pasien.
        """
        obj = cls(
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            missing_indicator_features=missing_indicator_features,
            fixed_categories=fixed_categories,
        )
        obj.numeric_medians_ = {col: float(global_params.means[col]) for col in obj.numeric_features}
        obj.binary_modes_ = {col: 0.0 for col in obj.binary_features}
        obj.scaler_means_ = {col: float(global_params.means[col]) for col in obj.numeric_features}
        obj.scaler_stds_ = {col: float(global_params.stds[col]) for col in obj.numeric_features}
        obj.scaling_mode_ = "federated_global_inference"
        obj.feature_names_out_ = obj._build_output_feature_names()
        obj.is_fitted_ = True
        return obj

    def _encode_category_token(self, value: object, allowed_cats: Sequence[str]) -> str:
        """Mengonversi nilai kategorikal menjadi token string valid atau 'missing'."""
        if pd.isna(value):
            return "missing"
        try:
            fval = float(value)
            token = str(int(round(fval))) if fval.is_integer() else str(fval)
        except (TypeError, ValueError):
            token = str(value).strip()
        return token if token in allowed_cats else "missing"

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Mengubah DataFrame input menjadi array float32 siap masuk ke MLP PyTorch."""
        if not self.is_fitted_:
            raise RuntimeError("Preprocessor belum di-fit. Panggil fit_local() atau fit_with_global_stats() terlebih dahulu.")

        n_rows = len(df)
        blocks: List[np.ndarray] = []

        # 1. Fitur numerik: imputasi median lokal/fallback -> standardisasi z-score
        for col in self.numeric_features:
            raw_series = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            filled = np.where(np.isnan(raw_series), self.numeric_medians_[col], raw_series)
            scaled = (filled - self.scaler_means_[col]) / self.scaler_stds_[col]
            blocks.append(scaled.reshape(n_rows, 1))

        # 2. Kolom indikator missing (0.0 = ada nilai, 1.0 = missing)
        for col in self.missing_indicator_features:
            raw_series = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            miss_flag = np.isnan(raw_series).astype(np.float64)
            blocks.append(miss_flag.reshape(n_rows, 1))

        # 3. Fitur biner: imputasi modus lokal (0.0/1.0)
        for col in self.binary_features:
            raw_series = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            filled = np.where(np.isnan(raw_series), self.binary_modes_[col], raw_series)
            blocks.append(filled.reshape(n_rows, 1))

        # 4. Fitur kategorikal: one-hot encoding dengan daftar kategori TETAP
        for col in self.categorical_features:
            allowed_cats = self.fixed_categories[col]
            n_cats = len(allowed_cats)
            cat_to_idx = {cat: idx for idx, cat in enumerate(allowed_cats)}
            ohe = np.zeros((n_rows, n_cats), dtype=np.float64)
            for row_idx, val in enumerate(df[col].tolist()):
                token = self._encode_category_token(val, allowed_cats)
                ohe[row_idx, cat_to_idx[token]] = 1.0
            blocks.append(ohe)

        X = np.hstack(blocks).astype(np.float32)
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("Output transformasi masih mengandung NaN atau Inf!")
        return X

    def get_feature_names_out(self) -> List[str]:
        """Mengembalikan daftar nama kolom hasil transformasi."""
        if not self.is_fitted_:
            return self._build_output_feature_names()
        return list(self.feature_names_out_)

    def save(self, filepath: Path) -> Path:
        """Menyimpan objek preprocessor ter-fit dengan joblib untuk inferensi (Fase 10)."""
        if not self.is_fitted_:
            raise RuntimeError("Tidak dapat menyimpan preprocessor yang belum di-fit.")
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target_path)
        return target_path

    @classmethod
    def load(cls, filepath: Path) -> "HeartDiseasePreprocessor":
        """Memuat kembali objek preprocessor yang disimpan dengan joblib."""
        loaded = joblib.load(Path(filepath))
        if not isinstance(loaded, cls):
            raise TypeError(f"Objek yang dimuat bukan instance {cls.__name__}.")
        return loaded


def fit_federated_preprocessors(
    train_dfs_by_client: Dict[str, pd.DataFrame],
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    binary_features: Sequence[str] = BINARY_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    missing_indicator_features: Sequence[str] = DEFAULT_MISSING_INDICATOR_FEATURES,
    fixed_categories: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, HeartDiseasePreprocessor], GlobalNumericParams, HeartDiseasePreprocessor]:
    """Orkestrasi prapemrosesan federated yang mematuhi isolasi data mentah:
    1) Tiap client menghitung statistik ringkas (n, sum, sum_sq) pada data TRAIN lokal.
    2) Server mengagregasi statistik ringkas menjadi GlobalNumericParams (mean, std).
    3) Tiap client membentuk preprocessor lokal dengan standardisasi global.
    4) Server juga membentuk satu global_inference_preprocessor untuk deployment.
    """
    client_summaries: List[NumericSummaryStats] = []
    for client_name, df_train in train_dfs_by_client.items():
        stats_client = FederatedStatsClient(client_name, numeric_features=numeric_features)
        client_summaries.append(stats_client.compute_local_numeric_stats(df_train))

    server = FederatedStatsServer(numeric_features=numeric_features)
    global_params = server.aggregate_numeric_stats(client_summaries)

    client_preprocessors: Dict[str, HeartDiseasePreprocessor] = {}
    for client_name, df_train in train_dfs_by_client.items():
        prep = HeartDiseasePreprocessor(
            numeric_features=numeric_features,
            binary_features=binary_features,
            categorical_features=categorical_features,
            missing_indicator_features=missing_indicator_features,
            fixed_categories=fixed_categories,
        )
        prep.fit_with_global_stats(df_train, global_params)
        client_preprocessors[client_name] = prep

    global_inference_prep = HeartDiseasePreprocessor.from_global_stats_only(
        global_params=global_params,
        numeric_features=numeric_features,
        binary_features=binary_features,
        categorical_features=categorical_features,
        missing_indicator_features=missing_indicator_features,
        fixed_categories=fixed_categories,
    )

    return client_preprocessors, global_params, global_inference_prep


def run_dummy_sanity_tests() -> int:
    """Menguji seluruh mekanisme preprocessing pada data DUMMY sintetis kecil
    (TIDAK menyentuh data UCI asli demi mematuhi aturan anti-data leakage Fase 5).
    """
    import tempfile

    set_seed(SEED)
    logger = setup_logger("preprocessing_test")

    print("=" * 80)
    print("FASE 5: UJI SANITY PIPELINE PREPROCESSING PADA DATA DUMMY SINTETIS")
    print("=" * 80)

    # Buat 3 client dummy kecil yang mensimulasikan kondisi nyata (termasuk chol 100% NaN di client_3)
    dummy_clients: Dict[str, pd.DataFrame] = {
        "dummy_rs_a": pd.DataFrame(
            {
                "age": [60.0, 50.0, 45.0, 65.0],
                "sex": [1.0, 0.0, 1.0, 1.0],
                "cp": [1.0, 2.0, 3.0, 4.0],
                "trestbps": [140.0, 120.0, 130.0, 150.0],
                "chol": [240.0, 210.0, 260.0, 230.0],
                "fbs": [1.0, 0.0, 0.0, 1.0],
                "restecg": [0.0, 2.0, 0.0, 2.0],
                "thalach": [150.0, 165.0, 170.0, 130.0],
                "exang": [0.0, 0.0, 0.0, 1.0],
                "oldpeak": [1.2, 0.0, 0.5, 2.4],
                "slope": [1.0, 2.0, 1.0, 3.0],
                "ca": [0.0, 1.0, 2.0, 3.0],
                "thal": [3.0, 6.0, 7.0, 3.0],
            }
        ),
        "dummy_rs_b": pd.DataFrame(
            {
                "age": [42.0, 48.0, 52.0],
                "sex": [0.0, 1.0, 1.0],
                "cp": [2.0, 4.0, 4.0],
                "trestbps": [125.0, np.nan, 135.0],
                "chol": [200.0, 280.0, np.nan],
                "fbs": [0.0, np.nan, 0.0],
                "restecg": [1.0, 0.0, np.nan],
                "thalach": [140.0, 120.0, np.nan],
                "exang": [0.0, 1.0, np.nan],
                "oldpeak": [0.0, 1.5, np.nan],
                "slope": [np.nan, 2.0, np.nan],
                "ca": [np.nan, np.nan, np.nan],
                "thal": [np.nan, 7.0, np.nan],
            }
        ),
        "dummy_rs_c_no_chol": pd.DataFrame(
            {
                "age": [58.0, 62.0, 55.0],
                "sex": [1.0, 1.0, 1.0],
                "cp": [4.0, 4.0, 3.0],
                "trestbps": [110.0, 130.0, 120.0],
                "chol": [np.nan, np.nan, np.nan],  # Meniru Switzerland (100% NaN)
                "fbs": [np.nan, np.nan, 1.0],
                "restecg": [0.0, 1.0, 0.0],
                "thalach": [115.0, 125.0, 135.0],
                "exang": [1.0, 1.0, 0.0],
                "oldpeak": [-0.5, 1.0, 0.2],
                "slope": [1.0, 2.0, np.nan],
                "ca": [np.nan, 1.0, np.nan],
                "thal": [6.0, np.nan, 7.0],
            }
        ),
    }

    # 1. Jalankan orkestrasi federated pada data dummy
    client_preps, global_params, global_inf_prep = fit_federated_preprocessors(dummy_clients)

    # 2. UJI 1: Verifikasi kesetaraan matematis agregasi (n, sum, sum_sq) vs gabungan langsung
    pooled_dummy = pd.concat(dummy_clients.values(), ignore_index=True)
    print("\n--- Uji 1: Verifikasi Statistik Global Federated vs Perhitungan Gabungan Langsung ---")
    for col in NUMERIC_FEATURES:
        vals = pooled_dummy[col].dropna().to_numpy(dtype=np.float64)
        exact_mean = float(np.mean(vals))
        exact_std = float(np.std(vals, ddof=0))
        fed_mean = global_params.means[col]
        fed_std = global_params.stds[col]
        assert np.isclose(fed_mean, exact_mean, atol=1e-10), f"Mean {col} tidak cocok!"
        assert np.isclose(fed_std, exact_std, atol=1e-10), f"Std {col} tidak cocok!"
        print(
            f"  [OK] {col:<10} | n={global_params.total_counts[col]:2d} | "
            f"Fed(mean={fed_mean:7.3f}, std={fed_std:6.3f}) == Exact(mean={exact_mean:7.3f}, std={exact_std:6.3f})"
        )

    # 3. UJI 2: Verifikasi dimensi & urutan fitur identik lintas client serta bebas NaN/Inf
    print("\n--- Uji 2: Konsistensi Dimensi Output Lintas Client & Kasus 100% Missing ---")
    feature_names = global_inf_prep.get_feature_names_out()
    expected_dim = len(feature_names)
    for cname, df_c in dummy_clients.items():
        X_c = client_preps[cname].transform(df_c)
        assert X_c.shape == (len(df_c), expected_dim), f"Dimensi {cname} tidak konsisten!"
        assert client_preps[cname].get_feature_names_out() == feature_names
        assert not np.isnan(X_c).any() and not np.isinf(X_c).any()
        print(f"  [OK] {cname:<20} -> output shape={X_c.shape}, dtype={X_c.dtype}, NaN=0")

    # 4. UJI 3: Kasus khusus chol 100% NaN di dummy_rs_c_no_chol
    X_c3 = client_preps["dummy_rs_c_no_chol"].transform(dummy_clients["dummy_rs_c_no_chol"])
    chol_idx = feature_names.index("chol")
    chol_miss_idx = feature_names.index("chol_missing")
    assert np.allclose(X_c3[:, chol_idx], 0.0, atol=1e-6), "Nilai z-score chol 100% NaN harus 0.0!"
    assert np.allclose(X_c3[:, chol_miss_idx], 1.0, atol=1e-6), "Indikator chol_missing harus 1.0!"
    print(
        f"  [OK] Kasus 100% missing chol di dummy_rs_c_no_chol: "
        f"z-score={X_c3[:, chol_idx].tolist()}, chol_missing={X_c3[:, chol_miss_idx].tolist()}"
    )

    # 5. UJI 4: Bandingkan ilustrasi standardisasi per-client vs global federated pada 1 nilai age=55
    local_prep_a = HeartDiseasePreprocessor().fit_local(dummy_clients["dummy_rs_a"])
    local_prep_b = HeartDiseasePreprocessor().fit_local(dummy_clients["dummy_rs_b"])
    sample_row = dummy_clients["dummy_rs_a"].iloc[[0]].copy()
    sample_row.loc[:, "age"] = 55.0
    sample_row.loc[:, "ca"] = np.nan
    sample_row.loc[:, "thal"] = np.nan

    age_idx = feature_names.index("age")
    z_local_a = float(local_prep_a.transform(sample_row)[0, age_idx])
    z_local_b = float(local_prep_b.transform(sample_row)[0, age_idx])
    z_fed_a = float(client_preps["dummy_rs_a"].transform(sample_row)[0, age_idx])
    z_fed_b = float(client_preps["dummy_rs_b"].transform(sample_row)[0, age_idx])
    assert np.isclose(z_fed_a, z_fed_b, atol=1e-6), "Skor z federated untuk nilai sama harus konsisten!"
    print("\n--- Uji 3: Ilustrasi Trade-off Standardisasi Per-Client vs Global Federated (age = 55) ---")
    print(f"  Standardisasi lokal     -> RS A: z={z_local_a:+.4f} vs RS B: z={z_local_b:+.4f} (BERBEDA makna!)")
    print(f"  Standardisasi federated -> RS A: z={z_fed_a:+.4f} vs RS B: z={z_fed_b:+.4f} (KONSISTEN!)")

    # 6. UJI 5: Serialisasi joblib & inferensi 1 baris (simulasi Streamlit Fase 10)
    print("\n--- Uji 4: Serialisasi joblib & Inferensi 1 Baris (ca=NaN, thal=NaN) ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "dummy_preprocessor.joblib"
        global_inf_prep.save(save_path)
        reloaded = HeartDiseasePreprocessor.load(save_path)
        out_before = global_inf_prep.transform(sample_row)
        out_after = reloaded.transform(sample_row)
        assert np.array_equal(out_before, out_after), "Hasil transform berubah setelah save/load joblib!"
        ca_miss_val = float(out_after[0, feature_names.index("ca_missing")])
        thal_miss_val = float(out_after[0, feature_names.index("thal_missing")])
        assert ca_miss_val == 1.0 and thal_miss_val == 1.0
        print(
            f"  [OK] joblib save/load identik persis | output 1 baris shape={out_after.shape} | "
            f"ca_missing={ca_miss_val:.0f}, thal_missing={thal_miss_val:.0f}"
        )

    print(f"\nDimensi input final untuk 13 fitur standar: {expected_dim} kolom.")
    print(f"Daftar kolom keluaran ({expected_dim}): {feature_names}")
    logger.info("Seluruh uji sanity Fase 5 pada data dummy LULUS tanpa menyentuh data UCI asli.")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_dummy_sanity_tests())
