"""Konfigurasi terpusat untuk seluruh tahapan proyek Federated Learning Heart Disease.

Semua path menggunakan pathlib relatif terhadap root proyek agar konsisten di
Windows, Linux, macOS, maupun Google Colab.
"""

from pathlib import Path
from typing import Any, Dict, List

# ==============================================================================
# 1. REPRODUKSIBILITAS (SEED)
# ==============================================================================
SEED: int = 42
# Minimal 5 seed untuk repeated stratified split & evaluasi yang stabil (Fase 7-9)
EXPERIMENT_SEEDS: List[int] = [42, 123, 456, 789, 2024]

# ==============================================================================
# 2. STRUKTUR PATH PROYEK
# ==============================================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DATA_DIR: Path = DATASET_DIR / "raw"
CLEAN_DATA_DIR: Path = DATASET_DIR / "clean"
DOCS_DATA_DIR: Path = DATASET_DIR / "docs"

SRC_DIR: Path = PROJECT_ROOT / "src"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
MODELS_DIR: Path = PROJECT_ROOT / "models"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"

APP_DIR: Path = PROJECT_ROOT / "app"
LAPORAN_DIR: Path = PROJECT_ROOT / "laporan"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

ALL_PROJECT_DIRS: List[Path] = [
    RAW_DATA_DIR,
    CLEAN_DATA_DIR,
    DOCS_DATA_DIR,
    SRC_DIR,
    NOTEBOOKS_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    TABLES_DIR,
    APP_DIR,
    LAPORAN_DIR,
    TESTS_DIR,
]

# ==============================================================================
# 3. KONFIGURASI CLIENT FEDERATED, FILE RAW TERVERIFIKASI, & VALIDASI UCI
# ==============================================================================
CLIENT_NAMES: List[str] = [
    "cleveland",
    "hungarian",
    "switzerland",
    "va_long_beach",
]

CLIENT_DISPLAY_NAMES: Dict[str, str] = {
    "cleveland": "Cleveland Clinic Foundation",
    "hungarian": "Hungarian Institute of Cardiology, Budapest",
    "switzerland": "University Hospital, Zurich, Switzerland",
    "va_long_beach": "V.A. Medical Center, Long Beach",
}

# Spesifikasi 4 file mentah versi 14 atribut yang terverifikasi dari arsip UCI.
# Catatan penting untuk client 'hungarian':
# - 'reprocessed.hungarian.data' (pemisah spasi, missing '-9') mempertahankan
#   distribusi kelas asli num 0..4 (188, 37, 26, 28, 15) yang 100% cocok dengan
#   dokumentasi resmi UCI (heart-disease.names).
# - 'processed.hungarian.data' (pemisah koma, missing '?') sudah menggabung
#   kelas 1..4 menjadi 1 (188, 106).
RAW_FILE_SPECS: Dict[str, Dict[str, Any]] = {
    "cleveland": {
        "filename": "processed.cleveland.data",
        "sep": ",",
        "na_values": ["?"],
        "format_note": "CSV tanpa header, pemisah koma, missing ditandai '?'",
    },
    "hungarian": {
        "filename": "reprocessed.hungarian.data",
        "sep": r"\s+",
        "na_values": ["-9", "-9.0"],
        "format_note": "Teks tanpa header, pemisah spasi, missing ditandai '-9' (1 baris spasi kosong di akhir file diabaikan)",
    },
    "switzerland": {
        "filename": "processed.switzerland.data",
        "sep": ",",
        "na_values": ["?"],
        "format_note": "CSV tanpa header, pemisah koma, missing ditandai '?'",
    },
    "va_long_beach": {
        "filename": "processed.va.data",
        "sep": ",",
        "na_values": ["?"],
        "format_note": "CSV tanpa header, pemisah koma, missing ditandai '?'",
    },
}

# Nilai validasi jumlah baris dan distribusi label asli "num" (0..4) dari dokumentasi UCI
EXPECTED_RAW_ROW_COUNTS: Dict[str, int] = {
    "cleveland": 303,
    "hungarian": 294,
    "switzerland": 123,
    "va_long_beach": 200,
}

EXPECTED_NUM_DISTRIBUTION: Dict[str, Dict[int, int]] = {
    "cleveland": {0: 164, 1: 55, 2: 36, 3: 35, 4: 13},
    "hungarian": {0: 188, 1: 37, 2: 26, 3: 28, 4: 15},
    "switzerland": {0: 8, 1: 48, 2: 32, 3: 30, 4: 5},
    "va_long_beach": {0: 51, 1: 56, 2: 41, 3: 42, 4: 10},
}

# ==============================================================================
# 4. DAFTAR KOLOM & PENGELOMPOKAN FITUR AWAL (14 ATRIBUT STANDAR UCI)
# ==============================================================================
RAW_COLUMNS: List[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

RAW_TARGET_COLUMN: str = "num"
TARGET_COLUMN: str = "target"

# 13 fitur standar (dikonfirmasi final pada Fase 6 berdasarkan audit bebas label:
# VIF maks = 1.3618 < 5.0, |r| maks = 0.6813 < 0.80, tidak ada fitur konstan global)
FEATURE_COLUMNS: List[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# Daftar fitur final hasil Fase 6 (dipakai sebagai default pelatihan Fase 7-10)
FINAL_FEATURE_COLUMNS: List[str] = list(FEATURE_COLUMNS)

# Fitur turunan opsional berbasis hipotesis fisiologi kardiovaskular
# (TIDAK masuk model default; khusus diuji lewat ablation study di Fase 9)
OPTIONAL_ENGINEERED_FEATURES: List[str] = [
    "hr_pct_max",  # thalach / (220 - age): kompetensi kronotropik
    "rpp",         # (trestbps * thalach) / 1000: Rate-Pressure Product (beban miokard)
]

# Pengelompokan tipe fitur final (terverifikasi Fase 2, 4, 5, dan 6)
NUMERIC_FEATURES: List[str] = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

BINARY_FEATURES: List[str] = [
    "sex",
    "fbs",
    "exang",
]

CATEGORICAL_FEATURES: List[str] = [
    "cp",
    "restecg",
    "slope",
    "ca",
    "thal",
]

# ==============================================================================
# 5. KONFIGURASI SPLITTING, MODEL, DAN FEDERATED LEARNING DEFAULT
# ==============================================================================
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
MIN_CLASS_COUNT_WARNING: int = 5  # Peringatan jika kelas pada suatu split < 5 sampel

# Arsitektur MLP PyTorch default (input -> 32 -> 16 -> 1)
MLP_HIDDEN_DIMS: List[int] = [32, 16]
MLP_DROPOUT: float = 0.2

# Hyperparameter default pelatihan & simulasi Federated Learning (Fase 8)
DEFAULT_LEARNING_RATE: float = 1e-3
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_LOCAL_EPOCHS: int = 3
DEFAULT_NUM_ROUNDS: int = 30
DEFAULT_EARLY_STOPPING_PATIENCE: int = 5
FEDPROX_MU_GRID: List[float] = [0.0, 0.01, 0.1]

# Standar kualitas visualisasi laporan
FIGURE_DPI: int = 200

# ==============================================================================
# 6. METADATA DATASET, SITASI, DAN DISCLAIMER ETIKA
# ==============================================================================
DATASET_PAGE_URL: str = "https://archive.ics.uci.edu/dataset/45/heart+disease"
DATASET_DOI: str = "https://doi.org/10.24432/C52P4X"
DATASET_LICENSE: str = "CC BY 4.0"
DATASET_CITATION: str = (
    "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). "
    "Heart Disease [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C52P4X."
)

PRINCIPAL_INVESTIGATORS: List[str] = [
    "Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest)",
    "William Steinbrunn, M.D. (University Hospital, Zurich)",
    "Matthias Pfisterer, M.D. (University Hospital, Basel)",
    "Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach dan Cleveland Clinic Foundation)",
]

ETHICAL_DISCLAIMER: str = (
    "PERINGATAN ETIKA & MEDIS: Model dan aplikasi ini dibangun menggunakan data "
    "historis era 1980-an semata-mata untuk tujuan pembelajaran dan penelitian "
    "akademik. Hasil prediksi BUKAN merupakan alat diagnosis medis dan tidak "
    "boleh digunakan untuk menggantikan evaluasi tenaga medis profesional."
)
