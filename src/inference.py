"""Modul inferensi terpusat untuk aplikasi Streamlit (Fase 10) dan smoke test.

Menangani:
- Validasi ketat input 13 fitur pasien dengan pesan kesalahan bahasa Indonesia yang jelas.
- Pemuatan bobot model PyTorch (.pt) dan preprocessor (.joblib) yang sudah dilatih di Fase 8.
- Prediksi probabilitas & label biner untuk satu pasien pada model pilihan maupun perbandingan lintas model.
"""

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.config import (
    ETHICAL_DISCLAIMER,
    FINAL_FEATURE_COLUMNS,
    MODELS_DIR,
)
from src.models import HeartDiseaseMLP, predict_proba_numpy
from src.preprocessing import HeartDiseasePreprocessor

# Pemetaan pilihan model yang tersedia untuk inferensi (hasil pelatihan SEED = 42, Fase 8)
AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "fedavg": {
        "label": "Global FedAvg (Default — Privasi Terjaga)",
        "model_path": MODELS_DIR / "fedavg_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_federated_seed42.joblib",
        "note": "Model global hasil agregasi FedAvg dari 4 institusi medis tanpa menggabungkan data mentah.",
    },
    "fedprox_mu0.01": {
        "label": "Global FedProx (μ = 0,01 — Regularisasi Non-IID)",
        "model_path": MODELS_DIR / "fedprox_mu0.01_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_federated_seed42.joblib",
        "note": "Model global FedProx (μ=0,01) dengan ROC-AUC & spesifisitas global lebih tinggi di antara model FL.",
    },
    "centralized": {
        "label": "Centralized (Batas Atas — Melanggar Privasi)",
        "model_path": MODELS_DIR / "centralized_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_centralized_seed42.joblib",
        "note": "Hanya sebagai pembanding batas atas teoretis (melatih dari gabungan data mentah 4 RS).",
    },
    "local_cleveland": {
        "label": "Local-only: Cleveland Clinic Foundation",
        "model_path": MODELS_DIR / "local_cleveland_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_local_cleveland_seed42.joblib",
        "note": "Model dilatih hanya dari data lokal Cleveland (n_train = 212).",
    },
    "local_hungarian": {
        "label": "Local-only: Hungarian Institute of Cardiology",
        "model_path": MODELS_DIR / "local_hungarian_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_local_hungarian_seed42.joblib",
        "note": "Model dilatih hanya dari data lokal Hungarian (n_train = 205).",
    },
    "local_switzerland": {
        "label": "Local-only: University Hospital Zurich (Switzerland)",
        "model_path": MODELS_DIR / "local_switzerland_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_local_switzerland_seed42.joblib",
        "note": "PERHATIAN: dilatih pada data lokal dengan 93% kelas positif & hanya 6 sampel negatif.",
    },
    "local_va_long_beach": {
        "label": "Local-only: V.A. Medical Center Long Beach",
        "model_path": MODELS_DIR / "local_va_long_beach_best.pt",
        "preprocessor_path": MODELS_DIR / "preprocessor_local_va_long_beach_seed42.joblib",
        "note": "Model dilatih hanya dari data lokal VA Long Beach (n_train = 139, missing rate tinggi).",
    },
}

# Rentang fisiologis & kode kategori valid untuk validasi input inferensi
NUMERIC_VALID_RANGES: Dict[str, Tuple[float, float, str]] = {
    "age": (18.0, 120.0, "Usia pasien harus berada antara 18 hingga 120 tahun."),
    "trestbps": (50.0, 300.0, "Tekanan darah sistolik istirahat (trestbps) harus antara 50 hingga 300 mm Hg (tidak boleh 0)."),
    "chol": (50.0, 800.0, "Kolesterol serum (chol) harus antara 50 hingga 800 mg/dl (pilih 'Tidak tahu' jika belum diperiksa, bukan 0)."),
    "thalach": (40.0, 250.0, "Denyut jantung maksimum (thalach) harus antara 40 hingga 250 bpm."),
    "oldpeak": (-5.0, 10.0, "Depresi segmen ST (oldpeak) harus antara -5,0 hingga 10,0 mm."),
}

DISCRETE_VALID_CODES: Dict[str, Tuple[List[int], str]] = {
    "sex": ([0, 1], "Jenis kelamin (sex) harus 0 (Perempuan) atau 1 (Laki-laki)."),
    "cp": ([1, 2, 3, 4], "Tipe nyeri dada (cp) harus bernilai 1, 2, 3, atau 4."),
    "fbs": ([0, 1], "Gula darah puasa >120 mg/dl (fbs) harus 0 (Tidak), 1 (Ya), atau kosong ('Tidak tahu')."),
    "restecg": ([0, 1, 2], "Hasil EKG istirahat (restecg) harus bernilai 0, 1, atau 2."),
    "exang": ([0, 1], "Angina akibat latihan (exang) harus 0 (Tidak) atau 1 (Ya)."),
    "slope": ([1, 2, 3], "Kemiringan segmen ST (slope) harus bernilai 1, 2, 3, atau kosong ('Tidak tahu')."),
    "ca": ([0, 1, 2, 3], "Jumlah pembuluh fluoroskopi (ca) harus 0, 1, 2, 3, atau kosong ('Tidak tahu')."),
    "thal": ([3, 6, 7], "Hasil tes talium (thal) harus 3, 6, 7, atau kosong ('Tidak tahu')."),
}

REQUIRED_NON_NULL_FEATURES: List[str] = ["age", "sex", "cp"]


def _is_missing(value: Any) -> bool:
    """Memeriksa apakah sebuah nilai input dianggap kosong/tidak diketahui."""
    if value is None:
        return True
    if isinstance(value, str) and value.strip().lower() in ("", "nan", "none", "tidak tahu", "?"):
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def validate_patient_input(record: Dict[str, Any]) -> List[str]:
    """Memvalidasi 13 fitur pasien dan mengembalikan daftar pesan error (kosong jika valid)."""
    errors: List[str] = []

    for col in FINAL_FEATURE_COLUMNS:
        if col not in record:
            errors.append(f"Kolom fitur '{col}' tidak ditemukan pada data input.")
            continue

        val = record[col]
        if _is_missing(val):
            if col in REQUIRED_NON_NULL_FEATURES:
                errors.append(f"Fitur wajib '{col}' tidak boleh kosong.")
            continue

        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"Nilai fitur '{col}' ({val!r}) harus berupa angka valid.")
            continue

        if np.isnan(fval) or np.isinf(fval):
            errors.append(f"Nilai fitur '{col}' tidak valid (NaN/Inf).")
            continue

        if col in NUMERIC_VALID_RANGES:
            low, high, msg = NUMERIC_VALID_RANGES[col]
            if fval < low or fval > high:
                errors.append(f"{msg} (Nilai dimasukkan: {fval}).")
        elif col in DISCRETE_VALID_CODES:
            allowed, msg = DISCRETE_VALID_CODES[col]
            if not fval.is_integer() or int(round(fval)) not in allowed:
                errors.append(f"{msg} (Nilai dimasukkan: {val}).")

    return errors


def load_inference_artifacts(
    model_key: str = "fedavg",
) -> Tuple[HeartDiseaseMLP, HeartDiseasePreprocessor, Dict[str, Any]]:
    """Memuat model PyTorch dan preprocessor joblib tersimpan tanpa melakukan training."""
    if model_key not in AVAILABLE_MODELS:
        raise ValueError(
            f"Kunci model '{model_key}' tidak dikenal. Pilihan valid: {list(AVAILABLE_MODELS.keys())}."
        )

    spec = AVAILABLE_MODELS[model_key]
    model_path = Path(spec["model_path"])
    prep_path = Path(spec["preprocessor_path"])

    if not model_path.exists():
        raise FileNotFoundError(
            f"Berkas model tidak ditemukan: {model_path}. Jalankan 'python -m src.train_all' terlebih dahulu."
        )
    if not prep_path.exists():
        raise FileNotFoundError(
            f"Berkas preprocessor tidak ditemukan: {prep_path}. Jalankan 'python -m src.train_all' terlebih dahulu."
        )

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model = HeartDiseaseMLP(input_dim=int(ckpt["input_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preprocessor = HeartDiseasePreprocessor.load(prep_path)
    return model, preprocessor, spec


def _normalize_record_to_df(record: Dict[str, Any]) -> pd.DataFrame:
    """Mengonversi dictionary 1 pasien tervalidasi menjadi DataFrame 1 baris."""
    cleaned: Dict[str, float] = {}
    for col in FINAL_FEATURE_COLUMNS:
        val = record[col]
        cleaned[col] = np.nan if _is_missing(val) else float(val)
    return pd.DataFrame([cleaned], columns=FINAL_FEATURE_COLUMNS)


def predict_single_patient(
    record: Dict[str, Any],
    model_key: str = "fedavg",
    threshold: float = 0.5,
    loaded_artifacts: Tuple[HeartDiseaseMLP, HeartDiseasePreprocessor, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Menjalankan validasi dan prediksi probabilitas + kelas untuk satu pasien."""
    errors = validate_patient_input(record)
    if errors:
        raise ValueError("Input tidak valid:\n- " + "\n- ".join(errors))

    if loaded_artifacts is None:
        model, preprocessor, spec = load_inference_artifacts(model_key)
    else:
        model, preprocessor, spec = loaded_artifacts

    df_one = _normalize_record_to_df(record)
    X_one = preprocessor.transform(df_one)
    prob = float(predict_proba_numpy(model, X_one)[0])
    pred_label = int(prob >= threshold)

    if prob < 0.35:
        risk_level = "Rendah"
    elif prob < 0.65:
        risk_level = "Sedang / Perbatasan"
    else:
        risk_level = "Tinggi"

    label_text = (
        "Kelas 1 — Terindikasi Adanya Penyakit Jantung"
        if pred_label == 1
        else "Kelas 0 — Tidak Terindikasi Penyakit Jantung"
    )

    return {
        "model_key": model_key,
        "model_label": spec["label"],
        "model_note": spec["note"],
        "probability": prob,
        "predicted_label": pred_label,
        "label_text": label_text,
        "risk_level": risk_level,
        "threshold": float(threshold),
        "disclaimer": ETHICAL_DISCLAIMER,
    }


def predict_all_models_comparison(
    record: Dict[str, Any],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Membandingkan hasil prediksi seluruh model tersimpan pada satu pasien yang sama."""
    errors = validate_patient_input(record)
    if errors:
        raise ValueError("Input tidak valid:\n- " + "\n- ".join(errors))

    rows: List[Dict[str, Any]] = []
    for key in AVAILABLE_MODELS:
        res = predict_single_patient(record, model_key=key, threshold=threshold)
        rows.append(
            {
                "Model": res["model_label"],
                "Probabilitas Positif (%)": round(res["probability"] * 100.0, 2),
                "Prediksi Kelas": "1 (Ada Indikasi)" if res["predicted_label"] == 1 else "0 (Tidak Terindikasi)",
                "Kategori Risiko": res["risk_level"],
            }
        )
    return pd.DataFrame(rows)
