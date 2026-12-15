"""Smoke test (Fase 10) untuk memverifikasi modul inferensi, validasi input,
penanganan opsi 'Tidak tahu' (NaN), reproduksibilitas prediksi, dan simulasi FL singkat.

Jalankan dengan:
    pytest -v tests/test_inference.py
"""

import pytest
import torch

from src.config import CLIENT_NAMES, MODELS_DIR, SEED
from src.federated import FederatedClient, FederatedServer
from src.inference import (
    AVAILABLE_MODELS,
    predict_all_models_comparison,
    predict_single_patient,
    validate_patient_input,
)

SAMPLE_VALID_PATIENT = {
    "age": 58,
    "sex": 1,
    "cp": 4,
    "trestbps": 140,
    "chol": 240,
    "fbs": 0,
    "restecg": 1,
    "thalach": 130,
    "exang": 1,
    "oldpeak": 1.8,
    "slope": 2,
    "ca": 1,
    "thal": 7,
}


def test_all_saved_models_predict_valid_probability() -> None:
    """Seluruh 7 model tersimpan harus dapat dimuat dan menghasilkan probabilitas [0, 1]."""
    for model_key in AVAILABLE_MODELS:
        res = predict_single_patient(SAMPLE_VALID_PATIENT, model_key=model_key)
        assert 0.0 <= res["probability"] <= 1.0, f"Probabilitas di luar [0,1] untuk {model_key}"
        assert res["predicted_label"] in (0, 1)
        assert "BUKAN merupakan alat diagnosis medis" in res["disclaimer"]


def test_unknown_missing_options_handled_cleanly() -> None:
    """Opsi 'Tidak tahu' (None) pada fitur yang sering kosong (ca, thal, slope, fbs, chol) harus valid."""
    patient_with_unknowns = dict(SAMPLE_VALID_PATIENT)
    patient_with_unknowns.update(
        {
            "ca": None,
            "thal": None,
            "slope": None,
            "fbs": None,
            "chol": None,
        }
    )
    errors = validate_patient_input(patient_with_unknowns)
    assert errors == [], f"Seharusnya valid dengan opsi 'Tidak tahu', malah muncul error: {errors}"

    res = predict_single_patient(patient_with_unknowns, model_key="fedavg")
    assert 0.0 <= res["probability"] <= 1.0
    assert res["predicted_label"] in (0, 1)


def test_invalid_inputs_rejected_with_clear_messages() -> None:
    """Input di luar rentang fisiologis atau kode kategori salah harus ditolak dengan ValueError."""
    bad_patient = dict(SAMPLE_VALID_PATIENT)
    bad_patient.update(
        {
            "age": 5,         # < 18
            "trestbps": 0,    # mustahil fisiologis
            "chol": 0,        # mustahil fisiologis
            "cp": 9,          # di luar 1..4
            "thal": 99,       # di luar {3, 6, 7}
        }
    )
    errors = validate_patient_input(bad_patient)
    assert len(errors) >= 5, f"Seharusnya minimal 5 pesan error, ditemukan: {errors}"

    with pytest.raises(ValueError, match="Input tidak valid"):
        predict_single_patient(bad_patient, model_key="fedavg")


def test_prediction_is_deterministic() -> None:
    """Dua pemanggilan prediksi dengan input identik harus menghasilkan probabilitas persis sama."""
    res1 = predict_single_patient(SAMPLE_VALID_PATIENT, model_key="fedavg")
    res2 = predict_single_patient(SAMPLE_VALID_PATIENT, model_key="fedavg")
    assert res1["probability"] == res2["probability"]
    assert res1["predicted_label"] == res2["predicted_label"]


def test_all_models_comparison_table() -> None:
    """Tabel perbandingan seluruh model harus mengembalikan 7 baris dengan kolom lengkap."""
    df = predict_all_models_comparison(SAMPLE_VALID_PATIENT)
    assert len(df) == len(AVAILABLE_MODELS)
    assert "Probabilitas Positif (%)" in df.columns


def test_short_federated_simulation_smoke() -> None:
    """Smoke test simulasi FedAvg singkat (2 ronde) yang dipakai Tab 2 Streamlit."""
    torch.set_num_threads(1)
    pt = torch.load(MODELS_DIR / "preprocessed_seed42.pt", map_location="cpu", weights_only=False)
    clients = [
        FederatedClient(
            client_id=cid,
            X_train=pt["federated"][cid]["X_train"].numpy(),
            y_train=pt["federated"][cid]["y_train"].numpy(),
            X_val=pt["federated"][cid]["X_val"].numpy(),
            y_val=pt["federated"][cid]["y_val"].numpy(),
            input_dim=int(pt["input_dim"]),
        )
        for cid in CLIENT_NAMES
    ]
    server = FederatedServer(clients=clients, input_dim=int(pt["input_dim"]), seed=SEED)
    res = server.run_training(rounds=2, local_epochs=1, lr=0.005, batch_size=16, mu=0.0, patience=0)
    assert res["rounds_executed"] == 2
    assert len(res["history"]) == 2
    assert res["communication_total"]["total_bytes"] == 2 * 2 * server.num_parameters * 4 * 4
