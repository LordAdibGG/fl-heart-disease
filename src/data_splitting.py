"""Fase 7 (Data Splitting & Fitting Pipeline Anti-Leakage):
- Stratified train/val/test split (70/15/15) per client pada SEED = 42 serta skema
  repeated stratified split pada 5 seed (42, 123, 456, 789, 2024).
- Peringatan otomatis bila terdapat kelas pada split mana pun dengan < 5 sampel
  (khususnya kelas 0 pada client Switzerland).
- Setelah split: fitting pipeline prapemrosesan Fase 5 HANYA pada data TRAIN
  (statistik global lewat agregasi federated untuk skenario C, lokal untuk A,
  train gabungan untuk B), transformasi val & test, serta definisi Global Val & Global Test.
- Uji anti-leakage ketat menggunakan assert dan penyimpanan tensor PyTorch (.pt)
  serta preprocessor (.joblib).
"""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CLIENT_DISPLAY_NAMES,
    CLIENT_NAMES,
    EXPERIMENT_SEEDS,
    FINAL_FEATURE_COLUMNS,
    MIN_CLASS_COUNT_WARNING,
    MODELS_DIR,
    NUMERIC_FEATURES,
    OPTIONAL_ENGINEERED_FEATURES,
    SEED,
    TARGET_COLUMN,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.data_cleaning import load_clean_datasets
from src.feature_selection import add_engineered_features
from src.preprocessing import (
    DEFAULT_MISSING_INDICATOR_FEATURES,
    GlobalNumericParams,
    HeartDiseasePreprocessor,
    fit_federated_preprocessors,
)
from src.utils import save_table, set_seed, setup_logger


def stratified_split_indices(
    y: np.ndarray,
    seed: int = SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Membagi indeks satu client menjadi train/val/test secara stratified (70/15/15)."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Jumlah train_ratio + val_ratio + test_ratio harus 1.0.")

    indices = np.arange(len(y))
    temp_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        stratify=y,
        random_state=seed,
    )

    test_rel_ratio = test_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=test_rel_ratio,
        stratify=y[temp_idx],
        random_state=seed + 1,
    )

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def verify_anti_leakage(
    split_indices: Dict[str, Dict[str, np.ndarray]],
    clean_datasets: Dict[str, pd.DataFrame],
    fed_global_params: GlobalNumericParams,
    local_preprocessors: Dict[str, HeartDiseasePreprocessor],
    numeric_cols: Sequence[str],
) -> None:
    """Menguji aturan anti-data leakage dengan assert yang ketat:
    1) Indeks train, val, dan test di setiap client saling lepas (disjoint) dan lengkap.
    2) Mean & std global federated cocok 100% dengan nilai valid pada data TRAIN saja.
    3) Mean & std global federated tidak dihitung dari gabungan train+val+test (penuh).
    4) Scaler & median lokal tiap client cocok 100% dengan data TRAIN client itu saja.
    """
    train_frames: List[pd.DataFrame] = []
    full_frames: List[pd.DataFrame] = []

    for client in CLIENT_NAMES:
        df = clean_datasets[client]
        idx_tr = split_indices[client]["train"]
        idx_va = split_indices[client]["val"]
        idx_te = split_indices[client]["test"]

        set_tr, set_va, set_te = set(idx_tr.tolist()), set(idx_va.tolist()), set(idx_te.tolist())
        assert set_tr.isdisjoint(set_va), f"LEAKAGE: train dan val bertumpuk pada {client}!"
        assert set_tr.isdisjoint(set_te), f"LEAKAGE: train dan test bertumpuk pada {client}!"
        assert set_va.isdisjoint(set_te), f"LEAKAGE: val dan test bertumpuk pada {client}!"
        assert len(set_tr | set_va | set_te) == len(df), f"Indeks split tidak lengkap pada {client}!"

        df_tr = df.iloc[idx_tr]
        train_frames.append(df_tr)
        full_frames.append(df)

        # Cek scaler & median lokal cocok 100% dengan TRAIN client terkait saja
        lprep = local_preprocessors[client]
        for col in numeric_cols:
            vals_tr = pd.to_numeric(df_tr[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if vals_tr.size > 0:
                assert np.isclose(lprep.numeric_medians_[col], float(np.median(vals_tr)), atol=1e-10)
                assert np.isclose(lprep.scaler_means_[col], float(np.mean(vals_tr)), atol=1e-10)
                expected_std = float(np.std(vals_tr, ddof=0))
                expected_std = expected_std if expected_std >= lprep.min_std else 1.0
                assert np.isclose(lprep.scaler_stds_[col], expected_std, atol=1e-10)

    # Cek statistik global federated cocok 100% dengan TRAIN saja, dan berbeda dari FULL (train+val+test)
    pooled_train = pd.concat(train_frames, ignore_index=True)
    pooled_full = pd.concat(full_frames, ignore_index=True)
    diff_from_full_count = 0

    for col in numeric_cols:
        vals_tr = pd.to_numeric(pooled_train[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        vals_full = pd.to_numeric(pooled_full[col], errors="coerce").dropna().to_numpy(dtype=np.float64)

        assert fed_global_params.total_counts[col] == int(vals_tr.size), (
            f"LEAKAGE: jumlah observasi scaler federated {col} != jumlah train valid!"
        )
        assert np.isclose(fed_global_params.means[col], float(np.mean(vals_tr)), atol=1e-10), (
            f"LEAKAGE: mean federated {col} tidak cocok dengan mean TRAIN saja!"
        )
        assert np.isclose(fed_global_params.stds[col], float(np.std(vals_tr, ddof=0)), atol=1e-10), (
            f"LEAKAGE: std federated {col} tidak cocok dengan std TRAIN saja!"
        )
        if not np.isclose(fed_global_params.means[col], float(np.mean(vals_full)), atol=1e-6):
            diff_from_full_count += 1

    assert diff_from_full_count >= 1, "Peringatan: mean train identik dengan mean full di seluruh kolom!"


def prepare_split_bundle(
    clean_datasets: Dict[str, pd.DataFrame],
    seed: int = SEED,
    use_engineered_features: bool = False,
) -> Dict[str, Any]:
    """Menjalankan split 70/15/15 per client untuk satu seed dan melakukan fitting
    pipeline prapemrosesan (setelah split!) untuk ketiga skenario:
    - 'federated'   : Skenario C (FedAvg / FedProx) — standardisasi global federated
    - 'local'       : Skenario A (Local-only) — standardisasi lokal per client
    - 'centralized' : Skenario B (Centralized upper bound) — standardisasi train gabungan

    Juga mendefinisikan global_val (gabungan val semua client) dan global_test
    (gabungan test semua client).
    """
    set_seed(seed)

    # Siapkan salinan dataset + fitur opsional (jika diaktifkan pada ablation Fase 9)
    working_datasets: Dict[str, pd.DataFrame] = {}
    if use_engineered_features:
        numeric_cols = list(NUMERIC_FEATURES) + list(OPTIONAL_ENGINEERED_FEATURES)
        miss_ind_cols = list(DEFAULT_MISSING_INDICATOR_FEATURES) + list(OPTIONAL_ENGINEERED_FEATURES)
        for client in CLIENT_NAMES:
            working_datasets[client] = add_engineered_features(clean_datasets[client])
    else:
        numeric_cols = list(NUMERIC_FEATURES)
        miss_ind_cols = list(DEFAULT_MISSING_INDICATOR_FEATURES)
        for client in CLIENT_NAMES:
            working_datasets[client] = clean_datasets[client].copy()

    # 1. Stratified split 70/15/15 per client
    split_indices: Dict[str, Dict[str, np.ndarray]] = {}
    train_dfs: Dict[str, pd.DataFrame] = {}
    val_dfs: Dict[str, pd.DataFrame] = {}
    test_dfs: Dict[str, pd.DataFrame] = {}

    for client in CLIENT_NAMES:
        df = working_datasets[client]
        y_all = df[TARGET_COLUMN].to_numpy(dtype=np.int64)
        idx_tr, idx_va, idx_te = stratified_split_indices(y_all, seed=seed)
        split_indices[client] = {"train": idx_tr, "val": idx_va, "test": idx_te}
        train_dfs[client] = df.iloc[idx_tr].reset_index(drop=True)
        val_dfs[client] = df.iloc[idx_va].reset_index(drop=True)
        test_dfs[client] = df.iloc[idx_te].reset_index(drop=True)

    # 2. Fitting pipeline SETELAH split (HANYA dari TRAIN)
    # 2a. Skenario C: Federated (agregasi statistik ringkas n, sum, sum_sq)
    fed_client_preps, fed_global_params, fed_inference_prep = fit_federated_preprocessors(
        train_dfs_by_client=train_dfs,
        numeric_features=numeric_cols,
        binary_features=BINARY_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        missing_indicator_features=miss_ind_cols,
    )

    # 2b. Skenario A: Local-only (fit terpisah per client)
    local_preps: Dict[str, HeartDiseasePreprocessor] = {}
    for client in CLIENT_NAMES:
        lprep = HeartDiseasePreprocessor(
            numeric_features=numeric_cols,
            binary_features=BINARY_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            missing_indicator_features=miss_ind_cols,
        )
        lprep.fit_local(train_dfs[client])
        local_preps[client] = lprep

    # 2c. Skenario B: Centralized (upper bound, melanggar privasi — fit pada train gabungan)
    central_train_df = pd.concat([train_dfs[c] for c in CLIENT_NAMES], ignore_index=True)
    central_prep = HeartDiseasePreprocessor(
        numeric_features=numeric_cols,
        binary_features=BINARY_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        missing_indicator_features=miss_ind_cols,
    )
    central_prep.fit_local(central_train_df)

    # 3. Uji anti-leakage ketat dengan assert
    verify_anti_leakage(
        split_indices=split_indices,
        clean_datasets=working_datasets,
        fed_global_params=fed_global_params,
        local_preprocessors=local_preps,
        numeric_cols=numeric_cols,
    )

    # 4. Transformasi train, val, test untuk ketiga skenario
    federated_data: Dict[str, Dict[str, np.ndarray]] = {}
    local_data: Dict[str, Dict[str, np.ndarray]] = {}
    central_per_client: Dict[str, Dict[str, np.ndarray]] = {}

    for client in CLIENT_NAMES:
        y_tr = train_dfs[client][TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True)
        y_va = val_dfs[client][TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True)
        y_te = test_dfs[client][TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True)

        federated_data[client] = {
            "X_train": fed_client_preps[client].transform(train_dfs[client]),
            "y_train": y_tr,
            "X_val": fed_client_preps[client].transform(val_dfs[client]),
            "y_val": y_va,
            "X_test": fed_client_preps[client].transform(test_dfs[client]),
            "y_test": y_te,
        }

        local_data[client] = {
            "X_train": local_preps[client].transform(train_dfs[client]),
            "y_train": y_tr,
            "X_val": local_preps[client].transform(val_dfs[client]),
            "y_val": y_va,
            "X_test": local_preps[client].transform(test_dfs[client]),
            "y_test": y_te,
        }

        central_per_client[client] = {
            "X_train": central_prep.transform(train_dfs[client]),
            "y_train": y_tr,
            "X_val": central_prep.transform(val_dfs[client]),
            "y_val": y_va,
            "X_test": central_prep.transform(test_dfs[client]),
            "y_test": y_te,
        }

    # 5. Definisi Global Validation (gabungan val semua client) & Global Test (gabungan test semua client)
    fed_global_val = {
        "X": np.vstack([federated_data[c]["X_val"] for c in CLIENT_NAMES]),
        "y": np.concatenate([federated_data[c]["y_val"] for c in CLIENT_NAMES]),
        "client_ids": np.concatenate([[c] * len(federated_data[c]["y_val"]) for c in CLIENT_NAMES]),
    }
    fed_global_test = {
        "X": np.vstack([federated_data[c]["X_test"] for c in CLIENT_NAMES]),
        "y": np.concatenate([federated_data[c]["y_test"] for c in CLIENT_NAMES]),
        "client_ids": np.concatenate([[c] * len(federated_data[c]["y_test"]) for c in CLIENT_NAMES]),
    }

    central_global = {
        "X_train": np.vstack([central_per_client[c]["X_train"] for c in CLIENT_NAMES]),
        "y_train": np.concatenate([central_per_client[c]["y_train"] for c in CLIENT_NAMES]),
        "X_val": np.vstack([central_per_client[c]["X_val"] for c in CLIENT_NAMES]),
        "y_val": np.concatenate([central_per_client[c]["y_val"] for c in CLIENT_NAMES]),
        "X_test": np.vstack([central_per_client[c]["X_test"] for c in CLIENT_NAMES]),
        "y_test": np.concatenate([central_per_client[c]["y_test"] for c in CLIENT_NAMES]),
        "per_client": central_per_client,
    }

    feature_names = fed_inference_prep.get_feature_names_out()
    input_dim = len(feature_names)

    # Uji sanity dimensi konsisten & bebas NaN
    for client in CLIENT_NAMES:
        for split_key in ("X_train", "X_val", "X_test"):
            assert federated_data[client][split_key].shape[1] == input_dim
            assert local_data[client][split_key].shape[1] == input_dim
            assert central_per_client[client][split_key].shape[1] == input_dim
            assert not np.isnan(federated_data[client][split_key]).any()
            assert not np.isnan(local_data[client][split_key]).any()
            assert not np.isnan(central_per_client[client][split_key]).any()

    return {
        "seed": seed,
        "use_engineered_features": use_engineered_features,
        "input_dim": input_dim,
        "feature_names": feature_names,
        "split_indices": split_indices,
        "federated": federated_data,
        "federated_global_val": fed_global_val,
        "federated_global_test": fed_global_test,
        "local": local_data,
        "centralized": central_global,
        "preprocessors": {
            "federated_clients": fed_client_preps,
            "federated_global_params": fed_global_params,
            "federated_inference": fed_inference_prep,
            "local_clients": local_preps,
            "centralized": central_prep,
        },
    }


def build_split_distribution_table(bundle: Dict[str, Any]) -> pd.DataFrame:
    """Menyusun tabel jumlah per kelas di tiap split & menerapkan peringatan Aturan 7 (< 5 sampel)."""
    rows: List[Dict[str, Any]] = []
    seed = bundle["seed"]

    for client in CLIENT_NAMES:
        for split_name, y_key in (("train", "y_train"), ("val", "y_val"), ("test", "y_test")):
            y = bundle["federated"][client][y_key]
            n_tot = int(len(y))
            n_0 = int((y == 0).sum())
            n_1 = int((y == 1).sum())
            min_cls = min(n_0, n_1)
            warn = min_cls < MIN_CLASS_COUNT_WARNING
            note = (
                f"PERINGATAN (<{MIN_CLASS_COUNT_WARNING} sampel pada kelas minoritas; metrik per-client tidak reliabel pada 1 seed)"
                if warn
                else "Memadai (>=5 sampel per kelas)"
            )
            rows.append(
                {
                    "seed": seed,
                    "client": client,
                    "split": split_name,
                    "n_total": n_tot,
                    "kelas_0": n_0,
                    "kelas_1": n_1,
                    "persen_positif": round(100.0 * n_1 / n_tot, 2),
                    "min_kelas": min_cls,
                    "peringatan_aturan_7": "YA" if warn else "TIDAK",
                    "catatan_reliabilitas": note,
                }
            )

    # Baris Global Train / Global Validation / Global Test (gabungan semua client)
    global_splits = {
        "train": np.concatenate([bundle["federated"][c]["y_train"] for c in CLIENT_NAMES]),
        "val": bundle["federated_global_val"]["y"],
        "test": bundle["federated_global_test"]["y"],
    }
    for split_name, y in global_splits.items():
        n_tot = int(len(y))
        n_0 = int((y == 0).sum())
        n_1 = int((y == 1).sum())
        rows.append(
            {
                "seed": seed,
                "client": "GLOBAL_GABUNGAN",
                "split": split_name,
                "n_total": n_tot,
                "kelas_0": n_0,
                "kelas_1": n_1,
                "persen_positif": round(100.0 * n_1 / n_tot, 2),
                "min_kelas": min(n_0, n_1),
                "peringatan_aturan_7": "TIDAK",
                "catatan_reliabilitas": "Reliabel (gabungan seluruh institusi)",
            }
        )

    return pd.DataFrame(rows)


def save_seed_tensors(bundle: Dict[str, Any], output_path: Path) -> Path:
    """Menyimpan tensor PyTorch hasil transformasi (tanpa menyertakan data mentah) untuk satu seed."""
    payload = {
        "seed": bundle["seed"],
        "input_dim": bundle["input_dim"],
        "feature_names": bundle["feature_names"],
        "federated": {
            c: {
                "X_train": torch.from_numpy(d["X_train"]),
                "y_train": torch.from_numpy(d["y_train"]),
                "X_val": torch.from_numpy(d["X_val"]),
                "y_val": torch.from_numpy(d["y_val"]),
                "X_test": torch.from_numpy(d["X_test"]),
                "y_test": torch.from_numpy(d["y_test"]),
            }
            for c, d in bundle["federated"].items()
        },
        "federated_global_val": {
            "X": torch.from_numpy(bundle["federated_global_val"]["X"]),
            "y": torch.from_numpy(bundle["federated_global_val"]["y"]),
            "client_ids": bundle["federated_global_val"]["client_ids"].tolist(),
        },
        "federated_global_test": {
            "X": torch.from_numpy(bundle["federated_global_test"]["X"]),
            "y": torch.from_numpy(bundle["federated_global_test"]["y"]),
            "client_ids": bundle["federated_global_test"]["client_ids"].tolist(),
        },
        "local": {
            c: {
                "X_train": torch.from_numpy(d["X_train"]),
                "y_train": torch.from_numpy(d["y_train"]),
                "X_val": torch.from_numpy(d["X_val"]),
                "y_val": torch.from_numpy(d["y_val"]),
                "X_test": torch.from_numpy(d["X_test"]),
                "y_test": torch.from_numpy(d["y_test"]),
            }
            for c, d in bundle["local"].items()
        },
        "centralized": {
            "X_train": torch.from_numpy(bundle["centralized"]["X_train"]),
            "y_train": torch.from_numpy(bundle["centralized"]["y_train"]),
            "X_val": torch.from_numpy(bundle["centralized"]["X_val"]),
            "y_val": torch.from_numpy(bundle["centralized"]["y_val"]),
            "X_test": torch.from_numpy(bundle["centralized"]["X_test"]),
            "y_test": torch.from_numpy(bundle["centralized"]["y_test"]),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    return output_path


def main() -> int:
    """Menjalankan Fase 7 untuk seed utama (42) serta repeated split 5 seed."""
    set_seed(SEED)
    logger = setup_logger("data_splitting")

    print("=" * 86)
    print("FASE 7: DATA SPLITTING (70/15/15 STRATIFIED), REPEATED 5 SEED, & FITTING ANTI-LEAKAGE")
    print("=" * 86)

    clean_datasets = load_clean_datasets()

    # 1. Jalankan repeated stratified split untuk seluruh 5 seed dan uji anti-leakage di tiap seed
    all_seed_tables: List[pd.DataFrame] = []
    bundle_seed42: Dict[str, Any] = {}

    for s in EXPERIMENT_SEEDS:
        bundle = prepare_split_bundle(clean_datasets, seed=s, use_engineered_features=False)
        dist_df = build_split_distribution_table(bundle)
        all_seed_tables.append(dist_df)
        if s == SEED:
            bundle_seed42 = bundle
        logger.info("Seed %4d | split & fitting selesai | uji anti-leakage LULUS | input_dim=%d", s, bundle["input_dim"])

    dist_seed42_df = all_seed_tables[0]
    repeated_df = pd.concat(all_seed_tables, ignore_index=True)

    # Ringkasan repeated split lintas 5 seed (memastikan stratifikasi stabil + cek variasi sampel test)
    repeated_summary_df = (
        repeated_df.groupby(["client", "split"], sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_total=("n_total", "first"),
            kelas_0_min=("kelas_0", "min"),
            kelas_0_max=("kelas_0", "max"),
            kelas_1_min=("kelas_1", "min"),
            kelas_1_max=("kelas_1", "max"),
            peringatan_aturan_7=("peringatan_aturan_7", "first"),
        )
        .reset_index()
    )

    # Tabel statistik scaler global federated (HANYA dari TRAIN seed 42)
    gparams: GlobalNumericParams = bundle_seed42["preprocessors"]["federated_global_params"]
    scaler_rows: List[Dict[str, Any]] = []
    for col in NUMERIC_FEATURES:
        scaler_rows.append(
            {
                "fitur_numerik": col,
                "total_n_train_valid": gparams.total_counts[col],
                "mean_global_federated_train": round(gparams.means[col], 4),
                "std_global_federated_train": round(gparams.stds[col], 4),
                "sumber_agregasi": "Agregasi (n, sum, sum_sq) dari TRAIN 4 client (val & test tidak disentuh)",
            }
        )
    scaler_df = pd.DataFrame(scaler_rows)

    # Simpan artefak tensor & preprocessor untuk SEED = 42
    tensor_path = save_seed_tensors(bundle_seed42, MODELS_DIR / "preprocessed_seed42.pt")
    prep_path = bundle_seed42["preprocessors"]["federated_inference"].save(
        MODELS_DIR / "preprocessor_federated_seed42.joblib"
    )
    logger.info("Tensor terproses seed 42 tersimpan: %s", tensor_path)
    logger.info("Preprocessor inferensi federated seed 42 tersimpan: %s", prep_path)

    # Simpan tabel laporan
    save_table(dist_seed42_df, "splitting_class_counts_seed42.csv")
    save_table(repeated_summary_df, "splitting_repeated_5seeds_summary.csv")
    save_table(scaler_df, "splitting_federated_scaler_stats_seed42.csv")

    print("\n--- TABEL 1: DISTRIBUSI KELAS PER CLIENT & SPLIT (SEED = 42, 70/15/15) ---")
    print(
        dist_seed42_df[
            ["client", "split", "n_total", "kelas_0", "kelas_1", "persen_positif", "peringatan_aturan_7"]
        ].to_string(index=False)
    )

    # Tampilkan peringatan eksplisit Aturan 7 bila ada kelas < 5 sampel
    warn_rows = dist_seed42_df[dist_seed42_df["peringatan_aturan_7"] == "YA"]
    if len(warn_rows) > 0:
        print("\n" + "!" * 86)
        print("PERINGATAN EKSPLISIT (ATURAN KERJA NO. 7 — SAMPEL KELAS MINORITAS < 5):")
        for _, r in warn_rows.iterrows():
            print(
                f"  -> Client '{r['client']}' pada split '{r['split']}' hanya memiliki "
                f"{int(r['kelas_0'])} sampel kelas 0 dan {int(r['kelas_1'])} sampel kelas 1 (total {int(r['n_total'])})."
            )
        print(
            "  Implikasi: Specificity dan ROC-AUC per-client untuk Switzerland pada satu split tunggal\n"
            "  tidak reliabel (terlalu sensitif terhadap 1 sampel negatif). Solusi yang diterapkan:\n"
            "  (1) Repeated stratified split pada 5 seed (42, 123, 456, 789, 2024) -> laporkan mean ± std,\n"
            "  (2) Evaluasi utama memakai Global Test gabungan (micro) + rata-rata antar client (macro)\n"
            "      dengan catatan reliabilitas eksplisit untuk Switzerland."
        )
        print("!" * 86)

    print("\n--- TABEL 2: STATISTIK SCALER GLOBAL FEDERATED (TRAIN ONLY, SEED = 42) ---")
    print(scaler_df.to_string(index=False))

    print("\n--- TABEL 3: RINGKASAN REPEATED STRATIFIED SPLIT (5 SEED: 42, 123, 456, 789, 2024) ---")
    print(repeated_summary_df.to_string(index=False))

    # Verifikasi pemuatan ulang tensor dari disk
    loaded_pt = torch.load(tensor_path, weights_only=False)
    assert loaded_pt["input_dim"] == 36
    assert loaded_pt["federated_global_val"]["X"].shape == (len(bundle_seed42["federated_global_val"]["y"]), 36)
    assert loaded_pt["federated_global_test"]["X"].shape == (len(bundle_seed42["federated_global_test"]["y"]), 36)
    print(
        f"\n[OK] Fase 7 selesai: 5/5 seed lolos uji anti-leakage | input_dim={loaded_pt['input_dim']} | "
        f"Global Val={tuple(loaded_pt['federated_global_val']['X'].shape)} | "
        f"Global Test={tuple(loaded_pt['federated_global_test']['X'].shape)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
