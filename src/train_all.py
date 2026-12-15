"""Fase 8 (Model Training):
- Tuning hyperparameter HANYA pada Validation (grid kecil terdokumentasi) untuk
  FedAvg dan Centralized dengan early stopping (data TEST sama sekali tidak disentuh).
- Pelatihan penuh seluruh skenario pada 5 seed (42, 123, 456, 789, 2024):
  A) Local-only (4 model terpisah per institusi)
  B) Centralized (data train digabung — HANYA sebagai batas atas/baseline; melanggar privasi)
  C) Federated Learning FedAvg (mu = 0.0)
  D) Federated Learning FedProx (mu = 0.01 dan mu = 0.1)
- Penyimpanan seluruh checkpoint bobot model terbaik ke models/, riwayat per ronde &
  ringkasan validation ke reports/tables/, serta perhitungan biaya komunikasi.
"""

from collections import OrderedDict
import copy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import (
    CLIENT_NAMES,
    EXPERIMENT_SEEDS,
    MODELS_DIR,
    SEED,
)
from src.data_cleaning import load_clean_datasets
from src.data_splitting import prepare_split_bundle
from src.federated import FederatedClient, FederatedServer
from src.models import (
    HeartDiseaseMLP,
    compute_pos_weight,
    count_parameters,
    evaluate_model_on_array,
)
from src.utils import save_json, save_table, set_seed, setup_logger

# Grid tuning kecil dan terdokumentasi (dijalankan HANYA pada Validation seed 42)
TUNING_LOCAL_EPOCHS_GRID: List[int] = [1, 3, 5]
TUNING_LR_GRID: List[float] = [1e-3, 5e-3]
TUNING_BATCH_SIZE_GRID: List[int] = [16, 32]
MAX_FL_ROUNDS: int = 40
FL_EARLY_STOP_PATIENCE: int = 8

MAX_SINGLE_MODEL_EPOCHS: int = 120
SINGLE_EARLY_STOP_PATIENCE: int = 12


def train_single_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    epochs: int = MAX_SINGLE_MODEL_EPOCHS,
    lr: float = 1e-3,
    batch_size: int = 32,
    patience: int = SINGLE_EARLY_STOP_PATIENCE,
    min_delta: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Melatih satu model MLP PyTorch (untuk Skenario A Local-only atau Skenario B Centralized)
    menggunakan BCEWithLogitsLoss dengan pos_weight dari data TRAIN dan early stopping di VAL.
    """
    set_seed(seed)
    model = HeartDiseaseMLP(input_dim=input_dim)
    pos_weight = compute_pos_weight(y_train)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr_tensor = torch.from_numpy(np.asarray(X_train, dtype=np.float32).copy())
    y_tr_tensor = torch.from_numpy(np.asarray(y_train, dtype=np.float32).copy())
    n_train = len(y_tr_tensor)
    effective_bs = min(int(batch_size), n_train)

    generator = torch.Generator()
    generator.manual_seed(seed)

    best_val_loss = float("inf")
    best_epoch = 0
    best_weights = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
    best_metrics: Dict[str, float] = {}
    no_improve = 0
    history: List[Dict[str, Any]] = []

    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n_train, generator=generator)
        tr_loss_sum = 0.0
        tr_count = 0
        for start in range(0, n_train, effective_bs):
            batch_idx = perm[start : start + effective_bs]
            xb = X_tr_tensor[batch_idx]
            yb = y_tr_tensor[batch_idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(yb)
            tr_count += len(yb)

        mean_tr_loss = tr_loss_sum / max(tr_count, 1)
        val_m = evaluate_model_on_array(model, X_val, y_val, pos_weight=None)

        row = {
            "epoch": ep,
            "train_loss": mean_tr_loss,
            "val_loss": val_m["loss"],
            "val_acc": val_m["accuracy"],
            "val_f1": val_m["f1"],
            "val_roc_auc": val_m["roc_auc"],
            "val_recall": val_m["recall"],
            "val_specificity": val_m["specificity"],
        }
        history.append(row)

        if val_m["loss"] < best_val_loss - min_delta:
            best_val_loss = val_m["loss"]
            best_epoch = ep
            best_weights = OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())
            best_metrics = dict(val_m)
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    model.load_state_dict(best_weights)
    return {
        "best_weights": best_weights,
        "best_epoch": best_epoch,
        "epochs_executed": len(history),
        "best_val_loss": best_val_loss,
        "best_metrics": best_metrics,
        "pos_weight": float(pos_weight.item()),
        "history": history,
    }


def build_federated_clients_from_bundle(bundle: Dict[str, Any]) -> List[FederatedClient]:
    """Membentuk 4 objek FederatedClient terisolasi dari paket split satu seed."""
    clients: List[FederatedClient] = []
    for cid in CLIENT_NAMES:
        d = bundle["federated"][cid]
        clients.append(
            FederatedClient(
                client_id=cid,
                X_train=d["X_train"],
                y_train=d["y_train"],
                X_val=d["X_val"],
                y_val=d["y_val"],
                input_dim=bundle["input_dim"],
            )
        )
    return clients


def run_validation_hyperparameter_tuning(
    bundle_seed42: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Menjalankan grid search kecil HANYA pada Validation (SEED = 42) untuk FedAvg dan Centralized."""
    logger = setup_logger("tuning")
    tuning_rows: List[Dict[str, Any]] = []

    # 1. Grid search FedAvg (3 x 2 x 2 = 12 kombinasi)
    best_fl_cfg: Dict[str, Any] = {}
    best_fl_val_loss = float("inf")

    for local_ep in TUNING_LOCAL_EPOCHS_GRID:
        for lr in TUNING_LR_GRID:
            for bs in TUNING_BATCH_SIZE_GRID:
                clients = build_federated_clients_from_bundle(bundle_seed42)
                server = FederatedServer(clients=clients, input_dim=bundle_seed42["input_dim"], seed=SEED)
                res = server.run_training(
                    rounds=MAX_FL_ROUNDS,
                    local_epochs=local_ep,
                    lr=lr,
                    batch_size=bs,
                    mu=0.0,
                    patience=FL_EARLY_STOP_PATIENCE,
                )
                bm = res["best_metrics"]
                tuning_rows.append(
                    {
                        "skenario": "FedAvg",
                        "local_epochs": local_ep,
                        "lr": lr,
                        "batch_size": bs,
                        "best_round_or_epoch": res["best_round"],
                        "executed_rounds_or_epochs": res["rounds_executed"],
                        "global_val_loss": round(res["best_val_loss"], 4),
                        "global_val_acc": round(bm["global_val_acc"], 4),
                        "global_val_f1": round(bm["global_val_f1"], 4),
                        "global_val_roc_auc": round(bm["global_val_roc_auc"], 4),
                        "comm_total_kb": res["communication_total"]["total_kb"],
                    }
                )
                if res["best_val_loss"] < best_fl_val_loss:
                    best_fl_val_loss = res["best_val_loss"]
                    best_fl_cfg = {
                        "local_epochs": local_ep,
                        "lr": lr,
                        "batch_size": bs,
                        "max_rounds": MAX_FL_ROUNDS,
                        "patience": FL_EARLY_STOP_PATIENCE,
                        "best_val_loss": round(res["best_val_loss"], 4),
                        "best_round_seed42": res["best_round"],
                    }

    logger.info(
        "Best FedAvg (Val seed 42): local_epochs=%d, lr=%g, batch_size=%d -> val_loss=%.4f (round=%d)",
        best_fl_cfg["local_epochs"],
        best_fl_cfg["lr"],
        best_fl_cfg["batch_size"],
        best_fl_cfg["best_val_loss"],
        best_fl_cfg["best_round_seed42"],
    )

    # 2. Grid search Centralized (2 x 2 = 4 kombinasi) pada Validation seed 42
    best_cen_cfg: Dict[str, Any] = {}
    best_cen_val_loss = float("inf")
    c_data = bundle_seed42["centralized"]

    for lr in TUNING_LR_GRID:
        for bs in TUNING_BATCH_SIZE_GRID:
            res = train_single_mlp(
                X_train=c_data["X_train"],
                y_train=c_data["y_train"],
                X_val=c_data["X_val"],
                y_val=c_data["y_val"],
                input_dim=bundle_seed42["input_dim"],
                epochs=MAX_SINGLE_MODEL_EPOCHS,
                lr=lr,
                batch_size=bs,
                patience=SINGLE_EARLY_STOP_PATIENCE,
                seed=SEED,
            )
            bm = res["best_metrics"]
            tuning_rows.append(
                {
                    "skenario": "Centralized",
                    "local_epochs": 1,
                    "lr": lr,
                    "batch_size": bs,
                    "best_round_or_epoch": res["best_epoch"],
                    "executed_rounds_or_epochs": res["epochs_executed"],
                    "global_val_loss": round(res["best_val_loss"], 4),
                    "global_val_acc": round(bm["accuracy"], 4),
                    "global_val_f1": round(bm["f1"], 4),
                    "global_val_roc_auc": round(bm["roc_auc"], 4),
                    "comm_total_kb": 0.0,
                }
            )
            if res["best_val_loss"] < best_cen_val_loss:
                best_cen_val_loss = res["best_val_loss"]
                best_cen_cfg = {
                    "lr": lr,
                    "batch_size": bs,
                    "max_epochs": MAX_SINGLE_MODEL_EPOCHS,
                    "patience": SINGLE_EARLY_STOP_PATIENCE,
                    "best_val_loss": round(res["best_val_loss"], 4),
                    "best_epoch_seed42": res["best_epoch"],
                }

    logger.info(
        "Best Centralized (Val seed 42): lr=%g, batch_size=%d -> val_loss=%.4f (epoch=%d)",
        best_cen_cfg["lr"],
        best_cen_cfg["batch_size"],
        best_cen_cfg["best_val_loss"],
        best_cen_cfg["best_epoch_seed42"],
    )

    tuning_df = pd.DataFrame(tuning_rows)
    return best_fl_cfg, best_cen_cfg, tuning_df


def save_checkpoint(
    weights: OrderedDict,
    input_dim: int,
    metadata: Dict[str, Any],
    filepath: Path,
) -> Path:
    """Menyimpan state_dict model PyTorch beserta metadata arsitektur & pelatihan."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_dim": int(input_dim),
        "state_dict": weights,
        "metadata": metadata,
    }
    torch.save(payload, filepath)
    return filepath


def main() -> int:
    """Menjalankan seluruh alur pelatihan Fase 8 (tuning Val + training 5 seed semua skenario)."""
    torch.set_num_threads(1)  # Mencegah overhead OpenMP thread contention pada MLP tabular kecil di CPU
    set_seed(SEED)
    logger = setup_logger("train_all")

    print("=" * 88)
    print("FASE 8: MODEL TRAINING (LOCAL-ONLY, CENTRALIZED, FEDAVG, & FEDPROX — 5 SEED)")
    print("CATATAN ANTI-LEAKAGE: DATA TEST TIDAK DISENTUH SAMA SEKALI PADA FASE INI.")
    print("=" * 88)

    clean_datasets = load_clean_datasets()

    # 1. Tuning Hyperparameter HANYA pada Validation (SEED = 42)
    bundle_seed42 = prepare_split_bundle(clean_datasets, seed=SEED, use_engineered_features=False)
    best_fl_cfg, best_cen_cfg, tuning_df = run_validation_hyperparameter_tuning(bundle_seed42)
    save_table(tuning_df, "training_tuning_grid_val.csv")

    # Simpan konfigurasi terbaik hasil tuning validation
    save_json(
        {
            "selection_criterion": "Global Validation Loss terendah pada SEED=42 (data test tidak disentuh)",
            "fedavg_best": best_fl_cfg,
            "centralized_best": best_cen_cfg,
            "local_only_used": {
                "lr": best_cen_cfg["lr"],
                "batch_size": best_cen_cfg["batch_size"],
                "max_epochs": MAX_SINGLE_MODEL_EPOCHS,
                "patience": SINGLE_EARLY_STOP_PATIENCE,
            },
            "fedprox_mu_values": [0.01, 0.1],
            "seeds": EXPERIMENT_SEEDS,
        },
        MODELS_DIR / "best_hyperparams.json",
    )

    # 2. Pelatihan Penuh untuk 5 Seed pada seluruh skenario
    fedavg_history_rows: List[Dict[str, Any]] = []
    fedprox_history_rows: List[Dict[str, Any]] = []
    central_history_rows: List[Dict[str, Any]] = []
    val_summary_rows: List[Dict[str, Any]] = []
    comm_rows: List[Dict[str, Any]] = []

    for seed in EXPERIMENT_SEEDS:
        logger.info("=== Melatih semua skenario untuk SEED = %d ===", seed)
        bundle = bundle_seed42 if seed == SEED else prepare_split_bundle(clean_datasets, seed=seed)
        input_dim = bundle["input_dim"]
        seed_dir = MODELS_DIR / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        # Simpan preprocessor untuk seed 42 (dipakai juga oleh Streamlit di Fase 10)
        if seed == SEED:
            bundle["preprocessors"]["federated_inference"].save(MODELS_DIR / "preprocessor_federated_seed42.joblib")
            bundle["preprocessors"]["centralized"].save(MODELS_DIR / "preprocessor_centralized_seed42.joblib")
            for cid in CLIENT_NAMES:
                bundle["preprocessors"]["local_clients"][cid].save(
                    MODELS_DIR / f"preprocessor_local_{cid}_seed42.joblib"
                )

        # ----- SKENARIO A: LOCAL-ONLY (4 model terpisah) -----
        local_val_probs_all: List[np.ndarray] = []
        local_val_y_all: List[np.ndarray] = []
        local_val_losses: List[float] = []
        local_val_f1s: List[float] = []
        local_val_aucs: List[float] = []

        for idx, cid in enumerate(CLIENT_NAMES):
            ld = bundle["local"][cid]
            l_res = train_single_mlp(
                X_train=ld["X_train"],
                y_train=ld["y_train"],
                X_val=ld["X_val"],
                y_val=ld["y_val"],
                input_dim=input_dim,
                epochs=MAX_SINGLE_MODEL_EPOCHS,
                lr=best_cen_cfg["lr"],
                batch_size=best_cen_cfg["batch_size"],
                patience=SINGLE_EARLY_STOP_PATIENCE,
                seed=seed * 100 + idx,
            )
            save_checkpoint(
                weights=l_res["best_weights"],
                input_dim=input_dim,
                metadata={
                    "scenario": "local_only",
                    "client": cid,
                    "seed": seed,
                    "best_epoch": l_res["best_epoch"],
                    "pos_weight": l_res["pos_weight"],
                },
                filepath=seed_dir / f"local_{cid}_best.pt",
            )
            if seed == SEED:
                save_checkpoint(
                    weights=l_res["best_weights"],
                    input_dim=input_dim,
                    metadata={"scenario": "local_only", "client": cid, "seed": seed},
                    filepath=MODELS_DIR / f"local_{cid}_best.pt",
                )

            # Evaluasi val lokal
            tmp_m = HeartDiseaseMLP(input_dim)
            tmp_m.load_state_dict(l_res["best_weights"])
            tmp_m.eval()
            with torch.no_grad():
                probs = torch.sigmoid(tmp_m(torch.from_numpy(ld["X_val"]))).numpy()
            local_val_probs_all.append(probs)
            local_val_y_all.append(ld["y_val"])
            local_val_losses.append(l_res["best_val_loss"])
            local_val_f1s.append(l_res["best_metrics"]["f1"])
            if not np.isnan(l_res["best_metrics"]["roc_auc"]):
                local_val_aucs.append(l_res["best_metrics"]["roc_auc"])

        # Agregat val Local-only (tiap client dievaluasi dengan model lokalnya sendiri)
        from src.models import compute_binary_metrics

        local_micro_val = compute_binary_metrics(
            np.concatenate(local_val_y_all),
            np.concatenate(local_val_probs_all),
        )
        val_summary_rows.append(
            {
                "seed": seed,
                "skenario": "Local-only",
                "mu": np.nan,
                "best_round_or_epoch": np.nan,
                "rounds_or_epochs_exec": np.nan,
                "global_val_loss": round(float(np.mean(local_val_losses)), 4),
                "global_val_acc": round(local_micro_val["accuracy"], 4),
                "global_val_f1": round(local_micro_val["f1"], 4),
                "global_val_roc_auc": round(local_micro_val["roc_auc"], 4),
                "macro_val_f1": round(float(np.mean(local_val_f1s)), 4),
                "comm_total_kb": 0.0,
            }
        )

        # ----- SKENARIO B: CENTRALIZED (Batas Atas / Melanggar Privasi) -----
        cd = bundle["centralized"]
        c_res = train_single_mlp(
            X_train=cd["X_train"],
            y_train=cd["y_train"],
            X_val=cd["X_val"],
            y_val=cd["y_val"],
            input_dim=input_dim,
            epochs=MAX_SINGLE_MODEL_EPOCHS,
            lr=best_cen_cfg["lr"],
            batch_size=best_cen_cfg["batch_size"],
            patience=SINGLE_EARLY_STOP_PATIENCE,
            seed=seed,
        )
        save_checkpoint(
            weights=c_res["best_weights"],
            input_dim=input_dim,
            metadata={
                "scenario": "centralized",
                "seed": seed,
                "best_epoch": c_res["best_epoch"],
                "pos_weight": c_res["pos_weight"],
                "note": "Batas atas / baseline terpusat (melanggar premis privasi FL)",
            },
            filepath=seed_dir / "centralized_best.pt",
        )
        if seed == SEED:
            save_checkpoint(
                weights=c_res["best_weights"],
                input_dim=input_dim,
                metadata={"scenario": "centralized", "seed": seed},
                filepath=MODELS_DIR / "centralized_best.pt",
            )

        for h in c_res["history"]:
            row = dict(h)
            row["seed"] = seed
            central_history_rows.append(row)

        val_summary_rows.append(
            {
                "seed": seed,
                "skenario": "Centralized (Upper Bound)",
                "mu": np.nan,
                "best_round_or_epoch": c_res["best_epoch"],
                "rounds_or_epochs_exec": c_res["epochs_executed"],
                "global_val_loss": round(c_res["best_val_loss"], 4),
                "global_val_acc": round(c_res["best_metrics"]["accuracy"], 4),
                "global_val_f1": round(c_res["best_metrics"]["f1"], 4),
                "global_val_roc_auc": round(c_res["best_metrics"]["roc_auc"], 4),
                "macro_val_f1": np.nan,
                "comm_total_kb": 0.0,
            }
        )

        # ----- SKENARIO C: FEDAVG (mu=0.0) & FEDPROX (mu=0.01, mu=0.1) -----
        fl_variants = [
            ("FedAvg", 0.0, "fedavg_best.pt"),
            ("FedProx (mu=0.01)", 0.01, "fedprox_mu0.01_best.pt"),
            ("FedProx (mu=0.1)", 0.1, "fedprox_mu0.1_best.pt"),
        ]

        for label_name, mu_val, fname in fl_variants:
            clients = build_federated_clients_from_bundle(bundle)
            server = FederatedServer(clients=clients, input_dim=input_dim, seed=seed)
            fl_res = server.run_training(
                rounds=MAX_FL_ROUNDS,
                local_epochs=best_fl_cfg["local_epochs"],
                lr=best_fl_cfg["lr"],
                batch_size=best_fl_cfg["batch_size"],
                mu=mu_val,
                patience=FL_EARLY_STOP_PATIENCE,
            )

            save_checkpoint(
                weights=fl_res["best_weights"],
                input_dim=input_dim,
                metadata={
                    "scenario": label_name,
                    "mu": mu_val,
                    "seed": seed,
                    "local_epochs": best_fl_cfg["local_epochs"],
                    "lr": best_fl_cfg["lr"],
                    "batch_size": best_fl_cfg["batch_size"],
                    "best_round": fl_res["best_round"],
                    "rounds_executed": fl_res["rounds_executed"],
                    "num_parameters": server.num_parameters,
                },
                filepath=seed_dir / fname,
            )
            if seed == SEED:
                save_checkpoint(
                    weights=fl_res["best_weights"],
                    input_dim=input_dim,
                    metadata={"scenario": label_name, "mu": mu_val, "seed": seed, "best_round": fl_res["best_round"]},
                    filepath=MODELS_DIR / fname,
                )

            for h in fl_res["history"]:
                row = dict(h)
                row["seed"] = seed
                row["skenario"] = label_name
                if mu_val == 0.0:
                    fedavg_history_rows.append(row)
                else:
                    fedprox_history_rows.append(row)

            bm = fl_res["best_metrics"]
            comm_tot = fl_res["communication_total"]
            comm_best = fl_res["communication_to_best"]

            val_summary_rows.append(
                {
                    "seed": seed,
                    "skenario": label_name,
                    "mu": mu_val,
                    "best_round_or_epoch": fl_res["best_round"],
                    "rounds_or_epochs_exec": fl_res["rounds_executed"],
                    "global_val_loss": round(fl_res["best_val_loss"], 4),
                    "global_val_acc": round(bm["global_val_acc"], 4),
                    "global_val_f1": round(bm["global_val_f1"], 4),
                    "global_val_roc_auc": round(bm["global_val_roc_auc"], 4),
                    "macro_val_f1": round(bm["macro_val_f1"], 4),
                    "comm_total_kb": comm_tot["total_kb"],
                }
            )

            comm_rows.append(
                {
                    "seed": seed,
                    "skenario": label_name,
                    "mu": mu_val,
                    "num_parameters": comm_tot["num_parameters"],
                    "num_clients": comm_tot["num_clients"],
                    "bytes_per_round": comm_tot["bytes_per_round"],
                    "best_round": fl_res["best_round"],
                    "rounds_executed": fl_res["rounds_executed"],
                    "bytes_to_best": comm_best["total_bytes"],
                    "kb_to_best": comm_best["total_kb"],
                    "total_bytes_executed": comm_tot["total_bytes"],
                    "total_kb_executed": comm_tot["total_kb"],
                }
            )

    # 3. Simpan seluruh tabel history, summary validation, & biaya komunikasi
    fedavg_hist_df = pd.DataFrame(fedavg_history_rows)
    fedprox_hist_df = pd.DataFrame(fedprox_history_rows)
    central_hist_df = pd.DataFrame(central_history_rows)
    val_summary_df = pd.DataFrame(val_summary_rows)
    comm_df = pd.DataFrame(comm_rows)

    save_table(fedavg_hist_df, "training_fedavg_history_per_round.csv")
    save_table(fedprox_hist_df, "training_fedprox_history_per_round.csv")
    save_table(central_hist_df, "training_centralized_history.csv")
    save_table(val_summary_df, "training_val_summary_5seeds.csv")
    save_table(comm_df, "training_communication_cost.csv")

    # Ringkasan mean +- std pada VALIDATION (5 seed)
    val_agg_df = (
        val_summary_df.groupby("skenario", sort=False)
        .agg(
            val_loss_mean=("global_val_loss", "mean"),
            val_loss_std=("global_val_loss", "std"),
            val_acc_mean=("global_val_acc", "mean"),
            val_acc_std=("global_val_acc", "std"),
            val_f1_mean=("global_val_f1", "mean"),
            val_f1_std=("global_val_f1", "std"),
            val_auc_mean=("global_val_roc_auc", "mean"),
            val_auc_std=("global_val_roc_auc", "std"),
            comm_kb_mean=("comm_total_kb", "mean"),
            comm_kb_std=("comm_total_kb", "std"),
        )
        .reset_index()
    )
    save_table(val_agg_df, "training_val_summary_mean_std.csv")

    # 4. Cetak hasil lengkap untuk audit
    n_params = count_parameters(HeartDiseaseMLP(bundle_seed42["input_dim"]))
    print(f"\nArsitektur MLP: {bundle_seed42['input_dim']} -> 32 -> 16 -> 1 | Total Parameter = {n_params} ({n_params*4:,} byte/model)")

    print("\n--- TABEL 1: HASIL GRID TUNING HYPERPARAMETER PADA VALIDATION (SEED = 42) ---")
    print(tuning_df.sort_values(by=["skenario", "global_val_loss"]).to_string(index=False))

    print("\n--- TABEL 2: RINGKASAN PERFORMA VALIDATION (MEAN ± STD, 5 SEED — TEST BELUM DISENTUH) ---")
    for _, r in val_agg_df.iterrows():
        print(
            f"  {r['skenario']:<26} | Val Loss={r['val_loss_mean']:.4f}±{r['val_loss_std']:.4f} | "
            f"Val Acc={r['val_acc_mean']:.4f}±{r['val_acc_std']:.4f} | "
            f"Val F1={r['val_f1_mean']:.4f}±{r['val_f1_std']:.4f} | "
            f"Val AUC={r['val_auc_mean']:.4f}±{r['val_auc_std']:.4f} | "
            f"Comm={r['comm_kb_mean']:.1f}±{r['comm_kb_std']:.1f} KB"
        )

    print("\n--- TABEL 3: RINGKASAN BIAYA KOMUNIKASI FEDERATED (5 SEED) ---")
    comm_agg = (
        comm_df.groupby("skenario", sort=False)
        .agg(
            num_params=("num_parameters", "first"),
            bytes_per_round=("bytes_per_round", "first"),
            best_round_mean=("best_round", "mean"),
            exec_rounds_mean=("rounds_executed", "mean"),
            kb_to_best_mean=("kb_to_best", "mean"),
            total_kb_mean=("total_kb_executed", "mean"),
            total_kb_std=("total_kb_executed", "std"),
        )
        .reset_index()
    )
    print(comm_agg.to_string(index=False))

    # Uji sanity checkpoint tersimpan lengkap untuk semua 5 seed
    for seed in EXPERIMENT_SEEDS:
        sdir = MODELS_DIR / f"seed_{seed}"
        for fn in ["fedavg_best.pt", "fedprox_mu0.01_best.pt", "fedprox_mu0.1_best.pt", "centralized_best.pt"]:
            assert (sdir / fn).exists(), f"Checkpoint hilang: {sdir / fn}"
        for cid in CLIENT_NAMES:
            assert (sdir / f"local_{cid}_best.pt").exists(), f"Checkpoint lokal hilang: {sdir / f'local_{cid}_best.pt'}"

    print("\n[OK] Fase 8 selesai: semua skenario terlatih pada 5 seed, seluruh model & history tersimpan, DATA TEST masih terkunci.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
