"""Fase 9 (Model Evaluation):
- Evaluasi final pada data TEST yang belum pernah disentuh (lintas 5 seed):
  accuracy, precision, recall (sensitivity), specificity, F1, ROC-AUC, confusion matrix.
  Dilaporkan per client, Global Test (micro), dan rata-rata antar client (macro).
- Ablation study (5 seed): pengaruh local_epochs (1, 3, 5), jumlah ronde (5, 10, 20, 30, 40),
  FedProx mu (0, 0.01, 0.1), dan 2 fitur turunan medis opsional (hr_pct_max, rpp).
- Grouped Permutation Importance model global FedAvg pada 13 fitur medis asli.
- Enam visualisasi PNG 200 dpi (bahasa Indonesia) ke reports/figures/ dan tabel CSV ke reports/tables/.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import confusion_matrix, roc_curve

from src.config import (
    CLIENT_NAMES,
    EXPERIMENT_SEEDS,
    FIGURE_DPI,
    FINAL_FEATURE_COLUMNS,
    MODELS_DIR,
    SEED,
    TABLES_DIR,
    TARGET_COLUMN,
)
from src.data_cleaning import load_clean_datasets
from src.data_splitting import prepare_split_bundle
from src.federated import FederatedServer
from src.models import (
    HeartDiseaseMLP,
    compute_binary_metrics,
    predict_proba_numpy,
)
from src.train_all import (
    FL_EARLY_STOP_PATIENCE,
    MAX_FL_ROUNDS,
    build_federated_clients_from_bundle,
)
from src.utils import load_json, save_figure, save_table, set_seed, setup_logger

CLIENT_LABELS: Dict[str, str] = {
    "cleveland": "Cleveland",
    "hungarian": "Hungarian",
    "switzerland": "Switzerland*",
    "va_long_beach": "VA Long Beach",
    "GLOBAL_MICRO": "Global Test\n(Micro)",
    "MACRO_CLIENT": "Rata-rata Client\n(Macro)",
}

SCENARIO_ORDER: List[str] = [
    "Local-only",
    "FedAvg",
    "FedProx (mu=0.01)",
    "FedProx (mu=0.1)",
    "Centralized (Upper Bound)",
]

SCENARIO_COLORS: Dict[str, str] = {
    "Local-only": "#64748b",
    "FedAvg": "#2563eb",
    "FedProx (mu=0.01)": "#059669",
    "FedProx (mu=0.1)": "#d97706",
    "Centralized (Upper Bound)": "#dc2626",
}

METRICS_KEYS: List[str] = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
]


def load_model_from_checkpoint(filepath: Path) -> HeartDiseaseMLP:
    """Memuat model HeartDiseaseMLP terlatih dari checkpoint .pt."""
    ckpt = torch.load(filepath, map_location="cpu", weights_only=False)
    model = HeartDiseaseMLP(input_dim=int(ckpt["input_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate_all_saved_models_on_test(
    clean_datasets: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, Dict[str, List[Tuple[np.ndarray, np.ndarray]]]]:
    """Mengevaluasi seluruh model tersimpan dari Fase 8 pada data TEST lintas 5 seed."""
    rows: List[Dict[str, Any]] = []
    # Simpan (y_true, y_prob) Global Test per skenario lintas 5 seed untuk ROC & Confusion Matrix
    global_preds_store: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
        s: [] for s in SCENARIO_ORDER
    }

    for seed in EXPERIMENT_SEEDS:
        bundle = prepare_split_bundle(clean_datasets, seed=seed, use_engineered_features=False)
        seed_dir = MODELS_DIR / f"seed_{seed}"

        # Siapkan prediksi probabilitas per client untuk tiap skenario
        scenario_client_outputs: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}

        # A) Local-only: tiap client memakai model lokalnya sendiri
        local_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for cid in CLIENT_NAMES:
            model = load_model_from_checkpoint(seed_dir / f"local_{cid}_best.pt")
            X_te = bundle["local"][cid]["X_test"]
            y_te = bundle["local"][cid]["y_test"]
            probs = predict_proba_numpy(model, X_te)
            local_out[cid] = (y_te, probs)
        scenario_client_outputs["Local-only"] = local_out

        # B) Centralized (Upper Bound)
        cen_model = load_model_from_checkpoint(seed_dir / "centralized_best.pt")
        cen_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for cid in CLIENT_NAMES:
            X_te = bundle["centralized"]["per_client"][cid]["X_test"]
            y_te = bundle["centralized"]["per_client"][cid]["y_test"]
            cen_out[cid] = (y_te, predict_proba_numpy(cen_model, X_te))
        scenario_client_outputs["Centralized (Upper Bound)"] = cen_out

        # C) FedAvg & FedProx
        for scen_name, fname in [
            ("FedAvg", "fedavg_best.pt"),
            ("FedProx (mu=0.01)", "fedprox_mu0.01_best.pt"),
            ("FedProx (mu=0.1)", "fedprox_mu0.1_best.pt"),
        ]:
            fl_model = load_model_from_checkpoint(seed_dir / fname)
            fl_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for cid in CLIENT_NAMES:
                X_te = bundle["federated"][cid]["X_test"]
                y_te = bundle["federated"][cid]["y_test"]
                fl_out[cid] = (y_te, predict_proba_numpy(fl_model, X_te))
            scenario_client_outputs[scen_name] = fl_out

        # Hitung metrik per client, Global Test (micro), dan Macro-Client
        for scen_name in SCENARIO_ORDER:
            per_client_metrics: List[Dict[str, float]] = []
            all_y_list: List[np.ndarray] = []
            all_p_list: List[np.ndarray] = []

            for cid in CLIENT_NAMES:
                y_t, y_p = scenario_client_outputs[scen_name][cid]
                m = compute_binary_metrics(y_t, y_p)
                m["seed"] = seed
                m["skenario"] = scen_name
                m["scope"] = cid
                m["catatan_reliabilitas"] = (
                    "Reliabilitas rendah (hanya 1 sampel kelas 0 di test/seed)"
                    if cid == "switzerland"
                    else "Memadai"
                )
                rows.append(m)
                per_client_metrics.append(m)
                all_y_list.append(y_t)
                all_p_list.append(y_p)

            # Global Test (micro)
            y_global = np.concatenate(all_y_list)
            p_global = np.concatenate(all_p_list)
            global_preds_store[scen_name].append((y_global, p_global))

            gm = compute_binary_metrics(y_global, p_global)
            gm["seed"] = seed
            gm["skenario"] = scen_name
            gm["scope"] = "GLOBAL_MICRO"
            gm["catatan_reliabilitas"] = "Reliabel (139 sampel gabungan: 62 neg, 77 pos)"
            rows.append(gm)

            # Rata-rata antar client (macro)
            macro_row: Dict[str, Any] = {
                "seed": seed,
                "skenario": scen_name,
                "scope": "MACRO_CLIENT",
                "n_samples": int(len(y_global)),
                "tn": int(sum(m["tn"] for m in per_client_metrics)),
                "fp": int(sum(m["fp"] for m in per_client_metrics)),
                "fn": int(sum(m["fn"] for m in per_client_metrics)),
                "tp": int(sum(m["tp"] for m in per_client_metrics)),
                "catatan_reliabilitas": "Rata-rata 4 client (termasuk Switzerland yang sampel kelas 0 kecil)",
            }
            for k in METRICS_KEYS:
                vals = [m[k] for m in per_client_metrics if not np.isnan(m[k])]
                macro_row[k] = float(np.mean(vals)) if vals else float("nan")
            rows.append(macro_row)

    return pd.DataFrame(rows), global_preds_store


def aggregate_mean_std(raw_df: pd.DataFrame, scopes: List[str]) -> pd.DataFrame:
    """Mengagregasi metrik test menjadi mean, std, dan string 'mean ± std' lintas 5 seed."""
    sub = raw_df[raw_df["scope"].isin(scopes)].copy()
    agg_rows: List[Dict[str, Any]] = []

    for scope in scopes:
        for scen in SCENARIO_ORDER:
            part = sub[(sub["scope"] == scope) & (sub["skenario"] == scen)]
            if len(part) == 0:
                continue
            row: Dict[str, Any] = {
                "scope": scope,
                "skenario": scen,
                "n_seeds": int(len(part)),
                "n_samples_per_seed": int(part["n_samples"].iloc[0]),
                "tn_total_5seed": int(part["tn"].sum()),
                "fp_total_5seed": int(part["fp"].sum()),
                "fn_total_5seed": int(part["fn"].sum()),
                "tp_total_5seed": int(part["tp"].sum()),
            }
            for k in METRICS_KEYS:
                mean_v = float(part[k].mean(skipna=True))
                std_v = float(part[k].std(ddof=1, skipna=True))
                row[f"{k}_mean"] = round(mean_v, 4)
                row[f"{k}_std"] = round(std_v, 4)
                row[f"{k}_str"] = f"{mean_v:.4f} ± {std_v:.4f}"
            row["catatan_reliabilitas"] = str(part["catatan_reliabilitas"].iloc[0])
            agg_rows.append(row)

    return pd.DataFrame(agg_rows)


def run_ablation_studies(
    clean_datasets: Dict[str, pd.DataFrame],
    best_hp: Dict[str, Any],
    main_test_df: pd.DataFrame,
) -> pd.DataFrame:
    """Menjalankan 4 ablation study pada 5 seed dan mengevaluasinya pada Global Test & Macro-Client:
    1) Pengaruh local_epochs (1, 3, 5)
    2) Pengaruh jumlah ronde tetap (5, 10, 20, 30, 40 tanpa early stopping)
    3) Pengaruh FedProx mu (0, 0.01, 0.1)
    4) Pengaruh 2 fitur turunan medis opsional (13 standar vs 13 + hr_pct_max + rpp)
    """
    logger = setup_logger("ablation")
    lr = float(best_hp["fedavg_best"]["lr"])
    bs = int(best_hp["fedavg_best"]["batch_size"])
    best_le = int(best_hp["fedavg_best"]["local_epochs"])

    ablation_records: List[Dict[str, Any]] = []

    def _eval_fed_config_across_seeds(
        group_name: str,
        variant_label: str,
        rounds: int,
        local_epochs: int,
        mu: float,
        patience: int,
        use_engineered: bool,
    ) -> Dict[str, Any]:
        g_accs, g_f1s, g_aucs, g_recs, g_specs = [], [], [], [], []
        m_f1s, m_aucs, comms_kb, best_rounds = [], [], [], []

        for seed in EXPERIMENT_SEEDS:
            bundle = prepare_split_bundle(
                clean_datasets,
                seed=seed,
                use_engineered_features=use_engineered,
            )
            clients = build_federated_clients_from_bundle(bundle)
            server = FederatedServer(clients=clients, input_dim=bundle["input_dim"], seed=seed)
            res = server.run_training(
                rounds=rounds,
                local_epochs=local_epochs,
                lr=lr,
                batch_size=bs,
                mu=mu,
                patience=patience,
            )
            # Jika patience == 0 (uji jumlah ronde tetap), evaluasi bobot pada ronde terakhir
            model = HeartDiseaseMLP(bundle["input_dim"])
            if patience == 0:
                model.load_state_dict(server.get_global_weights())
            else:
                model.load_state_dict(res["best_weights"])
            model.eval()

            all_y, all_p, c_f1s, c_aucs = [], [], [], []
            for cid in CLIENT_NAMES:
                X_te = bundle["federated"][cid]["X_test"]
                y_te = bundle["federated"][cid]["y_test"]
                probs = predict_proba_numpy(model, X_te)
                cm = compute_binary_metrics(y_te, probs)
                c_f1s.append(cm["f1"])
                if not np.isnan(cm["roc_auc"]):
                    c_aucs.append(cm["roc_auc"])
                all_y.append(y_te)
                all_p.append(probs)

            gm = compute_binary_metrics(np.concatenate(all_y), np.concatenate(all_p))
            g_accs.append(gm["accuracy"])
            g_f1s.append(gm["f1"])
            g_aucs.append(gm["roc_auc"])
            g_recs.append(gm["recall"])
            g_specs.append(gm["specificity"])
            m_f1s.append(float(np.mean(c_f1s)))
            m_aucs.append(float(np.mean(c_aucs)))
            comms_kb.append(float(res["communication_total"]["total_kb"]))
            best_rounds.append(int(res["rounds_executed"] if patience == 0 else res["best_round"]))

        rec = {
            "kelompok_ablation": group_name,
            "varian": variant_label,
            "input_dim": 40 if use_engineered else 36,
            "global_test_acc_mean": round(float(np.mean(g_accs)), 4),
            "global_test_acc_std": round(float(np.std(g_accs, ddof=1)), 4),
            "global_test_f1_mean": round(float(np.mean(g_f1s)), 4),
            "global_test_f1_std": round(float(np.std(g_f1s, ddof=1)), 4),
            "global_test_auc_mean": round(float(np.mean(g_aucs)), 4),
            "global_test_auc_std": round(float(np.std(g_aucs, ddof=1)), 4),
            "global_test_recall_mean": round(float(np.mean(g_recs)), 4),
            "global_test_spec_mean": round(float(np.mean(g_specs)), 4),
            "macro_client_f1_mean": round(float(np.mean(m_f1s)), 4),
            "macro_client_auc_mean": round(float(np.mean(m_aucs)), 4),
            "rata_ronde": round(float(np.mean(best_rounds)), 2),
            "comm_kb_mean": round(float(np.mean(comms_kb)), 2),
        }
        logger.info(
            "Ablation %-20s | %-22s -> Test F1=%.4f±%.4f, AUC=%.4f±%.4f, Comm=%.1f KB",
            group_name,
            variant_label,
            rec["global_test_f1_mean"],
            rec["global_test_f1_std"],
            rec["global_test_auc_mean"],
            rec["global_test_auc_std"],
            rec["comm_kb_mean"],
        )
        return rec

    # 1. Ablation Local Epochs (1, 3, 5)
    for le in [1, 3, 5]:
        ablation_records.append(
            _eval_fed_config_across_seeds(
                group_name="1_Local_Epochs",
                variant_label=f"E={le}",
                rounds=MAX_FL_ROUNDS,
                local_epochs=le,
                mu=0.0,
                patience=FL_EARLY_STOP_PATIENCE,
                use_engineered=False,
            )
        )

    # 2. Ablation Jumlah Ronde Tetap (5, 10, 20, 30, 40 tanpa early stopping)
    for r_fixed in [5, 10, 20, 30, 40]:
        ablation_records.append(
            _eval_fed_config_across_seeds(
                group_name="2_Jumlah_Ronde",
                variant_label=f"R={r_fixed}",
                rounds=r_fixed,
                local_epochs=best_le,
                mu=0.0,
                patience=0,  # tanpa early stopping agar efek jumlah ronde terisolasi murni
                use_engineered=False,
            )
        )

    # 3. Ablation Parameter FedProx mu (0.0, 0.01, 0.1) — gunakan langsung hasil konsisten
    comm_df = pd.read_csv(TABLES_DIR / "training_communication_cost.csv")
    for scen_name, mu_label in [
        ("FedAvg", "mu=0.0 (FedAvg)"),
        ("FedProx (mu=0.01)", "mu=0.01"),
        ("FedProx (mu=0.1)", "mu=0.1"),
    ]:
        gm_part = main_test_df[(main_test_df["skenario"] == scen_name) & (main_test_df["scope"] == "GLOBAL_MICRO")]
        mc_part = main_test_df[(main_test_df["skenario"] == scen_name) & (main_test_df["scope"] == "MACRO_CLIENT")]
        c_part = comm_df[comm_df["skenario"] == scen_name]
        ablation_records.append(
            {
                "kelompok_ablation": "3_FedProx_Mu",
                "varian": mu_label,
                "input_dim": 36,
                "global_test_acc_mean": round(float(gm_part["accuracy"].mean()), 4),
                "global_test_acc_std": round(float(gm_part["accuracy"].std(ddof=1)), 4),
                "global_test_f1_mean": round(float(gm_part["f1"].mean()), 4),
                "global_test_f1_std": round(float(gm_part["f1"].std(ddof=1)), 4),
                "global_test_auc_mean": round(float(gm_part["roc_auc"].mean()), 4),
                "global_test_auc_std": round(float(gm_part["roc_auc"].std(ddof=1)), 4),
                "global_test_recall_mean": round(float(gm_part["recall"].mean()), 4),
                "global_test_spec_mean": round(float(gm_part["specificity"].mean()), 4),
                "macro_client_f1_mean": round(float(mc_part["f1"].mean()), 4),
                "macro_client_auc_mean": round(float(mc_part["roc_auc"].mean()), 4),
                "rata_ronde": round(float(c_part["best_round"].mean()), 2),
                "comm_kb_mean": round(float(c_part["total_kb_executed"].mean()), 2),
            }
        )

    # 4. Ablation Fitur Turunan Medis (13 fitur standar vs 13 + hr_pct_max + rpp)
    # Baseline 13 fitur = hasil FedAvg utama
    gm_std = main_test_df[(main_test_df["skenario"] == "FedAvg") & (main_test_df["scope"] == "GLOBAL_MICRO")]
    mc_std = main_test_df[(main_test_df["skenario"] == "FedAvg") & (main_test_df["scope"] == "MACRO_CLIENT")]
    c_std = comm_df[comm_df["skenario"] == "FedAvg"]
    ablation_records.append(
        {
            "kelompok_ablation": "4_Fitur_Turunan",
            "varian": "13 Fitur Standar (36 dim)",
            "input_dim": 36,
            "global_test_acc_mean": round(float(gm_std["accuracy"].mean()), 4),
            "global_test_acc_std": round(float(gm_std["accuracy"].std(ddof=1)), 4),
            "global_test_f1_mean": round(float(gm_std["f1"].mean()), 4),
            "global_test_f1_std": round(float(gm_std["f1"].std(ddof=1)), 4),
            "global_test_auc_mean": round(float(gm_std["roc_auc"].mean()), 4),
            "global_test_auc_std": round(float(gm_std["roc_auc"].std(ddof=1)), 4),
            "global_test_recall_mean": round(float(gm_std["recall"].mean()), 4),
            "global_test_spec_mean": round(float(gm_std["specificity"].mean()), 4),
            "macro_client_f1_mean": round(float(mc_std["f1"].mean()), 4),
            "macro_client_auc_mean": round(float(mc_std["roc_auc"].mean()), 4),
            "rata_ronde": round(float(c_std["best_round"].mean()), 2),
            "comm_kb_mean": round(float(c_std["total_kb_executed"].mean()), 2),
        }
    )
    ablation_records.append(
        _eval_fed_config_across_seeds(
            group_name="4_Fitur_Turunan",
            variant_label="+ hr_pct_max & rpp (40 dim)",
            rounds=MAX_FL_ROUNDS,
            local_epochs=best_le,
            mu=0.0,
            patience=FL_EARLY_STOP_PATIENCE,
            use_engineered=True,
        )
    )

    return pd.DataFrame(ablation_records)


def compute_grouped_permutation_importance(
    clean_datasets: Dict[str, pd.DataFrame],
    n_repeats: int = 20,
) -> pd.DataFrame:
    """Menghitung Grouped Permutation Importance pada 13 fitur medis asli untuk model global FedAvg
    di Global Test lintas 5 seed (mengacak satu fitur mentah berikut posisi NaN-nya sebelum transform).
    """
    rng = np.random.default_rng(SEED)
    auc_drops: Dict[str, List[float]] = {f: [] for f in FINAL_FEATURE_COLUMNS}
    f1_drops: Dict[str, List[float]] = {f: [] for f in FINAL_FEATURE_COLUMNS}

    for seed in EXPERIMENT_SEEDS:
        bundle = prepare_split_bundle(clean_datasets, seed=seed, use_engineered_features=False)
        model = load_model_from_checkpoint(MODELS_DIR / f"seed_{seed}" / "fedavg_best.pt")
        fed_preps = bundle["preprocessors"]["federated_clients"]

        # Siapkan test DataFrame bersih per client untuk seed ini
        test_dfs: Dict[str, pd.DataFrame] = {}
        y_global_list: List[np.ndarray] = []
        base_X_list: List[np.ndarray] = []

        for cid in CLIENT_NAMES:
            idx_te = bundle["split_indices"][cid]["test"]
            df_te = clean_datasets[cid].iloc[idx_te].reset_index(drop=True)
            test_dfs[cid] = df_te
            y_global_list.append(df_te[TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True))
            base_X_list.append(fed_preps[cid].transform(df_te))

        y_global = np.concatenate(y_global_list)
        base_probs = predict_proba_numpy(model, np.vstack(base_X_list))
        base_m = compute_binary_metrics(y_global, base_probs)
        base_auc = base_m["roc_auc"]
        base_f1 = base_m["f1"]

        for feat in FINAL_FEATURE_COLUMNS:
            seed_auc_drops: List[float] = []
            seed_f1_drops: List[float] = []

            for _ in range(n_repeats):
                perm_X_list: List[np.ndarray] = []
                for cid in CLIENT_NAMES:
                    df_perm = test_dfs[cid].copy()
                    # Acak nilai fitur pada client ini (sehingga struktur missingness lokal ikut teruji)
                    df_perm[feat] = rng.permutation(df_perm[feat].to_numpy(copy=True))
                    perm_X_list.append(fed_preps[cid].transform(df_perm))

                perm_probs = predict_proba_numpy(model, np.vstack(perm_X_list))
                pm = compute_binary_metrics(y_global, perm_probs)
                seed_auc_drops.append(base_auc - pm["roc_auc"])
                seed_f1_drops.append(base_f1 - pm["f1"])

            auc_drops[feat].append(float(np.mean(seed_auc_drops)))
            f1_drops[feat].append(float(np.mean(seed_f1_drops)))

    rows: List[Dict[str, Any]] = []
    for feat in FINAL_FEATURE_COLUMNS:
        rows.append(
            {
                "fitur": feat,
                "penurunan_roc_auc_mean": round(float(np.mean(auc_drops[feat])), 4),
                "penurunan_roc_auc_std": round(float(np.std(auc_drops[feat], ddof=1)), 4),
                "penurunan_f1_mean": round(float(np.mean(f1_drops[feat])), 4),
                "penurunan_f1_std": round(float(np.std(f1_drops[feat], ddof=1)), 4),
            }
        )

    imp_df = (
        pd.DataFrame(rows)
        .sort_values(by="penurunan_roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.insert(0, "peringkat", range(1, len(imp_df) + 1))
    return imp_df


# ==============================================================================
# VISUALISASI FASE 9 (6 GAMBAR PNG 200 DPI, BAHASA INDONESIA)
# ==============================================================================
def plot_convergence_curves() -> None:
    """Gambar 7: Kurva konvergensi FedAvg & FedProx lintas ronde (mean ± std, 5 seed)."""
    fedavg_df = pd.read_csv(TABLES_DIR / "training_fedavg_history_per_round.csv")
    fedprox_df = pd.read_csv(TABLES_DIR / "training_fedprox_history_per_round.csv")
    hist_all = pd.concat([fedavg_df, fedprox_df], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    for scen in ["FedAvg", "FedProx (mu=0.01)", "FedProx (mu=0.1)"]:
        sub = hist_all[hist_all["skenario"] == scen]
        # Batasi hingga ronde di mana minimal 3 seed masih berjalan agar kurva tidak loncat
        counts = sub.groupby("round").size()
        valid_rounds = counts[counts >= 3].index
        sub = sub[sub["round"].isin(valid_rounds)]

        grp = sub.groupby("round").agg(
            loss_mean=("global_val_loss", "mean"),
            loss_std=("global_val_loss", "std"),
            auc_mean=("global_val_roc_auc", "mean"),
            auc_std=("global_val_roc_auc", "std"),
            f1_mean=("global_val_f1", "mean"),
            f1_std=("global_val_f1", "std"),
        ).reset_index()

        color = SCENARIO_COLORS[scen]
        r = grp["round"].to_numpy()
        axes[0].plot(r, grp["loss_mean"], marker="o", markersize=4, linewidth=2.0, color=color, label=scen)
        axes[0].fill_between(
            r,
            grp["loss_mean"] - grp["loss_std"].fillna(0),
            grp["loss_mean"] + grp["loss_std"].fillna(0),
            color=color,
            alpha=0.14,
        )

        axes[1].plot(r, grp["auc_mean"], marker="o", markersize=4, linewidth=2.0, color=color, label=f"{scen} (ROC-AUC)")
        axes[1].plot(r, grp["f1_mean"], linestyle="--", linewidth=1.6, color=color, alpha=0.8, label=f"{scen} (F1)")

    axes[0].set_title("Konvergensi Global Validation Loss per Ronde", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Ronde Komunikasi")
    axes[0].set_ylabel("Global Validation BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(frameon=True)

    axes[1].set_title("Perkembangan Global Validation ROC-AUC & F1 per Ronde", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Ronde Komunikasi")
    axes[1].set_ylabel("Skor Metrik (0–1)")
    axes[1].set_ylim(0.55, 0.96)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(frameon=True, fontsize=8.2, ncol=2)

    fig.suptitle(
        "Kurva Konvergensi Federated Learning (FedAvg vs FedProx — Mean ± Std Lintas 5 Seed)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "fig07_kurva_konvergensi_fedavg.png", dpi=FIGURE_DPI)


def plot_per_client_bar_chart(raw_test_df: pd.DataFrame) -> None:
    """Gambar 8: Bar chart perbandingan performa (F1 & ROC-AUC) per client dan Global Test."""
    scopes = CLIENT_NAMES + ["GLOBAL_MICRO"]
    scens_plot = ["Local-only", "FedAvg", "FedProx (mu=0.01)", "Centralized (Upper Bound)"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    x = np.arange(len(scopes))
    width = 0.19

    for ax, metric_col, title_str in [
        (axes[0], "f1", "Perbandingan F1-Score pada Data Test"),
        (axes[1], "roc_auc", "Perbandingan ROC-AUC pada Data Test"),
    ]:
        for idx, scen in enumerate(scens_plot):
            means, stds = [], []
            for sc in scopes:
                part = raw_test_df[(raw_test_df["skenario"] == scen) & (raw_test_df["scope"] == sc)][metric_col].dropna()
                means.append(float(part.mean()))
                stds.append(float(part.std(ddof=1)))
            offset = (idx - (len(scens_plot) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=3,
                label=scen,
                color=SCENARIO_COLORS[scen],
                alpha=0.9,
            )
            for bar, m_val, s_val in zip(bars, means, stds):
                y_text = min(m_val + s_val + 0.018, 1.07)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    y_text,
                    f"{m_val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )

        ax.set_title(title_str, fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([CLIENT_LABELS[s] for s in scopes])
        ax.set_ylabel("Skor Metrik (Mean ± Std, 5 Seed)")
        ax.set_ylim(0.0, 1.16)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Perbandingan Kinerja Skenario per Institusi dan Global Test (Data Test — Mean ± Std 5 Seed)\n"
        "*Catatan: Switzerland hanya memiliki 1 sampel kelas 0 pada test/seed (reliabilitas metrik per-client rendah)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    save_figure(fig, "fig08_perbandingan_skenario_per_client.png", dpi=FIGURE_DPI)


def plot_confusion_matrices(
    global_preds_store: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
) -> None:
    """Gambar 9: Confusion Matrix agregat lintas 5 seed (695 prediksi test) untuk 4 skenario utama."""
    scens_cm = ["Local-only", "FedAvg", "FedProx (mu=0.01)", "Centralized (Upper Bound)"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))

    for ax, scen in zip(axes, scens_cm):
        y_all = np.concatenate([y for y, _ in global_preds_store[scen]])
        p_all = np.concatenate([p for _, p in global_preds_store[scen]])
        y_pred = (p_all >= 0.5).astype(int)
        cm = confusion_matrix(y_all, y_pred, labels=[0, 1])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        annot = np.array(
            [[f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=0.8,
            xticklabels=["Pred: 0\n(Negatif)", "Pred: 1\n(Positif)"],
            yticklabels=["Aktual: 0\n(Negatif)", "Aktual: 1\n(Positif)"],
            ax=ax,
        )
        ax.set_title(scen, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Prediksi Model")
        ax.set_ylabel("Label Aktual" if scen == scens_cm[0] else "")

    fig.suptitle(
        "Confusion Matrix Agregat Global Test (Akumulasi 5 Seed × 139 Sampel = 695 Prediksi Uji)",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout()
    save_figure(fig, "fig09_confusion_matrix_global_test.png", dpi=FIGURE_DPI)


def plot_roc_curves(
    global_preds_store: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
) -> None:
    """Gambar 10: Kurva ROC rata-rata (± std) lintas 5 seed pada Global Test."""
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    mean_fpr = np.linspace(0.0, 1.0, 200)

    for scen in SCENARIO_ORDER:
        tprs: List[np.ndarray] = []
        aucs: List[float] = []
        for y_t, y_p in global_preds_store[scen]:
            fpr, tpr, _ = roc_curve(y_t, y_p)
            interp_tpr = np.interp(mean_fpr, fpr, tpr)
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(float(sklearn_auc(fpr, tpr)))

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0, ddof=1)
        mean_auc = float(np.mean(aucs))
        std_auc = float(np.std(aucs, ddof=1))

        color = SCENARIO_COLORS[scen]
        ls = "--" if scen == "Centralized (Upper Bound)" else "-"
        ax.plot(
            mean_fpr,
            mean_tpr,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            label=f"{scen} (AUC = {mean_auc:.4f} ± {std_auc:.4f})",
        )
        if scen in ("FedAvg", "Local-only", "Centralized (Upper Bound)"):
            ax.fill_between(
                mean_fpr,
                np.maximum(mean_tpr - std_tpr, 0.0),
                np.minimum(mean_tpr + std_tpr, 1.0),
                color=color,
                alpha=0.09,
            )

    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1.4, label="Klasifikasi Acak (AUC = 0,50)")
    ax.set_title("Kurva ROC pada Global Test (Rata-rata ± Std Lintas 5 Seed)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 − Spesifisitas)")
    ax.set_ylabel("True Positive Rate (Sensitivitas / Recall)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    save_figure(fig, "fig10_kurva_roc_global_test.png", dpi=FIGURE_DPI)


def plot_ablation_results(ablation_df: pd.DataFrame) -> None:
    """Gambar 11: Visualisasi 2x2 hasil keempat ablation study pada Global Test (5 seed)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    groups = [
        ("1_Local_Epochs", "Pengaruh Local Epochs (E)", axes[0, 0]),
        ("2_Jumlah_Ronde", "Pengaruh Jumlah Ronde Tetap (R)", axes[0, 1]),
        ("3_FedProx_Mu", "Pengaruh Parameter Proksimal FedProx (μ)", axes[1, 0]),
        ("4_Fitur_Turunan", "Pengaruh Fitur Turunan Medis Opsional", axes[1, 1]),
    ]

    for grp_key, title, ax in groups:
        sub = ablation_df[ablation_df["kelompok_ablation"] == grp_key]
        x = np.arange(len(sub))
        w = 0.34
        b1 = ax.bar(
            x - w / 2,
            sub["global_test_f1_mean"],
            w,
            yerr=sub["global_test_f1_std"],
            capsize=3,
            color="#2563eb",
            label="Global Test F1",
        )
        b2 = ax.bar(
            x + w / 2,
            sub["global_test_auc_mean"],
            w,
            yerr=sub["global_test_auc_std"],
            capsize=3,
            color="#059669",
            label="Global Test ROC-AUC",
        )
        for bars, stds in [
            (b1, sub["global_test_f1_std"].to_numpy()),
            (b2, sub["global_test_auc_std"].to_numpy()),
        ]:
            for bar, s_val in zip(bars, stds):
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + float(s_val) + 0.010,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["varian"], fontsize=9)
        ax.set_ylabel("Skor Metrik (Mean ± Std)")
        ax.set_ylim(0.55, 1.04)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Ringkasan Ablation Study Federated Learning pada Data Test (Mean ± Std Lintas 5 Seed)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_figure(fig, "fig11_ablation_study.png", dpi=FIGURE_DPI)


def plot_permutation_importance(imp_df: pd.DataFrame) -> None:
    """Gambar 12: Horizontal bar chart Permutation Importance model global FedAvg."""
    plot_df = imp_df.sort_values(by="penurunan_roc_auc_mean", ascending=True)
    y_pos = np.arange(len(plot_df))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)

    axes[0].barh(
        y_pos,
        plot_df["penurunan_roc_auc_mean"],
        xerr=plot_df["penurunan_roc_auc_std"],
        capsize=3,
        color="#2563eb",
        alpha=0.88,
    )
    axes[0].axvline(0.0, color="black", linewidth=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_df["fitur"], fontsize=10)
    axes[0].set_title("Penurunan ROC-AUC (Semakin Besar = Semakin Penting)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Rata-rata Penurunan ROC-AUC (Δ AUC)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(
        y_pos,
        plot_df["penurunan_f1_mean"],
        xerr=plot_df["penurunan_f1_std"],
        capsize=3,
        color="#059669",
        alpha=0.88,
    )
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("Penurunan F1-Score (Semakin Besar = Semakin Penting)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Rata-rata Penurunan F1-Score (Δ F1)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(
        "Grouped Permutation Importance Model Global FedAvg pada 13 Fitur Medis (Global Test, 5 Seed × 20 Repetisi)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    save_figure(fig, "fig12_permutation_importance.png", dpi=FIGURE_DPI)


def main() -> int:
    """Menjalankan seluruh evaluasi Fase 9 pada data TEST, ablation, permutation importance, & visualisasi."""
    torch.set_num_threads(1)
    set_seed(SEED)
    sns.set_theme(style="whitegrid", context="notebook")
    logger = setup_logger("evaluate")

    print("=" * 88)
    print("FASE 9: MODEL EVALUATION PADA DATA TEST (5 SEED), ABLATION, & PERMUTATION IMPORTANCE")
    print("=" * 88)

    clean_datasets = load_clean_datasets()
    best_hp = load_json(MODELS_DIR / "best_hyperparams.json")

    # 1. Evaluasi utama pada data TEST (5 seed)
    raw_test_df, global_preds_store = evaluate_all_saved_models_on_test(clean_datasets)
    global_macro_df = aggregate_mean_std(raw_test_df, ["GLOBAL_MICRO", "MACRO_CLIENT"])
    per_client_df = aggregate_mean_std(raw_test_df, CLIENT_NAMES)

    save_table(raw_test_df, "eval_test_raw_per_seed.csv")
    save_table(global_macro_df, "eval_test_comparison_global_macro.csv")
    save_table(per_client_df, "eval_test_per_client_mean_std.csv")

    # 2. Ablation study (4 dimensi, 5 seed)
    ablation_df = run_ablation_studies(clean_datasets, best_hp, raw_test_df)
    save_table(ablation_df, "eval_ablation_study.csv")

    # 3. Grouped Permutation Importance (13 fitur medis, model global FedAvg, 5 seed x 20 repetisi)
    imp_df = compute_grouped_permutation_importance(clean_datasets, n_repeats=20)
    save_table(imp_df, "eval_permutation_importance.csv")

    # 4. Generate 6 gambar PNG 200 dpi (bahasa Indonesia)
    plot_convergence_curves()
    plot_per_client_bar_chart(raw_test_df)
    plot_confusion_matrices(global_preds_store)
    plot_roc_curves(global_preds_store)
    plot_ablation_results(ablation_df)
    plot_permutation_importance(imp_df)

    # 5. Cetak seluruh hasil nyata untuk audit & laporan
    print("\n--- TABEL 1: PERBANDINGAN GLOBAL TEST (MICRO) & RATA-RATA ANTAR CLIENT (MACRO) — MEAN ± STD (5 SEED) ---")
    print(
        global_macro_df[
            ["scope", "skenario", "accuracy_str", "precision_str", "recall_str", "specificity_str", "f1_str", "roc_auc_str"]
        ].to_string(index=False)
    )

    print("\n--- TABEL 2: PERBANDINGAN PER CLIENT PADA DATA TEST — MEAN ± STD (5 SEED) ---")
    print(
        per_client_df[
            ["scope", "skenario", "accuracy_str", "recall_str", "specificity_str", "f1_str", "roc_auc_str", "catatan_reliabilitas"]
        ].to_string(index=False)
    )

    print("\n--- TABEL 3: CONFUSION MATRIX AGREGAT GLOBAL TEST (5 SEED × 139 = 695 SAMPEL) ---")
    cm_summary = global_macro_df[global_macro_df["scope"] == "GLOBAL_MICRO"][
        ["skenario", "tn_total_5seed", "fp_total_5seed", "fn_total_5seed", "tp_total_5seed"]
    ]
    print(cm_summary.to_string(index=False))

    print("\n--- TABEL 4: HASIL ABLATION STUDY PADA DATA TEST (5 SEED) ---")
    print(
        ablation_df[
            ["kelompok_ablation", "varian", "global_test_acc_mean", "global_test_f1_mean", "global_test_f1_std", "global_test_auc_mean", "global_test_auc_std", "rata_ronde", "comm_kb_mean"]
        ].to_string(index=False)
    )

    print("\n--- TABEL 5: GROUPED PERMUTATION IMPORTANCE MODEL GLOBAL FEDAVG (13 FITUR MEDIS, 5 SEED) ---")
    print(imp_df.to_string(index=False))

    logger.info("Fase 9 selesai: 5 tabel evaluasi & 6 gambar (200 dpi) tersimpan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
