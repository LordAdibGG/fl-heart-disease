"""Modul simulasi Federated Learning (FedAvg dan FedProx) dalam satu proses CPU
dengan pemisahan eksplisit antara sisi Client (FederatedClient) dan sisi Server
(FederatedServer).

Setiap client menyimpan data lokalnya secara terisolasi dan hanya bertukar bobot
model (state_dict) serta jumlah sampel latih n_k dengan server.
"""

from collections import OrderedDict
import copy
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models import (
    HeartDiseaseMLP,
    compute_pos_weight,
    count_parameters,
    evaluate_model_on_array,
)
from src.utils import set_seed


class FederatedClient:
    """Representasi satu institusi medis (client) pada skema Federated Learning."""

    def __init__(
        self,
        client_id: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        input_dim: int,
    ) -> None:
        self.client_id = client_id
        self.X_train = np.asarray(X_train, dtype=np.float32).copy()
        self.y_train = np.asarray(y_train, dtype=np.int64).copy()
        self.X_val = np.asarray(X_val, dtype=np.float32).copy()
        self.y_val = np.asarray(y_val, dtype=np.int64).copy()
        self.input_dim = int(input_dim)
        self.n_samples = int(len(self.y_train))

        # pos_weight dihitung murni dari distribusi data TRAIN lokal client ini
        self.pos_weight: torch.Tensor = compute_pos_weight(self.y_train)

    def local_train(
        self,
        global_weights: OrderedDict,
        epochs: int,
        lr: float,
        batch_size: int,
        mu: float = 0.0,
        weight_decay: float = 1e-4,
        seed: Optional[int] = None,
    ) -> Tuple[OrderedDict, int, float]:
        """Melatih model lokal selama `epochs` dari bobot global terkini.

        Jika mu > 0.0, ditambahkan suku proksimal FedProx:
            (mu / 2) * sum_p || w_p - w_global_p ||_2^2
        """
        if seed is not None:
            set_seed(seed)

        model = HeartDiseaseMLP(input_dim=self.input_dim)
        model.load_state_dict(copy.deepcopy(global_weights))
        model.train()

        # Simpan referensi tensor bobot global untuk suku proksimal FedProx
        global_params_ref: Optional[Dict[str, torch.Tensor]] = None
        if mu > 0.0:
            global_params_ref = {
                name: param.detach().clone()
                for name, param in model.named_parameters()
            }

        X_tensor = torch.from_numpy(self.X_train)
        y_tensor = torch.from_numpy(self.y_train.astype(np.float32))
        effective_bs = min(int(batch_size), self.n_samples)
        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)

        criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        epoch_losses: List[float] = []
        for _ in range(int(epochs)):
            perm = torch.randperm(self.n_samples, generator=generator)
            batch_loss_sum = 0.0
            batch_count = 0
            for start in range(0, self.n_samples, effective_bs):
                batch_idx = perm[start : start + effective_bs]
                xb = X_tensor[batch_idx]
                yb = y_tensor[batch_idx]

                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)

                if mu > 0.0 and global_params_ref is not None:
                    prox_term = torch.tensor(0.0, dtype=torch.float32)
                    for name, param in model.named_parameters():
                        prox_term = prox_term + torch.sum((param - global_params_ref[name]) ** 2)
                    loss = loss + 0.5 * float(mu) * prox_term

                loss.backward()
                optimizer.step()
                batch_loss_sum += float(loss.item()) * len(yb)
                batch_count += len(yb)

            epoch_losses.append(batch_loss_sum / max(batch_count, 1))

        updated_weights = OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
        )
        mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        return updated_weights, self.n_samples, mean_train_loss

    def evaluate_val(self, global_weights: OrderedDict) -> Dict[str, float]:
        """Mengevaluasi model global pada data VALIDATION lokal client ini."""
        model = HeartDiseaseMLP(input_dim=self.input_dim)
        model.load_state_dict(global_weights)
        return evaluate_model_on_array(model, self.X_val, self.y_val, pos_weight=None)


class FederatedServer:
    """Server koordinator FedAvg / FedProx yang hanya mengagregasi bobot model."""

    def __init__(
        self,
        clients: List[FederatedClient],
        input_dim: int,
        seed: int = 42,
    ) -> None:
        self.clients = clients
        self.input_dim = int(input_dim)
        self.seed = int(seed)

        set_seed(self.seed)
        self.global_model = HeartDiseaseMLP(input_dim=self.input_dim)
        self.num_parameters = count_parameters(self.global_model)

        # Gabungan data validasi semua client (HANYA validasi, bukan train maupun test)
        self._X_global_val = np.vstack([c.X_val for c in self.clients])
        self._y_global_val = np.concatenate([c.y_val for c in self.clients])

    def get_global_weights(self) -> OrderedDict:
        """Mengambil salinan bobot model global saat ini."""
        return OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in self.global_model.state_dict().items()
        )

    @staticmethod
    def aggregate(client_updates: List[Tuple[OrderedDict, int]]) -> OrderedDict:
        """Agregasi FedAvg berbobot jumlah sampel n_k: w_global = sum((n_k / N) * w_k)."""
        total_samples = sum(n_k for _, n_k in client_updates)
        if total_samples <= 0:
            raise ValueError("Total sampel untuk agregasi FedAvg harus > 0.")

        first_weights = client_updates[0][0]
        aggregated: OrderedDict = OrderedDict()
        for key in first_weights.keys():
            weighted_sum = torch.zeros_like(first_weights[key], dtype=torch.float32)
            for weights, n_k in client_updates:
                weight_ratio = float(n_k) / float(total_samples)
                weighted_sum += weights[key].to(torch.float32) * weight_ratio
            aggregated[key] = weighted_sum
        return aggregated

    def compute_communication_cost(self, rounds_executed: int, bytes_per_param: int = 4) -> Dict[str, Any]:
        """Menghitung biaya komunikasi: ronde x 2 (down+up) x jumlah parameter x 4 byte x jumlah client."""
        n_clients = len(self.clients)
        bytes_per_round = 2 * self.num_parameters * bytes_per_param * n_clients
        total_bytes = int(rounds_executed) * bytes_per_round
        return {
            "num_parameters": self.num_parameters,
            "num_clients": n_clients,
            "bytes_per_param": bytes_per_param,
            "bytes_per_round": bytes_per_round,
            "rounds_executed": int(rounds_executed),
            "total_bytes": total_bytes,
            "total_kb": round(total_bytes / 1024.0, 2),
            "total_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        }

    def run_training(
        self,
        rounds: int = 40,
        local_epochs: int = 3,
        lr: float = 1e-3,
        batch_size: int = 32,
        mu: float = 0.0,
        patience: int = 8,
        min_delta: float = 1e-4,
        weight_decay: float = 1e-4,
        progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Menjalankan pelatihan Federated Learning (FedAvg jika mu=0, FedProx jika mu>0).

        Semua client berpartisipasi pada tiap ronde. Early stopping dan pemilihan bobot
        terbaik dilakukan HANYA berdasarkan Global Validation Loss.
        """
        history: List[Dict[str, Any]] = []
        best_val_loss = float("inf")
        best_round = 0
        best_weights = self.get_global_weights()
        best_metrics: Dict[str, Any] = {}
        no_improve_count = 0

        for r in range(1, int(rounds) + 1):
            current_weights = self.get_global_weights()
            client_updates: List[Tuple[OrderedDict, int]] = []
            local_train_losses: Dict[str, float] = {}

            # Semua client ikut serta di setiap ronde
            for idx, client in enumerate(self.clients):
                client_round_seed = self.seed * 1000 + r * 17 + idx
                w_k, n_k, tr_loss = client.local_train(
                    global_weights=current_weights,
                    epochs=local_epochs,
                    lr=lr,
                    batch_size=batch_size,
                    mu=mu,
                    weight_decay=weight_decay,
                    seed=client_round_seed,
                )
                client_updates.append((w_k, n_k))
                local_train_losses[client.client_id] = tr_loss

            # Agregasi berbobot n_k di sisi Server
            new_global_weights = self.aggregate(client_updates)
            self.global_model.load_state_dict(new_global_weights)

            # Evaluasi pada Global Validation & per-client validation
            g_val = evaluate_model_on_array(
                self.global_model,
                self._X_global_val,
                self._y_global_val,
                pos_weight=None,
            )

            record: Dict[str, Any] = {
                "round": r,
                "mu": float(mu),
                "local_epochs": int(local_epochs),
                "lr": float(lr),
                "batch_size": int(batch_size),
                "mean_local_train_loss": float(np.mean(list(local_train_losses.values()))),
                "global_val_loss": g_val["loss"],
                "global_val_acc": g_val["accuracy"],
                "global_val_f1": g_val["f1"],
                "global_val_roc_auc": g_val["roc_auc"],
                "global_val_recall": g_val["recall"],
                "global_val_specificity": g_val["specificity"],
            }

            per_client_f1s: List[float] = []
            per_client_aucs: List[float] = []
            for client in self.clients:
                c_val = client.evaluate_val(new_global_weights)
                cid = client.client_id
                record[f"{cid}_train_loss"] = local_train_losses[cid]
                record[f"{cid}_val_loss"] = c_val["loss"]
                record[f"{cid}_val_acc"] = c_val["accuracy"]
                record[f"{cid}_val_f1"] = c_val["f1"]
                record[f"{cid}_val_roc_auc"] = c_val["roc_auc"]
                per_client_f1s.append(c_val["f1"])
                if not np.isnan(c_val["roc_auc"]):
                    per_client_aucs.append(c_val["roc_auc"])

            record["macro_val_f1"] = float(np.mean(per_client_f1s))
            record["macro_val_roc_auc"] = float(np.mean(per_client_aucs)) if per_client_aucs else float("nan")
            history.append(record)

            if progress_callback is not None:
                progress_callback(r, int(rounds), record)

            # Early stopping berbasis Global Validation Loss
            if g_val["loss"] < best_val_loss - min_delta:
                best_val_loss = g_val["loss"]
                best_round = r
                best_weights = copy.deepcopy(new_global_weights)
                best_metrics = dict(record)
                no_improve_count = 0
            else:
                no_improve_count += 1
                if patience > 0 and no_improve_count >= patience:
                    break

        # Muat kembali bobot terbaik ke global_model
        self.global_model.load_state_dict(best_weights)
        rounds_executed = len(history)
        comm_total = self.compute_communication_cost(rounds_executed)
        comm_to_best = self.compute_communication_cost(best_round)

        return {
            "best_weights": best_weights,
            "best_round": best_round,
            "rounds_executed": rounds_executed,
            "best_val_loss": best_val_loss,
            "best_metrics": best_metrics,
            "history": history,
            "communication_total": comm_total,
            "communication_to_best": comm_to_best,
        }
