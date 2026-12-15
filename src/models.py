"""Modul arsitektur model PyTorch (MLP) dan fungsi utilitas loss/evaluasi metrik biner."""

from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import MLP_DROPOUT, MLP_HIDDEN_DIMS


class HeartDiseaseMLP(nn.Module):
    """Multi-Layer Perceptron untuk klasifikasi biner penyakit jantung.

    Arsitektur standar: input_dim -> 32 -> 16 -> 1 (ReLU, Dropout 0.2).
    Keluaran berupa logit mentah (digunakan bersama BCEWithLogitsLoss).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = MLP_HIDDEN_DIMS,
        dropout: float = MLP_DROPOUT,
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 2:
            raise ValueError("Arsitektur standar mensyaratkan 2 hidden layer, misal [32, 16].")

        h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])
        self.input_dim = int(input_dim)
        self.hidden_dims = [h1, h2]
        self.dropout_rate = float(dropout)

        self.network = nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mengembalikan logit berbentuk (batch_size,)."""
        return self.network(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    """Menghitung total parameter yang dapat dilatih (trainable) pada model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    """Menghitung pos_weight = n_neg / n_pos untuk BCEWithLogitsLoss dari data train lokal."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    n_pos = int((y_arr == 1).sum())
    n_neg = int((y_arr == 0).sum())
    if n_pos == 0:
        return torch.tensor(1.0, dtype=torch.float32)
    weight = float(n_neg) / float(n_pos)
    return torch.tensor(weight, dtype=torch.float32)


@torch.no_grad()
def predict_proba_numpy(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Menghitung probabilitas kelas positif (sigmoid dari logit) pada CPU dalam mode eval."""
    model.eval()
    x_tensor = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
    logits = model(x_tensor)
    probs = torch.sigmoid(logits).cpu().numpy()
    return probs.astype(np.float64)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Menghitung metrik klasifikasi biner lengkap dengan penanganan aman bila hanya 1 kelas."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_p >= threshold).astype(np.int64)

    cm = confusion_matrix(y_t, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    acc = float(accuracy_score(y_t, y_pred))
    prec = float(precision_score(y_t, y_pred, zero_division=0))
    rec = float(recall_score(y_t, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    f1 = float(f1_score(y_t, y_pred, zero_division=0))

    # Tangani aman jika split/client hanya memiliki 1 kelas unik
    if len(np.unique(y_t)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_t, y_p))

    return {
        "n_samples": int(len(y_t)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "roc_auc": auc,
    }


@torch.no_grad()
def evaluate_model_on_array(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    pos_weight: Optional[torch.Tensor] = None,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Mengevaluasi loss BCEWithLogits dan metrik biner model pada array (X, y)."""
    model.eval()
    x_t = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32), dtype=torch.float32)

    logits = model(x_t)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if pos_weight is not None else nn.BCEWithLogitsLoss()
    loss_val = float(criterion(logits, y_t).item())

    probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    metrics = compute_binary_metrics(y, probs, threshold=threshold)
    metrics["loss"] = loss_val
    return metrics
