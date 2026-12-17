# ============================================================
# federated/adaptive_client.py
#
# Adaptive Federated Learning Client with strict local
# Train / Validation split so local evaluation metrics
# reflect generalization rather than training memorization.
#
# Preserves federated/client.py untouched so existing FedAvg
# and FedProx experiments remain completely isolated.
# ============================================================

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import flwr as fl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from federated.model import FraudDNN


def load_client_train_val_splits(
    client_id: int,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Load one bank's pre-scaled local data and perform a stratified
    train / validation split so local evaluation never uses training rows.

    Note: federated/data/client_{id}/X.pkl is already StandardScaled;
    no second scaling pass is applied here.
    """
    folder = f"federated/data/client_{client_id}"
    X = pd.read_pickle(f"{folder}/X.pkl")
    y = pd.read_pickle(f"{folder}/y.pkl")

    X_arr = X.to_numpy(dtype="float32")
    y_arr = np.asarray(y).reshape(-1).astype("float32")

    X_train, X_val, y_train, y_val = train_test_split(
        X_arr,
        y_arr,
        test_size=val_ratio,
        stratify=y_arr.astype(int),
        random_state=seed + client_id,
    )

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).view(-1, 1),
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32).view(-1, 1),
    )


class AdaptiveFraudClient(fl.client.NumPyClient):
    """
    Federated bank client for Adaptive Aggregation.

    - Trains strictly on local training split (80%).
    - Computes pos_weight strictly from local training split (zero val leakage).
    - Evaluates global/local checkpoints strictly on held-out local validation split (20%).
    """

    def __init__(
        self,
        client_id: int,
        val_ratio: float = 0.20,
        batch_size: int = 512,
        learning_rate: float = 0.001,
        seed: int = 42,
    ):
        self.client_id = client_id
        self.val_ratio = val_ratio
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        (
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
        ) = load_client_train_val_splits(
            client_id=client_id,
            val_ratio=val_ratio,
            seed=seed,
        )

        self.model = FraudDNN(input_size=self.X_train.shape[1])

        self.train_loader = DataLoader(
            TensorDataset(self.X_train, self.y_train),
            batch_size=self.batch_size,
            shuffle=True,
        )
        self.val_loader = DataLoader(
            TensorDataset(self.X_val, self.y_val),
            batch_size=self.batch_size,
            shuffle=False,
        )

        # Compute class imbalance weight from TRAINING split only
        train_fraud = float(self.y_train.sum().item())
        train_legit = float(len(self.y_train)) - train_fraud
        if train_fraud <= 0:
            raise ValueError(f"Client {client_id} training split has no fraud samples.")

        self.pos_weight = torch.tensor(
            [train_legit / train_fraud],
            dtype=torch.float32,
        )

        val_fraud = int(self.y_val.sum().item())
        print(
            f"AdaptiveClient {client_id} initialized | "
            f"train={len(self.X_train):,} (fraud={int(train_fraud):,}, {self.y_train.mean().item()*100:.2f}%) | "
            f"val={len(self.X_val):,} (fraud={val_fraud:,}, {self.y_val.mean().item()*100:.2f}%)"
        )

    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        state_dict = self.model.state_dict()
        if len(parameters) != len(state_dict):
            raise ValueError("Received parameter count does not match FraudDNN state_dict.")

        for key, value in zip(state_dict.keys(), parameters):
            state_dict[key] = torch.as_tensor(value, dtype=state_dict[key].dtype)
        self.model.load_state_dict(state_dict)

    def get_parameters(self, config: Dict[str, Any] | None = None) -> List[np.ndarray]:
        return [
            value.detach().cpu().numpy()
            for value in self.model.state_dict().values()
        ]

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        """Train locally on self.train_loader only and return updated parameters + train loss."""
        self.set_parameters(parameters)

        proximal_mu = float(config.get("proximal_mu", 0.0))
        if proximal_mu < 0:
            raise ValueError("proximal_mu cannot be negative.")

        epochs = int(config.get("local_epochs", 1))
        if epochs < 1:
            raise ValueError("local_epochs must be at least 1.")

        lr = float(config.get("learning_rate", self.learning_rate))

        global_params_snapshot = None
        if proximal_mu > 0.0:
            global_params_snapshot = [
                p.detach().clone() for p in self.model.parameters()
            ]

        self.model.train()
        criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        last_epoch_loss = 0.0
        for _ in range(epochs):
            total_loss = 0.0
            for X_batch, y_batch in self.train_loader:
                optimizer.zero_grad()
                outputs = self.model(X_batch)
                classification_loss = criterion(outputs, y_batch)

                if proximal_mu > 0.0 and global_params_snapshot is not None:
                    proximal_loss = torch.zeros((), dtype=torch.float32)
                    for local_p, global_p in zip(
                        self.model.parameters(), global_params_snapshot
                    ):
                        proximal_loss = proximal_loss + torch.sum((local_p - global_p) ** 2)
                    loss = classification_loss + (proximal_mu / 2.0) * proximal_loss
                else:
                    loss = classification_loss

                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())

            last_epoch_loss = total_loss / max(1, len(self.train_loader))

        return (
            self.get_parameters({}),
            len(self.X_train),
            {"train_loss": round(float(last_epoch_loss), 6)},
        )

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any] | None = None,
    ) -> Tuple[float, int, Dict[str, float]]:
        """
        Evaluate parameters strictly on the held-out local VALIDATION split.
        Returns (val_loss, val_samples, metrics_dict).
        """
        self.set_parameters(parameters)
        self.model.eval()

        criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        total_loss = 0.0
        all_probs: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                logits = self.model(X_batch)
                loss = criterion(logits, y_batch)
                total_loss += float(loss.item())

                probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(y_batch.squeeze(-1).cpu().numpy())

        avg_val_loss = total_loss / max(1, len(self.val_loader))
        y_true = np.concatenate(all_targets).astype(int)
        y_prob = np.concatenate(all_probs)

        if len(np.unique(y_true)) > 1:
            val_roc_auc = float(roc_auc_score(y_true, y_prob))
            val_pr_auc = float(average_precision_score(y_true, y_prob))
        else:
            val_roc_auc = 0.5
            val_pr_auc = float(y_true.mean())

        val_preds = (y_prob >= 0.50).astype(int)
        val_f1 = float(f1_score(y_true, val_preds, zero_division=0))

        metrics = {
            "val_loss": round(float(avg_val_loss), 6),
            "val_roc_auc": round(val_roc_auc, 6),
            "val_pr_auc": round(val_pr_auc, 6),
            "val_f1": round(val_f1, 6),
        }
        return float(avg_val_loss), len(self.X_val), metrics
