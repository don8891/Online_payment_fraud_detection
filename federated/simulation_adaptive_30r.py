# ============================================================
# federated/simulation_adaptive_30r.py
#
# Adaptive Multi-Factor Federated Learning – 5 clients, 30 rounds.
# Pure-Python federated loop preserving exact architectural and
# training parity with simulation_fedavg_30r.py while replacing
# static sample-size averaging with AdaptiveAggregator, held-out
# local client validation, and per-round common global validation
# on data/processed/X_val_dnn.pkl & y_val_dnn.pkl.
#
# Output (isolated from existing FedAvg & FedProx checkpoints):
#   models/adaptive_fedavg_global_dnn_30r.pth
#   reports/figures/adaptive_30r_training_loss.png        (local val losses)
#   reports/figures/adaptive_30r_global_val_loss.png      (global val BCE loss)
#   reports/figures/adaptive_30r_global_val_auc.png       (global val ROC-AUC & PR-AUC)
#   reports/figures/adaptive_30r_client_weights.png       (adaptive client weights)
#   reports/figures/adaptive_30r_training_history.json    (per-round metrics)
# ============================================================

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

from federated.adaptive_aggregator import AdaptiveAggregator
from federated.adaptive_client import AdaptiveFraudClient
from federated.model import FraudDNN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("simulation_adaptive_30r")

# Hyperparameters matched fairly to simulation_fedavg_30r.py
NUM_CLIENTS = 5
NUM_ROUNDS = 30
LOCAL_EPOCHS = 5
BATCH_SIZE = 512
LEARNING_RATE = 0.001
PROXIMAL_MU = 0.0
INPUT_SIZE = 421
VAL_RATIO = 0.20
SEED = 42

# Fixed classification threshold for per-round global validation monitoring.
# Using the standard neutral sigmoid decision cutoff (0.50) ensures consistent
# round-over-round tracking without touching or optimizing on the test dataset.
# Final model-comparison threshold tuning is performed post-training strictly
# on validation predictions in the dedicated evaluation script.
GLOBAL_VAL_THRESHOLD = 0.50
GLOBAL_VAL_BATCH_SIZE = 2048

# Global validation dataset paths (already StandardScaled; no re-scaling applied)
GLOBAL_X_VAL_PATH = Path("data") / "processed" / "X_val_dnn.pkl"
GLOBAL_Y_VAL_PATH = Path("data") / "processed" / "y_val_dnn.pkl"

# Isolated output paths (never overwrite FedAvg or FedProx checkpoints)
MODEL_SAVE_PATH = Path("models") / "adaptive_fedavg_global_dnn_30r.pth"
LOSS_PLOT_PATH = Path("reports") / "figures" / "adaptive_30r_training_loss.png"
GLOBAL_VAL_LOSS_PLOT_PATH = Path("reports") / "figures" / "adaptive_30r_global_val_loss.png"
GLOBAL_VAL_AUC_PLOT_PATH = Path("reports") / "figures" / "adaptive_30r_global_val_auc.png"
WEIGHTS_PLOT_PATH = Path("reports") / "figures" / "adaptive_30r_client_weights.png"
HISTORY_JSON_PATH = Path("reports") / "figures" / "adaptive_30r_training_history.json"


def load_global_validation_data(
    x_path: Path = GLOBAL_X_VAL_PATH,
    y_path: Path = GLOBAL_Y_VAL_PATH,
    expected_features: int = INPUT_SIZE,
    batch_size: int = GLOBAL_VAL_BATCH_SIZE,
) -> Tuple[DataLoader, int]:
    """
    Load the pre-scaled common global validation dataset without applying any
    additional scaling, validate its schema and labels, and return a DataLoader.
    """
    if not x_path.exists():
        raise FileNotFoundError(f"Global validation features file not found: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"Global validation labels file not found: {y_path}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    X_val_df = pd.read_pickle(x_path)
    y_val_obj = pd.read_pickle(y_path)

    if X_val_df is None or len(X_val_df) == 0:
        raise ValueError(f"Global validation dataset {x_path} is empty.")

    X_arr = np.asarray(X_val_df, dtype=np.float32)
    y_arr = np.asarray(y_val_obj).reshape(-1)

    if X_arr.ndim != 2 or X_arr.shape[1] != expected_features:
        raise ValueError(
            f"Global validation feature shape mismatch: expected (*, {expected_features}), "
            f"got {X_arr.shape}."
        )
    if len(y_arr) != len(X_arr):
        raise ValueError(
            f"Global validation row mismatch: X has {len(X_arr)} rows, y has {len(y_arr)} rows."
        )
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("Global validation features contain NaN or infinite values.")

    unique_labels = set(np.unique(y_arr).tolist())
    if not unique_labels.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(f"Global validation labels must be binary {{0, 1}}, found {unique_labels}.")

    y_tensor = torch.tensor(y_arr.astype(np.float32), dtype=torch.float32).view(-1, 1)
    X_tensor = torch.tensor(X_arr, dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(X_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=False,
    )
    return loader, len(X_arr)


def evaluate_global_validation(
    model: FraudDNN,
    val_loader: DataLoader,
    threshold: float = GLOBAL_VAL_THRESHOLD,
) -> Dict[str, Any]:
    """
    Evaluate the aggregated global FraudDNN on the common global validation set.
    Computes unweighted BCEWithLogitsLoss, ROC-AUC, PR-AUC, precision, recall, F1.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Classification threshold must be in (0, 1), got {threshold}")

    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    total_samples = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            logits = model(X_batch)
            if not torch.all(torch.isfinite(logits)):
                raise RuntimeError("Non-finite logits produced during global validation.")
            loss = criterion(logits, y_batch)
            total_loss += float(loss.item())
            total_samples += int(y_batch.shape[0])

            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(y_batch.squeeze(-1).cpu().numpy())

    if total_samples == 0:
        raise ValueError("Global validation loader yielded zero samples.")

    avg_bce_loss = total_loss / total_samples
    y_true = np.concatenate(all_targets).astype(int)
    y_prob = np.concatenate(all_probs)

    if not np.all(np.isfinite(y_prob)):
        raise RuntimeError("Non-finite probabilities produced during global validation.")

    if len(np.unique(y_true)) > 1:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    else:
        roc_auc = 0.5
        pr_auc = float(y_true.mean())

    preds = (y_prob >= threshold).astype(int)
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))

    return {
        "dataset": str(GLOBAL_X_VAL_PATH).replace("\\", "/"),
        "num_samples": total_samples,
        "threshold": float(threshold),
        "bce_loss": round(float(avg_bce_loss), 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
    }


def model_to_params(model: FraudDNN) -> List[np.ndarray]:
    return [v.detach().cpu().numpy() for v in model.state_dict().values()]


def params_to_model(params: List[np.ndarray], model: FraudDNN) -> FraudDNN:
    state_dict = model.state_dict()
    for key, arr in zip(state_dict.keys(), params):
        state_dict[key] = torch.tensor(arr, dtype=state_dict[key].dtype)
    model.load_state_dict(state_dict)
    return model


def check_params(params: List[np.ndarray], round_num: int) -> None:
    for i, arr in enumerate(params):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Round {round_num}: Non-finite values in tensor {i}.")


def check_model_outputs(model: FraudDNN) -> float:
    model.eval()
    with torch.no_grad():
        dummy_in = torch.randn(64, INPUT_SIZE)
        dummy_out = torch.sigmoid(model(dummy_in)).squeeze()
        return float(dummy_out.std().item())


def save_checkpoint(model: FraudDNN, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def save_training_plots(
    round_local_avg_losses: Dict[int, float],
    round_client_losses: Dict[int, List[float]],
    round_client_weights: Dict[int, List[float]],
    round_global_metrics: Dict[int, Dict[str, Any]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available – skipping adaptive training plots.")
        return

    rounds = sorted(round_local_avg_losses.keys())
    if not rounds:
        return

    # 1. Local Client Validation Loss Plot (kept separate from Global Validation)
    fig, ax = plt.subplots(figsize=(11, 5))
    for cid in range(NUM_CLIENTS):
        c_losses = [round_client_losses[r][cid] for r in rounds]
        ax.plot(
            rounds,
            c_losses,
            linewidth=0.9,
            alpha=0.45,
            label=f"Client {cid} Local Val Loss",
        )
    ax.plot(
        rounds,
        [round_local_avg_losses[r] for r in rounds],
        marker="o",
        linewidth=2.2,
        markersize=4,
        color="#059669",
        label="Adaptive Weighted Local Val Loss",
    )
    ax.set_xlabel("Federated Round", fontsize=11)
    ax.set_ylabel("Local Validation BCEWithLogitsLoss", fontsize=11)
    ax.set_title("Adaptive FedAvg — Held-Out Local Client Validation Loss per Round", fontsize=12)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    LOSS_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(LOSS_PLOT_PATH, dpi=150)
    plt.close(fig)

    # 2. Global Validation Loss Plot (Common X_val_dnn.pkl)
    if round_global_metrics:
        g_losses = [round_global_metrics[r]["bce_loss"] for r in rounds]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(
            rounds,
            g_losses,
            marker="o",
            linewidth=2.2,
            markersize=4.5,
            color="#2563EB",
            label="Global Validation BCEWithLogitsLoss",
        )
        ax.set_xlabel("Federated Round", fontsize=11)
        ax.set_ylabel("Global Validation BCEWithLogitsLoss", fontsize=11)
        ax.set_title("Adaptive FedAvg — Global Model Validation Loss (X_val_dnn)", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(GLOBAL_VAL_LOSS_PLOT_PATH, dpi=150)
        plt.close(fig)

        # 3. Global Validation ROC-AUC & PR-AUC Plot
        g_roc = [round_global_metrics[r]["roc_auc"] for r in rounds]
        g_pr = [round_global_metrics[r]["pr_auc"] for r in rounds]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.plot(rounds, g_roc, marker="o", linewidth=2.0, markersize=4, color="#7C3AED")
        ax1.set_xlabel("Federated Round", fontsize=11)
        ax1.set_ylabel("ROC-AUC", fontsize=11)
        ax1.set_title("Global Validation ROC-AUC per Round", fontsize=11)
        ax1.grid(True, alpha=0.3)

        ax2.plot(rounds, g_pr, marker="s", linewidth=2.0, markersize=4, color="#DC2626")
        ax2.set_xlabel("Federated Round", fontsize=11)
        ax2.set_ylabel("PR-AUC", fontsize=11)
        ax2.set_title("Global Validation PR-AUC per Round", fontsize=11)
        ax2.grid(True, alpha=0.3)

        fig.suptitle("Adaptive FedAvg — Common Global Validation Discrimination Curves", fontsize=12)
        fig.tight_layout()
        fig.savefig(GLOBAL_VAL_AUC_PLOT_PATH, dpi=150)
        plt.close(fig)

    # 4. Client Adaptive Weights Evolution Plot
    fig, ax = plt.subplots(figsize=(11, 5))
    for cid in range(NUM_CLIENTS):
        c_weights = [round_client_weights[r][cid] for r in rounds]
        ax.plot(
            rounds,
            c_weights,
            marker="s",
            markersize=3,
            linewidth=1.8,
            label=f"Bank Client {cid}",
        )
    ax.set_xlabel("Federated Round", fontsize=11)
    ax.set_ylabel("Adaptive Aggregation Weight (α_k)", fontsize=11)
    ax.set_title("Adaptive Aggregation — Client Weight Evolution", fontsize=12)
    ax.set_ylim(0.0, 0.50)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(WEIGHTS_PLOT_PATH, dpi=150)
    plt.close(fig)


def run_adaptive_simulation(
    num_rounds: int = NUM_ROUNDS,
    local_epochs: int = LOCAL_EPOCHS,
    save_artifacts: bool = True,
    global_val_threshold: float = GLOBAL_VAL_THRESHOLD,
) -> Dict[str, Any]:
    if num_rounds < 1:
        raise ValueError(f"num_rounds must be >= 1, got {num_rounds}")
    if local_epochs < 1:
        raise ValueError(f"local_epochs must be >= 1, got {local_epochs}")
    if not (0.0 < global_val_threshold < 1.0):
        raise ValueError(f"global_val_threshold must be in (0, 1), got {global_val_threshold}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Load common global validation dataset once (already scaled; no extra scaling)
    global_val_loader, global_val_count = load_global_validation_data()
    print(f"Loaded global validation set: {global_val_count:,} rows ({GLOBAL_X_VAL_PATH})")

    clients = [
        AdaptiveFraudClient(
            client_id=cid,
            val_ratio=VAL_RATIO,
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            seed=SEED,
        )
        for cid in range(NUM_CLIENTS)
    ]

    global_model = FraudDNN(input_size=INPUT_SIZE)
    global_params = model_to_params(global_model)
    aggregator = AdaptiveAggregator()

    round_local_avg_losses: Dict[int, float] = {}
    round_client_losses: Dict[int, List[float]] = {}
    round_client_weights: Dict[int, List[float]] = {}
    round_global_metrics: Dict[int, Dict[str, Any]] = {}
    history: List[Dict[str, Any]] = []

    for rnd in range(1, num_rounds + 1):
        print(f"\n{'─'*65}")
        print(f"  ADAPTIVE ROUND {rnd:02d} / {num_rounds}")
        print(f"{'─'*65}")

        client_records = []
        round_local_losses = []

        for client in clients:
            returned_params, train_samples, _ = client.fit(
                parameters=global_params,
                config={
                    "local_epochs": local_epochs,
                    "proximal_mu": PROXIMAL_MU,
                    "learning_rate": LEARNING_RATE,
                    "server_round": rnd,
                },
            )

            # Evaluate returned model strictly on client's held-out local validation split
            local_val_loss, local_val_samples, local_val_metrics = client.evaluate(
                parameters=returned_params,
                config={},
            )
            round_local_losses.append(local_val_loss)

            client_records.append({
                "client_id": client.client_id,
                "params": returned_params,
                "num_samples": train_samples,
                "val_samples": local_val_samples,
                "val_metrics": local_val_metrics,
            })

        global_params, diagnostics = aggregator.aggregate(
            round_num=rnd,
            global_params=global_params,
            client_records=client_records,
        )

        check_params(global_params, rnd)
        global_model = params_to_model(global_params, global_model)
        out_std = check_model_outputs(global_model)

        # Evaluate aggregated global model on common global validation dataset
        global_val_metrics = evaluate_global_validation(
            model=global_model,
            val_loader=global_val_loader,
            threshold=global_val_threshold,
        )

        weights_this_round = [c["final_weight"] for c in diagnostics["clients"]]
        adaptive_weighted_local_val_loss = sum(
            loss * w for loss, w in zip(round_local_losses, weights_this_round)
        )

        round_local_avg_losses[rnd] = adaptive_weighted_local_val_loss
        round_client_losses[rnd] = round_local_losses
        round_client_weights[rnd] = weights_this_round
        round_global_metrics[rnd] = global_val_metrics

        diagnostics["adaptive_weighted_local_val_loss"] = round(
            float(adaptive_weighted_local_val_loss), 6
        )
        diagnostics["global_validation"] = global_val_metrics
        diagnostics["output_std"] = round(float(out_std), 6)
        history.append(diagnostics)

        for c in diagnostics["clients"]:
            print(
                f"  Client {c['client_id']} | local_val_loss={c['val_loss']:.4f} | "
                f"local_PR-AUC={c['val_pr_auc']:.4f} | cos={c['cosine_alignment']:+.3f} | "
                f"α={c['final_weight']:.4f}"
            )
        print(
            f"  [Round {rnd:02d}] adaptive_weighted_local_val_loss={adaptive_weighted_local_val_loss:.4f} | "
            f"output_std={out_std:.4f}"
        )
        print(
            f"  [Global Val | τ={global_val_metrics['threshold']:.2f}] "
            f"BCE={global_val_metrics['bce_loss']:.4f} | "
            f"ROC-AUC={global_val_metrics['roc_auc']:.4f} | "
            f"PR-AUC={global_val_metrics['pr_auc']:.4f} | "
            f"P={global_val_metrics['precision']:.4f} | "
            f"R={global_val_metrics['recall']:.4f} | "
            f"F1={global_val_metrics['f1_score']:.4f}"
        )

        if save_artifacts:
            save_checkpoint(global_model, MODEL_SAVE_PATH)

    if save_artifacts:
        save_training_plots(
            round_local_avg_losses=round_local_avg_losses,
            round_client_losses=round_client_losses,
            round_client_weights=round_client_weights,
            round_global_metrics=round_global_metrics,
        )
        HISTORY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"\nSaved adaptive checkpoint -> {MODEL_SAVE_PATH}")
        print(f"Saved training history    -> {HISTORY_JSON_PATH}")

    return {
        "model_path": str(MODEL_SAVE_PATH),
        "rounds": num_rounds,
        "history": history,
    }


if __name__ == "__main__":
    print("=" * 65)
    print("  Adaptive Federated Learning – 30 Rounds")
    print("  (held-out local validation + common global validation)")
    print("=" * 65)
    if MODEL_SAVE_PATH.exists():
        print(
            f"\nWARNING: {MODEL_SAVE_PATH} already exists.\n"
            "Delete it manually to retrain from scratch.\n"
        )
        sys.exit(0)

    run_adaptive_simulation()
