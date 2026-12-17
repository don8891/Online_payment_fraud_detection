# ============================================================
# tests/test_adaptive_federated.py
#
# Tests for Adaptive Federated Learning components:
#   1. AdaptiveFraudClient strict train/val split isolation
#   2. adaptive_metrics (size, performance, update quality, reliability)
#   3. AdaptiveAggregator weight normalization & NaN quarantine
#   4. End-to-end 1-round adaptive fit/evaluate/aggregate dry run
# ============================================================

import sys
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from federated.adaptive_aggregator import AdaptiveAggregator
from federated.adaptive_client import AdaptiveFraudClient
from federated.adaptive_metrics import (
    are_params_finite,
    compute_performance_scores,
    compute_size_scores,
    compute_update_quality_scores,
)
from federated.model import FraudDNN


def test_adaptive_client_strict_train_val_split():
    """Verify AdaptiveFraudClient isolates 80% train and 20% stratified validation splits."""
    client = AdaptiveFraudClient(client_id=0, val_ratio=0.20, seed=42)
    total = len(client.X_train) + len(client.X_val)
    assert total == 80494
    assert abs(len(client.X_val) / total - 0.20) < 0.005

    # Ensure stratified fraud rate is preserved in both splits (~0.90%)
    train_rate = client.y_train.mean().item()
    val_rate = client.y_val.mean().item()
    assert abs(train_rate - val_rate) < 0.002

    # Ensure pos_weight matches train split strictly
    train_pos = client.y_train.sum().item()
    train_neg = len(client.y_train) - train_pos
    assert abs(client.pos_weight.item() - (train_neg / train_pos)) < 1e-4


def test_adaptive_metrics_scoring_and_quarantine():
    """Verify size, performance, update quality scoring and opposing-update penalization."""
    valid_mask = [True, True, False]
    size_scores = compute_size_scores([1000, 3000, 5000], valid_mask)
    assert abs(sum(size_scores) - 1.0) < 1e-6
    assert size_scores[2] == 0.0
    assert size_scores[1] > size_scores[0]

    perf_scores = compute_performance_scores(
        [
            {"val_pr_auc": 0.20, "val_roc_auc": 0.72, "val_loss": 0.80},
            {"val_pr_auc": 0.45, "val_roc_auc": 0.85, "val_loss": 0.50},
            {"val_pr_auc": 0.99, "val_roc_auc": 0.99, "val_loss": 0.01},  # masked out
        ],
        valid_mask,
    )
    assert abs(sum(perf_scores) - 1.0) < 1e-6
    assert perf_scores[1] > perf_scores[0]
    assert perf_scores[2] == 0.0

    global_p = [np.zeros((4, 2), dtype=np.float32)]
    aligned_a = [np.ones((4, 2), dtype=np.float32) * 0.1]
    aligned_b = [np.ones((4, 2), dtype=np.float32) * 0.12]
    opposing_c = [np.ones((4, 2), dtype=np.float32) * -1.5]
    u_scores, diag = compute_update_quality_scores(
        global_params=global_p,
        client_params_list=[aligned_a, aligned_b, opposing_c],
        num_samples_list=[100, 100, 20],
        valid_mask=[True, True, True],
    )
    assert abs(sum(u_scores) - 1.0) < 1e-6
    assert u_scores[2] < u_scores[0]
    assert diag["cosine_alignments"][2] < 0.0


def test_adaptive_aggregator_quarantines_nan_and_normalizes():
    """Verify AdaptiveAggregator excludes non-finite client updates and sums weights to 1.0."""
    aggregator = AdaptiveAggregator()
    global_params = [np.zeros((8, 4), dtype=np.float32)]

    good_1 = [np.ones((8, 4), dtype=np.float32) * 0.05]
    good_2 = [np.ones((8, 4), dtype=np.float32) * 0.07]
    corrupted = [np.full((8, 4), np.nan, dtype=np.float32)]

    records = [
        {
            "client_id": 0,
            "params": good_1,
            "num_samples": 1000,
            "val_metrics": {"val_loss": 0.65, "val_roc_auc": 0.78, "val_pr_auc": 0.25},
        },
        {
            "client_id": 1,
            "params": good_2,
            "num_samples": 2000,
            "val_metrics": {"val_loss": 0.50, "val_roc_auc": 0.84, "val_pr_auc": 0.42},
        },
        {
            "client_id": 2,
            "params": corrupted,
            "num_samples": 3000,
            "val_metrics": {"val_loss": 0.10, "val_roc_auc": 0.99, "val_pr_auc": 0.99},
        },
    ]

    agg_params, diag = aggregator.aggregate(round_num=1, global_params=global_params, client_records=records)
    assert are_params_finite(agg_params)
    assert diag["clients"][2]["valid"] is False
    assert diag["clients"][2]["final_weight"] == 0.0
    total_w = sum(c["final_weight"] for c in diag["clients"])
    assert abs(total_w - 1.0) < 1e-3
    assert diag["clients"][1]["final_weight"] > diag["clients"][0]["final_weight"]


def test_adaptive_end_to_end_single_round_dry_run():
    """Run 1 fast local epoch across 2 real bank clients and verify held-out evaluation + aggregation."""
    torch.manual_seed(42)
    clients = [
        AdaptiveFraudClient(client_id=0, val_ratio=0.20, batch_size=1024, seed=42),
        AdaptiveFraudClient(client_id=4, val_ratio=0.20, batch_size=1024, seed=42),
    ]
    global_model = FraudDNN(input_size=421)
    global_params = [v.detach().cpu().numpy() for v in global_model.state_dict().values()]
    aggregator = AdaptiveAggregator()

    records = []
    for c in clients:
        params, n_train, fit_metrics = c.fit(
            global_params,
            {"local_epochs": 1, "proximal_mu": 0.0, "learning_rate": 0.001},
        )
        assert "train_loss" in fit_metrics
        val_loss, n_val, val_metrics = c.evaluate(params, {})
        assert n_val == len(c.X_val)
        assert 0.0 <= val_metrics["val_roc_auc"] <= 1.0
        assert 0.0 <= val_metrics["val_pr_auc"] <= 1.0
        records.append({
            "client_id": c.client_id,
            "params": params,
            "num_samples": n_train,
            "val_metrics": val_metrics,
        })

    agg_params, diag = aggregator.aggregate(round_num=1, global_params=global_params, client_records=records)
    assert are_params_finite(agg_params)
    assert len(diag["clients"]) == 2
    assert abs(sum(c["final_weight"] for c in diag["clients"]) - 1.0) < 1e-3


def test_global_validation_loader_and_evaluator():
    """Verify global validation loading without rescaling and full metric computation."""
    from federated.simulation_adaptive_30r import (
        GLOBAL_VAL_THRESHOLD,
        evaluate_global_validation,
        load_global_validation_data,
        run_adaptive_simulation,
    )

    val_loader, count = load_global_validation_data()
    assert count == 88581

    model = FraudDNN(input_size=421)
    metrics = evaluate_global_validation(model, val_loader, threshold=GLOBAL_VAL_THRESHOLD)
    assert metrics["num_samples"] == 88581
    assert metrics["threshold"] == GLOBAL_VAL_THRESHOLD
    for key in ("bce_loss", "roc_auc", "pr_auc", "precision", "recall", "f1_score"):
        assert key in metrics and np.isfinite(metrics[key])

    # Verify input validation errors
    for bad_call in (
        lambda: run_adaptive_simulation(num_rounds=0, save_artifacts=False),
        lambda: run_adaptive_simulation(local_epochs=0, save_artifacts=False),
        lambda: run_adaptive_simulation(global_val_threshold=1.5, save_artifacts=False),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError for invalid simulation argument")
        except ValueError:
            pass
