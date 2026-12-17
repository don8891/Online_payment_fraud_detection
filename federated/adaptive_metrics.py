# ============================================================
# federated/adaptive_metrics.py
#
# Computes per-client normalized quality signals for Adaptive
# Federated Aggregation:
#   1. Data size proportionality (s_k)
#   2. Held-out local validation performance (p_k)
#   3. Model update quality & directional alignment (u_k)
#   4. Historical client reliability via EMA tracking (r_k)
# ============================================================

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np


def flatten_params(params: List[np.ndarray]) -> np.ndarray:
    """Flatten a list of parameter tensors into a single float64 1D vector."""
    return np.concatenate([arr.astype(np.float64).ravel() for arr in params])


def are_params_finite(params: List[np.ndarray]) -> bool:
    """Verify every tensor in a client update contains only finite values."""
    return all(np.all(np.isfinite(arr)) for arr in params)


def normalize_scores(scores: List[float], mask: List[bool] | None = None) -> List[float]:
    """
    Normalize non-negative scores across active/valid clients so they sum to 1.0.
    Falls back to uniform distribution over valid clients if total is zero.
    """
    n = len(scores)
    if n == 0:
        return []

    if mask is None:
        mask = [True] * n

    masked = [max(0.0, float(s)) if ok else 0.0 for s, ok in zip(scores, mask)]
    total = sum(masked)
    if total <= 1e-12:
        valid_count = sum(1 for ok in mask if ok)
        if valid_count == 0:
            return [1.0 / n] * n
        return [1.0 / valid_count if ok else 0.0 for ok in mask]

    return [val / total for val in masked]


def compute_size_scores(num_samples_list: List[int], valid_mask: List[bool]) -> List[float]:
    """1. Data size factor s_k proportional to client training sample counts."""
    return normalize_scores([float(n) for n in num_samples_list], valid_mask)


def compute_performance_scores(
    val_metrics_list: List[Dict[str, float]],
    valid_mask: List[bool],
) -> List[float]:
    """
    2. Local validation performance factor p_k based on held-out local validation:
       q_k = 0.50 * val_pr_auc + 0.30 * val_roc_auc + 0.20 * (1 / (1 + val_loss))
    PR-AUC receives highest emphasis due to severe class imbalance in fraud detection.
    """
    raw_perf: List[float] = []
    for metrics, ok in zip(val_metrics_list, valid_mask):
        if not ok:
            raw_perf.append(0.0)
            continue
        pr_auc = float(metrics.get("val_pr_auc", 0.0))
        roc_auc = float(metrics.get("val_roc_auc", 0.5))
        val_loss = float(metrics.get("val_loss", 1.0))
        if not (math.isfinite(pr_auc) and math.isfinite(roc_auc) and math.isfinite(val_loss)):
            raw_perf.append(0.0)
            continue
        inv_loss = 1.0 / (1.0 + max(0.0, val_loss))
        composite = 0.50 * max(0.0, pr_auc) + 0.30 * max(0.0, roc_auc) + 0.20 * inv_loss
        raw_perf.append(max(1e-6, composite))

    return normalize_scores(raw_perf, valid_mask)


def compute_update_quality_scores(
    global_params: List[np.ndarray],
    client_params_list: List[List[np.ndarray]],
    num_samples_list: List[int],
    valid_mask: List[bool],
) -> TupleListDict:
    """
    3. Update quality factor u_k combining:
       - Cosine alignment between client update Δw_k and sample-weighted consensus Δw̄
       - Magnitude stability penalty (downweights exploding updates relative to median norm)
    """
    global_vec = flatten_params(global_params)
    deltas: List[np.ndarray] = []
    norms: List[float] = []

    for params, ok in zip(client_params_list, valid_mask):
        if not ok:
            deltas.append(np.zeros_like(global_vec))
            norms.append(0.0)
            continue
        delta = flatten_params(params) - global_vec
        norm = float(np.linalg.norm(delta))
        deltas.append(delta)
        norms.append(norm)

    # Consensus update direction using sample-weighted UNIT-normalized deltas
    # so a single exploding/outlier norm cannot hijack the consensus direction.
    consensus = np.zeros_like(global_vec)
    valid_samples = sum(n for n, nm, ok in zip(num_samples_list, norms, valid_mask) if ok and nm > 1e-12)
    if valid_samples > 0:
        for delta, n, nm, ok in zip(deltas, num_samples_list, norms, valid_mask):
            if ok and nm > 1e-12:
                consensus += (n / valid_samples) * (delta / nm)

    consensus_norm = float(np.linalg.norm(consensus))
    valid_norms = [nm for nm, ok in zip(norms, valid_mask) if ok and nm > 0]
    median_norm = float(np.median(valid_norms)) if valid_norms else 1.0
    median_norm = max(median_norm, 1e-8)

    raw_quality: List[float] = []
    cosines: List[float] = []

    for delta, norm, ok in zip(deltas, norms, valid_mask):
        if not ok or norm <= 1e-12:
            raw_quality.append(0.0)
            cosines.append(0.0)
            continue

        if consensus_norm <= 1e-12:
            cos_sim = 1.0
        else:
            cos_sim = float(np.dot(delta, consensus) / (norm * consensus_norm))
            cos_sim = max(-1.0, min(1.0, cos_sim))

        # Map cosine [-1, 1] -> [0.05, 1.0] (penalize opposing updates strongly without zeroing mild divergence)
        alignment_score = max(0.05, 0.5 * (cos_sim + 1.0))

        # Dampen abnormally huge parameter jumps (> 2x median norm)
        norm_ratio = norm / median_norm
        stability_score = 1.0 if norm_ratio <= 2.0 else max(0.2, 2.0 / norm_ratio)

        raw_quality.append(alignment_score * stability_score)
        cosines.append(round(cos_sim, 6))

    normalized = normalize_scores(raw_quality, valid_mask)
    diagnostics = {
        "cosine_alignments": cosines,
        "update_norms": [round(nm, 4) for nm in norms],
    }
    return normalized, diagnostics


def compute_round_health_scores(
    val_metrics_list: List[Dict[str, float]],
    prev_val_losses: Dict[int, float],
    client_ids: List[int],
    cosines: List[float],
    valid_mask: List[bool],
) -> List[float]:
    """
    Compute single-round client health in [0, 1] used to update historical reliability EMA:
      - Finite update check
      - Validation loss stability (penalizes sudden loss spikes > 25%)
      - Positive/non-opposing gradient alignment
    """
    health_scores: List[float] = []
    for cid, metrics, cos_sim, ok in zip(client_ids, val_metrics_list, cosines, valid_mask):
        if not ok:
            health_scores.append(0.0)
            continue

        val_loss = float(metrics.get("val_loss", 1.0))
        prev_loss = prev_val_losses.get(cid)
        if prev_loss is not None and prev_loss > 0:
            loss_ratio = val_loss / prev_loss
            loss_stability = 1.0 if loss_ratio <= 1.15 else max(0.2, 1.15 / loss_ratio)
        else:
            loss_stability = 1.0

        alignment_health = max(0.1, 0.5 * (cos_sim + 1.0))
        health = 0.6 * loss_stability + 0.4 * alignment_health
        health_scores.append(max(0.0, min(1.0, health)))

    return health_scores


TupleListDict = tuple[List[float], Dict[str, Any]]
