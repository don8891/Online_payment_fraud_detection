# ============================================================
# federated/adaptive_aggregator.py
#
# Multi-Factor Adaptive Federated Aggregation Engine:
#   α_k = w_size * s_k + w_perf * p_k + w_qual * u_k + w_rel * r_k
#
# Balances:
#   - Client data volume (s_k)
#   - Held-out local validation performance (p_k)
#   - Update directional alignment & norm stability (u_k)
#   - Historical EMA client reliability (r_k)
# ============================================================

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from federated.adaptive_metrics import (
    are_params_finite,
    compute_performance_scores,
    compute_round_health_scores,
    compute_size_scores,
    compute_update_quality_scores,
    normalize_scores,
)


class AdaptiveAggregator:
    """
    Multi-factor adaptive aggregator for heterogeneous multi-bank FL.
    Quarantines non-finite client updates and enforces a minimum participation
    floor for healthy clients so smaller banks are not starved out.
    """

    def __init__(
        self,
        w_size: float = 0.25,
        w_perf: float = 0.30,
        w_quality: float = 0.25,
        w_reliability: float = 0.20,
        reliability_ema_beta: float = 0.70,
        min_healthy_weight: float = 0.05,
    ):
        total_w = w_size + w_perf + w_quality + w_reliability
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"Adaptive weights must sum to 1.0, got {total_w:.4f}.")

        self.w_size = w_size
        self.w_perf = w_perf
        self.w_quality = w_quality
        self.w_reliability = w_reliability
        self.reliability_ema_beta = reliability_ema_beta
        self.min_healthy_weight = min_healthy_weight

        # Stateful per-client trackers across rounds
        self.reliability_ema: Dict[int, float] = {}
        self.prev_val_losses: Dict[int, float] = {}

    def aggregate(
        self,
        round_num: int,
        global_params: List[np.ndarray],
        client_records: List[Dict[str, Any]],
    ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Aggregate client model updates using adaptive multi-factor weights.

        Parameters
        ----------
        round_num : int
        global_params : list of np.ndarray (global parameters at start of round)
        client_records : list of dicts, each containing:
            - client_id: int
            - params: List[np.ndarray]
            - num_samples: int
            - val_metrics: dict with val_loss, val_roc_auc, val_pr_auc, val_f1

        Returns
        -------
        aggregated_params : List[np.ndarray]
        diagnostics : dict containing per-client factor breakdown and final weights
        """
        if not client_records:
            raise ValueError("Cannot aggregate with zero client records.")

        client_ids = [int(rec["client_id"]) for rec in client_records]
        client_params_list = [rec["params"] for rec in client_records]
        num_samples_list = [int(rec["num_samples"]) for rec in client_records]
        val_metrics_list = [rec.get("val_metrics", {}) for rec in client_records]

        # Quarantine any client with non-finite parameters
        valid_mask = [are_params_finite(params) for params in client_params_list]
        if not any(valid_mask):
            raise RuntimeError(f"Round {round_num}: all client updates contain non-finite values.")

        # 1. Size scores (s_k)
        s_scores = compute_size_scores(num_samples_list, valid_mask)

        # 2. Local held-out validation performance scores (p_k)
        p_scores = compute_performance_scores(val_metrics_list, valid_mask)

        # 3. Update directional quality & norm stability scores (u_k)
        u_scores, qual_diag = compute_update_quality_scores(
            global_params=global_params,
            client_params_list=client_params_list,
            num_samples_list=num_samples_list,
            valid_mask=valid_mask,
        )

        # 4. Historical reliability EMA update & normalization (r_k)
        round_health = compute_round_health_scores(
            val_metrics_list=val_metrics_list,
            prev_val_losses=self.prev_val_losses,
            client_ids=client_ids,
            cosines=qual_diag["cosine_alignments"],
            valid_mask=valid_mask,
        )

        raw_rel_scores: List[float] = []
        for cid, health, ok in zip(client_ids, round_health, valid_mask):
            prev_rel = self.reliability_ema.get(cid, 1.0)
            updated_rel = (
                self.reliability_ema_beta * prev_rel
                + (1.0 - self.reliability_ema_beta) * health
            )
            self.reliability_ema[cid] = updated_rel
            raw_rel_scores.append(updated_rel if ok else 0.0)

        r_scores = normalize_scores(raw_rel_scores, valid_mask)

        # Update previous validation losses for next round
        for cid, metrics, ok in zip(client_ids, val_metrics_list, valid_mask):
            if ok and "val_loss" in metrics:
                self.prev_val_losses[cid] = float(metrics["val_loss"])

        # Composite adaptive weights
        raw_alpha = [
            (
                self.w_size * s
                + self.w_perf * p
                + self.w_quality * u
                + self.w_reliability * r
            )
            if ok
            else 0.0
            for s, p, u, r, ok in zip(s_scores, p_scores, u_scores, r_scores, valid_mask)
        ]

        # Enforce minimum floor for healthy clients and re-normalize to 1.0
        healthy_count = sum(1 for ok in valid_mask if ok)
        effective_floor = min(self.min_healthy_weight, 0.5 / max(1, healthy_count))
        floored_alpha = [
            max(effective_floor, a) if ok else 0.0
            for a, ok in zip(raw_alpha, valid_mask)
        ]
        final_weights = normalize_scores(floored_alpha, valid_mask)

        # Weighted parameter aggregation in float64 precision
        aggregated = [np.zeros_like(arr, dtype=np.float64) for arr in client_params_list[0]]
        for params, weight in zip(client_params_list, final_weights):
            if weight <= 0.0:
                continue
            for idx, arr in enumerate(params):
                aggregated[idx] += weight * arr.astype(np.float64)

        aggregated_f32 = [arr.astype(np.float32) for arr in aggregated]

        per_client_summary = []
        for i, cid in enumerate(client_ids):
            per_client_summary.append({
                "client_id": cid,
                "valid": valid_mask[i],
                "num_samples": num_samples_list[i],
                "size_score": round(s_scores[i], 4),
                "perf_score": round(p_scores[i], 4),
                "quality_score": round(u_scores[i], 4),
                "reliability_score": round(r_scores[i], 4),
                "final_weight": round(final_weights[i], 4),
                "cosine_alignment": qual_diag["cosine_alignments"][i],
                "update_norm": qual_diag["update_norms"][i],
                "val_loss": val_metrics_list[i].get("val_loss"),
                "val_roc_auc": val_metrics_list[i].get("val_roc_auc"),
                "val_pr_auc": val_metrics_list[i].get("val_pr_auc"),
            })

        diagnostics = {
            "round": round_num,
            "weights_config": {
                "w_size": self.w_size,
                "w_perf": self.w_perf,
                "w_quality": self.w_quality,
                "w_reliability": self.w_reliability,
            },
            "clients": per_client_summary,
        }
        return aggregated_f32, diagnostics
