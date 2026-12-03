# ============================================================
# data_engine/schema_validator.py
#
# Validates uploaded CSV structure, mapped schema coverage,
# and data integrity before passing inputs to FeatureAdapter.
# ============================================================

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


REQUIRED_FEATURES: List[str] = [
    "TransactionAmt",
]


def validate_schema(mapping_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate a mapping_result produced by map_columns() against REQUIRED_FEATURES.
    """
    mapping = mapping_result.get("mapping", {})
    missing_features = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in mapping
    ]
    is_valid = len(missing_features) == 0
    return {
        "is_valid": is_valid,
        "mapped_features": list(mapping.keys()),
        "missing_features": missing_features,
        "unmatched_columns": mapping_result.get("unmatched_columns", []),
    }


class SchemaValidator:
    """
    Validates mapped CSV datasets for compatibility and prediction reliability
    against the 421-feature FedAvg 30R FraudDNN inference pipeline.
    """

    CONTEXT_FEATURES = {
        "TransactionDT", "ProductCD",
        "card1", "card2", "card3", "card4", "card5", "card6",
        "addr1", "addr2", "dist1", "dist2",
        "P_emaildomain", "R_emaildomain",
        "DeviceType", "DeviceInfo",
    }

    def __init__(self, min_mapped_features: int = 3):
        self.min_mapped_features = min_mapped_features

    @staticmethod
    def _assess_feature_groups(mapped_targets: List[str]) -> Dict[str, Any]:
        target_set = set(mapped_targets)
        v_count = sum(1 for c in target_set if c.startswith("V") and c[1:].isdigit())
        c_count = sum(1 for c in target_set if c.startswith("C") and c[1:].isdigit())
        d_count = sum(1 for c in target_set if c.startswith("D") and c[1:].isdigit())
        m_count = sum(1 for c in target_set if c.startswith("M") and c[1:].isdigit())
        id_count = sum(1 for c in target_set if c.startswith("id_"))
        card_count = sum(1 for c in target_set if c.startswith("card"))

        missing_groups: List[str] = []
        if v_count == 0:
            missing_groups.append("Transaction History & Velocity (V1-V339)")
        if c_count == 0:
            missing_groups.append("Activity Frequency Counters (C1-C14)")
        if d_count == 0:
            missing_groups.append("Temporal Activity Deltas (D1-D15)")
        if m_count == 0:
            missing_groups.append("Verification Match Flags (M1-M9)")
        if id_count == 0 and "DeviceType" not in target_set and "DeviceInfo" not in target_set:
            missing_groups.append("Device & Identity Telemetry (DeviceType, DeviceInfo, id_01-id_38)")

        behavioral_present = v_count + c_count + d_count
        if len(target_set) >= 350 and behavioral_present >= 250:
            reliability = "HIGH"
        elif behavioral_present >= 20 and card_count >= 2:
            reliability = "MEDIUM"
        else:
            reliability = "LOW"

        return {
            "reliability_level": reliability,
            "present_group_counts": {
                "card": card_count,
                "vesta_V": v_count,
                "counters_C": c_count,
                "deltas_D": d_count,
                "match_M": m_count,
                "identity_id": id_count,
            },
            "missing_behavioral_groups": missing_groups,
        }

    def validate(
        self,
        df: pd.DataFrame,
        mapping_report: Dict[str, Any],
        analysis_report: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate whether the dataset is valid and assess prediction reliability.

        Returns a structured dictionary:
          - is_valid: bool
          - schema_mode: 'ieee_cis_full' | 'ieee_cis_partial' | 'external_bank_mapped' | 'invalid'
          - reliability_level: 'HIGH' | 'MEDIUM' | 'LOW' | 'UNSUPPORTED'
          - errors: list[str]
          - warnings: list[str]
          - missing_information: list[str]
          - coverage_pct: float
        """
        errors: List[str] = []
        warnings: List[str] = []
        missing_info: List[str] = []

        if df is None or df.empty:
            errors.append("The uploaded CSV contains no transaction rows.")
            return {
                "is_valid": False,
                "schema_mode": "invalid",
                "reliability_level": "UNSUPPORTED",
                "errors": errors,
                "warnings": warnings,
                "missing_required_features": ["transaction rows"],
                "missing_information": ["transaction rows"],
                "missing_behavioral_groups": [],
                "mapped_features": 0,
                "imputed_features": mapping_report.get("total_canonical_features", 421),
                "coverage_pct": 0.0,
                "feature_group_coverage": {},
            }

        mapping: Dict[str, str] = mapping_report.get("mapping", {})
        mapped_count = len(mapping)
        total_canonical = mapping_report.get("total_canonical_features", 421)
        coverage_pct = round((mapped_count / max(1, total_canonical)) * 100, 2)

        mapped_targets = list(mapping.values())
        target_set = set(mapped_targets)

        if len(mapped_targets) != len(target_set):
            errors.append("Duplicate target IEEE-CIS features detected in column mapping.")

        # Check required TransactionAmt & numeric integrity
        if "TransactionAmt" not in target_set:
            missing_info.append("TransactionAmt (transaction amount)")
            errors.append(
                "Missing required field: TransactionAmt (transaction amount). "
                "Include an amount column such as TransactionAmt, TransactionAmount, Amount, or Txn_Value."
            )
        else:
            amt_src = next(src for src, tgt in mapping.items() if tgt == "TransactionAmt")
            non_null_amt = df[amt_src].dropna()
            if non_null_amt.empty:
                errors.append(
                    f"Mapped TransactionAmt column '{amt_src}' contains no valid numeric amounts."
                )
            else:
                amt_numeric = pd.to_numeric(non_null_amt, errors="coerce")
                if amt_numeric.isna().any():
                    bad_count = int(amt_numeric.isna().sum())
                    errors.append(
                        f"Mapped TransactionAmt column '{amt_src}' contains {bad_count} invalid non-numeric value(s)."
                    )

        # Validate data types for other mapped core numeric fields
        numeric_core_fields = {"card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2"}
        for src_col, tgt_col in mapping.items():
            if tgt_col in numeric_core_fields:
                non_null_vals = df[src_col].dropna()
                if not non_null_vals.empty:
                    coerced = pd.to_numeric(non_null_vals, errors="coerce")
                    if coerced.isna().mean() > 0.50:
                        errors.append(
                            f"Mapped numeric feature '{tgt_col}' (column '{src_col}') contains invalid non-numeric data types."
                        )

        missing_required_features: List[str] = []
        if "TransactionAmt" not in target_set:
            missing_required_features.append("TransactionAmt")

        # Require minimum recognizable feature overlap and contextual signals
        non_id_context = {
            f for f in target_set if f not in {"TransactionID", "TransactionAmt"}
        }
        if mapped_count < self.min_mapped_features or not non_id_context:
            needed = []
            if "ProductCD" not in target_set:
                needed.append("ProductCD (product/service code)")
            if not any(f.startswith("card") for f in target_set):
                needed.append("card profile (card4 network, card6 credit/debit, or card1 BIN)")
            if "P_emaildomain" not in target_set:
                needed.append("P_emaildomain (payer email domain)")
            if "DeviceType" not in target_set:
                needed.append("DeviceType (desktop/mobile)")
            missing_info.extend(needed)
            if not non_id_context:
                missing_required_features.append("Transaction Context (ProductCD/Card/Email/Device)")
            errors.append(
                f"Unsupported input schema: only {mapped_count} recognizable feature(s) mapped "
                f"(minimum {self.min_mapped_features} including non-ID transaction context required). "
                f"Missing critical information: {', '.join(needed)}."
            )

        # Check conflicts
        conflicts = mapping_report.get("conflicts", [])
        if conflicts:
            conflict_names = ", ".join(c["source_column"] for c in conflicts)
            warnings.append(
                f"Skipped duplicate-target columns during mapping: {conflict_names}."
            )

        group_assessment = self._assess_feature_groups(mapped_targets)

        if errors:
            schema_mode = "invalid"
            reliability_level = "UNSUPPORTED"
        else:
            match_types = {d["match_type"] for d in mapping_report.get("match_details", [])}
            if mapped_count >= 350 and match_types == {"exact"}:
                schema_mode = "ieee_cis_full"
            elif match_types.issubset({"exact"}):
                schema_mode = "ieee_cis_partial"
            else:
                schema_mode = "external_bank_mapped"

            reliability_level = group_assessment["reliability_level"]
            missing_groups = group_assessment["missing_behavioral_groups"]
            if missing_groups:
                missing_info.extend(missing_groups)
                warnings.append(
                    f"Reduced prediction reliability ({reliability_level}): this CSV is missing "
                    f"{len(missing_groups)} behavioral/device feature group(s) "
                    f"[{'; '.join(missing_groups)}] that cannot be inferred from a simple bank CSV. "
                    "Unobserved IEEE-CIS fields will fall back to training medians inside preprocessing."
                )

        if analysis_report and analysis_report.get("missing_cell_ratio", 0.0) > 0.60:
            warnings.append(
                "Uploaded dataset has high missingness (>60% empty cells); "
                "missing attributes will fall back to median/unknown baselines."
            )

        return {
            "is_valid": len(errors) == 0,
            "schema_mode": schema_mode,
            "reliability_level": reliability_level,
            "errors": errors,
            "warnings": warnings,
            "missing_required_features": missing_required_features,
            "missing_information": missing_info,
            "missing_behavioral_groups": group_assessment["missing_behavioral_groups"],
            "mapped_features": mapped_count,
            "imputed_features": max(0, total_canonical - mapped_count),
            "coverage_pct": coverage_pct,
            "feature_group_coverage": group_assessment["present_group_counts"],
        }
