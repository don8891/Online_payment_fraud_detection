# ============================================================
# data_engine/feature_adapter.py
#
# Converts mapped bank CSV data into the exact 421-feature raw
# DataFrame structure and delegates preprocessing ONCE to the
# existing FraudModelService.preprocess_dataframe() pipeline
# (reusing its frozen feature_names, scaler, medians, and
# category_mappings without duplicating them).
# ============================================================

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data_engine.column_mapper import ColumnMapper
from data_engine.csv_analyzer import CSVAnalyzer
from data_engine.feature_dictionary import FeatureDictionary
from data_engine.schema_validator import SchemaValidator


class FeatureAdapter:
    """
    Prepares external bank or IEEE-CIS CSV DataFrames via:
      Column Mapping -> Schema Validation -> Feature Alignment ->
      Existing Preprocessing Pipeline (single pass) -> 421 model features.

    Does NOT create a second scaler or second medians artifact; delegates
    encoding, imputation, and scaling directly to FraudModelService.
    """

    def __init__(
        self,
        model_service: Optional[Any] = None,
        base_dir: Optional[Path] = None,
        min_mapped_features: int = 3,
    ):
        self.base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self._model_service = model_service

        self.feature_dict = FeatureDictionary(base_dir=self.base_dir)
        self.analyzer = CSVAnalyzer()
        self.mapper = ColumnMapper(feature_dict=self.feature_dict)
        self.validator = SchemaValidator(min_mapped_features=min_mapped_features)

    @property
    def model_service(self) -> Any:
        """Lazily resolve the existing FraudModelService singleton."""
        if self._model_service is None:
            from backend.services.model_service import fraud_model

            self._model_service = fraud_model
        return self._model_service

    @property
    def feature_names(self) -> List[str]:
        return list(self.model_service.feature_names)

    def inspect_dataframe(
        self,
        df: pd.DataFrame,
        explicit_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze, map, and validate a DataFrame without running preprocessing.
        """
        df_clean = df.copy()
        df_clean.columns = df_clean.columns.astype(str).str.strip()

        analysis = self.analyzer.analyze_dataframe(df_clean)
        mapping_report = self.mapper.map_columns(
            list(df_clean.columns),
            explicit_overrides=explicit_overrides,
        )
        validation = self.validator.validate(
            df_clean,
            mapping_report=mapping_report,
            analysis_report=analysis,
        )

        return {
            "analysis": analysis,
            "mapping": mapping_report,
            "validation": validation,
        }

    def prepare_aligned_dataframe(
        self,
        df: pd.DataFrame,
        explicit_overrides: Optional[Dict[str, str]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Run column mapping, schema validation, value normalization, and
        canonical column alignment WITHOUT scaling.

        Raises ValueError with missing-feature details for unsupported inputs.
        """
        df_clean = df.copy()
        df_clean.columns = df_clean.columns.astype(str).str.strip()

        inspection = self.inspect_dataframe(df_clean, explicit_overrides=explicit_overrides)
        validation = inspection["validation"]
        mapping_report = inspection["mapping"]

        if not validation["is_valid"]:
            raise ValueError(" ".join(validation["errors"]))

        col_map: Dict[str, str] = mapping_report["mapping"]
        df_renamed = df_clean[list(col_map.keys())].rename(columns=col_map).copy()

        # Normalize external bank formats (emails, timestamps, card/device labels)
        normalizations_applied = self._normalize_external_values(df_renamed)

        # Align onto the exact canonical 421 columns expected by model_service
        aligned_columns: Dict[str, pd.Series] = {}
        for col in self.feature_names:
            if col in df_renamed.columns:
                aligned_columns[col] = df_renamed[col]
            else:
                aligned_columns[col] = pd.Series(np.nan, index=df_renamed.index)
        aligned_df = pd.DataFrame(aligned_columns, index=df_renamed.index)

        inspection["normalizations_applied"] = normalizations_applied
        return aligned_df, inspection

    def adapt_dataframe(
        self,
        df: pd.DataFrame,
        explicit_overrides: Optional[Dict[str, str]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Prepare mapped raw columns and pass them ONCE through the existing
        FraudModelService.preprocess_dataframe() pipeline.

        Returns
        -------
        scaled_array : np.ndarray (shape=(N, 421), dtype=np.float32)
        report : dict containing analysis, mapping, validation, reliability, and output shape
        """
        aligned_df, inspection = self.prepare_aligned_dataframe(
            df,
            explicit_overrides=explicit_overrides,
        )

        # Delegate encoding, median imputation, and scaling ONCE to existing pipeline
        scaled_array = self.model_service.preprocess_dataframe(aligned_df)
        inspection["output_shape"] = list(scaled_array.shape)
        return scaled_array, inspection

    def _normalize_categorical_column(
        self,
        df: pd.DataFrame,
        col: str,
        alias_map: Dict[str, str],
    ) -> bool:
        """
        Normalize external categorical values while preserving exact keys
        already present in model_service.category_mappings.
        """
        if col not in df.columns:
            return False

        valid_keys = self.model_service.category_mappings.get(col, {})
        changed = False

        def _normalize_val(v: Any) -> Any:
            nonlocal changed
            if pd.isna(v) or v in valid_keys:
                return v
            key = str(v).strip().lower()
            if key == "unknown" and "Unknown" in valid_keys:
                changed = True
                return "Unknown"
            mapped = alias_map.get(key)
            if mapped is not None:
                changed = True
                return mapped
            return v

        df[col] = df[col].map(_normalize_val)
        return changed

    def _normalize_external_values(self, df: pd.DataFrame) -> List[str]:
        """
        Normalize common external bank column formats before passing raw
        columns to FraudModelService.preprocess_dataframe().
        """
        applied: List[str] = []

        # 1. Extract email domains if full email addresses are provided
        for email_col in ("P_emaildomain", "R_emaildomain"):
            if email_col in df.columns:
                sample_str = df[email_col].dropna().astype(str)
                if not sample_str.empty and sample_str.str.contains("@", regex=False).any():
                    df[email_col] = df[email_col].map(
                        lambda v: self.feature_dict.extract_email_domain(v)
                        if pd.notna(v) and "@" in str(v) else v
                    )
                    applied.append(f"{email_col}: extracted domain from email addresses")

        # 2. Parse datetime strings into relative numeric seconds if TransactionDT is non-numeric
        if "TransactionDT" in df.columns:
            numeric_dt = pd.to_numeric(df["TransactionDT"], errors="coerce")
            if numeric_dt.isna().all() and df["TransactionDT"].notna().any():
                parsed_dt = pd.to_datetime(
                    df["TransactionDT"], errors="coerce", format="mixed"
                )
                if parsed_dt.notna().any():
                    epoch_sec = parsed_dt.astype("int64") // 10**9
                    base_sec = epoch_sec[parsed_dt.notna()].min()
                    df["TransactionDT"] = np.where(
                        parsed_dt.notna(),
                        (epoch_sec - base_sec).astype(float) + 86400.0,
                        np.nan,
                    )
                    applied.append("TransactionDT: converted datetime strings to numeric seconds")

        # 3. Normalize ProductCD uppercase codes (W, C, H, R, S)
        if "ProductCD" in df.columns:
            valid_prod = self.model_service.category_mappings.get("ProductCD", {})
            df["ProductCD"] = df["ProductCD"].map(
                lambda v: v if pd.isna(v) or v in valid_prod else str(v).strip().upper()
            )

        # 4. Normalize card4, card6, and DeviceType uniformly
        cat_specs = [
            ("card4", self.feature_dict.CARD_NETWORK_MAP, "normalized card network names"),
            ("card6", self.feature_dict.CARD_FUNDING_MAP, "normalized card funding types"),
            ("DeviceType", self.feature_dict.DEVICE_TYPE_MAP, "normalized device classifications"),
        ]
        for col, alias_map, msg in cat_specs:
            if self._normalize_categorical_column(df, col, alias_map):
                applied.append(f"{col}: {msg}")

        # 5. Normalize boolean match indicators M1..M9 (True/False -> T/F)
        for i in range(1, 10):
            m_col = f"M{i}"
            if m_col != "M4":
                self._normalize_categorical_column(
                    df, m_col, self.feature_dict.BOOLEAN_MATCH_MAP
                )

        return applied
