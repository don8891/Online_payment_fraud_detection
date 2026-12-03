# ============================================================
# data_engine/csv_analyzer.py
#
# Profiles arbitrary uploaded CSV DataFrames: detects column types,
# missingness, numeric distributions, email formats, and timestamps.
# ============================================================

from __future__ import annotations

import re
from typing import Any, Dict, List, Union
from pathlib import Path

import pandas as pd


EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class CSVAnalyzer:
    """
    Inspects raw uploaded CSV files or pandas DataFrames to summarize
    structure, inferred semantic types, missingness, and data quality.
    """

    def analyze_csv(self, source: Union[str, Path, Any]) -> Dict[str, Any]:
        """Load a CSV file path or file-like buffer and analyze its DataFrame."""
        df = pd.read_csv(source)
        return self.analyze_dataframe(df)

    def analyze_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Inspect a DataFrame and return structured column and dataset profiles."""
        if df is None:
            raise ValueError("Input DataFrame cannot be None.")

        clean_cols = [str(c).strip() for c in df.columns]
        row_count = int(len(df))
        col_count = int(len(clean_cols))

        column_profiles: List[Dict[str, Any]] = []
        type_summary = {
            "numeric": 0,
            "categorical": 0,
            "datetime_string": 0,
            "email_address": 0,
            "empty": 0,
        }

        for raw_col, clean_col in zip(df.columns, clean_cols):
            series = df[raw_col]
            profile = self._profile_column(clean_col, series, row_count)
            column_profiles.append(profile)
            inferred = profile["inferred_type"]
            type_summary[inferred] = type_summary.get(inferred, 0) + 1

        total_cells = max(1, row_count * max(1, col_count))
        total_missing = int(df.isna().sum().sum()) if row_count > 0 else 0

        return {
            "row_count": row_count,
            "column_count": col_count,
            "columns": clean_cols,
            "missing_cell_ratio": round(total_missing / total_cells, 4),
            "type_summary": type_summary,
            "column_profiles": column_profiles,
        }

    def _profile_column(
        self,
        col_name: str,
        series: pd.Series,
        row_count: int,
    ) -> Dict[str, Any]:
        non_null = series.dropna()
        non_null_count = int(len(non_null))
        missing_count = max(0, row_count - non_null_count)
        missing_pct = round((missing_count / row_count) * 100, 2) if row_count > 0 else 100.0

        samples = [str(v) for v in non_null.head(3).tolist()]
        inferred_type = self._infer_column_type(non_null)

        profile: Dict[str, Any] = {
            "name": col_name,
            "inferred_type": inferred_type,
            "non_null_count": non_null_count,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": int(non_null.nunique()) if non_null_count > 0 else 0,
            "samples": samples,
        }

        if inferred_type == "numeric" and non_null_count > 0:
            numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
            if not numeric_vals.empty:
                profile["numeric_stats"] = {
                    "min": round(float(numeric_vals.min()), 4),
                    "max": round(float(numeric_vals.max()), 4),
                    "mean": round(float(numeric_vals.mean()), 4),
                }

        return profile

    @staticmethod
    def _infer_column_type(non_null: pd.Series) -> str:
        if non_null.empty:
            return "empty"

        # Check numeric first
        numeric_coerced = pd.to_numeric(non_null, errors="coerce")
        if numeric_coerced.notna().mean() >= 0.90:
            return "numeric"

        # Inspect string samples for email or datetime strings
        str_vals = non_null.astype(str).str.strip().head(50)
        if str_vals.apply(lambda s: bool(EMAIL_REGEX.match(s))).mean() >= 0.70:
            return "email_address"

        # Datetime check (guard against short plain numbers/tokens)
        has_date_sep = str_vals.apply(
            lambda s: any(sep in s for sep in ("-", "/", ":", "T")) and len(s) >= 8
        )
        if has_date_sep.mean() >= 0.70:
            parsed_dates = pd.to_datetime(str_vals, errors="coerce", format="mixed")
            if parsed_dates.notna().mean() >= 0.70:
                return "datetime_string"

        return "categorical"


def analyze_csv(file_path: Union[str, Path, Any]) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Read a CSV file and return `(df, analysis)` containing row/column counts,
    column names, per-column missing counts, and stringified dtypes.
    """
    df = pd.read_csv(file_path)
    analysis = {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_values": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
        "data_types": df.dtypes.astype(str).to_dict(),
    }
    return df, analysis
