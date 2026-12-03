# ============================================================
# data_engine/column_mapper.py
#
# Multi-stage schema mapping engine that translates arbitrary
# external bank CSV headers into canonical IEEE-CIS 421 features.
# ============================================================

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

from data_engine.feature_dictionary import FEATURE_ALIASES, FeatureDictionary


def map_columns(uploaded_columns: List[str]) -> Dict[str, Any]:
    """
    Map uploaded CSV columns against verified FEATURE_ALIASES.

    Returns
    -------
    dict with:
      - mapping: {standard_ieee_name: uploaded_column_name}
      - unmatched_columns: list of uploaded columns not matched
    """
    mapping: Dict[str, str] = {}
    unmatched_columns: List[str] = []

    normalized_columns = {
        str(column).strip().lower(): column
        for column in uploaded_columns
    }

    for standard_name, aliases in FEATURE_ALIASES.items():
        matched_column = None
        for alias in aliases:
            key = alias.strip().lower()
            if key in normalized_columns:
                candidate = normalized_columns[key]
                if candidate not in mapping.values():
                    matched_column = candidate
                    break
        if matched_column is not None:
            mapping[standard_name] = matched_column

    matched_set = set(mapping.values())
    for column in uploaded_columns:
        if column not in matched_set:
            unmatched_columns.append(column)

    return {
        "mapping": mapping,
        "unmatched_columns": unmatched_columns,
    }


class ColumnMapper:
    """
    Maps external bank CSV column headers onto canonical IEEE-CIS feature names
    using exact matching, normalized synonym lookup, and strict fuzzy matching.
    """

    def __init__(
        self,
        feature_dict: Optional[FeatureDictionary] = None,
        fuzzy_threshold: float = 0.86,
    ):
        self.feature_dict = feature_dict or FeatureDictionary()
        self.fuzzy_threshold = fuzzy_threshold
        self.canonical_features = self.feature_dict.get_canonical_features()
        self.canonical_set = set(self.canonical_features)
        self.alias_lookup = self.feature_dict.get_alias_lookup()

    def map_columns(
        self,
        source_columns: List[str],
        explicit_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Map a list of source CSV headers to canonical IEEE-CIS features.

        Returns a structured mapping report containing:
          - mapping: {source_column: canonical_feature}
          - match_details: list of per-column mapping metadata
          - unmapped_columns: list of source columns not mapped
          - conflicts: list of skipped collisions where target was already claimed
          - mapped_feature_count: number of unique canonical features populated
          - total_canonical_features: 421
        """
        overrides = explicit_overrides or {}
        mapping: Dict[str, str] = {}
        claimed_targets: Dict[str, str] = {}
        match_details: List[Dict[str, Any]] = []
        unmapped_columns: List[str] = []
        conflicts: List[Dict[str, str]] = []

        for raw_col in source_columns:
            col = str(raw_col).strip()
            target, match_type, confidence = self._resolve_single_column(col, overrides)

            if target is None:
                unmapped_columns.append(col)
                continue

            if target in claimed_targets:
                conflicts.append({
                    "source_column": col,
                    "target_feature": target,
                    "existing_source": claimed_targets[target],
                    "reason": "Target canonical feature already mapped from another column.",
                })
                unmapped_columns.append(col)
                continue

            mapping[col] = target
            claimed_targets[target] = col
            meta = self.feature_dict.describe_feature(target)
            match_details.append({
                "source_column": col,
                "target_feature": target,
                "human_label": meta["label"],
                "category": meta["category"],
                "match_type": match_type,
                "confidence": round(confidence, 3),
            })

        return {
            "mapping": mapping,
            "match_details": match_details,
            "unmapped_columns": unmapped_columns,
            "unmatched_columns": unmapped_columns,
            "conflicts": conflicts,
            "mapped_feature_count": len(mapping),
            "total_canonical_features": len(self.canonical_features),
            "missing_feature_count": len(self.canonical_features) - len(mapping),
        }

    def _resolve_single_column(
        self,
        col: str,
        overrides: Dict[str, str],
    ) -> tuple[Optional[str], str, float]:
        # 1. Explicit user/UI override
        if col in overrides and overrides[col] in self.canonical_set:
            return overrides[col], "explicit_override", 1.0

        # 2. Exact canonical match
        if col in self.canonical_set:
            return col, "exact", 1.0

        # 3. Normalized header or curated bank alias lookup
        norm = self.feature_dict.normalize_header(col)
        if norm in self.alias_lookup:
            return self.alias_lookup[norm], "alias", 0.96

        compact = self.feature_dict.compact_header(col)
        if compact in self.alias_lookup:
            return self.alias_lookup[compact], "alias_compact", 0.93

        # 4. Controlled fuzzy match against core human-named aliases only
        # (Skip V/C/D/M/id codes to avoid confusing V10 with V100)
        best_target = None
        best_score = 0.0
        for alias_key, canonical in self.alias_lookup.items():
            if len(alias_key) < 4:
                continue
            # Avoid numeric suffix confusion on engineered codes
            if any(canonical.startswith(p) and canonical[len(p):].isdigit() for p in ("V", "C", "D", "M", "id_")):
                continue
            score = SequenceMatcher(None, norm, alias_key).ratio()
            if score > best_score:
                best_score = score
                best_target = canonical

        if best_target is not None and best_score >= self.fuzzy_threshold:
            return best_target, "fuzzy", best_score

        return None, "unmapped", 0.0
