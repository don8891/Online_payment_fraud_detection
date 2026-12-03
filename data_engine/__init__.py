# ============================================================
# data_engine/__init__.py
#
# Universal Multi-Bank CSV Data Mapping & Feature Adaptation Engine
# ============================================================

from data_engine.feature_dictionary import FeatureDictionary, FEATURE_ALIASES
from data_engine.csv_analyzer import CSVAnalyzer, analyze_csv
from data_engine.column_mapper import ColumnMapper, map_columns
from data_engine.schema_validator import SchemaValidator, REQUIRED_FEATURES, validate_schema
from data_engine.feature_adapter import FeatureAdapter

__all__ = [
    "FeatureDictionary",
    "FEATURE_ALIASES",
    "CSVAnalyzer",
    "analyze_csv",
    "ColumnMapper",
    "map_columns",
    "SchemaValidator",
    "REQUIRED_FEATURES",
    "validate_schema",
    "FeatureAdapter",
]
