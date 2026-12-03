# ============================================================
# tests/test_data_engine.py
#
# Comprehensive test suite for the data_engine package and
# /api/schema/validate endpoint across 7 required scenarios:
#   1. Original IEEE-CIS CSV
#   2. CSV with alternative bank headings
#   3. CSV with missing required fields
#   4. CSV with extra unmatched columns
#   5. CSV with missing values
#   6. CSV with invalid data types
#   7. Empty CSV
# ============================================================

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.app import create_app
from backend.services.model_service import fraud_model
from data_engine import (
    CSVAnalyzer,
    ColumnMapper,
    FeatureAdapter,
    FeatureDictionary,
    SchemaValidator,
    analyze_csv,
    map_columns,
    validate_schema,
)


def _get_test_client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_original_ieee_cis_csv():
    """1. Original IEEE-CIS CSV: recognize all 421 canonical features and match existing preprocessing."""
    sample_path = BASE_DIR / "data" / "sample_transactions.csv"
    df, analysis = analyze_csv(sample_path)
    assert analysis["total_rows"] == 100
    assert analysis["total_columns"] == 421

    adapter = FeatureAdapter(model_service=fraud_model)
    X_adapted, report = adapter.adapt_dataframe(df)
    X_orig = fraud_model.preprocess_dataframe(df)

    assert report["validation"]["is_valid"] is True
    assert report["validation"]["schema_mode"] == "ieee_cis_full"
    assert report["validation"]["reliability_level"] == "HIGH"
    assert report["validation"]["mapped_features"] == 421
    assert X_adapted.shape == (100, 421)
    assert X_adapted.dtype == np.float32
    assert np.allclose(X_adapted, X_orig, atol=1e-6)


def test_alternative_headings_csv():
    """2. CSV with alternative bank headings: map aliases, normalize values, and adapt cleanly."""
    df = pd.DataFrame([
        {
            "Transaction_ID": "BNK-001",
            "TransactionAmount": 420.75,
            "created_at": "2026-12-03 10:15:00",
            "Product_Code": "C",
            "CardNetwork": "Amex",
            "CardType": "Credit",
            "Device_Type": "Mobile",
            "Payer_Email_Domain": "alice@gmail.com",
        },
        {
            "Transaction_ID": "BNK-002",
            "TransactionAmount": 35.00,
            "created_at": "2026-12-03 10:20:00",
            "Product_Code": "W",
            "CardNetwork": "Visa",
            "CardType": "Debit",
            "Device_Type": "Desktop",
            "Payer_Email_Domain": "yahoo.com",
        },
    ])

    alias_map_res = map_columns(list(df.columns))
    assert alias_map_res["mapping"]["TransactionAmt"] == "TransactionAmount"
    assert alias_map_res["mapping"]["ProductCD"] == "Product_Code"
    assert alias_map_res["mapping"]["card4"] == "CardNetwork"
    assert alias_map_res["mapping"]["card6"] == "CardType"
    assert alias_map_res["mapping"]["DeviceType"] == "Device_Type"
    assert alias_map_res["mapping"]["P_emaildomain"] == "Payer_Email_Domain"

    adapter = FeatureAdapter(model_service=fraud_model)
    X_adapted, report = adapter.adapt_dataframe(df)

    assert report["validation"]["is_valid"] is True
    assert report["validation"]["schema_mode"] == "external_bank_mapped"
    assert report["validation"]["reliability_level"] == "LOW"
    assert len(report["validation"]["warnings"]) > 0
    assert X_adapted.shape == (2, 421)
    assert X_adapted.dtype == np.float32
    assert np.all(np.isfinite(X_adapted))


def test_missing_required_fields_rejected():
    """3. CSV with missing required fields: reject both missing TransactionAmt and amount-only CSVs."""
    adapter = FeatureAdapter(model_service=fraud_model)

    # Case A: Missing TransactionAmt
    df_no_amt = pd.DataFrame([
        {"CardNetwork": "Visa", "CardType": "Credit", "Device_Type": "Desktop", "EmailDomain": "gmail.com"}
    ])
    inspection_no_amt = adapter.inspect_dataframe(df_no_amt)
    assert inspection_no_amt["validation"]["is_valid"] is False
    assert "TransactionAmt" in inspection_no_amt["validation"]["missing_required_features"]
    assert any("TransactionAmt" in err for err in inspection_no_amt["validation"]["errors"])

    # Case B: TransactionAmt alone (insufficient non-ID context)
    df_amt_only = pd.DataFrame([{"Txn_Value": 125.00}])
    inspection_amt_only = adapter.inspect_dataframe(df_amt_only)
    assert inspection_amt_only["validation"]["is_valid"] is False
    assert any("Unsupported input schema" in err for err in inspection_amt_only["validation"]["errors"])

    # Confirm adapt_dataframe raises ValueError with explanation
    try:
        adapter.adapt_dataframe(df_amt_only)
        raise AssertionError("Expected ValueError for TransactionAmt-only CSV")
    except ValueError as exc:
        assert "Missing critical information" in str(exc)


def test_extra_unmatched_columns_identified():
    """4. CSV with extra columns: identify unmatched columns via mapper and /api/schema/validate."""
    csv_bytes = (
        b"Txn_Value,CardNetwork,CardType,Device_Type,EmailDomain,Internal_Audit_Note,Branch_Code\n"
        b"150.25,Visa,Credit,mobile,gmail.com,approved_manual,BR-42\n"
    )
    client = _get_test_client()
    resp = client.post(
        "/api/schema/validate",
        data={"file": (io.BytesIO(csv_bytes), "bank_with_extras.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["is_valid"] is True
    assert payload["unmatched_columns"] == ["Internal_Audit_Note", "Branch_Code"]
    assert payload["missing_required_features"] == []


def test_missing_values_reported():
    """5. CSV with missing values: accurately count and report per-column missing values."""
    csv_bytes = (
        b"Txn_Value,CardNetwork,CardType,Device_Type,EmailDomain\n"
        b"100.00,Visa,Credit,desktop,gmail.com\n"
        b"250.50,,Debit,,\n"
    )
    client = _get_test_client()
    resp = client.post(
        "/api/schema/validate",
        data={"file": (io.BytesIO(csv_bytes), "missing_vals.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["success"] is True
    assert payload["total_rows"] == 2
    assert payload["missing_values"]["CardNetwork"] == 1
    assert payload["missing_values"]["Device_Type"] == 1
    assert payload["missing_values"]["EmailDomain"] == 1
    assert payload["total_missing_values"] == 3


def test_invalid_data_types_rejected():
    """6. CSV with invalid data types: report validation errors for non-numeric TransactionAmt / card1."""
    client = _get_test_client()

    # Non-numeric amount
    bad_amt_csv = (
        b"Txn_Value,CardNetwork,CardType,Device_Type,EmailDomain\n"
        b"NOT_A_NUMBER,Visa,Credit,desktop,gmail.com\n"
    )
    resp_amt = client.post(
        "/api/schema/validate",
        data={"file": (io.BytesIO(bad_amt_csv), "bad_amt.csv")},
        content_type="multipart/form-data",
    )
    assert resp_amt.status_code == 200
    data_amt = resp_amt.get_json()
    assert data_amt["is_valid"] is False
    assert any("invalid non-numeric" in err.lower() for err in data_amt["errors"])

    # Non-numeric card1 BIN
    bad_card_csv = (
        b"TransactionAmt,card1,CardNetwork,CardType\n"
        b"120.50,INVALID_BIN,Visa,Credit\n"
    )
    resp_card = client.post(
        "/api/schema/validate",
        data={"file": (io.BytesIO(bad_card_csv), "bad_card.csv")},
        content_type="multipart/form-data",
    )
    assert resp_card.status_code == 200
    data_card = resp_card.get_json()
    assert data_card["is_valid"] is False
    assert any("card1" in err for err in data_card["errors"])


def test_empty_csv_rejected_safely():
    """7. Empty CSV: reject safely without crashing (0 rows or completely empty file)."""
    client = _get_test_client()

    # Headers only (0 rows)
    headers_only_csv = b"Txn_Value,CardNetwork,CardType,Device_Type\n"
    resp_zero = client.post(
        "/api/schema/validate",
        data={"file": (io.BytesIO(headers_only_csv), "empty_rows.csv")},
        content_type="multipart/form-data",
    )
    assert resp_zero.status_code == 200
    data_zero = resp_zero.get_json()
    assert data_zero["success"] is True
    assert data_zero["total_rows"] == 0
    assert data_zero["is_valid"] is False
    assert any("no transaction rows" in err.lower() for err in data_zero["errors"])

    # Completely blank file
    resp_blank = client.post(
        "/api/schema/validate",
        data={"file": (io.BytesIO(b""), "blank.csv")},
        content_type="multipart/form-data",
    )
    assert resp_blank.status_code == 400
    assert resp_blank.get_json()["success"] is False


if __name__ == "__main__":
    test_original_ieee_cis_csv()
    test_alternative_headings_csv()
    test_missing_required_fields_rejected()
    test_extra_unmatched_columns_identified()
    test_missing_values_reported()
    test_invalid_data_types_rejected()
    test_empty_csv_rejected_safely()
    print("ALL 7 DATA ENGINE TESTS PASSED!")
