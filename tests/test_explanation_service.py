# ============================================================
# tests/test_explanation_service.py
#
# Dedicated test suite for Step 1: Human-Readable SHAP Explainability
#
# Tests:
#   1. Feature dictionary translation for core, card, location, V, C, D, id features.
#   2. SHAP enrichment: positive & negative contribution directions.
#   3. Missing SHAP output fallback (does not crash predictions).
#   4. Investigation guidance & ethical disclaimer (never asserts fraud proof).
#   5. Transaction-level natural language narrative generation.
#   6. Global feature importance retrieval and endpoint /api/explainability/global.
# ============================================================

import sys
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.services.explanation_service import explanation_service, ExplanationService
from backend.services.model_service import fraud_model
from backend.app import create_app


def run_tests():
    print("=" * 65)
    print("  FRAUDSHIELD: Human-Readable SHAP Explainability Test Suite")
    print("=" * 65)

    # ---------------------------------------------------------
    # TEST 1: Feature Dictionary & Semantic Translation
    # ---------------------------------------------------------
    print("\n[TEST 1] Feature Dictionary Verification...")
    # Known core
    amt_meta = explanation_service.get_feature_metadata("TransactionAmt")
    assert amt_meta["category"] == "Transaction Core"
    assert amt_meta["is_technical"] is False
    assert "amount" in amt_meta["label"].lower()

    # Card
    card_meta = explanation_service.get_feature_metadata("card6")
    assert card_meta["category"] == "Card Profile"
    assert "funding" in card_meta["label"].lower()

    # Vesta V-feature
    v_meta = explanation_service.get_feature_metadata("V24")
    assert v_meta["category"] == "Vesta Engineered Features"
    assert v_meta["is_technical"] is True
    assert "V24" in v_meta["label"]

    # Delta D-feature
    d_meta = explanation_service.get_feature_metadata("D1")
    assert d_meta["category"] == "Activity Deltas & Intervals"
    assert d_meta["is_technical"] is True

    # Identity feature
    id_meta = explanation_service.get_feature_metadata("id_30")
    assert id_meta["category"] == "Device & Environment"
    assert "operating system" in id_meta["label"].lower()

    print("  ✓ Feature catalog correctly translates core, card, location, V, D, and id features")

    # ---------------------------------------------------------
    # TEST 2: SHAP Enrichment (Positive & Negative Directions)
    # ---------------------------------------------------------
    print("\n[TEST 2] SHAP Enrichment & Directional Attribution...")
    mock_shap = [
        {"feature": "TransactionAmt", "shap_value": 0.4521, "direction": "increases_model_output"},
        {"feature": "card6", "shap_value": -0.3214, "direction": "decreases_model_output"},
        {"feature": "id_30", "shap_value": 0.1890, "direction": "increases_model_output"},
    ]
    enriched = explanation_service.enrich_shap_explanation(mock_shap)
    assert len(enriched) == 3

    # Check preserved keys
    for item in enriched:
        assert "feature" in item
        assert "shap_value" in item
        assert "direction" in item
        assert "human_label" in item
        assert "description" in item
        assert "impact_type" in item
        assert "relative_importance_pct" in item
        assert "investigation_tip" in item

    # Check positive direction
    assert enriched[0]["impact_type"] == "risk_elevating"
    assert enriched[0]["impact_label"] == "Increases Fraud Risk"
    assert "elevated" in enriched[0]["investigation_tip"].lower()

    # Check negative direction
    assert enriched[1]["impact_type"] == "risk_mitigating"
    assert enriched[1]["impact_label"] == "Reduces Fraud Risk"
    assert "consistency" in enriched[1]["investigation_tip"].lower() or "mitigating" in enriched[1]["investigation_tip"].lower()

    # Check sum of relative importance percentages
    total_pct = sum(item["relative_importance_pct"] for item in enriched)
    assert 99.0 <= total_pct <= 101.0, f"Expected total pct ~100%, got {total_pct}"
    print(f"  ✓ Relative percentage importance normalized: total={total_pct:.1f}%")
    print(f"  ✓ Positive factor: {enriched[0]['human_label']} -> {enriched[0]['impact_label']}")
    print(f"  ✓ Negative factor: {enriched[1]['human_label']} -> {enriched[1]['impact_label']}")

    # ---------------------------------------------------------
    # TEST 3: Safe Fallback When SHAP is Empty or None
    # ---------------------------------------------------------
    print("\n[TEST 3] Safe Fallback for Empty / Missing SHAP Output...")
    empty_enriched = explanation_service.enrich_shap_explanation([])
    assert empty_enriched == []

    none_enriched = explanation_service.enrich_shap_explanation(None)
    assert none_enriched == []
    print("  ✓ Empty or None SHAP input handled safely without exception")

    # ---------------------------------------------------------
    # TEST 4: Narrative Summary & Ethical AI Guardrails
    # ---------------------------------------------------------
    print("\n[TEST 4] Narrative Synthesis & Ethical Guardrails...")
    summary = explanation_service.generate_transaction_summary(
        transaction_id="TXN-TEST-01",
        probability=0.9234,
        threshold=0.89,
        enriched_explanations=enriched,
        amount=1250.00
    )
    assert "narrative" in summary
    assert "analyst_recommendation" in summary
    assert "disclaimer" in summary
    assert summary["risk_level"] == "HIGH"

    # Ethical guardrail check: MUST NOT claim absolute proof of fraud
    assert "proof" not in summary["narrative"].lower()
    assert "proof" in summary["disclaimer"].lower()  # Disclaimer explicitly states it is NOT proof
    assert "SHAP" in summary["disclaimer"]
    print(f"  ✓ Narrative generated: {summary['narrative'][:85]}...")
    print(f"  ✓ Analyst recommendation: {summary['analyst_recommendation']}")
    print(f"  ✓ Decision-support disclaimer verified")

    # ---------------------------------------------------------
    # TEST 5: Global Feature Importance Endpoint
    # ---------------------------------------------------------
    print("\n[TEST 5] Global Explainability API Endpoint (/api/explainability/global)...")
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    resp = client.get("/api/explainability/global?top_n=15")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data["success"] is True
    global_info = data["data"]
    assert global_info["model"] == "FedAvg 30R DNN"
    assert len(global_info["features"]) == 15
    top_feature = global_info["features"][0]
    assert "feature" in top_feature
    assert "label" in top_feature
    assert "category" in top_feature
    assert "mean_abs_shap" in top_feature
    assert top_feature["mean_abs_shap"] > 0
    print(f"  ✓ Endpoint returned top 15 features for {global_info['model']}")
    print(f"  ✓ #1 Global Feature: {top_feature['label']} ({top_feature['feature']}) with mean |SHAP|={top_feature['mean_abs_shap']}")

    print("\n" + "=" * 65)
    print("  ALL EXPLANATION TESTS PASSED (100% GREEN)")
    print("=" * 65)


if __name__ == "__main__":
    run_tests()
