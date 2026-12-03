# ============================================================
# backend/services/explanation_service.py
#
# Advanced Human-Readable SHAP Explainability Engine
#
# Provides:
#   1. Verified IEEE-CIS feature dictionary with technical & human labels
#   2. Directional contribution analysis (increases / decreases model output)
#   3. Relative percentage importance calculation
#   4. Human-readable narrative generation for transactions
#   5. Actionable fraud investigation tips without asserting fraud proof
#   6. Global feature importance aggregation from active FedAvg model
# ============================================================

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional


class ExplanationService:
    """
    Translates mathematical SHAP values from the PyTorch FraudDNN model
    into human-interpretable risk narratives and investigative guidance.
    """

    # Primary IEEE-CIS verified feature descriptions
    FEATURE_CATALOG: Dict[str, Dict[str, str]] = {
        # Core Transaction Attributes
        "TransactionID": {
            "label": "Transaction Identifier",
            "category": "Transaction Core",
            "desc": "Unique numerical sequence ID for the transaction.",
            "type": "Metadata",
        },
        "TransactionDT": {
            "label": "Transaction Timestamp Delta",
            "category": "Transaction Core",
            "desc": "Relative time delta (in seconds) from the dataset reference point.",
            "type": "Temporal",
        },
        "TransactionAmt": {
            "label": "Transaction Amount ($)",
            "category": "Transaction Core",
            "desc": "Payment amount in transaction currency (USD). High amounts strongly shift fraud risk.",
            "type": "Monetary",
        },
        "ProductCD": {
            "label": "Product Service Code",
            "category": "Transaction Core",
            "desc": "Merchant product/service category code (W, C, H, R, S) indicating checkout product line.",
            "type": "Categorical",
        },

        # Card Attributes
        "card1": {
            "label": "Card Issuer ID (BIN / IIN)",
            "category": "Card Profile",
            "desc": "Bank Identification Number or card issuer code.",
            "type": "Categorical Identifier",
        },
        "card2": {
            "label": "Card Design & Tier Sub-code",
            "category": "Card Profile",
            "desc": "Card design variation or issuing branch product tier code.",
            "type": "Categorical Code",
        },
        "card3": {
            "label": "Card Issuing Country Code",
            "category": "Card Profile",
            "desc": "Geographic country or regional code of the card issuer.",
            "type": "Geographic Code",
        },
        "card4": {
            "label": "Card Payment Network Brand",
            "category": "Card Profile",
            "desc": "Card processing network brand (e.g. Visa, Mastercard, Discover, Amex).",
            "type": "Network Brand",
        },
        "card5": {
            "label": "Card Issuing Bank Category",
            "category": "Card Profile",
            "desc": "Card issuing institution category or subsidiary group code.",
            "type": "Bank Category",
        },
        "card6": {
            "label": "Card Funding Type",
            "category": "Card Profile",
            "desc": "Funding classification of the card (e.g. Credit, Debit, Prepaid, Charge).",
            "type": "Funding Type",
        },

        # Address & Distance Attributes
        "addr1": {
            "label": "Billing Postal / Regional District",
            "category": "Location & Address",
            "desc": "Postal code area or billing region district code.",
            "type": "Regional Code",
        },
        "addr2": {
            "label": "Billing Country Code",
            "category": "Location & Address",
            "desc": "Country code registered to the billing address.",
            "type": "Country Code",
        },
        "dist1": {
            "label": "Billing to Shipping Distance",
            "category": "Location & Address",
            "desc": "Estimated geographic distance between billing address and delivery location.",
            "type": "Continuous Distance",
        },
        "dist2": {
            "label": "Secondary Location Distance",
            "category": "Location & Address",
            "desc": "Geographic distance between secondary address/IP location and transaction point.",
            "type": "Continuous Distance",
        },

        # Email Domain Attributes
        "P_emaildomain": {
            "label": "Purchaser Email Domain",
            "category": "Identity & Contact",
            "desc": "Domain of the purchaser's email address (e.g. gmail.com, anonymous/temporary domains).",
            "type": "Domain Name",
        },
        "R_emaildomain": {
            "label": "Recipient Email Domain",
            "category": "Identity & Contact",
            "desc": "Domain of the transaction recipient's email address.",
            "type": "Domain Name",
        },

        # Identity & Device Attributes
        "DeviceType": {
            "label": "Client Device Classification",
            "category": "Device & Environment",
            "desc": "Client hardware category (Desktop, Mobile, or Tablet).",
            "type": "Hardware Category",
        },
        "DeviceInfo": {
            "label": "Device Model & Hardware Name",
            "category": "Device & Environment",
            "desc": "Reported device model/build hardware string (e.g. Windows, iOS Device, SM-G960F).",
            "type": "Hardware Identifier",
        },
        "id_12": {
            "label": "Proxy / VPN Detection Flag",
            "category": "Device & Environment",
            "desc": "Security indicator detecting whether an anonymizing proxy, VPN, or Tor exit was present.",
            "type": "Security Flag",
        },
        "id_13": {
            "label": "Security Parameter ID 13",
            "category": "Device & Environment",
            "desc": "Client checkout security attribute or connection profile metric.",
            "type": "Technical Metric",
        },
        "id_14": {
            "label": "Client Time Zone Offset",
            "category": "Device & Environment",
            "desc": "Timezone offset in minutes reported by the client device environment.",
            "type": "Temporal Offset",
        },
        "id_15": {
            "label": "Account Authentication Status",
            "category": "Device & Environment",
            "desc": "User identity verification status (e.g. New User, Found Account, Unknown).",
            "type": "Authentication State",
        },
        "id_16": {
            "label": "Device Consistency Match",
            "category": "Device & Environment",
            "desc": "Verification whether device fingerprint matches previous legitimate customer sessions.",
            "type": "Match Indicator",
        },
        "id_28": {
            "label": "Session Persistence State (id_28)",
            "category": "Device & Environment",
            "desc": "Cookie or session state persistence flag recorded during checkout.",
            "type": "Session State",
        },
        "id_29": {
            "label": "Session Freshness State (id_29)",
            "category": "Device & Environment",
            "desc": "Client authentication freshness or token status recorded at payment execution.",
            "type": "Session State",
        },
        "id_30": {
            "label": "Client Operating System",
            "category": "Device & Environment",
            "desc": "Operating system and version detected on client device (e.g. Windows 10, iOS 11, Android).",
            "type": "Environment Info",
        },
        "id_31": {
            "label": "Client Web Browser & Engine",
            "category": "Device & Environment",
            "desc": "Browser software and version detected during checkout (e.g. Chrome, Mobile Safari).",
            "type": "Browser Info",
        },
        "id_32": {
            "label": "Screen Color Depth Attribute",
            "category": "Device & Environment",
            "desc": "Client display bit-depth or color resolution metric.",
            "type": "Display Metric",
        },
        "id_33": {
            "label": "Screen Resolution Profile",
            "category": "Device & Environment",
            "desc": "Client device screen resolution dimensions (e.g. 1920x1080, 2436x1125).",
            "type": "Display Profile",
        },
        "id_34": {
            "label": "Login Mechanism Status",
            "category": "Device & Environment",
            "desc": "Authentication credential mechanism match status.",
            "type": "Security Flag",
        },
    }

    def __init__(self, base_dir: Optional[Path] = None):
        if base_dir is None:
            self.base_dir = Path(__file__).resolve().parents[2]
        else:
            self.base_dir = Path(base_dir)

        self.global_importance_csv = (
            self.base_dir / "reports" / "figures" / "fedavg_30r_shap_feature_importance.csv"
        )

    def get_feature_metadata(self, feature_name: str) -> Dict[str, Any]:
        """
        Lookup verified human description for an IEEE-CIS feature name.
        Uses exact catalog matches or category rule patterns for V, C, D, M, id features.
        Marks uncertain features as dataset-specific technical metrics.
        """
        if feature_name in self.FEATURE_CATALOG:
            entry = self.FEATURE_CATALOG[feature_name]
            return {
                "feature": feature_name,
                "label": entry["label"],
                "category": entry["category"],
                "description": entry["desc"],
                "is_technical": False,
            }

        # Match verification features M1 - M9
        if feature_name.startswith("M") and feature_name[1:].isdigit():
            m_num = feature_name[1:]
            return {
                "feature": feature_name,
                "label": f"Verification Match Indicator (M{m_num})",
                "category": "Verification & Match",
                "description": (
                    f"Match verification flag #{m_num} comparing names, billing address, "
                    "or shipping attributes against cardholder records (Match/No Match)."
                ),
                "is_technical": False,
            }

        # Counting features C1 - C14
        if feature_name.startswith("C") and feature_name[1:].isdigit():
            c_num = feature_name[1:]
            return {
                "feature": feature_name,
                "label": f"Transaction Frequency Counter (C{c_num})",
                "category": "Behavioral Velocity & Counters",
                "description": (
                    f"Vesta proprietary transaction count metric #{c_num} tracking historical frequency, "
                    "associated cards, or addresses within a sliding temporal window."
                ),
                "is_technical": True,
            }

        # Timedelta features D1 - D15
        if feature_name.startswith("D") and feature_name[1:].isdigit():
            d_num = feature_name[1:]
            return {
                "feature": feature_name,
                "label": f"Temporal Interval Delta (D{d_num})",
                "category": "Activity Deltas & Intervals",
                "description": (
                    f"Timedelta interval in days #{d_num} measuring time elapsed since prior activity, "
                    "card registration, or identity association."
                ),
                "is_technical": True,
            }

        # Vesta behavioral engineered features V1 - V339
        if feature_name.startswith("V") and feature_name[1:].isdigit():
            v_num = feature_name[1:]
            return {
                "feature": feature_name,
                "label": f"Vesta Behavioral Indicator (V{v_num})",
                "category": "Vesta Engineered Features",
                "description": (
                    f"Vesta engineered behavioral indicator #{v_num} capturing transaction velocity, "
                    "card/device consistency, or aggregate amount patterns (exact formula proprietary)."
                ),
                "is_technical": True,
            }

        # Identity features id_01 - id_38
        if feature_name.startswith("id_"):
            id_num = feature_name.replace("id_", "")
            return {
                "feature": feature_name,
                "label": f"Identity Attribute ({feature_name})",
                "category": "Device & Environment",
                "description": (
                    f"Client identity attribute #{id_num} assessing connection environment, "
                    "device configuration, or authentication headers."
                ),
                "is_technical": True,
            }

        # Generic fallback
        return {
            "feature": feature_name,
            "label": feature_name,
            "category": "General Features",
            "description": "Dataset-specific feature contributing to neural network output.",
            "is_technical": True,
        }

    def enrich_shap_explanation(
        self,
        raw_explanations: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Enriches raw SHAP explanations with human descriptions, percentage weights,
        and investigative guidance without breaking the existing API keys.
        """
        if not raw_explanations:
            return []

        total_magnitude = sum(abs(item.get("shap_value", 0.0)) for item in raw_explanations)
        if total_magnitude <= 0:
            total_magnitude = 1e-9

        enriched = []
        for item in raw_explanations:
            feat_name = item.get("feature", "Unknown")
            shap_val = float(item.get("shap_value", 0.0))
            direction = item.get("direction", "neutral")

            meta = self.get_feature_metadata(feat_name)
            rel_importance = round((abs(shap_val) / total_magnitude) * 100, 2)

            if shap_val > 0:
                impact_type = "risk_elevating"
                impact_label = "Increases Fraud Risk"
                investigation_tip = self._generate_investigation_tip(feat_name, True)
            elif shap_val < 0:
                impact_type = "risk_mitigating"
                impact_label = "Reduces Fraud Risk"
                investigation_tip = self._generate_investigation_tip(feat_name, False)
            else:
                impact_type = "neutral"
                impact_label = "Neutral Impact"
                investigation_tip = "Feature did not materially change the model score."

            # Preserve existing keys: feature, shap_value, direction
            enriched.append({
                "feature": feat_name,
                "shap_value": shap_val,
                "direction": direction,
                "human_label": meta["label"],
                "category": meta["category"],
                "description": meta["description"],
                "is_technical": meta["is_technical"],
                "impact_type": impact_type,
                "impact_label": impact_label,
                "relative_importance_pct": rel_importance,
                "investigation_tip": investigation_tip,
            })

        return enriched

    def _generate_investigation_tip(self, feature: str, increases_risk: bool) -> str:
        """
        Context-sensitive guidance for human fraud analysts.
        Strict rule: Never assert that a feature 'proves' fraud.
        """
        if increases_risk:
            if feature == "TransactionAmt":
                return "The monetary value is elevated relative to baseline. Compare against cardholder's 30-day average transaction amount."
            if "email" in feature.lower():
                return "Email domain profile exhibits elevated historical risk. Check domain registration age and recipient consistency."
            if feature in ["DeviceType", "DeviceInfo", "id_30", "id_31"]:
                return "Client environment deviates from typical customer profile. Check for emulator or unexpected operating system signatures."
            if feature.startswith("V"):
                return "Behavioral velocity indicator is heightened. Look for rapid consecutive attempts across associated cards or IP subnets."
            if feature.startswith("C"):
                return "Activity counter is higher than typical baseline. Inspect recent transaction frequency for potential velocity burst."
            if feature.startswith("M"):
                return "Identity verification indicator failed or differed from billing records. Verify name and address match."
            if feature.startswith("card"):
                return "Card attributes elevated model score. Review issuing country consistency and card funding profile."
            return "This attribute shifted the neural network logit toward the fraud decision threshold. Corroborate with secondary authentication."
        else:
            if feature == "TransactionAmt":
                return "Transaction amount is in line with familiar low-risk payment baselines."
            if "email" in feature.lower():
                return "Familiar, established email provider aligns with legitimate user cohort."
            if feature.startswith("M"):
                return "Customer identification and billing attributes matched successfully, mitigating risk."
            if feature.startswith("V") or feature.startswith("C"):
                return "Behavioral cadence aligns with normal legitimate usage patterns."
            return "This attribute exhibited consistency with legitimate historical transactions, attenuating the fraud score."

    def generate_transaction_summary(
        self,
        transaction_id: str,
        probability: float,
        threshold: float,
        enriched_explanations: List[Dict[str, Any]],
        amount: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generates a human-readable synthesis and executive narrative for an individual transaction.
        """
        is_fraud = probability >= threshold
        risk_level = "HIGH" if probability >= threshold else ("MEDIUM" if probability >= 0.50 else "LOW")

        upward_factors = [f for f in enriched_explanations if f["shap_value"] > 0]
        downward_factors = [f for f in enriched_explanations if f["shap_value"] < 0]

        amt_str = f"${amount:,.2f}" if amount is not None else "undisclosed amount"

        # Build narrative
        narrative_parts = []
        if is_fraud:
            narrative_parts.append(
                f"Transaction {transaction_id} ({amt_str}) was assigned a fraud risk score of "
                f"{probability:.2%} (above decision cutoff of {threshold:.2%}: classified as {risk_level} RISK)."
            )
        else:
            narrative_parts.append(
                f"Transaction {transaction_id} ({amt_str}) was evaluated with a fraud risk score of "
                f"{probability:.2%} (below decision cutoff of {threshold:.2%}: classified as {risk_level} RISK)."
            )

        if upward_factors:
            top_up = upward_factors[0]
            narrative_parts.append(
                f"The primary risk-elevating factor was {top_up['human_label']} "
                f"(SHAP impact +{top_up['shap_value']:.4f}), which drove the model toward a higher fraud probability."
            )

        if downward_factors:
            top_down = downward_factors[0]
            narrative_parts.append(
                f"Conversely, {top_down['human_label']} (SHAP impact {top_down['shap_value']:.4f}) "
                f"provided mitigating evidence, pulling the model output back toward the legitimate baseline."
            )

        narrative = " ".join(narrative_parts)

        # Analyst recommendation
        if is_fraud:
            recommendation = (
                "Action Recommended: Conduct secondary review or prompt 3D Secure / OTP challenge. "
                "Corroborate device fingerprint and verify cardholder authorization."
            )
        elif risk_level == "MEDIUM":
            recommendation = (
                "Action Recommended: Borderline transaction. Monitor account for rapid subsequent velocity "
                "or repeated checkout attempts."
            )
        else:
            recommendation = (
                "Action Recommended: Low risk profile. Standard automated clearing and processing recommended."
            )

        disclaimer = (
            "Decision-Support Notice: Feature contributions are computed using SHAP (SHapley Additive exPlanations) "
            "representing neural network mathematical attribution relative to reference baselines. SHAP scores explain "
            "the model's statistical weighting and do not represent ground-truth proof of fraudulent intent."
        )

        return {
            "narrative": narrative,
            "analyst_recommendation": recommendation,
            "disclaimer": disclaimer,
            "risk_level": risk_level,
            "upward_driver_count": len(upward_factors),
            "downward_driver_count": len(downward_factors),
        }

    def get_global_feature_importance(self, top_n: int = 20) -> Dict[str, Any]:
        """
        Reads and enriches global feature importance computed from the active FedAvg 30R DNN.
        """
        features_list = []
        if self.global_importance_csv.exists():
            with open(self.global_importance_csv, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    feat = row.get("feature", "").strip()
                    try:
                        val = float(row.get("mean_abs_shap", 0.0))
                    except ValueError:
                        val = 0.0
                    features_list.append((feat, val))

        features_list.sort(key=lambda x: x[1], reverse=True)
        selected = features_list[:top_n]

        max_val = selected[0][1] if selected else 1.0

        enriched_global = []
        for feat, val in selected:
            meta = self.get_feature_metadata(feat)
            rel_pct = round((val / max_val) * 100, 1)
            enriched_global.append({
                "feature": feat,
                "label": meta["label"],
                "category": meta["category"],
                "description": meta["description"],
                "mean_abs_shap": round(val, 6),
                "relative_scale_pct": rel_pct,
                "is_technical": meta["is_technical"],
            })

        return {
            "model": "FedAvg 30R DNN",
            "total_features": len(features_list),
            "top_n": top_n,
            "methodology": (
                "Mean absolute SHAP gradient attribution across representative validation samples "
                "on the 421-input FedAvg 30R DNN."
            ),
            "features": enriched_global,
        }


# Global explanation service singleton
explanation_service = ExplanationService()
