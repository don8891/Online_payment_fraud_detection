# ============================================================
# data_engine/feature_dictionary.py
#
# Canonical IEEE-CIS 421-feature schema, semantic metadata,
# multi-bank header alias registry, and value normalization maps.
# ============================================================

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd


# Verified multi-bank header aliases mapped to IEEE-CIS canonical features.
# Every alias below is verified against IEEE-CIS feature meaning and the
# frozen encoding in models/fedprox_category_mappings.pkl:
#   - Card_Type / CardType -> mapped ONLY to card6 (credit/debit funding type),
#     not card4 (network brand: visa/mastercard/american express/discover),
#     resolving the normalization collision.
#   - Excluded ambiguous names:
#       * Product_Category (often retail descriptions vs W/C/H/R/S codes)
#       * Payment_Method (often UPI/Wire/Wallet vs credit/debit)
#       * Card_Category (often Gold/Platinum tier vs credit/debit)
#       * Device (often device model -> DeviceInfo, not desktop/mobile -> DeviceType)
FEATURE_ALIASES: Dict[str, List[str]] = {
    "TransactionAmt": [
        "TransactionAmt",
        "TransactionAmount",
        "Txn_Value",
        "Amount",
        "Transaction_Amount",
    ],
    "ProductCD": [
        "ProductCD",
        "Product_Code",
    ],
    "card4": [
        "card4",
        "CardNetwork",
        "Card_Brand",
    ],
    "card6": [
        "card6",
        "CardType",
        "Card_Type",
        "Funding_Type",
    ],
    "DeviceType": [
        "DeviceType",
        "Device_Type",
    ],
    "P_emaildomain": [
        "P_emaildomain",
        "EmailDomain",
        "Payer_Email_Domain",
    ],
}


class FeatureDictionary:
    """
    Central knowledge base for the 421-feature IEEE-CIS Fraud Detection schema
    and external multi-bank CSV header aliases.
    """

    # Curated canonical metadata & banking synonym aliases.
    # Keys match exact IEEE-CIS column names expected by FraudDNN.
    CORE_FEATURES: Dict[str, Dict[str, Any]] = {
        "TransactionID": {
            "label": "Transaction Identifier",
            "category": "Transaction Core",
            "dtype": "identifier",
            "aliases": [
                "transaction_id", "transactionid", "txn_id", "tx_id", "id",
                "payment_id", "order_id", "reference_id", "trans_id", "trx_id",
            ],
        },
        "TransactionDT": {
            "label": "Transaction Timestamp Delta",
            "category": "Transaction Core",
            "dtype": "temporal",
            "aliases": [
                "transaction_dt", "transactiondt", "transaction_time", "txn_time",
                "tx_time", "timestamp", "created_at", "event_time", "datetime",
                "trans_date", "transaction_date", "date", "time",
            ],
        },
        "TransactionAmt": {
            "label": "Transaction Amount ($)",
            "category": "Transaction Core",
            "dtype": "numeric",
            "aliases": [
                "transaction_amt", "transactionamt", "transaction_amount",
                "transactionamount", "amount", "amt", "txn_amt", "txn_amount",
                "txn_value", "tx_amount", "payment_amount", "value",
                "total_amount", "purchase_amount", "trx_amt",
            ],
        },
        "ProductCD": {
            "label": "Product Service Code",
            "category": "Transaction Core",
            "dtype": "categorical",
            "aliases": [
                "product_cd", "productcd", "product_code", "product_type",
                "service_code", "product", "channel_code",
            ],
        },
        "card1": {
            "label": "Card Issuer ID (BIN / IIN)",
            "category": "Card Profile",
            "dtype": "numeric",
            "aliases": [
                "card1", "card_bin", "bin", "iin", "issuer_id", "card_issuer_id",
                "card_id", "pan_bin",
            ],
        },
        "card2": {
            "label": "Card Design & Tier Sub-code",
            "category": "Card Profile",
            "dtype": "numeric",
            "aliases": ["card2", "card_subcode", "card_tier_code"],
        },
        "card3": {
            "label": "Card Issuing Country Code",
            "category": "Card Profile",
            "dtype": "numeric",
            "aliases": [
                "card3", "issuer_country", "card_country_code", "issuing_country",
            ],
        },
        "card4": {
            "label": "Card Payment Network Brand",
            "category": "Card Profile",
            "dtype": "categorical",
            "aliases": [
                "card4", "card_network", "card_brand", "network", "scheme",
                "card_scheme", "payment_network", "brand",
            ],
        },
        "card5": {
            "label": "Card Issuing Bank Category",
            "category": "Card Profile",
            "dtype": "numeric",
            "aliases": ["card5", "bank_category", "issuer_category"],
        },
        "card6": {
            "label": "Card Funding Type",
            "category": "Card Profile",
            "dtype": "categorical",
            "aliases": [
                "card6", "card_type", "cardtype", "funding_type",
                "payment_type", "account_type",
            ],
        },
        "addr1": {
            "label": "Billing Postal / Regional District",
            "category": "Location & Address",
            "dtype": "numeric",
            "aliases": [
                "addr1", "billing_zip", "postal_code", "zip_code",
                "billing_region", "region_code", "billing_postal",
            ],
        },
        "addr2": {
            "label": "Billing Country Code",
            "category": "Location & Address",
            "dtype": "numeric",
            "aliases": [
                "addr2", "billing_country", "billing_country_code", "country_code",
            ],
        },
        "dist1": {
            "label": "Billing to Shipping Distance",
            "category": "Location & Address",
            "dtype": "numeric",
            "aliases": [
                "dist1", "distance", "billing_shipping_distance", "geo_distance",
            ],
        },
        "dist2": {
            "label": "Secondary Location Distance",
            "category": "Location & Address",
            "dtype": "numeric",
            "aliases": ["dist2", "ip_distance", "secondary_distance"],
        },
        "P_emaildomain": {
            "label": "Purchaser Email Domain",
            "category": "Identity & Contact",
            "dtype": "categorical",
            "aliases": [
                "p_emaildomain", "payer_email", "payer_email_domain",
                "purchaser_email", "customer_email", "email_domain",
                "sender_email", "email", "user_email",
            ],
        },
        "R_emaildomain": {
            "label": "Recipient Email Domain",
            "category": "Identity & Contact",
            "dtype": "categorical",
            "aliases": [
                "r_emaildomain", "receiver_email", "receiver_email_domain",
                "recipient_email", "merchant_email", "payee_email",
            ],
        },
        "DeviceType": {
            "label": "Client Device Classification",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": [
                "devicetype", "device_type", "platform", "client_type",
                "device_category",
            ],
        },
        "DeviceInfo": {
            "label": "Device Model & Hardware Name",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": [
                "deviceinfo", "device_info", "user_agent", "device_model",
                "device_name", "hardware_info",
            ],
        },
        "id_12": {
            "label": "Proxy / Identity Match Flag (id_12)",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": ["id_12", "proxy_flag", "identity_found"],
        },
        "id_15": {
            "label": "Account Authentication Status (id_15)",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": ["id_15", "account_status", "auth_status"],
        },
        "id_30": {
            "label": "Client Operating System",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": ["id_30", "os", "operating_system", "client_os"],
        },
        "id_31": {
            "label": "Client Web Browser & Engine",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": ["id_31", "browser", "web_browser", "client_browser"],
        },
        "id_33": {
            "label": "Screen Resolution Profile",
            "category": "Device & Environment",
            "dtype": "categorical",
            "aliases": ["id_33", "screen_resolution", "resolution"],
        },
    }

    # Categorical value normalizations aligned with models/fedprox_category_mappings.pkl
    CARD_NETWORK_MAP: Dict[str, str] = {
        "visa": "visa",
        "v": "visa",
        "mastercard": "mastercard",
        "master card": "mastercard",
        "mc": "mastercard",
        "amex": "american express",
        "american express": "american express",
        "american_express": "american express",
        "discover": "discover",
        "disc": "discover",
    }

    CARD_FUNDING_MAP: Dict[str, str] = {
        "credit": "credit",
        "credit card": "credit",
        "debit": "debit",
        "debit card": "debit",
        "charge": "charge card",
        "charge card": "charge card",
        "debit or credit": "debit or credit",
    }

    DEVICE_TYPE_MAP: Dict[str, str] = {
        "desktop": "desktop",
        "pc": "desktop",
        "web": "desktop",
        "laptop": "desktop",
        "mobile": "mobile",
        "phone": "mobile",
        "smartphone": "mobile",
        "ios": "mobile",
        "android": "mobile",
        "tablet": "mobile",
    }

    BOOLEAN_MATCH_MAP: Dict[str, str] = {
        "true": "T",
        "t": "T",
        "1": "T",
        "yes": "T",
        "y": "T",
        "match": "T",
        "false": "F",
        "f": "F",
        "0": "F",
        "no": "F",
        "n": "F",
        "mismatch": "F",
    }

    def __init__(self, base_dir: Optional[Path] = None):
        self.base_dir = (
            Path(base_dir)
            if base_dir is not None
            else Path(__file__).resolve().parents[1]
        )
        self._canonical_features: Optional[List[str]] = None
        self._alias_lookup: Optional[Dict[str, str]] = None

    @staticmethod
    def normalize_header(name: str) -> str:
        """Normalize a column header into a canonical snake-case token."""
        cleaned = str(name).strip().lower()
        cleaned = re.sub(r"[\s\-./]+", "_", cleaned)
        cleaned = re.sub(r"_+", "_", cleaned).strip("_")
        return cleaned

    @staticmethod
    def compact_header(name: str) -> str:
        """Strip all non-alphanumeric characters for aggressive fuzzy matching."""
        return re.sub(r"[^a-z0-9]", "", str(name).lower())

    def get_canonical_features(self) -> List[str]:
        """
        Return the exact 421 feature names in training order.
        Prefers data/processed/X_train.pkl, falling back to models/feature_info.pkl.
        """
        if self._canonical_features is not None:
            return list(self._canonical_features)

        x_train_path = self.base_dir / "data" / "processed" / "X_train.pkl"
        feature_info_path = self.base_dir / "models" / "feature_info.pkl"

        if x_train_path.exists():
            self._canonical_features = list(pd.read_pickle(x_train_path).columns)
        elif feature_info_path.exists():
            info = joblib.load(feature_info_path)
            self._canonical_features = list(info.get("feature_names", []))
        else:
            raise FileNotFoundError(
                "Could not locate canonical feature schema in "
                "data/processed/X_train.pkl or models/feature_info.pkl."
            )

        return list(self._canonical_features)

    def get_alias_lookup(self) -> Dict[str, str]:
        """
        Build normalized alias -> canonical IEEE-CIS feature name lookup dictionary.
        Includes all 421 canonical features plus curated bank synonyms.
        """
        if self._alias_lookup is not None:
            return dict(self._alias_lookup)

        lookup: Dict[str, str] = {}

        # Register all 421 canonical features (normalized & compact forms)
        for feat in self.get_canonical_features():
            lookup[self.normalize_header(feat)] = feat
            lookup[self.compact_header(feat)] = feat

        # Register curated multi-bank aliases & verified FEATURE_ALIASES
        for canonical, meta in self.CORE_FEATURES.items():
            combined_aliases = list(meta.get("aliases", [])) + list(
                FEATURE_ALIASES.get(canonical, [])
            )
            for alias in combined_aliases:
                for key in (self.normalize_header(alias), self.compact_header(alias)):
                    existing = lookup.get(key)
                    if existing is not None and existing != canonical:
                        raise ValueError(
                            f"Alias collision for '{alias}' (key='{key}'): "
                            f"mapped to both '{existing}' and '{canonical}'."
                        )
                    lookup[key] = canonical

        self._alias_lookup = lookup
        return dict(self._alias_lookup)

    def describe_feature(self, feature_name: str) -> Dict[str, Any]:
        """Return semantic metadata for any canonical IEEE-CIS feature."""
        if feature_name in self.CORE_FEATURES:
            meta = self.CORE_FEATURES[feature_name]
            return {
                "feature": feature_name,
                "label": meta["label"],
                "category": meta["category"],
                "dtype": meta["dtype"],
                "is_technical": False,
            }

        if feature_name.startswith("V") and feature_name[1:].isdigit():
            return {
                "feature": feature_name,
                "label": f"Vesta Behavioral Indicator ({feature_name})",
                "category": "Vesta Engineered Features",
                "dtype": "numeric",
                "is_technical": True,
            }
        if feature_name.startswith("C") and feature_name[1:].isdigit():
            return {
                "feature": feature_name,
                "label": f"Transaction Frequency Counter ({feature_name})",
                "category": "Behavioral Velocity & Counters",
                "dtype": "numeric",
                "is_technical": True,
            }
        if feature_name.startswith("D") and feature_name[1:].isdigit():
            return {
                "feature": feature_name,
                "label": f"Temporal Interval Delta ({feature_name})",
                "category": "Activity Deltas & Intervals",
                "dtype": "numeric",
                "is_technical": True,
            }
        if feature_name.startswith("M") and feature_name[1:].isdigit():
            return {
                "feature": feature_name,
                "label": f"Verification Match Indicator ({feature_name})",
                "category": "Verification & Match",
                "dtype": "categorical",
                "is_technical": False,
            }
        if feature_name.startswith("id_"):
            return {
                "feature": feature_name,
                "label": f"Identity Attribute ({feature_name})",
                "category": "Device & Environment",
                "dtype": "categorical" if feature_name in {"id_12", "id_15", "id_16", "id_28", "id_29", "id_30", "id_31", "id_33", "id_34", "id_35", "id_36", "id_37", "id_38"} else "numeric",
                "is_technical": True,
            }

        return {
            "feature": feature_name,
            "label": feature_name,
            "category": "General Features",
            "dtype": "numeric",
            "is_technical": True,
        }

    @staticmethod
    def extract_email_domain(value: Any) -> Any:
        """Extract domain portion if a full email address (user@domain.com) is given."""
        if pd.isna(value):
            return value
        text = str(value).strip().lower()
        if "@" in text:
            domain = text.split("@")[-1].strip()
            return domain if domain else "Unknown"
        return text
