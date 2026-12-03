# ============================================================
# scripts/generate_explainability_figures.py
#
# Generates high-resolution visual previews of the updated
# FRAUDSHIELD Phase II Explainability Interface:
#   1. reports/figures/shap_transaction_drawer_preview.png
#   2. reports/figures/global_explainability_dashboard_preview.png
# ============================================================

import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------------
# Figure 1: Transaction Details Drawer UI Preview
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 12), dpi=200)
ax.set_facecolor("#0F172A")
fig.patch.set_facecolor("#0F172A")
ax.axis("off")

# Title Header
ax.text(0.05, 0.95, "FRAUDSHIELD: FedAvg 30R Decision Inspector", color="#38BDF8", fontsize=14, fontweight="bold", family="sans-serif")
ax.text(0.05, 0.92, "Transaction ID: 3400379.0  |  Amount: $1,265.50  |  Cutoff: tau >= 0.89", color="#94A3B8", fontsize=10, family="sans-serif")

# Decision Card
rect1 = patches.FancyBboxPatch((0.05, 0.77), 0.90, 0.12, boxstyle="round,pad=0.02", facecolor="#450A0A", edgecolor="#EF4444", linewidth=1.5)
ax.add_patch(rect1)
ax.text(0.08, 0.84, "CLASSIFIED AS FRAUDULENT (HIGH RISK)", color="#FCA5A5", fontsize=12, fontweight="bold")
ax.text(0.08, 0.80, "Model Fraud Probability: 98.94% (Threshold: 89.00%)", color="#F87171", fontsize=10)
ax.text(0.78, 0.84, "98.94%", color="#EF4444", fontsize=16, fontweight="bold", family="monospace")

# Executive Synthesis Narrative
rect2 = patches.FancyBboxPatch((0.05, 0.61), 0.90, 0.13, boxstyle="round,pad=0.02", facecolor="#1E293B", edgecolor="#334155", linewidth=1)
ax.add_patch(rect2)
ax.text(0.08, 0.70, "Analyst Executive Synthesis & Investigation Guidance", color="#38BDF8", fontsize=11, fontweight="bold")
narrative = (
    "Transaction 3400379.0 ($1,265.50) was assigned a fraud risk score of 98.94% (above cutoff of 89.00%).\n"
    "The primary risk-elevating factor was Vesta Behavioral Indicator (V306) (+15.3580 SHAP),\n"
    "indicating rapid consecutive transaction attempts. Mitigating evidence was provided by V316 (-22.1613).\n"
    "Action Recommended: Prompt 3D Secure / OTP challenge and corroborate device fingerprint."
)
ax.text(0.08, 0.62, narrative, color="#CBD5E1", fontsize=8.5, linespacing=1.4)

# SHAP Factor Breakdown Cards
ax.text(0.05, 0.56, "Key Decision Drivers (SHAP Local Attribution)", color="#F1F5F9", fontsize=12, fontweight="bold")

factors = [
    ("Vesta Behavioral Indicator (V306)", "V306", "+15.3580", "Increases Fraud Risk", "#EF4444", "#450A0A", 0.45, "Behavioral velocity burst: rapid consecutive attempts detected across cards."),
    ("Vesta Behavioral Indicator (V308)", "V308", "+11.7423", "Increases Fraud Risk", "#EF4444", "#450A0A", 0.34, "Heightened velocity and aggregated volume over sliding temporal window."),
    ("Vesta Behavioral Indicator (V307)", "V307", "+5.9331", "Increases Fraud Risk", "#F59E0B", "#451A03", 0.23, "Deviates from standard cardholder activity volume baselines."),
    ("Vesta Behavioral Indicator (V316)", "V316", "-22.1613", "Reduces Fraud Risk", "#10B981", "#064E3B", 0.12, "Mitigating factor: behavioral cadence aligns with legitimate customer history."),
]

y_pos = 0.44
for label, code, shap, badge, badge_color, bg_color, bar_w, tip in factors:
    rect = patches.FancyBboxPatch((0.05, y_pos), 0.90, 0.095, boxstyle="round,pad=0.015", facecolor="#1E293B", edgecolor="#334155", linewidth=1)
    ax.add_patch(rect)
    ax.text(0.08, y_pos + 0.065, f"{label} ({code})", color="#F8FAFC", fontsize=10, fontweight="bold")
    ax.text(0.68, y_pos + 0.065, badge, color=badge_color, fontsize=9, fontweight="bold")
    ax.text(0.85, y_pos + 0.065, shap, color="#CBD5E1", fontsize=9, fontweight="bold", family="monospace")
    
    # Impact progress bar
    bar_bg = patches.Rectangle((0.08, y_pos + 0.04), 0.84, 0.008, facecolor="#334155")
    ax.add_patch(bar_bg)
    bar_fg = patches.Rectangle((0.08, y_pos + 0.04), 0.84 * bar_w, 0.008, facecolor=badge_color)
    ax.add_patch(bar_fg)
    
    ax.text(0.08, y_pos + 0.015, f"Tip: {tip}", color="#94A3B8", fontsize=8, style="italic")
    y_pos -= 0.11

# Responsible AI Footer
rect_foot = patches.FancyBboxPatch((0.05, 0.02), 0.90, 0.07, boxstyle="round,pad=0.015", facecolor="#0B132B", edgecolor="#1E3A8A", linewidth=1)
ax.add_patch(rect_foot)
ax.text(0.08, 0.055, "Decision-Support & Governance Notice (SR 11-7 / Model Risk Management)", color="#60A5FA", fontsize=8.5, fontweight="bold")
ax.text(0.08, 0.03, "SHAP values represent mathematical attribution relative to reference baselines and do not constitute absolute proof of fraud.", color="#94A3B8", fontsize=7.5)

plt.tight_layout()
preview1 = FIG_DIR / "shap_transaction_drawer_preview.png"
plt.savefig(preview1, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {preview1}")

# -------------------------------------------------------------------------
# Figure 2: Global Explainability Dashboard Preview
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 7), dpi=200)
ax.set_facecolor("#0F172A")
fig.patch.set_facecolor("#0F172A")

features = [
    "Client Device Type (DeviceType)",
    "Screen Color Depth (id_32)",
    "Card Funding Type (card6)",
    "Login Mechanism (id_34)",
    "Temporal Delta D3 (D3)",
    "Client Operating System (id_30)",
    "Product Service Code (ProductCD)",
    "Transaction Amount ($) (TransactionAmt)",
    "Vesta Behavioral Velocity (V95)",
    "Session Freshness (id_29)",
    "Client Browser Engine (id_31)",
    "Vesta Velocity (V69)",
    "Transaction Timestamp (TransactionDT)",
    "Match Indicator M6 (M6)",
    "Vesta Behavioral Metric (V303)",
]
shap_values = [
    0.8251, 0.7875, 0.5094, 0.4986, 0.4017,
    0.3878, 0.3637, 0.3551, 0.3108, 0.3090,
    0.2956, 0.2819, 0.2799, 0.2579, 0.2496,
]
# Reverse order for horizontal bar chart (top at top)
features = features[::-1]
shap_values = shap_values[::-1]

bars = ax.barh(features, shap_values, color="#3B82F6", edgecolor="#60A5FA", height=0.65)
# Highlight top 3
bars[-1].set_color("#EF4444")
bars[-1].set_edgecolor("#F87171")
bars[-2].set_color("#F97316")
bars[-2].set_edgecolor("#FB923C")
bars[-3].set_color("#F59E0B")
bars[-3].set_edgecolor("#FCD34D")

ax.set_xlabel("Mean Absolute SHAP Value (Logit Output Scale)", color="#94A3B8", fontsize=11, labelpad=10)
ax.set_title("FRAUDSHIELD: Global Feature Attribution (FedAvg 30R DNN Model)", color="#F8FAFC", fontsize=13, fontweight="bold", pad=15)
ax.tick_params(colors="#CBD5E1", labelsize=9)
ax.grid(axis="x", color="#334155", linestyle="--", alpha=0.6)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#475569")
ax.spines["bottom"].set_color("#475569")

# Value annotations
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.015, bar.get_y() + bar.get_height()/2, f"{w:.4f}", ha="left", va="center", color="#E2E8F0", fontsize=8.5, fontweight="bold", family="monospace")

plt.tight_layout()
preview2 = FIG_DIR / "global_explainability_dashboard_preview.png"
plt.savefig(preview2, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {preview2}")
