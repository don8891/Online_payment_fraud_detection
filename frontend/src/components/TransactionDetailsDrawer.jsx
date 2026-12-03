import React, { useState } from 'react';
import {
  X,
  ShieldAlert,
  ShieldCheck,
  HelpCircle,
  Layers,
  CreditCard,
  Laptop,
  Mail,
  MapPin,
  TrendingUp,
  TrendingDown,
  Info,
  CheckCircle,
  AlertTriangle,
  Lightbulb,
  FileText,
  Sliders
} from 'lucide-react';

export default function TransactionDetailsDrawer({
  transaction,
  onClose,
  modelInfo = {}
}) {
  if (!transaction) return null;

  const [activeTab, setActiveTab] = useState('explanation'); // 'explanation' | 'raw_features'

  const {
    transaction_id,
    amount,
    fraud_probability = 0,
    prediction = 0,
    risk_level = 'LOW',
    raw_features = {},
    explanation = [],
    explanation_summary = null
  } = transaction;

  const modelName = modelInfo?.model || 'FedAvg 30R DNN';
  const threshold = modelInfo?.threshold !== undefined ? Number(modelInfo.threshold) : 0.89;
  const isFraud = prediction === 1;
  const probNum = Number(fraud_probability) || 0;
  const probPct = (probNum * 100).toFixed(1);

  // Group IEEE-CIS raw features logically
  const featureGroups = {
    "Transaction Metadata": ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD"],
    "Payment Card Details": ["card1", "card2", "card3", "card4", "card5", "card6"],
    "Email Domains": ["P_emaildomain", "R_emaildomain"],
    "Location & Region": ["addr1", "addr2", "dist1", "dist2"],
    "Device & Environment": ["DeviceType", "DeviceInfo", "id_12", "id_15", "id_30", "id_31", "id_32", "id_33"],
    "Verification & Match Indicators": ["M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"],
  };

  const categorizedKeys = new Set(Object.values(featureGroups).flat());
  const otherKeys = Object.keys(raw_features).filter(k => !categorizedKeys.has(k));

  const formatAmount = (amt) => {
    if (amt === null || amt === undefined || isNaN(amt)) return 'N/A';
    return new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR' }).format(amt);
  };

  return (
    <div className="fixed inset-0 z-50 overflow-hidden bg-slate-950/60 backdrop-blur-xs flex justify-end transition-opacity">
      <div className="w-full max-w-xl bg-white h-full shadow-2xl flex flex-col overflow-hidden border-l border-slate-200">
        
        {/* Drawer Header */}
        <div className="bg-slate-900 text-white p-5 flex items-center justify-between border-b border-slate-800">
          <div>
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono uppercase tracking-widest text-blue-400 font-bold">
                {modelName} Decision Inspector
              </span>
              <span className="text-[10px] bg-slate-800 text-slate-300 px-2 py-0.5 rounded-full font-mono">
                Cutoff ≥ {threshold.toFixed(2)}
              </span>
            </div>
            <h3 className="text-lg font-bold text-slate-100 flex items-center gap-2 mt-1 font-mono">
              {transaction_id}
            </h3>
          </div>
          <button
            onClick={onClose}
            type="button"
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors cursor-pointer"
            title="Close drawer"
          >
            <X size={20} />
          </button>
        </div>

        {/* Tab Selector */}
        <div className="flex border-b border-slate-200 bg-slate-50 px-6 pt-3 gap-4">
          <button
            type="button"
            onClick={() => setActiveTab('explanation')}
            className={`pb-2.5 text-xs font-bold transition-colors border-b-2 cursor-pointer flex items-center gap-1.5 ${
              activeTab === 'explanation'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            <Lightbulb size={14} />
            SHAP Explainability & Guidance
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('raw_features')}
            className={`pb-2.5 text-xs font-bold transition-colors border-b-2 cursor-pointer flex items-center gap-1.5 ${
              activeTab === 'raw_features'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-slate-500 hover:text-slate-800'
            }`}
          >
            <Layers size={14} />
            Raw Feature Ledger ({Object.keys(raw_features).length})
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          
          {/* Risk Prediction Summary Card */}
          <div className={`p-5 rounded-2xl border space-y-4 ${
            isFraud ? 'bg-rose-50/70 border-rose-200' : 'bg-emerald-50/70 border-emerald-200'
          }`}>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                {isFraud ? (
                  <ShieldAlert size={28} className="text-rose-600 shrink-0" />
                ) : (
                  <ShieldCheck size={28} className="text-emerald-600 shrink-0" />
                )}
                <div>
                  <h4 className={`text-base font-extrabold ${isFraud ? 'text-rose-900' : 'text-emerald-900'}`}>
                    {isFraud ? 'Classified as Fraudulent' : 'Classified as Legitimate'}
                  </h4>
                  <p className="text-xs text-slate-500">
                    Model evaluation cutoff: ≥ {threshold.toFixed(2)}
                  </p>
                </div>
              </div>

              <span className={`px-3 py-1 rounded-full text-xs font-black uppercase border ${
                risk_level === 'HIGH'
                  ? 'bg-rose-600 text-white border-rose-700'
                  : risk_level === 'MEDIUM'
                  ? 'bg-amber-500 text-white border-amber-600'
                  : 'bg-emerald-600 text-white border-emerald-700'
              }`}>
                {risk_level} RISK
              </span>
            </div>

            {/* Probability Gauge Bar */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs font-semibold text-slate-700">
                <span>Model Output Probability:</span>
                <strong className={`font-mono text-sm ${isFraud ? 'text-rose-600' : 'text-emerald-700'}`}>
                  {probPct}% ({probNum.toFixed(4)})
                </strong>
              </div>
              <div className="w-full bg-slate-200 rounded-full h-2.5 overflow-hidden">
                <div
                  className={`h-full transition-all duration-300 ${
                    probNum >= threshold ? 'bg-rose-600' : probNum >= 0.50 ? 'bg-amber-500' : 'bg-emerald-500'
                  }`}
                  style={{ width: `${Math.min(100, Math.max(3, probNum * 100))}%` }}
                />
              </div>
            </div>

            {/* Amount & Classification */}
            <div className="pt-2 border-t border-slate-200/70 flex justify-between items-center text-xs">
              <span className="text-slate-600 font-medium">Transaction Amount:</span>
              <span className="text-sm font-bold text-slate-900 font-mono">
                {formatAmount(amount)}
              </span>
            </div>
          </div>

          {/* TAB 1: SHAP EXPLAINABILITY */}
          {activeTab === 'explanation' && (
            <div className="space-y-5 animate-fade-in">
              
              {/* Executive Summary Narrative */}
              {explanation_summary?.narrative && (
                <div className="bg-slate-900 text-white rounded-xl p-4 space-y-2.5 shadow-xs">
                  <div className="flex items-center gap-2 text-xs font-bold text-blue-400 uppercase tracking-wider">
                    <Info size={14} />
                    Analyst Executive Synthesis
                  </div>
                  <p className="text-xs text-slate-200 leading-relaxed">
                    {explanation_summary.narrative}
                  </p>
                  {explanation_summary.analyst_recommendation && (
                    <div className="mt-2 pt-2 border-t border-slate-800 text-[11px] text-amber-300 flex items-start gap-1.5">
                      <AlertTriangle size={13} className="shrink-0 mt-0.5" />
                      <span>{explanation_summary.analyst_recommendation}</span>
                    </div>
                  )}
                </div>
              )}

              {/* Contributing Features Breakdown */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-bold text-slate-800 uppercase tracking-wider flex items-center gap-1.5">
                    <Sliders size={14} className="text-blue-600" />
                    Key Decision Drivers (SHAP Local Attribution)
                  </h4>
                  <span className="text-[11px] text-slate-500">
                    Top {explanation.length} Influential Factors
                  </span>
                </div>

                {explanation && explanation.length > 0 ? (
                  <div className="space-y-3">
                    {explanation.map((item, index) => {
                      const isUpward = item.shap_value > 0;
                      const absShap = Math.abs(Number(item.shap_value) || 0);
                      const relPct = item.relative_importance_pct !== undefined ? item.relative_importance_pct : 0;

                      return (
                        <div
                          key={`${item.feature}-${index}`}
                          className="bg-white p-4 rounded-xl border border-slate-200 shadow-2xs space-y-2.5 hover:border-slate-300 transition-colors"
                        >
                          {/* Card Header: Human Label + Impact Badge */}
                          <div className="flex items-start justify-between gap-3">
                            <div>
                              <div className="flex items-center gap-2 flex-wrap">
                                <h5 className="text-xs font-extrabold text-slate-900">
                                  {item.human_label || item.feature}
                                </h5>
                                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 border border-slate-200">
                                  {item.feature}
                                </span>
                              </div>
                              <span className="text-[10px] font-semibold text-slate-400 block mt-0.5">
                                Category: {item.category || 'Dataset Feature'}
                              </span>
                            </div>

                            <span className={`inline-flex items-center gap-1 text-[11px] font-bold rounded-full px-2.5 py-1 shrink-0 ${
                              isUpward
                                ? 'bg-rose-100 text-rose-800 border border-rose-200'
                                : 'bg-emerald-100 text-emerald-800 border border-emerald-200'
                            }`}>
                              {isUpward ? (
                                <>
                                  <TrendingUp size={12} className="text-rose-600" />
                                  <span>Increases Risk</span>
                                </>
                              ) : (
                                <>
                                  <TrendingDown size={12} className="text-emerald-600" />
                                  <span>Reduces Risk</span>
                                </>
                              )}
                            </span>
                          </div>

                          {/* Relative Contribution Bar */}
                          <div className="space-y-1">
                            <div className="flex justify-between text-[11px] text-slate-600">
                              <span>Relative influence among top factors:</span>
                              <strong className="font-mono text-slate-800">
                                {relPct}% ({isUpward ? `+${absShap.toFixed(4)}` : `-${absShap.toFixed(4)}`} logit)
                              </strong>
                            </div>
                            <div className="w-full bg-slate-100 rounded-full h-1.5 overflow-hidden">
                              <div
                                className={`h-full ${isUpward ? 'bg-rose-500' : 'bg-emerald-500'}`}
                                style={{ width: `${Math.min(100, Math.max(5, relPct))}%` }}
                              />
                            </div>
                          </div>

                          {/* Description */}
                          {item.description && (
                            <p className="text-xs text-slate-600 bg-slate-50 p-2.5 rounded-lg border border-slate-100">
                              {item.description}
                            </p>
                          )}

                          {/* Investigation Tip */}
                          {item.investigation_tip && (
                            <div className="flex items-start gap-1.5 text-[11px] text-slate-500 pt-1 border-t border-slate-100">
                              <Lightbulb size={13} className="text-amber-500 shrink-0 mt-0.5" />
                              <span className="leading-tight">
                                <strong className="text-slate-700">Investigation Note:</strong> {item.investigation_tip}
                              </span>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="text-center p-6 bg-slate-50 rounded-xl border border-slate-200 text-xs text-slate-500">
                    No SHAP feature attribution data available for this transaction.
                  </div>
                )}
              </div>

              {/* Responsible AI Disclaimer */}
              <div className="p-3.5 bg-blue-50/60 border border-blue-200 rounded-xl space-y-1">
                <div className="flex items-center gap-1.5 text-xs font-bold text-blue-900">
                  <CheckCircle size={14} className="text-blue-600 shrink-0" />
                  Decision-Support & Governance Notice
                </div>
                <p className="text-[11px] text-blue-800 leading-relaxed">
                  Feature contributions reflect neural network mathematical attribution relative to reference baselines. 
                  SHAP scores explain the algorithm's statistical weighting and do not represent ground-truth proof of fraudulent activity.
                </p>
              </div>

            </div>
          )}

          {/* TAB 2: RAW FEATURE LEDGER */}
          {activeTab === 'raw_features' && (
            <div className="space-y-4 animate-fade-in">
              <h4 className="text-xs font-extrabold text-slate-900 uppercase tracking-wider flex items-center gap-2 pb-2 border-b border-slate-200">
                <Layers size={16} className="text-blue-600" />
                Raw IEEE-CIS Features ({Object.keys(raw_features).length} fields)
              </h4>

              {Object.entries(featureGroups).map(([groupTitle, fields]) => {
                const presentFields = fields.filter(f => raw_features.hasOwnProperty(f));
                if (presentFields.length === 0) return null;

                return (
                  <div key={groupTitle} className="space-y-1.5">
                    <h5 className="text-[11px] font-bold text-slate-600 uppercase tracking-wider flex items-center gap-1">
                      {groupTitle.includes("Card") && <CreditCard size={12} className="text-slate-400" />}
                      {groupTitle.includes("Device") && <Laptop size={12} className="text-slate-400" />}
                      {groupTitle.includes("Email") && <Mail size={12} className="text-slate-400" />}
                      {groupTitle.includes("Location") && <MapPin size={12} className="text-slate-400" />}
                      {groupTitle}
                    </h5>
                    <div className="grid grid-cols-2 gap-2 text-xs bg-slate-50 p-3 rounded-xl border border-slate-200">
                      {presentFields.map(key => (
                        <div key={key} className="overflow-hidden">
                          <span className="text-[10px] text-slate-400 block font-mono truncate">{key}</span>
                          <strong className="text-slate-800 font-mono truncate block">{String(raw_features[key])}</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}

              {/* Remaining attributes */}
              {otherKeys.length > 0 && (
                <div className="space-y-1.5">
                  <h5 className="text-[11px] font-bold text-slate-600 uppercase tracking-wider">
                    Remaining Attributes ({otherKeys.length})
                  </h5>
                  <div className="grid grid-cols-2 gap-2 text-xs bg-slate-50 p-3 rounded-xl border border-slate-200 max-h-48 overflow-y-auto">
                    {otherKeys.map(key => (
                      <div key={key} className="overflow-hidden">
                        <span className="text-[10px] text-slate-400 block font-mono truncate">{key}</span>
                        <strong className="text-slate-800 font-mono truncate block">{String(raw_features[key])}</strong>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

        </div>

        {/* Footer */}
        <div className="p-4 bg-slate-50 border-t border-slate-200 flex justify-end">
          <button
            onClick={onClose}
            type="button"
            className="w-full py-2.5 bg-slate-800 hover:bg-slate-900 text-white text-xs font-bold rounded-xl transition-colors cursor-pointer"
          >
            Close Details Panel
          </button>
        </div>

      </div>
    </div>
  );
}
