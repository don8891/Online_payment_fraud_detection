import React, { useState, useRef } from 'react';
import {
  UploadCloud,
  FileText,
  Download,
  Play,
  CheckCircle2,
  Loader2,
  AlertCircle,
  FileCheck,
  FolderOpen,
  Table2,
  AlertTriangle,
  ShieldCheck,
  ShieldAlert,
  ArrowRight
} from 'lucide-react';

export default function FileUploadSection({
  selectedFile,
  fileMeta,
  onFileSelect,
  onAnalyze,
  onDownloadSample,
  isAnalyzing,
  analysisStep = 0,
  errorMessage,
  modelInfo = {},
  schemaValidation = null,
  isValidatingSchema = false
}) {
  const [isDragOver, setIsDragOver] = useState(false);
  const [showAllMappings, setShowAllMappings] = useState(false);
  const fileInputRef = useRef(null);

  const modelName = modelInfo?.model || 'FedAvg 30R DNN';
  const threshold = modelInfo?.threshold !== undefined ? Number(modelInfo.threshold).toFixed(2) : '0.89';

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      if (file.name.toLowerCase().endsWith('.csv')) {
        onFileSelect(file);
      } else {
        alert("Please select a valid CSV file (.csv)");
      }
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      const file = e.target.files[0];
      onFileSelect(file);
    }
  };

  const formatSize = (bytes) => {
    if (!bytes) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  const steps = [
    "Uploading CSV batch",
    "Aligning 421 features & scaling",
    `Running ${modelName} inference`,
    "Compiling fraud risk ledger"
  ];

  // Extract schema preview fields safely
  const mappingEntries = schemaValidation?.mapping
    ? Object.entries(schemaValidation.mapping)
    : [];
  const visibleMappings = showAllMappings ? mappingEntries : mappingEntries.slice(0, 8);
  const unmatchedColumns = schemaValidation?.unmatched_columns || [];
  const missingRequired = schemaValidation?.missing_required_features || schemaValidation?.missing_features || [];
  const schemaInvalid = schemaValidation && schemaValidation.is_valid === false;

  return (
    <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-xs space-y-5">
      {/* Section Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-3 border-b border-slate-100">
        <div>
          <h2 className="text-lg font-bold text-slate-900 tracking-tight flex items-center gap-2">
            <UploadCloud size={20} className="text-blue-600" />
            Upload Transaction Dataset
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Select or drag & drop a transaction CSV batch for schema validation and evaluation using {modelName}
          </p>
        </div>

        <button
          onClick={onDownloadSample}
          type="button"
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 rounded-xl transition-colors self-start sm:self-auto cursor-pointer"
        >
          <Download size={14} />
          Download Sample CSV
        </button>
      </div>

      {/* Drag & Drop Zone */}
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => !isAnalyzing && fileInputRef.current?.click()}
        className={`relative border-2 border-dashed rounded-2xl p-7 text-center cursor-pointer transition-all duration-200 ${
          isDragOver
            ? 'border-blue-500 bg-blue-50/60 scale-[1.005]'
            : selectedFile
            ? 'border-emerald-300 bg-emerald-50/20'
            : 'border-slate-300 hover:border-blue-400 bg-slate-50/40 hover:bg-slate-50'
        } ${isAnalyzing ? 'pointer-events-none opacity-80' : ''}`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv"
          onChange={handleFileChange}
          className="hidden"
        />

        <div className="flex flex-col items-center justify-center space-y-3">
          <div className={`p-3.5 rounded-2xl transition-transform ${
            selectedFile ? 'bg-emerald-100 text-emerald-600' : 'bg-blue-100 text-blue-600'
          }`}>
            <UploadCloud size={32} />
          </div>

          <div className="space-y-1">
            <h3 className="text-sm sm:text-base font-bold text-slate-800">
              {selectedFile ? 'Transaction CSV selected' : 'Drag & drop transaction CSV here'}
            </h3>
            <p className="text-xs text-slate-500">
              or use the button below to browse from your computer
            </p>
          </div>

          <div className="flex items-center gap-2 pt-1">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                if (!isAnalyzing) fileInputRef.current?.click();
              }}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-bold text-slate-700 bg-white border border-slate-300 hover:bg-slate-100 rounded-lg shadow-2xs transition-colors cursor-pointer"
            >
              <FolderOpen size={14} className="text-slate-500" />
              Choose CSV File
            </button>
            <span className="text-[11px] font-semibold text-slate-400">
              Accepted format: <strong className="text-slate-600">.csv</strong>
            </span>
          </div>
        </div>
      </div>

      {/* Selected File Details Bar & Action */}
      {selectedFile && (
        <div className="bg-slate-50 rounded-xl p-4 border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="p-2.5 bg-blue-600 text-white rounded-lg shrink-0">
              <FileText size={20} />
            </div>
            <div className="min-w-0">
              <p className="text-sm font-bold text-slate-900 truncate">
                {selectedFile.name}
              </p>
              <div className="flex items-center gap-3 text-xs text-slate-500 mt-0.5">
                <span>Size: <strong className="text-slate-700">{formatSize(selectedFile.size)}</strong></span>
                <span>&bull;</span>
                <span>
                  Total Transactions:{' '}
                  <strong className="text-slate-700">
                    {schemaValidation?.total_rows !== undefined
                      ? schemaValidation.total_rows.toLocaleString()
                      : fileMeta.rowCount > 0
                      ? fileMeta.rowCount.toLocaleString()
                      : 'Calculating...'}
                  </strong>
                </span>
              </div>
            </div>
          </div>

          <button
            onClick={onAnalyze}
            disabled={isAnalyzing || isValidatingSchema || schemaInvalid}
            type="button"
            className="inline-flex items-center justify-center gap-2 px-6 py-2.5 text-xs sm:text-sm font-bold text-white bg-blue-600 hover:bg-blue-700 active:bg-blue-800 rounded-xl shadow-md shadow-blue-600/20 disabled:opacity-50 disabled:cursor-not-allowed transition-all shrink-0 cursor-pointer"
          >
            {isAnalyzing ? (
              <>
                <Loader2 size={16} className="animate-spin" />
                Analyzing Transactions...
              </>
            ) : isValidatingSchema ? (
              <>
                <Loader2 size={16} className="animate-spin" />
                Validating Schema...
              </>
            ) : (
              <>
                <Play size={16} className="fill-white" />
                Analyze Transactions
              </>
            )}
          </button>
        </div>
      )}

      {/* CSV Schema Validation Preview */}
      {selectedFile && isValidatingSchema && (
        <div className="bg-slate-50 border border-slate-200 rounded-xl p-4 flex items-center gap-3 text-xs text-slate-600">
          <Loader2 size={16} className="animate-spin text-blue-600 shrink-0" />
          <span>Inspecting CSV headings, detecting column aliases, and validating schema compatibility...</span>
        </div>
      )}

      {selectedFile && !isValidatingSchema && schemaValidation && (
        <div className={`rounded-2xl border p-5 space-y-4 ${
          schemaValidation.is_valid
            ? 'bg-slate-50/70 border-slate-200'
            : 'bg-rose-50/50 border-rose-200'
        }`}>
          {/* Preview Header & Status Badges */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-200/80">
            <div className="flex items-center gap-2">
              <Table2 size={17} className="text-blue-600" />
              <div>
                <h3 className="text-sm font-extrabold text-slate-900">
                  CSV Schema Validation Preview
                </h3>
                <p className="text-[11px] text-slate-500">
                  Uploaded file: <strong className="font-mono text-slate-700">{selectedFile.name}</strong> &bull; Total transactions: <strong className="font-mono text-slate-700">{schemaValidation.total_rows ?? 0}</strong>
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 flex-wrap">
              {schemaValidation.reliability_level && (
                <span className={`text-[10px] font-bold px-2.5 py-1 rounded-full border uppercase ${
                  schemaValidation.reliability_level === 'HIGH'
                    ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                    : schemaValidation.reliability_level === 'MEDIUM'
                    ? 'bg-blue-50 text-blue-700 border-blue-200'
                    : schemaValidation.reliability_level === 'LOW'
                    ? 'bg-amber-50 text-amber-800 border-amber-200'
                    : 'bg-rose-50 text-rose-700 border-rose-200'
                }`}>
                  Reliability: {schemaValidation.reliability_level}
                </span>
              )}

              <span className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1 rounded-full border ${
                schemaValidation.is_valid
                  ? 'bg-emerald-100 text-emerald-800 border-emerald-300'
                  : 'bg-rose-100 text-rose-800 border-rose-300'
              }`}>
                {schemaValidation.is_valid ? (
                  <>
                    <ShieldCheck size={14} className="text-emerald-600" />
                    Schema validation passed
                  </>
                ) : (
                  <>
                    <ShieldAlert size={14} className="text-rose-600" />
                    Schema validation failed
                  </>
                )}
              </span>
            </div>
          </div>

          {/* Summary Counts */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-xl p-3">
              <span className="text-[11px] font-medium text-slate-500 block">Total Transactions</span>
              <strong className="text-base font-black text-slate-900 font-mono">
                {(schemaValidation.total_rows ?? 0).toLocaleString()}
              </strong>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-3">
              <span className="text-[11px] font-medium text-slate-500 block">Detected Mappings</span>
              <strong className="text-base font-black text-blue-700 font-mono">
                {mappingEntries.length}
              </strong>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-3">
              <span className="text-[11px] font-medium text-slate-500 block">Unmatched Columns</span>
              <strong className="text-base font-black text-amber-700 font-mono">
                {unmatchedColumns.length}
              </strong>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-3">
              <span className="text-[11px] font-medium text-slate-500 block">Missing Required Features</span>
              <strong className={`text-base font-black font-mono ${
                missingRequired.length === 0 ? 'text-emerald-700' : 'text-rose-600'
              }`}>
                {missingRequired.length}
              </strong>
            </div>
          </div>

          {/* Validation Errors */}
          {schemaValidation.errors?.length > 0 && (
            <div className="bg-rose-100/70 border border-rose-300 rounded-xl p-3.5 space-y-1.5 text-xs text-rose-900">
              <div className="font-bold flex items-center gap-1.5">
                <AlertCircle size={15} className="text-rose-600 shrink-0" />
                Required Schema Information Missing or Invalid
              </div>
              <ul className="list-disc pl-5 space-y-1">
                {schemaValidation.errors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Reliability / Behavioral Warnings */}
          {schemaValidation.warnings?.length > 0 && (
            <div className="bg-amber-50 border border-amber-200 rounded-xl p-3.5 space-y-1.5 text-xs text-amber-900">
              <div className="font-bold flex items-center gap-1.5">
                <AlertTriangle size={15} className="text-amber-600 shrink-0" />
                Schema & Reliability Notice
              </div>
              <ul className="list-disc pl-5 space-y-1">
                {schemaValidation.warnings.map((warn, i) => (
                  <li key={i}>{warn}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Detected Column Mappings Table */}
          {mappingEntries.length > 0 && (
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-4 py-2.5 bg-slate-100/80 border-b border-slate-200 flex items-center justify-between">
                <span className="text-xs font-bold text-slate-800">
                  Detected Column Mappings ({mappingEntries.length})
                </span>
                {mappingEntries.length > 8 && (
                  <button
                    type="button"
                    onClick={() => setShowAllMappings(prev => !prev)}
                    className="text-[11px] font-bold text-blue-600 hover:text-blue-800 cursor-pointer"
                  >
                    {showAllMappings ? 'Show Top 8' : `Show All ${mappingEntries.length}`}
                  </button>
                )}
              </div>
              <div className="max-h-56 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] uppercase text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="py-2 px-4 font-bold">Uploaded Heading</th>
                      <th className="py-2 px-2 text-center w-8"></th>
                      <th className="py-2 px-4 font-bold">Standard Feature</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {visibleMappings.map(([standardFeature, uploadedHeading]) => (
                      <tr key={standardFeature} className="hover:bg-slate-50/80">
                        <td className="py-2 px-4 font-mono text-slate-800 font-semibold">
                          {uploadedHeading}
                        </td>
                        <td className="py-2 px-2 text-center text-slate-400">
                          <ArrowRight size={13} className="inline" />
                        </td>
                        <td className="py-2 px-4 font-mono text-blue-700 font-bold">
                          {standardFeature}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Unmatched Columns */}
          {unmatchedColumns.length > 0 && (
            <div className="space-y-1.5">
              <span className="text-xs font-bold text-slate-700 block">
                Unmatched Columns ({unmatchedColumns.length} ignored during inference)
              </span>
              <div className="flex flex-wrap gap-1.5">
                {unmatchedColumns.slice(0, 20).map((col) => (
                  <span
                    key={col}
                    className="text-[11px] font-mono px-2 py-0.5 rounded-md bg-amber-50 text-amber-800 border border-amber-200"
                  >
                    {col}
                  </span>
                ))}
                {unmatchedColumns.length > 20 && (
                  <span className="text-[11px] text-slate-500 px-2 py-0.5">
                    +{unmatchedColumns.length - 20} more
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Small explanation of backend evaluation */}
      <div className="flex items-start gap-2.5 bg-slate-50 rounded-xl p-3 border border-slate-200/80 text-xs text-slate-600">
        <FileCheck size={16} className="text-blue-600 shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          Uploaded transactions are preprocessed by the backend pipeline (imputing missing values with training medians, encoding categorical mappings, and standard scaling), then evaluated through the <strong>{modelName}</strong> global model checkpoint using a decision threshold of <strong>≥ {threshold}</strong>.
        </p>
      </div>

      {/* Multi-stage Progress Loading State */}
      {isAnalyzing && (
        <div className="bg-blue-50/70 border border-blue-200 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-bold text-blue-900 uppercase tracking-wider flex items-center gap-2">
              <Loader2 size={16} className="animate-spin text-blue-600" />
              Machine Learning Evaluation in Progress
            </h4>
            <span className="text-xs font-bold text-blue-700 font-mono">
              Step {analysisStep + 1} of 4
            </span>
          </div>

          {/* Progress Bar */}
          <div className="w-full bg-blue-200/80 rounded-full h-2 overflow-hidden">
            <div
              className="bg-blue-600 h-full transition-all duration-500 ease-out"
              style={{ width: `${((analysisStep + 1) / 4) * 100}%` }}
            />
          </div>

          {/* Steps List */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            {steps.map((stepText, idx) => (
              <div
                key={idx}
                className={`p-2.5 rounded-lg flex items-center gap-2 font-semibold transition-colors ${
                  idx < analysisStep
                    ? 'bg-emerald-100/80 text-emerald-800 border border-emerald-300/50'
                    : idx === analysisStep
                    ? 'bg-white text-blue-900 border border-blue-300 shadow-xs font-bold'
                    : 'bg-blue-100/40 text-blue-400'
                }`}
              >
                {idx < analysisStep ? (
                  <CheckCircle2 size={14} className="text-emerald-600 shrink-0" />
                ) : idx === analysisStep ? (
                  <Loader2 size={14} className="animate-spin text-blue-600 shrink-0" />
                ) : (
                  <span className="w-3.5 h-3.5 rounded-full border border-blue-300 shrink-0" />
                )}
                <span className="truncate">{stepText}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Error Message Display */}
      {errorMessage && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 rounded-xl p-4 flex items-start gap-3 text-xs font-medium">
          <AlertCircle size={18} className="text-rose-600 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-bold text-rose-900">Analysis Error</p>
            <p>{errorMessage}</p>
          </div>
        </div>
      )}
    </div>
  );
}
