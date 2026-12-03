import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import pandas as pd
from backend.config import Config
from backend.services.model_service import fraud_model
from data_engine.csv_analyzer import CSVAnalyzer, analyze_csv
from data_engine.column_mapper import ColumnMapper
from data_engine.schema_validator import SchemaValidator

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Enable Cross-Origin Resource Sharing for Frontend communication
    CORS(app)

    @app.route('/api/health', methods=['GET'])
    def health_check():
        """
        Health check endpoint to verify backend operational status and model metadata.
        """
        return jsonify({
            "status": "ok",
            "model": fraud_model.model_name,
            "num_features": len(fraud_model.feature_names),
            "threshold": fraud_model.threshold
        }), 200

    @app.route('/api/sample-csv', methods=['GET'])
    def get_sample_csv():
        """
        Serve sample transaction CSV file for quick testing.
        """
        sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_transactions.csv"
        if not sample_path.exists():
            sample_path = Path(__file__).resolve().parents[0] / "static" / "sample_transactions.csv"

        if sample_path.exists():
            return send_file(
                sample_path,
                mimetype="text/csv",
                as_attachment=True,
                download_name="sample_transactions.csv"
            )
        return jsonify({"success": False, "error": "Sample file not found."}), 404

    @app.route('/api/predict', methods=['POST'])
    def predict():
        """
        Endpoint for uploaded transaction CSV predictions using FedProx DNN model.
        """
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "error": "No file uploaded. Please select a CSV transaction file."
            }), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "Empty filename provided. Please upload a valid CSV file."
            }), 400

        if not file.filename.lower().endswith('.csv'):
            return jsonify({
                "success": False,
                "error": "Invalid file type. Please upload a .csv file."
            }), 400

        try:
            df = pd.read_csv(file)
            if df.empty:
                return jsonify({
                    "success": False,
                    "error": "The uploaded CSV file contains no transaction rows."
                }), 400

            results = fraud_model.predict_dataframe(df)
            return jsonify(results), 200

        except ValueError as ve:
            return jsonify({
                "success": False,
                "error": str(ve)
            }), 400
        except Exception as e:
            return jsonify({
                "success": False,
                "error": f"Failed to analyze transaction file: {str(e)}"
            }), 500

    @app.route('/api/explainability/global', methods=['GET'])
    def get_global_explainability():
        """
        Endpoint to retrieve dynamic global SHAP feature importance computed
        from the active FedAvg 30R DNN model.
        """
        try:
            from backend.services.explanation_service import explanation_service
            top_n = request.args.get('top_n', default=25, type=int)
            global_data = explanation_service.get_global_feature_importance(top_n=top_n)
            return jsonify({
                "success": True,
                "data": global_data
            }), 200
        except Exception as e:
            return jsonify({
                "success": False,
                "error": f"Failed to retrieve global feature importance: {str(e)}"
            }), 500

    @app.route('/api/schema/validate', methods=['POST'])
    def validate_uploaded_schema():
        """
        Inspect an uploaded CSV file, analyze its columns, map them to the
        canonical IEEE-CIS schema, and return validation & reliability metadata.
        """
        if 'file' not in request.files:
            return jsonify({
                "success": False,
                "error": "No file uploaded. Please select a CSV transaction file."
            }), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({
                "success": False,
                "error": "Empty filename provided. Please upload a valid CSV file."
            }), 400

        if not file.filename.lower().endswith('.csv'):
            return jsonify({
                "success": False,
                "error": "Invalid file type. Please upload a .csv file."
            }), 400

        try:
            df, basic_analysis = analyze_csv(file)
            df_clean = df.copy()
            df_clean.columns = df_clean.columns.astype(str).str.strip()

            analyzer = CSVAnalyzer()
            detailed_analysis = analyzer.analyze_dataframe(df_clean)

            mapper = ColumnMapper()
            mapping_report = mapper.map_columns(list(df_clean.columns))

            validator = SchemaValidator()
            validation = validator.validate(
                df_clean,
                mapping_report=mapping_report,
                analysis_report=detailed_analysis,
            )

            # Present mapping as {canonical_feature: uploaded_column}
            canonical_to_source = {
                target: source
                for source, target in mapping_report["mapping"].items()
            }

            return jsonify({
                "success": True,
                "total_rows": basic_analysis["total_rows"],
                "total_columns": basic_analysis["total_columns"],
                "mapping": canonical_to_source,
                "mapped_features": list(canonical_to_source.keys()),
                "missing_features": validation["missing_required_features"],
                "missing_required_features": validation["missing_required_features"],
                "missing_information": validation["missing_information"],
                "missing_behavioral_groups": validation["missing_behavioral_groups"],
                "unmatched_columns": mapping_report.get(
                    "unmatched_columns",
                    mapping_report.get("unmapped_columns", []),
                ),
                "is_valid": validation["is_valid"],
                "schema_mode": validation["schema_mode"],
                "reliability_level": validation["reliability_level"],
                "coverage_pct": validation["coverage_pct"],
                "errors": validation["errors"],
                "warnings": validation["warnings"],
                "match_details": mapping_report["match_details"],
                "data_types": basic_analysis["data_types"],
                "missing_values": basic_analysis["missing_values"],
                "total_missing_values": sum(basic_analysis["missing_values"].values()),
            }), 200

        except Exception as e:
            return jsonify({
                "success": False,
                "error": f"Failed to validate CSV schema: {str(e)}"
            }), 400

    return app

app = create_app()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

