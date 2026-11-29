from datetime import datetime
import time
from flask import Blueprint, jsonify, request
from backend.services import ml_service, db_service
from backend.services.intelligence import generate_alert, sort_alerts
from backend.config.db_config import get_db
from backend.services import dnn_service

predict_bp = Blueprint("predict", __name__)


@predict_bp.route("/predict", methods=["POST"])
def predict():
    """
    Pipeline:
        input → preprocess → ML prediction → decode label
              → detect frequency → assign severity
              → store log → generate & store alert → return response
    """
    try:
        body = request.get_json(silent=True) or {}
        features = body.get("features")
        force_anomaly = body.get("force_anomaly")  # optional: {"attack_type": "neptune"}

        if not features or not isinstance(features, list):
            return jsonify({"error": "Missing or invalid 'features' list in request body"}), 400

        now = datetime.utcnow()
        timing = {}

        # ── 1. ML prediction (RF + DNN) ───────────────────────────────────────
        # RF prediction (authoritative)
        rf_start = time.time()
        rf_result = ml_service.predict(features)
        timing["rf_inference_time"] = time.time() - rf_start
        
        # DNN prediction (informational, independent)
        dnn_start = time.time()
        dnn_result = dnn_service.predict(features)
        timing["dnn_inference_time"] = time.time() - dnn_start

        # Combine results: RF remains authoritative, DNN is informational
        result = {
            "anomaly":     rf_result["anomaly"],
            "attack_type": rf_result["attack_type"],
            "confidence":  rf_result["confidence"],
            # DNN results for informational purposes
            "dnn_prediction":    dnn_result.get("dnn_prediction"),
            "dnn_confidence":    dnn_result.get("dnn_confidence"),
            "dnn_model_version": dnn_result.get("dnn_model_version"),
        }

        # Override with forced anomaly when caller knows the true label
        if force_anomaly and isinstance(force_anomaly, dict):
            result["anomaly"]     = True
            result["attack_type"] = force_anomaly.get("attack_type", result["attack_type"])
            result["confidence"]  = force_anomaly.get("confidence", max(result["confidence"], 0.85))

        result["timestamp"] = now.isoformat() + "Z"

        # ── 2. Store log ──────────────────────────────────────────────────────
        db = get_db()
        db_start = time.time()
        
        # Add timing to result before inserting into DB
        result["timing"] = {
            "rf_inference_ms": timing["rf_inference_time"] * 1000,
            "dnn_inference_ms": timing["dnn_inference_time"] * 1000,
        }
        
        db_service.insert_log({
            **result,
            "features":  features,
            "timestamp": now,
            "severity":  "LOW",      # placeholder; updated below if alert fires
        })
        timing["db_write_time"] = time.time() - db_start

        # ── 3. Intelligence: severity + alert ────────────────────────────────
        alert = generate_alert({**result, "timestamp": now}, db)

        if alert:
            db_service.insert_alert(alert)
            result["severity"] = alert["severity"]
            result["alert"] = {
                "severity":  alert["severity"],
                "reason":    alert["reason"],
                "frequency": alert["frequency"],
            }
        else:
            result["severity"] = "LOW"

        # Add timing info to response for diagnostics
        result["timing"] = {
            "rf_inference_ms": timing["rf_inference_time"] * 1000,
            "dnn_inference_ms": timing["dnn_inference_time"] * 1000,
            "db_write_ms": timing["db_write_time"] * 1000,
            "total_ms": sum(timing.values()) * 1000,
        }

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# /logs is handled by logs_bp — removed duplicate route
