from flask import Blueprint, jsonify
from backend.services.db_service import get_logs
import time

stats_bp = Blueprint("stats", __name__)

# Static offline evaluation metrics from training_meta.json
OFFLINE_RF_METRICS = {
    "accuracy": 0.9627,
    "precision": 0.8893,
    "recall": 0.6666,
    "f1": 0.6988,
    "weighted_f1": 0.9475,
    "binary_tpr": 0.93,
    "binary_fpr": 0.0071,
}

OFFLINE_DNN_METRICS = {
    "accuracy": 0.9226,
    "precision": 0.6078,
    "recall": 0.7822,
    "f1": 0.6213,
    "weighted_f1": 0.9292,
}


@stats_bp.route("/stats", methods=["GET"])
def get_stats():
    """
    Get live operational statistics for RF and DNN models.
    
    Returns:
    {
        "rf": {
            "count": int,
            "normal": int,
            "attack": int,
            "avg_confidence": float,
            "avg_inference_ms": float,
            "distribution": {"Normal": int, "DoS": int, ...},
            "agreement_with_dnn": float,
            "agreement_count": int,
            "disagreement_count": int
        },
        "dnn": {
            "count": int,
            "normal": int,
            "attack": int,
            "avg_confidence": float,
            "avg_inference_ms": float,
            "distribution": {"Normal": int, "DoS": int, ...},
            "agreement_with_rf": float,
            "agreement_count": int,
            "disagreement_count": int
        },
        "offline": {
            "rf": {...},
            "dnn": {...}
        },
        "last_updated": "ISO8601 string"
    }
    """
    start_time = time.time()
    REQUEST_TIMEOUT = 15  # 15 seconds
    
    try:
        # Add timeout check
        elapsed = time.time() - start_time
        if elapsed > REQUEST_TIMEOUT:
            return jsonify({"error": "Request timeout"}), 503
        
        # Get recent logs for statistics
        logs = get_logs(limit=1000)
        
        # RF statistics
        rf_logs = [l for l in logs if l.get("attack_type") is not None]
        rf_normal = sum(1 for l in rf_logs if l["attack_type"].lower() == "normal")
        rf_attack = len(rf_logs) - rf_normal
        
        rf_confidences = [l.get("confidence") for l in rf_logs if l.get("confidence") is not None]
        rf_avg_conf = sum(rf_confidences) / len(rf_confidences) if rf_confidences else 0.0
        
        # Get inference times from logs that have timing info
        # Handle both empty dict {} and missing timing field
        rf_timings = []
        for l in logs:
            timing = l.get("timing")
            if timing and isinstance(timing, dict) and timing.get("rf_inference_ms"):
                val = timing.get("rf_inference_ms")
                if val is not None and val > 0:  # Exclude zero/None values
                    rf_timings.append(val)
        rf_avg_time = sum(rf_timings) / len(rf_timings) if rf_timings else None
        
        # RF distribution
        rf_dist = {}
        for l in rf_logs:
            at = l.get("attack_type", "Unknown")
            rf_dist[at] = rf_dist.get(at, 0) + 1
        
        # DNN statistics
        dnn_logs = [l for l in logs if l.get("dnn_prediction") is not None]
        dnn_normal = sum(1 for l in dnn_logs if l["dnn_prediction"].lower() == "normal")
        dnn_attack = len(dnn_logs) - dnn_normal
        
        dnn_confidences = [l.get("dnn_confidence") for l in dnn_logs if l.get("dnn_confidence") is not None]
        dnn_avg_conf = sum(dnn_confidences) / len(dnn_confidences) if dnn_confidences else 0.0
        
        # DNN inference times
        dnn_timings = []
        for l in logs:
            timing = l.get("timing")
            if timing and isinstance(timing, dict) and timing.get("dnn_inference_ms"):
                val = timing.get("dnn_inference_ms")
                if val is not None and val > 0:  # Exclude zero/None values
                    dnn_timings.append(val)
        dnn_avg_time = sum(dnn_timings) / len(dnn_timings) if dnn_timings else None
        
        # DNN distribution
        dnn_dist = {}
        for l in dnn_logs:
            dp = l.get("dnn_prediction", "Unknown")
            dnn_dist[dp] = dnn_dist.get(dp, 0) + 1
        
        # Agreement calculation (only for logs with both RF and DNN predictions)
        both = [l for l in logs if l.get("attack_type") and l.get("dnn_prediction")]
        agreements = sum(1 for l in both if l["attack_type"].lower() == l["dnn_prediction"].lower())
        
        rf_agreement = agreements / len(both) * 100 if both else 0.0
        dnn_agreement = agreements / len(both) * 100 if both else 0.0
        
        # Build response
        # Handle None timing values (display N/A)
        rf_avg_time_display = round(rf_avg_time, 3) if rf_avg_time is not None else None
        dnn_avg_time_display = round(dnn_avg_time, 3) if dnn_avg_time is not None else None
        
        stats = {
            "rf": {
                "count": len(rf_logs),
                "normal": rf_normal,
                "attack": rf_attack,
                "avg_confidence": round(rf_avg_conf, 4),
                "avg_inference_ms": rf_avg_time_display,
                "distribution": rf_dist,
                "agreement_with_dnn": round(rf_agreement, 1),
                "agreement_count": agreements,
                "disagreement_count": len(both) - agreements,
            },
            "dnn": {
                "count": len(dnn_logs),
                "normal": dnn_normal,
                "attack": dnn_attack,
                "avg_confidence": round(dnn_avg_conf, 4),
                "avg_inference_ms": dnn_avg_time_display,
                "distribution": dnn_dist,
                "agreement_with_rf": round(dnn_agreement, 1),
                "agreement_count": agreements,
                "disagreement_count": len(both) - agreements,
            },
            "offline": {
                "rf": OFFLINE_RF_METRICS,
                "dnn": OFFLINE_DNN_METRICS,
            },
            "last_updated": "Just now",
        }
        
        return jsonify(stats), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500
