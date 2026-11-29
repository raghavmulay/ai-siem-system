from flask import Blueprint, jsonify, request
from backend.services.db_service import get_logs, clear_all
import time

logs_bp = Blueprint("logs", __name__)

# Request timeout in seconds
REQUEST_TIMEOUT = 15


@logs_bp.route("/logs", methods=["GET"])
def fetch_logs():
    start_time = time.time()
    search   = request.args.get("search", "").strip()
    start    = request.args.get("start")
    end      = request.args.get("end")
    severity = request.args.get("severity")
    limit    = int(request.args.get("limit", 100))
    
    try:
        # Add timeout check
        elapsed = time.time() - start_time
        if elapsed > REQUEST_TIMEOUT:
            return jsonify({"error": "Request timeout"}), 503
            
        result = get_logs(limit=limit, search=search, start=start, end=end, severity=severity)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@logs_bp.route("/clear", methods=["DELETE"])
def clear_logs():
    """Wipes all logs and alerts from the database."""
    start_time = time.time()
    try:
        # Add timeout check
        elapsed = time.time() - start_time
        if elapsed > REQUEST_TIMEOUT:
            return jsonify({"error": "Request timeout"}), 503
            
        clear_all()
        return jsonify({"message": "All logs and alerts cleared"}), 200
    except ValueError as e:
        # Specific error for production database protection
        return jsonify({"error": str(e), "protection": True}), 403
    except Exception as e:
        return jsonify({"error": str(e)}), 500