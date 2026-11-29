from flask import Blueprint, jsonify, request
from backend.services.intelligence import detect_attack_chains
from backend.config.db_config import get_db
import time

attack_chains_bp = Blueprint("attack_chains", __name__)

REQUEST_TIMEOUT = 15  # 15 seconds


@attack_chains_bp.route("/attack-chains", methods=["GET"])
def get_attack_chains():
    """
    Returns detected multi-step attack chains from the last N minutes.
    Query param: ?window=10  (default 10 minutes)
    """
    start_time = time.time()
    try:
        window = int(request.args.get("window", 10))
        db = get_db()
        
        # Add timeout check
        elapsed = time.time() - start_time
        if elapsed > REQUEST_TIMEOUT:
            return jsonify({"error": "Request timeout", "chains": [], "count": 0}), 503
            
        chains = detect_attack_chains(db, window_minutes=window)
        return jsonify({"chains": chains, "count": len(chains)}), 200
    except Exception as e:
        return jsonify({"error": str(e), "chains": [], "count": 0}), 500
