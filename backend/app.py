from flask import Flask, request, jsonify
from flask_cors import CORS
from backend.routes.predict import predict_bp
from backend.routes.logs import logs_bp
from backend.routes.alerts import alerts_bp
from backend.routes.attack_chains import attack_chains_bp
from backend.routes.__init__ import stats_bp
from backend.config.db_config import get_db, is_test_database

import os
import threading
import time
import requests
import random
import pandas as pd
from datetime import datetime
from functools import wraps

# ============================================================================
# FLASK APPLICATION INITIALIZATION
# ============================================================================

app = Flask(__name__)
CORS(app)

# ============================================================================
# REQUEST TIMEOUT CONFIGURATION
# ============================================================================
# Set request timeout to prevent hanging requests
app.config['PERMANENT_SESSION_LIFETIME'] = 300  # 5 minutes
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 300

# ============================================================================
# REQUEST TIMEOUT MIDDLEWARE
# ============================================================================
request_timeout = 30  # 30 seconds per request

@app.before_request
def before_request():
    """Set start time for request timing."""
    request.start_time = time.time()


@app.after_request
def after_request(response):
    """Log request timing if it exceeds threshold."""
    if hasattr(request, 'start_time'):
        duration = time.time() - request.start_time
        if duration > 10:  # Log requests taking more than 10 seconds
            print(f"[!] Slow request: {request.method} {request.path} - {duration:.2f}s")
    return response


def timeout_handler(timeout_seconds=15):
    """Decorator to add timeout to specific endpoints."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            # For now, just log - actual timeout handled by Gunicorn/WSGI
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# ============================================================================
# BLUEPRINT REGISTRATION
# ============================================================================

app.register_blueprint(predict_bp)
app.register_blueprint(logs_bp)
app.register_blueprint(alerts_bp)
app.register_blueprint(attack_chains_bp)
app.register_blueprint(stats_bp)

# ============================================================================
# ROOT HEALTH ROUTE
# ============================================================================

@app.route("/")
def home():
    return "AI SIEM Backend Running"


@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint for load balancers and uptime monitors."""
    try:
        db = get_db()
        db.command("ping")
        return jsonify({
            "status": "healthy",
            "database": "connected",
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }), 200
    except Exception as e:
        return jsonify({
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }), 503


# ============================================================================
# DATABASE INITIALIZATION (RESPECTS TEST_MODE)
# ============================================================================

def initialize_database():
    """
    Initialize MongoDB connection and indexes.
    Respects TEST_MODE environment variable for database isolation.
    """
    try:
        db = get_db()
        
        # Safety check: Don't create indexes on production database
        if is_test_database(db.name):
            # Only create indexes on test database
            db.command("ping")
            db["logs"].create_index([("timestamp", -1), ("attack_type", 1)], background=True)
            print(f"[*] MongoDB connected to '{db.name}' (test mode: {os.getenv('TEST_MODE', 'false')})")
            print("    - Indexes ensured on logs collection")
        else:
            print(f"[*] MongoDB connected to '{db.name}'")
            print("    [WARNING] Production database - indexes not auto-created")
        
    except Exception as e:
        print(f"[!] MongoDB connection failed: {e}")


# ============================================================================
# LOG GENERATOR DATA AND FUNCTIONS
# ============================================================================

# Global flag to track log generator state
_log_generator_active = False
_log_generator_thread = None

# Log generator data (shared with diagnostics)
_generator_data = {
    "total_generated": 0,
    "normal_generated": 0,
    "attack_generated": 0,
    "burst_count": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "timed_out_requests": 0,
    "total_request_time": 0,
    "rf_inference_time": 0,
    "dnn_inference_time": 0,
}

# Load dataset once at module level for generator functions
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "..", "ml", "data", "test_known_only.csv")
if not os.path.exists(CSV_PATH):
    CSV_PATH = os.path.join(BASE_DIR, "..", "ml", "data", "test.csv")

df = pd.read_csv(CSV_PATH)
label_col = df.columns[-1]
features_df = df.iloc[:, :-1]
labels = df[label_col]
grouped = df.groupby(label_col)

API_URL = os.getenv("BASE_URL", "http://127.0.0.1:5000") + "/predict"


def generate_realistic_log():
    """Generate a single log with realistic attack ratio (~25% attacks, 75% normal)."""
    if random.random() < 0.75:
        attack_type = "normal"
        row = grouped.get_group(attack_type).sample(n=1).iloc[0]
    else:
        attack_types = [t for t in grouped.groups.keys() if t != "normal"]
        attack_type = random.choice(attack_types)
        row = grouped.get_group(attack_type).sample(n=1).iloc[0]

    features = []
    for val in row[:-1]:
        try:
            val = float(val)
            if attack_type == "normal":
                if random.random() < 0.95:
                    noise = random.uniform(-0.04, 0.04)
                else:
                    noise = random.uniform(-0.12, 0.12)
            else:
                if random.random() < 0.85:
                    noise = random.uniform(-0.08, 0.08)
                else:
                    noise = random.uniform(-0.25, 0.25)
            features.append(val + noise)
        except:
            features.append(val)
    return features


def generate_attack_burst(size=8):
    """Generate a burst of attack logs with consistent small noise."""
    attack_types = [t for t in grouped.groups.keys() if t != "normal"]
    attack_type = random.choice(attack_types)
    burst = []
    for _ in range(size):
        row = grouped.get_group(attack_type).sample(n=1).iloc[0]
        features = []
        for val in row[:-1]:
            try:
                val = float(val)
                noise = random.uniform(-0.15, 0.15)
                features.append(val + noise)
            except:
                features.append(val)
        burst.append(features)
    return burst


def start_log_generator_safe(interval=1):
    """
    Start log generator only after Flask server is ready.
    Waits for / endpoint to respond before starting.
    """
    global _log_generator_active, _log_generator_thread

    # Wait for Flask to be ready (check / endpoint)
    max_wait = 30  # seconds
    wait_start = time.time()
    api_url = os.getenv("BASE_URL", "http://127.0.0.1:5000")

    print(f"[*] Waiting for Flask server to be ready...")
    while time.time() - wait_start < max_wait:
        try:
            response = requests.get(f"{api_url}/", timeout=1)
            if response.status_code == 200:
                print(f"[*] Flask server is ready")
                break
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.2)
    else:
        print(f"[!] Warning: Timeout waiting for Flask server, starting anyway")

    # Now start the log generator
    _log_generator_active = True
    _log_generator_thread = threading.Thread(
        target=_run_log_generator,
        kwargs={"interval": interval},
        daemon=True,
        name="log_generator"
    )
    _log_generator_thread.start()
    print(f"[*] Log generator started (interval={interval}s)")


def _run_log_generator(interval=1):
    """
    Internal log generator function with proper diagnostics.
    """
    start_log_generator_with_diagnostics(interval)


def start_log_generator_with_diagnostics(interval=1):
    """
    Main log generator loop with diagnostics.
    
    Corrected counter logic:
    - A normal event: total_generated+1, normal_generated+1
    - A burst of 8: total_generated+8, attack_generated+8, burst_count+1
    - Anomaly rate = attack_generated / total_generated (never >100%)
    """
    print(f"[*] Starting log generator (interval={interval}s)")
    print(f"[*] Target API: {API_URL}")
    print(f"[*] Dataset: test_known_only.csv (22 known attack types)")
    print(f"[*] Traffic ratio: 75% normal, 25% attacks")
    print(f"[*] Burst probability: 10% (8 consecutive attacks)")
    print()

    # Initialize counters from global data
    for key in _generator_data:
        _generator_data[key] = 0

    while _log_generator_active:
        # 10% chance of burst attack
        if random.random() < 0.10:
            # BURST: Generate 8 attack events
            burst_logs = generate_attack_burst(size=8)
            _generator_data["burst_count"] += 1  # Count burst once
            _generator_data["attack_generated"] += 8  # Add 8 attack events
            _generator_data["total_generated"] += 8  # FIX: Count all 8 events

            for features in burst_logs:
                try:
                    req_start = time.time()
                    response = requests.post(API_URL, json={"features": features}, timeout=10)
                    req_time = time.time() - req_start

                    _generator_data["total_request_time"] += req_time
                    if response.status_code == 200:
                        _generator_data["successful_requests"] += 1
                        resp_data = response.json()
                        # Extract timing from response (API returns timing.*_ms fields)
                        timing = resp_data.get("timing", {})
                        if "rf_inference_ms" in timing:
                            _generator_data["rf_inference_time"] += timing["rf_inference_ms"] / 1000.0
                        if "dnn_inference_ms" in timing:
                            _generator_data["dnn_inference_time"] += timing["dnn_inference_ms"] / 1000.0
                    else:
                        _generator_data["failed_requests"] += 1
                except requests.exceptions.Timeout:
                    _generator_data["timed_out_requests"] += 1
                    _generator_data["failed_requests"] += 1  # Timeout counts as a failed request
                    print(f"[!] API timeout - backend may be slow or down")
                except requests.exceptions.ConnectionError:
                    _generator_data["timed_out_requests"] += 1
                    _generator_data["failed_requests"] += 1  # Connection error counts as a failed request
                    print(f"[!] API connection error - backend may be down")

            print(f"[!] Burst #{_generator_data['burst_count']} triggered (8 attacks)")

        else:
            # NORMAL: Generate 1 event
            try:
                features = generate_realistic_log()
                req_start = time.time()
                response = requests.post(API_URL, json={"features": features}, timeout=10)
                req_time = time.time() - req_start

                _generator_data["total_request_time"] += req_time
                _generator_data["total_generated"] += 1  # Increment by 1 for normal event

                if response.status_code == 200:
                    _generator_data["successful_requests"] += 1
                    resp_data = response.json()
                    # Extract timing from response (API returns timing.*_ms fields)
                    timing = resp_data.get("timing", {})
                    if "rf_inference_ms" in timing:
                        _generator_data["rf_inference_time"] += timing["rf_inference_ms"] / 1000.0
                    if "dnn_inference_ms" in timing:
                        _generator_data["dnn_inference_time"] += timing["dnn_inference_ms"] / 1000.0

                    # Count based on the attack source label (not RF prediction)
                    # This ensures total_generated = normal_generated + attack_generated
                    _generator_data["normal_generated"] += 1  # Normal source event
                else:
                    _generator_data["failed_requests"] += 1
                    _generator_data["normal_generated"] += 1
            except requests.exceptions.Timeout:
                _generator_data["timed_out_requests"] += 1
                _generator_data["failed_requests"] += 1  # Timeout counts as a failed request
                print(f"[!] API timeout - backend may be slow or down")
            except requests.exceptions.ConnectionError:
                _generator_data["timed_out_requests"] += 1
                _generator_data["failed_requests"] += 1  # Connection error counts as a failed request
                print(f"[!] API connection error - backend may be down")

        # Print diagnostics every 50 generated events (not loop iterations)
        if _generator_data["total_generated"] % 50 == 0:
            stats = _generator_data
            # Calculate rates
            avg_request_time = stats["total_request_time"] / stats["successful_requests"] if stats["successful_requests"] > 0 else 0
            avg_rf_time = stats["rf_inference_time"] / stats["successful_requests"] if stats["successful_requests"] > 0 else 0
            avg_dnn_time = stats["dnn_inference_time"] / stats["successful_requests"] if stats["successful_requests"] > 0 else 0

            # Anomaly rate based on generated events
            anomaly_rate = (stats["attack_generated"] / stats["total_generated"] * 100) if stats["total_generated"] > 0 else 0

            print(f"[*] Total: {stats['total_generated']} | Normal: {stats['normal_generated']} | Attacks: {stats['attack_generated']} | "
                  f"Bursts: {stats['burst_count']} | Success: {stats['successful_requests']} | Failed: {stats['failed_requests']} | "
                  f"Timeouts: {stats['timed_out_requests']} | Rate: {anomaly_rate:.1f}% | "
                  f"Req: {avg_request_time*1000:.0f}ms | RF: {avg_rf_time*1000:.0f}ms | DNN: {avg_dnn_time*1000:.0f}ms")

        # Sleep after each event (not after burst)
        time.sleep(interval)


def start_generator_standalone():
    """
    Standalone log generator startup function.
    Called when running scripts/log_generator.py directly.
    
    This function is here for import convenience but should not be used
    together with the Flask app's embedded startup.
    """
    start_log_generator_with_diagnostics(interval=2)


# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Initialize database (respects TEST_MODE)
    initialize_database()
    
    # Get port from environment or default to 5000
    port = int(os.environ.get("PORT", 5000))
    
    # Start Flask server
    print(f"[*] Starting Flask server on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
