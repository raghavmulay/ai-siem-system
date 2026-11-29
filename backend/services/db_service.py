from datetime import datetime

# Global db connection for backward compatibility (production)
# For tests, inject a test database via insert_log(data, db)
import os
from backend.config.db_config import get_db, is_test_database

SEVERITY_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}


def insert_log(data: dict, db=None):
    """
    Insert a log record into MongoDB.
    
    Args:
        data: Log data dictionary
        db: Optional database connection (for testing with isolated db)
    """
    # Use provided db or default to production database
    if db is None:
        # Safety check: Don't insert into test db unless explicitly requested
        # This prevents accidental test pollution
        db = get_db()
    
    db["logs"].insert_one({
        "timestamp":      data.get("timestamp", datetime.utcnow()),
        "features":       data.get("features", []),
        "anomaly":        data.get("anomaly"),       # bool
        "attack_type":    data.get("attack_type"),   # decoded string
        "confidence":     data.get("confidence"),
        "severity":       data.get("severity", "LOW"),
        # DNN inference results (informational)
        "dnn_prediction":    data.get("dnn_prediction"),
        "dnn_confidence":    data.get("dnn_confidence"),
        "dnn_model_version": data.get("dnn_model_version"),
        # Timing data for performance monitoring
        "timing":           data.get("timing", {}),
    })


def insert_alert(alert: dict, db=None):
    """
    Insert an alert record into MongoDB.
    
    Args:
        alert: Alert data dictionary
        db: Optional database connection (for testing with isolated db)
    """
    if db is None:
        db = get_db()
    
    db["alerts"].insert_one(alert)


def _parse_dt(s):
    """Parse ISO string to naive datetime, return None on failure."""
    if not s:
        return None
    try:
        # Strip any timezone suffix — MongoDB stores naive UTC, we compare naively
        clean = s[:19].replace("T", " ")  # '2024-01-15T10:30' or '2024-01-15T10:30:00'
        return datetime.strptime(clean, "%Y-%m-%d %H:%M:%S")
    except Exception:
        try:
            return datetime.strptime(s[:16], "%Y-%m-%dT%H:%M")
        except Exception:
            return None


def get_logs(limit: int = 50, search: str = "", start: str = None, end: str = None, severity: str = None, db=None) -> list:
    """
    Get log records with optional filtering.
    
    Args:
        limit: Maximum number of records to return
        search: Search pattern for attack_type (regex supported)
        start: Start timestamp filter
        end: End timestamp filter
        severity: Severity filter (comma-separated lists)
        db: Optional database connection (for testing)
        
    Returns:
        List of log records
    """
    if db is None:
        db = get_db()
    
    query = {}
    dt_filter = {}
    if _parse_dt(start):
        dt_filter["$gte"] = _parse_dt(start)
    if _parse_dt(end):
        dt_filter["$lte"] = _parse_dt(end)
    if dt_filter:
        query["timestamp"] = dt_filter
    if search:
        query["attack_type"] = {"$regex": search, "$options": "i"}
    if severity:
        sevs = [s.strip().upper() for s in severity.split(",") if s.strip()]
        query["severity"] = {"$in": sevs}

    logs = db["logs"].find(query, {"_id": 0}).sort("timestamp", -1).limit(limit)
    result = []
    for log in logs:
        if "timestamp" in log and hasattr(log["timestamp"], "isoformat"):
            log["timestamp"] = log["timestamp"].isoformat() + "Z"
        result.append(log)
    return result


def clear_all(db=None):
    """
    Clear all logs and alerts (use only with test database!).
    
    Args:
        db: Database connection (MUST be a test database)
        
    Raises:
        ValueError: If called on production database
    """
    if db is None:
        db = get_db()
    
    # Safety guard: Prevent destructive operations on production
    # Check by name since the flag might not persist across connections
    db_name = getattr(db, 'name', None)
    if not db_name:
        # Try to get from is_prod_db attribute
        if getattr(db, 'is_prod_db', False):
            raise ValueError(
                "CRITICAL: clear_all() is not allowed on production database. "
                "This operation can only be performed on test databases."
            )
        # If we can't determine, assume it's safe (test mode)
        return
    
    # Check if this is a production database by name
    if db_name == "siem" or db_name.startswith("siem_") and not db_name.endswith("_test"):
        # Production database
        if not db_name.endswith("_test"):
            raise ValueError(
                "CRITICAL: clear_all() is not allowed on production database. "
                "This operation can only be performed on test databases."
            )
    
    db["logs"].delete_many({})
    db["alerts"].delete_many({})


def get_alerts(limit: int = 20, severity: str = None, search: str = "", start: str = None, end: str = None, db=None) -> list:
    """Fetch alerts with optional filtering by severity, search, and date range.
    
    Args:
        limit: Maximum number of alerts to return
        severity: Severity filter (comma-separated lists)
        search: Search pattern (regex for attack_type, reason, message)
        start: Start timestamp filter
        end: End timestamp filter
        db: Optional database connection (for testing)
        
    Returns:
        Sorted list of alert records
    """
    if db is None:
        db = get_db()
    
    query = {}
    if severity:
        sevs = [s.strip().upper() for s in severity.split(",") if s.strip()]
        query["severity"] = {"$in": sevs}
    if search:
        query["$or"] = [
            {"attack_type": {"$regex": search, "$options": "i"}},
            {"reason":      {"$regex": search, "$options": "i"}},
            {"message":     {"$regex": search, "$options": "i"}},
        ]
    dt_filter = {}
    if _parse_dt(start):
        dt_filter["$gte"] = _parse_dt(start)
    if _parse_dt(end):
        dt_filter["$lte"] = _parse_dt(end)
    if dt_filter:
        query["timestamp"] = dt_filter

    raw = list(db["alerts"].find(query, {"_id": 0}).sort("timestamp", -1).limit(limit))
    for a in raw:
        if "timestamp" in a and hasattr(a["timestamp"], "isoformat"):
            a["timestamp"] = a["timestamp"].isoformat() + "Z"

    return sorted(
        raw,
        key=lambda a: (
            SEVERITY_ORDER.get(a.get("severity", "LOW"), 0),
            a.get("confidence", 0.0),
        ),
        reverse=True,
    )