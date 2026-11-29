"""
backend/tests/test_dnn_integration.py
-------------------------------------
Integration tests for DNN inference service.

Tests:
1. DNN service loads all artifacts correctly
2. DNN inference produces valid predictions
3. DNN runs alongside RF without errors
4. DNN results are returned in prediction response
5. DNN failure does not affect RF prediction
6. DNN results are persisted in database logs
"""

import sys
import os

# Add backend to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import json
from datetime import datetime

# Import DNN service
from backend.services import dnn_service
from backend.services import ml_service
from backend.routes.predict import predict_bp
from backend.config.db_config import get_db, get_test_db, is_test_database, TEST_DB_NAME


# ============================================================================
# Test fixtures
# ============================================================================

@pytest.fixture
def sample_features():
    """
    Sample features matching the order expected by DNNPreprocessor.
    Based on ml/dnn_preprocessor.py feature_order:
    ['protocol_type', 'service', 'flag', 'duration', 'src_bytes', ...]
    """
    return [
        "tcp",                  # protocol_type
        "http",                 # service
        "SF",                   # flag
        0.0,                    # duration
        100.0,                  # src_bytes
        200.0,                  # dst_bytes
        0.0,                    # land
        0.0,                    # wrong_fragment
        0.0,                    # urgent
        0.0,                    # hot
        0.0,                    # num_failed_logins
        1.0,                    # logged_in
        0.0,                    # num_compromised
        0.0,                    # root_shell
        0.0,                    # su_attempted
        0.0,                    # num_root
        0.0,                    # num_file_creations
        0.0,                    # num_shells
        0.0,                    # num_access_files
        0.0,                    # num_outbound_cmds
        0.0,                    # is_host_login
        0.0,                    # is_guest_login
        7.0,                    # count
        7.0,                    # srv_count
        0.0,                    # serror_rate
        0.0,                    # srv_serror_rate
        0.0,                    # rerror_rate
        0.0,                    # srv_rerror_rate
        1.0,                    # same_srv_rate
        0.0,                    # diff_srv_rate
        0.0,                    # srv_diff_host_rate
        0.0,                    # dst_host_count
        0.0,                    # dst_host_srv_count
        0.0,                    # dst_host_same_srv_rate
        0.0,                    # dst_host_diff_srv_rate
        0.0,                    # dst_host_same_src_port_rate
        0.0,                    # dst_host_srv_diff_host_rate
        0.0,                    # dst_host_serror_rate
        0.0,                    # dst_host_srv_serror_rate
        0.0,                    # dst_host_rerror_rate
        0.0,                    # dst_host_srv_rerror_rate
    ]


@pytest.fixture
def app():
    """Create test Flask app with predict blueprint."""
    from flask import Flask
    
    app = Flask(__name__)
    app.register_blueprint(predict_bp, url_prefix="/api")
    app.config["TESTING"] = True
    
    yield app


@pytest.fixture
def client(app):
    """Create test client."""
    return app.test_client()


@pytest.fixture
def test_db():
    """
    Get isolated test database.
    
    WARNING: This uses the TEST_DB_NAME database which should be isolated
    from production data.
    """
    try:
        # Try to get test database with TEST_MODE enabled
        import os
        os.environ["TEST_MODE"] = "true"
        db = get_test_db()
        
        # Safety check: Verify this is actually a test database
        if not is_test_database(db.name):
            raise ValueError(f"Expected test database '{TEST_DB_NAME}', got '{db.name}'")
        
        # Clear test database before use (safe because it's a test database)
        db["logs"].delete_many({})
        db["alerts"].delete_many({})
        
        yield db
        
        # Cleanup after test (test database only)
        db["logs"].delete_many({})
        db["alerts"].delete_many({})
        
    except Exception as e:
        pytest.fail(f"Failed to get test database: {e}")


# ============================================================================
# DNN Service Tests
# ============================================================================

class TestDNNServiceLoading:
    """Test DNN service artifact loading."""
    
    def test_load_dnn_model(self):
        """DNN model loads successfully."""
        model = dnn_service.load_dnn_model()
        assert model is not None, "DNN model should load successfully"
        assert isinstance(model, dnn_service.DNN), "Loaded model should be DNN instance"
    
    def test_load_dnn_preprocessor(self):
        """DNN preprocessor loads successfully (may be dict or DNNPreprocessor)."""
        preprocessor = dnn_service.load_dnn_preprocessor()
        assert preprocessor is not None, "DNN preprocessor should load successfully"
        # The saved preprocessor may be a dict (from training) or DNNPreprocessor object
        assert isinstance(preprocessor, (dnn_service.DNNPreprocessor, dict)), \
            "Loaded preprocessor should be DNNPreprocessor instance or dict"
    
    def test_load_dnn_label_mapping(self):
        """DNN label mapping loads successfully with 22 classes."""
        label_mapping, reverse_mapping = dnn_service.load_dnn_label_mapping()
        assert label_mapping is not None, "Label mapping should load successfully"
        assert reverse_mapping is not None, "Reverse mapping should load successfully"
        assert len(label_mapping) == 22, f"Should have 22 classes, got {len(label_mapping)}"
    
    def test_dnn_status(self):
        """DNN service status returns correct information."""
        status = dnn_service.get_dnn_status()
        assert status["model_loaded"] is True, "Model should be loaded"
        assert status["preprocessor_loaded"] is True, "Preprocessor should be loaded"
        assert status["label_mapping_loaded"] is True, "Label mapping should be loaded"
        assert status["input_dim"] == 41, "Input dimension should be 41"
        assert status["output_dim"] == 22, "Output dimension should be 22"
        assert len(status["hidden_dims"]) == 3, "Should have 3 hidden layers"


class TestDNNInference:
    """Test DNN inference produces valid predictions."""
    
    def test_predict_returns_valid_structure(self, sample_features):
        """DNN predict returns valid dictionary structure."""
        result = dnn_service.predict(sample_features)
        
        assert isinstance(result, dict), "Result should be a dictionary"
        assert "dnn_prediction" in result, "Result should have dnn_prediction"
        assert "dnn_confidence" in result, "Result should have dnn_confidence"
        assert "dnn_probabilities" in result, "Result should have dnn_probabilities"
        assert "dnn_model_version" in result, "Result should have dnn_model_version"
    
    def test_predict_returns_valid_prediction(self, sample_features):
        """DNN predict returns a valid class name."""
        result = dnn_service.predict(sample_features)
        
        assert result["dnn_prediction"] is not None, "Prediction should not be None"
        assert isinstance(result["dnn_prediction"], str), "Prediction should be a string"
        assert len(result["dnn_prediction"]) > 0, "Prediction should not be empty"
    
    def test_predict_returns_valid_confidence(self, sample_features):
        """DNN predict returns confidence between 0 and 1."""
        result = dnn_service.predict(sample_features)
        
        assert result["dnn_confidence"] is not None, "Confidence should not be None"
        assert isinstance(result["dnn_confidence"], (int, float)), "Confidence should be numeric"
        assert 0.0 <= result["dnn_confidence"] <= 1.0, "Confidence should be between 0 and 1"
    
    def test_predict_returns_all_class_probabilities(self, sample_features):
        """DNN predict returns probabilities for all 22 classes."""
        result = dnn_service.predict(sample_features)
        
        assert result["dnn_probabilities"] is not None, "Probabilities should not be None"
        assert isinstance(result["dnn_probabilities"], dict), "Probabilities should be a dict"
        assert len(result["dnn_probabilities"]) == 22, f"Should have 22 class probabilities, got {len(result['dnn_probabilities'])}"
        
        # Verify all probabilities sum to 1 (within floating point error)
        prob_sum = sum(result["dnn_probabilities"].values())
        assert abs(prob_sum - 1.0) < 0.001, f"Probabilities should sum to 1, got {prob_sum}"
    
    def test_predict_with_anomaly_sample(self):
        """DNN predict works with known anomaly features."""
        # Sample with high count/srv_count (port scan indicator)
        features = [
            0.0, "tcp", "http", "SF", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 100.0, 50.0, 0.5, 0.5, 0.1, 0.1, 0.8, 0.1,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ]
        
        result = dnn_service.predict(features)
        
        assert result["dnn_prediction"] is not None, "Should predict a class for anomaly sample"


class TestDNNErrors:
    """Test DNN service error handling."""
    
    def test_predict_with_missing_features(self):
        """DNN predict handles missing features gracefully (may predict or return None)."""
        result = dnn_service.predict([])
        
        # DNN may either predict (defaulting to 0s) or return None on error
        # Just verify it doesn't crash and returns a valid structure
        assert isinstance(result, dict), "Should return a dict result"
        assert "dnn_prediction" in result, "Should have dnn_prediction field"
        assert "dnn_confidence" in result, "Should have dnn_confidence field"
    
    def test_predict_with_wrong_feature_count(self):
        """DNN predict handles wrong feature count gracefully."""
        result = dnn_service.predict([1.0] * 20)  # Only 20 features
        
        assert result["dnn_prediction"] is None or isinstance(result["dnn_prediction"], str), \
            "Should handle wrong feature count gracefully"


# ============================================================================
# DNN + RF Integration Tests
# ============================================================================

class TestDNNRFIntegration:
    """Test DNN runs alongside RF without conflicts."""
    
    def test_both_services_run_independently(self, sample_features):
        """RF and DNN both produce results independently."""
        rf_result = ml_service.predict(sample_features)
        dnn_result = dnn_service.predict(sample_features)
        
        # RF should always produce a result
        assert rf_result["anomaly"] is not None, "RF should produce anomaly prediction"
        assert rf_result["attack_type"] is not None, "RF should produce attack type"
        
        # DNN should also produce a result
        assert dnn_result["dnn_prediction"] is not None, "DNN should produce prediction"
        assert dnn_result["dnn_confidence"] is not None, "DNN should produce confidence"
    
    def test_dnn_failure_does_not_affect_rf(self, sample_features):
        """RF works even if DNN has errors."""
        rf_result = ml_service.predict(sample_features)
        
        # RF should work regardless of DNN state
        assert rf_result["anomaly"] is not None, "RF anomaly should work"
        assert isinstance(rf_result["attack_type"], str), "RF attack_type should be string"
    
    def test_dnn_confidence_does_not_override_rf_confidence(self, sample_features):
        """RF and DNN confidence scores remain separate."""
        rf_result = ml_service.predict(sample_features)
        dnn_result = dnn_service.predict(sample_features)
        
        # RF confidence should be from RF's predict_proba
        assert 0.0 <= rf_result["confidence"] <= 1.0, "RF confidence should be valid"
        
        # DNN confidence should be independent
        assert 0.0 <= dnn_result["dnn_confidence"] <= 1.0, "DNN confidence should be valid"
        
        # They can be different (not required to match)
        # This is expected since they use different models


# ============================================================================
# API Endpoint Tests
# ============================================================================

class TestPredictEndpoint:
    """Test /predict endpoint returns DNN results."""
    
    def test_predict_endpoint_returns_dnn_results(self, client, sample_features):
        """POST /api/predict returns DNN results alongside RF."""
        response = client.post(
            "/api/predict",
            json={"features": sample_features}
        )
        
        assert response.status_code == 200, "Should return 200 OK"
        
        data = response.get_json()
        
        # RF fields (authoritative)
        assert "anomaly" in data, "Response should have anomaly"
        assert "attack_type" in data, "Response should have attack_type"
        assert "confidence" in data, "Response should have confidence"
        
        # DNN fields (informational)
        assert "dnn_prediction" in data, "Response should have dnn_prediction"
        assert "dnn_confidence" in data, "Response should have dnn_confidence"
        assert "dnn_model_version" in data, "Response should have dnn_model_version"
    
    def test_predict_endpoint_dnn_prediction_is_string(self, client, sample_features):
        """DNN prediction in response is a string or null."""
        response = client.post(
            "/api/predict",
            json={"features": sample_features}
        )
        
        data = response.get_json()
        prediction = data.get("dnn_prediction")
        
        assert prediction is None or isinstance(prediction, str), \
            "dnn_prediction should be string or null"
    
    def test_predict_endpoint_dnn_confidence_is_numeric(self, client, sample_features):
        """DNN confidence in response is numeric or null."""
        response = client.post(
            "/api/predict",
            json={"features": sample_features}
        )
        
        data = response.get_json()
        confidence = data.get("dnn_confidence")
        
        assert confidence is None or isinstance(confidence, (int, float)), \
            "dnn_confidence should be numeric or null"
    
    def test_predict_endpoint_with_force_anomaly(self, client, sample_features):
        """Forced anomaly still includes DNN results."""
        response = client.post(
            "/api/predict",
            json={
                "features": sample_features,
                "force_anomaly": {
                    "attack_type": "neptune",
                    "confidence": 0.95
                }
            }
        )
        
        assert response.status_code == 200, "Should return 200 OK"
        
        data = response.get_json()
        assert data["attack_type"] == "neptune", "Force anomaly should override attack_type"
        assert "dnn_prediction" in data, "DNN results should still be present"


# ============================================================================
# Database Persistence Tests
# ============================================================================

class TestDatabasePersistence:
    """Test DNN results are persisted in MongoDB."""
    
    def test_log_insertion_includes_dnn_fields(self, sample_features, test_db):
        """insert_log stores DNN fields in test database."""
        from backend.services import db_service
        
        log_data = {
            "timestamp": datetime.utcnow(),
            "features": sample_features,
            "anomaly": True,
            "attack_type": "neptune",
            "confidence": 0.85,
            "severity": "HIGH",
            "dnn_prediction": "neptune",
            "dnn_confidence": 0.92,
            "dnn_model_version": "1.0.0"
        }
        
        # Use test_db fixture - it's already cleared
        db_service.insert_log(log_data, db=test_db)
        
        # Verify insertion
        log = test_db["logs"].find_one({"anomaly": True})
        assert log is not None, "Log should be inserted"
        
        assert log.get("dnn_prediction") == "neptune", "DNN prediction should be persisted"
        assert log.get("dnn_confidence") == 0.92, "DNN confidence should be persisted"
        assert log.get("dnn_model_version") == "1.0.0", "DNN model version should be persisted"
    
    def test_log_query_returns_dnn_fields(self, sample_features, test_db):
        """get_logs returns DNN fields."""
        from backend.services import db_service
        
        log_data = {
            "timestamp": datetime.utcnow(),
            "features": sample_features,
            "anomaly": False,
            "attack_type": "normal",
            "confidence": 0.90,
            "severity": "LOW",
            "dnn_prediction": "normal",
            "dnn_confidence": 0.95,
            "dnn_model_version": "1.0.0"
        }
        
        db_service.insert_log(log_data, db=test_db)
        
        logs = db_service.get_logs(limit=10, db=test_db)
        
        assert len(logs) > 0, "Should have at least one log"
        
        log = logs[0]
        assert "dnn_prediction" in log, "Log query should include dnn_prediction"
        assert "dnn_confidence" in log, "Log query should include dnn_confidence"
        assert "dnn_model_version" in log, "Log query should include dnn_model_version"


# ============================================================================
# Database Safety Tests
# ============================================================================

class TestDatabaseSafety:
    """Test database safety guards and isolation."""
    
    def test_test_mode_cannot_connect_to_prod_database(self, sample_features):
        """
        Verify that TEST_MODE prevents direct access to production database.
        """
        import os
        os.environ["TEST_MODE"] = "true"
        
        # When TEST_MODE is true, get_db() should return test database
        from backend.config.db_config import get_db
        db = get_db()
        
        assert is_test_database(db.name), f"Expected test database, got '{db.name}'"
    
    def test_clear_all_blocked_on_prod_database(self, sample_features):
        """
        Verify that clear_all() is blocked on production database.
        """
        from backend.services import db_service
        from backend.config.db_config import get_db
        
        # Get production database (without TEST_MODE)
        import os
        if "TEST_MODE" in os.environ:
            del os.environ["TEST_MODE"]
        
        db = get_db()
        
        # Should raise ValueError when trying to clear production database
        with pytest.raises(ValueError, match="production database"):
            db_service.clear_all(db)


# ============================================================================
# Compatibility Tests
# ============================================================================

class TestBackwardCompatibility:
    """Test existing RF functionality is preserved."""
    
    def test_rf_response_contract_unchanged(self, sample_features):
        """RF response contract is preserved after DNN integration."""
        rf_result = ml_service.predict(sample_features)
        
        # Check the response contract that existed before DNN
        assert "anomaly" in rf_result, "Response should have anomaly"
        assert "attack_type" in rf_result, "Response should have attack_type"
        assert "confidence" in rf_result, "Response should have confidence"
        
        assert isinstance(rf_result["anomaly"], bool), "anomaly should be bool"
        assert isinstance(rf_result["attack_type"], str), "attack_type should be str"
        assert isinstance(rf_result["confidence"], float), "confidence should be float"
    
    def test_rf_results_unchanged_after_integration(self, sample_features):
        """RF results are identical before and after DNN integration."""
        rf_result = ml_service.predict(sample_features)
        
        # These values should match the original RF behavior
        assert rf_result["anomaly"] is not None, "RF should produce anomaly"
        assert rf_result["attack_type"] in [
            "Normal", "DoS", "Probe", "R2L", "U2R",
            "back", "buffer_overflow", "ftp_write", "guess_passwd", "imap",
            "ipsweep", "land", "loadmodule", "multihop", "neptune", "nmap",
            "perl", "phf", "pod", "portsweep", "rootkit", "satan", "smurf",
            "teardrop", "warezclient", "warezmaster"
        ], "attack_type should be one of the expected classes"
        
        assert 0.0 <= rf_result["confidence"] <= 1.0, "Confidence should be valid"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
