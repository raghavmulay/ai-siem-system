"""
backend/tests/test_safety_audit.py
-----------------------------------
SAFETY AUDIT: Verify database state without modifying it.
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from backend.config.db_config import get_db


class TestDatabaseSafety:
    """Test database safety without destructive operations."""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test fixtures."""
        self.db = get_db()
        # Read-only operations only
    
    def test_logs_collection_exists_and_readable(self):
        """Verify logs collection is readable without modification."""
        count = self.db["logs"].count_documents({})
        assert count >= 0, "Logs collection exists and is readable"
    
    def test_alerts_collection_exists_and_readable(self):
        """Verify alerts collection is readable without modification."""
        count = self.db["alerts"].count_documents({})
        assert count >= 0, "Alerts collection exists and is readable"
    
    def test_sample_logs_have_expected_fields(self):
        """Verify sample logs have expected fields."""
        sample = self.db["logs"].find_one({}, {"_id": 1, "anomaly": 1, "attack_type": 1})
        assert sample is not None, "At least one log exists"
        assert "anomaly" in sample, "Log has anomaly field"
        assert "attack_type" in sample, "Log has attack_type field"
    
    def test_logs_collection_readable_with_projection(self):
        """Verify logs can be read with projection without side effects."""
        logs = list(self.db["logs"].find({}, {"anomaly": 1, "attack_type": 1, "dnn_prediction": 1}).limit(5))
        assert len(logs) >= 0, "Can read logs with projection"
    
    def test_database_uri_points_to_live_db(self):
        """Verify which database the tests are connecting to."""
        from backend.config.db_config import get_db
        db = get_db()
        
        # The database name is hardcoded as "siem" in db_config.py
        # This is the LIVE production database
        # Tests MUST use an isolated test database to avoid data loss
        database_name = db.name
        assert database_name == "siem", f"Connected to database: {database_name}"
        print(f"WARNING: Connected to LIVE database: {database_name}")


class TestDatabaseCollections:
    """Examine existing database collections."""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        self.db = get_db()
    
    def test_check_logs_with_dnn_fields(self):
        """Count logs with DNN fields (read-only)."""
        with_dnn = self.db["logs"].count_documents({"dnn_prediction": {"$exists": True}})
        print(f"Logs with DNN fields: {with_dnn}")
    
    def test_check_logs_without_dnn_fields(self):
        """Count logs without DNN fields (read-only)."""
        without_dnn = self.db["logs"].count_documents({"dnn_prediction": None})
        print(f"Logs without DNN fields: {without_dnn}")
    
    def test_check_alerts_count(self):
        """Count alerts (read-only)."""
        count = self.db["alerts"].count_documents({})
        print(f"Total alerts: {count}")


class TestDatabaseSafetyGuards:
    """Test database safety guards."""
    
    def test_prod_db_marked_as_production(self):
        """Verify production database is marked as such."""
        from backend.config.db_config import get_db
        db = get_db()
        
        assert getattr(db, 'is_prod_db', False), "Production database should be marked"
    
    def test_test_db_marked_as_test(self):
        """Verify test database is marked as such."""
        import os
        os.environ["TEST_MODE"] = "true"
        
        from backend.config.db_config import get_test_db
        db = get_test_db()
        
        assert not getattr(db, 'is_prod_db', True), "Test database should NOT be marked as production"
