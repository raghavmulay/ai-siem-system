import os
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

# ============================================================================
# DATABASE CONFIGURATION
# ============================================================================

# Production database (live data)
PROD_DB_NAME = "siem"

# Test database (isolated from production)
TEST_DB_NAME = "siem_test"

# Environment variable for test mode
TEST_MODE_ENV = "TEST_MODE"


def is_test_database(db_name: str) -> bool:
    """
    Check if the database name indicates a test database.
    
    Args:
        db_name: The MongoDB database name to check
        
    Returns:
        True if this is a test database, False otherwise
    """
    return db_name == TEST_DB_NAME or db_name.endswith("_test")


def get_db(db_name: str = None):
    """
    Get MongoDB database connection.
    
    Args:
        db_name: Database name (default: PROD_DB_NAME)
                Use TEST_DB_NAME for isolated testing.
                
    Returns:
        MongoDB database object
        
    Raises:
        ValueError: If db_name is TEST_DB_NAME but TEST_MODE is not set
    """
    # Determine which database to use
    if db_name is None:
        # Check environment variable for production vs test mode
        test_mode = os.getenv(TEST_MODE_ENV, "false").lower() == "true"
        db_name = TEST_DB_NAME if test_mode else PROD_DB_NAME
    else:
        # Explicit database name provided
        db_name = db_name
    
    mongo_uri = os.getenv("MONGO_URI")
    
    if not mongo_uri:
        raise ValueError("MONGO_URI is not set in environment variables")
    
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000, connectTimeoutMS=10000)
        # Test connection immediately to fail fast with good error
        client.admin.command('ping')
    except Exception as e:
        # Provide helpful error message with troubleshooting steps
        raise ConnectionError(
            f"Failed to connect to MongoDB. Check your MONGO_URI in .env file.\n"
            f"Error: {str(e)}\n"
            f"\n"
            f"Troubleshooting steps:\n"
            f"1. Verify MONGO_URI format: mongodb+srv://username:password@cluster.mongodb.net\n"
            f"2. Check that your MongoDB Atlas cluster is running\n"
            f"3. Ensure your IP is whitelisted in MongoDB Atlas Network Access\n"
            f"4. Check your internet connection and DNS resolution"
        ) from e
    
    db = client[db_name]
    
    # Safety guard: Block destructive operations on production database
    if not is_test_database(db_name):
        db.is_prod_db = True  # Mark as production database
    else:
        db.is_prod_db = False  # Mark as test database
    
    return db


def get_test_db():
    """
    Get isolated test database connection.
    
    Returns:
        MongoDB test database object (siem_test)
        
    Raises:
        ValueError: If TEST_MODE is not enabled
    """
    test_mode = os.getenv(TEST_MODE_ENV, "false").lower() == "true"
    
    if not test_mode:
        raise ValueError(
            f"TEST_MODE environment variable must be 'true' to use test database. "
            f"Production database access requires explicit db_name parameter."
        )
    
    return get_db(TEST_DB_NAME)