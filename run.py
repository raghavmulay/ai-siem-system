#!/usr/bin/env python3
"""
AI-SIEM One-Command Startup Orchestrator

Starts the complete AI-SIEM demo with a single command:
    python run.py

Services started:
1. Flask backend (RF, Isolation Forest, DNN)
2. Log generator (after Flask ready)
3. React/Vite frontend
"""

import os
import sys
import subprocess
import threading
import time

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(PROJECT_DIR, "frontend")
VENV_PYTHON = os.path.join(PROJECT_DIR, "venv_final", "Scripts", "python.exe")

# ============================================================================
# DATABASE ISOLATION CHECK
# ============================================================================

print("[*] Verifying database isolation...")
os.environ["TEST_MODE"] = "true"

sys.path.insert(0, PROJECT_DIR)
from backend.config.db_config import get_db, TEST_DB_NAME

db = get_db()
if db.name != TEST_DB_NAME:
    print(f"[CRITICAL] Database isolation failed: {db.name} != {TEST_DB_NAME}")
    sys.exit(1)
print(f"    [OK] Connected to test database: {db.name}")
print()

# ============================================================================
# FLASK BACKEND STARTER
# ============================================================================

flask_process = None

def start_flask():
    global flask_process
    
    print("[*] Starting Flask backend...")
    
    env = os.environ.copy()
    env["TEST_MODE"] = "true"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = PROJECT_DIR
    
    cmd = [VENV_PYTHON, "backend/app.py"]
    
    flask_process = subprocess.Popen(
        cmd,
        cwd=PROJECT_DIR,
        env=env,
        stdout=None,
        stderr=subprocess.STDOUT,
        text=True
    )
    print("    [OK] Flask started")

def wait_for_flask_health(url="http://127.0.0.1:5000", timeout=30):
    import requests
    start = time.time()
    while time.time() - start < timeout:
        try:
            response = requests.get(f"{url}/", timeout=1)
            if response.status_code == 200:
                return True
        except:
            pass
        time.sleep(0.5)
    return False

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    try:
        # Start Flask
        start_flask()
        
        # Wait for Flask to be ready
        print("[*] Waiting for Flask health endpoint...")
        if wait_for_flask_health(timeout=30):
            print("[OK] Flask is ready")
        else:
            print("[ERROR] Flask health endpoint not responding")
            flask_process.terminate()
            sys.exit(1)
        
        # Start log generator (as separate process)
        print("[*] Starting log generator...")
        env = os.environ.copy()
        env["TEST_MODE"] = "true"
        env["PYTHONPATH"] = PROJECT_DIR
        generator_process = subprocess.Popen(
            [VENV_PYTHON, "scripts/log_generator.py"],
            cwd=PROJECT_DIR,
            env=env,
            stdout=None,
            stderr=subprocess.STDOUT,
            text=True
        )
        print("[OK] Log generator started")
        
        # Start frontend
        print("[*] Starting React/Vite frontend...")
        import shutil
        npm_cmd = shutil.which("npm") or shutil.which("npm.cmd")
        if not npm_cmd:
            print("[ERROR] npm not found - cannot start frontend")
            flask_process.terminate()
            generator_process.terminate()
            flask_process.wait()
            generator_process.wait()
            sys.exit(1)
        
        frontend_process = subprocess.Popen(
            [npm_cmd, "run", "dev"],
            cwd=FRONTEND_DIR,
            stdout=None,
            stderr=subprocess.STDOUT,
            text=True
        )
        print("[OK] Frontend started")
        
        print()
        print("=" * 50)
        print("AI-SIEM Demo is Running!")
        print("=" * 50)
        print()
        print("Dashboard: http://127.0.0.1:5173")
        print("API: http://127.0.0.1:5000")
        print("Generator: Auto-started (logs every 1 second)")
        print()
        print("Press Ctrl+C to stop all services")
        print()
        
        # Wait for all processes
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n[!] Stopping all services...")
        try:
            generator_process.terminate()
            frontend_process.terminate()
            flask_process.terminate()
        except:
            pass
        try:
            generator_process.wait()
            frontend_process.wait()
            flask_process.wait()
        except:
            pass
        print("[OK] All services stopped")
