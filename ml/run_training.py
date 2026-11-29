"""
ml/run_training.py
------------------
Runner script for DNN training with absolute imports.

This script sets up the Python path and imports the training module
using relative imports within the ml package.
"""

import sys
import os

# Add the project root (parent of ml) to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

print(f"Project root: {PROJECT_ROOT}")
print(f"Python path includes PROJECT_ROOT: {PROJECT_ROOT in sys.path}")
print(f"ml directory exists: {os.path.exists(os.path.join(PROJECT_ROOT, 'ml'))}")

# Now run training
try:
    from ml.train_dnn import train_dnn
    print("Successfully imported train_dnn")
except Exception as e:
    print(f"Import error: {e}")
    raise

if __name__ == "__main__":
    results = train_dnn()
    print("\nTraining completed successfully!")
