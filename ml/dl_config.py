"""
ml/dl_config.py
---------------
Deep Learning configuration constants for KDD Cup 1999 dataset.

This module defines:
- Input/output dimensions
- Training hyperparameters
- Paths for artifacts and reports
- Random seed for reproducibility

NOTE: The DNN uses the SAME 22 classes as the existing Random Forest model.
The 'spy' class (only 2 samples in train) is EXCLUDED to match RF's label_encoder.pkl.
"""

import os
from pathlib import Path

# ============================================================================
# BASE PATHS
# ============================================================================
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.abspath(os.path.join(BASE_DIR, "../backend/models"))
REPORT_DIR = os.path.abspath(os.path.join(BASE_DIR, "reports"))
DL_REPORT_DIR = os.path.join(REPORT_DIR, "dl_reports")

# Create directories if they don't exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(DL_REPORT_DIR, exist_ok=True)

# ============================================================================
# RANDOM SEED (for reproducibility)
# ============================================================================
RANDOM_SEED = 42

# ============================================================================
# INPUT/OUTPUT DIMENSIONS
# ============================================================================
INPUT_DIM = 41  # KDD Cup 1999 features

# Output dimension: 22 (verified: matches label_encoder.pkl)
# 'spy' class is EXCLUDED (only 2 samples, absent from test.csv)
# The DNN uses the SAME 22 classes as the existing Random Forest
OUTPUT_DIM = 22

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================
BATCH_SIZE   = 256
MAX_EPOCHS   = 50
LEARNING_RATE = 0.001

# Early stopping
EARLY_STOP_PATIENCE = 5  # Wait 5 epochs for improvement
EARLY_STOP_MIN_DELTA  = 0.0001  # Minimum improvement threshold

# ============================================================================
# DROPOUT RATES (per layer)
# ============================================================================
DROPOUT_RATES = {
    "hidden_1": 0.3,  # After first hidden layer (128 neurons)
    "hidden_2": 0.2,  # After second hidden layer (64 neurons)
    "hidden_3": 0.0,  # No dropout after third hidden layer (32 neurons)
}

# ============================================================================
# ARTIFACT FILENAMES
# ============================================================================
DNN_MODEL_PATH      = os.path.join(MODEL_DIR, "dnn_model.pth")
DNN_METADATA_PATH   = os.path.join(MODEL_DIR, "dnn_metadata.json")
DNN_LABEL_MAPPING   = os.path.join(MODEL_DIR, "dnn_label_mapping.json")
DNN_TRAINING_HISTORY = os.path.join(MODEL_DIR, "dnn_training_history.json")

# ============================================================================
# EVALUATION SPLIT RATIOS
# ============================================================================
# Use 80/10/10 split from training data for leakage-aware evaluation
TRAIN_SPLIT_RATIO = 0.80
VAL_SPLIT_RATIO   = 0.10
TEST_SPLIT_RATIO  = 0.10

# ============================================================================
# CLASS IMBALANCE STRATEGY
# ============================================================================
# Options: "none", "weighted_loss", "focal_loss"
CLASS_IMBALANCE_STRATEGY = "weighted_loss"

# ============================================================================
# SCALER STATISTICS (from sklearn StandardScaler fitted on KDD train)
# ============================================================================
# These will be loaded from backend/models/scaler.pkl during inference
# and used to create DNN-compatible preprocessing
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# ============================================================================
# PREPROCESSING PARAMETERS
# ============================================================================
# Categorical columns order must match training
CAT_COLS = ["protocol_type", "service", "flag"]
NUM_COLS = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]

# ============================================================================
# EXCLUDED CLASS
# ============================================================================
# 'spy' class is excluded because:
# - Only 2 samples in training data
# - Absent from test.csv
# - Does not exist in existing RF model's label_encoder.pkl
EXCLUDED_CLASSES = ["spy"]

# ============================================================================
# 22-CLASS MAPPING (matching label_encoder.pkl)
# ============================================================================
# These are the 22 classes in the existing RF model's label_encoder.pkl
# 'spy' is explicitly excluded to match RF
DNN_CLASS_NAMES = [
    "back",
    "buffer_overflow",
    "ftp_write",
    "guess_passwd",
    "imap",
    "ipsweep",
    "land",
    "loadmodule",
    "multihop",
    "neptune",
    "nmap",
    "normal",
    "perl",
    "phf",
    "pod",
    "portsweep",
    "rootkit",
    "satan",
    "smurf",
    "teardrop",
    "warezclient",
    "warezmaster",
]
