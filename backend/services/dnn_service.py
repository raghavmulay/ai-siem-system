"""
backend/services/dnn_service.py
-------------------------------
DNN inference service for the AI-SIEM system.

Loads DNN artifacts (model, preprocessor, label mapping) and provides
a single predict() function that returns DNN classification results
independently of the existing Random Forest service.

Key design decisions:
- Uses DNN's own DNNPreprocessor (not RF's OrdinalEncoder+StandardScaler)
- Does not modify RF service or response contract
- DNN failure does not affect RF prediction (both run independently)
- Returns DNN results alongside RF for informational purposes only
"""

import os
import json
import torch
import joblib
import numpy as np
import pandas as pd

from ml.dnn_preprocessor import DNNPreprocessor

# ============================================================================
# Load DNN artifacts at startup
# ============================================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models"))

# Paths
DNN_MODEL_PATH = os.path.join(BASE_DIR, "dnn_model.pth")
DNN_PREPROCESSOR_PATH = os.path.join(BASE_DIR, "dnn_preprocessor.pkl")
DNN_LABEL_MAPPING_PATH = os.path.join(BASE_DIR, "dnn_label_mapping.json")

# Global state
_dnn_model = None
_dnn_preprocessor = None
_dnn_label_mapping = None
_dnn_label_reverse_mapping = None

# DNN architecture constants (must match ml/models/dnn_model.py)
INPUT_DIM = 41
OUTPUT_DIM = 22


class DNN(torch.nn.Module):
    """
    Deep Neural Network for KDD Cup 1999 classification.
    
    Architecture matches ml/models/dnn_model.py:
        Input(41) → H1(128) → H2(64) → H3(32) → Output(22)
        
    Where each hidden layer has:
        - Linear transformation
        - ReLU activation
        - Batch normalization
        - Dropout (except last hidden layer)
    """
    def __init__(self):
        super(DNN, self).__init__()
        
        # Input to hidden layer 1
        self.fc1 = torch.nn.Linear(INPUT_DIM, 128)
        self.bn1 = torch.nn.BatchNorm1d(128)
        self.dropout1 = torch.nn.Dropout(0.3)
        
        # Hidden layer 2
        self.fc2 = torch.nn.Linear(128, 64)
        self.bn2 = torch.nn.BatchNorm1d(64)
        self.dropout2 = torch.nn.Dropout(0.2)
        
        # Hidden layer 3
        self.fc3 = torch.nn.Linear(64, 32)
        self.bn3 = torch.nn.BatchNorm1d(32)
        # No dropout after fc3
        
        # Output layer (logits, no softmax)
        self.fc_out = torch.nn.Linear(32, OUTPUT_DIM)
        
        # ReLU activation
        self.relu = torch.nn.ReLU()
    
    def forward(self, x):
        # Layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        # Layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        # Layer 3
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        # No dropout here
        
        # Output layer
        x = self.fc_out(x)
        
        return x


def load_dnn_model():
    """Load the DNN model from checkpoint."""
    global _dnn_model
    
    if _dnn_model is not None:
        return _dnn_model
    
    try:
        _dnn_model = DNN()  # Uses no-arg constructor matching ml/models/dnn_model.py
        _dnn_model.load_state_dict(torch.load(DNN_MODEL_PATH, map_location='cpu', weights_only=True))
        _dnn_model.eval()
        print("dnn_service: DNN model loaded successfully.")
        return _dnn_model
    except Exception as e:
        print(f"dnn_service: Failed to load DNN model: {e}")
        return None


def load_dnn_preprocessor():
    """Load the DNN preprocessor from pickle file."""
    global _dnn_preprocessor
    
    if _dnn_preprocessor is not None:
        return _dnn_preprocessor
    
    try:
        _dnn_preprocessor = joblib.load(DNN_PREPROCESSOR_PATH)
        print("dnn_service: DNN preprocessor loaded successfully.")
        return _dnn_preprocessor
    except Exception as e:
        print(f"dnn_service: Failed to load DNN preprocessor: {e}")
        return None


def load_dnn_label_mapping():
    """Load the DNN label mapping (class name to index)."""
    global _dnn_label_mapping, _dnn_label_reverse_mapping
    
    if _dnn_label_mapping is not None:
        return _dnn_label_mapping, _dnn_label_reverse_mapping
    
    try:
        with open(DNN_LABEL_MAPPING_PATH, 'r') as f:
            mapping = json.load(f)
        
        # Use class_to_idx as the label mapping (class name -> index)
        _dnn_label_mapping = mapping.get("class_to_idx", {})
        
        # Create reverse mapping (index -> class name)
        _dnn_label_reverse_mapping = mapping.get("idx_to_class", {})
        # Convert string keys to int
        _dnn_label_reverse_mapping = {int(k): v for k, v in _dnn_label_reverse_mapping.items()}
        
        print(f"dnn_service: DNN label mapping loaded ({len(_dnn_label_mapping)} classes).")
        return _dnn_label_mapping, _dnn_label_reverse_mapping
    except Exception as e:
        print(f"dnn_service: Failed to load DNN label mapping: {e}")
        return None, None


# DNN feature order for reference (categorical first, then numeric)
DNN_FEATURE_ORDER = [
    "protocol_type", "service", "flag",  # Categorical (3)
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

# CSV feature order (from test.csv, duration first)
CSV_FEATURE_ORDER = [
    "duration", "protocol_type", "service", "flag",  # duration first
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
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


def _reorder_features_for_dnn(features: list) -> list:
    """
    Reorder features from CSV order to DNN order.
    
    CSV order (first 4): duration, protocol_type, service, flag
    DNN order (first 4): protocol_type, service, flag, duration
    
    Args:
        features: List of 41 feature values in CSV order
        
    Returns:
        List of 41 feature values in DNN order
    """
    if len(features) != 41:
        print(f"dnn_service: Expected 41 features, got {len(features)}")
        return features
    
    # Create dict from CSV order
    csv_dict = dict(zip(CSV_FEATURE_ORDER, features))
    
    # Reorder to DNN order
    reordered = [csv_dict[col] for col in DNN_FEATURE_ORDER]
    
    return reordered


def preprocess_dnn_input(features: list) -> np.ndarray:
    """
    Transform raw features using DNN's preprocessor.
    
    The DNN uses DNNPreprocessor with OrdinalEncoder + StandardScaler.
    The preprocessor expects features in a specific order.
    
    Args:
        features: List of 41 raw feature values
        
    Returns:
        numpy array shaped (1, 41) for DNN inference
    """
    preprocessor = load_dnn_preprocessor()
    if preprocessor is None:
        return None
    
    # Handle both DNNPreprocessor object and loaded dict
    # If it's a dict, we need to manually transform
    if isinstance(preprocessor, dict):
        return _transform_dict_preprocessor(features, preprocessor)
    
    try:
        # Get the expected feature order from preprocessor
        feature_order = preprocessor.feature_order
        
        # Reorder features if they're in CSV order
        if feature_order != CSV_FEATURE_ORDER and len(features) == 41:
            # Check if first feature is duration (CSV order)
            # This is a heuristic to detect feature order mismatch
            try:
                first_val = float(features[0])
                # Check if value looks like a numeric feature (duration typically > 0)
                if first_val > 0 and first_val < 1000:
                    # Likely CSV order, reorder
                    features = _reorder_features_for_dnn(features)
            except (ValueError, TypeError):
                pass  # Not a numeric value, keep as is
        
        # Create a single-row DataFrame with correct column names
        row_dict = dict(zip(feature_order, features))
        
        # Create single-row DataFrame
        df = pd.DataFrame([row_dict])
        
        # Use DNNPreprocessor's predict method
        transformed = preprocessor.predict(df)
        
        return transformed
    except Exception as e:
        print(f"dnn_service: DNN preprocessing failed: {e}")
        return None


def _transform_dict_preprocessor(features: list, preprocessor_dict: dict) -> np.ndarray:
    """
    Transform raw features using preprocessor stored as dict.
    
    This handles the case where the preprocessor was saved as a dict
    instead of a DNNPreprocessor object.
    
    The saved preprocessor has:
    - feature_order: 41 features (3 categorical + 38 numeric)
    - categorical_cols: ['protocol_type', 'service', 'flag']
    - numeric_cols: 38 numeric features
    - category_mappings: encoding info for categorical columns
    - scaler_stats: fitted statistics for numeric columns (38 values)
    
    Args:
        features: List of 41 raw feature values in DNNPreprocessor order
        preprocessor_dict: Preprocessor configuration dict
        
    Returns:
        numpy array shaped (1, 41) for DNN inference
    """
    try:
        categorical_cols = preprocessor_dict.get("categorical_cols", [])
        numeric_cols = preprocessor_dict.get("numeric_cols", [])
        feature_order = preprocessor_dict.get("feature_order", [])
        category_mappings = preprocessor_dict.get("category_mappings", {})
        scaler_stats = preprocessor_dict.get("scaler_stats", {})
        
        # Get scaler stats - 38 numeric features
        means = scaler_stats.get("mean", [0.0] * len(numeric_cols))
        scales = scaler_stats.get("scale", [1.0] * len(numeric_cols))
        
        # Reorder features from CSV order to DNN order if needed
        if len(features) == 41 and feature_order != CSV_FEATURE_ORDER:
            # Check if first feature is duration (CSV order)
            try:
                first_val = float(features[0])
                if first_val > 0 and first_val < 1000:
                    # Likely CSV order, reorder
                    features = _reorder_features_for_dnn(features)
            except (ValueError, TypeError):
                pass
        
        # Build feature dict from input - features are in DNN feature order now
        feature_dict = dict(zip(feature_order, features))
        
        # Build result array: categorical (encoded) first, then numeric (scaled)
        result = []
        
        for col in feature_order:
            val = feature_dict.get(col, 0.0)
            
            if col in categorical_cols:
                # Encode categorical value
                cat_mapping = category_mappings.get(col, {})
                categories = cat_mapping.get("categories", [])
                unknown_value = cat_mapping.get("unknown_value", preprocessor_dict.get("unknown_categorical_value", -1))
                
                try:
                    idx = categories.index(val)
                except ValueError:
                    idx = unknown_value
                
                result.append(float(idx))
            else:
                # Scale numeric feature
                try:
                    val_float = float(val)
                except (ValueError, TypeError):
                    val_float = 0.0
                
                # Find position in numeric_cols to get correct mean/scale
                try:
                    num_idx = numeric_cols.index(col)
                    mean = means[num_idx]
                    scale = scales[num_idx]
                    
                    if scale > 0:
                        val_scaled = (val_float - mean) / scale
                    else:
                        val_scaled = val_float - mean
                except (ValueError, IndexError):
                    val_scaled = val_float
                
                result.append(val_scaled)
        
        return np.array([result], dtype=np.float32)
        
    except Exception as e:
        print(f"dnn_service: Dict preprocessor transform failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def predict(features: list) -> dict:
    """
    Run DNN inference on input features.
    
    The DNN runs independently of the Random Forest service.
    DNN failure does not affect RF prediction.
    
    Args:
        features: List of 41 raw feature values
        
    Returns:
        {
            "dnn_prediction": str or None,       # Predicted class name
            "dnn_confidence": float or None,     # Max probability (0-1)
            "dnn_probabilities": dict or None,   # All class probabilities
            "dnn_model_version": str             # Model version string
        }
    """
    # Load all components
    model = load_dnn_model()
    if model is None:
        return {
            "dnn_prediction": None,
            "dnn_confidence": None,
            "dnn_probabilities": None,
            "dnn_model_version": "1.0.0"
        }
    
    label_mapping, label_reverse_mapping = load_dnn_label_mapping()
    if label_mapping is None:
        return {
            "dnn_prediction": None,
            "dnn_confidence": None,
            "dnn_probabilities": None,
            "dnn_model_version": "1.0.0"
        }
    
    # Preprocess input
    preprocessed = preprocess_dnn_input(features)
    if preprocessed is None:
        return {
            "dnn_prediction": None,
            "dnn_confidence": None,
            "dnn_probabilities": None,
            "dnn_model_version": "1.0.0"
        }
    
    # Run inference
    try:
        with torch.no_grad():
            input_tensor = torch.FloatTensor(preprocessed)
            outputs = model(input_tensor)
            
            # Apply softmax to get probabilities
            probabilities = torch.softmax(outputs, dim=1)[0].numpy()
            
            # Get prediction
            pred_idx = int(np.argmax(probabilities))
            prediction = label_reverse_mapping.get(pred_idx, f"unknown_{pred_idx}")
            confidence = float(round(probabilities[pred_idx], 4))
            
            # Map all class probabilities to class names
            all_probs = {
                label_reverse_mapping.get(i, f"unknown_{i}"): float(round(p, 6))
                for i, p in enumerate(probabilities)
            }
        
        return {
            "dnn_prediction": prediction,
            "dnn_confidence": confidence,
            "dnn_probabilities": all_probs,
            "dnn_model_version": "1.0.0"
        }
    except Exception as e:
        print(f"dnn_service: DNN inference failed: {e}")
        return {
            "dnn_prediction": None,
            "dnn_confidence": None,
            "dnn_probabilities": None,
            "dnn_model_version": "1.0.0"
        }


def get_dnn_status() -> dict:
    """Get the current status of DNN service components."""
    # Trigger lazy loading if not already loaded
    model = load_dnn_model()
    preprocessor = load_dnn_preprocessor()
    label_mapping, _ = load_dnn_label_mapping()
    
    return {
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "label_mapping_loaded": label_mapping is not None,
        "input_dim": INPUT_DIM,
        "output_dim": OUTPUT_DIM,
        "hidden_dims": [128, 64, 32],
        "num_classes": len(label_mapping) if label_mapping else 0
    }
