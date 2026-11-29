"""
ml/dnn_preprocessor.py
----------------------
DNN-specific preprocessing pipeline for KDD Cup 1999 dataset.

This module provides:
- Persistent storage of fitted transformers (OrdinalEncoder, StandardScaler)
- Reproducible preprocessing for inference
- Strict input validation
- Feature ordering consistency

The DNN uses OrdinalEncoder for categorical features and StandardScaler
for numeric features, with the same preprocessing applied identically
during training and inference.
"""

import os
import json
import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from pathlib import Path


# ============================================================================
# CONFIGURATION
# ============================================================================

# Feature ordering must match training
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Numeric columns in exact order used during training
NUMERIC_COLS = [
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

# Complete feature order for DNN input
# Categorical first (encoded), then numeric (scaled)
FEATURE_ORDER = CATEGORICAL_COLS + NUMERIC_COLS

# Preprocessing artifact filename
DNN_PREPROCESSOR_FILENAME = "dnn_preprocessor.pkl"

# Preprocessing version for backward compatibility
PREPROCESSOR_VERSION = "1.0.0"


# ============================================================================
# PREPROCESSOR CLASS
# ============================================================================

class DNNPreprocessor:
    """
    DNN preprocessing pipeline that handles categorical encoding and numeric scaling.
    
    The preprocessor must be fitted on training data only, then persisted and
    loaded for inference to ensure identical preprocessing.
    """
    
    def __init__(self, unknown_categorical_value=-1):
        """
        Initialize DNN preprocessor.
        
        Args:
            unknown_categorical_value: Value to use for unknown categorical categories
        """
        self.unknown_categorical_value = unknown_categorical_value
        
        # Transformers (fitted during training)
        self.ordinal_encoder = None
        self.scaler = None
        
        # Configuration
        self.categorical_cols = CATEGORICAL_COLS.copy()
        self.numeric_cols = NUMERIC_COLS.copy()
        self.feature_order = FEATURE_ORDER.copy()
        
        # Metadata
        self.n_features = len(FEATURE_ORDER)  # 41
        self.n_categorical = len(CATEGORICAL_COLS)  # 3
        self.n_numeric = len(NUMERIC_COLS)  # 38
        
        # Category mappings (stored after fit)
        self.category_mappings = {}
        
        # Scaler statistics (stored after fit)
        self.scaler_stats = {}
        
        self._fitted = False
    
    def fit(self, df):
        """
        Fit the preprocessor on training data.
        
        Args:
            df: pandas DataFrame with feature columns
            
        Returns:
            self
        """
        # Fit OrdinalEncoder on categorical columns
        self.ordinal_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=self.unknown_categorical_value,
            dtype=np.float64,
        )
        self.ordinal_encoder.fit(df[self.categorical_cols])
        
        # Store category mappings for reference
        for i, col in enumerate(self.categorical_cols):
            self.category_mappings[col] = {
                "categories": self.ordinal_encoder.categories_[i].tolist(),
                "unknown_value": self.unknown_categorical_value,
            }
        
        # Fit StandardScaler on numeric columns
        self.scaler = StandardScaler()
        self.scaler.fit(df[self.numeric_cols])
        
        # Store scaler statistics for reproducibility
        self.scaler_stats = {
            "mean": self.scaler.mean_.tolist(),
            "var": self.scaler.var_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "n_features_in": self.scaler.n_features_in_,
        }
        
        self._fitted = True
        return self
    
    def transform(self, df):
        """
        Transform a DataFrame using fitted preprocessors.
        
        Args:
            df: pandas DataFrame with feature columns
            
        Returns:
            numpy array of shape (n_samples, 41)
        """
        if not self._fitted:
            raise ValueError(
                "Preprocessor must be fitted before transform. "
                "Call fit() or load_fitted_preprocessor()."
            )
        
        # Validate input
        self._validate_input(df)
        
        # Encode categorical features
        encoded_cats = self.ordinal_encoder.transform(df[self.categorical_cols])
        
        # Scale numeric features
        scaled_nums = self.scaler.transform(df[self.numeric_cols])
        
        # Combine: categorical first, then numeric
        result = np.hstack([encoded_cats, scaled_nums])
        
        return result.astype(np.float32)
    
    def fit_transform(self, df):
        """
        Fit and transform in one step.
        
        Args:
            df: pandas DataFrame with feature columns
            
        Returns:
            numpy array of shape (n_samples, 41)
        """
        self.fit(df)
        return self.transform(df)
    
    def _validate_input(self, df):
        """
        Validate input DataFrame has all required columns.
        
        Args:
            df: pandas DataFrame
            
        Raises:
            ValueError: if input is invalid
        """
        expected_cols = set(self.feature_order)
        
        # Get actual columns, excluding 'labels' if present
        actual_cols = set(df.columns)
        if "labels" in actual_cols:
            actual_cols = actual_cols - {"labels"}
        
        missing = expected_cols - actual_cols
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        extra = actual_cols - expected_cols
        if extra:
            raise ValueError(f"Extra columns: {extra}")
        
        if len(df) == 0:
            raise ValueError("Input DataFrame is empty")
    
    def predict(self, df):
        """
        Alias for transform for sklearn-like API compatibility.
        
        Args:
            df: pandas DataFrame with feature columns
            
        Returns:
            numpy array of shape (n_samples, 41)
        """
        return self.transform(df)
    
    def save(self, filepath):
        """
        Save the fitted preprocessor to a file.
        
        Args:
            filepath: Path to save preprocessor
        """
        artifact = {
            "version": PREPROCESSOR_VERSION,
            "unknown_categorical_value": self.unknown_categorical_value,
            "categorical_cols": self.categorical_cols,
            "numeric_cols": self.numeric_cols,
            "feature_order": self.feature_order,
            "n_features": self.n_features,
            "n_categorical": self.n_categorical,
            "n_numeric": self.n_numeric,
            "category_mappings": self.category_mappings,
            "scaler_stats": self.scaler_stats,
            "_fitted": self._fitted,
        }
        
        with open(filepath, "wb") as f:
            pickle.dump(artifact, f)
    
    @classmethod
    def load(cls, filepath):
        """
        Load a fitted preprocessor from a file.
        
        Args:
            filepath: Path to saved preprocessor
            
        Returns:
            DNNPreprocessor instance (already fitted)
        """
        with open(filepath, "rb") as f:
            artifact = pickle.load(f)
        
        preprocessor = cls(
            unknown_categorical_value=artifact["unknown_categorical_value"]
        )
        
        preprocessor.categorical_cols = artifact["categorical_cols"]
        preprocessor.numeric_cols = artifact["numeric_cols"]
        preprocessor.feature_order = artifact["feature_order"]
        preprocessor.n_features = artifact["n_features"]
        preprocessor.n_categorical = artifact["n_categorical"]
        preprocessor.n_numeric = artifact["n_numeric"]
        preprocessor.category_mappings = artifact["category_mappings"]
        preprocessor.scaler_stats = artifact["scaler_stats"]
        preprocessor._fitted = artifact["_fitted"]
        
        # Reconstruct OrdinalEncoder by fitting a new one, then setting categories
        preprocessor.ordinal_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=preprocessor.unknown_categorical_value,
            dtype=np.float64,
        )
        # Create dummy data to fit the encoder first
        dummy_cats = pd.DataFrame({
            col: [preprocessor.category_mappings[col]["categories"][0]]
            for col in preprocessor.categorical_cols
        })
        preprocessor.ordinal_encoder.fit(dummy_cats)
        
        # Manually set categories to match training
        preprocessor.ordinal_encoder.categories_ = [
            np.array(preprocessor.category_mappings[col]["categories"])
            for col in preprocessor.categorical_cols
        ]
        
        # Reconstruct StandardScaler
        preprocessor.scaler = StandardScaler()
        preprocessor.scaler.mean_ = np.array(preprocessor.scaler_stats["mean"])
        preprocessor.scaler.var_ = np.array(preprocessor.scaler_stats["var"])
        preprocessor.scaler.scale_ = np.array(preprocessor.scaler_stats["scale"])
        preprocessor.scaler.n_features_in_ = preprocessor.scaler_stats["n_features_in"]
        preprocessor.scaler._feature_names_in = np.array(preprocessor.numeric_cols)
        
        return preprocessor
    
    def get_preprocessor_info(self):
        """
        Get human-readable preprocessor information.
        
        Returns:
            dict with preprocessor details
        """
        return {
            "version": PREPROCESSOR_VERSION,
            "fitted": self._fitted,
            "n_features": self.n_features,
            "n_categorical": self.n_categorical,
            "n_numeric": self.n_numeric,
            "categorical_cols": self.categorical_cols,
            "numeric_cols": self.numeric_cols,
        }


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def save_dnn_preprocessor(preprocessor, model_dir=None):
    """
    Save DNN preprocessor to backend/models/.
    
    Args:
        preprocessor: Fitted DNNPreprocessor instance
        model_dir: Directory to save to (default: backend/models)
    """
    if model_dir is None:
        from ml.dl_config import MODEL_DIR
        model_dir = MODEL_DIR
    
    filepath = os.path.join(model_dir, DNN_PREPROCESSOR_FILENAME)
    preprocessor.save(filepath)
    
    print(f"DNN preprocessor saved to: {filepath}")
    return filepath


def load_dnn_preprocessor(model_dir=None):
    """
    Load DNN preprocessor from backend/models/.
    
    Args:
        model_dir: Directory to load from (default: backend/models)
        
    Returns:
        Fitted DNNPreprocessor instance
    """
    if model_dir is None:
        from ml.dl_config import MODEL_DIR
        model_dir = MODEL_DIR
    
    filepath = os.path.join(model_dir, DNN_PREPROCESSOR_FILENAME)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"DNN preprocessor not found at {filepath}. "
            "Run training or fit the preprocessor first."
        )
    
    preprocessor = DNNPreprocessor.load(filepath)
    print(f"DNN preprocessor loaded from: {filepath}")
    return preprocessor


def preprocess_single_row(feature_dict, preprocessor=None, model_dir=None):
    """
    Preprocess a single row for DNN inference.
    
    Args:
        feature_dict: Dict with feature_name -> value
        preprocessor: DNNPreprocessor instance (optional, loads from disk if None)
        model_dir: Directory containing preprocessor (optional)
        
    Returns:
        numpy array of shape (1, 41)
    """
    # Load preprocessor if not provided
    if preprocessor is None:
        preprocessor = load_dnn_preprocessor(model_dir)
    
    # Validate feature count
    if len(feature_dict) != preprocessor.n_features:
        raise ValueError(
            f"Expected {preprocessor.n_features} features, got {len(feature_dict)}. "
            "Feature count mismatch - check input format."
        )
    
    # Validate feature names
    expected_features = set(preprocessor.feature_order)
    actual_features = set(feature_dict.keys())
    
    missing = expected_features - actual_features
    if missing:
        raise ValueError(f"Missing features: {missing}")
    
    # Create single-row DataFrame
    df = pd.DataFrame([feature_dict])
    
    # Preprocess
    result = preprocessor.transform(df)
    
    return result


def preprocess_with_feature_order(feature_dict, preprocessor=None, model_dir=None):
    """
    Preprocess a single row, returning both the array and feature order.
    
    Args:
        feature_dict: Dict with feature_name -> value
        preprocessor: DNNPreprocessor instance (optional)
        model_dir: Directory containing preprocessor (optional)
        
    Returns:
        tuple: (array of shape (1, 41), feature_order_list)
    """
    if preprocessor is None:
        preprocessor = load_dnn_preprocessor(model_dir)
    
    # Validate
    if len(feature_dict) != preprocessor.n_features:
        raise ValueError(
            f"Expected {preprocessor.n_features} features, got {len(feature_dict)}"
        )
    
    # Create DataFrame with exact column order
    df = pd.DataFrame([feature_dict])
    df = df[preprocessor.feature_order]
    
    # Transform
    result = preprocessor.transform(df)
    
    return result, preprocessor.feature_order

__all__ = [
    "DNNPreprocessor",
    "save_dnn_preprocessor",
    "load_dnn_preprocessor",
    "preprocess_single_row",
    "preprocess_with_feature_order",
    "CATEGORICAL_COLS",
    "NUMERIC_COLS",
    "FEATURE_ORDER",
    "PREPROCESSOR_VERSION",
]
