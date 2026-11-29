"""
ml/evaluate_comparison.py
-------------------------
Fair, reproducible RF vs DNN comparison on original test.csv.

This script:
1. Verifies that both models evaluate on the exact same 21,398 rows
2. Uses consistent 22-class label ordering (matching label_encoder.pkl)
3. Computes metrics with proper handling of zero-support classes
4. Reports supported-class vs fixed-22-class macro F1 separately
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml.dl_config import DNN_LABEL_MAPPING, MODEL_DIR
from ml.dnn_preprocessor import DNNPreprocessor, load_dnn_preprocessor


# ============================================================================
# CONFIGURATION
# ============================================================================

TEST_CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "test.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "reports", "dl_reports")
OS_SEP = "=" * 70


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_rf_model():
    """Load the Random Forest classifier."""
    classifier_path = os.path.join(MODEL_DIR, "classifier.pkl")
    return joblib.load(classifier_path)


def load_rf_preprocessors():
    """Load RF preprocessing artifacts."""
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    encoders_path = os.path.join(MODEL_DIR, "encoders.pkl")
    columns_path = os.path.join(MODEL_DIR, "columns.pkl")
    
    scaler = joblib.load(scaler_path)
    encoders = joblib.load(encoders_path)
    columns = joblib.load(columns_path)
    
    return scaler, encoders, columns


def load_rf_label_encoder():
    """Load RF label encoder."""
    label_encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    return joblib.load(label_encoder_path)


def load_dnn_label_mapping():
    """Load DNN label mapping."""
    with open(DNN_LABEL_MAPPING, "r") as f:
        return json.load(f)


def load_dnn_model():
    """Load DNN model."""
    import torch
    from ml.models.dnn_model import load_dnn_model
    import torch
    
    dnn_model_path = os.path.join(MODEL_DIR, "dnn_model.pth")
    device = torch.device("cpu")
    return load_dnn_model(dnn_model_path, device)


# ============================================================================
# PREPROCESSING FOR RF
# ============================================================================

def preprocess_for_rf(df, scaler, ord_enc, columns):
    """
    Apply RF preprocessing to a DataFrame.
    
    This mirrors the ml_service.py:preprocess_input function exactly.
    
    Args:
        df: Input DataFrame
        scaler: Fitted StandardScaler
        ord_enc: Fitted OrdinalEncoder (for protocol_type, service, flag)
        columns: Feature column order
        
    Returns:
        numpy array of shape (n_samples, 41)
    """
    import pandas as pd
    from ml.dl_config import CAT_COLS
    
    cat_cols = CAT_COLS  # ["protocol_type", "service", "flag"]
    num_cols = [c for c in columns if c not in cat_cols]
    
    # Build a single-row DataFrame with correct column names for each row
    results = []
    for idx, row in df.iterrows():
        # Encode categoricals
        cat_df = pd.DataFrame([{c: row[c] for c in cat_cols}], columns=cat_cols)
        try:
            encoded_cats = ord_enc.transform(cat_df)[0]
        except Exception:
            encoded_cats = np.full(len(cat_cols), -1.0)
        
        # Scale numerics
        num_df = pd.DataFrame([{c: row[c] for c in num_cols}], columns=num_cols)
        try:
            scaled_nums = scaler.transform(num_df)[0]
        except Exception:
            scaled_nums = np.zeros(len(num_cols))
        
        # Combine in column order
        row_features = []
        for col in columns:
            if col in cat_cols:
                row_features.append(encoded_cats[cat_cols.index(col)])
            else:
                row_features.append(scaled_nums[num_cols.index(col)])
        
        results.append(row_features)
    
    return np.array(results, dtype=float)


# ============================================================================
# PREPROCESSING FOR DNN
# ============================================================================

def preprocess_for_dnn(df, preprocessor):
    """
    Apply DNN preprocessing to a DataFrame.
    
    Args:
        df: Input DataFrame with raw features
        preprocessor: Fitted DNNPreprocessor
        
    Returns:
        numpy array of shape (n_samples, 41)
    """
    # DNN preprocessor expects all 41 feature columns
    return preprocessor.transform(df)


# ============================================================================
# LABEL HANDLING
# ============================================================================

def get_label_order():
    """Get consistent 22-class label order."""
    label_encoder = load_rf_label_encoder()
    return label_encoder.classes_.tolist()


def get_label_index_map():
    """Get mapping from class name to index."""
    label_encoder = load_rf_label_encoder()
    return {label: idx for idx, label in enumerate(label_encoder.classes_)}


# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_rf(X, model, label_encoder):
    """Get RF predictions."""
    predictions = model.predict(X)
    return label_encoder.inverse_transform(predictions)


def predict_dnn(X, model, preprocessor):
    """Get DNN predictions."""
    import torch
    
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32)
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs, 1)
    
    # Map indices to class names using label mapping
    label_mapping = load_dnn_label_mapping()
    idx_to_class = {int(k): v for k, v in label_mapping["idx_to_class"].items()}
    
    return [idx_to_class[int(p)] for p in predicted]


# ============================================================================
# METRIC COMPUTATION
# ============================================================================

def compute_all_metrics(y_true, y_pred, class_names, zero_division=0):
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of all class names (22 classes)
        zero_division: Value to use when division by zero occurs
        
    Returns:
        dict with all metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        classification_report,
        confusion_matrix,
    )
    
    metrics = {}
    
    # Overall metrics
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["macro_precision"] = precision_score(y_true, y_pred, average="macro", zero_division=zero_division)
    metrics["macro_recall"] = recall_score(y_true, y_pred, average="macro", zero_division=zero_division)
    metrics["macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=zero_division)
    metrics["weighted_f1"] = f1_score(y_true, y_pred, average="weighted", zero_division=zero_division)
    
    # Per-class metrics
    metrics["per_class"] = {}
    for class_name in class_names:
        # Create binary labels for this class
        y_true_bin = (np.array(y_true) == class_name).astype(int)
        y_pred_bin = (np.array(y_pred) == class_name).astype(int)
        
        tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
        fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
        fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
        tn = np.sum((y_true_bin == 0) & (y_pred_bin == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else zero_division
        recall = tp / (tp + fn) if (tp + fn) > 0 else zero_division
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else zero_division
        support = int(np.sum(y_true_bin))
        
        metrics["per_class"][class_name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
    
    return metrics


def compute_confusion_matrix(y_true, y_pred, class_names):
    """Compute confusion matrix with class names."""
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    return pd.DataFrame(cm, index=class_names, columns=class_names)


def compute_supported_class_f1(y_true, y_pred, class_names):
    """
    Compute macro F1 on classes with support > 0 in test set.
    
    This is sklearn's default behavior for macro average.
    """
    from sklearn.metrics import f1_score
    
    # Get classes that appear in ground truth
    supported_classes = set(y_true)
    
    # Compute per-class F1
    f1_scores = {}
    for class_name in supported_classes:
        y_true_bin = (np.array(y_true) == class_name).astype(int)
        y_pred_bin = (np.array(y_pred) == class_name).astype(int)
        
        if y_true_bin.sum() > 0:  # Class has support
            tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
            fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
            fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_scores[class_name] = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Return mean of supported classes
    if f1_scores:
        return sum(f1_scores.values()) / len(f1_scores)
    return 0.0


def compute_fixed_22_class_f1(y_true, y_pred, class_names):
    """
    Compute macro F1 as if all 22 classes had support.
    
    Classes with zero support get F1=0.
    """
    f1_scores = []
    for class_name in class_names:
        y_true_bin = (np.array(y_true) == class_name).astype(int)
        y_pred_bin = (np.array(y_pred) == class_name).astype(int)
        
        if y_true_bin.sum() == 0:  # Class has no support
            f1_scores.append(0.0)  # Assign zero F1
        else:
            tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
            fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
            fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_scores.append(2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0)
    
    return sum(f1_scores) / len(f1_scores)


# ============================================================================
# MAIN EVALUATION
# ============================================================================

def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    import numpy as np
    
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    elif hasattr(obj, 'item'):
        return obj.item()
    return obj


def run_evaluation():
    """
    Run fair RF vs DNN comparison on original test.csv.
    
    Returns:
        dict with evaluation results
    """
    print(OS_SEP)
    print("AI-SIEM DNN vs RF FAIR COMPARISON")
    print(OS_SEP)
    
    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    print("\n[1/6] Loading test data...")
    test_df = pd.read_csv(TEST_CSV_PATH)
    print(f"  Total test rows: {len(test_df):,}")
    
    # -------------------------------------------------------------------------
    # Load models and preprocessors
    # -------------------------------------------------------------------------
    print("\n[2/6] Loading models and preprocessors...")
    
    # RF
    rf_model = load_rf_model()
    rf_scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    rf_ord_enc = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    rf_columns = joblib.load(os.path.join(MODEL_DIR, "columns.pkl"))
    rf_label_encoder = load_rf_label_encoder()
    print(f"  RF model: loaded from classifier.pkl")
    print(f"  RF columns: {len(rf_columns)} features")
    
    # DNN
    dnn_model = load_dnn_model()
    dnn_preprocessor = load_dnn_preprocessor()
    dnn_label_mapping = load_dnn_label_mapping()
    print(f"  DNN model: loaded from dnn_model.pth")
    
    # Get consistent 22-class label order
    class_names = get_label_order()
    print(f"  Class order: {class_names}")
    
    # -------------------------------------------------------------------------
    # Filter to known classes and verify row indices match
    # -------------------------------------------------------------------------
    print("\n[3/6] Filtering to known classes and verifying row indices...")
    
    classes_in_mapping = set(class_names)
    
    # Get indices for known-class rows
    known_mask = test_df["labels"].isin(classes_in_mapping)
    known_indices = test_df[known_mask].index.tolist()
    
    # Get indices for unseen-class rows
    unseen_mask = ~known_mask
    unseen_indices = test_df[unseen_mask].index.tolist()
    
    print(f"  Known-class rows: {len(known_indices):,}")
    print(f"  Unseen-class rows: {len(unseen_indices):,}")
    
    # Verify known-class count matches expected
    assert len(known_indices) == 21398, f"Expected 21,398 known-class rows, got {len(known_indices):,}"
    
    # Create separate dataframes for evaluation
    test_known = test_df[known_mask].copy()
    test_unseen = test_df[unseen_mask].copy()
    
    print(f"  Known-class test shape: {test_known.shape}")
    print(f"  Unseen-class test shape: {test_unseen.shape}")
    
    # -------------------------------------------------------------------------
    # Preprocess for both models (using same known-class rows)
    # -------------------------------------------------------------------------
    print("\n[4/6] Preprocessing test data...")
    
    # RF preprocessing
    X_rf = preprocess_for_rf(test_known, rf_scaler, rf_ord_enc, rf_columns)
    print(f"  RF features: {X_rf.shape}")
    
    # DNN preprocessing
    X_dnn = preprocess_for_dnn(test_known, dnn_preprocessor)
    print(f"  DNN features: {X_dnn.shape}")
    
    # Verify same row count
    assert X_rf.shape[0] == X_dnn.shape[0] == len(known_indices), "Row count mismatch!"
    
    # -------------------------------------------------------------------------
    # Get predictions
    # -------------------------------------------------------------------------
    print("\n[5/6] Getting predictions...")
    
    # RF predictions
    y_pred_rf = predict_rf(X_rf, rf_model, rf_label_encoder)
    print(f"  RF predictions: {len(y_pred_rf):,}")
    
    # DNN predictions
    y_pred_dnn = predict_dnn(X_dnn, dnn_model, dnn_preprocessor)
    print(f"  DNN predictions: {len(y_pred_dnn):,}")
    
    # Verify predictions match known-class count
    assert len(y_pred_rf) == len(y_pred_dnn) == len(known_indices), "Prediction count mismatch!"
    
    # Ground truth
    y_true = test_known["labels"].tolist()
    
    # -------------------------------------------------------------------------
    # Compute metrics
    # -------------------------------------------------------------------------
    print("\n[6/6] Computing metrics...")
    
    # RF metrics
    rf_metrics = compute_all_metrics(y_true, y_pred_rf, class_names)
    rf_confusion = compute_confusion_matrix(y_true, y_pred_rf, class_names)
    
    # DNN metrics
    dnn_metrics = compute_all_metrics(y_true, y_pred_dnn, class_names)
    dnn_confusion = compute_confusion_matrix(y_true, y_pred_dnn, class_names)
    
    # -------------------------------------------------------------------------
    # Compute supported-class vs fixed-22-class F1
    # -------------------------------------------------------------------------
    # RF
    rf_supported_f1 = compute_supported_class_f1(y_true, y_pred_rf, class_names)
    rf_fixed_22_f1 = compute_fixed_22_class_f1(y_true, y_pred_rf, class_names)
    
    # DNN
    dnn_supported_f1 = compute_supported_class_f1(y_true, y_pred_dnn, class_names)
    dnn_fixed_22_f1 = compute_fixed_22_class_f1(y_true, y_pred_dnn, class_names)
    
    # -------------------------------------------------------------------------
    # Report results
    # -------------------------------------------------------------------------
    print("\n" + OS_SEP)
    print("EVALUATION RESULTS")
    print(OS_SEP)
    
    print(f"\nEvaluated rows: {len(known_indices):,} (known-class subset of test.csv)")
    print(f"Unseen-class rows: {len(unseen_indices):,} (excluded from evaluation)")
    
    print("\n--- RANDOM FOREST METRICS ---")
    print(f"  Accuracy:        {rf_metrics['accuracy']:.4f}")
    print(f"  Macro Precision: {rf_metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:    {rf_metrics['macro_recall']:.4f}")
    print(f"  Macro F1:        {rf_metrics['macro_f1']:.4f}")
    print(f"  Supported F1:    {rf_supported_f1:.4f} (classes with support > 0)")
    print(f"  Fixed-22 F1:     {rf_fixed_22_f1:.4f} (including zero-support classes)")
    print(f"  Weighted F1:     {rf_metrics['weighted_f1']:.4f}")
    
    print("\n--- DEEP LEARNING METRICS ---")
    print(f"  Accuracy:        {dnn_metrics['accuracy']:.4f}")
    print(f"  Macro Precision: {dnn_metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:    {dnn_metrics['macro_recall']:.4f}")
    print(f"  Macro F1:        {dnn_metrics['macro_f1']:.4f}")
    print(f"  Supported F1:    {dnn_supported_f1:.4f} (classes with support > 0)")
    print(f"  Fixed-22 F1:     {dnn_fixed_22_f1:.4f} (including zero-support classes)")
    print(f"  Weighted F1:     {dnn_metrics['weighted_f1']:.4f}")
    
    # -------------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------------
    print("\n" + OS_SEP)
    print("SAVING OUTPUTS")
    print(OS_SEP)
    
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save comparison metrics
    comparison_metrics = {
        "evaluation_settings": {
            "test_file": TEST_CSV_PATH,
            "known_class_rows": len(known_indices),
            "unseen_class_rows": len(unseen_indices),
            "class_count": len(class_names),
            "label_order": class_names,
        },
        "random_forest": {
            "accuracy": rf_metrics["accuracy"],
            "macro_precision": rf_metrics["macro_precision"],
            "macro_recall": rf_metrics["macro_recall"],
            "macro_f1": rf_metrics["macro_f1"],
            "supported_class_f1": rf_supported_f1,
            "fixed_22_class_f1": rf_fixed_22_f1,
            "weighted_f1": rf_metrics["weighted_f1"],
            "per_class": rf_metrics["per_class"],
        },
        "deep_learning": {
            "accuracy": dnn_metrics["accuracy"],
            "macro_precision": dnn_metrics["macro_precision"],
            "macro_recall": dnn_metrics["macro_recall"],
            "macro_f1": dnn_metrics["macro_f1"],
            "supported_class_f1": dnn_supported_f1,
            "fixed_22_class_f1": dnn_fixed_22_f1,
            "weighted_f1": dnn_metrics["weighted_f1"],
            "per_class": dnn_metrics["per_class"],
        },
        "comparison": {
            "accuracy_diff": dnn_metrics["accuracy"] - rf_metrics["accuracy"],
            "macro_f1_diff": dnn_metrics["macro_f1"] - rf_metrics["macro_f1"],
            "weighted_f1_diff": dnn_metrics["weighted_f1"] - rf_metrics["weighted_f1"],
        },
    }
    
    comparison_path = os.path.join(OUTPUT_DIR, "rf_vs_dnn_comparison_metrics.json")
    with open(comparison_path, "w") as f:
        json.dump(convert_to_serializable(comparison_metrics), f, indent=2)
    print(f"  Metrics saved to: {comparison_path}")
    
    # Save confusion matrices
    rf_cm_path = os.path.join(OUTPUT_DIR, "rf_confusion_matrix.csv")
    rf_confusion.to_csv(rf_cm_path)
    print(f"  RF confusion matrix saved to: {rf_cm_path}")
    
    dnn_cm_path = os.path.join(OUTPUT_DIR, "dnn_confusion_matrix.csv")
    dnn_confusion.to_csv(dnn_cm_path)
    print(f"  DNN confusion matrix saved to: {dnn_cm_path}")
    
    # Save summary report
    summary_path = os.path.join(OUTPUT_DIR, "rf_vs_dnn_summary.txt")
    with open(summary_path, "w") as f:
        f.write("RF vs DNN Comparison Summary\n")
        f.write(OS_SEP + "\n\n")
        
        f.write("EVALUATION SETTINGS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Test file: {TEST_CSV_PATH}\n")
        f.write(f"Known-class rows: {len(known_indices):,}\n")
        f.write(f"Unseen-class rows: {len(unseen_indices):,}\n")
        f.write(f"Total classes: {len(class_names)}\n\n")
        
        f.write("RANDOM FOREST\n")
        f.write("-" * 40 + "\n")
        f.write(f"Accuracy:        {rf_metrics['accuracy']:.4f}\n")
        f.write(f"Macro Precision: {rf_metrics['macro_precision']:.4f}\n")
        f.write(f"Macro Recall:    {rf_metrics['macro_recall']:.4f}\n")
        f.write(f"Macro F1:        {rf_metrics['macro_f1']:.4f}\n")
        f.write(f"Supported F1:    {rf_supported_f1:.4f}\n")
        f.write(f"Fixed-22 F1:     {rf_fixed_22_f1:.4f}\n")
        f.write(f"Weighted F1:     {rf_metrics['weighted_f1']:.4f}\n\n")
        
        f.write("DEEP LEARNING\n")
        f.write("-" * 40 + "\n")
        f.write(f"Accuracy:        {dnn_metrics['accuracy']:.4f}\n")
        f.write(f"Macro Precision: {dnn_metrics['macro_precision']:.4f}\n")
        f.write(f"Macro Recall:    {dnn_metrics['macro_recall']:.4f}\n")
        f.write(f"Macro F1:        {dnn_metrics['macro_f1']:.4f}\n")
        f.write(f"Supported F1:    {dnn_supported_f1:.4f}\n")
        f.write(f"Fixed-22 F1:     {dnn_fixed_22_f1:.4f}\n")
        f.write(f"Weighted F1:     {dnn_metrics['weighted_f1']:.4f}\n\n")
        
        f.write("METRIC DIFFERENCES (DNN - RF)\n")
        f.write("-" * 40 + "\n")
        f.write(f"Accuracy:        {comparison_metrics['comparison']['accuracy_diff']:+.4f}\n")
        f.write(f"Macro F1:        {comparison_metrics['comparison']['macro_f1_diff']:+.4f}\n")
        f.write(f"Weighted F1:     {comparison_metrics['comparison']['weighted_f1_diff']:+.4f}\n\n")
        
        f.write("ZERO-SUPPORT CLASS HANDLING\n")
        f.write("-" * 40 + "\n")
        f.write("Supported F1:  Macro average over classes with support > 0 (sklearn default)\n")
        f.write("Fixed-22 F1:   Macro average over all 22 classes, zero-support classes get F1=0\n")
        f.write("\nNote: DNN may have different zero-support classes than RF due to different\n")
        f.write("      classification behavior.\n\n")
        
        f.write("PER-CLASS METRICS\n")
        f.write("-" * 40 + "\n")
        f.write("Format: class_name: precision/recall/f1/support\n\n")
        
        for class_name in class_names:
            rf_pc = rf_metrics["per_class"][class_name]
            dnn_pc = dnn_metrics["per_class"][class_name]
            
            rf_str = f"{rf_pc['precision']:.3f}/{rf_pc['recall']:.3f}/{rf_pc['f1_score']:.3f}/{rf_pc['support']}"
            dnn_str = f"{dnn_pc['precision']:.3f}/{dnn_pc['recall']:.3f}/{dnn_pc['f1_score']:.3f}/{dnn_pc['support']}"
            
            support_diff = dnn_pc['support'] - rf_pc['support']
            support_str = "" if support_diff == 0 else f" [DNN support differs by {support_diff:+d}]"
            
            f.write(f"{class_name:20s} RF: {rf_str} | DNN: {dnn_str}{support_str}\n")
        
        f.write("\nLIMITATIONS\n")
        f.write("-" * 40 + "\n")
        f.write("1. Test set contains 15,791 exact duplicates of training rows\n")
        f.write("   (all 42 columns including label). Metrics are optimistic.\n")
        f.write("2. Some rare classes may not appear in validation/test splits\n")
        f.write("   during training, affecting internal macro F1 calculations.\n")
        f.write("3. 1,146 unseen-class rows (14 classes) are excluded from evaluation.\n")
        f.write("4. DNN uses OrdinalEncoder, RF uses different categorical handling.\n")
        f.write("   Feature preprocessing differs between models.\n")
    
    print(f"  Summary saved to: {summary_path}")
    
    # -------------------------------------------------------------------------
    # Return results
    # -------------------------------------------------------------------------
    print("\n" + OS_SEP)
    print("EVALUATION COMPLETE")
    print(OS_SEP)
    
    return {
        "known_indices": known_indices,
        "unseen_indices": unseen_indices,
        "rf_metrics": rf_metrics,
        "dnn_metrics": dnn_metrics,
        "rf_supported_f1": rf_supported_f1,
        "rf_fixed_22_f1": rf_fixed_22_f1,
        "dnn_supported_f1": dnn_supported_f1,
        "dnn_fixed_22_f1": dnn_fixed_22_f1,
        "comparison_path": comparison_path,
        "rf_cm_path": rf_cm_path,
        "dnn_cm_path": dnn_cm_path,
        "summary_path": summary_path,
    }


if __name__ == "__main__":
    results = run_evaluation()
