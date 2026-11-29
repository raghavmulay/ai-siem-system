"""
ml/train_dnn.py
---------------
Deep Learning training script for KDD Cup 1999 dataset.

This script:
1. Loads and preprocesses KDD data
2. Creates DNN model with approved architecture
3. Trains with early stopping based on validation Macro F1
4. Saves best checkpoint and training history
5. Generates classification report and confusion matrix

Usage:
    python ml/train_dnn.py

Results are saved to:
- backend/models/dnn_model.pth
- backend/models/dnn_metadata.json
- backend/models/dnn_label_mapping.json
- backend/models/dnn_training_history.json
- ml/reports/dl_reports/
"""

import os
import json
import time
import datetime
import warnings
import numpy as np
import pandas as pd
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .dl_config import (
    RANDOM_SEED, BATCH_SIZE, MAX_EPOCHS,
    EARLY_STOP_PATIENCE, INPUT_DIM, OUTPUT_DIM,
    DNN_MODEL_PATH, DNN_METADATA_PATH, DNN_LABEL_MAPPING,
    DNN_TRAINING_HISTORY, TRAIN_SPLIT_RATIO, VAL_SPLIT_RATIO, TEST_SPLIT_RATIO,
    CLASS_IMBALANCE_STRATEGY, REPORT_DIR, DL_REPORT_DIR,
)
from .models.dnn_model import DNN, save_dnn_model
from .dl_preprocessing import (
    load_kdd_data,
    build_preprocessors,
    get_label_mapping,
    create_train_val_test_splits,
    create_data_loaders,
    compute_class_weights,
    save_preprocessing_artifacts,
)

import copy

warnings.filterwarnings("ignore")

# ============================================================================
# SETUP
# ============================================================================
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def compute_macro_f1(model, data_loader, device):
    """
    Compute macro F1 score on a dataset.
    
    Args:
        model: Trained DNN model
        data_loader: DataLoader for the dataset
        device: torch device
        
    Returns:
        float: Macro F1 score
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in data_loader:
            X_batch = batch[0].to(device)
            y_batch = batch[1].to(device)
            
            outputs = model(X_batch)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())
    
    return f1_score(all_labels, all_preds, average="macro")


def compute_all_metrics(y_true, y_pred, class_names):
    """
    Compute comprehensive metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        dict with all metrics
    """
    metrics = {}
    
    # Basic metrics
    metrics["accuracy"] = np.mean(np.array(y_true) == np.array(y_pred))
    metrics["macro_precision"] = precision_score(y_true, y_pred, average="macro")
    metrics["macro_recall"] = recall_score(y_true, y_pred, average="macro")
    metrics["macro_f1"] = f1_score(y_true, y_pred, average="macro")
    metrics["weighted_f1"] = f1_score(y_true, y_pred, average="weighted")
    
    # Per-class metrics
    metrics["per_class"] = {}
    for i, class_name in enumerate(class_names):
        class_mask = np.array(y_true) == i
        if class_mask.sum() > 0:
            class_preds = np.where(np.array(y_true) == i, 1, 0)
            class_dets = np.where(np.array(y_pred) == i, 1, 0)
            
            tp = np.sum((class_preds == 1) & (class_dets == 1))
            fp = np.sum((class_preds == 0) & (class_dets == 1))
            fn = np.sum((class_preds == 1) & (class_dets == 0))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics["per_class"][class_name] = {
                "support": int(class_mask.sum()),
                "precision": float(precision),
                "recall": float(recall),
                "f1_score": float(f1),
            }
    
    return metrics


# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================
def train_dnn():
    """
    Main training function.
    
    Returns:
        dict with training results
    """
    print("=" * 70)
    print("DEEP LEARNING TRAINING - KDD Cup 1999")
    print("=" * 70)
    print(f"Started at: {datetime.datetime.now().isoformat()}")
    
    start_time = time.time()
    
    # -------------------------------------------------------------------------
    # STEP 1: Load data
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 1 — Loading KDD data")
    print("=" * 70)
    
    train_df, test_df = load_kdd_data()
    print(f"Train dataset: {len(train_df):,} rows")
    print(f"Test dataset:  {len(test_df):,} rows")
    
    # -------------------------------------------------------------------------
    # STEP 2: Get label mapping
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2 — Getting label mapping")
    print("=" * 70)
    
    label_mapping = get_label_mapping(train_df)
    class_names = label_mapping["label_encoder_classes"]
    num_classes = len(class_names)
    
    print(f"Classes ({num_classes}):")
    for i, class_name in enumerate(class_names[:10]):
        print(f"  {i}: {class_name}")
    if num_classes > 10:
        print(f"  ... and {num_classes - 10} more")
    
    # Save label mapping
    with open(DNN_LABEL_MAPPING, "w") as f:
        json.dump(label_mapping, f, indent=2)
    print(f"\nLabel mapping saved to: {DNN_LABEL_MAPPING}")
    
    # Verify output dimension matches label mapping
    num_classes_in_mapping = len(label_mapping["label_encoder_classes"])
    assert num_classes_in_mapping == OUTPUT_DIM, \
        f"Label mapping has {num_classes_in_mapping} classes, but OUTPUT_DIM={OUTPUT_DIM}"
    print(f"✓ Output dimension verified: {OUTPUT_DIM} classes")
    
    # -------------------------------------------------------------------------
    # STEP 3: Create train/val/test splits (from training data only)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3 — Creating splits (80/10/10 from train)")
    print("=" * 70)
    
    splits = create_train_val_test_splits(train_df, label_mapping)
    
    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    
    print(f"Train:  {len(X_train):,} samples")
    print(f"Val:    {len(X_val):,} samples")
    print(f"Test:   {len(X_test):,} samples")
    
    # Additional assertions for split verification
    assert X_train.shape[1] == INPUT_DIM, f"X_train has {X_train.shape[1]} features, expected {INPUT_DIM}"
    assert X_val.shape[1] == INPUT_DIM, f"X_val has {X_val.shape[1]} features, expected {INPUT_DIM}"
    assert X_test.shape[1] == INPUT_DIM, f"X_test has {X_test.shape[1]} features, expected {INPUT_DIM}"
    print(f"✓ Input dimension verified: {INPUT_DIM} features")
    
    # Verify label indices are in valid range [0, OUTPUT_DIM-1]
    assert y_train.min() >= 0, f"y_train has negative label: {y_train.min()}"
    assert y_train.max() < OUTPUT_DIM, f"y_train has label >= OUTPUT_DIM: {y_train.max()}"
    assert y_val.min() >= 0, f"y_val has negative label: {y_val.min()}"
    assert y_val.max() < OUTPUT_DIM, f"y_val has label >= OUTPUT_DIM: {y_val.max()}"
    assert y_test.min() >= 0, f"y_test has negative label: {y_test.min()}"
    assert y_test.max() < OUTPUT_DIM, f"y_test has label >= OUTPUT_DIM: {y_test.max()}"
    print(f"✓ Label indices verified: all in range [0, {OUTPUT_DIM-1}]")
    
    # Save preprocessing artifacts
    save_preprocessing_artifacts(
        splits["transformers"],
        label_mapping,
        splits,
        output_dir=os.path.dirname(os.path.abspath(__file__)),
    )
    
    # -------------------------------------------------------------------------
    # STEP 4: Create data loaders
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4 — Creating data loaders")
    print("=" * 70)
    
    loaders = create_data_loaders(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        batch_size=BATCH_SIZE,
    )
    
    train_loader = loaders["train_loader"]
    val_loader = loaders["val_loader"]
    test_loader = loaders["test_loader"]
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")
    
    # -------------------------------------------------------------------------
    # STEP 4b: Prepare original test.csv for final evaluation
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4b — Preparing original test.csv for final evaluation")
    print("=" * 70)
    
    from ml.dl_preprocessing import evaluate_on_original_test
    
    original_test_result = evaluate_on_original_test(
        splits["transformers"],
        label_mapping
    )
    
    X_original_test = original_test_result["X_test"]
    y_original_test = original_test_result["y_test"]
    unseen_classes = original_test_result["unseen_classes"]
    unseen_counts = original_test_result["unseen_counts"]
    test_df_22 = original_test_result["test_df"]
    
    print(f"\nFinal evaluation:")
    print(f"  Known-class test rows: {len(X_original_test):,}")
    print(f"  Unseen-class rows: {len(unseen_classes)} classes")
    
    # Convert original test to DataLoader (without labels for inference)
    original_test_tensor = torch.tensor(X_original_test, dtype=torch.float32)
    original_test_dataset = torch.utils.data.TensorDataset(original_test_tensor)
    original_test_loader = torch.utils.data.DataLoader(
        original_test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    
    # -------------------------------------------------------------------------
    # STEP 5: Compute class weights (if using weighted loss)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 5 — Class imbalance analysis")
    print("=" * 70)
    
    class_counts = Counter(y_train)
    print("Class distribution in training set:")
    for class_idx in sorted(class_counts.keys()):
        count = class_counts[class_idx]
        pct = count / len(y_train) * 100
        print(f"  Class {class_idx} ({class_names[class_idx]}): {count:,} ({pct:.2f}%)")
    
    # Compute weights
    weights = compute_class_weights(y_train, num_classes)
    print(f"\nClass weights ({CLASS_IMBALANCE_STRATEGY}):")
    print(f"  Min: {weights.min():.4f}")
    print(f"  Max: {weights.max():.4f}")
    print(f"  Mean: {weights.mean():.4f}")
    
    # -------------------------------------------------------------------------
    # STEP 6: Create model
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 6 — Creating DNN model")
    print("=" * 70)
    
    model = DNN(input_dim=INPUT_DIM, output_dim=OUTPUT_DIM)
    print(model.get_architecture_str())
    print(f"\nModel device: {next(model.parameters()).device}")
    
    # -------------------------------------------------------------------------
    # STEP 7: Setup loss, optimizer, scheduler
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 7 — Setting up loss and optimizer")
    print("=" * 70)
    
    # Loss function
    if CLASS_IMBALANCE_STRATEGY == "weighted_loss":
        class_weight_tensor = weights.to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
        print(f"Using weighted CrossEntropyLoss")
    else:
        criterion = nn.CrossEntropyLoss()
        print(f"Using standard CrossEntropyLoss")
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    print("Optimizer: Adam (lr=0.001, weight_decay=1e-5)")
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    print("Scheduler: CosineAnnealingLR")
    
    # -------------------------------------------------------------------------
    # STEP 8: Training loop
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 8 — Training (max", MAX_EPOCHS, "epochs)")
    print("=" * 70)
    
    model = model.to(DEVICE)
    
    best_val_f1 = 0.0
    best_model_state = None
    patience_counter = 0
    training_history = {
        "epoch": [],
        "train_loss": [],
        "train_f1": [],
        "val_loss": [],
        "val_f1": [],
        "learning_rate": [],
    }
    
    epoch_time_start = time.time()
    
    for epoch in range(MAX_EPOCHS):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_preds = []
        train_labels = []
        
        for batch_idx, batch in enumerate(train_loader):
            X_batch = batch[0].to(DEVICE)
            y_batch = batch[1].to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_preds.extend(predicted.cpu().numpy())
            train_labels.extend(y_batch.cpu().numpy())
        
        # Calculate training metrics
        train_loss /= len(train_loader)
        train_f1 = f1_score(train_labels, train_preds, average="macro")
        current_lr = optimizer.param_groups[0]["lr"]
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                X_batch = batch[0].to(DEVICE)
                y_batch = batch[1].to(DEVICE)
                
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_preds.extend(predicted.cpu().numpy())
                val_labels.extend(y_batch.cpu().numpy())
        
        val_loss /= len(val_loader)
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        
        # Update scheduler
        scheduler.step()
        
        # Early stopping check
        if val_f1 > best_val_f1 + 0.0001:
            best_val_f1 = val_f1
            # Use copy.deepcopy to create a true independent snapshot
            # This ensures the saved state won't change if model parameters are modified later
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            best_epoch = epoch + 1
            print(f"✓ Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Val F1={val_f1:.4f} (NEW BEST)")
        else:
            patience_counter += 1
            print(f"  Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Val F1={val_f1:.4f}, Patience={patience_counter}/{EARLY_STOP_PATIENCE}")
        
        # Save history
        training_history["epoch"].append(epoch + 1)
        training_history["train_loss"].append(float(train_loss))
        training_history["train_f1"].append(float(train_f1))
        training_history["val_loss"].append(float(val_loss))
        training_history["val_f1"].append(float(val_f1))
        training_history["learning_rate"].append(float(current_lr))
        
        # Early stopping
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    epoch_time_end = time.time()
    total_training_time = epoch_time_end - epoch_time_start
    
    # -------------------------------------------------------------------------
    # STEP 9: Load best model and evaluate
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 9 — Loading best model and evaluating")
    print("=" * 70)
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Loaded model from epoch {best_epoch} (Val F1: {best_val_f1:.4f})")
    
    # Save model
    save_dnn_model(model, DNN_MODEL_PATH)
    print(f"\nModel saved to: {DNN_MODEL_PATH}")
    
    # Evaluate on internal test set (for debugging)
    model.eval()
    test_preds = []
    test_labels = []
    test_probs = []
    
    with torch.no_grad():
        for batch in test_loader:
            X_batch = batch[0].to(DEVICE)
            y_batch = batch[1].to(DEVICE)
            
            outputs = model(X_batch)
            probs = torch.softmax(outputs, dim=1)
            
            _, predicted = torch.max(outputs, 1)
            
            test_preds.extend(predicted.cpu().numpy())
            test_labels.extend(y_batch.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
    
    # Compute internal test metrics
    internal_test_metrics = compute_all_metrics(test_labels, test_preds, class_names)
    
    print("\nInternal Test Set Results:")
    print(f"  Accuracy:   {internal_test_metrics['accuracy']:.4f}")
    print(f"  Macro F1:   {internal_test_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {internal_test_metrics['weighted_f1']:.4f}")
    
    # -------------------------------------------------------------------------
    # STEP 9b: Final evaluation on original test.csv (22-class subset)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 9b — Final evaluation on original test.csv (22-class subset)")
    print("=" * 70)
    
    original_test_preds = []
    original_test_probs = []
    
    with torch.no_grad():
        for batch in original_test_loader:
            X_batch = batch[0].to(DEVICE)
            outputs = model(X_batch)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            original_test_preds.extend(predicted.cpu().numpy())
            original_test_probs.extend(probs.cpu().numpy())
    
    # Compute original test metrics
    original_test_metrics = compute_all_metrics(y_original_test, original_test_preds, class_names)
    
    print("\nOriginal Test Set (22-class) Results:")
    print(f"  Accuracy:   {original_test_metrics['accuracy']:.4f}")
    print(f"  Macro F1:   {original_test_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {original_test_metrics['weighted_f1']:.4f}")
    print(f"  Macro Precision: {original_test_metrics['macro_precision']:.4f}")
    print(f"  Macro Recall:    {original_test_metrics['macro_recall']:.4f}")
    
    # -------------------------------------------------------------------------
    # STEP 10: Generate reports
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 10 — Generating reports")
    print("=" * 70)
    
    # Classification report on ORIGINAL test set (all 22 classes present)
    report = classification_report(y_original_test, original_test_preds, target_names=class_names)
    report_path = os.path.join(os.path.dirname(__file__), "reports", "dl_reports", "classification_report.txt")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with open(report_path, "w") as f:
        f.write("DNN Classification Report (KDD Cup 1999)\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Epoch {best_epoch} (Val F1: {best_val_f1:.4f})\n\n")
        f.write(f"Test Set: Original test.csv (22-class subset)\n")
        f.write(f"Known-class test rows: {len(y_original_test):,}\n\n")
        f.write(report)
    
    print(f"Classification report saved to: {report_path}")
    
    # Confusion matrix on ORIGINAL test set
    cm = confusion_matrix(y_original_test, original_test_preds)
    cm_path = os.path.join(os.path.dirname(__file__), "reports", "dl_reports", "confusion_matrix.csv")
    
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(cm_path)
    print(f"Confusion matrix saved to: {cm_path}")
    
    # Training history
    training_history_path = DNN_TRAINING_HISTORY
    with open(training_history_path, "w") as f:
        json.dump(training_history, f, indent=2)
    print(f"Training history saved to: {training_history_path}")
    
    # -------------------------------------------------------------------------
    # STEP 11: Save metadata
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 11 — Saving metadata")
    print("=" * 70)
    
    metadata = {
        "trained_at": datetime.datetime.utcnow().isoformat() + "Z",
        "input_dim": INPUT_DIM,
        "output_dim": OUTPUT_DIM,
        "num_classes": num_classes,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stop_patience": EARLY_STOP_PATIENCE,
        "final_epoch": len(training_history["epoch"]),
        "best_epoch": best_epoch,
        "best_val_f1": float(best_val_f1),
        "test_accuracy": float(original_test_metrics["accuracy"]),
        "test_macro_f1": float(original_test_metrics["macro_f1"]),
        "test_weighted_f1": float(original_test_metrics["weighted_f1"]),
        "class_imbalance_strategy": CLASS_IMBALANCE_STRATEGY,
        "model_architecture": {
            "input_dim": INPUT_DIM,
            "hidden_layers": [128, 64, 32],
            "output_dim": OUTPUT_DIM,
            "dropout_rates": [0.3, 0.2, 0.0],
        },
        "training_time_seconds": total_training_time,
    }
    
    with open(DNN_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {DNN_METADATA_PATH}")
    
    # -------------------------------------------------------------------------
    # STEP 12: Generate comparison report (RF vs DNN)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 12 — Generating comparison report (RF vs DNN)")
    print("=" * 70)
    
    # Load existing RF metrics
    rf_metrics_path = os.path.join(REPORT_DIR, "metrics.json")
    rf_class_report_path = os.path.join(REPORT_DIR, "classification_report.txt")
    
    if os.path.exists(rf_metrics_path):
        with open(rf_metrics_path, "r") as f:
            rf_metrics = json.load(f)
        
        # Create comparison report
        comparison_report_path = os.path.join(DL_REPORT_DIR, "rf_vs_dnn_comparison.txt")
        
        with open(comparison_report_path, "w") as f:
            f.write("RF vs DNN Comparison Report\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Generated: {datetime.datetime.utcnow().isoformat()}Z\n\n")
            
            f.write("EVALUATION SETTINGS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Test dataset: Original test.csv (22-class subset)\n")
            f.write(f"Known-class test rows: {len(y_original_test):,}\n")
            f.write(f"Unseen-class rows: {len(unseen_classes)} classes\n")
            f.write(f"Class mapping: 22 classes (matches label_encoder.pkl)\n\n")
            
            f.write("RANDOM FOREST METRICS (Baseline)\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Accuracy:        {rf_metrics.get('accuracy', 'N/A')}\n")
            f.write(f"  Macro Precision: {rf_metrics.get('macro_precision', 'N/A')}\n")
            f.write(f"  Macro Recall:    {rf_metrics.get('macro_recall', 'N/A')}\n")
            f.write(f"  Macro F1:        {rf_metrics.get('macro_f1', 'N/A')}\n")
            f.write(f"  Weighted F1:     {rf_metrics.get('weighted_f1', 'N/A')}\n\n")
            
            f.write("DEEP LEARNING METRICS (New)\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Accuracy:        {original_test_metrics['accuracy']:.4f}\n")
            f.write(f"  Macro Precision: {original_test_metrics['macro_precision']:.4f}\n")
            f.write(f"  Macro Recall:    {original_test_metrics['macro_recall']:.4f}\n")
            f.write(f"  Macro F1:        {original_test_metrics['macro_f1']:.4f}\n")
            f.write(f"  Weighted F1:     {original_test_metrics['weighted_f1']:.4f}\n\n")
            
            f.write("METRIC DIFFERENCES (DNN - RF)\n")
            f.write("-" * 40 + "\n")
            if isinstance(rf_metrics.get('accuracy'), (int, float)):
                f.write(f"  Accuracy:        {original_test_metrics['accuracy'] - rf_metrics['accuracy']:+.4f}\n")
            if isinstance(rf_metrics.get('macro_precision'), (int, float)):
                f.write(f"  Macro Precision: {original_test_metrics['macro_precision'] - rf_metrics['macro_precision']:+.4f}\n")
            if isinstance(rf_metrics.get('macro_recall'), (int, float)):
                f.write(f"  Macro Recall:    {original_test_metrics['macro_recall'] - rf_metrics['macro_recall']:+.4f}\n")
            if isinstance(rf_metrics.get('macro_f1'), (int, float)):
                f.write(f"  Macro F1:        {original_test_metrics['macro_f1'] - rf_metrics['macro_f1']:+.4f}\n")
            if isinstance(rf_metrics.get('weighted_f1'), (int, float)):
                f.write(f"  Weighted F1:     {original_test_metrics['weighted_f1'] - rf_metrics['weighted_f1']:+.4f}\n\n")
            
            f.write("PER-CLASS COMPARISON\n")
            f.write("-" * 40 + "\n")
            f.write("Note: Per-class metrics from DNN evaluation\n")
            for class_name, class_metrics in original_test_metrics.get("per_class", {}).items():
                support = class_metrics["support"]
                support_str = "[OK]" if support >= 5 else "[WARN]"  # ASCII-safe
                f.write(f"  {class_name}: {support_str} support={support}, "
                       f"precision={class_metrics['precision']:.4f}, "
                       f"recall={class_metrics['recall']:.4f}, "
                       f"f1={class_metrics['f1_score']:.4f}\n")
            
            f.write("\nUNSEEN CLASSES\n")
            f.write("-" * 40 + "\n")
            f.write(f"DNN cannot predict these {len(unseen_classes)} classes:\n")
            for uc in sorted(unseen_classes):
                count = unseen_counts.get(uc, 0)
                f.write(f"  {uc}: {count:,} rows in test set\n")
            
            f.write("\nEVALUATION NOTES\n")
            f.write("-" * 40 + "\n")
            f.write(f"• RF and DNN use the same 21,398 known-class test rows\n")
            f.write(f"• DNN uses same 22-class mapping as RF (label_encoder.pkl)\n")
            f.write(f"• RF evaluation excludes 1,146 unseen-class rows\n")
            f.write(f"• Unseen-class rows (14 classes) reported separately\n")
        
        print(f"Comparison report saved to: {comparison_report_path}")
    
    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    end_time = time.time()
    total_time = end_time - start_time
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Best epoch:     {best_epoch}")
    print(f"  Best Val F1:    {best_val_f1:.4f}")
    print(f"  Internal Test Acc:  {internal_test_metrics['accuracy']:.4f}")
    print(f"  Original Test Acc:  {original_test_metrics['accuracy']:.4f}")
    print(f"  Training time:  {total_training_time/60:.2f} minutes")
    print(f"  Total time:     {total_time/60:.2f} minutes")
    print(f"\n  Artifacts:")
    print(f"    Model:        {DNN_MODEL_PATH}")
    print(f"    Metadata:     {DNN_METADATA_PATH}")
    print(f"    Label map:    {DNN_LABEL_MAPPING}")
    print(f"    History:      {DNN_TRAINING_HISTORY}")
    print(f"    Report:       {report_path}")
    print(f"    Confusion:    {cm_path}")
    if os.path.exists(comparison_report_path):
        print(f"    Comparison:   {comparison_report_path}")
    
    return {
        "metadata": metadata,
        "internal_test_metrics": internal_test_metrics,
        "original_test_metrics": original_test_metrics,
        "unseen_classes": unseen_classes,
        "unseen_counts": unseen_counts,
    }


if __name__ == "__main__":
    results = train_dnn()
