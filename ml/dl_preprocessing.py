"""
ml/dl_preprocessing.py
----------------------
Preprocessing pipeline for Deep Learning models on KDD Cup 1999 dataset.

This module handles:
1. Loading and inspecting KDD datasets
2. Fitting preprocessing transformers on training data only
3. Applying identical transformations to validation/test
4. Converting numpy arrays to PyTorch tensors
5. Creating data loaders for efficient batching

NOTE: The DNN uses the SAME 22 classes as the existing Random Forest model.
The 'spy' class is EXCLUDED to match RF's label_encoder.pkl.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset, DataLoader

from .dl_config import (
    RANDOM_SEED, BATCH_SIZE, INPUT_DIM, OUTPUT_DIM,
    TRAIN_SPLIT_RATIO, VAL_SPLIT_RATIO, TEST_SPLIT_RATIO,
    NUM_COLS, CAT_COLS, SCALER_PATH, DNN_LABEL_MAPPING,
    EXCLUDED_CLASSES, DNN_CLASS_NAMES,
)
from .dnn_preprocessor import DNNPreprocessor, save_dnn_preprocessor, DNN_PREPROCESSOR_FILENAME


def load_kdd_data():
    """
    Load KDD Cup 1999 train and test datasets.
    
    Returns:
        train_df, test_df: pandas DataFrames
    """
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    return train_df, test_df


def build_preprocessors(train_df):
    """
    Fit preprocessing transformers on training data only.
    
    Transformers fitted:
    - OrdinalEncoder for categorical columns (for DNN input)
    - StandardScaler for numeric columns
    
    Args:
        train_df: Training DataFrame
        
    Returns:
        dict with fitted transformers
    """
    from sklearn.preprocessing import OrdinalEncoder
    
    # OrdinalEncoder for categorical columns
    ord_enc = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.float64,
    )
    ord_enc.fit(train_df[CAT_COLS])
    
    # StandardScaler fitted on training numeric columns
    scaler = StandardScaler()
    scaler.fit(train_df[NUM_COLS])
    
    return {
        "scaler": scaler,
        "ord_enc": ord_enc,
    }


def get_label_mapping(train_df):
    """
    Create label encoding mapping from training data.
    EXCLUDES 'spy' class to match existing Random Forest model.
    
    Args:
        train_df: Training DataFrame
        
    Returns:
        dict with label_mapping, idx_to_class, class_to_idx
    """
    # Filter out excluded classes (e.g., 'spy')
    filtered_train = train_df[~train_df["labels"].isin(EXCLUDED_CLASSES)].copy()
    
    label_enc = LabelEncoder()
    labels = filtered_train["labels"].astype(str)
    label_enc.fit(labels)
    
    class_to_idx = {name: idx for idx, name in enumerate(label_enc.classes_)}
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    
    print(f"\nLabel mapping created ({len(label_enc.classes_)} classes):")
    for i, class_name in enumerate(label_enc.classes_):
        print(f"  {i}: {class_name}")
    
    return {
        "label_encoder_classes": label_enc.classes_.tolist(),
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
    }


def apply_preprocessing(df, transformers, label_mapping, include_labels=True):
    """
    Apply preprocessing to a dataset.
    
    Args:
        df: DataFrame to preprocess
        transformers: dict with 'scaler', 'ord_enc'
        label_mapping: dict with class mappings
        include_labels: Whether to return labels
        
    Returns:
        X: numpy array of shape (n_samples, n_features)
        y: numpy array of labels (if include_labels=True)
        label_enc: LabelEncoder (if include_labels=True)
    """
    # Encode categorical features first
    ord_enc = transformers["ord_enc"]
    encoded_cats = ord_enc.transform(df[CAT_COLS])
    
    # Scale numeric features
    scaler = transformers["scaler"]
    scaled_nums = scaler.transform(df[NUM_COLS])
    
    # Combine categorical and numeric features
    X = np.hstack([encoded_cats, scaled_nums])
    
    if not include_labels:
        return X
    
    # Encode labels
    label_enc = LabelEncoder()
    label_enc.classes_ = np.array(label_mapping["label_encoder_classes"])
    y = label_enc.transform(df["labels"].astype(str))
    
    return X, y, label_enc


def filter_by_classes(df, label_mapping):
    """
    Filter DataFrame to only include classes in label_mapping.
    Excludes excluded classes like 'spy'.
    
    Args:
        df: DataFrame to filter
        label_mapping: Dict with label_encoder_classes
        
    Returns:
        Filtered DataFrame
    """
    classes_in_mapping = set(label_mapping["label_encoder_classes"])
    filtered = df[df["labels"].isin(classes_in_mapping)].copy()
    
    excluded_count = len(df) - len(filtered)
    if excluded_count > 0:
        print(f"  Excluded {excluded_count} rows with excluded classes")
    
    return filtered


def create_train_val_test_splits(train_df, label_mapping):
    """
    Create train/val/test splits from training data.
    
    Split strategy: 80/10/10 from training data
    Uses stratified splitting where statistically possible (classes with sufficient samples).
    Rare classes (< 5 samples) may not appear in val/test splits.
    
    Args:
        train_df: Training DataFrame
        label_mapping: Dict with label encoding info
        
    Returns:
        dict with X_train, y_train, X_val, y_val, X_test, y_test, label_enc
    """
    # Filter to only classes in label_mapping (excludes 'spy' and other excluded classes)
    filtered_train = filter_by_classes(train_df, label_mapping)
    
    print(f"\nAfter filtering excluded classes:")
    print(f"  Total samples: {len(filtered_train):,}")
    
    # Calculate split sizes (approximately 80/10/10)
    train_size = int(len(filtered_train) * 0.80)
    val_size = int(len(filtered_train) * 0.10)
    test_size = len(filtered_train) - train_size - val_size  # Will be ~10%
    
    print(f"\nSplit sizes:")
    print(f"  Train (80%):  {train_size:,} samples")
    print(f"  Val (10%):    {val_size:,} samples")
    print(f"  Test (10%):   {test_size:,} samples")
    print(f"  Total:        {len(filtered_train):,} samples")
    
    # Analyze class distribution for stratification
    class_counts = filtered_train["labels"].value_counts().sort_index()
    
    print(f"\nClass distribution analysis:")
    print(f"  Total classes: {len(class_counts)}")
    print(f"  Total samples: {len(filtered_train):,}")
    
    # Stratification requires at least 2 samples per class in EACH split
    # We'll stratify on classes with >= 10 samples (to ensure enough for train/val/test)
    # Classes with fewer samples will be added only to training
    stratifiable_classes = class_counts[class_counts >= 10].index.tolist()
    rare_classes = class_counts[(class_counts >= 2) & (class_counts < 10)].index.tolist()
    very_rare_classes = class_counts[class_counts < 2].index.tolist()
    
    print(f"  Stratifiable classes (>=10 samples): {len(stratifiable_classes)}")
    print(f"  Rare classes (2-9 samples): {len(rare_classes)}")
    print(f"  Very rare classes (<2 samples): {len(very_rare_classes)}")
    
    if rare_classes:
        print(f"\n  Rare classes (may not appear in val/test):")
        for rc in rare_classes:
            print(f"    {rc}: {class_counts[rc]} samples")
    
    if very_rare_classes:
        print(f"\n  Very rare classes (will be in train only):")
        for vrc in very_rare_classes:
            print(f"    {vrc}: {class_counts[vrc]} samples")
    
    # Use stratified split for stratifiable classes
    from sklearn.model_selection import train_test_split
    
    # Separate stratifiable and non-stratifiable classes
    stratifiable_df = filtered_train[filtered_train["labels"].isin(stratifiable_classes)].copy()
    rare_df = filtered_train[filtered_train["labels"].isin(rare_classes)].copy()
    very_rare_df = filtered_train[filtered_train["labels"].isin(very_rare_classes)].copy()
    
    print(f"\nStratification breakdown:")
    print(f"  Stratifiable class samples: {len(stratifiable_df):,}")
    print(f"  Rare class samples: {len(rare_df):,}")
    print(f"  Very rare class samples: {len(very_rare_df):,}")
    
    # Split stratifiable classes with stratification
    train_strat, temp_strat = train_test_split(
        stratifiable_df,
        test_size=0.20,  # 80/20 split
        stratify=stratifiable_df["labels"],
        random_state=RANDOM_SEED,
    )
    
    # Split temp into val/test (50/50 each) - but these may have classes with 1 sample
    # So we'll use stratification only if possible
    try:
        val_strat, test_strat = train_test_split(
            temp_strat,
            test_size=0.50,  # 50/50 split of remaining 20%
            stratify=temp_strat["labels"],
            random_state=RANDOM_SEED,
        )
    except ValueError as e:
        # If stratification fails (classes with only 1 sample), use random split
        print(f"\n  Note: Stratification failed for temp split, using random split")
        val_strat, test_strat = train_test_split(
            temp_strat,
            test_size=0.50,
            random_state=RANDOM_SEED,
        )
    
    # Add rare and very rare classes to training only
    train_80 = pd.concat([train_strat, rare_df, very_rare_df], ignore_index=True)
    val_10 = val_strat.copy()
    test_10 = test_strat.copy()
    
    # Shuffle each split
    train_80 = train_80.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    val_10 = val_10.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    test_10 = test_10.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    
    # Verify sizes
    actual_train = len(train_80) / len(filtered_train) * 100
    actual_val = len(val_10) / len(filtered_train) * 100
    actual_test = len(test_10) / len(filtered_train) * 100
    
    print(f"\nActual split percentages:")
    print(f"  Train: {actual_train:.2f}%")
    print(f"  Val:   {actual_val:.2f}%")
    print(f"  Test:  {actual_test:.2f}%")
    
    # Class distribution in splits
    print(f"\nClass distribution in splits:")
    for split_name, split_df in [("train", train_80), ("val", val_10), ("test", test_10)]:
        class_counts_split = split_df["labels"].value_counts().sort_index()
        print(f"  {split_name}: {len(class_counts_split)} classes")
        for class_name, count in class_counts_split.items():
            rare_marker = " [RARE]" if class_name in rare_classes else ""
            print(f"    {class_name}: {count:,}{rare_marker}")
    
    # Apply preprocessing to each split
    transformers = build_preprocessors(train_80)
    
    # Fit and save DNN preprocessor for inference
    dnn_preprocessor, preprocessor_path = fit_and_save_dnn_preprocessor(
        train_80, label_mapping, transformers, output_dir=None
    )
    
    X_train, y_train, label_enc = apply_preprocessing(train_80, transformers, label_mapping)
    X_val, y_val, _ = apply_preprocessing(val_10, transformers, label_mapping)
    X_test, y_test, _ = apply_preprocessing(test_10, transformers, label_mapping)
    
    # Verification assertions
    print(f"\nVerification assertions:")
    print(f"  X_train shape: {X_train.shape} (expected: ({len(train_80)}, {INPUT_DIM}))")
    assert X_train.shape[1] == INPUT_DIM, f"Expected {INPUT_DIM} features, got {X_train.shape[1]}"
    assert X_train.shape[0] == len(y_train), "X_train and y_train length mismatch"
    
    print(f"  X_val shape: {X_val.shape} (expected: ({len(val_10)}, {INPUT_DIM}))")
    assert X_val.shape[1] == INPUT_DIM, f"Expected {INPUT_DIM} features, got {X_val.shape[1]}"
    assert X_val.shape[0] == len(y_val), "X_val and y_val length mismatch"
    
    print(f"  X_test shape: {X_test.shape} (expected: ({len(test_10)}, {INPUT_DIM}))")
    assert X_test.shape[1] == INPUT_DIM, f"Expected {INPUT_DIM} features, got {X_test.shape[1]}"
    assert X_test.shape[0] == len(y_test), "X_test and y_test length mismatch"
    
    # Verify label indices are in valid range
    max_label = max(y_train.max(), y_val.max(), y_test.max())
    min_label = min(y_train.min(), y_val.min(), y_test.min())
    print(f"  Label range: [{min_label}, {max_label}] (expected: [0, {OUTPUT_DIM-1}])")
    assert min_label >= 0, f"Minimum label {min_label} is less than 0"
    assert max_label < OUTPUT_DIM, f"Maximum label {max_label} is >= {OUTPUT_DIM}"
    
    print("  ✓ All assertions passed!")
    
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "label_enc": label_enc,
        "transformers": transformers,
        "train_df": train_80,
        "val_df": val_10,
        "test_df": test_10,
    }


def create_data_loaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size=BATCH_SIZE):
    """
    Create PyTorch DataLoaders for training, validation, and testing.
    
    Args:
        X_train, y_train: Training data arrays
        X_val, y_val: Validation data arrays
        X_test, y_test: Test data arrays
        batch_size: Batch size for loaders
        
    Returns:
        dict with train_loader, val_loader, test_loader
    """
    # Convert to PyTorch tensors
    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    train_labels = torch.tensor(y_train, dtype=torch.long)
    val_tensor = torch.tensor(X_val, dtype=torch.float32)
    val_labels = torch.tensor(y_val, dtype=torch.long)
    test_tensor = torch.tensor(X_test, dtype=torch.float32)
    test_labels = torch.tensor(y_test, dtype=torch.long)
    
    # Create datasets
    train_dataset = TensorDataset(train_tensor, train_labels)
    val_dataset = TensorDataset(val_tensor, val_labels)
    test_dataset = TensorDataset(test_tensor, test_labels)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }


def compute_class_weights(y_train, num_classes):
    """
    Compute class weights for imbalanced classification.
    
    Formula: weight = total_samples / (num_classes * samples_in_class)
    
    Args:
        y_train: Training labels array
        num_classes: Number of output classes
        
    Returns:
        torch.Tensor of shape (num_classes,) with class weights
    """
    from collections import Counter
    
    class_counts = Counter(y_train)
    total_samples = len(y_train)
    
    weights = []
    for i in range(num_classes):
        count = class_counts.get(i, 0)
        if count > 0:
            weight = total_samples / (num_classes * count)
        else:
            weight = 1.0
        weights.append(weight)
    
    # Normalize weights to have mean 1
    weights = np.array(weights)
    weights = weights / np.mean(weights)
    
    return torch.tensor(weights, dtype=torch.float32)


def save_preprocessing_artifacts(transformers, label_mapping, splits, output_dir=None):
    """
    Save preprocessing artifacts for inference.
    
    Args:
        transformers: dict with fitted transformers
        label_mapping: dict with label encoding
        splits: dict with train/val/test splits
        output_dir: Output directory (default: ml/dl_preprocessing/)
    """
    if output_dir is None:
        output_dir = os.path.dirname(__file__)
    
    # Save label mapping
    label_path = os.path.join(output_dir, "dnn_label_mapping.json")
    with open(label_path, "w") as f:
        json.dump(label_mapping, f, indent=2)
    
    # Save scaler statistics (legacy, for compatibility)
    scaler = transformers["scaler"]
    scaler_stats = {
        "mean": scaler.mean_.tolist(),
        "var": scaler.var_.tolist(),
        "scale": scaler.scale_.tolist(),
        "n_features": scaler.n_features_in_,
    }
    scaler_path = os.path.join(output_dir, "dnn_scaler_stats.json")
    with open(scaler_path, "w") as f:
        json.dump(scaler_stats, f, indent=2)
    
    # Save split sizes for reference
    split_sizes = {
        "train": len(splits["X_train"]),
        "val": len(splits["X_val"]),
        "test": len(splits["X_test"]),
    }
    splits_path = os.path.join(output_dir, "dnn_split_sizes.json")
    with open(splits_path, "w") as f:
        json.dump(split_sizes, f, indent=2)
    
    print(f"Preprocessing artifacts saved to {output_dir}")
    return {
        "label_mapping": label_path,
        "scaler_stats": scaler_path,
        "split_sizes": splits_path,
    }


def fit_and_save_dnn_preprocessor(train_df, label_mapping, transformers, output_dir=None):
    """
    Fit a DNNPreprocessor and save it to backend/models/.
    
    This creates a single artifact containing:
    - Fitted OrdinalEncoder with all category mappings
    - Fitted StandardScaler with mean/var/scale
    - Feature ordering information
    
    Args:
        train_df: Training DataFrame (used for fitting)
        label_mapping: Dict with label encoding info
        transformers: Dict with fitted 'scaler' and 'ord_enc'
        output_dir: Output directory (default: backend/models)
        
    Returns:
        tuple: (preprocessor_instance, saved_file_path)
    """
    if output_dir is None:
        from .dl_config import MODEL_DIR
        output_dir = MODEL_DIR
    
    # Create DNNPreprocessor and fit it
    preprocessor = DNNPreprocessor()
    preprocessor.fit(train_df)
    
    # Save it
    filepath = save_dnn_preprocessor(preprocessor, output_dir)
    
    return preprocessor, filepath


def apply_dnn_preprocessing(df, transformers, label_mapping, include_labels=True):
    """
    Apply DNN preprocessing to a dataset.
    This is an alias for apply_preprocessing for clarity.
    
    Args:
        df: DataFrame to preprocess
        transformers: dict with 'scaler', 'ord_enc'
        label_mapping: dict with class mappings
        include_labels: Whether to return labels
        
    Returns:
        X: numpy array of shape (n_samples, n_features)
        y: numpy array of labels (if include_labels=True)
        label_enc: LabelEncoder (if include_labels=True)
    """
    return apply_preprocessing(df, transformers, label_mapping, include_labels)


def evaluate_on_original_test(transformers, label_mapping):
    """
    Evaluate DNN on the original test.csv.
    
    This function:
    1. Loads original test.csv
    2. Selects only the 22 classes in label_mapping
    3. Applies preprocessing fitted on training data
    4. Returns data ready for evaluation
    
    Returns:
        dict with X_test, y_test, test_df, unseen_df, unseen_counts
    """
    print("\n" + "=" * 70)
    print("EVALUATION: Original test.csv (22 classes)")
    print("=" * 70)
    
    # Load original test.csv
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    test_path = os.path.join(data_dir, "test.csv")
    test_df = pd.read_csv(test_path)
    
    print(f"\nOriginal test.csv: {len(test_df):,} rows, {len(test_df.columns)-1} features")
    
    # Get 22 classes from label mapping
    classes_in_mapping = set(label_mapping["label_encoder_classes"])
    
    # Filter to only 22 known classes
    test_known = test_df[test_df["labels"].isin(classes_in_mapping)].copy()
    test_unseen = test_df[~test_df["labels"].isin(classes_in_mapping)].copy()
    
    print(f"\n22-class test rows: {len(test_known):,}")
    print(f"Unseen class rows:  {len(test_unseen):,}")
    
    # Check unseen classes
    unseen_classes = sorted(set(test_unseen["labels"].unique()))
    print(f"\nUnseen classes ({len(unseen_classes)}):")
    unseen_counts = test_unseen["labels"].value_counts().sort_index()
    for class_name, count in unseen_counts.items():
        print(f"  {class_name}: {count:,}")
    
    # Apply preprocessing
    X_test, y_test, label_enc = apply_dnn_preprocessing(test_known, transformers, label_mapping)
    
    print(f"\nPreprocessed test set:")
    print(f"  X_test shape: {X_test.shape} (features: {X_test.shape[1]})")
    print(f"  y_test shape: {y_test.shape}")
    print(f"  Unique labels: {len(set(y_test))}")
    print(f"  Label range: [{y_test.min()}, {y_test.max()}]")
    
    # Verify label indices
    assert X_test.shape[1] == INPUT_DIM, f"Expected {INPUT_DIM} features, got {X_test.shape[1]}"
    assert y_test.min() >= 0, f"Minimum label {y_test.min()} < 0"
    assert y_test.max() < OUTPUT_DIM, f"Maximum label {y_test.max()} >= {OUTPUT_DIM}"
    assert len(set(y_test)) == len(classes_in_mapping), "Label set mismatch"
    
    print("  ✓ All assertions passed!")
    
    return {
        "X_test": X_test,
        "y_test": y_test,
        "test_df": test_known,
        "unseen_df": test_unseen,
        "unseen_counts": unseen_counts,
        "unseen_classes": unseen_classes,
        "transformers": transformers,
        "label_mapping": label_mapping,
    }


def verify_preprocessing(train_df, label_mapping):
    """
    Verify preprocessing pipeline works correctly.
    
    Args:
        train_df: Training DataFrame
        label_mapping: Dict with label encoding
        
    Returns:
        dict with verification results
    """
    print("=" * 60)
    print("VERIFICATION: Preprocessing Pipeline")
    print("=" * 60)
    
    # Step 1: Build transformers
    transformers = build_preprocessors(train_df)
    print("\n✓ Transformers built successfully")
    
    # Step 2: Create splits
    splits = create_train_val_test_splits(train_df, label_mapping)
    print("✓ Train/val/test splits created")
    
    # Step 3: Create data loaders
    loaders = create_data_loaders(
        splits["X_train"],
        splits["y_train"],
        splits["X_val"],
        splits["X_test"],
    )
    print("✓ Data loaders created")
    
    # Step 4: Verify one batch
    for batch in loaders["train_loader"]:
        X_batch, y_batch = batch
        print(f"\nBatch verification:")
        print(f"  X_batch shape: {X_batch.shape}")
        print(f"  X_batch dtype: {X_batch.dtype}")
        print(f"  y_batch shape: {y_batch.shape}")
        print(f"  y_batch dtype: {y_batch.dtype}")
        print(f"  X_batch range: [{X_batch.min():.4f}, {X_batch.max():.4f}]")
        break
    
    # Step 5: Verify class weights
    weights = compute_class_weights(splits["y_train"], OUTPUT_DIM)
    print(f"\n✓ Class weights computed:")
    print(f"  Min weight: {weights.min():.4f}")
    print(f"  Max weight: {weights.max():.4f}")
    print(f"  Mean weight: {weights.mean():.4f}")
    
    # Step 6: Verify label indices
    print(f"\n✓ Label index verification:")
    print(f"  Output dimension: {OUTPUT_DIM}")
    print(f"  Valid range: [0, {OUTPUT_DIM-1}]")
    print(f"  Train labels: [{splits['y_train'].min()}, {splits['y_train'].max()}]")
    print(f"  Val labels:   [{splits['y_val'].min()}, {splits['y_val'].max()}]")
    print(f"  Test labels:  [{splits['y_test'].min()}, {splits['y_test'].max()}]")
    
    assert splits["y_train"].min() >= 0
    assert splits["y_train"].max() < OUTPUT_DIM
    assert splits["y_val"].min() >= 0
    assert splits["y_val"].max() < OUTPUT_DIM
    assert splits["y_test"].min() >= 0
    assert splits["y_test"].max() < OUTPUT_DIM
    print("  ✓ All label indices in valid range!")
    
    return {
        "success": True,
        "splits": splits,
        "loaders": loaders,
        "weights": weights,
        "transformers": transformers,
        "label_mapping": label_mapping,
    }


def verify_original_test_evaluation(train_df, label_mapping):
    """
    Verify original test.csv evaluation pipeline.
    
    Args:
        train_df: Training DataFrame
        label_mapping: Dict with label encoding
        
    Returns:
        dict with verification results
    """
    print("\n" + "=" * 70)
    print("VERIFICATION: Original Test Evaluation Pipeline")
    print("=" * 70)
    
    # Build transformers on training data only
    transformers = build_preprocessors(train_df)
    print("\n✓ Transformers fitted on training data only")
    
    # Evaluate on original test
    result = evaluate_on_original_test(transformers, label_mapping)
    
    # Verify counts
    expected_known = len(label_mapping["label_encoder_classes"])  # 22 classes
    expected_unseen = 14  # 14 unseen classes
    
    print(f"\n✓ Original test evaluation verified:")
    print(f"  Known classes in test: {len(set(result['test_df']['labels']))}")
    print(f"  Unseen classes: {len(result['unseen_classes'])}")
    print(f"  Known rows: {len(result['X_test']):,}")
    print(f"  Unseen rows: {len(result['unseen_df']):,}")
    
    # Verify label mapping matches
    assert len(label_mapping["label_encoder_classes"]) == 22, "Expected 22 classes"
    assert result["X_test"].shape[1] == INPUT_DIM, f"Expected {INPUT_DIM} features"
    
    return result


if __name__ == "__main__":
    # Load data
    train_df, test_df = load_kdd_data()
    print(f"Loaded train: {len(train_df):,} rows, test: {len(test_df):,} rows")
    
    # Get label mapping
    label_mapping = get_label_mapping(train_df)
    print(f"\nLabel mapping: {len(label_mapping['class_to_idx'])} classes")
    
    # Run verification
    result = verify_preprocessing(train_df, label_mapping)
    
    # Run original test evaluation verification
    test_result = verify_original_test_evaluation(train_df, label_mapping)
    
    if result["success"]:
        print("\n" + "=" * 60)
        print("PREPROCESSING PIPELINE VERIFIED SUCCESSFULLY")
        print("=" * 60)
    else:
        print("\nVERIFICATION FAILED")
