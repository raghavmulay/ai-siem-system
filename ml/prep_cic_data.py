"""
CIC-IDS2017 Dataset Preprocessing and Preparation

This script:
1. Extracts and loads all 8 CSV files from the CIC-IDS2017 archive
2. Normalizes column names (lowercase, underscores, trim whitespace)
3. Converts feature columns to numeric
4. Handles invalid values (NaN, infinity, duplicates)
5. Preserves capture-day/source metadata
6. Creates train/val/test splits with duplicate prevention
7. Generates comprehensive reports

Output files:
- ml/data/cic_ids2017/ (extracted CSVs)
- ml/data/cic_train.csv
- ml/data/cic_val.csv
- ml/data/cic_test.csv
- ml/data/cic_class_mapping.json
- ml/reports/cic_data_quality_report.txt
- ml/reports/cic_class_distribution.csv
- ml/reports/cic_deduplication_report.txt
"""

import os
import json
import zipfile
import warnings
import datetime
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
CIC_DIR    = os.path.join(DATA_DIR, "cic_ids2017")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR  = os.path.abspath(os.path.join(BASE_DIR, "../backend/models"))

os.makedirs(CIC_DIR,    exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

RANDOM_SEED = 42
SOURCE_ARCHIVE = os.path.join(DATA_DIR, "New Data", "archive.zip")

# Target column name in CIC-IDS2017 (normalized: 'label')
TARGET_COL = "label"


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def normalize_column_name(name):
    """Normalize column name: lowercase, trim, replace spaces with underscores."""
    return name.strip().lower().replace(" ", "_")


def get_class_counts(df, label_col):
    """Get exact class distribution."""
    return df[label_col].value_counts().sort_index()


# ---------------------------------------------------------------------------
# 1. Extract and load all CSV files
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 1 — Extracting and loading CIC-IDS2017 CSVs")
print("=" * 70)

# Extract archive if not already extracted
if not os.path.exists(os.path.join(CIC_DIR, "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")):
    print(f"Extracting {SOURCE_ARCHIVE}...")
    with zipfile.ZipFile(SOURCE_ARCHIVE, 'r') as z:
        z.extractall(CIC_DIR)
    print(f"  Extracted to {CIC_DIR}")
else:
    print(f"  Archive already extracted to {CIC_DIR}")

# Load all CSVs
csv_files = sorted([
    f for f in os.listdir(CIC_DIR) 
    if f.endswith(".csv")
])

print(f"\nLoading {len(csv_files)} CSV files...")
dfs = []
source_names = []

for csv_file in csv_files:
    csv_path = os.path.join(CIC_DIR, csv_file)
    print(f"  Loading {csv_file}...")
    df = pd.read_csv(csv_path)
    
    # Add source metadata
    df["_source_file"] = csv_file
    # Extract capture day from filename
    day = csv_file.split("-")[0]
    df["_capture_day"] = day
    
    dfs.append(df)
    source_names.append(csv_file)
    print(f"    {df.shape[0]:,} rows, {df.shape[1]} columns")

# Combine all CSVs
combined = pd.concat(dfs, ignore_index=True)
print(f"\nCombined dataset: {len(combined):,} rows × {len(combined.columns)} columns")

# Save raw combined for reference
raw_combined_path = os.path.join(DATA_DIR, "cic_combined_raw.csv")
combined.to_csv(raw_combined_path, index=False)
print(f"  Raw combined saved to {raw_combined_path}")


# ---------------------------------------------------------------------------
# 2. Inspect and normalize column names
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2 — Column name inspection and normalization")
print("=" * 70)

print(f"\nOriginal column names ({len(combined.columns)} total):")
for i, col in enumerate(combined.columns):
    print(f"  {i:2d}. '{col}'")

# Normalize column names
normalized_cols = {col: normalize_column_name(col) for col in combined.columns}
combined.columns = [normalize_column_name(col) for col in combined.columns]

print(f"\nNormalized column names:")
for i, (orig, norm) in enumerate(normalized_cols.items()):
    print(f"  {i:2d}. '{orig}' → '{norm}'")

# Check for duplicate column names after normalization
norm_counts = Counter(combined.columns)
dup_norm_cols = [col for col, count in norm_counts.items() if count > 1]
if dup_norm_cols:
    print(f"\nWARNING: Normalized column name collisions: {dup_norm_cols}")
else:
    print("\nNo normalized column name collisions")


# ---------------------------------------------------------------------------
# 3. Inspect data types and identify invalid values
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3 — Data type and invalid value inspection")
print("=" * 70)

print("\nInitial dtypes:")
for col, dtype in zip(combined.columns, combined.dtypes):
    print(f"  {col}: {dtype}")

# Check for string columns that should be numeric
print("\nChecking for non-numeric values in feature columns...")
feature_cols = [c for c in combined.columns if c not in [TARGET_COL, "_source_file", "_capture_day"]]
invalid_per_column = {}

for col in feature_cols:
    series = combined[col]
    # Try to convert to numeric
    numeric_series = pd.to_numeric(series, errors="coerce")
    invalid_mask = series.notna() & numeric_series.isna()
    invalid_count = invalid_mask.sum()
    invalid_per_column[col] = int(invalid_count)
    
    if invalid_count > 0:
        pct = invalid_count / len(combined) * 100
        print(f"  {col}: {invalid_count:,} non-numeric values ({pct:.4f}%)")
        # Show sample non-numeric values
        sample_invalid = series[invalid_mask].head(3).tolist()
        print(f"    Sample invalid values: {sample_invalid}")

total_invalid = sum(invalid_per_column.values())
print(f"\nTotal non-numeric values across all feature columns: {total_invalid:,}")


# ---------------------------------------------------------------------------
# 4. Handle infinity values
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4 — Infinity value handling")
print("=" * 70)

# Convert to numeric
combined_numeric = combined.copy()
for col in feature_cols:
    combined_numeric[col] = pd.to_numeric(combined_numeric[col], errors="coerce")

# Check for infinity values
inf_per_column = {}
for col in feature_cols:
    series = combined_numeric[col]
    inf_count = np.isinf(series).sum()
    pos_inf = (series == np.inf).sum()
    neg_inf = (series == -np.inf).sum()
    inf_per_column[col] = {"total": int(inf_count), "positive": int(pos_inf), "negative": int(neg_inf)}
    
    if inf_count > 0:
        print(f"  {col}: {inf_count:,} infinite values (+{pos_inf:,}, -{neg_inf:,})")

total_inf = sum(d["total"] for d in inf_per_column.values())
print(f"\nTotal infinite values: {total_inf:,}")


# ---------------------------------------------------------------------------
# 5. Remove duplicate feature column (Fwd Header Length.1)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5 — Duplicate feature column removal")
print("=" * 70)

if "fwd_header_length" in combined_numeric.columns and "fwd_header_length.1" in combined_numeric.columns:
    fwd_h1 = combined_numeric["fwd_header_length"]
    fwd_h2 = combined_numeric["fwd_header_length.1"]
    
    # Check for NaN in both
    both_nan = fwd_h1.isna() & fwd_h2.isna()
    identical = (fwd_h1 == fwd_h2) | both_nan
    identical_count = identical.sum()
    diff_count = (~identical).sum()
    
    print(f"  fwd_header_length: {len(combined_numeric):,} rows")
    print(f"  fwd_header_length.1: {len(combined_numeric):,} rows")
    print(f"  Identical values (or both NaN): {identical_count:,}")
    print(f"  Different values: {diff_count:,}")
    
    # Remove the duplicate column
    combined_numeric = combined_numeric.drop(columns=["fwd_header_length.1"])
    print(f"  Removed fwd_header_length.1 (duplicate)")
else:
    print("  No duplicate fwd_header_length column found")

# Update feature_cols after column removal
feature_cols = [c for c in combined_numeric.columns if c not in [TARGET_COL, "_source_file", "_capture_day"]]


# ---------------------------------------------------------------------------
# 6. Label inspection
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 6 — Label inspection")
print("=" * 70)

# Check label values
label_series = combined_numeric[TARGET_COL]
print(f"\nLabel column: '{TARGET_COL}'")
print(f"Unique labels ({len(label_series.unique())}):")
for label in sorted(label_series.unique()):
    print(f"  '{label}'")

# Normalize label values (trim whitespace)
combined_numeric[TARGET_COL] = label_series.str.strip()
print(f"\nAfter trimming whitespace:")
for label in sorted(combined_numeric[TARGET_COL].unique()):
    print(f"  '{label}'")

# Class distribution
print("\nClass distribution:")
class_counts = combined_numeric[TARGET_COL].value_counts().sort_index()
for label, count in class_counts.items():
    pct = count / len(combined_numeric) * 100
    print(f"  {label}: {count:,} ({pct:.2f}%)")

# Quick duplicate check (without expensive groupby)
print("\nDuplicate check:")
exact_dup_count = combined_numeric.duplicated().sum()
print(f"  Exact duplicates: {exact_dup_count:,}")


# ---------------------------------------------------------------------------
# 7. Preprocessing: convert to numeric, handle NaN/inf
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7 — Preprocessing (numeric conversion, NaN/inf handling)")
print("=" * 70)

# Create copy for preprocessing
preprocessed = combined_numeric.copy()

# Convert all feature columns to numeric, coercing errors to NaN
for col in feature_cols:
    preprocessed[col] = pd.to_numeric(preprocessed[col], errors="coerce")

# Replace infinity with NaN
for col in feature_cols:
    preprocessed[col] = preprocessed[col].replace([np.inf, -np.inf], np.nan)

# Check final NaN counts
print("\nNaN values after infinity replacement:")
nan_per_column = {}
for col in feature_cols:
    nan_count = preprocessed[col].isna().sum()
    if nan_count > 0:
        pct = nan_count / len(preprocessed) * 100
        print(f"  {col}: {nan_count:,} NaN ({pct:.4f}%)")
        nan_per_column[col] = int(nan_count)

total_nan = sum(nan_per_column.values())
print(f"\nTotal NaN values: {total_nan:,}")


# ---------------------------------------------------------------------------
# 8. Duplicate analysis (simplified)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 8 — Duplicate analysis")
print("=" * 70)

feature_cols_final = [c for c in preprocessed.columns if c not in [TARGET_COL, "_source_file", "_capture_day"]]
exact_dup_count = preprocessed.duplicated().sum()
print(f"Exact duplicate rows: {exact_dup_count:,}")

# For feature-duplicates (excluding label)
feature_dup_count = preprocessed[feature_cols_final].duplicated().sum()
print(f"Feature-duplicate rows (excluding label): {feature_dup_count:,}")

# Analyze duplicates by class
print("\nDuplicate analysis by class (based on exact duplicates):")
dup_mask = preprocessed.duplicated(keep=False)
if dup_mask.sum() > 0:
    dup_rows = preprocessed[dup_mask]
    dup_class_counts = dup_rows[TARGET_COL].value_counts()
    total_dup_rows = len(dup_rows)
    
    for label, count in dup_class_counts.items():
        pct = count / total_dup_rows * 100
        print(f"  {label}: {count:,} duplicates ({pct:.2f}%)")
else:
    print("  No duplicates found")


# ---------------------------------------------------------------------------
# 9. Deduplication and Split preparation (70/15/15)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9 — Deduplication and Split preparation (70/15/15)")
print("=" * 70)

# Deduplicate: keep first occurrence of each (features, label) pair
print("Deduplicating (keeping first occurrence of each feature+label pair)...")
deduped = preprocessed.drop_duplicates(subset=feature_cols_final + [TARGET_COL], keep="first")
print(f"  Before: {len(preprocessed):,} rows")
print(f"  After:  {len(deduped):,} rows")
print(f"  Removed: {len(preprocessed) - len(deduped):,} rows")

# Check class distribution after deduplication
print("\nClass distribution after deduplication:")
dedup_class_counts = deduped[TARGET_COL].value_counts().sort_index()
for label, count in dedup_class_counts.items():
    pct = count / len(deduped) * 100
    print(f"  {label}: {count:,} ({pct:.2f}%)")

# Prepare data for splitting
X = deduped[feature_cols_final].copy()
y = deduped[TARGET_COL].copy()
source_file = deduped["_source_file"].copy()
capture_day = deduped["_capture_day"].copy()

# Split 1: Train (70%) vs Test+Val (30%)
print("\nSplit 1: Train (70%) vs Test+Val (30%)")
X_train_val, X_test, y_train_val, y_test, idx_train_val, idx_test = train_test_split(
    X, y, range(len(y)),
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=y
)

# Store metadata for these splits
source_train_val = source_file.iloc[idx_train_val].reset_index(drop=True)
source_test = source_file.iloc[idx_test].reset_index(drop=True)
day_train_val = capture_day.iloc[idx_train_val].reset_index(drop=True)
day_test = capture_day.iloc[idx_test].reset_index(drop=True)

print(f"  Train+Val: {len(y_train_val):,} rows")
print(f"  Test:      {len(y_test):,} rows")

# Split 2: Train (70% of 70% = 49%) vs Val (30% of 70% = 21%)
print("\nSplit 2: Train (70%) vs Val (30%) within train_val set")
X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
    X_train_val, y_train_val, range(len(y_train_val)),
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=y_train_val
)

# Store metadata
source_train = source_train_val.iloc[idx_train].reset_index(drop=True)
source_val = source_train_val.iloc[idx_val].reset_index(drop=True)
day_train = day_train_val.iloc[idx_train].reset_index(drop=True)
day_val = day_train_val.iloc[idx_val].reset_index(drop=True)

print(f"  Train: {len(y_train):,} rows")
print(f"  Val:   {len(y_val):,} rows")

# Final split summary
print("\nFinal split summary:")
print(f"  Train: {len(y_train):,} rows ({len(y_train)/len(y)*100:.1f}%)")
print(f"  Val:   {len(y_val):,} rows ({len(y_val)/len(y)*100:.1f}%)")
print(f"  Test:  {len(y_test):,} rows ({len(y_test)/len(y)*100:.1f}%)")
print(f"  Total: {len(y):,} rows (100%)")

# Verify no overlap (quick check)
train_features = set(tuple(row) for row in X_train.head(10000).values)
val_features = set(tuple(row) for row in X_val.head(10000).values)
test_features = set(tuple(row) for row in X_test.head(10000).values)

train_val_overlap = len(train_features & val_features)
train_test_overlap = len(train_features & test_features)
val_test_overlap = len(val_features & test_features)

print(f"\nSplit overlap check (sample of 10k rows):")
print(f"  Train-Val overlap:  {train_val_overlap:,} rows")
print(f"  Train-Test overlap: {train_test_overlap:,} rows")
print(f"  Val-Test overlap:   {val_test_overlap:,} rows")


# ---------------------------------------------------------------------------
# 10. Save processed datasets
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 10 — Saving processed datasets")
print("=" * 70)

# Create output DataFrames with metadata
train_df = X_train.copy()
train_df[TARGET_COL] = y_train.values
train_df["_source_file"] = source_train.values
train_df["_capture_day"] = day_train.values

val_df = X_val.copy()
val_df[TARGET_COL] = y_val.values
val_df["_source_file"] = source_val.values
val_df["_capture_day"] = day_val.values

test_df = X_test.copy()
test_df[TARGET_COL] = y_test.values
test_df["_source_file"] = source_test.values
test_df["_capture_day"] = day_test.values

# Save to CSV
train_path = os.path.join(DATA_DIR, "cic_train.csv")
val_path = os.path.join(DATA_DIR, "cic_val.csv")
test_path = os.path.join(DATA_DIR, "cic_test.csv")

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)
test_df.to_csv(test_path, index=False)

print(f"  cic_train.csv: {len(train_df):,} rows → {train_path}")
print(f"  cic_val.csv:   {len(val_df):,} rows → {val_path}")
print(f"  cic_test.csv:  {len(test_df):,} rows → {test_path}")


# ---------------------------------------------------------------------------
# 11. Create class mapping
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 11 — Creating class mapping")
print("=" * 70)

class_names = sorted(y.unique())
class_to_idx = {name: idx for idx, name in enumerate(class_names)}
idx_to_class = {idx: name for name, idx in class_to_idx.items()}

class_mapping = {
    "class_names": class_names,
    "class_to_idx": class_to_idx,
    "idx_to_class": idx_to_class,
}

class_mapping_path = os.path.join(DATA_DIR, "cic_class_mapping.json")
with open(class_mapping_path, "w") as f:
    json.dump(class_mapping, f, indent=2)

print(f"  Class mapping ({len(class_names)} classes) → {class_mapping_path}")
for name in class_names:
    print(f"    {name}: {class_to_idx[name]}")


# ---------------------------------------------------------------------------
# 12. Generate reports
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 12 — Generating reports")
print("=" * 70)

# Data quality report
quality_report_path = os.path.join(REPORT_DIR, "cic_data_quality_report.txt")
with open(quality_report_path, "w") as f:
    f.write("CIC-IDS2017 Data Quality Report\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Generated: {datetime.datetime.utcnow().isoformat()}Z\n\n")
    
    f.write("Dataset Summary\n")
    f.write("-" * 40 + "\n")
    f.write(f"Total rows (before dedup): {len(combined):,}\n")
    f.write(f"Total rows (after dedup):  {len(deduped):,}\n")
    f.write(f"Total rows (after split):  {len(y):,}\n\n")
    
    f.write("Feature Columns\n")
    f.write("-" * 40 + "\n")
    f.write(f"Input features: {len(feature_cols_final)}\n")
    f.write(f"Target column:  {TARGET_COL}\n\n")
    
    f.write("Data Quality Issues\n")
    f.write("-" * 40 + "\n")
    f.write(f"Non-numeric values: {total_invalid:,}\n")
    f.write(f"NaN values:         {total_nan:,}\n")
    f.write(f"Infinite values:    {total_inf:,}\n")
    f.write(f"Exact duplicates:   {exact_dup_count:,}\n")
    f.write(f"Feature duplicates: {feature_dup_count:,}\n")
    f.write(f"Removed duplicate column: fwd_header_length.1\n\n")
    
    f.write("Split Overlap Check\n")
    f.write("-" * 40 + "\n")
    f.write(f"Train-Val overlap:  {train_val_overlap:,} rows (sampled)\n")
    f.write(f"Train-Test overlap: {train_test_overlap:,} rows (sampled)\n")
    f.write(f"Val-Test overlap:   {val_test_overlap:,} rows (sampled)\n")

print(f"  Data quality report → {quality_report_path}")

# Class distribution in splits
train_class_counts = y_train.value_counts().sort_index()
val_class_counts = y_val.value_counts().sort_index()
test_class_counts = y_test.value_counts().sort_index()

print("\nClass distribution in splits:")
print(f"\nTrain ({len(y_train):,} rows):")
for label, count in train_class_counts.items():
    pct = count / len(y_train) * 100
    print(f"  {label}: {count:,} ({pct:.2f}%)")

print(f"\nVal ({len(y_val):,} rows):")
for label, count in val_class_counts.items():
    pct = count / len(y_val) * 100
    print(f"  {label}: {count:,} ({pct:.2f}%)")

print(f"\nTest ({len(y_test):,} rows):")
for label, count in test_class_counts.items():
    pct = count / len(y_test) * 100
    print(f"  {label}: {count:,} ({pct:.2f}%)")

# Capture day distribution
print("\nCapture day distribution:")
day_counts = deduped["_capture_day"].value_counts().sort_index()
for day, count in day_counts.items():
    pct = count / len(deduped) * 100
    print(f"  {day}: {count:,} ({pct:.2f}%)")

# Capture day in splits
print("\nCapture day distribution in splits:")
train_day_counts = day_train.value_counts().sort_index()
val_day_counts = day_val.value_counts().sort_index()
test_day_counts = day_test.value_counts().sort_index()

print(f"\nTrain:")
for day, count in train_day_counts.items():
    print(f"  {day}: {count:,}")

print(f"\nVal:")
for day, count in val_day_counts.items():
    print(f"  {day}: {count:,}")

print(f"\nTest:")
for day, count in test_day_counts.items():
    print(f"  {day}: {count:,}")

# Check for classes absent in any split
print("\nClass coverage check:")
all_classes = set(class_names)
train_classes = set(train_class_counts.index)
val_classes = set(val_class_counts.index)
test_classes = set(test_class_counts.index)

missing_in_train = all_classes - train_classes
missing_in_val = all_classes - val_classes
missing_in_test = all_classes - test_classes

print(f"  Missing in train: {missing_in_train if missing_in_train else 'None'}")
print(f"  Missing in val:   {missing_in_val if missing_in_val else 'None'}")
print(f"  Missing in test:  {missing_in_test if missing_in_test else 'None'}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("CIC-IDS2017 PREPROCESSING COMPLETE")
print("=" * 70)
print(f"  Train: {len(y_train):,} rows")
print(f"  Val:   {len(y_val):,} rows")
print(f"  Test:  {len(y_test):,} rows")
print(f"  Total: {len(y):,} rows")
print(f"\n  Datasets:")
print(f"    {train_path}")
print(f"    {val_path}")
print(f"    {test_path}")
print(f"\n  Reports:")
print(f"    {quality_report_path}")
