"""
Inspect CIC-IDS2017 dataset for data quality issues.
"""

import zipfile
import pandas as pd
import numpy as np
from collections import Counter

def inspect():
    print('CIC-IDS2017 Data Quality Check')
    print('=' * 60)
    
    with zipfile.ZipFile('ml/data/New Data/archive.zip', 'r') as z:
        for entry in sorted(z.infolist(), key=lambda x: x.filename):
            if entry.filename.endswith('.csv'):
                with z.open(entry) as f:
                    df = pd.read_csv(f, nrows=10000)  # sample for speed
                    label_col = [c for c in df.columns if 'label' in c.lower()][0]
                    
                    nan_count = df.isnull().sum().sum()
                    inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
                    dup_rows = df.duplicated().sum()
                    
                    print(f'{entry.filename}:')
                    print(f'  NaN values: {nan_count:,}')
                    print(f'  Infinite values: {inf_count:,}')
                    print(f'  Exact duplicate rows: {dup_rows:,}')
                    
                    # Check for duplicate column names (after normalization)
                    normalized = [c.lower().strip().replace(' ', '_') for c in df.columns]
                    unique_normalized = set(normalized)
                    if len(normalized) != len(unique_normalized):
                        print(f'  WARNING: Column name collisions after normalization')
                        counts = Counter(normalized)
                        for name, cnt in counts.items():
                            if cnt > 1:
                                print(f'    "{name}" appears {cnt} times')
                    else:
                        print(f'  Column names: unique after normalization')
                    print()

if __name__ == '__main__':
    inspect()
