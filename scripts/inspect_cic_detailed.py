"""
Detailed CIC-IDS2017 data quality inspection.
"""

import zipfile
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

def main():
    print('CIC-IDS2017 Full-Dataset Inspection')
    print('=' * 70)
    
    with zipfile.ZipFile('ml/data/New Data/archive.zip', 'r') as z:
        all_dfs = {}
        column_stats = defaultdict(lambda: {
            'string_values': 0,
            'numeric_values': 0,
            'nan_values': 0,
            'inf_values': 0,
            'neg_inf_values': 0,
            'invalid_count': 0
        })
        
        # Load all CSVs and inspect
        for entry in sorted(z.infolist(), key=lambda x: x.filename):
            if entry.filename.endswith('.csv'):
                print(f'\nFile: {entry.filename}')
                with z.open(entry) as f:
                    df = pd.read_csv(f)
                    all_dfs[entry.filename] = df
                    print(f'  Rows: {len(df):,}')
                    print(f'  Columns: {len(df.columns)}')
                    
                    # Check each column for data types
                    for col in df.columns:
                        if col == ' Label':  # Skip label
                            continue
                        
                        series = df[col]
                        is_numeric = pd.to_numeric(series, errors='coerce')
                        
                        string_count = series[series.notna() & pd.isna(is_numeric)].count()
                        nan_count = series.isna().sum()
                        inf_count = np.isinf(series.replace([np.inf, -np.inf], np.nan)).sum() if string_count == 0 else 0
                        
                        column_stats[col]['string_values'] += string_count
                        column_stats[col]['nan_values'] += nan_count
                        column_stats[col]['inf_values'] += inf_count
        
        print('\n' + '=' * 70)
        print('Column Data Quality Summary')
        print('=' * 70)
        for col, stats in sorted(column_stats.items(), key=lambda x: x[1]['string_values'], reverse=True):
            if stats['string_values'] > 0 or stats['nan_values'] > 0 or stats['inf_values'] > 0:
                print(f'{col}:')
                print(f'  String values: {stats["string_values"]:,}')
                print(f'  NaN values: {stats["nan_values"]:,}')
                print(f'  Inf values: {stats["inf_values"]:,}')

if __name__ == '__main__':
    main()
