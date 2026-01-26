"""
Debug utilities for inspecting features and leakage.
"""
import pandas as pd
import numpy as np
from tennis.features.builders import get_feature_columns

def inspect_features():
    print("Loading features...")
    try:
        df = pd.read_parquet('data/processed/features.parquet')
    except Exception as e:
        print(f"Error loading features: {e}")
        return
    
    strict_cols = get_feature_columns(df, strict=True)
    print(f"Strict features: {len(strict_cols)}")
    
    if 'y' not in df.columns:
        print("Target 'y' not found in dataframe")
        return

    # Check y distribution
    y_mean = df['y'].mean()
    print(f"Target y mean: {y_mean:.4f} (Baseline accuracy: {max(y_mean, 1-y_mean):.4f})")
    
    # Check correlations
    print("\nFeature Correlations with y:")
    corrs = []
    for col in strict_cols:
        try:
            if df[col].nunique() <= 1:
                continue
            c = df[col].corr(df['y'])
            if pd.notna(c):
                corrs.append((col, c))
        except:
            pass
            
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    
    for col, c in corrs[:15]:
        print(f"  {col:<25} {c:.4f}")
        
    # Check if any feature is suspiciously predictive (simple threshold)
    print("\nPredictive Check (Threshold Accuracy):")
    for col in strict_cols:
        try:
            # Check simple decision rule
            if df[col].dtype == bool or df[col].nunique() == 2:
                acc = (df[col] == df['y']).mean()
            else:
                # For continuous, check if sign matches
                # Normalize
                norm = (df[col] - df[col].mean())
                pred = (norm > 0).astype(int)
                acc = (pred == df['y']).mean()
            
            score = max(acc, 1-acc)
            if score > 0.8:
                print(f"  {col:<25} {score:.4f}")
        except:
            pass

if __name__ == "__main__":
    inspect_features()
