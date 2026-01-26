"""
Script to explain model dominance and identify leakage.
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from tennis.features.builders import get_feature_columns
import matplotlib.pyplot as plt

def explain_dominance():
    print("Loading features...")
    df = pd.read_parquet('data/processed/features.parquet')
    
    # Use strict features
    feature_cols = get_feature_columns(df, strict=True)
    print(f"Training on {len(feature_cols)} features...")
    
    # Simple temporal split
    train = df[df['date'] < '2023-01-01']
    test = df[df['date'] >= '2023-01-01']
    
    X_train = train[feature_cols]
    y_train = train['y']
    X_test = test[feature_cols]
    y_test = test['y']
    
    # Train fast LGBM
    model = lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)
    model.fit(X_train, y_train)
    
    # Score
    acc = model.score(X_test, y_test)
    print(f"\nQuick Test Accuracy (2023+): {acc:.2%}")
    
    # Feature Importance
    print("\nTop 10 Important Features (Gain):")
    importance = pd.DataFrame({
        'feature': feature_cols,
        'gain': model.booster_.feature_importance(importance_type='gain'),
        'split': model.booster_.feature_importance(importance_type='split')
    })
    
    importance = importance.sort_values('gain', ascending=False)
    
    # Print table
    print(f"{'Feature':<25} {'Gain':<15} {'Split':<10}")
    print("-" * 50)
    for _, row in importance.head(10).iterrows():
        print(f"{row['feature']:<25} {row['gain']:<15.2f} {row['split']:<10}")
        
    print("\nOBSERVATION:")
    top_feature = importance.iloc[0]
    total_gain = importance['gain'].sum()
    share = top_feature['gain'] / total_gain
    print(f"Feature '{top_feature['feature']}' contributes {share:.1%} of total model information.")
    
    if share > 0.5:
        print(">> This is extremely suspicious. This feature is likely the leak.")

if __name__ == "__main__":
    explain_dominance()
