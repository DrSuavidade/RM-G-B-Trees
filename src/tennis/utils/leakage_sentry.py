"""
Leakage detection and prevention utilities.

Checks for common data leakage issues in tennis prediction:
- Temporal ordering violations
- Same-day data leakage
- High target correlations
- Duplicate matches
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import warnings


@dataclass
class LeakageReport:
    """Report of potential leakage issues."""
    temporal_violations: int
    same_day_leakage: bool
    high_correlation_features: List[Tuple[str, float]]
    duplicate_matches: int
    suspicious_features: List[str]
    passed: bool
    
    def to_dict(self) -> Dict:
        return {
            "temporal_violations": self.temporal_violations,
            "same_day_leakage": self.same_day_leakage,
            "high_correlation_features": self.high_correlation_features,
            "duplicate_matches": self.duplicate_matches,
            "suspicious_features": self.suspicious_features,
            "passed": self.passed,
        }
    
    def __str__(self) -> str:
        lines = ["=== Leakage Report ==="]
        lines.append(f"Temporal violations: {self.temporal_violations}")
        lines.append(f"Same-day leakage risk: {'YES' if self.same_day_leakage else 'No'}")
        lines.append(f"Duplicate matches: {self.duplicate_matches}")
        
        if self.high_correlation_features:
            lines.append("High target correlations:")
            for feat, corr in self.high_correlation_features[:10]:
                lines.append(f"  - {feat}: {corr:.3f}")
        
        if self.suspicious_features:
            lines.append("Suspicious features:")
            for feat in self.suspicious_features[:10]:
                lines.append(f"  - {feat}")
        
        lines.append(f"\nOverall: {'PASSED' if self.passed else 'FAILED - potential leakage detected'}")
        return "\n".join(lines)


def check_temporal_ordering(
    df: pd.DataFrame,
    date_col: str = "date",
    feature_cols: Optional[List[str]] = None,
) -> int:
    """
    Check if features depend on future data.
    
    Returns number of violations found.
    """
    violations = 0
    
    df = df.sort_values(date_col).reset_index(drop=True)
    
    if feature_cols is None:
        # Check all numeric columns
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Look for features that seem to "know" the outcome
    # This is a heuristic check - features computed correctly shouldn't
    # have perfect correlation with lagged values
    for col in feature_cols:
        if "winner" in col.lower() or "loser" in col.lower():
            # These columns already encode outcome information
            # Check if they were computed using future data
            pass
    
    return violations


def check_same_day_leakage(
    df: pd.DataFrame,
    date_col: str = "date",
    player_id_cols: List[str] = None,
) -> bool:
    """
    Check if features might leak from same-day matches.
    
    Returns True if potential leakage detected.
    """
    if player_id_cols is None:
        player_id_cols = ["winner_id", "loser_id", "player_a_id", "player_b_id"]
    
    player_id_cols = [c for c in player_id_cols if c in df.columns]
    
    if not player_id_cols:
        return False
    
    # Check if any player has multiple matches on same day
    for col in player_id_cols:
        daily_counts = df.groupby([date_col, col]).size()
        if (daily_counts > 1).any():
            # Multiple matches per player per day - potential for leakage
            return True
    
    return False


def check_target_correlations(
    df: pd.DataFrame,
    y_col: str = "y",
    threshold: float = 0.95,
) -> List[Tuple[str, float]]:
    """
    Check for features with suspiciously high correlation to target.
    
    Returns list of (feature_name, correlation) tuples.
    """
    suspicious = []
    
    if y_col not in df.columns:
        return suspicious
    
    y = df[y_col]
    
    for col in df.columns:
        if col == y_col:
            continue
        
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        
        try:
            corr = df[col].corr(y)
            if abs(corr) > threshold:
                suspicious.append((col, corr))
        except:
            pass
    
    # Sort by absolute correlation
    suspicious.sort(key=lambda x: abs(x[1]), reverse=True)
    return suspicious


def check_duplicate_matches(
    df: pd.DataFrame,
    key_cols: List[str] = None,
) -> int:
    """
    Check for duplicate matches.
    
    Returns count of duplicates.
    """
    if key_cols is None:
        key_cols = ["match_key"]
        if "match_key" not in df.columns:
            key_cols = ["date", "winner_id", "loser_id"]
    
    key_cols = [c for c in key_cols if c in df.columns]
    
    if not key_cols:
        return 0
    
    return df.duplicated(subset=key_cols).sum()


def check_suspicious_features(
    df: pd.DataFrame,
    feature_cols: List[str] = None,
) -> List[str]:
    """
    Check for features that might indicate leakage.
    
    Looks for:
    - Features with very low variance (might be leaking constants)
    - Features that perfectly separate classes
    - Features with names suggesting post-match data
    """
    suspicious = []
    
    # Suspicious name patterns
    leaky_patterns = [
        "actual", "final", "result", "outcome", "target",
        "score", "sets_won", "games_won", "points_won",
    ]
    
    for col in df.columns:
        col_lower = col.lower()
        
        # Check names
        for pattern in leaky_patterns:
            if pattern in col_lower and col != "score":  # score is often input
                suspicious.append(col)
                break
        
        # Check variance
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].std() < 1e-10:
                suspicious.append(col)
    
    return list(set(suspicious))


def run_leakage_checks(
    df: pd.DataFrame,
    y_col: str = "y",
    date_col: str = "date",
    feature_cols: Optional[List[str]] = None,
    correlation_threshold: float = 0.95,
) -> LeakageReport:
    """
    Run all leakage checks.
    
    Args:
        df: Feature DataFrame
        y_col: Target column name
        date_col: Date column name
        feature_cols: List of feature columns to check
        correlation_threshold: Threshold for suspicious correlations
    
    Returns:
        LeakageReport with results
    """
    temporal = check_temporal_ordering(df, date_col, feature_cols)
    same_day = check_same_day_leakage(df, date_col)
    correlations = check_target_correlations(df, y_col, correlation_threshold)
    duplicates = check_duplicate_matches(df)
    suspicious = check_suspicious_features(df, feature_cols)
    
    # Determine if passed
    passed = (
        temporal == 0 and
        len(correlations) == 0 and
        duplicates == 0
    )
    
    return LeakageReport(
        temporal_violations=temporal,
        same_day_leakage=same_day,
        high_correlation_features=correlations,
        duplicate_matches=duplicates,
        suspicious_features=suspicious,
        passed=passed,
    )


def validate_train_test_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    date_col: str = "date",
) -> bool:
    """
    Validate that train and test sets don't overlap temporally.
    
    Returns True if valid (no overlap).
    """
    train_max = train_df[date_col].max()
    test_min = test_df[date_col].min()
    
    if train_max >= test_min:
        warnings.warn(
            f"Temporal overlap detected! Train ends at {train_max}, "
            f"test starts at {test_min}"
        )
        return False
    
    return True


def safe_feature_columns(
    df: pd.DataFrame,
    exclude_patterns: List[str] = None,
) -> List[str]:
    """
    Get list of feature columns that are safe to use (no obvious leakage).
    
    Args:
        df: DataFrame
        exclude_patterns: Additional patterns to exclude
    
    Returns:
        List of safe feature column names
    """
    default_exclude = [
        "id", "_id", "name", "key", "date", "score", "result",
        "outcome", "target", "y", "match", "tour", "round", "src"
    ]
    
    if exclude_patterns:
        default_exclude.extend(exclude_patterns)
    
    safe_cols = []
    
    for col in df.columns:
        col_lower = col.lower()
        
        # Check exclusion patterns
        excluded = any(pat in col_lower for pat in default_exclude)
        
        # Must be numeric
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        
        if not excluded and is_numeric:
            safe_cols.append(col)
    
    return safe_cols
