"""
Time-based data splitting utilities for walk-forward validation.

These utilities ensure strict temporal separation to prevent data leakage.
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from typing import List, Tuple, Generator, Optional
from dataclasses import dataclass


@dataclass
class TimeFold:
    """Container for a single time-based fold."""
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: Optional[pd.Timestamp] = None
    test_end: Optional[pd.Timestamp] = None
    
    def __repr__(self) -> str:
        return (
            f"Fold {self.fold_id}: "
            f"train [{self.train_start.date()}..{self.train_end.date()}] "
            f"valid [{self.valid_start.date()}..{self.valid_end.date()}]"
        )


def rolling_time_splits(
    df: pd.DataFrame,
    date_col: str,
    freq: str,
    n_folds: int,
    train_min_weeks: int,
    valid_weeks: int,
    test_weeks: int = 0,
) -> List[Tuple[pd.Series, pd.Series, pd.Series, pd.Timestamp, pd.Timestamp]]:
    """
    Create rolling time-based train/valid/test splits.
    
    Args:
        df: DataFrame with date column
        date_col: Name of date column
        freq: Frequency for cutpoints ('W' for weekly, 'M' for monthly)
        n_folds: Maximum number of folds
        train_min_weeks: Minimum weeks of training data
        valid_weeks: Weeks for validation period
        test_weeks: Weeks for test period (0 to skip)
    
    Returns:
        List of (train_idx, valid_idx, test_idx, valid_start, valid_end) tuples
    """
    df = df.sort_values(date_col)
    start = df[date_col].min().normalize()
    end = df[date_col].max().normalize()
    cutpoints = pd.date_range(start=start, end=end, freq=freq)

    folds = []
    for i in range(n_folds):
        # train end -> valid start
        valid_start_idx = min(i + train_min_weeks, len(cutpoints) - 1)
        valid_start = cutpoints[valid_start_idx]
        valid_end = valid_start + pd.Timedelta(weeks=valid_weeks)
        test_end = valid_end + pd.Timedelta(weeks=test_weeks) if test_weeks > 0 else valid_end

        train_idx = df[date_col] < valid_start
        valid_idx = (df[date_col] >= valid_start) & (df[date_col] < valid_end)
        test_idx = (df[date_col] >= valid_end) & (df[date_col] < test_end)

        if valid_idx.sum() == 0:
            break
        if test_weeks > 0 and test_idx.sum() == 0:
            break
            
        folds.append((train_idx, valid_idx, test_idx, valid_start, valid_end))

    return folds


def expanding_window_splits(
    df: pd.DataFrame,
    date_col: str,
    valid_years: List[int],
    min_train_years: int = 2,
) -> Generator[TimeFold, None, None]:
    """
    Create expanding window splits by year.
    
    Training always starts from the beginning and expands.
    
    Args:
        df: DataFrame with date column
        date_col: Name of date column
        valid_years: Years to use for validation
        min_train_years: Minimum years of training data required
    
    Yields:
        TimeFold objects
    """
    df = df.sort_values(date_col)
    min_date = df[date_col].min()
    
    for fold_id, year in enumerate(valid_years):
        train_start = min_date
        train_end = pd.Timestamp(f"{year - 1}-12-31")
        valid_start = pd.Timestamp(f"{year}-01-01")
        valid_end = pd.Timestamp(f"{year}-12-31")
        
        # Check minimum training data
        train_years = (train_end - train_start).days / 365
        if train_years < min_train_years:
            continue
        
        yield TimeFold(
            fold_id=fold_id,
            train_start=train_start,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
        )


def sliding_window_splits(
    df: pd.DataFrame,
    date_col: str,
    train_days: int = 365 * 2,
    valid_days: int = 90,
    step_days: int = 90,
    n_folds: Optional[int] = None,
) -> Generator[TimeFold, None, None]:
    """
    Create sliding window splits with fixed window sizes.
    
    Training window slides forward, maintaining fixed size.
    
    Args:
        df: DataFrame with date column
        date_col: Name of date column
        train_days: Training window size in days
        valid_days: Validation window size in days
        step_days: Days to slide between folds
        n_folds: Maximum number of folds (None for all possible)
    
    Yields:
        TimeFold objects
    """
    df = df.sort_values(date_col)
    min_date = df[date_col].min()
    max_date = df[date_col].max()
    
    fold_id = 0
    valid_start = min_date + pd.Timedelta(days=train_days)
    
    while valid_start + pd.Timedelta(days=valid_days) <= max_date:
        if n_folds is not None and fold_id >= n_folds:
            break
        
        train_start = valid_start - pd.Timedelta(days=train_days)
        train_end = valid_start - pd.Timedelta(days=1)
        valid_end = valid_start + pd.Timedelta(days=valid_days)
        
        yield TimeFold(
            fold_id=fold_id,
            train_start=train_start,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
        )
        
        valid_start += pd.Timedelta(days=step_days)
        fold_id += 1


def get_fold_masks(
    df: pd.DataFrame,
    fold: TimeFold,
    date_col: str = "date",
) -> Tuple[pd.Series, pd.Series]:
    """
    Get train and validation boolean masks for a fold.
    
    Args:
        df: DataFrame
        fold: TimeFold object
        date_col: Name of date column
    
    Returns:
        (train_mask, valid_mask) boolean Series
    """
    train_mask = (
        (df[date_col] >= fold.train_start) & 
        (df[date_col] <= fold.train_end)
    )
    valid_mask = (
        (df[date_col] >= fold.valid_start) & 
        (df[date_col] <= fold.valid_end)
    )
    
    return train_mask, valid_mask


def validate_no_overlap(
    train_dates: pd.Series,
    valid_dates: pd.Series,
) -> bool:
    """
    Validate that train and validation dates don't overlap.
    
    Returns True if valid (no overlap).
    """
    if train_dates.max() >= valid_dates.min():
        return False
    return True

