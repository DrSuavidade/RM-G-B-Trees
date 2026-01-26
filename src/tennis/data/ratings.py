"""
Elo rating system with surface-specific ratings and optional Numba JIT acceleration.

Features:
- Surface-specific Elo ratings (Hard, Clay, Grass, Carpet)
- Overall Elo with blending
- Time decay for activity
- Numba JIT compilation for 10-50x speedup when available
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from functools import lru_cache

# Try to import numba for JIT compilation
try:
    from numba import jit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    # Fallback decorators that do nothing
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if args and callable(args[0]) else decorator
    prange = range


# ==================== NUMBA-OPTIMIZED CORE ====================

@jit(nopython=True, cache=True, fastmath=True)
def _elo_update_numba(
    winner_elo: float,
    loser_elo: float,
    k: float = 32.0,
) -> Tuple[float, float]:
    """Single Elo update with logistic model."""
    expected_w = 1.0 / (1.0 + 10.0 ** ((loser_elo - winner_elo) / 400.0))
    delta = k * (1.0 - expected_w)
    return winner_elo + delta, loser_elo - delta


@jit(nopython=True, cache=True, fastmath=True)
def _expected_score_numba(rating_a: float, rating_b: float) -> float:
    """Expected score for player A against player B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


@jit(nopython=True, cache=True, fastmath=True)
def _dynamic_k_numba(
    base_k: float,
    matches_played: int,
    is_grand_slam: bool = False,
) -> float:
    """Dynamic K-factor based on experience and tournament importance."""
    # Newer players have higher K (faster adjustment)
    if matches_played < 30:
        k = base_k * 1.5
    elif matches_played < 100:
        k = base_k * 1.2
    else:
        k = base_k
    
    # Grand Slams weighted more
    if is_grand_slam:
        k *= 1.25
    
    return k


@jit(nopython=True, cache=True, parallel=True, fastmath=True)
def _compute_elo_ratings_batch(
    winner_ids: np.ndarray,
    loser_ids: np.ndarray,
    surface_codes: np.ndarray,
    dates_ordinal: np.ndarray,
    is_grand_slam: np.ndarray,
    n_players: int,
    n_surfaces: int = 4,
    k_base: float = 32.0,
    initial_rating: float = 1500.0,
    decay_half_life: float = 365.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Elo ratings for all matches in batch (Numba-optimized).
    
    Returns:
        winner_elo_before, loser_elo_before, winner_elo_surface_before, loser_elo_surface_before
    """
    n_matches = len(winner_ids)
    
    # Ratings storage: [player_id, surface] for surface-specific
    # Plus overall rating
    elo_overall = np.full(n_players, initial_rating, dtype=np.float64)
    elo_surface = np.full((n_players, n_surfaces), initial_rating, dtype=np.float64)
    
    # Track last match date for decay
    last_match_date = np.zeros(n_players, dtype=np.int64)
    match_counts = np.zeros(n_players, dtype=np.int64)
    
    # Output arrays
    winner_elo_before = np.zeros(n_matches, dtype=np.float64)
    loser_elo_before = np.zeros(n_matches, dtype=np.float64)
    winner_elo_surf_before = np.zeros(n_matches, dtype=np.float64)
    loser_elo_surf_before = np.zeros(n_matches, dtype=np.float64)
    
    decay_factor = np.log(2.0) / decay_half_life
    
    for i in range(n_matches):
        w_id = winner_ids[i]
        l_id = loser_ids[i]
        surf = surface_codes[i]
        date = dates_ordinal[i]
        gs = is_grand_slam[i]
        
        # Apply time decay if player was inactive
        if last_match_date[w_id] > 0:
            days_inactive = date - last_match_date[w_id]
            if days_inactive > 30:
                decay = np.exp(-decay_factor * days_inactive)
                elo_overall[w_id] = initial_rating + (elo_overall[w_id] - initial_rating) * decay
                elo_surface[w_id, surf] = initial_rating + (elo_surface[w_id, surf] - initial_rating) * decay
        
        if last_match_date[l_id] > 0:
            days_inactive = date - last_match_date[l_id]
            if days_inactive > 30:
                decay = np.exp(-decay_factor * days_inactive)
                elo_overall[l_id] = initial_rating + (elo_overall[l_id] - initial_rating) * decay
                elo_surface[l_id, surf] = initial_rating + (elo_surface[l_id, surf] - initial_rating) * decay
        
        # Store pre-match ratings
        winner_elo_before[i] = elo_overall[w_id]
        loser_elo_before[i] = elo_overall[l_id]
        winner_elo_surf_before[i] = elo_surface[w_id, surf]
        loser_elo_surf_before[i] = elo_surface[l_id, surf]
        
        # Compute K-factor
        k = _dynamic_k_numba(k_base, match_counts[w_id], gs)
        
        # Update overall Elo
        new_w_elo, new_l_elo = _elo_update_numba(elo_overall[w_id], elo_overall[l_id], k)
        elo_overall[w_id] = new_w_elo
        elo_overall[l_id] = new_l_elo
        
        # Update surface-specific Elo
        new_w_surf, new_l_surf = _elo_update_numba(
            elo_surface[w_id, surf], elo_surface[l_id, surf], k * 0.8
        )
        elo_surface[w_id, surf] = new_w_surf
        elo_surface[l_id, surf] = new_l_surf
        
        # Update metadata
        last_match_date[w_id] = date
        last_match_date[l_id] = date
        match_counts[w_id] += 1
        match_counts[l_id] += 1
    
    return winner_elo_before, loser_elo_before, winner_elo_surf_before, loser_elo_surf_before


# ==================== PYTHON FALLBACK ====================

def _elo_update_python(
    winner_elo: float,
    loser_elo: float,
    k: float = 32.0,
) -> Tuple[float, float]:
    """Single Elo update (Python fallback)."""
    expected_w = 1.0 / (1.0 + 10.0 ** ((loser_elo - winner_elo) / 400.0))
    delta = k * (1.0 - expected_w)
    return winner_elo + delta, loser_elo - delta


def _compute_elo_ratings_python(
    winner_ids: np.ndarray,
    loser_ids: np.ndarray,
    surface_codes: np.ndarray,
    dates_ordinal: np.ndarray,
    is_grand_slam: np.ndarray,
    n_players: int,
    n_surfaces: int = 4,
    k_base: float = 32.0,
    initial_rating: float = 1500.0,
    decay_half_life: float = 365.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Python fallback for Elo computation."""
    n_matches = len(winner_ids)
    
    elo_overall = np.full(n_players, initial_rating, dtype=np.float64)
    elo_surface = np.full((n_players, n_surfaces), initial_rating, dtype=np.float64)
    last_match_date = np.zeros(n_players, dtype=np.int64)
    match_counts = np.zeros(n_players, dtype=np.int64)
    
    winner_elo_before = np.zeros(n_matches, dtype=np.float64)
    loser_elo_before = np.zeros(n_matches, dtype=np.float64)
    winner_elo_surf_before = np.zeros(n_matches, dtype=np.float64)
    loser_elo_surf_before = np.zeros(n_matches, dtype=np.float64)
    
    decay_factor = np.log(2.0) / decay_half_life
    
    for i in range(n_matches):
        w_id = winner_ids[i]
        l_id = loser_ids[i]
        surf = surface_codes[i]
        date = dates_ordinal[i]
        gs = is_grand_slam[i]
        
        # Time decay
        for pid in [w_id, l_id]:
            if last_match_date[pid] > 0:
                days_inactive = date - last_match_date[pid]
                if days_inactive > 30:
                    decay = np.exp(-decay_factor * days_inactive)
                    elo_overall[pid] = initial_rating + (elo_overall[pid] - initial_rating) * decay
                    elo_surface[pid, surf] = initial_rating + (elo_surface[pid, surf] - initial_rating) * decay
        
        # Store pre-match ratings
        winner_elo_before[i] = elo_overall[w_id]
        loser_elo_before[i] = elo_overall[l_id]
        winner_elo_surf_before[i] = elo_surface[w_id, surf]
        loser_elo_surf_before[i] = elo_surface[l_id, surf]
        
        # K-factor
        k = k_base
        if match_counts[w_id] < 30:
            k *= 1.5
        elif match_counts[w_id] < 100:
            k *= 1.2
        if gs:
            k *= 1.25
        
        # Update ratings
        new_w, new_l = _elo_update_python(elo_overall[w_id], elo_overall[l_id], k)
        elo_overall[w_id], elo_overall[l_id] = new_w, new_l
        
        new_ws, new_ls = _elo_update_python(elo_surface[w_id, surf], elo_surface[l_id, surf], k * 0.8)
        elo_surface[w_id, surf], elo_surface[l_id, surf] = new_ws, new_ls
        
        last_match_date[w_id] = date
        last_match_date[l_id] = date
        match_counts[w_id] += 1
        match_counts[l_id] += 1
    
    return winner_elo_before, loser_elo_before, winner_elo_surf_before, loser_elo_surf_before


# ==================== PUBLIC API ====================

SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3, "Unknown": 0}


def compute_elo_features(
    df: pd.DataFrame,
    k_base: float = 32.0,
    initial_rating: float = 1500.0,
    decay_half_life: float = 365.0,
    use_numba: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Compute Elo ratings for all matches in the dataframe.
    
    Args:
        df: DataFrame with columns: winner_id, loser_id, date, surface, level
        k_base: Base K-factor for Elo updates
        initial_rating: Starting Elo rating
        decay_half_life: Days until rating decays halfway to initial
        use_numba: Force Numba usage (None = auto-detect)
    
    Returns:
        DataFrame with added Elo feature columns
    """
    if use_numba is None:
        use_numba = HAS_NUMBA
    
    # Prepare data
    df = df.sort_values("date").reset_index(drop=True)
    
    # Create player ID mapping
    all_player_ids = pd.concat([df["winner_id"], df["loser_id"]]).dropna().unique()
    player_to_idx = {pid: idx for idx, pid in enumerate(all_player_ids)}
    n_players = len(all_player_ids)
    
    # Encode inputs
    winner_ids = df["winner_id"].map(player_to_idx).fillna(-1).astype(np.int64).values
    loser_ids = df["loser_id"].map(player_to_idx).fillna(-1).astype(np.int64).values
    surface_codes = df["surface"].fillna("Unknown").map(SURFACE_MAP).fillna(0).astype(np.int64).values
    dates_ordinal = df["date"].apply(lambda x: x.toordinal() if pd.notna(x) else 0).astype(np.int64).values
    is_grand_slam = (df.get("level", pd.Series("", index=df.index)).isin(["G", "Grand Slam"])).values.astype(np.bool_)
    
    # Choose implementation
    compute_fn = _compute_elo_ratings_batch if use_numba and HAS_NUMBA else _compute_elo_ratings_python
    
    w_elo, l_elo, w_surf, l_surf = compute_fn(
        winner_ids, loser_ids, surface_codes, dates_ordinal, is_grand_slam,
        n_players, 4, k_base, initial_rating, decay_half_life
    )
    
    # Handle player_a/player_b orientation (canonical ordering)
    # player_a is always the one with lower ID
    df = df.copy()
    
    # Add Elo columns (winner/loser perspective first)
    df["winner_elo"] = w_elo
    df["loser_elo"] = l_elo
    df["winner_elo_surface"] = w_surf
    df["loser_elo_surface"] = l_surf
    
    # Compute derived features
    df["elo_diff_winner"] = df["winner_elo"] - df["loser_elo"]
    df["elo_diff_surface_winner"] = df["winner_elo_surface"] - df["loser_elo_surface"]
    
    # Expected scores (for calibration)
    df["elo_exp_winner"] = 1.0 / (1.0 + 10.0 ** (-df["elo_diff_winner"] / 400.0))
    df["elo_exp_surface_winner"] = 1.0 / (1.0 + 10.0 ** (-df["elo_diff_surface_winner"] / 400.0))
    
    # Blended Elo (70% surface, 30% overall)
    df["elo_blended_winner"] = 0.7 * df["winner_elo_surface"] + 0.3 * df["winner_elo"]
    df["elo_blended_loser"] = 0.7 * df["loser_elo_surface"] + 0.3 * df["loser_elo"]
    df["elo_exp_blended_winner"] = 1.0 / (
        1.0 + 10.0 ** ((df["elo_blended_loser"] - df["elo_blended_winner"]) / 400.0)
    )
    
    return df


def get_player_ratings(
    df: pd.DataFrame,
    as_of_date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Get current Elo ratings for all players as of a given date."""
    if as_of_date is not None:
        df = df[df["date"] <= as_of_date]
    
    # Get latest match for each player
    winners = df.groupby("winner_id").agg({
        "winner_elo": "last",
        "winner_elo_surface": "last",
        "date": "max"
    }).rename(columns={"winner_elo": "elo", "winner_elo_surface": "elo_surface"})
    
    losers = df.groupby("loser_id").agg({
        "loser_elo": "last",
        "loser_elo_surface": "last", 
        "date": "max"
    }).rename(columns={"loser_elo": "elo", "loser_elo_surface": "elo_surface"})
    
    # Combine and take most recent
    all_ratings = pd.concat([winners, losers])
    all_ratings = all_ratings.sort_values("date").groupby(level=0).last()
    
    return all_ratings.reset_index().rename(columns={"index": "player_id"})
