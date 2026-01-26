"""
Numba-optimized utilities for feature calculation.
"""
import numpy as np
from numba import jit

@jit(nopython=True, cache=True)
def compute_rolling_counts_numba(
    player_ids: np.ndarray,
    dates: np.ndarray,
    is_wins: np.ndarray,
    match_indices: np.ndarray,
    window_days: int
) -> np.ndarray:
    """
    Compute rolling match counts and win counts for each player-match row.
    
    Input arrays must be sorted by (player_id, date).
    
    Returns:
        Array of shape (N, 2) with [matches_count, wins_count]
        aligned with input arrays.
    """
    n = len(player_ids)
    out = np.zeros((n, 2), dtype=np.float64)
    
    # Assumes input is sorted by player_id, then date
    
    start_idx = 0
    for i in range(n):
        pid = player_ids[i]
        date = dates[i]
        
        # If new player, reset window start
        if i > 0 and pid != player_ids[i-1]:
            start_idx = i
            
        # Move window start forward to maintain [date - window, date)
        # We want inclusive of start time (date - window), exclusive of current date
        # Actually standard definition: "last 30 days" usually excludes today?
        # Yes, we want PRE-MATCH stats.
        
        cutoff = date - window_days
        
        # Advance start_idx until it is inside window
        # while dates[start_idx] <= cutoff and start_idx < i?
        # No, dates[start_idx] is the match date.
        # We need matches where match_date >= cutoff and match_date < current_date
        
        # But since it's sorted by date, matches < current_date are at indices < i.
        
        # So window range is [start_idx, i)
        # constrained by dates[k] >= cutoff.
        
        curr = start_idx
        # First, ensure start_idx is at same player
        # (It is, because we reset on change)
        
        # Adjust start_idx forward to meet date cutoff
        while curr < i:
            if dates[curr] < cutoff:
                curr += 1
            else:
                break
        start_idx = curr
        
        # Now summarize [start_idx, i)
        # This loop inside loop makes it O(N * WindowMatches). WindowMatches is small (~5-10).
        # So it's effectively O(N).
        
        count = 0
        wins = 0
        for k in range(start_idx, i):
            count += 1
            wins += is_wins[k]
            
        out[i, 0] = count
        out[i, 1] = wins
        
    return out

@jit(nopython=True, cache=True)
def compute_h2h_numba(
    p1_ids: np.ndarray,
    p2_ids: np.ndarray,
    match_indices: np.ndarray
) -> np.ndarray:
    """
    Compute H2H stats (p1 wins vs p2, p2 wins vs p1, matches).
    
    Inputs MUST be sorted by (p1, p2, date).
    p1_ids should be min(id1, id2), p2_ids max(id1, id2) for canonical lookup.
    """
    n = len(p1_ids)
    out = np.zeros((n, 2), dtype=np.float64) # [p1_prior_wins, p2_prior_wins]
    
    # Iterate linear
    current_p1 = -1
    current_p2 = -1
    
    wins1 = 0
    wins2 = 0
    
    # We need to know who won the current match to update history for next.
    # We can pass is_p1_winner boolean array.
    # Wait, the input is just p1, p2. We need the RESULT to update history.
    # But this function only READS history?
    # No, we compute it on the fly. We need the result.
    return out

@jit(nopython=True, cache=True)
def compute_h2h_numba_with_result(
    p1_ids: np.ndarray,
    p2_ids: np.ndarray,
    p1_is_winner: np.ndarray,
) -> np.ndarray:
    """
    Compute linear H2H.
    Inputs sorted by (p1, p2, date).
    """
    n = len(p1_ids)
    out = np.zeros((n, 2), dtype=np.float64)
    
    curr_p1 = -1
    curr_p2 = -1
    w1 = 0
    w2 = 0
    
    for i in range(n):
        p1 = p1_ids[i]
        p2 = p2_ids[i]
        
        if p1 != curr_p1 or p2 != curr_p2:
            # New pair
            curr_p1 = p1
            curr_p2 = p2
            w1 = 0
            w2 = 0
            
        out[i, 0] = w1
        out[i, 1] = w2
        
        # Update for next
        if p1_is_winner[i]:
            w1 += 1
        else:
            w2 += 1
            
    return out
