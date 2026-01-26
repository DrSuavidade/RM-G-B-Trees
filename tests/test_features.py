"""
Tests for feature engineering.
"""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def create_sample_matches(n=100):
    """Create sample match data for testing."""
    np.random.seed(42)
    
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    
    df = pd.DataFrame({
        "match_key": range(n),
        "date": dates,
        "tour": np.random.choice(["ATP", "WTA"], n),
        "surface": np.random.choice(["Hard", "Clay", "Grass"], n),
        "level": np.random.choice(["G", "M", "A"], n),
        "best_of": np.random.choice([3, 5], n),
        "indoor": np.random.choice([0, 1], n),
        "winner_id": np.random.randint(1, 50, n),
        "loser_id": np.random.randint(50, 100, n),
        "winner_name": [f"Player_{i}" for i in np.random.randint(1, 50, n)],
        "loser_name": [f"Player_{i}" for i in np.random.randint(50, 100, n)],
        "round": np.random.choice(["F", "SF", "QF", "R16", "R32"], n),
        "tourney_name": np.random.choice(["Australian Open", "US Open", "Wimbledon"], n),
        "score": ["6-3 6-4"] * n,
        "retirement": [False] * n,
    })
    
    return df


class TestEloRatings:
    """Tests for Elo rating computation."""
    
    def test_elo_computation_basic(self):
        """Test basic Elo computation."""
        from tennis.data.ratings import compute_elo_features
        
        df = create_sample_matches(50)
        result = compute_elo_features(df)
        
        # Check that Elo columns were added
        assert "winner_elo" in result.columns
        assert "loser_elo" in result.columns
        assert "winner_elo_surface" in result.columns
        assert "loser_elo_surface" in result.columns
        
        # Check that ratings are reasonable
        assert result["winner_elo"].min() >= 1000
        assert result["winner_elo"].max() <= 2500
    
    def test_elo_expected_values(self):
        """Test that expected values are between 0 and 1."""
        from tennis.data.ratings import compute_elo_features
        
        df = create_sample_matches(50)
        result = compute_elo_features(df)
        
        assert (result["elo_exp_winner"] >= 0).all()
        assert (result["elo_exp_winner"] <= 1).all()
    
    def test_elo_surface_specific(self):
        """Test that surface-specific Elo differs from overall."""
        from tennis.data.ratings import compute_elo_features
        
        df = create_sample_matches(100)
        result = compute_elo_features(df)
        
        # Surface Elo should eventually deviate from overall
        diff = abs(result["winner_elo"] - result["winner_elo_surface"])
        assert diff.max() > 0  # At least some difference


class TestFormFeatures:
    """Tests for form feature computation."""
    
    def test_form_features_basic(self):
        """Test form feature computation."""
        from tennis.features.builders import compute_form_features
        
        df = create_sample_matches(50)
        result = compute_form_features(df, days_window=30)
        
        # Check columns exist
        assert "winner_matches_30d" in result.columns
        assert "winner_wins_30d" in result.columns
        assert "winner_streak" in result.columns
    
    def test_form_non_negative(self):
        """Test that match counts are non-negative."""
        from tennis.features.builders import compute_form_features
        
        df = create_sample_matches(50)
        result = compute_form_features(df)
        
        valid = result["winner_matches_30d"].dropna()
        assert (valid >= 0).all()


class TestH2HFeatures:
    """Tests for head-to-head features."""
    
    def test_h2h_basic(self):
        """Test H2H feature computation."""
        from tennis.features.builders import compute_h2h_features
        
        df = create_sample_matches(50)
        result = compute_h2h_features(df)
        
        assert "winner_h2h_wins" in result.columns
        assert "loser_h2h_wins" in result.columns
        assert "h2h_total" in result.columns
    
    def test_h2h_rate_bounded(self):
        """Test that H2H rates are between 0 and 1."""
        from tennis.features.builders import compute_h2h_features
        
        df = create_sample_matches(50)
        result = compute_h2h_features(df)
        
        valid = result["winner_h2h_rate"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 1).all()


class TestContextFeatures:
    """Tests for context features."""
    
    def test_context_basic(self):
        """Test context feature computation."""
        from tennis.features.builders import compute_context_features
        
        df = create_sample_matches(50)
        result = compute_context_features(df)
        
        assert "indoor_flag" in result.columns
        assert "best_of_5" in result.columns
        assert "level_code" in result.columns


class TestFeatureBuilder:
    """Tests for the main feature builder."""
    
    def test_build_features_all(self):
        """Test building all features."""
        from tennis.features.builders import build_features
        
        df = create_sample_matches(50)
        result = build_features(df)
        
        # Should have significantly more columns
        assert len(result.columns) > len(df.columns)
    
    def test_build_features_selective(self):
        """Test selective feature building."""
        from tennis.features.builders import build_features
        
        df = create_sample_matches(50)
        
        # Build without Elo
        result = build_features(df, include_elo=False)
        assert "winner_elo" not in result.columns
        
        # Build without form
        result = build_features(df, include_form=False)
        assert "winner_matches_30d" not in result.columns
    
    def test_get_feature_columns(self):
        """Test feature column extraction."""
        from tennis.features.builders import build_features, get_feature_columns
        
        df = create_sample_matches(50)
        result = build_features(df)
        
        feature_cols = get_feature_columns(result)
        
        # Should not include identifiers
        assert "match_key" not in feature_cols
        assert "date" not in feature_cols
        assert "winner_name" not in feature_cols


class TestABOrientation:
    """Tests for A/B orientation conversion."""
    
    def test_convert_orientation(self):
        """Test conversion to A/B orientation."""
        from tennis.features.builders import build_features, convert_to_ab_orientation
        
        df = create_sample_matches(50)
        df = build_features(df)
        result = convert_to_ab_orientation(df)
        
        # Should have player_a_id and player_b_id
        assert "player_a_id" in result.columns
        assert "player_b_id" in result.columns
        assert "y" in result.columns
        
        # y should be 0 or 1
        assert set(result["y"].unique()).issubset({0, 1})
        
        # player_a should always have lower ID
        assert (result["player_a_id"] <= result["player_b_id"]).all()
