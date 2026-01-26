# T-OMA — Tennis Outcome Modeling Architect

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**Predict pre-match tennis win probabilities with strong calibration and strict, time-aware backtesting.**

</div>

## ✨ Key Features

- **🎯 Surface-Specific Elo** — Ratings that adapt to Hard, Clay, Grass, and Carpet with time decay
- **⚡ Numba JIT Acceleration** — 10-50x faster Elo computation when installed
- **📊 Rich Feature Engineering** — Head-to-head, rolling serve stats, form indicators
- **🌲 LightGBM + Optuna** — Gradient boosting with automatic hyperparameter tuning
- **🔗 Ensemble Stacking** — Multiple strategies (logistic, isotonic, geometric)
- **⏱️ Strict Temporal Backtesting** — Walk-forward validation with zero data leakage
- **📈 Comprehensive Calibration** — Platt, isotonic, beta, and temperature scaling

## 🚀 Quickstart

```bash
# 1) Clone and setup
git clone https://github.com/yourusername/tennis-oma.git
cd tennis-oma

# 2) Create environment (using uv or pip)
uv venv -p 3.12 .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 3) Install with optional Numba acceleration
uv pip install -e ".[fast]"
# or: pip install -e ".[fast]"

# 4) Clone data sources into external/
git clone https://github.com/JeffSackmann/tennis_atp external/tennis_atp
git clone https://github.com/JeffSackmann/tennis_wta external/tennis_wta

# 5) Run the pipeline
python -m tennis.cli ingest --years 2013-2024
python -m tennis.cli freeze --asof 2024-12-31
python -m tennis.cli build-features --asof 2024-12-31
python -m tennis.cli train --folds 5 --models elo,gbdt
python -m tennis.cli evaluate --since 2020-01-01

# 6) Launch dashboard (optional)
streamlit run app/streamlit_app.py
```

## 📦 Installation Options

```bash
# Basic installation
pip install -e .

# With Numba JIT acceleration (10-50x faster Elo)
pip install -e ".[fast]"

# With GPU support for LightGBM
pip install -e ".[gpu]"

# Development dependencies (pytest, ruff, mypy)
pip install -e ".[dev]"

# Everything
pip install -e ".[all]"
```

## 🏗️ Project Structure

```
tennis-oma/
├── pyproject.toml          # Build configuration
├── README.md
├── configs/
│   └── cv.yaml             # Cross-validation settings
├── data/
│   ├── raw/                # Raw CSV files
│   └── processed/          # Processed parquet files
│       ├── staging/        # Normalized staging tables
│       ├── asof=YYYY-MM-DD/# Point-in-time snapshots
│       ├── features.parquet
│       ├── oof_valid.csv   # Out-of-fold predictions
│       └── stacker.joblib  # Trained ensemble
├── external/               # External data repos (gitignored)
│   ├── tennis_atp/         # Jeff Sackmann ATP data
│   └── tennis_wta/         # Jeff Sackmann WTA data
├── src/tennis/
│   ├── cli.py              # Command-line interface
│   ├── config.py           # Configuration management
│   ├── data/
│   │   ├── normalize.py    # Data normalization
│   │   ├── ratings.py      # Elo ratings (Numba-optimized)
│   │   ├── merge_sources.py# Data merging
│   │   ├── validate.py     # Data validation
│   │   └── xref.py         # Player/tournament cross-reference
│   ├── features/
│   │   └── builders.py     # Feature engineering
│   ├── models/
│   │   ├── registry.py     # Model factory
│   │   ├── elo.py          # Elo model with calibration
│   │   ├── gbdt_lgbm.py    # LightGBM + Optuna
│   │   └── calibrate.py    # Probability calibration
│   ├── ensemble/
│   │   └── stacker.py      # Ensemble methods
│   ├── eval/
│   │   ├── metrics.py      # Evaluation metrics
│   │   └── backtest.py     # Walk-forward validation
│   └── utils/
│       ├── leakage_sentry.py  # Leakage detection
│       ├── logging.py
│       └── time_split.py
├── app/
│   ├── streamlit_app.py    # Interactive dashboard
│   └── pages/
│       └── 1_Data_Overview.py
└── tests/
    ├── test_features.py
    ├── test_models.py
    └── ...
```

## 📊 Features Generated

| Category         | Features                                                                    |
| ---------------- | --------------------------------------------------------------------------- |
| **Elo Ratings**  | `a_elo`, `b_elo`, `a_elo_surface`, `b_elo_surface`, `elo_diff`, `elo_exp_a` |
| **Form**         | `a_matches_30d`, `b_matches_30d`, `a_streak`, `b_streak`, `a_win_rate_30d`  |
| **Serve Stats**  | `a_spw_m10`, `a_ace_rate_m10`, `a_df_rate_m10`, `a_first_in_m10`            |
| **Surface Form** | `a_surface_rate`, `b_surface_rate`, `a_surface_wins`, `b_surface_wins`      |
| **Head-to-Head** | `a_h2h_wins`, `b_h2h_wins`, `a_h2h_rate` (with Bayesian smoothing)          |
| **Context**      | `indoor_flag`, `best_of_5`, `level_code`                                    |

## 🧪 Models

### Elo Model

- Surface-specific ratings with time decay
- Blending between surface and overall Elo
- Platt scaling or isotonic calibration
- Parameters: `k_base=32`, `decay_half_life=365`

### LightGBM

- Gradient boosting with all non-leaky features
- Optional Optuna hyperparameter tuning
- Early stopping on validation log-loss
- GPU acceleration available

### Ensemble Stacker

Five combination strategies:

- **mean**: Simple average
- **geometric**: Geometric mean (log-odds space)
- **logistic**: Trained meta-classifier
- **isotonic**: Isotonic regression
- **weighted**: Optimized weights

## 📈 Evaluation Metrics

| Metric          | Description                | Target                    |
| --------------- | -------------------------- | ------------------------- |
| **Log Loss**    | Cross-entropy              | Lower is better           |
| **Brier Score** | MSE of probabilities       | < 0.25 (beats random)     |
| **Brier Skill** | Improvement over baseline  | Positive = good           |
| **ECE**         | Expected Calibration Error | Lower = better calibrated |
| **ROC-AUC**     | Ranking performance        | Higher is better          |
| **Accuracy**    | Classification accuracy    | > 60% is solid            |

## 🔧 CLI Commands

| Command                         | Description                        |
| ------------------------------- | ---------------------------------- |
| `ingest`                        | Load raw data from Sackmann repos  |
| `freeze --asof DATE`            | Create point-in-time data snapshot |
| `build-features --asof DATE`    | Compute all features               |
| `train --folds N --models LIST` | Walk-forward backtesting           |
| `stack --since DATE`            | Train ensemble stacker             |
| `evaluate --since DATE`         | Compute evaluation metrics         |
| `tune --n-trials N`             | Optuna hyperparameter search       |
| `check-leakage`                 | Run leakage detection              |
| `info`                          | Show project status                |

## 🔒 Data Leakage Prevention

T-OMA includes built-in leakage detection:

```bash
python -m tennis.cli check-leakage
```

Checks for:

- ⏱️ Temporal ordering violations
- 📅 Same-day data leakage
- 🎯 High target correlations
- 🔄 Duplicate matches

## ⚡ Performance Tips

1. **Install Numba** for 10-50x faster Elo:

   ```bash
   pip install -e ".[fast]"
   ```

2. **Use GPU** for LightGBM:

   ```bash
   pip install -e ".[gpu]"
   ```

3. **Run Optuna tuning**:
   ```bash
   python -m tennis.cli tune --n-trials 100 --timeout 1800
   ```

## 🌐 Data Sources

Clone these into the `external/` directory:

- [Jeff Sackmann ATP](https://github.com/JeffSackmann/tennis_atp) — ATP match results (2000-present)
- [Jeff Sackmann WTA](https://github.com/JeffSackmann/tennis_wta) — WTA match results (2000-present)
- [TML Database](https://github.com/Tennismylife/TML-Database) — Extended stats (optional)
- [tennis-crystal-ball](https://github.com/mcekovic/tennis-crystal-ball) — Betting odds (optional)

## 📝 Configuration

Settings via environment variables (`TOMA_` prefix) or config files:

```yaml
# configs/base.yaml
tour: both
exclude_retirements: true
elo_k_base: 32.0
elo_decay_half_life: 365
form_window_days: 30
serve_window: 10
```

Or via environment:

```bash
export TOMA_TOUR=atp
export TOMA_SEED=42
```

## 🧪 Testing

```bash
# Run all tests
pytest

# With coverage
pytest --cov=tennis

# Specific test file
pytest tests/test_features.py -v
```

## 📜 License

MIT License — feel free to use for research, personal projects, or commercial applications.

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

---

<div align="center">
Made with 🎾 for tennis prediction enthusiasts
</div>
