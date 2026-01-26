"""
T-OMA Command Line Interface.

Usage:
    python -m tennis.cli <command> [options]
    
Commands:
    ingest          Load and normalize raw data
    freeze          Create curated data snapshot
    build-features  Compute features for modeling
    train           Run walk-forward backtesting
    stack           Train ensemble stacker
    evaluate        Compute evaluation metrics
    tune            Optuna hyperparameter search
    check-leakage   Run leakage detection
    info            Show project status
"""
from __future__ import annotations

import typer
from typing import Optional, List
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()
app = typer.Typer(
    name="t-oma",
    help="T-OMA: Tennis Outcome Modeling Architect",
    add_completion=False,
)


# ==================== PATHS ====================

def get_paths():
    """Get project paths."""
    return {
        "data_dir": Path("data"),
        "raw_dir": Path("data/raw"),
        "processed_dir": Path("data/processed"),
        "staging_dir": Path("data/processed/staging"),
        "external_dir": Path("external"),
    }


# ==================== INGEST ====================

@app.command()
def ingest(
    years: str = typer.Option("2013-2024", help="Year range, e.g. '2013-2024' or '2020,2021,2022'"),
    tour: str = typer.Option("both", help="Tour: 'atp', 'wta', or 'both'"),
):
    """
    Ingest raw match data from external sources.
    
    Reads from external/tennis_atp and external/tennis_wta (Sackmann repos).
    """
    from tennis.data.normalize import build_staging_from_external
    
    paths = get_paths()
    
    # Parse years
    if "-" in years:
        start, end = years.split("-")
        year_list = list(range(int(start), int(end) + 1))
    else:
        year_list = [int(y.strip()) for y in years.split(",")]
    
    console.print(f"[bold blue]Ingesting data for years: {year_list}[/bold blue]")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Reading and normalizing data...", total=None)
        
        matches = build_staging_from_external(
            external_root=paths["external_dir"],
            out_dir=paths["staging_dir"],
        )
        
        progress.update(task, description="Done!")
    
    console.print(f"[green]✓ Ingested {len(matches):,} matches[/green]")
    console.print(f"  Saved to: {paths['staging_dir']}")
    
    # Summary
    if not matches.empty:
        table = Table(title="Data Summary")
        table.add_column("Metric")
        table.add_column("Value")
        
        table.add_row("Total matches", f"{len(matches):,}")
        table.add_row("Date range", f"{matches['date'].min().date()} to {matches['date'].max().date()}")
        table.add_row("ATP matches", f"{(matches['tour'] == 'ATP').sum():,}")
        table.add_row("WTA matches", f"{(matches['tour'] == 'WTA').sum():,}")
        
        console.print(table)


# ==================== FREEZE ====================

@app.command()
def freeze(
    asof: str = typer.Option(..., help="As-of date (YYYY-MM-DD)"),
):
    """
    Create curated data snapshot as of a specific date.
    
    Generates cur_matches, cur_stats, cur_markets, and dimension tables.
    """
    from tennis.data.merge_sources import merge_to_curated
    from tennis.data.xref import build_player_xref, build_tournament_xref
    from tennis.data.ingest_tml import load_tml_stats
    from tennis.data.ingest_tcb import load_tcb_markets
    
    paths = get_paths()
    asof_date = pd.Timestamp(asof)
    
    console.print(f"[bold blue]Creating data freeze as of {asof}[/bold blue]")
    
    # Load staging data
    stg_path = paths["staging_dir"] / "stg_matches.parquet"
    if not stg_path.exists():
        console.print("[red]Error: No staging data found. Run 'ingest' first.[/red]")
        raise typer.Exit(1)
    
    sack = pd.read_parquet(stg_path)
    sack = sack[sack["date"] <= asof_date]
    
    console.print(f"  Loaded {len(sack):,} matches from staging")
    
    # Load supplementary data if available
    tml_path = paths["staging_dir"] / "stg_tml_stats.parquet"
    tcb_path = paths["staging_dir"] / "stg_tcb_markets.parquet"
    
    tml = pd.read_parquet(tml_path) if tml_path.exists() else pd.DataFrame()
    tcb = pd.read_parquet(tcb_path) if tcb_path.exists() else pd.DataFrame()
    
    # Build cross-references
    player_xref = build_player_xref(sack, tml, tcb)
    tourn_xref = build_tournament_xref(sack, tml, tcb)
    
    # Merge to curated
    cur_matches, cur_stats, cur_markets = merge_to_curated(
        sack, tml, tcb, player_xref, tourn_xref
    )
    
    # Output directory
    out_dir = paths["processed_dir"] / f"asof={asof}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save
    cur_matches.to_parquet(out_dir / "cur_matches.parquet", index=False)
    cur_stats.to_parquet(out_dir / "cur_stats.parquet", index=False)
    cur_markets.to_parquet(out_dir / "cur_markets.parquet", index=False)
    player_xref.to_parquet(out_dir / "dim_player.parquet", index=False)
    tourn_xref.to_parquet(out_dir / "dim_tournament.parquet", index=False)
    
    console.print(f"[green]✓ Frozen {len(cur_matches):,} matches to {out_dir}[/green]")


# ==================== BUILD FEATURES ====================

@app.command("build-features")
def build_features_cmd(
    asof: str = typer.Option(..., help="As-of date"),
    include_elo: bool = typer.Option(True, help="Include Elo features"),
    include_form: bool = typer.Option(True, help="Include form features"),
    include_serve: bool = typer.Option(True, help="Include serve stats"),
    include_h2h: bool = typer.Option(True, help="Include head-to-head"),
):
    """
    Build features for all matches.
    """
    from tennis.features.builders import build_features, convert_to_ab_orientation
    
    paths = get_paths()
    asof_dir = paths["processed_dir"] / f"asof={asof}"
    
    if not asof_dir.exists():
        console.print(f"[red]Error: No data for asof={asof}. Run 'freeze' first.[/red]")
        raise typer.Exit(1)
    
    console.print(f"[bold blue]Building features for asof={asof}[/bold blue]")
    
    # Load curated matches
    matches = pd.read_parquet(asof_dir / "cur_matches.parquet")
    stats = pd.read_parquet(asof_dir / "cur_stats.parquet")
    
    # Merge stats
    if not stats.empty and "match_key" in stats.columns:
        matches = matches.merge(stats, on="match_key", how="left")
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Computing features...", total=None)
        
        # Build features
        df = build_features(
            matches,
            include_elo=include_elo,
            include_form=include_form,
            include_serve=include_serve,
            include_h2h=include_h2h,
        )
        
        # Convert to A/B orientation
        df = convert_to_ab_orientation(df)
        
        progress.update(task, description="Done!")
    
    # Save
    out_path = paths["processed_dir"] / "features.parquet"
    df.to_parquet(out_path, index=False)
    
    console.print(f"[green]✓ Built {df.shape[1]} features for {len(df):,} matches[/green]")
    console.print(f"  Saved to: {out_path}")


# ==================== TRAIN ====================

@app.command()
def train(
    folds: int = typer.Option(5, help="Number of validation folds"),
    models: str = typer.Option("elo,gbdt", help="Models to train (comma-separated)"),
    tour: str = typer.Option("both", help="Tour filter: 'atp', 'wta', or 'both'"),
    tune: bool = typer.Option(False, help="Run Optuna tuning for GBDT"),
):
    """
    Run walk-forward backtesting.
    """
    from tennis.models.registry import get_model
    from tennis.eval.backtest import run_backtest, create_yearly_folds
    from tennis.features.builders import get_feature_columns
    
    paths = get_paths()
    
    # Load features
    feat_path = paths["processed_dir"] / "features.parquet"
    if not feat_path.exists():
        console.print("[red]Error: No features found. Run 'build-features' first.[/red]")
        raise typer.Exit(1)
    
    console.print(f"[bold blue]Training with {folds} folds[/bold blue]")
    
    df = pd.read_parquet(feat_path)
    
    # Filter by tour
    if tour.lower() == "atp":
        df = df[df["tour"] == "ATP"]
    elif tour.lower() == "wta":
        df = df[df["tour"] == "WTA"]
    
    # Exclude retirements
    if "retirement" in df.columns:
        df = df[df["retirement"] == False]
    
    # Get feature columns (strict mode excludes potentially leaky features)
    feature_cols = get_feature_columns(df, strict=True)
    console.print(f"  Using {len(feature_cols)} features")
    
    # Show sample feature names
    if len(feature_cols) > 10:
        console.print(f"  Sample: {feature_cols[:5]} ... {feature_cols[-5:]}")
    else:
        console.print(f"  Features: {feature_cols}")
    
    # Create models
    model_list = [m.strip() for m in models.split(",")]
    model_dict = {}
    
    for m in model_list:
        if m == "gbdt" and tune:
            model_dict[m] = get_model(m, tune=True, tune_trials=30)
        else:
            model_dict[m] = get_model(m)
    
    console.print(f"  Models: {list(model_dict.keys())}")
    
    # Run backtest
    result = run_backtest(
        df=df,
        models=model_dict,
        feature_cols=feature_cols,
        y_col="y",
        date_col="date",
        n_folds=folds,
        yearly=True,
        output_dir=paths["processed_dir"],
        verbose=True,
    )
    
    # Print results
    console.print("\n[bold]Overall Metrics:[/bold]")
    summary = result.to_summary_df()
    console.print(summary.to_string(index=False))
    
    # Save fold metrics
    fold_df = result.fold_metrics_df()
    fold_df.to_csv(paths["processed_dir"] / "backtest_results.csv", index=False)
    
    # Append to devlog
    _append_devlog(paths["processed_dir"], result, folds, model_list)
    
    console.print(f"\n[green]✓ Backtest complete[/green]")


# ==================== STACK ====================

@app.command()
def stack(
    since: str = typer.Option("2020-01-01", help="Use OOF predictions since this date"),
    strategy: str = typer.Option("logistic", help="Stacking strategy"),
):
    """
    Train ensemble stacker on out-of-fold predictions.
    """
    from tennis.ensemble.stacker import train_stacker
    
    paths = get_paths()
    
    oof_path = paths["processed_dir"] / "oof_valid.csv"
    if not oof_path.exists():
        console.print("[red]Error: No OOF predictions. Run 'train' first.[/red]")
        raise typer.Exit(1)
    
    console.print(f"[bold blue]Training stacker (strategy={strategy})[/bold blue]")
    
    oof = pd.read_csv(oof_path, parse_dates=["date"])
    
    # Filter by date
    since_date = pd.Timestamp(since)
    oof = oof[oof["date"] >= since_date]
    
    # Find prediction columns
    pred_cols = [c for c in oof.columns if c.startswith("p_")]
    console.print(f"  Found {len(pred_cols)} model predictions: {pred_cols}")
    
    # Filter to non-null
    valid_mask = oof[pred_cols].notna().all(axis=1)
    oof = oof[valid_mask]
    
    console.print(f"  Using {len(oof):,} predictions since {since}")
    
    # Train stacker
    stacker = train_stacker(
        oof,
        model_cols=pred_cols,
        y_col="y",
        strategy=strategy,
        output_path=paths["processed_dir"] / "stacker.joblib",
    )
    
    console.print(f"[green]✓ Stacker trained and saved[/green]")


# ==================== EVALUATE ====================

@app.command()
def evaluate(
    since: str = typer.Option("2020-01-01", help="Evaluate since this date"),
):
    """
    Compute detailed evaluation metrics.
    """
    from tennis.eval.metrics import compute_all_metrics, compute_metrics_by_group
    
    paths = get_paths()
    
    oof_path = paths["processed_dir"] / "oof_valid.csv"
    if not oof_path.exists():
        console.print("[red]Error: No OOF predictions. Run 'train' first.[/red]")
        raise typer.Exit(1)
    
    console.print(f"[bold blue]Evaluating predictions since {since}[/bold blue]")
    
    oof = pd.read_csv(oof_path, parse_dates=["date"])
    oof = oof[oof["date"] >= pd.Timestamp(since)]
    
    pred_cols = [c for c in oof.columns if c.startswith("p_")]
    
    # Overall metrics
    console.print("\n[bold]Overall Metrics:[/bold]")
    
    results = []
    for col in pred_cols:
        valid = oof[col].notna()
        if valid.sum() == 0:
            console.print(f"[yellow]Skipping {col} (no valid predictions)[/yellow]")
            continue
            
        y = oof.loc[valid, "y"].values
        p = oof.loc[valid, col].values
        
        m = compute_all_metrics(y, p)
        results.append({"model": col.replace("p_", ""), **m.to_dict()})
    
    metrics_df = pd.DataFrame(results)
    console.print(metrics_df.to_string(index=False))
    
    # Save
    metrics_df.to_csv(paths["processed_dir"] / "metrics_eval_since.csv", index=False)
    
    console.print(f"\n[green]✓ Evaluation complete[/green]")


# ==================== TUNE ====================

@app.command()
def tune(
    n_trials: int = typer.Option(50, help="Number of Optuna trials"),
    timeout: int = typer.Option(None, help="Timeout in seconds"),
):
    """
    Run Optuna hyperparameter tuning for GBDT.
    """
    from tennis.models.gbdt_lgbm import LightGBMModel
    from tennis.features.builders import get_feature_columns
    
    paths = get_paths()
    
    feat_path = paths["processed_dir"] / "features.parquet"
    if not feat_path.exists():
        console.print("[red]Error: No features found.[/red]")
        raise typer.Exit(1)
    
    console.print(f"[bold blue]Running Optuna tuning ({n_trials} trials)[/bold blue]")
    
    df = pd.read_parquet(feat_path)
    
    # Filter and prepare
    if "retirement" in df.columns:
        df = df[df["retirement"] == False]
    
    feature_cols = get_feature_columns(df, strict=True)
    console.print(f"  Using {len(feature_cols)} features")
    
    
    X = df[feature_cols].values
    y = df["y"].values
    
    X = np.nan_to_num(X, nan=0.0)
    
    # Create and tune model
    model = LightGBMModel(tune=True, tune_trials=n_trials, tune_timeout=timeout)
    model.fit(X, y)
    
    console.print("\n[bold]Best Parameters:[/bold]")
    for k, v in model.best_params_.items():
        console.print(f"  {k}: {v}")
    
    console.print(f"\n[green]✓ Tuning complete[/green]")


# ==================== CHECK LEAKAGE ====================

@app.command("check-leakage")
def check_leakage():
    """
    Run leakage detection on feature data.
    """
    from tennis.utils.leakage_sentry import run_leakage_checks
    
    paths = get_paths()
    
    feat_path = paths["processed_dir"] / "features.parquet"
    if not feat_path.exists():
        console.print("[red]Error: No features found.[/red]")
        raise typer.Exit(1)
    
    console.print("[bold blue]Running leakage checks...[/bold blue]")
    
    df = pd.read_parquet(feat_path)
    
    report = run_leakage_checks(df)
    
    console.print(str(report))
    
    if report.passed:
        console.print("\n[green]✓ No leakage detected[/green]")
    else:
        console.print("\n[yellow]⚠ Potential leakage detected - review carefully[/yellow]")


# ==================== INFO ====================

@app.command()
def info():
    """
    Show project status and data summary.
    """
    paths = get_paths()
    
    console.print("[bold blue]T-OMA Project Status[/bold blue]\n")
    
    # Check directories
    table = Table(title="Data Directories")
    table.add_column("Directory")
    table.add_column("Status")
    table.add_column("Details")
    
    for name, path in paths.items():
        if path.exists():
            if path.is_dir():
                files = list(path.glob("*"))
                status = f"✓ {len(files)} items"
            else:
                status = "✓ exists"
            table.add_row(name, "[green]OK[/green]", status)
        else:
            table.add_row(name, "[red]Missing[/red]", "")
    
    console.print(table)
    
    # Check features
    feat_path = paths["processed_dir"] / "features.parquet"
    if feat_path.exists():
        df = pd.read_parquet(feat_path)
        console.print(f"\n[bold]Features:[/bold]")
        console.print(f"  Rows: {len(df):,}")
        console.print(f"  Columns: {df.shape[1]}")
        console.print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    
    # Check OOF predictions
    oof_path = paths["processed_dir"] / "oof_valid.csv"
    if oof_path.exists():
        oof = pd.read_csv(oof_path)
        pred_cols = [c for c in oof.columns if c.startswith("p_")]
        console.print(f"\n[bold]OOF Predictions:[/bold]")
        console.print(f"  Rows: {len(oof):,}")
        console.print(f"  Models: {[c.replace('p_', '') for c in pred_cols]}")


# ==================== HELPERS ====================

def _append_devlog(out_dir: Path, result, folds: int, models: List[str]):
    """Append backtest results to devlog."""
    devlog_path = out_dir / "devlog.md"
    
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    
    content = f"""
## Backtest @ {timestamp}
- folds: {folds}
- models: {', '.join(models)}

### Overall metrics
{result.to_summary_df().to_csv(index=False)}

### Per-fold metrics (first 10 shown)
{result.fold_metrics_df().head(10).to_csv(index=False)}

"""
    
    with open(devlog_path, "a") as f:
        f.write(content)


# ==================== MAIN ====================

if __name__ == "__main__":
    app()
