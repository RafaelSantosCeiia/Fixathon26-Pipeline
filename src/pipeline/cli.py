"""Minimal CLI: build features, build training, build predict input."""
from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import Config
from .inference import build_predict_input
from .model import predict_for_key, train_model
from .panels import write_panel_task_features
from .training import write_training_table


app = typer.Typer(no_args_is_help=True)
console = Console()


@app.command()
def features(config: str = "config/panels.yaml"):
    """Build panel_task_features.parquet (structural table for inference)."""
    cfg = Config.load(config)
    df = write_panel_task_features(cfg)
    console.print(f"[green]panel_task_features:[/green] {len(df)} rows -> "
                  f"{cfg.features_dir / 'panel_task_features.parquet'}")


@app.command("training")
def training(config: str = "config/panels.yaml"):
    """Build training_tasks.parquet (features + simulated target)."""
    cfg = Config.load(config)
    df = write_training_table(cfg)
    console.print(f"[green]training_tasks:[/green] {len(df)} rows -> "
                  f"{cfg.training_dir / 'training_tasks.parquet'}")


@app.command("run-all")
def run_all(config: str = "config/panels.yaml"):
    """Generate both tables from scratch."""
    cfg = Config.load(config)
    feats = write_panel_task_features(cfg)
    train = write_training_table(cfg)

    import pandas as pd
    mats_path = cfg.features_dir / "panel_materials.parquet"
    mats_rows = len(pd.read_parquet(mats_path)) if mats_path.exists() else 0
    t = Table(title="Pipeline state")
    t.add_column("table"); t.add_column("rows", justify="right"); t.add_column("file")
    t.add_row("panel_task_features", str(len(feats)),
              str(cfg.features_dir / "panel_task_features.parquet"))
    t.add_row("panel_materials", str(mats_rows), str(mats_path))
    t.add_row("training_tasks", str(len(train)),
              str(cfg.training_dir / "training_tasks.parquet"))
    console.print(t)


@app.command("predict-input")
def predict_input(panel_id: str, config: str = "config/panels.yaml"):
    """Show the inference frame for a given panel_id."""
    cfg = Config.load(config)
    df = build_predict_input(cfg, panel_id)
    console.print(df.to_string(index=False))


@app.command("train")
def train(
    require_improvement: bool = typer.Option(
        False, "--require-improvement/--allow-regression",
        help="Skip swap if candidate's benchmark MAE is worse than current.",
    ),
    config: str = "config/panels.yaml",
):
    """Refit the benchmark winner on training_tasks and write deploy artifacts."""
    cfg = Config.load(config)
    arts, report = train_model(cfg, require_improvement=require_improvement)
    if arts is None:
        console.print(f"[yellow]skipped:[/yellow] {report}")
        return
    console.print(f"[green]model[/green] -> {arts.joblib_path}  ({report['model_name']})")
    console.print(f"[green]model[/green] -> {arts.skops_path}")
    console.print(f"[green]meta[/green]  -> {arts.meta_path}")


@app.command("retrain")
def retrain(
    skip_benchmark: bool = typer.Option(
        False, "--skip-benchmark",
        help="Reuse the existing leaderboard.json without re-running the sweep.",
    ),
    trials: int = typer.Option(80, "--trials", help="Optuna trials per booster."),
    require_improvement: bool = typer.Option(
        True, "--require-improvement/--allow-regression",
        help="Only promote a new model if it beats the current one (default on).",
    ),
    skip_tests: bool = typer.Option(False, "--skip-tests"),
    config: str = "config/panels.yaml",
):
    """Unattended end-to-end retrain: features -> training table -> benchmark
    -> train winner with champion gate -> tests -> append retrain log."""
    import json as _json
    import subprocess
    import sys
    from datetime import datetime

    cfg = Config.load(config)
    log_path = cfg.training_dir / "retrain_log.jsonl"
    entry: dict = {"timestamp": datetime.now().isoformat(),
                   "stages": [], "deployed": False}

    def _stage(name: str, fn):
        console.print(f"[cyan]==>[/cyan] {name}")
        try:
            fn()
            entry["stages"].append({"name": name, "ok": True})
            return True
        except Exception as e:
            entry["stages"].append({"name": name, "ok": False, "error": str(e)})
            console.print(f"[red]{name} failed:[/red] {e}")
            return False

    if not _stage("rebuild features", lambda: write_panel_task_features(cfg)):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.open("a").write(_json.dumps(entry) + "\n")
        raise typer.Exit(1)
    if not _stage("rebuild training tasks", lambda: write_training_table(cfg)):
        log_path.open("a").write(_json.dumps(entry) + "\n")
        raise typer.Exit(1)

    if not skip_benchmark:
        ok = _stage(
            f"benchmark (trials={trials})",
            lambda: subprocess.run(
                [sys.executable, "scripts/benchmark.py",
                 "--trials", str(trials), "--skip-autogluon"],
                check=True,
            ),
        )
        if not ok:
            log_path.open("a").write(_json.dumps(entry) + "\n")
            raise typer.Exit(1)

    def _do_train():
        arts, report = train_model(cfg, require_improvement=require_improvement)
        entry["deployed"] = report.get("deployed", False)
        entry["train_report"] = report
        if arts is not None:
            entry["artifacts_dir"] = str(arts.dir)

    if not _stage("train + champion gate", _do_train):
        log_path.open("a").write(_json.dumps(entry) + "\n")
        raise typer.Exit(1)

    if not skip_tests:
        ok = _stage(
            "validation tests",
            lambda: subprocess.run(
                [sys.executable, "-m", "pytest", "tests/test_predict.py", "-q"],
                check=True,
            ),
        )
        if not ok:
            log_path.open("a").write(_json.dumps(entry) + "\n")
            raise typer.Exit(1)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(_json.dumps(entry) + "\n")
    console.print(f"[green]retrain done[/green] -> {log_path}")
    console.print(_json.dumps(entry["train_report"], indent=2))


@app.command("predict")
def predict(
    key: str = typer.Argument(..., help="op_producao (e.g. OP-2026-001) or panel_id"),
    prefer: str = typer.Option("skops", help="Preferred load format: skops or joblib"),
    config: str = "config/panels.yaml",
):
    """Predict per-operation durations for one production order."""
    cfg = Config.load(config)
    preds, warns = predict_for_key(cfg, key, prefer=prefer)
    for w in warns:
        console.print(f"[yellow]warn[/yellow] {w}")
    t = Table(title=f"Predictions for {key}", show_lines=False,
              header_style="bold cyan")
    for col in preds.columns:
        t.add_column(col, justify="right" if col != "op_id" else "left")
    for _, row in preds.iterrows():
        t.add_row(*[str(v) for v in row.tolist()])
    console.print(t)


def _table_paths(cfg: Config) -> dict[str, "Path"]:
    return {
        "panel_task_features": cfg.features_dir / "panel_task_features.parquet",
        "panel_materials": cfg.features_dir / "panel_materials.parquet",
        "training_tasks": cfg.training_dir / "training_tasks.parquet",
    }


@app.command()
def show(
    table: str = typer.Argument(
        "list",
        help="Table name, or 'list' to enumerate available tables.",
    ),
    rows: int = typer.Option(0, "--rows", "-n",
                             help="Limit rows printed (0 = all)."),
    config: str = "config/panels.yaml",
):
    """Print a generated table (or list what's available)."""
    import pandas as pd
    cfg = Config.load(config)
    paths = _table_paths(cfg)

    if table == "list":
        t = Table(title="Available tables")
        t.add_column("table"); t.add_column("exists"); t.add_column("path")
        for name, p in paths.items():
            t.add_row(name, "✓" if p.exists() else "·", str(p))
        console.print(t)
        return

    if table not in paths:
        console.print(f"[red]Unknown table:[/red] {table}. "
                      f"Try one of: {', '.join(paths)} (or 'list').")
        raise typer.Exit(1)

    p = paths[table]
    if not p.exists():
        console.print(f"[red]File missing:[/red] {p}. Run `run-all` first.")
        raise typer.Exit(1)

    df = pd.read_parquet(p)
    total = len(df)
    if rows > 0:
        df = df.head(rows)

    t = Table(title=f"{table}  ({len(df)}/{total} rows)",
              show_lines=True, header_style="bold cyan")
    for col in df.columns:
        justify = "right" if pd.api.types.is_numeric_dtype(df[col]) else "left"
        t.add_column(col, justify=justify, overflow="fold")
    for _, row in df.iterrows():
        t.add_row(*[
            f"{v:.3f}" if isinstance(v, float) else str(v)
            for v in row.tolist()
        ])
    console.print(t)


if __name__ == "__main__":
    app()
