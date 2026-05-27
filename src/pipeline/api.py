"""FastAPI wrapper around the pipeline.

Exposes:
  GET  /health              — liveness probe
  GET  /model               — current deployed model metadata
  GET  /schedule            — next monthly retrain timestamp (drives UI countdown)
  POST /schedule            — n8n pushes its current cron here so the UI stays in sync
  POST /predict             — synchronous prediction for one op_producao
  GET  /predict/history     — recent predictions (newest first)
  POST /retrain             — async retrain; returns job_id
  GET  /retrain/{job_id}    — status of a retrain job
  GET  /retrain/log         — tail of retrain_log.jsonl

Designed for n8n: retrain is async (HTTP returns immediately) and pollable so
long-running sweeps don't hold a connection for 30+ minutes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .config import Config
from .model import load_model, predict_for_key

DEFAULT_CONFIG = "config/panels.yaml"

app = FastAPI(
    title="PipeLine API",
    version="0.2.0",
    description="Panel task duration prediction service.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_predict_log_lock = threading.Lock()

from croniter import croniter

# Default cron for the n8n monthly retrain. Overridable via env, or — preferred —
# by n8n itself via POST /schedule, which persists the value to disk.
DEFAULT_CRON = os.environ.get("RETRAIN_CRON", "0 2 1 * *")
SCHEDULE_FILE_NAME = "schedule.json"


def _predict_log_path(cfg: Config) -> Path:
    return cfg.training_dir / "predict_log.jsonl"


def _schedule_path(cfg: Config) -> Path:
    return cfg.training_dir / SCHEDULE_FILE_NAME


def _load_schedule(cfg: Config) -> dict[str, Any]:
    p = _schedule_path(cfg)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            if "cron" in data:
                return data
        except json.JSONDecodeError:
            pass
    return {"cron": DEFAULT_CRON, "source": "default", "updated_at": None}


def _save_schedule(cfg: Config, data: dict[str, Any]) -> None:
    p = _schedule_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2))


def _next_retrain_at(cron_expr: str, now: datetime | None = None) -> datetime:
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return croniter(cron_expr, now).get_next(datetime).astimezone(timezone.utc)


# ---------- Schemas ----------

class PredictRequest(BaseModel):
    key: str = Field(..., description="op_producao (e.g. OP-2026-001) or panel_id")
    prefer: str = Field("skops", description="Preferred model format: skops | joblib")
    config: str = Field(DEFAULT_CONFIG)


class PredictionRow(BaseModel):
    op_id: str
    op_order: str
    predicted_duration_sec: float


class PredictResponse(BaseModel):
    key: str
    predictions: list[PredictionRow]
    total_sec: float
    warnings: list[str]


class RetrainRequest(BaseModel):
    skip_benchmark: bool = False
    trials: int = 80
    require_improvement: bool = True
    skip_tests: bool = False
    config: str = DEFAULT_CONFIG
    dry_run: bool = Field(
        False,
        description="Simulate a retrain in ~15s without touching the real "
                    "pipeline. Use 'deployed'/'rejected'/'failed' to pick the "
                    "outcome the simulator will return.",
    )
    dry_run_outcome: str = Field(
        "deployed",
        description="When dry_run=true, the simulated result: "
                    "deployed | rejected | failed",
    )
    dry_run_seconds: int = Field(
        15, description="When dry_run=true, how long the fake job sleeps."
    )


class RetrainJob(BaseModel):
    job_id: str
    status: str
    started_at: str
    finished_at: str | None = None
    deployed: bool | None = None
    error: str | None = None


# ---------- Routes ----------

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "pipeline", "version": "0.2.0"}


@app.get("/model")
def model_info(config: str = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = Config.load(config)
    meta_path = cfg.training_dir / "model" / "model_meta.json"
    if not meta_path.exists():
        raise HTTPException(404, "No deployed model. Run /retrain first.")
    return json.loads(meta_path.read_text())


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    cfg = Config.load(req.config)
    try:
        df, warns = predict_for_key(cfg, req.key, prefer=req.prefer)
    except ValueError as e:
        raise HTTPException(404, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, f"Model or features missing: {e}")

    total_row = df[df["op_id"] == "TOTAL"].iloc[0]
    rows = df[df["op_id"] != "TOTAL"]
    response = PredictResponse(
        key=req.key,
        predictions=[
            PredictionRow(
                op_id=str(r.op_id),
                op_order=str(r.op_order),
                predicted_duration_sec=float(r.predicted_duration_sec),
            )
            for r in rows.itertuples()
        ],
        total_sec=float(total_row["predicted_duration_sec"]),
        warnings=warns,
    )

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "key": req.key,
        "total_sec": response.total_sec,
        "op_count": len(response.predictions),
        "warnings": response.warnings,
    }
    log_path = _predict_log_path(cfg)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with _predict_log_lock:
        with log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    return response


@app.get("/predict/history")
def predict_history(limit: int = 50, config: str = DEFAULT_CONFIG) -> list[dict[str, Any]]:
    """Return the most recent predictions (newest first)."""
    cfg = Config.load(config)
    log_path = _predict_log_path(cfg)
    if not log_path.exists():
        return []
    lines = log_path.read_text().strip().splitlines()
    entries = [json.loads(line) for line in lines if line]
    entries.reverse()
    return entries[:limit]


class ScheduleUpdate(BaseModel):
    cron: str = Field(..., description="Standard 5-field cron expression (UTC).")
    source: str = Field("n8n", description="Free-form label, e.g. 'n8n', 'manual'.")


@app.get("/schedule")
def schedule(config: str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Next retrain timestamp (UTC), driven by the last cron pushed to us."""
    cfg = Config.load(config)
    data = _load_schedule(cfg)
    now = datetime.now(timezone.utc)
    next_run = _next_retrain_at(data["cron"], now)
    return {
        "cron": data["cron"],
        "source": data.get("source", "default"),
        "updated_at": data.get("updated_at"),
        "timezone": "UTC",
        "now_utc": now.isoformat(),
        "next_run_utc": next_run.isoformat(),
        "seconds_until_next_run": int((next_run - now).total_seconds()),
    }


@app.post("/schedule")
def update_schedule(req: ScheduleUpdate, config: str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Push the authoritative cron from n8n. Validates the expression."""
    try:
        croniter(req.cron)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, f"Invalid cron expression: {e}")
    cfg = Config.load(config)
    data = {
        "cron": req.cron,
        "source": req.source,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_schedule(cfg, data)
    now = datetime.now(timezone.utc)
    next_run = _next_retrain_at(data["cron"], now)
    return {**data, "next_run_utc": next_run.isoformat()}


def _run_retrain_dry(job_id: str, req: RetrainRequest) -> None:
    import time
    time.sleep(max(1, req.dry_run_seconds))
    outcome = req.dry_run_outcome.lower()
    with _jobs_lock:
        job = _jobs[job_id]
        job["finished_at"] = datetime.now().isoformat()
        job["dry_run"] = True
        if outcome == "failed":
            job["status"] = "failed"
            job["error"] = "simulated failure (dry_run_outcome=failed)"
            job["stderr_tail"] = "Traceback (most recent call last):\n  ...\nValueError: simulated"
        else:
            job["status"] = "completed"
            job["deployed"] = outcome == "deployed"
            job["train_report"] = {
                "model_name": "dry_run_simulator",
                "mae": 1.42 if outcome == "deployed" else 2.71,
                "rmse": 2.10,
                "mape": 0.12,
                "deployed": job["deployed"],
                "note": "simulated — no real training happened",
            }


def _run_retrain(job_id: str, req: RetrainRequest) -> None:
    if req.dry_run:
        _run_retrain_dry(job_id, req)
        return
    cmd = [
        sys.executable, "-m", "pipeline.cli", "retrain",
        "--trials", str(req.trials),
        "--config", req.config,
    ]
    if req.skip_benchmark:
        cmd.append("--skip-benchmark")
    cmd.append("--require-improvement" if req.require_improvement
               else "--allow-regression")
    if req.skip_tests:
        cmd.append("--skip-tests")

    env = {"PYTHONPATH": "src"}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              env={**env, **__import__("os").environ})
        with _jobs_lock:
            job = _jobs[job_id]
            job["finished_at"] = datetime.now().isoformat()
            job["stdout_tail"] = proc.stdout[-2000:]
            job["stderr_tail"] = proc.stderr[-2000:]
            if proc.returncode == 0:
                job["status"] = "completed"
                cfg = Config.load(req.config)
                log_path = cfg.training_dir / "retrain_log.jsonl"
                if log_path.exists():
                    last = log_path.read_text().strip().splitlines()[-1]
                    entry = json.loads(last)
                    job["deployed"] = bool(entry.get("deployed"))
                    job["train_report"] = entry.get("train_report")
            else:
                job["status"] = "failed"
                job["error"] = f"exit {proc.returncode}"
    except Exception as e:
        with _jobs_lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(e)
            _jobs[job_id]["finished_at"] = datetime.now().isoformat()


@app.post("/retrain", status_code=202)
def retrain(req: RetrainRequest) -> dict[str, str]:
    job_id = uuid.uuid4().hex[:12]
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "running",
            "started_at": datetime.now().isoformat(),
            "finished_at": None,
            "deployed": None,
            "error": None,
            "request": req.model_dump(),
        }
    threading.Thread(target=_run_retrain, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/retrain/log")
def retrain_log(limit: int = 20, config: str = DEFAULT_CONFIG) -> list[dict[str, Any]]:
    cfg = Config.load(config)
    log_path: Path = cfg.training_dir / "retrain_log.jsonl"
    if not log_path.exists():
        return []
    lines = log_path.read_text().strip().splitlines()[-limit:]
    return [json.loads(line) for line in lines]


@app.get("/retrain/{job_id}")
def retrain_status(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job_id: {job_id}")
    return job
