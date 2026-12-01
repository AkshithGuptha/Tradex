from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event, Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.market_data import (
    STOCK_CATALOG,
    MarketDataError,
    fetch_historical_ohlcv,
    normalize_symbol,
)
from app.rl_engine import (
    TrainingCancelledError,
    list_saved_models,
    load_model,
    train_and_evaluate,
)

app = FastAPI(
    title="Tradex RL Research API",
    version="2.0.0",
    description="Reinforcement-learning stock market analysis API using real historical market data.",
)

_raw_origins = os.getenv(
    "TRADEX_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
)
_cors_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_executor = ThreadPoolExecutor(max_workers=2)
_jobs_lock = Lock()
_jobs: dict[str, dict[str, Any]] = {}
_job_events: dict[str, Event] = {}
_active_symbol_jobs: dict[str, str] = {}


class TrainJobRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=20)
    episodes: int = Field(default=180, ge=40, le=500)
    transaction_cost_bps: float = Field(default=10.0, ge=0.0, le=100.0)
    initial_cash: float | None = Field(default=None, gt=0, le=100_000_000)
    force_refresh: bool = Field(default=False)


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    return dict(job)


def _run_training_job(job_id: str, req: TrainJobRequest, cancel_event: Event) -> None:
    symbol = normalize_symbol(req.symbol)
    try:
        with _jobs_lock:
            _jobs[job_id]["status"] = "running"
            _jobs[job_id]["phase"] = f"Fetching historical OHLCV data for {symbol}..."
            _jobs[job_id]["progress_pct"] = 4.0

        if cancel_event.is_set():
            raise TrainingCancelledError("Training cancelled by user.")

        market_payload = fetch_historical_ohlcv(symbol, period="5y", force_refresh=req.force_refresh)

        if cancel_event.is_set():
            raise TrainingCancelledError("Training cancelled by user.")

        def _on_progress(info: dict[str, Any]) -> None:
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job is not None and job["status"] == "running":
                    job["phase"] = info["phase"]
                    job["current_episode"] = info["current_episode"]
                    job["total_episodes"] = info["total_episodes"]
                    job["progress_pct"] = info["progress_pct"]
                    job["latest_reward"] = info["latest_reward"]
                    job["elapsed_sec"] = info["elapsed_sec"]

        result = train_and_evaluate(
            market_payload=market_payload,
            episodes=req.episodes,
            transaction_cost_bps=req.transaction_cost_bps,
            initial_cash=req.initial_cash,
            on_progress=_on_progress,
            cancel_event=cancel_event,
        )

        with _jobs_lock:
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["phase"] = "Training and held-out evaluation complete"
            _jobs[job_id]["progress_pct"] = 100.0
            _jobs[job_id]["elapsed_sec"] = result["execution_time_sec"]
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            _jobs[job_id]["result"] = result

    except TrainingCancelledError as exc:
        with _jobs_lock:
            _jobs[job_id]["status"] = "cancelled"
            _jobs[job_id]["phase"] = str(exc)
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except MarketDataError as exc:
        with _jobs_lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["phase"] = "Market data fetch failed"
            _jobs[job_id]["error"] = str(exc)
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception as exc:
        with _jobs_lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["phase"] = "Training error"
            _jobs[job_id]["error"] = str(exc)
            _jobs[job_id]["finished_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    finally:
        with _jobs_lock:
            if _active_symbol_jobs.get(symbol) == job_id:
                _active_symbol_jobs.pop(symbol, None)


@app.get("/api/health")
def health() -> dict[str, Any]:
    saved = list_saved_models()
    with _jobs_lock:
        active_count = sum(1 for j in _jobs.values() if j["status"] in {"queued", "running"})
    return {
        "status": "ok",
        "service": "Tradex RL Research API",
        "version": "2.0.0",
        "mode": "simulation-only",
        "algorithm": "Tabular Q-Learning",
        "data_provider": "Yahoo Finance (yfinance)",
        "saved_models": len(saved),
        "active_jobs": active_count,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


@app.get("/api/stocks")
def get_stocks() -> dict[str, Any]:
    saved = {m["symbol"]: m for m in list_saved_models()}
    stocks = []
    for item in STOCK_CATALOG:
        m = saved.get(item["symbol"])
        stocks.append(
            {
                **item,
                "has_saved_model": m is not None,
                "trained_at": m["trained_at"] if m else None,
                "primary_signal": m["primary_signal"] if m else None,
            }
        )
    return {"stocks": stocks, "saved_models": list(saved.values())}


@app.get("/api/market/{symbol}")
def get_market_data(symbol: str, refresh: bool = Query(default=False)) -> dict[str, Any]:
    try:
        payload = fetch_historical_ohlcv(symbol, period="5y", force_refresh=refresh)
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    bars = payload["bars"]
    first_close = bars[0]["close"]
    latest_close = bars[-1]["close"]
    prev_close = bars[-2]["close"] if len(bars) >= 2 else latest_close
    daily_change_pct = ((latest_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0
    period_change_pct = ((latest_close / first_close) - 1.0) * 100.0 if first_close else 0.0
    period_high = max(b["high"] for b in bars)
    period_low = min(b["low"] for b in bars)

    saved_model = load_model(payload["symbol"], latest_market_as_of=payload["as_of"])

    return {
        "symbol": payload["symbol"],
        "name": payload["name"],
        "market": payload["market"],
        "currency": payload["currency"],
        "source": payload["source"],
        "fetched_at": payload["fetched_at"],
        "as_of": payload["as_of"],
        "from_cache": payload["from_cache"],
        "total_bars": payload["total_bars"],
        "latest_close": latest_close,
        "daily_change_pct": round(daily_change_pct, 2),
        "period_change_pct": round(period_change_pct, 2),
        "period_high": round(period_high, 2),
        "period_low": round(period_low, 2),
        "bars": bars,
        "saved_model": saved_model,
    }


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    return {"models": list_saved_models()}


@app.get("/api/models/{symbol}")
def get_saved_model(symbol: str) -> dict[str, Any]:
    try:
        sym = normalize_symbol(symbol)
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    model = load_model(sym)
    if model is None:
        raise HTTPException(status_code=404, detail=f"No saved RL model found for {sym}.")
    return model


@app.post("/api/train")
def start_training(req: TrainJobRequest) -> dict[str, Any]:
    try:
        sym = normalize_symbol(req.symbol)
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    with _jobs_lock:
        existing_id = _active_symbol_jobs.get(sym)
        if existing_id and existing_id in _jobs and _jobs[existing_id]["status"] in {"queued", "running"}:
            return {"deduplicated": True, **_public_job(_jobs[existing_id])}

        job_id = uuid.uuid4().hex[:12]
        cancel_event = Event()
        _job_events[job_id] = cancel_event
        _active_symbol_jobs[sym] = job_id
        _jobs[job_id] = {
            "job_id": job_id,
            "symbol": sym,
            "status": "queued",
            "phase": "Queued for reinforcement learning training",
            "current_episode": 0,
            "total_episodes": req.episodes * 4,
            "progress_pct": 0.0,
            "latest_reward": 0.0,
            "elapsed_sec": 0.0,
            "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "finished_at": None,
            "error": None,
            "result": None,
        }

    _executor.submit(_run_training_job, job_id, req, cancel_event)
    with _jobs_lock:
        return {"deduplicated": False, **_public_job(_jobs[job_id])}


@app.get("/api/train/{job_id}")
def get_training_status(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Training job not found.")
        return _public_job(job)


@app.post("/api/train/{job_id}/cancel")
def cancel_training(job_id: str) -> dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        ev = _job_events.get(job_id)
        if job is None or ev is None:
            raise HTTPException(status_code=404, detail="Training job not found.")
        if job["status"] in {"completed", "failed", "cancelled"}:
            return _public_job(job)
        ev.set()
        job["phase"] = "Cancellation requested..."
        return _public_job(job)


@app.get("/api/research/{symbol}")
def research_symbol(
    symbol: str,
    episodes: int = Query(default=180, ge=40, le=500),
    transaction_cost_bps: float = Query(default=10.0, ge=0.0, le=100.0),
    retrain: bool = Query(default=False),
) -> dict[str, Any]:
    """Convenience endpoint: returns fresh saved model or trains and saves a new RL model."""
    try:
        market_payload = fetch_historical_ohlcv(symbol, period="5y", force_refresh=retrain)
    except MarketDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    if not retrain:
        existing = load_model(market_payload["symbol"], latest_market_as_of=market_payload["as_of"])
        if existing is not None and not existing.get("retrain_recommended", False):
            return existing

    return train_and_evaluate(
        market_payload=market_payload,
        episodes=episodes,
        transaction_cost_bps=transaction_cost_bps,
    )
