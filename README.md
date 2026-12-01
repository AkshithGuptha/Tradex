# Tradex — Reinforcement Learning Stock Market Research Lab

Tradex is an educational, simulation-only stock market research platform that trains a **Tabular Q-Learning** reinforcement learning agent on genuine historical daily OHLCV market data from Yahoo Finance and evaluates trading policies (`BUY`, `HOLD`, `SELL`) on a strictly chronological unseen test split.

> **Disclaimer:** Tradex is for educational research and simulated backtesting only. It does not provide financial advice, place live orders, or connect to a brokerage. Historical performance does not guarantee future returns.

## Key Features

- **Real Market Data (`yfinance`)**: Fetches genuine 5-year daily adjusted OHLCV history from Yahoo Finance with disk caching (6-hour TTL), refresh controls, source attribution, and explicit error handling for invalid tickers or provider failures (no silent synthetic fallback).
- **Indian NSE & US Equity Support**: Searchable stock dropdown covering `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `SBIN.NS`, `AAPL`, `MSFT`, `NVDA`, and `TSLA`, plus custom ticker input.
- **Pure Reinforcement Learning**: Uses a risk-adjusted tabular Q-learning agent exclusively (no supervised forecasting models).
  - **Causal 270-State Space**: SMA(10/30) trend regime, 5-day momentum quintiles, 14-day RSI zone, 10-day volatility tertiles (fit strictly on training data), and current position (`FLAT` / `LONG`).
  - **Action Space**: `BUY`, `HOLD`, `SELL` executed at next-day open (`t+1`) with configurable transaction costs (`bps`).
  - **Chronological 70% / 15% / 15% Split**: Trains on the earliest 70%, tunes hyperparameters on the middle 15% validation slice, and evaluates once on the final 15% unseen test slice.
- **Model Persistence & Async Jobs**: Saves trained models locally under `backend/models/`, reloads saved policies automatically, detects newer market bars for retraining, and executes training asynchronously with live episode progress, duplicate-request protection, and cancellation.
- **Interactive Quant Dashboard**: Restored dark workspace with `Overview`, `Training & RL Lab`, `Trade History` (with CSV export), and `Risk Analysis` tabs.

## Architecture

- **Frontend**: React 18, Vite, Recharts, Lucide Icons (`frontend/src/App.jsx`, `frontend/src/styles.css`)
- **Backend**: FastAPI, pandas, NumPy, yfinance (`backend/app/main.py`, `backend/app/market_data.py`, `backend/app/rl_engine.py`)

## Local Setup

### 1. Backend

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Configure `VITE_API_URL` in `frontend/.env` if running the backend on a non-default host/port (defaults to `http://localhost:8000`).

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health, active jobs, and saved model count |
| `GET` | `/api/stocks` | Curated NSE & US ticker catalog with saved-model status |
| `GET` | `/api/market/{symbol}` | Historical Yahoo Finance OHLCV bars, metadata, and saved model |
| `GET` | `/api/models` | List locally persisted trained models |
| `GET` | `/api/models/{symbol}` | Load a saved trained model for a symbol |
| `POST` | `/api/train` | Start an asynchronous RL training job (deduplicated per symbol) |
| `GET` | `/api/train/{job_id}` | Poll live episode progress and evaluation results |
| `POST` | `/api/train/{job_id}/cancel` | Cancel an in-progress training job |
| `GET` | `/api/research/{symbol}` | Return fresh saved model or train and evaluate synchronously |
