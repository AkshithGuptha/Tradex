# Tradex — Reinforcement Learning for Stock Market Analysis

Tradex is an educational AI-powered stock market research platform that uses reinforcement learning (RL) to learn trading strategies from historical market data and generate simulated BUY, HOLD and SELL signals.

## Features

- Dynamic historical daily market data through Yahoo Finance.
- Support for Indian and international stock tickers, including RELIANCE.NS, TCS.NS and AAPL.
- Automatic reward-based agent training over 180 episodes.
- Chronological 70% training and 30% held-out testing.
- Transaction-cost-aware backtesting and buy-and-hold benchmark comparison.
- Interactive dashboard displaying trading signals, cumulative equity, returns, annualized volatility, Sharpe ratio and maximum drawdown.

## How it works

Historical market data → Feature extraction → RL training → Trading signals → Held-out backtesting → Interactive dashboard

The agent observes market trend, momentum, volatility and portfolio position, then learns a policy for choosing between cash and long exposure. The current implementation uses tabular Q-learning, a reinforcement learning algorithm, rather than supervised learning or deep learning. Signals represent simulated trading decisions, not exact future price forecasts.

## Technology stack

- Frontend: React, Vite, Recharts
- Backend: Python, FastAPI, pandas, NumPy
- Market data: yfinance / Yahoo Finance
- Artificial intelligence: Reinforcement learning

## Local setup

### Backend

```bash
cd backend
python -m venv .venv
# Activate the virtual environment for your operating system
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

API documentation: http://localhost:8000/docs

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Set VITE_API_URL to your backend URL if needed.

## Usage

Enter a stock ticker and select **Train and analyse**. The application requests historical prices, trains the RL agent and displays the held-out evaluation. Results are cached in memory for the current day.

## Main API endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/health | Backend health |
| GET | /api/research/{symbol} | Historical data, RL training, signals and evaluation |

Legacy synthetic-data simulation endpoints remain in the backend but are not the primary dashboard workflow.

## Development status

Dynamic data retrieval, training and dashboard integration are implemented in source code. Live deployment, actual training execution, runtime verification and persistent model storage are pending. No profitability or accuracy claims have been verified.

## Disclaimer

Tradex is for educational research and simulated trading only. Historical performance does not guarantee future returns. No broker integration or real trade execution is supported.
