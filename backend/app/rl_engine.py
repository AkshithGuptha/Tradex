from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Any, Callable

import numpy as np
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

ACTION_HOLD = 0
ACTION_BUY = 1
ACTION_SELL = 2
ACTION_NAMES = {ACTION_HOLD: "HOLD", ACTION_BUY: "BUY", ACTION_SELL: "SELL"}
N_STATES = 3 * 5 * 3 * 3 * 2  # trend(3) x mom(5) x rsi(3) x vol(3) x pos(2) = 270


class TrainingCancelledError(Exception):
    """Raised when a running training job is cancelled by the user."""


def _model_path(symbol: str) -> Path:
    safe = re.sub(r"[^A-Z0-9._-]", "_", symbol.upper())
    return MODELS_DIR / f"{safe}.json"


def compute_features(bars: list[dict[str, Any]]) -> pd.DataFrame:
    """Compute strictly causal technical features from OHLCV bars."""
    df = pd.DataFrame(bars).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["ret_1d"] = df["close"].pct_change().fillna(0.0)
    df["sma_fast"] = df["close"].rolling(10, min_periods=10).mean()
    df["sma_slow"] = df["close"].rolling(30, min_periods=30).mean()
    df["sma_ratio"] = df["sma_fast"] / df["sma_slow"] - 1.0
    df["momentum"] = df["close"].pct_change(5)
    df["vol_10d"] = df["ret_1d"].rolling(10, min_periods=10).std()

    delta = df["close"].diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    df = df.iloc[30:].reset_index(drop=True)
    df = df.dropna(subset=["sma_ratio", "momentum", "vol_10d", "rsi_14"]).reset_index(drop=True)
    return df


def fit_state_bounds(train_df: pd.DataFrame) -> dict[str, list[float]]:
    """Fit discretization thresholds strictly on the chronological training split."""
    vol_edges = np.quantile(train_df["vol_10d"].to_numpy(dtype=float), [0.33, 0.66]).tolist()
    mom_edges = np.quantile(train_df["momentum"].to_numpy(dtype=float), [0.20, 0.40, 0.60, 0.80]).tolist()
    for arr in (vol_edges, mom_edges):
        for i in range(1, len(arr)):
            if arr[i] <= arr[i - 1]:
                arr[i] = arr[i - 1] + 1e-6
    return {"vol_edges": vol_edges, "mom_edges": mom_edges}


def encode_market_states(df: pd.DataFrame, bounds: dict[str, list[float]]) -> np.ndarray:
    """Map causal features to discrete market-only state indices (0..134)."""
    sma_ratio = df["sma_ratio"].to_numpy(dtype=float)
    trend = np.where(sma_ratio < -0.005, 0, np.where(sma_ratio > 0.005, 2, 1))

    mom = np.digitize(df["momentum"].to_numpy(dtype=float), bounds["mom_edges"])
    rsi_vals = df["rsi_14"].to_numpy(dtype=float)
    rsi = np.where(rsi_vals < 35.0, 0, np.where(rsi_vals > 65.0, 2, 1))
    vol = np.digitize(df["vol_10d"].to_numpy(dtype=float), bounds["vol_edges"])

    return (((trend * 5 + mom) * 3 + rsi) * 3 + vol).astype(np.int32)


def _state_id(market_state: int, pos: int) -> int:
    return int(market_state) * 2 + int(pos)


def _valid_actions(pos: int) -> tuple[int, int]:
    return (ACTION_HOLD, ACTION_BUY) if pos == 0 else (ACTION_HOLD, ACTION_SELL)


def _greedy_action(q_table: np.ndarray, market_state: int, pos: int) -> int:
    s = _state_id(market_state, pos)
    a0, a1 = _valid_actions(pos)
    return a0 if q_table[s, a0] >= q_table[s, a1] else a1


def _train_q_table(
    market_states: np.ndarray,
    overnight_ret: np.ndarray,
    intraday_ret: np.ndarray,
    vol_arr: np.ndarray,
    start: int,
    end: int,
    episodes: int,
    alpha: float,
    gamma: float,
    risk_aversion: float,
    cost_rate: float,
    seed: int = 42,
    on_episode: Callable[[int, float], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[np.ndarray, list[float]]:
    q_table = np.zeros((N_STATES, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    rewards_per_episode: list[float] = []
    epsilon = 1.0
    eps_decay = max(0.95, 0.05 ** (1.0 / max(1, episodes)))

    for ep in range(episodes):
        if cancel_event is not None and cancel_event.is_set():
            raise TrainingCancelledError("Training cancelled by user.")

        pos = 0
        total_reward = 0.0
        for i in range(start, end - 1):
            s = _state_id(int(market_states[i]), pos)
            if rng.random() < epsilon:
                action = int(rng.integers(0, 3))
            else:
                action = _greedy_action(q_table, int(market_states[i]), pos)

            invalid_penalty = 0.0
            if pos == 0:
                if action == ACTION_BUY:
                    step_ret = (1.0 - cost_rate) * (1.0 + intraday_ret[i]) - 1.0
                    new_pos = 1
                elif action == ACTION_HOLD:
                    step_ret = 0.0
                    new_pos = 0
                else:
                    step_ret = 0.0
                    new_pos = 0
                    invalid_penalty = 0.0003
            else:
                if action == ACTION_SELL:
                    step_ret = (1.0 + overnight_ret[i]) * (1.0 - cost_rate) - 1.0
                    new_pos = 0
                elif action == ACTION_HOLD:
                    step_ret = (1.0 + overnight_ret[i]) * (1.0 + intraday_ret[i]) - 1.0
                    new_pos = 1
                else:
                    step_ret = (1.0 + overnight_ret[i]) * (1.0 + intraday_ret[i]) - 1.0
                    new_pos = 1
                    invalid_penalty = 0.0003

            reward = step_ret - risk_aversion * vol_arr[i] * new_pos - invalid_penalty
            total_reward += reward

            if i == end - 2:
                max_next_q = 0.0
            else:
                next_m = int(market_states[i + 1])
                ns = _state_id(next_m, new_pos)
                va0, va1 = _valid_actions(new_pos)
                max_next_q = max(float(q_table[ns, va0]), float(q_table[ns, va1]))

            td_target = reward + gamma * max_next_q
            q_table[s, action] += alpha * (td_target - q_table[s, action])
            pos = new_pos

        epsilon = max(0.04, epsilon * eps_decay)
        rewards_per_episode.append(float(total_reward))
        if on_episode is not None:
            on_episode(ep + 1, float(total_reward))

    return q_table, rewards_per_episode


def _compute_metrics(
    equity_series: list[float],
    daily_returns: list[float],
    trades: list[dict[str, Any]],
    benchmark_series: list[float],
    total_transaction_costs: float,
    initial_cash: float,
) -> dict[str, Any]:
    eq = np.asarray(equity_series, dtype=float)
    dr = np.asarray(daily_returns, dtype=float)
    bm = np.asarray(benchmark_series, dtype=float)
    n_days = max(1, len(dr))

    total_ret = float((eq[-1] / initial_cash - 1.0) * 100.0)
    ann_ret = float(((max(1e-9, eq[-1] / initial_cash)) ** (252.0 / n_days) - 1.0) * 100.0)
    vol = float(np.std(dr) * np.sqrt(252.0) * 100.0) if len(dr) > 1 else 0.0
    sharpe = float((np.mean(dr) / (np.std(dr) + 1e-12)) * np.sqrt(252.0)) if np.std(dr) > 1e-12 else 0.0

    peak = np.maximum.accumulate(eq)
    dd_series = (eq / peak - 1.0) * 100.0
    max_dd = float(abs(dd_series.min())) if len(dd_series) else 0.0

    closed = [t for t in trades if t["type"] == "SELL"]
    wins = sum(1 for t in closed if t["pnl"] > 0)
    win_rate = float(wins / len(closed) * 100.0) if closed else 0.0

    bench_ret = float((bm[-1] / initial_cash - 1.0) * 100.0)
    alpha_vs_bench = total_ret - bench_ret

    return {
        "total_return": round(total_ret, 2),
        "annualized_return": round(ann_ret, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown": round(max_dd, 2),
        "annualized_volatility": round(vol, 2),
        "win_rate": round(win_rate, 2),
        "closed_trades": len(closed),
        "total_trades": len(trades),
        "initial_cash": round(initial_cash, 2),
        "final_portfolio_value": round(float(eq[-1]), 2),
        "total_transaction_costs": round(float(total_transaction_costs), 2),
        "benchmark_return": round(bench_ret, 2),
        "benchmark_final_value": round(float(bm[-1]), 2),
        "alpha_vs_benchmark": round(alpha_vs_bench, 2),
    }


def evaluate_split(
    df: pd.DataFrame,
    market_states: np.ndarray,
    q_table: np.ndarray,
    start: int,
    end: int,
    cost_rate: float,
    initial_cash: float,
) -> dict[str, Any]:
    """Deterministically simulate trading on [start, end) with zero look-ahead."""
    dates = df["date"].dt.strftime("%Y-%m-%d").tolist()
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    cash = float(initial_cash)
    units = 0.0
    pos = 0
    entry_price = 0.0
    entry_fee = 0.0
    total_costs = 0.0

    bench_entry = opens[start + 1]
    bench_fee = initial_cash * cost_rate
    bench_units = (initial_cash - bench_fee) / bench_entry

    equity_series = [float(initial_cash)]
    benchmark_series = [float(initial_cash)]
    daily_returns: list[float] = []
    trades: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = [
        {
            "date": dates[start],
            "equity": round(initial_cash, 2),
            "benchmark": round(initial_cash, 2),
            "close": round(float(closes[start]), 2),
            "drawdown": 0.0,
            "position": "CASH",
        }
    ]

    peak_eq = float(initial_cash)
    prev_eq = float(initial_cash)

    for i in range(start, end - 1):
        action = _greedy_action(q_table, int(market_states[i]), pos)
        exec_price = float(opens[i + 1])
        trade_date = dates[i + 1]

        if pos == 0 and action == ACTION_BUY and cash > 0.0:
            fee = cash * cost_rate
            investable = max(0.0, cash - fee)
            units = investable / exec_price
            entry_price = exec_price
            entry_fee = fee
            total_costs += fee
            cash = 0.0
            pos = 1
            trades.append(
                {
                    "date": trade_date,
                    "type": "BUY",
                    "price": round(exec_price, 2),
                    "units": round(units, 6),
                    "cost": round(fee, 2),
                    "pnl": 0.0,
                    "return_pct": 0.0,
                }
            )
        elif pos == 1 and action == ACTION_SELL and units > 0.0:
            gross = units * exec_price
            fee = gross * cost_rate
            net = gross - fee
            cost_basis = units * entry_price + entry_fee
            pnl = net - (units * entry_price) - entry_fee
            ret_pct = (pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0
            total_costs += fee
            trades.append(
                {
                    "date": trade_date,
                    "type": "SELL",
                    "price": round(exec_price, 2),
                    "units": round(units, 6),
                    "cost": round(fee, 2),
                    "pnl": round(pnl, 2),
                    "return_pct": round(ret_pct, 2),
                }
            )
            cash = net
            units = 0.0
            entry_price = 0.0
            entry_fee = 0.0
            pos = 0

        close_price = float(closes[i + 1])
        eq = cash + units * close_price
        bench_eq = bench_units * close_price

        peak_eq = max(peak_eq, eq)
        dd_pct = (eq / peak_eq - 1.0) * 100.0
        dr = (eq / prev_eq - 1.0) if prev_eq > 0 else 0.0
        prev_eq = eq

        equity_series.append(eq)
        benchmark_series.append(bench_eq)
        daily_returns.append(dr)
        curve.append(
            {
                "date": trade_date,
                "equity": round(eq, 2),
                "benchmark": round(bench_eq, 2),
                "close": round(close_price, 2),
                "drawdown": round(dd_pct, 2),
                "position": "LONG" if pos == 1 else "CASH",
            }
        )

    metrics = _compute_metrics(
        equity_series=equity_series,
        daily_returns=daily_returns,
        trades=trades,
        benchmark_series=benchmark_series,
        total_transaction_costs=total_costs,
        initial_cash=initial_cash,
    )
    return {
        "metrics": metrics,
        "equity_curve": curve,
        "trades": list(reversed(trades)),
    }


def train_and_evaluate(
    market_payload: dict[str, Any],
    episodes: int = 180,
    transaction_cost_bps: float = 10.0,
    initial_cash: float | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    """Train tabular Q-learning on 70% train, tune on 15% val, evaluate on 15% test."""
    t0 = time.perf_counter()
    symbol = market_payload["symbol"]
    currency = market_payload.get("currency", "USD")
    if initial_cash is None:
        initial_cash = 100_000.0 if currency == "INR" else 10_000.0

    df = compute_features(market_payload["bars"])
    n = len(df)
    if n < 200:
        raise ValueError(f"Insufficient post-warmup bars ({n}) for 70/15/15 chronological split.")

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    if train_end < 120 or (val_end - train_end) < 20 or (n - val_end) < 20:
        raise ValueError("Dataset too small for 70/15/15 split.")

    train_df = df.iloc[:train_end]
    bounds = fit_state_bounds(train_df)
    market_states = encode_market_states(df, bounds)

    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    vol_arr = df["vol_10d"].to_numpy(dtype=float)
    overnight_ret = np.zeros(n, dtype=float)
    intraday_ret = np.zeros(n, dtype=float)
    overnight_ret[:-1] = opens[1:] / closes[:-1] - 1.0
    intraday_ret[:-1] = closes[1:] / opens[1:] - 1.0

    cost_rate = float(transaction_cost_bps) / 10_000.0

    candidates = [
        {"alpha": 0.10, "gamma": 0.92, "risk_aversion": 0.10},
        {"alpha": 0.12, "gamma": 0.95, "risk_aversion": 0.15},
        {"alpha": 0.08, "gamma": 0.90, "risk_aversion": 0.25},
        {"alpha": 0.15, "gamma": 0.95, "risk_aversion": 0.05},
    ]

    total_work_episodes = len(candidates) * episodes
    completed_episodes = 0
    best_entry: dict[str, Any] | None = None
    tuning_results: list[dict[str, Any]] = []

    for idx, cfg in enumerate(candidates):
        def _ep_cb(ep: int, reward: float) -> None:
            nonlocal completed_episodes
            completed_episodes += 1
            if on_progress is not None and (ep % 10 == 0 or ep == episodes):
                pct = min(95.0, round(completed_episodes / max(1, total_work_episodes) * 90.0, 1))
                on_progress(
                    {
                        "phase": f"Training & tuning candidate {idx + 1}/{len(candidates)} (a={cfg['alpha']}, g={cfg['gamma']})",
                        "current_episode": completed_episodes,
                        "total_episodes": total_work_episodes,
                        "progress_pct": pct,
                        "latest_reward": round(reward * 100.0, 3),
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }
                )

        q_table, ep_rewards = _train_q_table(
            market_states=market_states,
            overnight_ret=overnight_ret,
            intraday_ret=intraday_ret,
            vol_arr=vol_arr,
            start=0,
            end=train_end,
            episodes=episodes,
            alpha=cfg["alpha"],
            gamma=cfg["gamma"],
            risk_aversion=cfg["risk_aversion"],
            cost_rate=cost_rate,
            seed=42 + idx,
            on_episode=_ep_cb,
            cancel_event=cancel_event,
        )

        val_eval = evaluate_split(
            df=df,
            market_states=market_states,
            q_table=q_table,
            start=train_end,
            end=val_end,
            cost_rate=cost_rate,
            initial_cash=initial_cash,
        )
        val_metrics = val_eval["metrics"]
        tuning_results.append(
            {
                **cfg,
                "val_sharpe": val_metrics["sharpe_ratio"],
                "val_return": val_metrics["total_return"],
                "val_max_drawdown": val_metrics["max_drawdown"],
                "val_trades": val_metrics["total_trades"],
            }
        )

        score = (val_metrics["sharpe_ratio"], val_metrics["total_return"])
        if best_entry is None or score > best_entry["score"]:
            best_entry = {
                "score": score,
                "cfg": cfg,
                "q_table": q_table,
                "ep_rewards": ep_rewards,
                "val_eval": val_eval,
            }

    assert best_entry is not None
    if on_progress is not None:
        on_progress(
            {
                "phase": "Evaluating selected policy on unseen 15% test dataset",
                "current_episode": total_work_episodes,
                "total_episodes": total_work_episodes,
                "progress_pct": 96.0,
                "latest_reward": round(best_entry["ep_rewards"][-1] * 100.0, 3),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
        )

    best_q = best_entry["q_table"]
    test_eval = evaluate_split(
        df=df,
        market_states=market_states,
        q_table=best_q,
        start=val_end,
        end=n,
        cost_rate=cost_rate,
        initial_cash=initial_cash,
    )

    latest_m = int(market_states[-1])
    s_flat = _state_id(latest_m, 0)
    s_long = _state_id(latest_m, 1)
    q_flat = best_q[s_flat]
    q_long = best_q[s_long]

    sig_flat = "BUY" if q_flat[ACTION_BUY] > q_flat[ACTION_HOLD] else "HOLD"
    sig_long = "SELL" if q_long[ACTION_SELL] > q_long[ACTION_HOLD] else "HOLD"
    if sig_flat == "BUY" and sig_long == "HOLD":
        primary_signal = "BUY"
    elif sig_long == "SELL" and sig_flat == "HOLD":
        primary_signal = "SELL"
    else:
        primary_signal = "HOLD"

    raw_r = np.asarray(best_entry["ep_rewards"], dtype=float) * 100.0
    win = max(1, len(raw_r) // 15)
    smoothed = np.convolve(raw_r, np.ones(win) / win, mode="same")
    reward_history = [
        {
            "episode": i + 1,
            "reward": round(float(r), 3),
            "smoothed": round(float(s), 3),
        }
        for i, (r, s) in enumerate(zip(raw_r, smoothed))
    ]

    dates_str = df["date"].dt.strftime("%Y-%m-%d").tolist()
    elapsed_sec = round(time.perf_counter() - t0, 2)
    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    visited_states = int(np.sum(np.any(best_q != 0.0, axis=1)))

    artifact = {
        "symbol": symbol,
        "name": market_payload.get("name", symbol),
        "market": market_payload.get("market", "US / Global"),
        "currency": currency,
        "source": market_payload["source"],
        "algorithm": "Tabular Q-Learning (Risk-Adjusted MDP)",
        "model_status": "trained",
        "trained_at": trained_at,
        "data_as_of": market_payload["as_of"],
        "latest_close": round(float(closes[-1]), 2),
        "execution_time_sec": elapsed_sec,
        "episodes": episodes,
        "total_candidate_episodes": total_work_episodes,
        "transaction_cost_bps": float(transaction_cost_bps),
        "initial_cash": float(initial_cash),
        "states_visited": visited_states,
        "total_states": N_STATES,
        "best_hyperparams": best_entry["cfg"],
        "tuning_results": tuning_results,
        "split_info": {
            "total_feature_rows": n,
            "train_rows": train_end,
            "train_range": f"{dates_str[0]} to {dates_str[train_end - 1]}",
            "val_rows": val_end - train_end,
            "val_range": f"{dates_str[train_end]} to {dates_str[val_end - 1]}",
            "test_rows": n - val_end,
            "test_range": f"{dates_str[val_end]} to {dates_str[-1]}",
        },
        "signals": {
            "primary_signal": primary_signal,
            "signal_if_flat": sig_flat,
            "signal_if_long": sig_long,
            "q_values_flat": {
                "HOLD": round(float(q_flat[ACTION_HOLD]), 5),
                "BUY": round(float(q_flat[ACTION_BUY]), 5),
            },
            "q_values_long": {
                "HOLD": round(float(q_long[ACTION_HOLD]), 5),
                "SELL": round(float(q_long[ACTION_SELL]), 5),
            },
        },
        "validation_metrics": best_entry["val_eval"]["metrics"],
        "test_metrics": test_eval["metrics"],
        "equity_curve": test_eval["equity_curve"],
        "trades": test_eval["trades"],
        "reward_history": reward_history,
        "bounds": bounds,
        "q_table": np.round(best_q, 6).tolist(),
    }

    save_model(artifact)
    return _public_model_view(artifact)


def _public_model_view(artifact: dict[str, Any]) -> dict[str, Any]:
    """Return full model evaluation view without dumping the raw 270x3 matrix unnecessarily."""
    return {k: v for k, v in artifact.items() if k not in {"q_table", "bounds"}}


def save_model(artifact: dict[str, Any]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = _model_path(artifact["symbol"])
    path.write_text(json.dumps(artifact), encoding="utf-8")


def load_model(symbol: str, latest_market_as_of: str | None = None) -> dict[str, Any] | None:
    path = _model_path(symbol)
    if not path.exists():
        return None
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        view = _public_model_view(artifact)
        view["model_status"] = "loaded"
        if latest_market_as_of:
            view["retrain_recommended"] = latest_market_as_of > str(artifact.get("data_as_of", ""))
        else:
            view["retrain_recommended"] = False
        return view
    except Exception:
        return None


def list_saved_models() -> list[dict[str, Any]]:
    if not MODELS_DIR.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(MODELS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            items.append(
                {
                    "symbol": data["symbol"],
                    "name": data.get("name", data["symbol"]),
                    "currency": data.get("currency", "USD"),
                    "trained_at": data.get("trained_at"),
                    "data_as_of": data.get("data_as_of"),
                    "primary_signal": data.get("signals", {}).get("primary_signal", "HOLD"),
                    "test_return": data.get("test_metrics", {}).get("total_return"),
                    "sharpe_ratio": data.get("test_metrics", {}).get("sharpe_ratio"),
                }
            )
        except Exception:
            continue
    return items
