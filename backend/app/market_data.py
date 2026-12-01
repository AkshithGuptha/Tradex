from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "market"
CACHE_TTL_SECONDS = 6 * 3600  # 6 hours
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9.^=-]{1,20}$")

STOCK_CATALOG: list[dict[str, str]] = [
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries Ltd", "market": "NSE (India)", "currency": "INR"},
    {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "market": "NSE (India)", "currency": "INR"},
    {"symbol": "INFY.NS", "name": "Infosys Ltd", "market": "NSE (India)", "currency": "INR"},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank Ltd", "market": "NSE (India)", "currency": "INR"},
    {"symbol": "SBIN.NS", "name": "State Bank of India", "market": "NSE (India)", "currency": "INR"},
    {"symbol": "AAPL", "name": "Apple Inc.", "market": "US (NASDAQ)", "currency": "USD"},
    {"symbol": "MSFT", "name": "Microsoft Corporation", "market": "US (NASDAQ)", "currency": "USD"},
    {"symbol": "NVDA", "name": "NVIDIA Corporation", "market": "US (NASDAQ)", "currency": "USD"},
    {"symbol": "TSLA", "name": "Tesla, Inc.", "market": "US (NASDAQ)", "currency": "USD"},
]
_CATALOG_BY_SYMBOL = {item["symbol"]: item for item in STOCK_CATALOG}


class MarketDataError(Exception):
    """Raised when real historical market data cannot be fetched or validated."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


def normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not cleaned or not SYMBOL_PATTERN.fullmatch(cleaned):
        raise MarketDataError(
            "Invalid ticker format. Use letters, digits, '.', '^', '=', or '-' (e.g. RELIANCE.NS, NVDA).",
            status_code=400,
        )
    return cleaned


def infer_stock_meta(symbol: str) -> dict[str, str]:
    if symbol in _CATALOG_BY_SYMBOL:
        return dict(_CATALOG_BY_SYMBOL[symbol])
    if symbol.endswith(".NS"):
        return {"symbol": symbol, "name": symbol[:-3], "market": "NSE (India)", "currency": "INR"}
    if symbol.endswith(".BO"):
        return {"symbol": symbol, "name": symbol[:-3], "market": "BSE (India)", "currency": "INR"}
    return {"symbol": symbol, "name": symbol, "market": "US / Global", "currency": "USD"}


def _cache_path(symbol: str, period: str) -> Path:
    safe = re.sub(r"[^A-Z0-9._-]", "_", symbol)
    return CACHE_DIR / f"{safe}_{period}.json"


def _read_cache(symbol: str, period: str) -> dict[str, Any] | None:
    path = _cache_path(symbol, period)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        age = time.time() - float(payload.get("cached_at_epoch", 0))
        if age <= CACHE_TTL_SECONDS and payload.get("bars"):
            payload["from_cache"] = True
            return payload
    except Exception:
        return None
    return None


def _write_cache(symbol: str, period: str, payload: dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(symbol, period)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _clean_ohlcv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        raise MarketDataError(
            f"No historical price data returned for '{symbol}'. Verify the ticker symbol (for NSE stocks append .NS).",
            status_code=404,
        )
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [str(c).strip().lower() for c in df.columns]

    date_col = "date" if "date" in df.columns else ("datetime" if "datetime" in df.columns else None)
    if date_col is None:
        raise MarketDataError(f"Market data for '{symbol}' is missing a date index.", status_code=502)
    if date_col != "date":
        df = df.rename(columns={date_col: "date"})

    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise MarketDataError(
            f"Market data for '{symbol}' is missing required OHLCV columns: {', '.join(missing)}.",
            status_code=502,
        )

    df = df[required].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "open", "high", "low", "close"]).sort_values("date")
    df["volume"] = df["volume"].fillna(0).astype(int)
    df = df.drop_duplicates(subset=["date"]).reset_index(drop=True)

    # Exclude today's incomplete intraday candle when sufficient completed history exists.
    today_utc = pd.Timestamp.now(tz="UTC").date()
    completed = df[df["date"].dt.date < today_utc].reset_index(drop=True)
    if len(completed) >= 250:
        df = completed

    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)].reset_index(drop=True)

    if len(df) < 250:
        raise MarketDataError(
            f"Insufficient completed trading history for '{symbol}' ({len(df)} bars found, minimum 250 required).",
            status_code=422,
        )
    return df


def fetch_historical_ohlcv(symbol: str, period: str = "5y", force_refresh: bool = False) -> dict[str, Any]:
    """Fetch genuine historical daily OHLCV prices from Yahoo Finance with disk caching."""
    sym = normalize_symbol(symbol)
    if not force_refresh:
        cached = _read_cache(sym, period)
        if cached is not None:
            return cached

    last_exc: Exception | None = None
    raw: pd.DataFrame | None = None
    for attempt in range(3):
        try:
            raw = yf.download(
                sym,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            if raw is not None and not raw.empty:
                break
        except Exception as exc:
            last_exc = exc
        if attempt < 2:
            time.sleep(0.8 * (attempt + 1))

    if raw is None or raw.empty:
        if last_exc is not None:
            msg = str(last_exc)
            lowered = msg.lower()
            if "rate" in lowered or "too many" in lowered or "429" in lowered:
                raise MarketDataError(
                    f"Yahoo Finance rate limit reached while fetching '{sym}'. Please wait and retry.",
                    status_code=429,
                ) from last_exc
            raise MarketDataError(
                f"Network or provider error fetching '{sym}' from Yahoo Finance: {msg}",
                status_code=503,
            ) from last_exc
        raise MarketDataError(
            f"No historical price data found for '{sym}'. Check that the ticker is valid on Yahoo Finance.",
            status_code=404,
        )

    df = _clean_ohlcv(raw, sym)
    meta = infer_stock_meta(sym)

    # Best-effort metadata lookup for custom tickers; never fail if metadata endpoint is throttled.
    if sym not in _CATALOG_BY_SYMBOL:
        try:
            ticker_obj = yf.Ticker(sym)
            fast = getattr(ticker_obj, "fast_info", None)
            if fast is not None:
                currency = fast.get("currency") if hasattr(fast, "get") else getattr(fast, "currency", None)
                if currency:
                    meta["currency"] = str(currency).upper()
                exchange = fast.get("exchange") if hasattr(fast, "get") else getattr(fast, "exchange", None)
                if exchange:
                    meta["market"] = str(exchange)
        except Exception:
            pass

    bars = [
        {
            "date": row.date.strftime("%Y-%m-%d"),
            "open": round(float(row.open), 2),
            "high": round(float(row.high), 2),
            "low": round(float(row.low), 2),
            "close": round(float(row.close), 2),
            "volume": int(row.volume),
        }
        for _, row in df.iterrows()
    ]

    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "symbol": sym,
        "name": meta["name"],
        "market": meta["market"],
        "currency": meta["currency"],
        "source": "Yahoo Finance (adjusted daily OHLCV)",
        "period": period,
        "fetched_at": fetched_at,
        "cached_at_epoch": time.time(),
        "as_of": bars[-1]["date"],
        "total_bars": len(bars),
        "from_cache": False,
        "bars": bars,
    }
    _write_cache(sym, period, payload)
    return payload
