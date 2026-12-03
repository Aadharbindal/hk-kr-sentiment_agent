"""OHLCV price bars in UTC.

Two sources, chosen with PRICE_SOURCE:
* "yahoo" (default): Yahoo Finance through `yfinance`, free and keyless.
* "apify": the same Yahoo data through the Apify actor
  ponderable_hydrometer/yahoo-finance-scraper (~0.001 USD per bar), so that price
  ingestion is Apify-based as the brief describes. Yahoo is then fetched too and the
  two are cross-checked bar by bar (reports/price_crosscheck_<EXCHANGE>.csv).

Each bar gets a `bar_end_utc`: the moment its close price became public. Alignment and
the model only ever use information available at or before `bar_end_utc`.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from sentiment_agent.config import BAR_INTERVAL, LOOKBACK_DAYS, PROCESSED_DIR, REPORTS_DIR, Exchange
from sentiment_agent.schemas import PRICE_COLUMNS, require_columns

log = logging.getLogger(__name__)


def add_bar_end(bars: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Set bar_end_utc = min(bar start + interval, next bar's start).

    The `min` handles bars cut short by the lunch break or the close.
    """
    bars = bars.sort_values(["ticker", "bar_start_utc"]).copy()
    nominal_end = bars["bar_start_utc"] + pd.Timedelta(interval)
    next_start = bars.groupby("ticker")["bar_start_utc"].shift(-1)
    cut_short = next_start.notna() & (next_start < nominal_end)
    bars["bar_end_utc"] = nominal_end.where(~cut_short, next_start)
    return bars


PRICE_ACTOR = "ponderable_hydrometer/yahoo-finance-scraper"


def _parse_bar_time(item: dict) -> pd.Timestamp:
    """The actor's bar time: unix seconds or milliseconds, or an ISO date string."""
    value = item.get("timestamp") or item.get("date")
    if isinstance(value, int | float):
        return pd.to_datetime(value, unit="ms" if value > 1e12 else "s", utc=True)
    return pd.to_datetime(value, utc=True, errors="coerce")


def fetch_prices_apify(exchange: Exchange) -> pd.DataFrame:
    """Hourly bars for every asset of `exchange`, through one Apify run."""
    from sentiment_agent.ingest.apify_runner import run_actor

    run_input = {
        "mode": "historical",
        "symbols": [a.yahoo_symbol for a in exchange.assets],
        "range": "1mo",
        "interval": BAR_INTERVAL,
    }
    by_symbol = {a.yahoo_symbol: a.ticker for a in exchange.assets}
    rows = []
    for item in run_actor(PRICE_ACTOR, run_input):
        if item.get("symbol") not in by_symbol or item.get("close") is None:
            continue  # dividend/split rows and other symbols
        rows.append(
            {
                "exchange": exchange.code,
                "ticker": by_symbol[item["symbol"]],
                "bar_start_utc": _parse_bar_time(item),
                **{k: item.get(k) for k in ("open", "high", "low", "close", "volume")},
            }
        )
    bars = pd.DataFrame(rows).dropna(subset=["bar_start_utc", "close"])
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=LOOKBACK_DAYS + 5)
    bars = bars[bars["bar_start_utc"] >= start].drop_duplicates(["ticker", "bar_start_utc"])
    return add_bar_end(bars, BAR_INTERVAL)[PRICE_COLUMNS]


def cross_check(primary: pd.DataFrame, reference: pd.DataFrame, code: str) -> pd.DataFrame:
    """Compare closes of two price sources on matching bars; save and log the gap."""
    both = primary.merge(reference, on=["ticker", "bar_start_utc"], suffixes=("_apify", "_yahoo"))
    both["close_gap_pct"] = (both["close_apify"] / both["close_yahoo"] - 1).abs() * 100
    summary = both.groupby("ticker").agg(
        bars_matched=("close_gap_pct", "size"),
        median_gap_pct=("close_gap_pct", "median"),
        max_gap_pct=("close_gap_pct", "max"),
    )
    summary["bars_apify"] = primary.groupby("ticker").size()
    summary["bars_yahoo"] = reference.groupby("ticker").size()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.reset_index().to_csv(REPORTS_DIR / f"price_crosscheck_{code}.csv", index=False)
    log.info("%s price cross-check, Apify vs Yahoo:\n%s", code, summary.round(4).to_string())
    return summary


def fetch_prices(exchange: Exchange) -> pd.DataFrame:
    """Recent bars for every asset of `exchange`, from PRICE_SOURCE (see module docstring)."""
    if os.getenv("PRICE_SOURCE", "yahoo") != "apify":
        return fetch_prices_yahoo(exchange)
    bars = fetch_prices_apify(exchange)
    try:
        cross_check(bars, fetch_prices_yahoo(exchange, save=False), exchange.code)
    except Exception as exc:  # the cross-check is a bonus; never fail the run on it
        log.warning("Price cross-check skipped: %s", exc)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(PROCESSED_DIR / f"prices_{exchange.code}.parquet", index=False)
    return bars


def fetch_prices_yahoo(exchange: Exchange, save: bool = True) -> pd.DataFrame:
    """Download recent bars for every asset of `exchange` from Yahoo Finance."""
    import yfinance as yf  # lazy import: demo mode does not need network access

    frames = []
    period = f"{LOOKBACK_DAYS + 5}d"  # a few extra days so early posts have bars
    for asset in exchange.assets:
        hist = yf.Ticker(asset.yahoo_symbol).history(period=period, interval=BAR_INTERVAL)
        if hist.empty:
            log.warning("No price data for %s", asset.yahoo_symbol)
            continue
        df = hist.reset_index().rename(columns=str.lower)
        time_col = "datetime" if "datetime" in df.columns else "date"
        df["bar_start_utc"] = pd.to_datetime(df[time_col]).dt.tz_convert("UTC")
        df["exchange"] = exchange.code
        df["ticker"] = asset.ticker
        frames.append(df)

    bars = pd.concat(frames, ignore_index=True)
    bars = add_bar_end(bars, BAR_INTERVAL)[PRICE_COLUMNS]
    require_columns(bars, PRICE_COLUMNS, "prices")
    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(PROCESSED_DIR / f"prices_{exchange.code}.parquet", index=False)
    return bars
