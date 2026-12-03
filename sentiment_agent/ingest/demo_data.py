"""Synthetic data for `make demo`: runs the full pipeline with no API keys.

THIS DATA IS FAKE. It exists so a reviewer can run the code in 30 seconds and so
tests have realistic inputs. A small sentiment -> next-return signal is planted
on purpose: if the model cannot find a signal we know is there, the pipeline is
broken. Never report demo numbers as results.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from sentiment_agent.config import LOOKBACK_DAYS, RANDOM_SEED, Exchange
from sentiment_agent.ingest.prices import add_bar_end
from sentiment_agent.schemas import NEWS_COLUMNS, POST_COLUMNS, PRICE_COLUMNS

# Hourly bar start times in local exchange time (simplified sessions).
SESSION_STARTS = {
    "HKEX": [time(9, 30), time(10, 30), time(11, 30), time(13, 0), time(14, 0), time(15, 0)],
    "KRX": [time(9, 0), time(10, 0), time(11, 0), time(12, 0), time(13, 0), time(14, 0), time(15, 0)],
}
START_PRICE = {
    "0700": 420,
    "9988": 85,
    "3690": 130,
    "1810": 45,
    "0005": 95,
    "005930": 72000,
    "000660": 190000,
    "005380": 230000,
    "035420": 190000,
    "035720": 40000,
}

BULL_TEXT = [
    "{k} looking strong, adding more 加倉",
    "{k} breakout soon, bought calls",
    "{k} 매수 갑니다 상승",
    "{k} 好正 升定 long",
    "{k} earnings beat, very bullish",
]
BEAR_TEXT = [
    "{k} looks weak, sold everything",
    "{k} 跌定 走先 short",
    "{k} 매도 하락 손절",
    "{k} downgrade incoming, bearish",
    "{k} 劈價 好淡",
]
NEUTRAL_TEXT = ["anyone watching {k} today?", "{k} 今日點睇", "{k} 오늘 어때요", "{k} flat again"]


def _trading_days(end: datetime, days: int) -> list[datetime]:
    out, day = [], end.date()
    while len(out) < days:
        if day.weekday() < 5:
            out.append(day)
        day -= timedelta(days=1)
    return sorted(out)


def make_demo_exchange(exchange: Exchange, end: datetime) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (posts, news, prices) for one exchange."""
    rng = np.random.default_rng(RANDOM_SEED + len(exchange.code))
    tz = ZoneInfo(exchange.timezone)
    days = _trading_days(end, LOOKBACK_DAYS)

    price_rows, post_rows, news_rows = [], [], []
    for asset in exchange.assets:
        price = float(START_PRICE[asset.ticker])
        mood = prev_mood = 0.0  # latent crowd mood, slowly drifting
        keyword = asset.keywords[1]
        for day in days:
            for start in SESSION_STARTS[exchange.code]:
                bar_start = datetime.combine(day, start, tz).astimezone(ZoneInfo("UTC"))
                mood = 0.8 * mood + rng.normal(0, 0.35)

                # Posts written during this bar reflect the current mood.
                for _ in range(rng.poisson(4 + 6 * abs(mood))):
                    p_bull = 1 / (1 + np.exp(-3 * mood))
                    roll = rng.random()
                    bank = BULL_TEXT if roll < p_bull * 0.8 else BEAR_TEXT if roll < 0.8 else NEUTRAL_TEXT
                    source = exchange.sources[int(rng.integers(0, 2))].name
                    post_rows.append(
                        {
                            "source": source,
                            "exchange": exchange.code,
                            "ticker": asset.ticker,
                            "post_id": f"{source}-{len(post_rows)}",
                            "ts_utc": bar_start + timedelta(minutes=float(rng.uniform(0, 59))),
                            "text": str(rng.choice(bank)).format(k=keyword),
                            "likes": int(rng.poisson(5)),
                            "dislikes": int(rng.poisson(1)),
                            "reposts": int(rng.poisson(1)),
                            "views": int(rng.poisson(200)),
                            "author_id": f"user{rng.integers(0, 300)}",
                            "author_followers": int(rng.lognormal(4, 1.5)),
                            "holder_verified": bool(source == "naver" and rng.random() < 0.2),
                            "url": None,
                        }
                    )

                # Planted signal: this bar's return depends on the PREVIOUS bar's mood,
                # so posts in bar t carry information about the return of bar t+1.
                ret = 0.004 * prev_mood + rng.normal(0, 0.005)
                prev_mood = mood
                open_ = price
                price = price * (1 + ret)
                high = max(open_, price) * (1 + abs(rng.normal(0, 0.002)))
                low = min(open_, price) * (1 - abs(rng.normal(0, 0.002)))
                price_rows.append(
                    {
                        "exchange": exchange.code,
                        "ticker": asset.ticker,
                        "bar_start_utc": bar_start,
                        "open": open_,
                        "high": high,
                        "low": low,
                        "close": price,
                        "volume": int(rng.integers(1e5, 1e6)),
                    }
                )
            if rng.random() < 0.5:
                news_rows.append(
                    {
                        "exchange": exchange.code,
                        "ticker": asset.ticker,
                        "ts_utc": datetime.combine(day, time(7, 0), tz).astimezone(ZoneInfo("UTC")),
                        "title": f"{asset.name} {'beats' if mood > 0 else 'misses'} expectations (synthetic)",
                        "text": "Synthetic demo article.",
                        "url": None,
                    }
                )

    prices = pd.DataFrame(price_rows)
    prices["bar_start_utc"] = pd.to_datetime(prices["bar_start_utc"], utc=True)
    prices = add_bar_end(prices, "1h")[PRICE_COLUMNS]
    posts = pd.DataFrame(post_rows, columns=POST_COLUMNS)
    posts["ts_utc"] = pd.to_datetime(posts["ts_utc"], utc=True)
    news = pd.DataFrame(news_rows, columns=NEWS_COLUMNS)
    news["ts_utc"] = pd.to_datetime(news["ts_utc"], utc=True)
    return posts, news, prices
