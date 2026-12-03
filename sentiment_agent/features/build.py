"""Turn scored posts, news and prices into one model-ready table.

One row = one ticker at one bar. Every feature uses information available at
`bar_end_utc`. The target is the return of the NEXT bar of the same ticker.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_FEATURES = ["ret_1", "ret_3", "ret_6", "volatility_6", "range_pct", "volume_z"]
SENTIMENT_FEATURES = [
    "mentions",
    "mentions_z",
    "sentiment_mean",
    "sentiment_weighted",
    "bull_ratio",
    "sentiment_dispersion",
    "sentiment_ema",
    "news_sentiment",
]


def _post_weights(posts: pd.DataFrame) -> pd.Series:
    """Engagement and reach weight, log-scaled so one viral post cannot dominate."""
    engagement = posts["likes"] + posts["dislikes"] + 2 * posts["reposts"] + 0.01 * posts["views"]
    return (1 + np.log1p(engagement)) * (1 + np.log1p(posts["author_followers"])) * posts["confidence"].clip(0.1)


def aggregate_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """Per ticker per bar: mention count and sentiment statistics."""
    posts = posts[posts["is_relevant"] & posts["bar_end_utc"].notna()].copy()
    posts["w"] = _post_weights(posts)
    posts["ws"] = posts["w"] * posts["sentiment"]
    posts["is_bull"] = (posts["direction"] == "bullish").astype(float)
    posts["is_dir"] = (posts["direction"] != "neutral").astype(float)
    grouped = posts.groupby(["ticker", "bar_end_utc"])
    out = grouped.agg(
        mentions=("text", "size"),
        sentiment_mean=("sentiment", "mean"),
        sentiment_dispersion=("sentiment", "std"),
        ws=("ws", "sum"),
        w=("w", "sum"),
        bulls=("is_bull", "sum"),
        directional=("is_dir", "sum"),
        crowd_long=("author_position", lambda s: (s == "long").sum()),
        crowd_short=("author_position", lambda s: (s == "short").sum()),
    ).reset_index()
    out["sentiment_weighted"] = out["ws"] / out["w"]
    out["bull_ratio"] = (out["bulls"] / out["directional"]).where(out["directional"] > 0, 0.5)
    return out.drop(columns=["ws", "w", "bulls", "directional"])


def aggregate_news(news: pd.DataFrame) -> pd.DataFrame:
    news = news[news["bar_end_utc"].notna()]
    return news.groupby(["ticker", "bar_end_utc"])["sentiment"].mean().rename("news_sentiment_raw").reset_index()


def build_feature_table(bars: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    """Join prices with sentiment aggregates and compute features and target."""
    df = bars.sort_values(["ticker", "bar_end_utc"]).copy()
    df = df.merge(aggregate_posts(posts), on=["ticker", "bar_end_utc"], how="left")
    df = df.merge(aggregate_news(news), on=["ticker", "bar_end_utc"], how="left")

    g = df.groupby("ticker", group_keys=False)
    # --- price features (past and present only) ---
    df["ret_1"] = g["close"].pct_change(1)
    df["ret_3"] = g["close"].pct_change(3)
    df["ret_6"] = g["close"].pct_change(6)
    df["volatility_6"] = g["ret_1"].transform(lambda s: s.rolling(6, min_periods=3).std())
    df["range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["volume_z"] = g["volume"].transform(lambda s: (s - s.expanding().mean()) / s.expanding().std())

    # --- sentiment features ---
    for col in ("mentions", "crowd_long", "crowd_short"):
        df[col] = df[col].fillna(0)
    df["sentiment_mean"] = df["sentiment_mean"].fillna(0)
    df["sentiment_weighted"] = df["sentiment_weighted"].fillna(0)
    df["sentiment_dispersion"] = df["sentiment_dispersion"].fillna(0)
    df["bull_ratio"] = df["bull_ratio"].fillna(0.5)
    # Expanding stats use only the past, so the z-score has no look-ahead.
    mean_past = g["mentions"].transform(lambda s: s.expanding().mean().shift(1))
    std_past = g["mentions"].transform(lambda s: s.expanding().std().shift(1))
    df["mentions_z"] = ((df["mentions"] - mean_past) / std_past.replace(0, np.nan)).fillna(0)
    df["sentiment_ema"] = g["sentiment_weighted"].transform(lambda s: s.ewm(halflife=3).mean())
    # News is sparse: carry the latest article sentiment forward.
    df["news_sentiment"] = g["news_sentiment_raw"].transform(lambda s: s.ffill()).fillna(0)

    # --- target: next bar's return, and when that return becomes known ---
    df["next_close"] = g["close"].shift(-1)
    df["target_return"] = df["next_close"] / df["close"] - 1
    df["target_known_at"] = g["bar_end_utc"].shift(-1)

    feature_cols = PRICE_FEATURES + SENTIMENT_FEATURES
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    # Bound heavy-tailed features so one burst of posts or volume cannot dominate a linear model.
    df["mentions"] = np.log1p(df["mentions"])
    df["mentions_z"] = df["mentions_z"].clip(-3, 3)
    df["volume_z"] = df["volume_z"].clip(-3, 3)
    return df
