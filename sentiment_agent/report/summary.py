"""Per-ticker summary: the table the brief asks for in section 2."""

from __future__ import annotations

import pandas as pd

from sentiment_agent.config import Exchange
from sentiment_agent.features.levels import support_resistance
from sentiment_agent.nlp.sentiment import label_direction

# A suggested stance needs the model and the crowd to agree, and a move larger
# than typical noise. Otherwise: no position. This is illustrative, not advice.
MIN_EDGE = 0.0005  # 5 basis points


def suggested_position(pred_return: float, sentiment: float) -> str:
    """Long/short bias only when the model's forecast and the crowd's direction agree."""
    crowd = label_direction(sentiment)
    if pred_return > MIN_EDGE and crowd == "bullish":
        return "long bias"
    if pred_return < -MIN_EDGE and crowd == "bearish":
        return "short bias"
    return "no position"


def ticker_summary(
    exchange: Exchange, bars: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame, next_preds: pd.DataFrame
) -> pd.DataFrame:
    names = {a.ticker: a.name for a in exchange.assets}
    rows = []
    for ticker, tbars in bars.groupby("ticker"):
        tposts = posts[(posts["ticker"] == ticker) & posts["is_relevant"]]
        levels = support_resistance(tbars, exchange.timezone)
        pred = next_preds[next_preds["ticker"] == ticker]
        pred_return = float(pred["pred_return"].iloc[0]) if not pred.empty else 0.0
        sentiment = float(tposts["sentiment"].mean()) if not tposts.empty else 0.0
        n_pos = (tposts["author_position"] != "none").sum()
        holders = tposts[tposts["holder_verified"].fillna(False).astype(bool)]
        by_source = tposts.groupby("source").size()
        news_sent = news.loc[news["ticker"] == ticker, "sentiment"]
        # Divergence: the crowd and the news disagree in direction (a contrarian flag).
        divergence = (
            not news_sent.empty
            and label_direction(sentiment) != "neutral"
            and label_direction(float(news_sent.mean())) not in ("neutral", label_direction(sentiment))
        )
        rows.append(
            {
                "exchange": exchange.code,
                "ticker": ticker,
                "name": names.get(ticker, ticker),
                "current_price": levels["current_price"],
                "mentions": len(tposts),
                "mentions_by_source": ", ".join(f"{s}:{n}" for s, n in by_source.items()),
                "first_post_utc": tposts["ts_utc"].min() if len(tposts) else None,
                "sentiment_score": round(sentiment, 3),
                "direction": label_direction(sentiment),
                "bull_pct": round((tposts["direction"] == "bullish").mean() * 100, 1) if len(tposts) else None,
                "crowd_long_pct": round((tposts["author_position"] == "long").sum() / n_pos * 100, 1)
                if n_pos
                else None,
                "verified_holder_posts": len(holders),
                "holder_sentiment": round(float(holders["sentiment"].mean()), 3) if len(holders) else None,
                "crowd_vs_news_divergence": bool(divergence),
                "suggested_position": suggested_position(pred_return, sentiment),
                "support": levels["support"],
                "resistance": levels["resistance"],
                "pred_return_next_pct": round(pred_return * 100, 3),
                "pred_price_next": float(pred["pred_price_next"].iloc[0]) if not pred.empty else None,
                "news_articles": int((news["ticker"] == ticker).sum()),
                "news_sentiment": round(float(news_sent.mean()), 3) if not news_sent.empty else None,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["mentions", "sentiment_score"], ascending=False).reset_index(drop=True)
