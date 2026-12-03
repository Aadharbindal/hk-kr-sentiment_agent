"""Single-file interactive HTML report (Plotly), one section per exchange."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DIRECTION_COLOR = {"bullish": "#1a9850", "bearish": "#d73027", "neutral": "#878787"}


def _fig_html(fig: go.Figure) -> str:
    fig.update_layout(template="plotly_white", margin=dict(l=40, r=20, t=50, b=40))
    return fig.to_html(full_html=False, include_plotlyjs=False)


def ranking_chart(summary: pd.DataFrame, exchange: str) -> str:
    s = summary.sort_values("mentions")
    fig = go.Figure(
        go.Bar(
            x=s["mentions"],
            y=s["name"] + " (" + s["ticker"] + ")",
            orientation="h",
            marker_color=[DIRECTION_COLOR[d] for d in s["direction"]],
            text=[f"sentiment {v:+.2f} · {d}" for v, d in zip(s["sentiment_score"], s["direction"], strict=False)],
            textposition="auto",
        )
    )
    fig.update_layout(title=f"{exchange}: social mentions (colour = sentiment direction)", height=360)
    return _fig_html(fig)


def ticker_chart(ticker: str, name: str, features: pd.DataFrame, row: pd.Series) -> str:
    f = features[features["ticker"] == ticker].sort_values("bar_end_utc")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)
    fig.add_trace(
        go.Candlestick(
            x=f["bar_end_utc"],
            open=f["open"],
            high=f["high"],
            low=f["low"],
            close=f["close"],
            name="price",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    for level, color in (("support", "#1a9850"), ("resistance", "#d73027")):
        if pd.notna(row[level]):
            fig.add_hline(
                y=row[level],
                line_dash="dash",
                line_color=color,
                row=1,
                col=1,
                annotation_text=f"{level} {row[level]:,.2f}",
            )
    if pd.notna(row["pred_price_next"]):
        fig.add_trace(
            go.Scatter(
                x=[f["bar_end_utc"].iloc[-1] + pd.Timedelta("1h")],
                y=[row["pred_price_next"]],
                mode="markers",
                marker=dict(size=12, symbol="star", color="#4575b4"),
                name="n+1 prediction",
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Bar(
            x=f["bar_end_utc"],
            y=f["sentiment_weighted"],
            name="weighted sentiment",
            marker_color=["#1a9850" if v > 0 else "#d73027" for v in f["sentiment_weighted"]],
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=f"{name} ({ticker})",
        height=480,
        xaxis_rangeslider_visible=False,
        xaxis=dict(rangebreaks=[dict(bounds=["sat", "mon"])]),
    )
    return _fig_html(fig)


def accuracy_chart(predictions: pd.DataFrame, exchange: str) -> str:
    p = predictions.sort_values("bar_end_utc")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=p["actual_return"] * 1e4,
            y=p["pred_return_price_sent"] * 1e4,
            mode="markers",
            name="price+sentiment",
            opacity=0.6,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=p["actual_return"] * 1e4,
            y=p["pred_return_price_only"] * 1e4,
            mode="markers",
            name="price only",
            opacity=0.4,
        )
    )
    fig.update_layout(
        title=f"{exchange}: out-of-sample predicted vs actual next-bar return (bps)",
        xaxis_title="actual (bps)",
        yaxis_title="predicted (bps)",
        height=420,
    )
    return _fig_html(fig)


def coverage_table(posts: pd.DataFrame) -> pd.DataFrame:
    """Posts per source and ticker, with the time span they cover (UTC)."""
    if posts.empty:
        return pd.DataFrame(columns=["source", "ticker", "posts", "from_utc", "to_utc"])
    g = posts.groupby(["source", "ticker"])["ts_utc"]
    out = pd.DataFrame({"posts": g.size(), "from_utc": g.min(), "to_utc": g.max()}).reset_index()
    for col in ("from_utc", "to_utc"):
        out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M")
    return out


def top_posts(posts: pd.DataFrame, per_ticker: int = 3) -> pd.DataFrame:
    """Most-engaged posts per ticker, so a reader can judge the sentiment labels.
    Author names are left out on purpose."""
    if posts.empty:
        return pd.DataFrame()
    p = posts.assign(engagement=posts["likes"] + posts["dislikes"] + posts["reposts"] + posts["views"] / 100)
    p = p.sort_values("engagement", ascending=False).groupby("ticker").head(per_ticker)
    p = p.assign(text=p["text"].str.replace(r"\s+", " ", regex=True).str.slice(0, 160))
    return p[["ticker", "source", "sentiment", "direction", "text"]].sort_values("ticker")


def _table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, classes="tbl", float_format=lambda v: f"{v:,.4g}", na_rep="–", border=0)


def build_report(sections: list[dict], out_path: Path, demo: bool, scorer: str = "LexiconScorer") -> Path:
    """`sections`: one dict per exchange with summary, features, predictions, metrics."""
    parts = []
    for sec in sections:
        ex, summary = sec["exchange"], sec["summary"]
        parts.append(f"<h2>{html.escape(ex)}</h2>")
        parts.append("<h3>Tickers ranked by social mentions, then sentiment</h3>" + _table(summary))
        parts.append(ranking_chart(summary, ex))
        if "posts" in sec:
            parts.append("<h3>Data coverage by source</h3>" + _table(coverage_table(sec["posts"])))
        parts.append("<h3>Out-of-sample accuracy (walk-forward)</h3>" + _table(sec["metrics"]))
        if not sec["predictions"].empty:
            parts.append(accuracy_chart(sec["predictions"], ex))
        parts.append("<h3>Price, support/resistance, sentiment and n+1 prediction</h3>")
        for _, row in summary.iterrows():
            parts.append(ticker_chart(row["ticker"], row["name"], sec["features"], row))
        if "posts" in sec:
            parts.append("<h3>Most-engaged posts per ticker (to check the sentiment labels)</h3>")
            parts.append(_table(top_posts(sec["posts"])))

    banner = '<p class="warn">DEMO MODE: all data below is synthetic. Numbers are not results.</p>' if demo else ""
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>HKEX & KRX social sentiment report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:system-ui,sans-serif;max-width:1150px;margin:auto;padding:24px;color:#222}}
.tbl{{border-collapse:collapse;font-size:13px;width:100%;margin:8px 0 16px}}
.tbl th,.tbl td{{padding:5px 8px;border-bottom:1px solid #ddd;text-align:right}}
.tbl th{{background:#f4f4f4}} .warn{{background:#fff3cd;padding:10px;border-radius:6px}}
h2{{margin-top:40px;border-bottom:2px solid #333}}
</style></head><body>
<h1>HKEX & KRX social sentiment and next-bar price prediction</h1>
<p>Generated {stamp}. Sentiment from two social sources per exchange plus Exa news.
Sentiment scorer: <b>{html.escape(scorer)}</b>.
Predictions are illustrative research output, not investment advice.</p>{banner}
{"".join(parts)}
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path
