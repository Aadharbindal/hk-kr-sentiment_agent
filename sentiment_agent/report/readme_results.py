"""Rewrite the README "## Results" section from the CSVs of the latest live run.

    python -m sentiment_agent.report.readme_results

Run automatically by the Live run workflow, so the numbers in the README always come
from code in this repo and never from hand-copying.
"""

from __future__ import annotations

import json

import pandas as pd

from sentiment_agent.config import EXCHANGES, REPORTS_DIR, ROOT
from sentiment_agent.ingest.snapshot import SNAPSHOT_DIR

README = ROOT / "README.md"
REPORT_URL = "https://aadharbindal.github.io/hk-kr-sentiment_agent/"


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _read(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    return pd.read_csv(path, dtype={"ticker": str}) if path.exists() else None


def markdown_table(df: pd.DataFrame) -> str:
    """A small markdown table writer (avoids an extra dependency)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join("–" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def ticker_rows(summary: pd.DataFrame) -> list[str]:
    rows = []
    for _, r in summary.iterrows():
        holder = "–" if pd.isna(r.holder_sentiment) else f"{r.holder_sentiment:+.2f}"
        forecast = "–" if pd.isna(r.pred_price_next) else f"{r.pred_price_next:,.2f} ({r.pred_return_next_pct:+.2f}%)"
        rows.append(
            f"| {r.exchange} | {r.ticker} | {r['name']} | {r.current_price:,.2f} | {int(r.mentions)} | "
            f"{r.sentiment_score:+.3f} | {r.direction} | {int(r.verified_holder_posts)} | {holder} | "
            f"{r.support:,.2f} / {r.resistance:,.2f} | {forecast} | {r.suggested_position} |"
        )
    return rows


def metric_rows(code: str, metrics: pd.DataFrame) -> list[str]:
    labels = {"naive": "naive (last close)", "momentum": "momentum", "price_only": "ridge, price only",
              "price_sent": "ridge, price + sentiment"}  # fmt: skip
    rows = []
    for _, r in metrics.iterrows():
        direction = (
            "–"
            if pd.isna(r.directional_acc)
            else (f"{_pct(r.directional_acc)} ({_pct(r.dir_acc_ci_low)}–{_pct(r.dir_acc_ci_high)})")
        )
        rows.append(
            f"| {code} | {labels.get(r.model, r.model)} | {int(r.n_test)} | {r.mape_pct:.2f}% | "
            f"{r.mae_return_bps:.0f} | {direction} |"
        )
    return rows


def verdict(metrics_by_code: dict[str, pd.DataFrame]) -> list[str]:
    """Plain-language reading of the metrics, derived from the numbers, not written by hand."""
    lines = []
    for code, m in metrics_by_code.items():
        m = m.set_index("model")
        naive = m.loc["naive", "mape_pct"]
        beats = [k for k in ("momentum", "price_only", "price_sent") if m.loc[k, "mape_pct"] < naive]
        above = [k for k in ("momentum", "price_only", "price_sent") if m.loc[k, "dir_acc_ci_low"] > 0.5]
        below = [k for k in ("momentum", "price_only", "price_sent") if m.loc[k, "dir_acc_ci_high"] < 0.5]
        lift = m.loc["price_sent", "mape_pct"] < m.loc["price_only", "mape_pct"]
        price = (
            ("models beating the naive price error: " + ", ".join(beats))
            if beats
            else ("no model beats the naive forecast on price error")
        )
        direction = (
            ("direction better than chance: " + ", ".join(above))
            if above
            else ("no model calls the direction better than chance")
        )
        worse = f"; reliably worse than chance: {', '.join(below)}" if below else ""
        sentiment = "lowered" if lift else "did not lower"
        lines.append(
            f"- **{code}:** {price}; {direction}{worse}; sentiment {sentiment} the error of the price-only model."
        )
    return lines


def build_section() -> str:
    meta_path = SNAPSHOT_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    summaries, metrics = [], {}
    for ex in EXCHANGES:
        s, m = _read(f"summary_{ex.code}.csv"), _read(f"metrics_{ex.code}.csv")
        if s is not None and m is not None:
            summaries.append(s)
            metrics[ex.code] = m
    parts = [
        "## Results",
        "",
        "*This section is regenerated from `reports/*.csv` by `sentiment_agent/report/readme_results.py` after "
        "every live run.*",
        "",
        f"Live run of {meta.get('taken_at_utc', 'n/a')} UTC, sentiment scorer `{meta.get('scorer', 'n/a')}`, "
        f"last 10 days, hourly bars. Interactive report: {REPORT_URL} · replay it: `make replay`.",
        "",
        "**Per-ticker snapshot (sorted by mentions within each exchange).**",
        "",
        "| Exch. | Ticker | Name | Price | Mentions | Sentiment | Direction | Verified holders | Holder sentiment "
        "| Support / resistance | n+1 forecast | Suggested |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *[row for s in summaries for row in ticker_rows(s)],
        "",
        "**Out-of-sample next-bar forecasts (walk-forward, pooled per exchange).**",
        "",
        "| Exchange | Model | Test bars | MAPE (price) | MAE (bps) | Directional accuracy (95% CI) |",
        "|---|---|---|---|---|---|",
        *[row for code, m in metrics.items() for row in metric_rows(code, m)],
        "",
        "**Reading.**",
        *verdict(metrics),
        "- Ten days of hourly bars give a few hundred test points per exchange, Hong Kong forums yield few on-topic",
        "  posts, and free sentiment models read slang poorly (see the bake-off). A null result here is evidence of",
        "  a weak signal at this horizon and sample size, not proof that crowd sentiment never matters. Lengthen",
        "  `LOOKBACK_DAYS`, run with `scale=large`, or use the `llm` scorer, and the same test reports the change.",
        "",
    ]
    bakeoff = _read("sentiment_bakeoff.csv")
    if bakeoff is not None:
        parts += [
            "**Sentiment bake-off** (45 hand-labelled relevant posts; winner chosen by balanced accuracy, so it is",
            "flattered by being picked on the same posts it is scored on):",
            "",
            markdown_table(bakeoff),
            "",
        ]
    checks = [c for c in (_read(f"price_crosscheck_{ex.code}.csv") for ex in EXCHANGES) if c is not None]
    if checks:
        parts += ["**Price cross-check, Apify vs Yahoo** (absolute close difference on matching bars):", "",
                  markdown_table(pd.concat(checks).round(4)), ""]  # fmt: skip
    return "\n".join(parts) + "\n"


def update_readme() -> None:
    text = README.read_text(encoding="utf-8")
    start, end = text.index("## Results"), text.index("## Limitations")
    README.write_text(text[:start] + build_section() + text[end:], encoding="utf-8")


if __name__ == "__main__":
    update_readme()
