"""End-to-end pipeline: ingest -> sentiment -> align -> features -> model -> report.

python -m sentiment_agent.run_pipeline --demo      # synthetic data, no keys
python -m sentiment_agent.run_pipeline             # live: Apify + Exa + Yahoo
python -m sentiment_agent.run_pipeline --scorer llm
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime

import pandas as pd

from sentiment_agent.config import EXCHANGES, PROCESSED_DIR, REPORTS_DIR, SNAPSHOT_SOURCES, Exchange
from sentiment_agent.features.align import align_to_bars
from sentiment_agent.features.build import PRICE_FEATURES, SENTIMENT_FEATURES, build_feature_table
from sentiment_agent.ingest import snapshot
from sentiment_agent.model.walk_forward import fit_and_predict_next, walk_forward
from sentiment_agent.nlp.relevance import is_relevant
from sentiment_agent.nlp.sentiment import make_scorer, score_frame
from sentiment_agent.report.build_report import build_report
from sentiment_agent.report.summary import ticker_summary

log = logging.getLogger("pipeline")


def load_data(exchange: Exchange, demo: bool, replay: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if replay:
        return snapshot.load(exchange.code)
    if demo:
        from sentiment_agent.ingest.demo_data import make_demo_exchange

        return make_demo_exchange(exchange, end=datetime(2026, 12, 1, tzinfo=UTC))
    from sentiment_agent.ingest.exa_news import fetch_exchange_news
    from sentiment_agent.ingest.prices import fetch_prices
    from sentiment_agent.ingest.social import scrape_exchange

    posts, news, bars = scrape_exchange(exchange), fetch_exchange_news(exchange), fetch_prices(exchange)
    snapshot.save(exchange.code, posts, news, bars)  # so the run can be replayed without credits
    return posts, news, bars


def run_exchange(exchange: Exchange, demo: bool, scorer, replay: bool = False) -> dict:
    posts, news, bars = load_data(exchange, demo, replay)
    log.info("%s: %d posts, %d news, %d bars", exchange.code, len(posts), len(news), len(bars))

    posts = score_frame(posts, scorer)
    if not posts.empty:  # drop spam and off-topic posts (see nlp/relevance.py)
        rule = [is_relevant(t, src) for t, src in zip(posts["text"], posts["source"], strict=True)]
        posts["is_relevant"] = posts["is_relevant"].astype(bool) & pd.Series(rule, index=posts.index)
        kept = posts.groupby("source")["is_relevant"].agg(["sum", "size"])
        log.info("%s relevance filter (kept / scraped):\n%s", exchange.code, kept.to_string())
    posts = align_to_bars(posts, bars)
    news = align_to_bars(score_frame(news.assign(text=news["title"] + ". " + news["text"]), scorer), bars)
    # Time-series features use only sources that cover the whole window. Naver returns the
    # newest 150 posts per stock (a few hours), so it is a snapshot for the ranking, not a series.
    series_posts = posts[~posts["source"].isin(SNAPSHOT_SOURCES)]
    features = build_feature_table(bars, series_posts, news)

    wf = walk_forward(features)
    next_preds = fit_and_predict_next(features, PRICE_FEATURES + SENTIMENT_FEATURES)
    summary = ticker_summary(exchange, bars, posts, news, next_preds)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{exchange.code}{'_demo' if demo else '_replay' if replay else ''}"
    posts.to_parquet(PROCESSED_DIR / f"posts_{tag}.parquet", index=False)
    features.to_parquet(PROCESSED_DIR / f"features_{tag}.parquet", index=False)
    summary.to_csv(REPORTS_DIR / f"summary_{tag}.csv", index=False)
    wf.metrics.to_csv(REPORTS_DIR / f"metrics_{tag}.csv", index=False)
    log.info("%s metrics:\n%s", exchange.code, wf.metrics.round(4).to_string(index=False))
    # A small sample of scored posts, committed with the results so reviewers can judge the
    # sentiment labels. Author names and links are dropped.
    sample = posts.drop(columns=["author_id", "url"]).sample(min(40, len(posts)), random_state=0)
    sample.to_csv(REPORTS_DIR / f"posts_sample_{tag}.csv", index=False)
    return {
        "exchange": exchange.code,
        "summary": summary,
        "features": features,
        "posts": posts,
        "predictions": wf.predictions,
        "metrics": wf.metrics.round(4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="use synthetic data (no API keys needed)")
    mode.add_argument("--replay", action="store_true", help="rerun on the data saved by the last live run")
    parser.add_argument(
        "--scorer",
        default=None,
        help="lexicon | hybrid | nli | llm | auto (bake-off on hand labels, live default) | a candidate "
        "name from nlp/sentiment.py. Default: lexicon, or the scorer saved with the snapshot in --replay.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    scorer_choice = args.scorer
    if args.replay:
        saved = snapshot.prepare_replay()
        scorer_choice = scorer_choice or saved
    scorer = make_scorer(scorer_choice or "lexicon")
    name_of_scorer = getattr(scorer, "name", "lexicon")
    log.info("Sentiment scorer: %s", name_of_scorer)
    sections = [run_exchange(ex, args.demo, scorer, args.replay) for ex in EXCHANGES]
    if not args.demo and not args.replay:
        snapshot.save_meta(name_of_scorer)
    name = "report_demo.html" if args.demo else "report_replay.html" if args.replay else "report.html"
    path = build_report(sections, REPORTS_DIR / name, demo=args.demo, scorer=name_of_scorer)
    if getattr(scorer, "fallback_count", 0):
        log.warning("%d texts were scored by the lexicon after the NLI time budget ran out", scorer.fallback_count)
    log.info("Report written to %s", path)


if __name__ == "__main__":
    main()
