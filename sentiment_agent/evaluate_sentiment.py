"""Measure the relevance filter and the sentiment scorers against hand labels.

    python -m sentiment_agent.evaluate_sentiment            # stored scores, no download
    python -m sentiment_agent.evaluate_sentiment --models   # bake-off of every free model

`--scorer auto` in the pipeline runs the same bake-off and uses the winner. Choosing a
scorer on the same 45 posts it is measured on flatters the winner (selection bias); the
README says so next to the numbers.

data/eval/labelled_posts.csv holds 80 live posts (40 per exchange, sampled at random by
the pipeline on 3 Dec 2026). Each was labelled by reading it: relevant to the stock or
not, and bullish / bearish / neutral. `nli_sentiment` is the score the NLI model gave in
that live run, stored so this script needs no model download.

Caveats, stated in the README too: 80 posts is small (45 relevant), labels come from one
annotator (reviewed by the author), and the
relevance rules were written after reading these posts, so their score is in-sample.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from sentiment_agent.config import DATA_DIR, REPORTS_DIR
from sentiment_agent.nlp.relevance import is_relevant
from sentiment_agent.nlp.sentiment import CANDIDATES, HybridScorer, LexiconScorer, ModelScorer, label_direction

log = logging.getLogger(__name__)

EVAL_FILE = DATA_DIR / "eval" / "labelled_posts.csv"


def relevance_metrics(ev: pd.DataFrame) -> dict:
    predicted = pd.Series([is_relevant(t, s) for t, s in zip(ev["text"], ev["source"], strict=True)])
    actual = ev["relevant"].astype(bool).reset_index(drop=True)
    tp = int((predicted & actual).sum())
    return {
        "posts": len(ev),
        "share_relevant_without_filter": round(float(actual.mean()), 3),
        "precision_with_filter": round(tp / max(int(predicted.sum()), 1), 3),
        "recall": round(tp / max(int(actual.sum()), 1), 3),
    }


def scorer_metrics(ev: pd.DataFrame) -> pd.DataFrame:
    rel = ev[ev["relevant"].astype(bool)].copy()
    lex = LexiconScorer().score(rel["text"].tolist())
    rel["lexicon"] = [label_direction(x["sentiment"]) for x in lex]
    rel["nli"] = rel["nli_sentiment"].map(label_direction)
    hybrid = 0.5 * pd.Series([x["sentiment"] for x in lex], index=rel.index) + 0.5 * rel["nli_sentiment"]
    rel["hybrid"] = hybrid.map(label_direction)
    rel["always_bearish"] = "bearish"
    rows = []
    for name in ("always_bearish", "lexicon", "nli", "hybrid"):
        rows.append({"scorer": name, **accuracy(rel[name], rel["label"]), "n": len(rel)})
    return pd.DataFrame(rows)


def accuracy(predicted: pd.Series, labels: pd.Series) -> dict:
    """3-class accuracy, balanced accuracy (mean recall per class) and accuracy on posts
    labelled bullish or bearish. Balanced accuracy is the selection metric: the labels are
    mostly bearish, so plain accuracy would reward a model that always says "bearish"
    (balanced accuracy 0.33)."""
    predicted, labels = predicted.reset_index(drop=True), labels.reset_index(drop=True)
    directional = labels != "neutral"
    recalls = [float((predicted[labels == c] == c).mean()) for c in ("bullish", "bearish", "neutral")]
    return {
        "accuracy_3_class": round(float((predicted == labels).mean()), 3),
        "balanced_accuracy": round(sum(recalls) / 3, 3),
        "accuracy_on_bullish_bearish": round(float((predicted[directional] == labels[directional]).mean()), 3),
    }


def bake_off(ev: pd.DataFrame | None = None) -> tuple[pd.DataFrame, object]:
    """Score the labelled relevant posts with every candidate, alone and as a hybrid with the
    lexicon. Returns the comparison table and the best scorer (highest balanced accuracy)."""
    ev = ev if ev is not None else pd.read_csv(EVAL_FILE, dtype={"ticker": str})
    rel = ev[ev["relevant"].astype(bool)]
    texts, labels = rel["text"].tolist(), rel["label"]
    lexicon = LexiconScorer()
    contenders = [("lexicon", lexicon)]
    for spec in CANDIDATES:
        model = ModelScorer(spec, time_budget_s=600)
        model.score(texts)
        if model.fallback_count:  # could not load or too slow: not a fair contender
            log.warning("Skipping %s in the bake-off (model unavailable)", spec.name)
            continue
        contenders += [(spec.name, model), (f"hybrid({spec.name})", HybridScorer(model))]

    rows = []
    for name, scorer in contenders:
        predicted = pd.Series([r["direction"] for r in scorer.score(texts)])
        rows.append({"scorer": name, **accuracy(predicted, labels), "n": len(texts)})
    table = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False, kind="stable")
    table = table.reset_index(drop=True)
    best_name = table.iloc[0]["scorer"]
    best = dict(contenders)[best_name]
    log.info("Sentiment bake-off (n=%d):\n%s\nSelected: %s", len(texts), table.to_string(index=False), best_name)
    return table, best


def select_best_scorer():
    """Run the bake-off, save its table to reports/, return the winning scorer."""
    table, best = bake_off()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "sentiment_bakeoff.csv", index=False)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", action="store_true", help="download and compare every free model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ev = pd.read_csv(EVAL_FILE, dtype={"ticker": str})
    print("Relevance filter:", relevance_metrics(ev))
    if args.models:
        print(bake_off(ev)[0].to_string(index=False))
    else:
        print(scorer_metrics(ev).to_string(index=False))


if __name__ == "__main__":
    main()
