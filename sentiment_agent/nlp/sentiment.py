"""Per-post sentiment, direction and stated position.

Two interchangeable scorers share one interface, `score(texts) -> list[dict]`:

* LexiconScorer: offline keyword lists for English, Cantonese/Chinese and
  Korean. Free and instant; used by the demo and the tests, and as a baseline.
* LLMScorer: an Anthropic model returning strict JSON. Understands slang,
  sarcasm and mixed languages. Results are cached by text hash, so each post is
  only ever paid for once.

Every result dict has: sentiment in [-1, 1], direction (bullish/bearish/
neutral), confidence in [0, 1], is_relevant (bool), author_position
(long/short/none).
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

from sentiment_agent.cache import cache_key
from sentiment_agent.config import BEARISH_BELOW, BULLISH_ABOVE, RAW_DIR, SENTIMENT_MODEL

log = logging.getLogger(__name__)


class Scorer(Protocol):
    def score(self, texts: list[str]) -> list[dict]: ...


def label_direction(sentiment: float) -> str:
    if sentiment > BULLISH_ABOVE:
        return "bullish"
    if sentiment < BEARISH_BELOW:
        return "bearish"
    return "neutral"


# ---------------------------------------------------------------------------
# Offline scorer
# ---------------------------------------------------------------------------
# Retail-forum slang, kept short and readable. English matched case-insensitively.
# fmt: off
BULLISH_WORDS = [
    # English
    "bull", "bullish", "buy", "bought", "long", "calls", "breakout", "moon", "beat", "strong", "upgrade", "rally",
    # Cantonese / Chinese (LIHKG, HK Telegram)
    "升", "好正", "加倉", "買入", "看好", "睇好", "牛", "爆升", "好友", "入貨", "撈底", "抄底", "上車", "破頂",
    "反彈", "利好", "大升",
    # Korean (Naver, KR Telegram)
    "매수", "상승", "떡상", "호재", "풀매수", "가즈아", "반등", "급등", "상한가", "줍줍", "저점", "신고가",
]
BEARISH_WORDS = [
    "bear", "bearish", "sell", "sold", "short", "puts", "weak", "dump", "downgrade", "miss", "crash", "plunge",
    "跌", "淡", "劈", "走先", "沽", "看淡", "睇淡", "熊", "爆煲", "斬倉", "插水", "跳樓", "利淡", "落車", "大跌",
    "매도", "하락", "손절", "떡락", "악재", "폭락", "하한가", "급락", "물렸", "고점",
]
LONG_POSITION_WORDS = [
    "bought", "adding", "holding", "calls", "加倉", "買入", "揸住", "入貨", "上車", "매수", "풀매수", "존버", "줍줍",
]
SHORT_POSITION_WORDS = ["sold", "shorted", "puts", "走先", "沽", "斬倉", "落車", "손절", "매도"]
# fmt: on


class LexiconScorer:
    """Counts bullish vs bearish keywords. Simple, transparent, multilingual."""

    name = "lexicon"

    def score(self, texts: list[str]) -> list[dict]:
        return [self._score_one(t) for t in texts]

    @staticmethod
    def _score_one(text: str) -> dict:
        lower = text.lower()
        bull = sum(word in lower for word in BULLISH_WORDS)
        bear = sum(word in lower for word in BEARISH_WORDS)
        hits = bull + bear
        sentiment = 0.0 if hits == 0 else (bull - bear) / hits
        if any(w in lower for w in SHORT_POSITION_WORDS):
            position = "short"
        elif any(w in lower for w in LONG_POSITION_WORDS):
            position = "long"
        else:
            position = "none"
        return {
            "sentiment": sentiment,
            "direction": label_direction(sentiment),
            "confidence": min(1.0, hits / 3),
            "is_relevant": True,
            "author_position": position,
        }


# ---------------------------------------------------------------------------
# LLM scorer
# ---------------------------------------------------------------------------
LLM_PROMPT = """You label retail-investor posts about Hong Kong and Korean stocks.
Posts may be in English, Cantonese, Traditional Chinese or Korean, and use slang.
For EACH post return one JSON object with exactly these keys:
  "sentiment": number from -1 (very bearish) to 1 (very bullish), 0 if neutral,
  "confidence": number from 0 to 1,
  "is_relevant": false if spam, an advert or not about the stock,
  "author_position": "long" if the author says they hold or bought it,
                     "short" if they say they sold, shorted or bought puts, else "none".
Reply with ONLY a JSON array, one object per post, in the same order.

Posts:
{posts}"""


class LLMScorer:
    """Batched Anthropic scorer with a per-text disk cache."""

    def __init__(
        self, model: str = SENTIMENT_MODEL, batch_size: int = 25, cache_file: Path = RAW_DIR / "sentiment_cache.jsonl"
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.cache_file = cache_file
        self.cache = self._load_cache()

    def _load_cache(self) -> dict[str, dict]:
        if not self.cache_file.exists():
            return {}
        lines = self.cache_file.read_text(encoding="utf-8").splitlines()
        return {rec["key"]: rec["result"] for rec in map(json.loads, lines)}

    def _save(self, key: str, result: dict) -> None:
        self.cache[key] = result
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")

    def score(self, texts: list[str]) -> list[dict]:
        keys = [cache_key(self.model, t) for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts, strict=False) if k not in self.cache]
        log.info("LLM sentiment: %d cached, %d to score", len(texts) - len(todo), len(todo))
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i : i + self.batch_size]
            for (key, _), result in zip(batch, self._call([t for _, t in batch]), strict=False):
                self._save(key, result)
        return [self.cache[k] for k in keys]

    def _call(self, texts: list[str]) -> list[dict]:
        import anthropic  # lazy import: demo mode needs no key

        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        numbered = "\n".join(f"{i + 1}. {t[:800]}" for i, t in enumerate(texts))
        for attempt in range(3):
            message = client.messages.create(
                model=self.model,
                max_tokens=4000,
                messages=[{"role": "user", "content": LLM_PROMPT.format(posts=numbered)}],
            )
            raw = message.content[0].text
            try:
                parsed = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
                if len(parsed) == len(texts):
                    return [self._clean(p) for p in parsed]
            except (ValueError, json.JSONDecodeError):
                pass
            log.warning("LLM returned malformed output (attempt %d), retrying", attempt + 1)
        raise RuntimeError("LLM sentiment failed 3 times; check the prompt or the model name")

    @staticmethod
    def _clean(p: dict) -> dict:
        sentiment = max(-1.0, min(1.0, float(p.get("sentiment", 0))))
        position = p.get("author_position", "none")
        return {
            "sentiment": sentiment,
            "direction": label_direction(sentiment),
            "confidence": max(0.0, min(1.0, float(p.get("confidence", 0.5)))),
            "is_relevant": bool(p.get("is_relevant", True)),
            "author_position": position if position in ("long", "short") else "none",
        }


# ---------------------------------------------------------------------------
# Free multilingual models (Hugging Face, run locally on CPU)
# ---------------------------------------------------------------------------
NLI_MAX_CHARS = 300  # long posts are truncated; the stance is usually in the first lines
# Wall-clock budget for model scoring. Texts left when it runs out are scored by the lexicon
# (and counted), so a slow machine can never stop the pipeline from finishing.
NLI_TIME_BUDGET_S = int(os.getenv("NLI_TIME_BUDGET_S", "1200"))


@dataclass(frozen=True)
class ModelSpec:
    """One free model and how to read a stance out of it.

    kind "nli": zero-shot classification; sentiment = P(labels[0]) - P(labels[1]).
    kind "classifier": a sentiment classifier; sentiment = P(positive) - P(negative).
    """

    name: str
    kind: str
    model: str
    template: str = ""
    labels: tuple[str, ...] = ()


MINILM_NLI = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
MDEBERTA_NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# Candidates compared by `--scorer auto` on the hand-labelled posts. A model that cannot
# be downloaded or loaded is skipped and logged, never fatal.
CANDIDATES = (
    ModelSpec("nli-minilm-mood", "nli", MINILM_NLI,
              "The author of this text is {} about the stock.", ("bullish", "bearish", "neutral")),
    ModelSpec("nli-minilm-price", "nli", MINILM_NLI,
              "The writer expects the stock price to {}.", ("go up", "go down", "stay about the same")),
    ModelSpec("nli-mdeberta-price", "nli", MDEBERTA_NLI,
              "The writer expects the stock price to {}.", ("go up", "go down", "stay about the same")),
    ModelSpec("clf-multilingual-sentiment", "classifier", "tabularisai/multilingual-sentiment-analysis"),
    ModelSpec("clf-xlmr-twitter", "classifier", "cardiffnlp/twitter-xlm-roberta-base-sentiment"),
    ModelSpec("clf-distilbert-student", "classifier", "lxyuan/distilbert-base-multilingual-cased-sentiments-student"),
)  # fmt: skip
DEFAULT_MODEL = CANDIDATES[0]


def classifier_sentiment(scores: list[dict]) -> float:
    """P(positive) - P(negative) from a classifier's label scores (any label naming scheme)."""
    by_label = {}
    for item in scores:
        label = str(item["label"]).lower()
        label = {"label_0": "negative", "label_1": "neutral", "label_2": "positive"}.get(label, label)
        by_label[label] = by_label.get(label, 0.0) + float(item["score"])
    positive = sum(v for k, v in by_label.items() if "pos" in k)
    negative = sum(v for k, v in by_label.items() if "neg" in k)
    return positive - negative


class ModelScorer:
    """Scores texts with one free model (see ModelSpec). Cached by text hash, time-budgeted.

    The model loads lazily, only when an uncached text needs it, so a replay of a saved
    run works without downloading anything. If it cannot load, the lexicon scores the rest.
    """

    def __init__(
        self,
        spec: ModelSpec = DEFAULT_MODEL,
        batch_size: int = 16,
        pipe=None,
        cache_file: Path = RAW_DIR / "nli_cache.jsonl",
        time_budget_s: int = NLI_TIME_BUDGET_S,
    ) -> None:
        self.spec = spec
        self.batch_size = batch_size
        self._pipe = pipe  # injectable for tests
        self.cache_file = cache_file
        self.cache = _load_jsonl_cache(cache_file)
        self.time_budget_s = time_budget_s
        self.fallback_count = 0
        self.lexicon = LexiconScorer()

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def pipe(self):
        if self._pipe is None:
            import torch  # lazy: heavy imports, live mode only
            from transformers import pipeline

            torch.set_num_threads(os.cpu_count() or 2)
            if self.spec.kind == "nli":
                self._pipe = pipeline("zero-shot-classification", model=self.spec.model, device=-1)
            else:
                self._pipe = pipeline("text-classification", model=self.spec.model, device=-1, top_k=None)
        return self._pipe

    def _run_model(self, texts: list[str]) -> list[tuple[float, float]]:
        """(sentiment, confidence) per text."""
        texts = [t[:NLI_MAX_CHARS] or "-" for t in texts]
        if self.spec.kind == "nli":
            outputs = self.pipe(
                texts,
                candidate_labels=list(self.spec.labels),
                hypothesis_template=self.spec.template,
                batch_size=self.batch_size,
            )
            outputs = [outputs] if isinstance(outputs, dict) else outputs
            results = []
            for out in outputs:
                probs = dict(zip(out["labels"], out["scores"], strict=True))
                up, down = self.spec.labels[0], self.spec.labels[1]
                results.append((float(probs[up] - probs[down]), float(max(probs.values()))))
            return results
        outputs = self.pipe(texts, batch_size=self.batch_size, truncation=True)
        return [(classifier_sentiment(o), float(max(x["score"] for x in o))) for o in outputs]

    def score(self, texts: list[str]) -> list[dict]:
        # Same key scheme as earlier runs (model + template + text), so their caches stay valid.
        keys = [cache_key(self.spec.model, self.spec.template, t) for t in texts]
        todo = list(dict.fromkeys((k, t) for k, t in zip(keys, texts, strict=True) if k not in self.cache))
        log.info("Model sentiment (%s): %d cached, %d to score", self.name, len(texts) - len(todo), len(todo))
        started = time.monotonic()
        self.fallback_count = 0
        for i in range(0, len(todo), 128):
            chunk = todo[i : i + 128]
            try:
                if time.monotonic() - started > self.time_budget_s:
                    raise TimeoutError("time budget spent")
                scored = self._run_model([t for _, t in chunk])
            except Exception as exc:  # budget spent or model unavailable: lexicon for the rest
                rest = todo[i:]
                self.fallback_count = len(rest)
                log.warning("%s: %s; %d texts scored by the lexicon instead", self.name, exc, len(rest))
                for (key, _text), result in zip(rest, self.lexicon.score([t for _, t in rest]), strict=True):
                    self.cache[key] = result  # in memory only: the model should score these next time
                break
            for (key, text), (sentiment, confidence) in zip(chunk, scored, strict=True):
                self.cache[key] = {
                    "sentiment": round(sentiment, 4),
                    "direction": label_direction(sentiment),
                    "confidence": round(confidence, 4),
                    "is_relevant": True,
                    "author_position": self.lexicon.score([text])[0]["author_position"],
                }
                _append_jsonl(self.cache_file, key, self.cache[key])
            log.info(
                "%s progress: %d/%d in %.0fs", self.name, min(i + 128, len(todo)), len(todo), time.monotonic() - started
            )
        return [self.cache[k] for k in keys]


def NLIScorer(
    pipe=None,
    cache_file: Path = RAW_DIR / "nli_cache.jsonl",
    time_budget_s: int = NLI_TIME_BUDGET_S,  # noqa: N802
    spec: ModelSpec = DEFAULT_MODEL,
) -> ModelScorer:
    """The default zero-shot model (kept as a name for backwards compatibility)."""
    return ModelScorer(spec, pipe=pipe, cache_file=cache_file, time_budget_s=time_budget_s)


def _load_jsonl_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {rec["key"]: rec["result"] for rec in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def _append_jsonl(path: Path, key: str, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "result": result}, ensure_ascii=False) + "\n")


class HybridScorer:
    """Average of the lexicon and one model's sentiment. The live default: averaging two
    weak, differently-wrong scorers beat either alone on the hand-labelled posts."""

    def __init__(self, model: ModelScorer) -> None:
        self.model = model
        self.lexicon = LexiconScorer()

    @property
    def name(self) -> str:
        return f"hybrid({self.model.name})"

    @property
    def fallback_count(self) -> int:
        return self.model.fallback_count

    def score(self, texts: list[str]) -> list[dict]:
        out = []
        for lex, mod in zip(self.lexicon.score(texts), self.model.score(texts), strict=True):
            sentiment = round(0.5 * lex["sentiment"] + 0.5 * mod["sentiment"], 4)
            out.append(
                {
                    "sentiment": sentiment,
                    "direction": label_direction(sentiment),
                    "confidence": round(max(lex["confidence"], mod["confidence"]), 4),
                    "is_relevant": True,
                    "author_position": lex["author_position"],
                }
            )
        return out


def make_scorer(name: str) -> Scorer:
    """lexicon | nli | hybrid | llm | auto | <candidate name> | hybrid(<candidate name>)."""
    if name == "lexicon":
        return LexiconScorer()
    if name == "llm":
        return LLMScorer()
    if name == "nli":
        return ModelScorer(DEFAULT_MODEL)
    if name == "hybrid":
        return HybridScorer(ModelScorer(DEFAULT_MODEL))
    if name == "auto":
        from sentiment_agent.evaluate_sentiment import select_best_scorer

        return select_best_scorer()
    specs = {spec.name: spec for spec in CANDIDATES}
    if name in specs:
        return ModelScorer(specs[name])
    if name.startswith("hybrid(") and name[7:-1] in specs:
        return HybridScorer(ModelScorer(specs[name[7:-1]]))
    raise ValueError(f"Unknown scorer {name!r}")


def score_frame(df: pd.DataFrame, scorer: Scorer, text_col: str = "text") -> pd.DataFrame:
    """Return a copy of `df` with the sentiment columns added."""
    if df.empty:
        return df.assign(sentiment=[], direction=[], confidence=[], is_relevant=[], author_position=[])
    results = pd.DataFrame(scorer.score(df[text_col].fillna("").tolist()), index=df.index)
    return pd.concat([df, results], axis=1)
