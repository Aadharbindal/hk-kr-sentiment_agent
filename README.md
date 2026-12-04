# HKEX & KRX Social Sentiment → Next-Bar Price Prediction

A Python pipeline that scrapes retail-investor posts (two social sources per exchange, via **Apify**),
adds recent news (via **Exa**), scores sentiment, aligns everything to price bars in UTC **without
look-ahead**, and predicts each stock's **n+1 price** with walk-forward out-of-sample validation.
It produces a ranked, interactive **visual report** per exchange.

> **Live report:** https://aadharbindal.github.io/hk-kr-sentiment_agent/ (published by GitHub Actions after each live run)
>
> **Reproduce the live results with no keys and no credits:** `make setup && make replay` (reruns sentiment,
> alignment, model and report on the data saved by the last live run, `data/snapshot/`).
> **Synthetic demo:** `make demo` → `reports/report_demo.html`.
> **Presentation:** [13-slide summary deck](docs/presentation.pdf) (PDF, opens on GitHub) · [PowerPoint](docs/presentation.pptx)

---

## What it covers

| Brief requirement | Where |
|---|---|
| 5 assets per exchange, last 10 days, ticker and keyword search | `config.py` (`keywords`: ticker codes, local names in Traditional/Simplified Chinese or Korean, nicknames); cashtags are rare on these forums |
| ≥2 social sources per exchange via Apify | HKEX: **LIHKG + Telegram** · KRX: **Naver 종목토론실 + Telegram** (`docs/ACTORS.md`) |
| Timestamps (UTC), text, likes, reposts, views, author followers | `schemas.POST_COLUMNS`, `ingest/social.py` (one normaliser per actor) |
| Align posts with price bars | `features/align.py` |
| News sentiment via Exa | `ingest/exa_news.py` |
| Per ticker: name, price, sentiment, direction, position, support/resistance | `report/summary.py` |
| Visual report sorted by mentions / sentiment / direction | `report/build_report.py` |
| Predict n+1 and check results | `model/walk_forward.py` |

## Assumptions (stated, because the brief leaves them open)

1. **Exchanges:** the brief says "each exchange" without naming them; its source list points to
   **Hong Kong (HKEX)** and **South Korea (KRX)**.
2. **n+1** = the next **hourly** bar of the same stock. Hourly bars give ~6× more samples than daily
   bars within a 10-day window. The report also shows the predicted price for the next bar per ticker.
3. **"Position if any"** is reported three ways: `verified_holder_posts` and `holder_sentiment` (Naver's own
   verified-shareholder badge: what people who provably hold the stock think), `crowd_long_pct` (share of posts
   whose author says they bought or sold), and `suggested_position` (long/short bias only when the model *and*
   the crowd agree). This is illustrative research output, not investment advice.
4. **Prices** come from Yahoo Finance by default, or through Apify (`price_source=apify`, actor
   `ponderable_hydrometer/yahoo-finance-scraper`) with a bar-by-bar cross-check against Yahoo
   (`reports/price_crosscheck_*.csv`). Social data comes from Apify; news from Exa.

## Architecture

```
Apify actors ─────► ingest/social ──┐                  ┌─► nlp/relevance (spam filter)
Exa API ──────────► ingest/exa_news ┼─► ingest/snapshot ┤
Yahoo / Apify ────► ingest/prices ──┘   (saved for       └─► nlp/sentiment (lexicon · free models · auto bake-off · LLM)
                                         make replay)                │
features/align (no look-ahead) ─► features/build ─► model/walk_forward (baselines, ablation, CIs)
features/levels (support/resistance) ─► report/summary ─► report/build_report (HTML) + README Results
```

Every API response is cached under `data/raw/`, so re-running never re-spends credits.

## Method

**Relevance filter.** Keyword search pulls in a lot of noise: in the live data, 29 of 37 sampled Hong Kong
Telegram posts were not about the stock ("阿里" matched Aliyun-drive links in pirated-TV listings, "小米" a name
in an adult ad, "美团" coupon spam). `nlp/relevance.py` drops known spam templates and keeps a post only if it
contains a market or company-finance word (Naver board posts are on-topic by construction).

**Sentiment.** Each post gets `sentiment ∈ [-1,1]`, `direction`, `confidence` and `author_position`.
Five interchangeable scorers share one interface (`--scorer`):

| Scorer | What it is | Cost |
|---|---|---|
| `lexicon` | Keyword rules for English, Cantonese/Chinese and Korean retail slang | free, instant (demo, tests) |
| `nli` | Zero-shot stance with `MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli` (~100 languages): P(bullish) − P(bearish) | free, CPU |
| `hybrid` | Average of `lexicon` and `nli` | free, CPU |
| `auto` (live default) | Bake-off: scores the hand-labelled posts with six free multilingual models (zero-shot NLI and sentiment classifiers), alone and as hybrids, and uses the one with the best balanced accuracy | free, CPU |
| `llm` | Anthropic model, strict JSON output, batched and cached | API credits |

**How good are they? Measured, not assumed.** `python -m sentiment_agent.evaluate_sentiment` scores the filter
and the scorers against 80 hand-labelled live posts (`data/eval/labelled_posts.csv`, 40 per exchange):

| | Result |
|---|---|
| Share of scraped posts that are on-topic, no filter | 56% |
| Precision with the relevance filter / recall | 83% / 98% |

First comparison (scores stored from the first live run; the full bake-off of all models is in Results):

| Scorer (45 relevant posts) | 3-class accuracy | Accuracy on bullish/bearish posts |
|---|---|---|
| always "bearish" (baseline) | 0.44 | 0.67 |
| lexicon | 0.49 | 0.27 |
| nli | 0.33 | 0.23 |
| **hybrid** | **0.49** | **0.40** |

Free models read forum sarcasm and slang poorly ("망해라 좀~", *go bust already*, scored bullish by the model).
Live runs therefore use `auto`, which measures every free candidate on these labels and uses the winner
(table in Results; balanced accuracy is the criterion, so a model that always says "bearish" cannot win).
The `llm` scorer is the recommended upgrade. Caveats:
45 relevant posts is small, labels come from a single annotator (reviewed by the author), and the relevance rules were written after reading these posts (in-sample).

**Aggregation per ticker per bar.** Mention count and its z-score against the ticker's own *past*;
mean and engagement/follower-weighted sentiment (log-scaled so one viral post cannot dominate);
bull ratio; disagreement (dispersion); sentiment EMA; latest news sentiment.

**Snapshot vs series sources.** Naver returns the newest 150 posts per stock, which for busy stocks spans only
2-3 hours. It is used for the per-ticker ranking and verified-holder sentiment, but not for time-series
features: a burst of 150 posts in one bar looked like a mention spike and wrecked the model in an earlier run.
Telegram and LIHKG cover the full 10 days and feed the series. Heavy-tailed features (mention counts, volume)
are log-scaled or clipped.

**No look-ahead (tested).** A post belongs to the first bar that closes **strictly after** it was written.
Posts outside trading hours roll into the next session. In walk-forward, a row is used for training only if its
label (the next bar's close) was already known at prediction time. `tests/test_no_lookahead.py` poisons every
future label and asserts the predictions do not change; injecting a leak makes it fail.

**Support / resistance.** Previous-session pivot points plus clustered swing highs/lows; nearest level below
and above the current price.

**Model and validation.** Target = next-bar return (predicting the return rather than the price level avoids
the trivial "tomorrow ≈ today" illusion); predicted price = close × (1 + return). Pooled ridge regression per
exchange, evaluated by expanding-window walk-forward against:

| Model | Idea |
|---|---|
| `naive` | next price = last close (the bar to beat) |
| `momentum` | next return = last return |
| `price_only` | ridge on price features |
| `price_sent` | ridge on price **+ sentiment** features |

`price_sent` vs `price_only` is the honest measure of what sentiment adds. Metrics: MAE/RMSE/MAPE on price,
MAE on return (bps), directional accuracy with a 95% Wilson interval.

## Creative extras

- **Verified-holder sentiment (KRX):** Naver marks posts by authors it has verified as shareholders. Their
  sentiment is reported separately from the crowd's: skin in the game versus noise.
- **Crowd vs news divergence flag:** set when retail sentiment and Exa news sentiment point in opposite
  directions, a classic contrarian setup worth a closer look.
- **Engagement- and reach-weighted sentiment:** likes, replies, views and channel subscribers, log-scaled.
- **Coverage transparency:** `mentions_by_source` and `first_post_utc` per ticker show where the signal comes from.

## Running live on GitHub Actions

The `Live run` workflow (`.github/workflows/live-run.yml`) runs the real pipeline on GitHub's servers:
1. Add repository secrets `APIFY_TOKEN` and `EXA_API_KEY` (optional `ANTHROPIC_API_KEY` for LLM sentiment).
2. Actions → **Live run** → **Run workflow**. Inputs: `scorer` (default `auto`), `price_source`
   (`yahoo` free, or `apify` ~1 USD with a cross-check), `scale` (`standard` ~2-4 USD, `large` ~6-8 USD).
3. The run commits `reports/`, `data/snapshot/` (for `make replay`) and a regenerated README Results
   section, and publishes the report to GitHub Pages.
Raw API responses are cached between runs, so a re-run costs nothing.

## Results

*This section is regenerated from `reports/*.csv` by `sentiment_agent/report/readme_results.py` after every live run.*

Live run of 2026-12-03T15:24:16+00:00 UTC, sentiment scorer `hybrid(clf-distilbert-student)`, last 10 days, hourly bars. Interactive report: https://aadharbindal.github.io/hk-kr-sentiment_agent/ · replay it: `make replay`.

**Per-ticker snapshot (sorted by mentions within each exchange).**

| Exch. | Ticker | Name | Price | Mentions | Sentiment | Direction | Verified holders | Holder sentiment | Support / resistance | n+1 forecast | Suggested |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HKEX | 3690 | Meituan | 64.95 | 14 | +0.240 | bullish | 0 | – | 64.65 / 65.05 | 64.86 (-0.14%) | no position |
| HKEX | 9988 | Alibaba Group | 86.20 | 11 | -0.009 | neutral | 0 | – | 86.18 / 86.75 | 86.02 (-0.21%) | no position |
| HKEX | 0005 | HSBC Holdings | 132.20 | 7 | -0.033 | neutral | 0 | – | 132.03 / 132.33 | 131.65 (-0.42%) | no position |
| HKEX | 0700 | Tencent Holdings | 341.80 | 5 | -0.015 | neutral | 0 | – | 339.80 / 342.80 | 341.12 (-0.20%) | no position |
| HKEX | 1810 | Xiaomi | 24.44 | 0 | +0.000 | neutral | 0 | – | 24.19 / 24.55 | 24.45 (+0.02%) | no position |
| KRX | 000660 | SK Hynix | 1,328,000.00 | 169 | +0.045 | neutral | 9 | +0.01 | 1,323,666.67 / 1,332,000.00 | 1,332,014.23 (+0.30%) | no position |
| KRX | 005930 | Samsung Electronics | 199,200.00 | 168 | +0.021 | neutral | 11 | +0.17 | 198,566.67 / 199,950.00 | 199,349.18 (+0.07%) | no position |
| KRX | 035720 | Kakao | 31,650.00 | 157 | -0.005 | neutral | 25 | -0.02 | 31,500.00 / 31,737.50 | 31,526.15 (-0.39%) | no position |
| KRX | 035420 | NAVER | 169,600.00 | 154 | +0.024 | neutral | 25 | +0.08 | 168,200.00 / 170,700.00 | 169,535.92 (-0.04%) | no position |
| KRX | 005380 | Hyundai Motor | 280,250.00 | 150 | +0.025 | neutral | 17 | +0.03 | 279,000.00 / 280,666.67 | 280,158.20 (-0.03%) | no position |

**Out-of-sample next-bar forecasts (walk-forward, pooled per exchange).**

| Exchange | Model | Test bars | MAPE (price) | MAE (bps) | Directional accuracy (95% CI) |
|---|---|---|---|---|---|
| HKEX | naive (last close) | 430 | 0.69% | 69 | – |
| HKEX | momentum | 430 | 1.13% | 112 | 43.8% (39.0%–48.7%) |
| HKEX | ridge, price only | 430 | 0.75% | 75 | 50.9% (46.0%–55.8%) |
| HKEX | ridge, price + sentiment | 430 | 0.88% | 87 | 49.6% (44.7%–54.5%) |
| KRX | naive (last close) | 350 | 1.03% | 103 | – |
| KRX | momentum | 350 | 1.63% | 163 | 49.1% (43.7%–54.5%) |
| KRX | ridge, price only | 350 | 1.17% | 117 | 46.0% (40.6%–51.4%) |
| KRX | ridge, price + sentiment | 350 | 1.42% | 142 | 45.1% (39.7%–50.5%) |

**Reading.**
- **HKEX:** no model beats the naive forecast on price error; no model calls the direction better than chance; reliably worse than chance: momentum; sentiment did not lower the error of the price-only model.
- **KRX:** no model beats the naive forecast on price error; no model calls the direction better than chance; sentiment did not lower the error of the price-only model.
- Ten days of hourly bars give a few hundred test points per exchange, Hong Kong forums yield few on-topic
  posts, and free sentiment models read slang poorly (see the bake-off). A null result here is evidence of
  a weak signal at this horizon and sample size, not proof that crowd sentiment never matters. Lengthen
  `LOOKBACK_DAYS`, run with `scale=large`, or use the `llm` scorer, and the same test reports the change.

**Sentiment bake-off** (45 hand-labelled relevant posts; winner chosen by balanced accuracy, so it is
flattered by being picked on the same posts it is scored on):

| scorer | accuracy_3_class | balanced_accuracy | accuracy_on_bullish_bearish | n |
|---|---|---|---|---|
| hybrid(clf-distilbert-student) | 0.556 | 0.583 | 0.533 | 45 |
| hybrid(clf-xlmr-twitter) | 0.622 | 0.567 | 0.633 | 45 |
| hybrid(clf-multilingual-sentiment) | 0.578 | 0.556 | 0.533 | 45 |
| hybrid(nli-mdeberta-price) | 0.533 | 0.533 | 0.6 | 45 |
| clf-multilingual-sentiment | 0.533 | 0.489 | 0.467 | 45 |
| lexicon | 0.489 | 0.478 | 0.267 | 45 |
| hybrid(nli-minilm-price) | 0.467 | 0.472 | 0.267 | 45 |
| nli-mdeberta-price | 0.444 | 0.467 | 0.567 | 45 |
| hybrid(nli-minilm-mood) | 0.489 | 0.456 | 0.4 | 45 |
| clf-xlmr-twitter | 0.489 | 0.433 | 0.533 | 45 |
| clf-distilbert-student | 0.333 | 0.372 | 0.367 | 45 |
| nli-minilm-price | 0.333 | 0.356 | 0.067 | 45 |
| nli-minilm-mood | 0.333 | 0.311 | 0.233 | 45 |

## Limitations

- 10 days ≈ 7 trading days: small samples, wide confidence intervals. No claim of trading profit.
- Scraped forums can be incomplete (rate limits, login walls, deleted posts); coverage is reported per ticker.
- Futu/Moomoo and AAStocks comment boards have no Apify actor, so Hong Kong uses LIHKG + Telegram instead.
- LIHKG stock talk lives in the replies of long market threads; only the first 100 replies of the 3 busiest
  threads are read (cost cap), and replies are tied to a stock by name matching (e.g. 小米 can also mean the phone).
- On busy Korean stocks the newest 150 Naver posts spanned only 2-3 hours (a cost cap), so Naver mention
  counts are a recent sample, not a 10-day census, and Naver is kept out of the time-series features.
- Lexicon sentiment misses sarcasm and slang; the LLM scorer is better but costs money.
- Bars cut short by the HKEX lunch break are approximated.
- The free Apify plan (5 USD) was used up while building; `make replay` reproduces the results without it.

## How to reproduce

```bash
git clone https://github.com/Aadharbindal/hk-kr-sentiment_agent && cd hk-kr-sentiment_agent
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
make setup
make replay                   # last live run's saved data, no keys or credits
make demo                     # synthetic, no keys
cp .env.example .env          # add APIFY_TOKEN and EXA_API_KEY
make run                      # live, lexicon sentiment
make run-nli                  # live, automatic choice among free sentiment models (downloads them once)
python -m sentiment_agent.evaluate_sentiment   # accuracy of the filter and scorers on hand labels
make run-llm                  # live, LLM sentiment (needs ANTHROPIC_API_KEY)
make check                    # lint + tests
```

Outputs: `reports/report.html`, `reports/summary_<EXCHANGE>.csv`, `reports/metrics_<EXCHANGE>.csv`.

## Actors and data sources used

| Source | Actor ID |
|---|---|
| LIHKG | `claude_code_reviewer/lihkg-scraper-en` |
| Telegram (HK and KR) | `lofomachines/telegram-keyword-search-scraper` |
| Naver 종목토론실 | `hgservices/naver-stock-discussion-scraper` |
| News | Exa API (`search_and_contents`, `category=news`) |
| Prices | Yahoo Finance via `yfinance`, or Apify `ponderable_hydrometer/yahoo-finance-scraper` (hourly bars) |

Inputs, fields used, prices and known gaps: `docs/ACTORS.md`.

## Project structure

```
sentiment_agent/
  config.py  schemas.py  cache.py  run_pipeline.py  evaluate_sentiment.py
  ingest/    apify_runner.py  social.py  exa_news.py  prices.py  snapshot.py  demo_data.py
  nlp/       relevance.py  sentiment.py
  features/  align.py  build.py  levels.py
  model/     walk_forward.py
  report/    summary.py  build_report.py  readme_results.py
tests/       test_no_lookahead.py  test_components.py  test_apify_runner.py  test_replay.py
             fixtures/ (one real-format item per actor)
data/        eval/labelled_posts.csv (80 hand-labelled posts) · snapshot/ (last live run, for make replay)
reports/     report.html · summary_*.csv · metrics_*.csv · sentiment_bakeoff.csv · run_log.txt
```
