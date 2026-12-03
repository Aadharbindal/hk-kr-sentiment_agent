# Apify actors used

Actor IDs default to the ones below (`sentiment_agent/config.py`) and can be overridden with
environment variables. Each was chosen from the Apify Store for: a documented input/output schema,
recent usage, and fields that cover the brief (text, timestamp, engagement, author reach).

| Exchange | Source | Actor ID | Input used (per run) | Fields we use | Price (free tier) |
|---|---|---|---|---|---|
| HKEX | LIHKG (連登) | `claude_code_reviewer/lihkg-scraper-en` | Run 1 `mode=search`: `["港股","恒指"]` + one Cantonese name per asset, `order=desc_reply_time`, `dateFrom=10d`, `maxItems=20`. Run 2 `mode=thread`: the 3 most-replied 港股/恒指 threads created in the window, `maxReplies=100` | thread_id, reply_id, title, own_text, author, like_count, dislike_count, reply_count, created_at | $0.002 / thread listed, $0.008 / thread + $0.003 / reply |
| HKEX | Telegram (HK) | `lofomachines/telegram-keyword-search-scraper` | `mode=keyword`, Traditional + Simplified names (`騰訊`, `腾讯`), `afterDate`, `maxResultsPerKeyword=15`, `countryCode=hk`, `languageCode=zh` | id, date, text, view_count, reactions, source_name, channel_info.subscribers | $0.0025 / post |
| KRX | Naver Finance 종목토론실 | `hgservices/naver-stock-discussion-scraper` | `stocks=[5 KRX codes]`, `dateFrom`, `maxResults=150` | postId, stockCode, title, text, writtenAt (+09:00), views, likes, dislikes, **isHolderVerified** | $0.0025 / post + $0.002 / stock |
| KRX | Telegram (KR) | `lofomachines/telegram-keyword-search-scraper` | as above with Korean names (`삼성전자`, `삼전`), `countryCode=kr`, `languageCode=ko` | as above | $0.0025 / post |
| All | Prices (optional, `PRICE_SOURCE=apify`) | `ponderable_hydrometer/yahoo-finance-scraper` | `mode=historical`, 10 Yahoo symbols, `range=1mo`, `interval=1h` | symbol, timestamp, open, high, low, close, volume | $0.001 / bar (~1 USD per run) |
| All | Exa news | Exa API (`search_and_contents`, `category=news`) | `"<name> (<symbol>) stock news"`, last 10 days, 10 results | title, url, published_date, text | Exa credits |

**Why these sources.** The brief lists Futu/Moomoo and AAStocks/ETNet for Hong Kong, but the Apify Store has
no actor for their comment boards (AAStocks only has a news scraper). LIHKG and Telegram are both on the brief's
list and have maintained actors. For Korea, Naver 종목토론실 is the brief's "epicentre" source and has a dedicated
actor that also exposes Naver's verified-shareholder badge, which we use for the "position" field.

**What the first live run taught us (2 Dec 2026).**
- LIHKG title search for single stocks returned nothing: on LIHKG, HK stocks are discussed inside long
  market threads (港股 / 恒指), and no thread with 騰訊 in its title had activity in the previous 10 days.
  The scraper now finds the busiest market threads and reads their replies, tagging each reply with the
  tickers it names (`match_tickers`). Replies that name no tracked stock are dropped.
- Telegram keyword search found Korean posts for `삼성전자` but nothing for English queries or for
  Traditional `騰訊`; Chinese channels mostly write Simplified, so both scripts are searched now.
- apify-client 3.x returns model objects instead of dicts; `apify_runner.py` handles both.

**Run reuse.** Before starting a paid run, `apify_runner.py` looks for a successful run of the same actor in the
last 24 h with the same input (date fields ignored) and reads its dataset instead. A crashed or repeated
pipeline run therefore does not pay twice. Each new run also gets a spending cap (`max_total_charge_usd`).

**Known gaps (reported, not hidden).** LIHKG has no views or follower counts, and only the first 100 replies of
each market thread are read (a cost cap).
Telegram keyword search has no forwards. Naver boards have no followers, and on very busy stocks the newest
150 posts may cover only the last day or two, so Naver mention counts are capped rather than complete.

## Cost per full run (defaults)

| Source | Volume | Cost |
|---|---|---|
| Naver | 5 stocks x 150 posts | ~1.9 USD (reused at no cost within 24 h) |
| Telegram | 10 assets x 2 keywords x up to 15 posts | up to ~0.75 USD |
| LIHKG | search (~0.1-0.3 USD) + 3 threads x 100 replies (~0.9 USD) | ~1.1 USD |
| **Total** | | **~2-4 USD (inside the 5 USD free plan)** |

Re-runs read cached or reused results and cost nothing.

## Actual spend while building (approximate, from run logs)

| Live run | What ran on Apify | Approx. cost |
|---|---|---|
| #1 (2 Dec) | Naver 750 posts; 1 Telegram run (client bug stopped the rest) | ~2.0 USD |
| #2 | LIHKG search + 3 threads of replies, 10 Telegram runs; Naver reused | ~1.2 USD |
| #3 | none (timed out in the sentiment step) | 0 |
| #4, #5 | Telegram and LIHKG again: date change and a run-reuse bug (both fixed) | ~1.8 USD |
| #6 (final) | nothing: every actor result came from cache or an earlier run | 0 |
| **Total** | | **~5 USD (the free plan)** |
