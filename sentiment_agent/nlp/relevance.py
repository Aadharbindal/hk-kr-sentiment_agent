"""Is a scraped post actually about a stock? Transparent keyword rules.

Why this exists: keyword search pulls in a lot of noise. In the first live data, 29 of
37 sampled Hong Kong Telegram posts were not about the stock at all: "阿里" matched
Aliyun-drive links in pirated-TV listings, "小米" a name in an adult ad, "美团" coupon
spam, "汇丰" bank-account chatter. See data/eval/labelled_posts.csv and README.

Rules:
1. Drop known spam patterns (file-sharing links, coupon and ad templates, forum
   cross-posts about bank accounts).
2. Naver 종목토론실 posts are kept: the board itself is about one stock.
3. Other sources must contain at least one market / company-finance word.

Measured on the 80 hand-labelled posts: precision 0.56 -> 0.83, recall 0.98. The rules
were written after reading those posts, so these numbers are optimistic (in-sample).
"""

from __future__ import annotations

SPAM_PATTERNS = (
    "alipan.com", "pan.quark", "pan.baidu",  # file-sharing links in pirated-TV listings
    "名称：", "羊毛", "小程序", "入会",  # listing and coupon templates
    "身高", "体重", "查看评价",  # ad templates
    "虚拟定位",  # app promotion
    "中发帖",  # forum cross-posts ("X 在 Y 中发帖"), mostly bank-account chatter
)  # fmt: skip

FINANCE_WORDS = (
    # Chinese / Cantonese
    "股", "恒指", "ADR", "業績", "业绩", "財報", "财报", "估值", "目標價", "目标价", "評級", "评级",
    "市值", "盈利", "營收", "营收", "晶片", "芯片", "黑名單", "黑名单", "子公司", "預算", "预算",
    "算力", "收購", "收购", "升", "跌", "牛", "熊", "買入", "买入", "沽",
    # Korean
    "주가", "매수", "매도", "실적", "공시", "목표가", "반도체", "증권", "상승", "하락", "시총",
    "수익", "손절", "급등", "급락",
    # English
    "HBM", "P/E", "stock", "shares", "earnings", "revenue",
)  # fmt: skip

BOARD_SOURCES = {"naver"}  # sources whose every post sits on a single stock's board


def is_relevant(text: str, source: str) -> bool:
    text = str(text)
    if any(pattern in text for pattern in SPAM_PATTERNS):
        return False
    if source in BOARD_SOURCES:
        return True
    lower = text.lower()
    return any(word.lower() in lower for word in FINANCE_WORDS)
