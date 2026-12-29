"""Real news-headline sentiment for a ticker.

Headlines are fetched live from the Google News RSS feed (no API key
required) and scored with VADER when ``vaderSentiment`` is installed,
otherwise with a built-in finance lexicon that handles negation
("not bullish", "fails to beat estimates", ...).

Honesty rules enforced here:

* No headlines found -> an empty result with ``label="Neutral"`` and
  ``confidence=0.0``. Headlines are never fabricated or sampled.
* Network / parse failures raise :class:`SentimentFetchError` instead of
  silently returning made-up scores.
* Every scored headline keeps its source, timestamp and link so a reader
  can verify exactly what produced the aggregate score.
"""

from __future__ import annotations

import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

__all__ = [
    "Headline",
    "SentimentResult",
    "SentimentFetchError",
    "score_text",
    "score_text_lexicon",
    "label_for_score",
    "aggregate_scores",
    "parse_rss",
    "fetch_headlines",
    "analyze_ticker",
    "clear_cache",
]

GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"
_USER_AGENT = "Mozilla/5.0 (compatible; dbr-trading-bot/2.0)"
_CACHE_TTL_SECONDS = 900  # 15 minutes
_RECENCY_HALF_LIFE_HOURS = 48.0

# --------------------------------------------------------------------------
# Finance lexicon (fallback scorer)
# --------------------------------------------------------------------------

_BULLISH: dict[str, float] = {
    "beat": 1.0, "beats": 1.0, "beating": 1.0, "surge": 1.2, "surges": 1.2,
    "surged": 1.2, "rally": 1.0, "rallies": 1.0, "jump": 0.9, "jumps": 0.9,
    "jumped": 0.9, "soar": 1.2, "soars": 1.2, "gain": 0.8, "gains": 0.8,
    "gained": 0.8, "rise": 0.7, "rises": 0.7, "rose": 0.7, "rising": 0.7,
    "growth": 0.7, "profit": 0.8, "profits": 0.8, "record": 0.6,
    "upgrade": 1.0, "upgraded": 1.0, "outperform": 1.0, "bullish": 1.2,
    "strong": 0.7, "robust": 0.8, "dividend": 0.5, "buyback": 0.7,
    "expansion": 0.6, "wins": 0.8, "win": 0.8, "approval": 0.7,
    "approved": 0.7, "breakthrough": 1.0, "optimistic": 0.8,
    "exceeds": 0.9, "exceeded": 0.9, "higher": 0.4, "boost": 0.8,
    "boosts": 0.8, "momentum": 0.6, "recovery": 0.7, "rebound": 0.8,
}

_BEARISH: dict[str, float] = {
    "miss": -1.0, "misses": -1.0, "missed": -1.0, "plunge": -1.2,
    "plunges": -1.2, "plunged": -1.2, "fall": -0.7, "falls": -0.7,
    "fell": -0.7, "falling": -0.7, "drop": -0.8, "drops": -0.8,
    "dropped": -0.8, "decline": -0.8, "declines": -0.8, "declined": -0.8,
    "loss": -0.9, "losses": -0.9, "downgrade": -1.0, "downgraded": -1.0,
    "underperform": -1.0, "bearish": -1.2, "weak": -0.7, "slowdown": -0.8,
    "lawsuit": -0.9, "probe": -0.8, "fraud": -1.2, "default": -1.2,
    "bankruptcy": -1.3, "layoffs": -0.8, "cuts": -0.6, "cut": -0.5,
    "warning": -0.7, "warns": -0.7, "slump": -1.0, "crash": -1.3,
    "tumbles": -1.1, "tumbled": -1.1, "sinks": -1.0, "sank": -1.0,
    "disappointing": -0.9, "disappoints": -0.9, "lower": -0.4,
    "concern": -0.5, "concerns": -0.5, "risk": -0.3, "selloff": -1.0,
    "sell-off": -1.0, "downturn": -0.9, "recession": -0.9,
}

_LEXICON: dict[str, float] = {**_BULLISH, **_BEARISH}
_NEGATIONS = {
    "not", "no", "never", "n't", "fails", "fail", "failed", "failing",
    "without", "hardly", "barely", "denies", "denied",
}
_INTENSIFIERS = {"very": 1.3, "sharply": 1.4, "strongly": 1.3, "massively": 1.5}
_TOKEN_RE = re.compile(r"[a-z]+(?:-[a-z]+)?|n't")

# VADER is optional at runtime; the lexicon keeps the module fully usable
# (and testable offline) when it is not installed.
try:  # pragma: no cover - exercised only when vaderSentiment is present
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    _VADER = SentimentIntensityAnalyzer()
except Exception:  # ImportError or broken install
    _VADER = None


class SentimentFetchError(RuntimeError):
    """Raised when headlines cannot be fetched or parsed."""


@dataclass(frozen=True)
class Headline:
    """One scored news headline with full provenance."""

    title: str
    source: str
    link: str
    published: datetime | None
    score: float  # in [-1, 1]
    label: str  # Bullish / Bearish / Neutral


@dataclass(frozen=True)
class SentimentResult:
    """Aggregate sentiment for one query at one point in time."""

    query: str
    headlines: list[Headline] = field(default_factory=list)
    aggregate_score: float = 0.0  # recency-weighted mean, in [-1, 1]
    label: str = "Neutral"
    confidence: float = 0.0  # in [0, 1]; 0 when there is no data
    method: str = "lexicon"  # "vader" or "lexicon"
    fetched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def headline_count(self) -> int:
        return len(self.headlines)


# --------------------------------------------------------------------------
# Scoring (pure functions — testable offline)
# --------------------------------------------------------------------------

def label_for_score(score: float) -> str:
    """Map a score in [-1, 1] to Bullish / Bearish / Neutral."""
    if score > 0.05:
        return "Bullish"
    if score < -0.05:
        return "Bearish"
    return "Neutral"


def score_text_lexicon(text: str) -> float:
    """Score text with the built-in finance lexicon.

    Negation flips the next sentiment word within a 3-token window
    ("not bullish" scores negative). The raw weighted sum is squashed
    into (-1, 1) so a single strong word cannot saturate the scale.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    raw = 0.0
    negate_until = -1
    multiplier = 1.0
    for i, token in enumerate(tokens):
        if token in _NEGATIONS:
            negate_until = i + 3
            continue
        if token in _INTENSIFIERS:
            multiplier = _INTENSIFIERS[token]
            continue
        weight = _LEXICON.get(token)
        if weight is None:
            continue
        value = weight * multiplier
        if i <= negate_until:
            value = -value
        raw += value
        multiplier = 1.0
    if raw == 0.0:
        return 0.0
    return raw / (abs(raw) + 2.0)


def score_text(text: str) -> tuple[float, str]:
    """Score text, preferring VADER. Returns ``(score, method)``."""
    if _VADER is not None:
        return float(_VADER.polarity_scores(text)["compound"]), "vader"
    return score_text_lexicon(text), "lexicon"


def aggregate_scores(
    headlines: list[Headline], now: datetime | None = None
) -> tuple[float, float]:
    """Recency-weighted aggregate score and confidence.

    Each headline is weighted by ``0.5 ** (age_hours / 48)`` so a
    two-day-old headline counts half as much as a fresh one. Headlines
    without a timestamp get a neutral weight of 0.5.

    Confidence combines sample size (saturating at 10 headlines) with
    directional agreement (fraction of weight on the majority side),
    so 2 agreeing headlines never look as certain as 20.
    """
    if not headlines:
        return 0.0, 0.0
    now = now or datetime.now(timezone.utc)
    weights: list[float] = []
    for h in headlines:
        if h.published is None:
            weights.append(0.5)
        else:
            age_hours = max(0.0, (now - h.published).total_seconds() / 3600.0)
            weights.append(0.5 ** (age_hours / _RECENCY_HALF_LIFE_HOURS))
    total_weight = sum(weights)
    aggregate = sum(w * h.score for w, h in zip(weights, headlines)) / total_weight

    if aggregate == 0.0:
        agreement = 0.0
    else:
        majority = sum(
            w for w, h in zip(weights, headlines)
            if h.score != 0.0 and math.copysign(1.0, h.score) == math.copysign(1.0, aggregate)
        )
        agreement = majority / total_weight
    size_factor = min(1.0, len(headlines) / 10.0)
    confidence = round(size_factor * agreement, 4)
    return round(aggregate, 4), confidence


# --------------------------------------------------------------------------
# Fetching (Google News RSS, stdlib only)
# --------------------------------------------------------------------------

def parse_rss(xml_bytes: bytes, limit: int = 20) -> list[dict]:
    """Parse a Google News RSS payload into raw headline dicts.

    Pure function: no network access, so it is unit-testable with a
    fixture payload. Raises :class:`SentimentFetchError` on bad XML.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise SentimentFetchError(f"Could not parse news feed: {exc}") from exc

    items: list[dict] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None else ""
        # Google News titles are usually "Headline - Source"; drop the
        # suffix when it matches the declared source to avoid duplication.
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].strip()
        published: datetime | None = None
        pub_date = item.findtext("pubDate")
        if pub_date:
            try:
                published = parsedate_to_datetime(pub_date.strip())
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                published = None
        if title:
            items.append(
                {"title": title, "source": source or "Unknown",
                 "link": link, "published": published}
            )
        if len(items) >= limit:
            break
    return items


def fetch_headlines(query: str, limit: int = 20, timeout: float = 15.0) -> list[dict]:
    """Fetch raw headlines for ``query`` from Google News RSS.

    Raises :class:`SentimentFetchError` on any network failure; returns
    an empty list when the feed simply has no matching stories.
    """
    params = urllib.parse.urlencode(
        {"q": f"{query} stock", "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
    )
    request = urllib.request.Request(
        f"{GOOGLE_NEWS_RSS}?{params}", headers={"User-Agent": _USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SentimentFetchError(f"News fetch failed for {query!r}: {exc}") from exc
    return parse_rss(payload, limit=limit)


_cache: dict[str, tuple[float, SentimentResult]] = {}


def clear_cache() -> None:
    """Drop all cached sentiment results."""
    _cache.clear()


def analyze_ticker(
    ticker: str,
    company_name: str | None = None,
    limit: int = 20,
    use_cache: bool = True,
) -> SentimentResult:
    """Fetch and score current news sentiment for a ticker.

    ``company_name`` (e.g. "Reliance Industries" for RELIANCE.NS) gives
    much better headline matching than a bare symbol when provided.
    Results are cached in memory for 15 minutes per query.
    """
    query = (company_name or ticker).strip()
    if not query:
        raise ValueError("ticker / company_name must not be empty")
    cache_key = query.lower()
    if use_cache and cache_key in _cache:
        cached_at, cached = _cache[cache_key]
        if time.monotonic() - cached_at < _CACHE_TTL_SECONDS:
            return cached

    raw_headlines = fetch_headlines(query, limit=limit)
    method = "vader" if _VADER is not None else "lexicon"
    headlines: list[Headline] = []
    for raw in raw_headlines:
        score, method = score_text(raw["title"])
        headlines.append(
            Headline(
                title=raw["title"], source=raw["source"], link=raw["link"],
                published=raw["published"], score=round(score, 4),
                label=label_for_score(score),
            )
        )
    aggregate, confidence = aggregate_scores(headlines)
    result = SentimentResult(
        query=query,
        headlines=headlines,
        aggregate_score=aggregate,
        label=label_for_score(aggregate) if headlines else "Neutral",
        confidence=confidence,
        method=method,
        fetched_at=datetime.now(timezone.utc),
    )
    if use_cache:
        _cache[cache_key] = (time.monotonic(), result)
    return result
