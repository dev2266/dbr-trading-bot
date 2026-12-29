"""Offline tests for sentiment scoring, aggregation and RSS parsing."""

from datetime import datetime, timedelta, timezone

import pytest

from dbr_trading_bot.sentiment import (
    Headline,
    SentimentFetchError,
    aggregate_scores,
    label_for_score,
    parse_rss,
    score_text_lexicon,
)

NOW = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)


def headline(score: float, hours_ago: float | None = 1.0) -> Headline:
    published = None if hours_ago is None else NOW - timedelta(hours=hours_ago)
    return Headline(title="t", source="s", link="https://example.com",
                    published=published, score=score,
                    label=label_for_score(score))


def test_bullish_headline_scores_positive():
    assert score_text_lexicon("Reliance shares surge as profit beats estimates") > 0.05


def test_bearish_headline_scores_negative():
    assert score_text_lexicon("Stock plunges after downgrade and weak guidance") < -0.05


def test_negation_flips_sentiment():
    assert score_text_lexicon("Analysts are not bullish on the stock") < 0
    assert score_text_lexicon("Company fails to beat estimates") < 0


def test_neutral_headline_scores_zero():
    assert score_text_lexicon("Company schedules annual general meeting") == 0.0


def test_scores_stay_in_range():
    text = "surge soar rally jump gains record profit upgrade bullish strong"
    assert -1.0 < score_text_lexicon(text) < 1.0


def test_label_thresholds():
    assert label_for_score(0.5) == "Bullish"
    assert label_for_score(-0.5) == "Bearish"
    assert label_for_score(0.01) == "Neutral"
    assert label_for_score(0.0) == "Neutral"


def test_aggregate_empty_is_honest_zero():
    score, confidence = aggregate_scores([], now=NOW)
    assert score == 0.0
    assert confidence == 0.0


def test_aggregate_weights_recent_headlines_more():
    fresh_bearish = headline(-0.8, hours_ago=0)
    stale_bullish = headline(0.8, hours_ago=96)  # 4 days old -> weight 0.25
    score, _ = aggregate_scores([fresh_bearish, stale_bullish], now=NOW)
    assert score < 0  # fresh headline dominates


def test_confidence_grows_with_sample_size():
    few = [headline(0.6) for _ in range(2)]
    many = [headline(0.6) for _ in range(10)]
    _, conf_few = aggregate_scores(few, now=NOW)
    _, conf_many = aggregate_scores(many, now=NOW)
    assert 0 < conf_few < conf_many <= 1.0


RSS_FIXTURE = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<title>Google News</title>
<item>
  <title>Reliance shares surge on strong earnings - Moneycontrol</title>
  <link>https://example.com/story1</link>
  <pubDate>Thu, 15 Jan 2026 10:30:00 GMT</pubDate>
  <source url="https://moneycontrol.com">Moneycontrol</source>
</item>
<item>
  <title>Analysts warn of slowdown in refining margins - Livemint</title>
  <link>https://example.com/story2</link>
  <pubDate>Thu, 15 Jan 2026 08:00:00 GMT</pubDate>
  <source url="https://livemint.com">Livemint</source>
</item>
</channel></rss>"""


def test_parse_rss_extracts_fields_and_strips_source_suffix():
    items = parse_rss(RSS_FIXTURE)
    assert len(items) == 2
    assert items[0]["title"] == "Reliance shares surge on strong earnings"
    assert items[0]["source"] == "Moneycontrol"
    assert items[0]["link"] == "https://example.com/story1"
    assert items[0]["published"] == datetime(2026, 1, 15, 10, 30,
                                              tzinfo=timezone.utc)


def test_parse_rss_respects_limit():
    assert len(parse_rss(RSS_FIXTURE, limit=1)) == 1


def test_parse_rss_rejects_garbage():
    with pytest.raises(SentimentFetchError):
        parse_rss(b"this is not xml")
