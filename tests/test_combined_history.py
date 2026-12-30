from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from threading import Event

import pytest

from data import bar_sync, history_policy
from data.aggregator import Aggregator
from data.cache import Cache
from data.errors import UserFacingError
from data.models import Bar, BarCorrection, OHLCVSeries, Timeframe
from data.provider.base import HistoryJoinError, HistoryUnavailableError
from data.provider.credentials import KeyringCredentialStore, ProviderCredentials
from data.provider.registry import ProviderRegistry
from data.session import first_session_open_at_or_after
from data.timestamps import datetime_to_ms as ms
from data.timestamps import ms_to_datetime
from data.trading_hours import US_EQUITY
from providers.alpaca import MarketDataFeed
from providers.alpaca import implementation as alpaca
from providers.yahoo import implementation as yahoo
from test_data_provider_integration import MemoryKeyring

NS = "combined"
SYMBOL = "SPY"
BASE = Timeframe.MIN5
SYNTHESIZED = (Timeframe.MIN39, Timeframe.MIN65)
NOW = datetime(2026, 1, 2, 21, tzinfo=UTC)
LATER = NOW + timedelta(days=70)
PAGE = timedelta(days=28)
MS = timedelta(milliseconds=1)
STEP = timedelta(minutes=5)
JOIN = first_session_open_at_or_after(NOW - timedelta(days=55), US_EQUITY)
WANT = history_policy.older_history_start(BASE, JOIN, 100, US_EQUITY)
FIRST_CHUNK_START = JOIN - PAGE
JOIN_MESSAGE = "Older history was not added because its prices do not line up with the recent bars."


def session_open(day: date) -> datetime:
    return datetime.combine(day, US_EQUITY.open, US_EQUITY.timezone).astimezone(UTC)


def source_bars(volume: int) -> list[Bar]:
    bars: list[Bar] = []
    day = WANT.date() - timedelta(days=7)
    while day <= LATER.date():
        if day.weekday() < 5:
            stamp = session_open(day)
            close = datetime.combine(day, US_EQUITY.close_on(day), US_EQUITY.timezone)
            while stamp < close:
                bars.append(Bar(stamp, 100, 102, 98, 100, volume, 100))
                stamp += STEP
        day += timedelta(days=1)
    return bars


def split(bar: Bar) -> Bar:
    return Bar(bar.timestamp, bar.open / 2, bar.high / 2, bar.low / 2, bar.close / 2, bar.volume * 2)


def between(bars: list[Bar], start: datetime, end: datetime) -> list[Bar]:
    return [bar for bar in bars if start <= bar.timestamp < end]


class FeedFailure(RuntimeError):
    pass


@dataclass
class Feeds:
    yahoo_bars: list[Bar]
    older_bars: list[Bar]
    page_span: timedelta = PAGE
    inclusive_end: bool = False
    opened: int = 0
    closed: int = 0
    failure: str = ""
    join_unavailable: bool = False


@dataclass
class History:
    cache: Cache
    route: Aggregator
    feeds: Feeds
    requests: list[tuple[datetime, datetime]]

    def load(self, timeframe: Timeframe = BASE, now: datetime = NOW) -> OHLCVSeries:
        return bar_sync.fetch_series(self.route, self.cache, NS, SYMBOL, timeframe, now)

    def append(
        self,
        timeframe: Timeframe = BASE,
        *,
        start: datetime = JOIN,
        now: datetime = NOW,
        cancellation: Event | None = None,
        progress: Callable[[int], None] | None = None,
    ) -> tuple[OHLCVSeries | None, str]:
        return bar_sync.fetch_older_history(
            self.route, self.cache, NS, SYMBOL, timeframe, start, now, 100, now,
            cancellation, on_history_progress=progress,
        )

    def raw(self, timeframe: Timeframe = BASE) -> list[Bar]:
        return self.cache.get_raw_bars(NS, SYMBOL, timeframe, ms(WANT), ms(LATER))

    def coverage(self, timeframe: Timeframe = BASE) -> tuple[int, int]:
        coverage = self.cache.get_bar_fetch_coverage(NS, SYMBOL, timeframe)
        assert coverage is not None
        return coverage

    def correct(self, timeframe: Timeframe, stamp: datetime, volume: int = 999) -> None:
        self.cache.put_bar_correction(BarCorrection(NS, SYMBOL, timeframe, stamp, volume=volume))

    def correction(self, timeframe: Timeframe, stamp: datetime) -> BarCorrection | None:
        inspected = self.cache.get_bar_inspection(NS, SYMBOL, timeframe, stamp)
        assert inspected is not None
        return inspected.correction


@pytest.fixture
def history(provider_registry: ProviderRegistry, monkeypatch: pytest.MonkeyPatch) -> Iterator[History]:
    feeds = Feeds(source_bars(20), source_bars(40))
    requests: list[tuple[datetime, datetime]] = []

    class Yahoo(yahoo.YFinanceProvider):
        def fetch_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
        ) -> list[Bar]:
            assert symbol == SYMBOL and timeframe == BASE
            return between(feeds.yahoo_bars, start, end)

    class Alpaca(alpaca.AlpacaProvider):
        def __init__(
            self, api_key_id: str, api_secret: str, feed: MarketDataFeed, *, display_name: str,
        ) -> None:
            if feeds.failure == "open":
                raise FeedFailure("open")
            feeds.opened += 1

        def close(self) -> None:
            feeds.closed += 1

        def history_page_span(self, timeframe: Timeframe) -> timedelta:
            return feeds.page_span

        def fetch_bars(
            self, symbol: str, timeframe: Timeframe, start: datetime, end: datetime,
        ) -> list[Bar]:
            assert symbol == SYMBOL and timeframe == BASE
            requests.append((start, end))
            if start >= JOIN:
                if feeds.failure == "join":
                    raise FeedFailure("join")
                if feeds.join_unavailable:
                    raise HistoryUnavailableError(symbol, timeframe)
            elif start == FIRST_CHUNK_START and feeds.failure == "first":
                raise FeedFailure("first")
            elif start == JOIN - 2 * PAGE and feeds.failure == "later":
                raise FeedFailure("later")
            return between(feeds.older_bars, start, end + MS if feeds.inclusive_end else end)

    monkeypatch.setattr(yahoo, "YFinanceProvider", Yahoo)
    monkeypatch.setattr(alpaca, "AlpacaProvider", Alpaca)
    store = KeyringCredentialStore(MemoryKeyring(), registry=provider_registry)
    store.put("alpaca-paper", ProviderCredentials({
        "api_key_id": "offline-id", "api_secret": "offline-secret",
    }))
    connection = provider_registry.build_connection(NS)
    route = provider_registry.aggregator(
        connection, provider_registry.create_provider(connection, store), store,
    )
    with Cache(":memory:", registry=provider_registry) as cache:
        yield History(cache, route, feeds, requests)


@pytest.mark.parametrize("inclusive", [False, True], ids=["exclusive-end", "inclusive-end"])
@pytest.mark.parametrize("pages", [True, False], ids=["paged", "single-range"])
def test_append_keeps_every_yahoo_bar_and_all_chunk_edges(history: History, inclusive: bool, pages: bool) -> None:
    yahoo_bars = history.load().bars
    history.feeds.inclusive_end = inclusive
    if not pages:
        history.feeds.page_span = timedelta(days=365)
    history.feeds.older_bars = [
        replace(bar, open=100.25, close=100.25, vwap=100.25) if bar.timestamp >= JOIN else bar
        for bar in history.feeds.older_bars
    ]

    series, outcome = history.append()

    assert series is not None and outcome == bar_sync.OLDER_MORE
    assert series.bars == between(history.feeds.older_bars, WANT, JOIN) + yahoo_bars
    assert history.raw() == series.bars
    join, *chunks = history.requests
    assert join[0] == JOIN
    assert len(chunks) == (5 if pages else 1)
    assert max(end for _, end in chunks) == JOIN
    if pages:
        assert FIRST_CHUNK_START in {start for start, _ in chunks}
        assert FIRST_CHUNK_START in {bar.timestamp for bar in series.bars}
    assert history.feeds.opened == history.feeds.closed == 1


@pytest.mark.parametrize("timeframe", SYNTHESIZED)
def test_append_synthesizes_whole_sessions_across_clock_change(history: History, timeframe: Timeframe) -> None:
    yahoo_bars = history.load(timeframe).bars
    series, outcome = history.append(timeframe)
    assert series is not None and outcome == bar_sync.OLDER_MORE
    older = between(history.feeds.older_bars, WANT, JOIN)
    assert history.raw() == older + between(history.feeds.yahoo_bars, JOIN, NOW)
    assert series.bars == history.route.synthesize_cached_bars(older, timeframe, US_EQUITY) + yahoo_bars
    assert series.bars[0].timestamp == history.raw()[0].timestamp
    assert history.coverage(timeframe)[0] == history.coverage()[0]
    stamps = {bar.timestamp for bar in series.bars}
    assert datetime(2025, 10, 31, 13, 30, tzinfo=UTC) in stamps
    assert datetime(2025, 11, 3, 14, 30, tzinfo=UTC) in stamps


@pytest.mark.parametrize("covered", [True, False], ids=["sufficient-cache", "exhausted-cache"])
def test_append_does_not_open_if_cache_is_sufficient_or_exhausted(history: History, covered: bool) -> None:
    history.load()
    start = WANT if covered else JOIN - timedelta(days=115)
    if covered:
        history.cache.put_bars(NS, SYMBOL, BASE, between(history.feeds.older_bars, WANT, JOIN))
    history.cache.extend_bar_fetch_coverage(NS, SYMBOL, BASE, ms(start), ms(JOIN))
    series, _ = history.append(start=JOIN if covered else WANT)
    assert (series is not None) == covered
    assert history.feeds.opened == 0


@pytest.mark.parametrize("mismatch", ["split", "timestamps"])
def test_join_rejects_disagreement_and_attaches_on_retry(history: History, mismatch: str) -> None:
    before = history.load().bars
    coverage = history.coverage()
    original = history.feeds.older_bars
    history.feeds.older_bars = [
        split(bar) if mismatch == "split" else replace(bar, timestamp=bar.timestamp + STEP / 2)
        for bar in original
    ]

    with pytest.raises(HistoryJoinError, match=JOIN_MESSAGE) as caught:
        history.append()

    assert isinstance(caught.value, UserFacingError)
    assert isinstance(caught.value, RuntimeError)
    assert history.raw() == before
    assert history.coverage() == coverage
    assert len(history.requests) == 1
    assert history.feeds.opened == history.feeds.closed == 1

    history.feeds.older_bars = original
    series, outcome = history.append()
    assert series is not None and outcome == bar_sync.OLDER_MORE
    assert series.bars == between(original, WANT, JOIN) + before


@pytest.mark.parametrize("missing", ["cache", "alpaca", "unavailable"])
def test_missing_join_is_exhausted_without_writes(history: History, missing: str) -> None:
    before = history.load().bars
    if missing == "cache":
        history.cache.extend_bar_fetch_coverage(NS, SYMBOL, BASE, ms(JOIN - timedelta(days=15)), ms(JOIN))
    elif missing == "alpaca":
        history.feeds.older_bars = between(history.feeds.older_bars, WANT, JOIN)
    else:
        history.feeds.join_unavailable = True
    coverage = history.coverage()

    assert history.append() == (None, bar_sync.OLDER_EXHAUSTED)
    assert history.raw() == before
    assert history.coverage() == coverage
    assert history.feeds.opened == history.feeds.closed == (0 if missing == "cache" else 1)
    assert len(history.requests) == history.feeds.opened


@pytest.mark.parametrize("failure", ["open", "join", "first", "later", "cancel"])
def test_interrupted_append_keeps_only_contiguous_received_chunks_and_can_retry(
    history: History, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    before = history.load().bars
    coverage = history.coverage()
    stale = replace(
        between(history.feeds.older_bars, FIRST_CHUNK_START - STEP, FIRST_CHUNK_START)[0],
        volume=123,
    )
    history.cache.put_bars(NS, SYMBOL, BASE, [stale])
    history.feeds.failure = failure
    cancellation = Event()

    def cancel_after_commit(_start: int) -> None:
        cancellation.set()

    if failure == "cancel":
        monkeypatch.setattr(bar_sync, "HISTORY_FETCH_WORKERS", 1)
        with pytest.raises(bar_sync.SyncCancelled):
            history.append(cancellation=cancellation, progress=cancel_after_commit)
    else:
        with pytest.raises(FeedFailure, match=failure):
            history.append()

    kept_start = FIRST_CHUNK_START if failure in ("later", "cancel") else JOIN
    assert history.raw() == [stale] + between(history.feeds.older_bars, kept_start, JOIN) + before
    assert history.coverage() == (ms(kept_start), coverage[1])
    assert history.feeds.opened == history.feeds.closed == (0 if failure == "open" else 1)

    history.feeds.failure = ""
    series, outcome = history.append()
    assert series is not None and outcome == bar_sync.OLDER_MORE
    assert series.bars == between(history.feeds.older_bars, WANT, JOIN) + before
    assert history.raw() == series.bars
    assert history.feeds.opened == history.feeds.closed == (1 if failure == "open" else 2)


@pytest.mark.parametrize("timeframe", SYNTHESIZED)
def test_next_load_synthesizes_received_history_after_later_chunk_failure(
    history: History, timeframe: Timeframe,
) -> None:
    before = history.load(timeframe).bars
    history.feeds.failure = "later"
    with pytest.raises(FeedFailure, match="later"):
        history.append(timeframe)

    series = history.load(timeframe)

    start = first_session_open_at_or_after(FIRST_CHUNK_START, US_EQUITY)
    older = between(history.feeds.older_bars, start, JOIN)
    assert series.bars == history.route.synthesize_cached_bars(older, timeframe, US_EQUITY) + before
    assert history.coverage(timeframe)[0] == ms(start)
    assert history.feeds.opened == history.feeds.closed == 1


def test_yahoo_tail_split_clears_timeframe_and_dependents_then_reattaches_rescaled_correction(
    history: History,
) -> None:
    history.load()
    old_stamp = session_open(date(2025, 10, 30))
    old = between(history.feeds.older_bars, old_stamp, JOIN)
    for timeframe in (BASE, *SYNTHESIZED):
        history.cache.put_bars(
            NS, SYMBOL, timeframe,
            old if timeframe == BASE else history.route.synthesize_cached_bars(old, timeframe, US_EQUITY),
        )
        history.cache.extend_bar_fetch_coverage(NS, SYMBOL, timeframe, ms(old_stamp), ms(NOW))
        history.correct(timeframe, old_stamp)
    history.feeds.yahoo_bars = [split(bar) for bar in history.feeds.yahoo_bars]
    history.feeds.older_bars = [split(bar) for bar in history.feeds.older_bars]
    tomorrow = NOW + timedelta(days=3)
    new_join = first_session_open_at_or_after(tomorrow - timedelta(days=55), US_EQUITY)

    yahoo_bars = history.load(now=tomorrow).bars

    assert history.raw() == yahoo_bars == between(history.feeds.yahoo_bars, new_join, tomorrow)
    assert all(not history.raw(timeframe) for timeframe in SYNTHESIZED)
    assert history.cache.get_basis_changes(NS, SYMBOL) == []
    for timeframe in SYNTHESIZED:
        assert history.cache.get_bar_fetch_coverage(NS, SYMBOL, timeframe) is None
        history.load(timeframe, now=tomorrow)

    series, outcome = history.append(start=new_join, now=tomorrow)
    assert series is not None and outcome == bar_sync.OLDER_MORE
    for timeframe in SYNTHESIZED:
        history.load(timeframe, now=tomorrow)
    for timeframe in (BASE, *SYNTHESIZED):
        correction = history.correction(timeframe, old_stamp)
        assert correction is not None and correction.volume == 1998


def test_reopen_after_yahoo_window_replaces_stale_bars_and_corrections(history: History) -> None:
    for timeframe in (BASE, *SYNTHESIZED):
        history.load(timeframe)
    changed = session_open(date(2025, 12, 9))
    unchanged = session_open(date(2025, 12, 10))
    for timeframe in (BASE, *SYNTHESIZED):
        history.correct(timeframe, changed)
        history.correct(timeframe, unchanged)
    history.feeds.yahoo_bars = [split(bar) for bar in history.feeds.yahoo_bars]
    history.feeds.older_bars = [
        bar if bar.timestamp.date() == unchanged.date() else split(bar)
        for bar in history.feeds.older_bars
    ]
    yahoo_bars = history.load(now=LATER).bars
    new_join = yahoo_bars[0].timestamp
    for timeframe in SYNTHESIZED:
        history.load(timeframe, now=LATER)

    series, outcome = history.append(start=new_join, now=LATER)

    assert series is not None and outcome == bar_sync.OLDER_MORE
    start = history_policy.older_history_start(BASE, new_join, 100, US_EQUITY)
    expected = between(history.feeds.older_bars, start, new_join) + yahoo_bars
    for timeframe in (BASE, *SYNTHESIZED):
        shown = history.load(timeframe, now=LATER)
        assert shown.bars[0].timestamp == expected[0].timestamp
        assert between(history.raw(timeframe), start, LATER) == (
            expected if timeframe == BASE else history.route.synthesize_cached_bars(expected, timeframe, US_EQUITY)
        )
        assert history.correction(timeframe, changed) is None
        correction = history.correction(timeframe, unchanged)
        assert correction is not None and correction.volume == 999


def test_empty_received_chunk_clears_stale_raw_bar_and_its_correction(history: History) -> None:
    history.feeds.older_bars = [
        bar for bar in history.feeds.older_bars if not JOIN - 2 * PAGE <= bar.timestamp < FIRST_CHUNK_START
    ]
    history.load()
    stale = between(history.feeds.yahoo_bars, JOIN - 2 * PAGE, FIRST_CHUNK_START)[0]
    history.cache.put_bars(NS, SYMBOL, BASE, [stale])
    history.correct(BASE, stale.timestamp)

    series, outcome = history.append()

    assert series is not None and outcome == bar_sync.OLDER_MORE
    assert stale.timestamp not in {bar.timestamp for bar in history.raw()}
    history.cache.put_bars(NS, SYMBOL, BASE, [stale])
    assert history.correction(BASE, stale.timestamp) is None
    assert ms_to_datetime(history.coverage()[0]) == WANT


def test_replacement_keeps_correction_within_half_percent_and_drops_it_above(history: History) -> None:
    history.load()
    first = session_open(date(2025, 10, 30))
    second = first + STEP
    history.cache.put_bars(NS, SYMBOL, BASE, [
        Bar(stamp, 10, 11, 9, 10, 40) for stamp in (first, second)
    ])
    history.correct(BASE, first)
    history.correct(BASE, second)
    replacements = {
        first: Bar(first, 10.04, 11, 9, 10, 40),
        second: Bar(second, 10, 11, 9, 10.06, 40),
    }
    history.feeds.older_bars = [replacements.get(bar.timestamp, bar) for bar in history.feeds.older_bars]

    history.append()

    assert history.correction(BASE, first) is not None
    assert history.correction(BASE, second) is None
