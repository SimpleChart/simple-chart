import subprocess
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from data.models import Timeframe
from simplechart.api import Bar, OHLCVSeries, PeriodUnit, PeriodView, smooth_intraday
from simplechart.extensions._period import build_period_view


def _bar(stamp: datetime, close: float) -> Bar:
    return Bar(stamp, close, close, close, close, 100)


def _mean(rows: np.ndarray) -> np.ndarray:
    return np.asarray(rows.mean(axis=1), dtype=float)


def test_empty_view_and_smoothing() -> None:
    series = OHLCVSeries("TEST", Timeframe.MIN5, [])
    view = build_period_view(PeriodUnit.DAYS, series, [], None)
    assert view.ready(0).size == 0
    assert view.rolling(1, _mean).size == 0
    assert view.prior_close().current.size == 0
    assert smooth_intraday(lambda rows: rows.rolling(1, _mean), view, series).size == 0


def test_first_session_has_no_smoothing_anchor() -> None:
    day = datetime(2025, 1, 6, 15, tzinfo=UTC)
    series = OHLCVSeries("TEST", Timeframe.MIN5, [_bar(day, 12)])
    view = build_period_view(PeriodUnit.DAYS, series, [], None)
    np.testing.assert_array_equal(view.prior_close().current, [np.nan])
    np.testing.assert_array_equal(
        smooth_intraday(lambda rows: np.ones(len(rows.current)), view, series), [np.nan],
    )


def test_short_history_needs_one_more_close_for_smoothing() -> None:
    monday = datetime(2025, 1, 6, tzinfo=UTC)
    tuesday = monday + timedelta(days=1)
    series = OHLCVSeries("TEST", Timeframe.MIN5, [_bar(tuesday + timedelta(hours=15), 18)])
    view = build_period_view(PeriodUnit.DAYS, series, [_bar(monday, 10)], None)

    np.testing.assert_array_equal(view.rolling(3, _mean), [np.nan])
    np.testing.assert_array_equal(view.rolling(2, _mean), [14.0])
    before = view.prior_close()
    np.testing.assert_array_equal(before.counts, [0])
    np.testing.assert_array_equal(before.current, [10.0])
    np.testing.assert_array_equal(before.rolling(2, _mean), [np.nan])
    np.testing.assert_array_equal(
        smooth_intraday(lambda rows: rows.rolling(2, _mean), view, series), [np.nan],
    )


def test_missing_session_breaks_the_anchor_until_the_window_recovers() -> None:
    monday = datetime(2025, 1, 6, tzinfo=UTC)
    days = [monday + timedelta(days=i) for i in range(5)]
    references = [_bar(days[i], 10 + i * 2) for i in (0, 2, 3)]
    bars = [_bar(days[i] + timedelta(hours=15), 20 + i * 2) for i in (1, 2, 3, 4)]
    series = OHLCVSeries("TEST", Timeframe.MIN5, bars)
    view = build_period_view(PeriodUnit.DAYS, series, references, None)
    before = view.prior_close()

    np.testing.assert_array_equal(view.contiguous_from, [0, 1, 1, 1])
    np.testing.assert_array_equal(view.unbroken, [True, False, False, False])
    np.testing.assert_array_equal(view.rolling(2, _mean), [16, np.nan, 20, 22])
    np.testing.assert_array_equal(before.current, [10, np.nan, 14, 16])
    np.testing.assert_array_equal(before.rolling(2, _mean), [np.nan, np.nan, np.nan, 15])
    np.testing.assert_array_equal(before.contiguous_from, view.contiguous_from)
    np.testing.assert_array_equal(before.unbroken, view.unbroken)
    np.testing.assert_array_equal(
        smooth_intraday(lambda rows: rows.rolling(2, _mean), view, series),
        [np.nan, np.nan, np.nan, 22],
    )


def test_rolling_preserves_order_across_chunk_boundaries() -> None:
    close = np.arange(25_000, dtype=float)
    counts = np.arange(close.size)
    view = PeriodView(close, counts, close, np.zeros_like(counts), np.ones(close.size, dtype=bool))
    chunks: list[int] = []

    def mean(rows: np.ndarray) -> np.ndarray:
        assert rows.ndim == 2 and rows.shape[1] == 7
        chunks.append(len(rows))
        return np.asarray(rows.mean(axis=1), dtype=float)

    np.testing.assert_array_equal(
        view.rolling(7, mean), np.r_[np.full(6, np.nan), close[6:] - 3],
    )
    assert len(chunks) > 1
    assert sum(chunks) == close.size - 6


@pytest.mark.parametrize("unit", list(PeriodUnit))
def test_view_and_previous_close_arrays_are_read_only(unit: PeriodUnit) -> None:
    day = datetime(2025, 1, 7, tzinfo=UTC)
    series = OHLCVSeries("TEST", Timeframe.MIN5, [_bar(day + timedelta(hours=15), 12)])
    view = build_period_view(unit, series, [_bar(day - timedelta(days=1), 11)], None)
    for rows in (view, view.prior_close()):
        for array in (rows.history, rows.counts, rows.current, rows.contiguous_from, rows.unbroken):
            assert not array.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 0


def test_period_api_cold_import() -> None:
    subprocess.run(
        [sys.executable, "-c", """
import sys
from simplechart.api import ChartExtension, PeriodUnit, PeriodView, smooth_intraday
roots = {name.partition('.')[0] for name in sys.modules}
assert roots.isdisjoint({'pandas', 'PyQt6', 'PyQt5', 'PySide6', 'pyqtgraph',
                        'finplot', 'app', 'indicators'})
"""],
        check=True,
    )
