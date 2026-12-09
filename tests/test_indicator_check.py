import os
import pkgutil
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from data.models import CHART_TIMEFRAMES, Timeframe
from indicators import __path__ as indicator_path
from plugin_faults import isolated_plugin_state
from simplechart._check_bars import FORMING_AT, calendars, generate_bars
from simplechart.check_indicator import check_indicator, main
from simplechart.plugins import load_plugins


_FIXTURES = Path(__file__).with_name("fixtures")


@pytest.fixture(scope="module", autouse=True)
def _load_project_plugins() -> None:
    load_plugins(user_plugin_dir=None)


@pytest.mark.parametrize(
    ("calendar", "start", "end", "count", "next_open"),
    [
        # NYSE regular hours and the 2024 Thanksgiving closure and early close.
        ("stock", (11, 27, 14, 30), (11, 27, 20, 55), 78, (11, 29, 14, 30)),
        ("stock", (11, 29, 14, 30), (11, 29, 17, 55), 42, (12, 2, 14, 30)),
        # CME equity index futures open Sunday at 18:00 ET for Monday's session.
        ("futures", (12, 1, 23, 0), (12, 2, 21, 55), 276, None),
        # Bitcoin spot trades through the weekend with UTC midnight boundaries.
        ("crypto", (11, 30, 0, 0), (11, 30, 23, 55), 288, (12, 1, 0, 0)),
    ],
)
def test_generated_session_facts(
    calendar: str,
    start: tuple[int, int, int, int],
    end: tuple[int, int, int, int],
    count: int,
    next_open: tuple[int, int, int, int] | None,
) -> None:
    symbol, hours = calendars()[calendar]
    series = generate_bars(symbol, hours, {Timeframe.MIN5: 800})
    bars = series[Timeframe.MIN5].bars
    stamps = [bar.timestamp for bar in bars]
    first = stamps.index(datetime(2024, *start, tzinfo=UTC))
    last = stamps.index(datetime(2024, *end, tzinfo=UTC))
    assert last - first + 1 == count
    if next_open is None:
        assert last == len(stamps) - 1
    else:
        assert stamps[last + 1] == datetime(2024, *next_open, tzinfo=UTC)


@pytest.mark.parametrize("calendar", ("stock", "futures", "crypto"))
def test_generated_history_and_forming_bar(calendar: str) -> None:
    symbol, hours = calendars()[calendar]
    history = generate_bars(symbol, hours, {tf: 16 for tf in CHART_TIMEFRAMES})
    expected = set(CHART_TIMEFRAMES)
    if calendar != "stock":
        expected -= {Timeframe.MIN39, Timeframe.MIN65}
    assert set(history) == expected
    assert all(len(series.bars) >= 240 for series in history.values())
    daily = history[Timeframe.DAILY].bars
    weekly = history[Timeframe.WEEKLY].bars
    assert weekly[-1].timestamp == datetime(2024, 12, 2, tzinfo=UTC)
    assert weekly[-1].close == daily[-1].close == history[Timeframe.MIN5].bars[-1].close
    previous_week = [bar for bar in daily if date(2024, 11, 25) <= bar.timestamp.date() < date(2024, 12, 2)]
    assert weekly[-2].timestamp == datetime(2024, 11, 25, tzinfo=UTC)
    assert weekly[-2].close == previous_week[-1].close
    assert weekly[-2].volume == sum(bar.volume for bar in previous_week)
    jumps = [
        (current.timestamp, current.open - previous.close)
        for previous, current in zip(daily, daily[1:])
        if current.open != previous.close
    ]
    assert jumps == [(datetime(2024, 11, 4, tzinfo=UTC), 20.0)]

    forming = generate_bars(symbol, hours, {}, forming=True)
    last = forming[Timeframe.MIN5].bars[-1]
    assert last.timestamp == datetime(2024, 12, 3, 16, 0, tzinfo=UTC)
    assert last.timestamp < FORMING_AT < last.timestamp + timedelta(minutes=5)
    assert forming[Timeframe.DAILY].bars[-1].close == last.close


def test_generated_synthetic_bars_span_the_half_day() -> None:
    symbol, hours = calendars()["stock"]
    history = generate_bars(symbol, hours, {})
    for timeframe, starts in (
        (Timeframe.MIN39, [(14, 30), (15, 10), (15, 50), (16, 30), (17, 10), (17, 45)]),
        (Timeframe.MIN65, [(14, 30), (15, 35), (16, 40), (17, 45)]),
    ):
        bars = [bar for bar in history[timeframe].bars if bar.timestamp.date() == date(2024, 11, 29)]
        assert [bar.timestamp for bar in bars] == [
            datetime(2024, 11, 29, hour, minute, tzinfo=UTC) for hour, minute in starts
        ]
        half_day = next(bar for bar in history[Timeframe.DAILY].bars if bar.timestamp.date() == date(2024, 11, 29))
        assert sum(bar.volume for bar in bars) == half_day.volume
        assert bars[-1].close == half_day.close


@pytest.mark.parametrize(
    "target",
    [info.name for info in pkgutil.iter_modules(indicator_path, "indicators.")
     if not info.name.removeprefix("indicators.").startswith("_")]
    + [pytest.param(str(_FIXTURES / "shaded_bollinger.py"), id="shaded-bollinger")],
)
def test_discovered_indicator_conformance(target: str) -> None:
    with isolated_plugin_state():
        lines = check_indicator(target)
    assert lines
    assert all(line.startswith(("PASS ", "WARN ", "NOT COVERED ")) for line in lines), "\n".join(lines)
    if target.endswith(".py"):
        assert lines == [
            f"PASS C{rule} {name}"
            for name in ("fixture_bollinger", "fixture_daily_bollinger")
            for rule in range(1, 12)
        ]


@pytest.mark.parametrize(
    ("plugin", "rules"),
    [
        ("remembered_symbol", {"C7"}),
        ("random_noise", {"C6"}),
        ("weekly_size", {"C4", "C11"}),
        ("unprefixed_key", {"C5"}),
        ("timeframe_key", {"C5"}),
        ("short_lookback", {"C9"}),
        ("sorted_closes", {"C8"}),
        ("single_bar_error", {"C10"}),
        ("fill_opacity", {"C4"}),
    ],
)
def test_fault_reports_only_its_rules(
    plugin: str, rules: set[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    path = _FIXTURES / "indicator_faults" / f"{plugin}.py"
    monkeypatch.setattr(sys, "argv", ["simplechart.check_indicator", str(path)])
    with isolated_plugin_state():
        assert main() == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 11
    failures = [line for line in lines if line.startswith("FAIL ")]
    assert {line.split()[1] for line in failures} == rules, "\n".join(lines)
    assert all(line.split()[2] == plugin and "stock/" in line for line in failures)
    if plugin == "weekly_size":
        assert all("weekly" in line and "5m" not in line for line in failures)


@pytest.mark.parametrize(
    ("module", "name"),
    [
        ("indicators.five_day_marker", "five_day_marker"),
        ("indicators.avwap", "avwap"),
        ("tools.vertical_line", "vertical_line"),
    ],
)
def test_interactive_extensions_are_not_covered(module: str, name: str) -> None:
    assert check_indicator(module) == [f"NOT COVERED {name} (store or chart interaction)"]


@pytest.mark.parametrize("passing", [True, False], ids=["passing", "failing"])
def test_command_outside_checkout(tmp_path: Path, passing: bool) -> None:
    if passing:
        path = tmp_path / "shaded_bollinger.py"
        path.write_text((_FIXTURES / path.name).read_text().replace("#0044aa", "#1234") + """

import atexit
from PyQt6.QtWidgets import QApplication

@atexit.register
def check_application() -> None:
    if QApplication.instance() is not None:
        print("Unexpected QApplication")
""")
    else:
        path = _FIXTURES / "indicator_faults" / "single_bar_error.py"
    env = os.environ.copy()
    for variable in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM"):
        env.pop(variable, None)
    result = subprocess.run(
        [sys.executable, "-I", "-m", "simplechart.check_indicator", str(path)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15,
    )
    lines = result.stdout.splitlines()
    if passing:
        assert result.returncode == 0, result.stderr
        assert len(lines) == 22
        assert all(line.startswith("PASS ") for line in lines)
    else:
        assert result.returncode == 1, result.stderr
        assert len(lines) == 11
        failures = [line for line in lines if line.startswith("FAIL ")]
        assert len(failures) == 1
        assert failures[0].startswith("FAIL C10 single_bar_error [stock/5m")
