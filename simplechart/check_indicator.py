import argparse
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from operator import attrgetter
from pathlib import Path
from types import MemberDescriptorType
from typing import Any

import numpy as np

from app.extension_runtime import (
    _lookback_loaded,
    _params_for_render,
    _resolve_lookback_bars,
    apply_config,
    config_request,
)
from app.state import ChartExtensionState
from data.aggregator import SYNTHESIZED_TIMEFRAMES
from data.errors import UserFacingError, describe
from data.history_policy import INITIAL_VISIBLE_BARS
from data.models import CHART_TIMEFRAMES
from simplechart._check_bars import FORMING_AT, calendars, generate_bars
from simplechart._draw_checks import validate_fill, validate_series_values
from simplechart.api import (
    Bar,
    ChartExtension,
    ChartExtensionAddMode,
    ChartExtensionRender,
    ChoiceParam,
    FillBetweenRender,
    FloatParam,
    OHLCVSeries,
    PeriodUnit,
    SeriesRender,
    Timeframe,
    all_extensions,
    daily_bar_date,
    series_arrays,
)
from simplechart.extensions._base import _resolve_period_unit
from simplechart.extensions._guard import take_notices
from simplechart.extensions._period import _smoothing_time
from simplechart.extensions._registry import extension_label, extensions_owned_by
from simplechart.extensions._returns import checked_identity, checked_name, checked_params, checked_render
from simplechart.extensions._store_registry import all_store_handlers
from simplechart.plugins import _DEFAULT_PLUGIN_PACKAGES, _load_plugin_file, load_plugin_package


type _Report = Callable[[int, str], None]
type _Output = tuple[dict[str, np.ndarray], ChartExtensionRender]
type _Keys = set[tuple[str, type]]
type _Failures = dict[int, dict[str, list[str]]]
_BAR_VALUES = attrgetter(*(field.name for field in fields(Bar)))


def _same(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        if left.dtype != right.dtype or left.shape != right.shape:
            return False
        if left.dtype.kind == "O":
            return _same(left.tolist(), right.tolist())
        return bool(np.array_equal(left, right, equal_nan=np.issubdtype(left.dtype, np.inexact)))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if is_dataclass(left):
        return all(_same(getattr(left, field.name), getattr(right, field.name)) for field in fields(left))
    if isinstance(left, (float, np.floating)) and np.isnan(left):
        return bool(np.isnan(right))
    return bool(left == right)


def _instance_fields(extension: ChartExtension) -> dict[object, Any]:
    values: dict[object, Any] = {}
    values.update(vars(extension))
    for cls in type(extension).__mro__:
        for descriptor in vars(cls).values():
            if isinstance(descriptor, MemberDescriptorType):
                try:
                    values[descriptor] = descriptor.__get__(extension)
                except AttributeError:
                    pass
    return values


def _in_scope(extension: ChartExtension, owner: str) -> bool:
    if any(module == owner for _, module in all_store_handlers()):
        return False
    hooks = (
        "context_actions", "apply_action", "hit_test", "begin_drag", "drag_to", "finish_drag", "cancel_drag",
        "start_drawing", "preview_drawing", "advance_drawing", "cancel_drawing", "commit_drawing",
    )
    return extension.add_mode() == ChartExtensionAddMode.DIALOG and all(
        getattr(type(extension), hook) is getattr(ChartExtension, hook) for hook in hooks
    )


def _settings(name: str, extension: ChartExtension) -> dict[str, Any]:
    defaults = checked_params(extension.default_params())
    checked_identity(extension.identity_params(), defaults)
    state = ChartExtensionState(name, deepcopy(defaults))
    params_for_state = attrgetter("params")
    request = config_request(state, name, params_for_state)
    if request is None:
        raise UserFacingError("Settings could not be opened")
    saved: dict[str, Any] = {}
    for key, value in request.params.items():
        if not isinstance(value, (str, int, float, ChoiceParam, FloatParam)):
            raise UserFacingError(f"Unsupported setting type for {key!r}")
        saved[key] = value.value if isinstance(value, FloatParam) else deepcopy(value)
    expected = deepcopy(request)
    expected_saved = deepcopy(saved)
    apply_config(state, name, saved, [state], params_for_state, lambda _: None)
    reopened = config_request(state, name, params_for_state)
    if not _same(expected_saved, state.params) or not _same(expected, reopened):
        raise UserFacingError("Settings changed after saving and reopening")
    return defaults


def _check_names(name: str, extension: ChartExtension, report: _Report) -> None:
    try:
        if checked_name(extension.name()) == name and checked_name(extension.label()) == extension_label(name):
            return
    except Exception:
        pass
    report(2, "Return a fixed non-empty name and label")


def _inputs(series: OHLCVSeries, params: dict[str, Any]) -> tuple[Any, ...]:
    arrays = series_arrays(series)
    return (
        series.symbol, series.timeframe, deepcopy(series.hours),
        tuple(map(_BAR_VALUES, series.bars)),
        tuple(map(_BAR_VALUES, params["_daily_bars"])),
        deepcopy({key: value for key, value in params.items() if key != "_daily_bars"}),
        tuple((array.flags.writeable, array.copy()) for array in vars(arrays).values()),
    )


def _call[T](
    method: Callable[[OHLCVSeries, dict[str, Any]], T],
    series: OHLCVSeries,
    params: dict[str, Any],
    report: _Report,
) -> T:
    before = _inputs(series, params)
    try:
        return method(series, params)
    finally:
        try:
            after = _inputs(series, params)
        except (AttributeError, KeyError, TypeError):
            changed = True
        else:
            changed = before[:5] != after[:5] or not _same(before[5:], after[5:])
        if changed:
            report(8, f"{method.__name__} changed its inputs. Treat bars, arrays and settings as read-only")


def _run(
    extension: ChartExtension,
    series: OHLCVSeries,
    params: dict[str, Any],
    report: _Report,
    rule: int,
) -> tuple[_Output, _Output] | None:
    try:
        computed = checked_params(_call(extension.compute, series, params, report))
        saved_compute = deepcopy(computed)
        render = checked_render(_call(extension.render, series, params, report))
    except Exception as exc:
        report(rule, f"{describe(exc).splitlines()[0]}. Return a valid result for this input")
        return None
    if not _same(saved_compute, computed):
        report(6, "render changed arrays returned by compute. Return independent output arrays")
    return (computed, render), (saved_compute, deepcopy(render))


def _values(output: _Output, count: int) -> dict[tuple[str, str], np.ndarray]:
    computed, render = output
    values = {}
    for key, array in computed.items():
        validate_series_values(array, count)
        values["compute", key] = np.asarray(array)
    for primitive in render.iter_primitives():
        if isinstance(primitive, SeriesRender):
            validate_series_values(primitive.values, count)
            values["line", primitive.key] = np.asarray(primitive.values)
        elif isinstance(primitive, FillBetweenRender):
            validate_fill(primitive, count)
            values["fill first", primitive.key] = np.asarray(primitive.first, dtype=float)
            values["fill second", primitive.key] = np.asarray(primitive.second, dtype=float)
    return values


def _keys(name: str, render: ChartExtensionRender, report: _Report) -> _Keys:
    keys: _Keys = set()
    for primitive in render.iter_primitives():
        key = primitive.key
        if not isinstance(key, str) or not key.startswith(name):
            report(5, "Render key is missing the extension name prefix. Prefix every render key with name()")
            if not isinstance(key, str):
                continue
        pair = (key, type(primitive))
        if pair in keys:
            report(5, "Duplicate render key and kind. Use a unique key within each primitive kind")
        keys.add(pair)
    return keys


def _lookback_matches(full: np.ndarray, short: np.ndarray) -> bool:
    blank = ~np.isfinite(full)
    if not np.array_equal(blank, ~np.isfinite(short)):
        return False
    a = full[~blank].astype(np.float64)
    b = short[~blank].astype(np.float64)
    scale = max(np.max(np.abs(a), initial=0), np.max(np.abs(b), initial=0))
    return bool(np.all(np.abs(a - b) <= 1e-3 * scale))


def _check_lookback(
    cls: type[ChartExtension],
    series: OHLCVSeries,
    params: dict[str, Any],
    lookback: int | None,
    values: dict[tuple[str, str], np.ndarray],
    report: _Report,
) -> None:
    count = INITIAL_VISIBLE_BARS + lookback if lookback else 1
    short = replace(series, bars=series.bars[-count:])
    if not _lookback_loaded(short, lookback):
        return
    partial_params = _params_for_render(
        params, params["_daily_bars"], params.get("_daily_reference_start"), history_complete=False,
    )
    result = _run(cls(), short, partial_params, report, 9)
    if result is None:
        return
    try:
        short_values = _values(result[1], len(short))
    except (TypeError, ValueError, OverflowError) as exc:
        report(
            4, f"{describe(exc).splitlines()[0]}. On partial loads, return one in-range real number per bar, "
            "use a valid fill color string or one valid string or None per bar, and set opacity between 0 and 1",
        )
        return
    timestamps = series_arrays(short).timestamps_ms[-INITIAL_VISIBLE_BARS:]
    indices = np.searchsorted(series_arrays(series).timestamps_ms, timestamps)
    if values.keys() != short_values.keys():
        report(9, "Output keys change with partial history. Declare the history each output needs")
    else:
        for kind, key in values:
            if not _lookback_matches(values[kind, key][indices], short_values[kind, key][-len(timestamps):]):
                report(9, f"{kind} {key!r} changes in the first visible view. Increase the declared lookback")
                return


def _render_params(
    defaults: dict[str, Any], series: OHLCVSeries, daily: list[Bar], unit: PeriodUnit,
) -> dict[str, Any]:
    references = daily if series.timeframe.is_intraday or (
        series.timeframe == Timeframe.WEEKLY and unit == PeriodUnit.DAYS
    ) else []
    start = daily_bar_date(references[0].timestamp, series.hours) if references and unit == PeriodUnit.DAYS else None
    return _params_for_render(deepcopy(defaults), references, start, history_complete=True)


def _check_case(
    name: str,
    cls: type[ChartExtension],
    series: OHLCVSeries,
    params: dict[str, Any],
    lookback: int | None,
    other: OHLCVSeries,
    other_params: dict[str, Any],
    report: _Report,
) -> tuple[set[str], bool | None]:
    extension = cls()
    _check_names(name, extension, report)
    before = deepcopy(_instance_fields(extension))
    first = _run(extension, series, params, report, 11)
    if first is None:
        return set(), None
    live, baseline = first
    keys = _keys(name, baseline[1], report)
    try:
        values = _values(baseline, len(series))
    except (TypeError, ValueError, OverflowError) as exc:
        values = None
        report(
            4, f"{describe(exc).splitlines()[0]}. Return one in-range real number per bar, "
            "use a valid fill color string or one valid string or None per bar, and set opacity between 0 and 1",
        )

    deterministic = True
    for args in ((series, params), deepcopy((series, params))):
        repeat = _run(extension, *args, report, 6)
        if repeat is None or not _same(baseline, repeat[1]) or not _same(baseline, live):
            deterministic = False
            report(6, "Repeated or copied input changed the result. Compute only from the supplied data")

    alternate = _run(extension, other, other_params, report, 7)
    if deterministic and alternate is not None:
        repeated = _run(extension, series, params, report, 7)
        fresh = _run(cls(), series, params, report, 7)
        if any(result is None or not _same(baseline, result[1]) for result in (repeated, fresh)):
            report(7, "Switching symbols or instances changed the result. Keep instance state out of calculations")
    if not _same(before, _instance_fields(extension)):
        report(7, "Instance fields changed after calculation. Keep per-chart state out of the instance")

    if deterministic and values is not None:
        _check_lookback(cls, series, params, lookback, values, report)

    last = series.bars[-1]
    changed = replace(last, close=last.close + 1, high=max(last.high, last.close + 1))
    short_history_count = max(1, lookback - 1) if lookback else 2
    for edge, bars in (
        ("short history", series.bars[-short_history_count:]),
        ("single bar", [last]),
        ("forming last bar", [*series.bars[:-1], changed]),
    ):
        result = _run(
            cls(), replace(series, bars=bars), params,
            lambda rule, detail: report(rule, f"{edge}: {detail}"), 10,
        )
        if result is None:
            continue
        edge_keys = _keys(name, result[1][1], report)
        if edge == "forming last bar" and edge_keys != keys and deterministic:
            report(5, "Render keys changed with the forming bar price. Keep live refresh keys stable")
        try:
            _values(result[1], len(bars))
        except (TypeError, ValueError, OverflowError) as exc:
            if values is not None:
                report(
                    10, f"{edge}: {describe(exc).splitlines()[0]}. Return one in-range real number per bar, "
                    "use a valid fill color string or one valid string or None per bar, and set opacity between 0 and 1",
                )

    _check_names(name, extension, report)
    return {key for key, kind in keys if issubclass(kind, SeriesRender)}, values is not None


def _failure(failures: _Failures, location: str, rule: int, detail: str) -> None:
    locations = failures.setdefault(rule, {}).setdefault(detail, [])
    if location not in locations:
        locations.append(location)


def _check_data(
    name: str, cls: type[ChartExtension], defaults: dict[str, Any],
    failures: _Failures,
) -> None:
    extension = cls()
    try:
        unit = _resolve_period_unit(extension)
    except Exception as exc:
        _failure(
            failures, "all calendars/all timeframes", 9,
            f"{describe(exc).splitlines()[0]}. Declare a valid period unit",
        )
        return

    histories = {}
    lookbacks: dict[str, dict[Timeframe, int | None]] = {}
    for calendar, (symbol, hours) in calendars().items():
        resolved = {}
        for timeframe in CHART_TIMEFRAMES:
            if not hours.stock_session and timeframe in SYNTHESIZED_TIMEFRAMES:
                continue
            params = deepcopy(defaults)
            try:
                resolved[timeframe] = _resolve_lookback_bars(extension, params, timeframe, unit, hours)
            except Exception as exc:
                _failure(
                    failures, f"{calendar}/{timeframe.value}", 9,
                    f"{describe(exc).splitlines()[0]}. Declare a valid lookback",
                )
                resolved[timeframe] = None
            if not _same(defaults, params):
                _failure(
                    failures, f"{calendar}/{timeframe.value}", 8,
                    "Lookback changed the settings. Treat settings as read-only",
                )
        lookbacks[calendar] = resolved
        histories[calendar] = generate_bars(
            symbol, hours, {tf: count or 0 for tf, count in resolved.items()}, forming=True,
        )

    line_keys: set[str] | None = None
    drawable: dict[str, bool] = {}
    for calendar, history in histories.items():
        daily = history[Timeframe.DAILY].bars
        other_history = histories["futures" if calendar == "stock" else "stock"]
        for timeframe, series in history.items():
            location = f"{calendar}/{timeframe.value}"

            def report(rule: int, detail: str) -> None:
                _failure(failures, location, rule, detail)

            other = other_history[Timeframe.MIN5 if timeframe == Timeframe.DAILY else Timeframe.DAILY]
            keys, valid = _check_case(
                name, cls, series, _render_params(defaults, series, daily, unit), lookbacks[calendar][timeframe],
                other, _render_params(defaults, other, other_history[Timeframe.DAILY].bars, unit), report,
            )
            if keys:
                if line_keys is None:
                    line_keys = keys
                elif keys != line_keys:
                    report(5, "Line keys change across timeframes or calendars. Use stable line keys")
            if valid is not None:
                drawable[location] = valid

    if any(drawable.values()):
        for location, valid in drawable.items():
            if not valid:
                _failure(failures, location, 11, "Chart output is invalid on this input. Support every offered timeframe")


def check_indicator(target: str) -> list[str]:
    take_notices()
    for package in _DEFAULT_PLUGIN_PACKAGES:
        load_plugin_package(package)
    notices = take_notices()
    if target.endswith(".py"):
        module = _load_plugin_file(Path(target).resolve())
        owner = module.__name__ if module is not None else target
    else:
        load_plugin_package(target)
        owner = target
    notices.extend(take_notices())
    names = extensions_owned_by(owner)
    if notices or not names:
        details = " ".join(notices) if notices else "The target registered no extensions."
        return [
            f"FAIL C1 {name} [all calendars/all timeframes] {details} "
            "Register at least one extension with a unique name in the target module."
            for name in names or [target]
        ]

    lines: list[str] = []
    token = _smoothing_time.set(FORMING_AT)
    try:
        for name in names:
            cls = all_extensions()[name]
            extension = cls()
            if not _in_scope(extension, owner):
                lines.append(f"NOT COVERED {name} (store or chart interaction)")
                continue
            failures: _Failures = {}
            try:
                defaults = _settings(name, extension)
            except Exception as exc:
                _failure(
                    failures, "all calendars/all timeframes", 3,
                    f"{describe(exc).splitlines()[0]}. Use dialog-supported defaults and restore them after saving",
                )
                defaults = checked_params(extension.default_params())

            _check_data(name, cls, defaults, failures)
            for rule in range(1, 12):
                if rule in failures:
                    details = "; ".join(
                        f"[{', '.join(locations)}] {detail}" for detail, locations in failures[rule].items()
                    )
                    lines.append(f"FAIL C{rule} {name} {details}")
                elif rule == 2 and not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name):
                    lines.append(f"WARN C2 {name} Use lowercase snake_case for name().")
                else:
                    lines.append(f"PASS C{rule} {name}")
    finally:
        _smoothing_time.reset(token)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Check an indicator plugin without opening SimpleChart.")
    parser.add_argument("target", metavar="path-to-plugin.py | module.name")
    lines = check_indicator(parser.parse_args().target)
    print("\n".join(lines))
    return int(any(line.startswith("FAIL ") for line in lines))


if __name__ == "__main__":
    raise SystemExit(main())
